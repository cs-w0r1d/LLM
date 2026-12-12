"""双卡或双进程 CPU。对照相同全局样本的一步 SGD 更新，随后输出每个进程的 Kineto 时间线。"""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu", action="store_true", help="使用 CPU 和 Gloo 验证分片更新")
    args = p.parse_args()
    if int(os.getenv("WORLD_SIZE", "1")) != 2 or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != 2:
        p.error("请使用 torchrun --standalone --nproc-per-node=2")
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.profiler import ProfilerActivity, profile, record_function

    rank = int(os.environ["LOCAL_RANK"])
    if args.cpu:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    else:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        dist.init_process_group("nccl", device_id=device)
    try:
        args.out.mkdir(exist_ok=True, parents=True)
        trace = args.out / f"rank{rank}.json"
        if trace.exists():
            raise FileExistsError(trace)
        torch.manual_seed(336)
        torch.backends.cuda.matmul.allow_tf32 = False

        def make_net():
            return nn.Sequential(*[nn.Sequential(nn.Linear(512, 1024), nn.GELU(),
                                                nn.Linear(1024, 512)) for _ in range(3)],
                                 nn.Linear(512, 8)).to(device)

        full = make_net()
        net = make_net()
        net.load_state_dict(full.state_dict())
        # 按块自底向上分片，最后一层由根模块管理。优化器必须在分片之后创建。
        mesh = init_device_mesh(device.type, (2,))
        for i in range(3):
            fully_shard(net[i], mesh=mesh, reshard_after_forward=True)
        fully_shard(net, mesh=mesh, reshard_after_forward=True)
        # 显式选择 SUM，交给 FSDP 做缩放，避免依赖通信后端的 AVG 支持。
        for module in (net[0], net[1], net[2], net):
            module.set_force_sum_reduction_for_comms(True)
        opt = torch.optim.SGD(net.parameters(), lr=.01)
        ref_opt = torch.optim.SGD(full.parameters(), lr=.01)
        x = torch.randn(128, 512, device=device)
        target = torch.arange(128, device=device) % 8
        local_x, local_y = x.chunk(2)[rank], target.chunk(2)[rank]

        def update(model, optimizer, inputs, labels):
            optimizer.zero_grad(set_to_none=True)
            with record_function("forward_local"):
                loss = nn.functional.cross_entropy(model(inputs), labels)
            with record_function("backward_local"):
                loss.backward()
            with record_function("sgd_step"):
                optimizer.step()
            return loss.detach()

        ref_loss = update(full, ref_opt, x, target)
        loss = update(net, opt, local_x, local_y)
        dist.all_reduce(loss)
        torch.testing.assert_close(loss/2, ref_loss, rtol=1e-5, atol=1e-6)
        # 还原参数的通信只用于校验，放在正式采集窗口之外。
        for p_shard, p_full in zip(net.parameters(), full.parameters(), strict=True):
            torch.testing.assert_close(p_shard.grad.full_tensor(), p_full.grad, rtol=1e-4, atol=2e-6)
            torch.testing.assert_close(p_shard.full_tensor(), p_full.detach(), rtol=1e-4, atol=2e-6)
        del full, ref_opt, p_full
        for _ in range(3):
            update(net, opt, local_x, local_y)
        dist.barrier()
        activities = [ProfilerActivity.CPU]
        if not args.cpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities,
                     record_shapes=True, profile_memory=True) as prof:
            for _ in range(5):
                update(net, opt, local_x, local_y)
                prof.step()
            if not args.cpu:
                torch.cuda.synchronize()
        prof.export_chrome_trace(str(trace))
        peak_bytes = None if args.cpu else torch.cuda.max_memory_allocated()
        print(json.dumps(dict(rank=rank, device=str(device), reference_loss=ref_loss.item(),
                              trace=str(trace), peak_bytes=peak_bytes)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
