"""一行一个 Triton 程序。连续矩阵、有限输入，测量前向传播。"""
import argparse
import json

import triton
import triton.language as tl


@triton.jit
def rms_kernel(X, W, Y, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    idx = row * n + cols
    active = cols < n
    x = tl.load(X + idx, active, other=0.).to(tl.float32)
    w = tl.load(W + cols, active, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x*x, 0) / n + 1.e-6)
    tl.store(Y + idx, x * inv * w, active)


@triton.jit
def online_kernel(X, Y, n, TILE: tl.constexpr):
    row = tl.program_id(0)
    base = row * n
    # 第一遍只保存运行最大值与相对于它的指数和。n>0，首块至少有一个有限值。
    peak = -float("inf")
    denom = 0.
    for start in range(0, n, TILE):
        cols = start + tl.arange(0, TILE)
        x = tl.load(X + base + cols, cols < n, other=-float("inf")).to(tl.float32)
        new_peak = tl.maximum(peak, tl.max(x, 0))
        denom = denom * tl.exp(peak - new_peak) + tl.sum(tl.exp(x - new_peak), 0)
        peak = new_peak
    # 单独输出所有概率时必须重读分数。FlashAttention 还能把值向量累加进来。
    for start in range(0, n, TILE):
        cols = start + tl.arange(0, TILE)
        x = tl.load(X + base + cols, cols < n, other=-float("inf")).to(tl.float32)
        tl.store(Y + base + cols, tl.exp(x - peak) / denom, cols < n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--cols", type=int, default=4093)
    p.add_argument("--tile", type=int, default=512, choices=(128, 256, 512, 1024))
    a = p.parse_args()
    if not (1 <= a.rows <= 16384 and 1 <= a.cols <= 8192):
        p.error("要求 1…16384 行，1…8192 列")
    import torch
    torch.manual_seed(336)
    x = torch.randn((a.rows, a.cols), device="cuda", dtype=torch.float16)
    # 放大一行的分数，覆盖运行最大值变化和大分数的稳定性。
    x[0] *= 50
    w = torch.randn(a.cols, dtype=x.dtype, device=x.device)
    y = torch.empty_like(x)
    grid = (a.rows,)
    block = triton.next_power_of_2(a.cols)
    cases = [
        ("rms", lambda: torch.nn.functional.rms_norm(x, (a.cols,), w, eps=1e-6),
         lambda: rms_kernel[grid](x, w, y, a.cols, BLOCK=block)),
        ("softmax", lambda: torch.softmax(x, dim=-1),
         lambda: online_kernel[grid](x, y, a.cols, TILE=a.tile)),
    ]
    for name, baseline, custom in cases:
        ref = (x.float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-6)
               * w.float()) if name == "rms" else x.float().softmax(-1)
        torch.testing.assert_close(baseline().float(), ref, rtol=.005, atol=.002)
        custom()
        torch.testing.assert_close(y.float(), ref, rtol=.002, atol=5e-4)
        if name == "softmax":
            torch.testing.assert_close(y.float().sum(-1), torch.ones_like(ref[:, 0]), rtol=0, atol=.001)
        row = dict(op=name, gpu=torch.cuda.get_device_name(), shape=list(x.shape),
                   tile=a.tile, max_abs_error=(y.float()-ref).abs().max().item())
        for label, fn in (("torch", baseline), ("triton", custom)):
            torch.cuda.nvtx.range_push(name + "_" + label)
            try:
                row[label + "_ms_p50_p20_p80"] = triton.testing.do_bench(
                    fn, warmup=25, rep=100, quantiles=[.5, .2, .8])
            finally:
                torch.cuda.nvtx.range_pop()
        print(json.dumps(row))


if __name__ == "__main__":
    main()
