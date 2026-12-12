"""Triton 行归约与分块矩阵乘法。输入连续、有限，只测前向。"""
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


@triton.jit
def gemm_kernel(A, B, C, m, n, k, BLOCK: tl.constexpr, BK: tl.constexpr):
    # 二维网格中的一个程序只负责 C 的一个方块，沿 K 轴逐段做内积。
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for start in range(0, k, BK):
        inner = start + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * k + inner[None, :],
                    (rows[:, None] < m) & (inner[None, :] < k), other=0.)
        b = tl.load(B + inner[:, None] * n + cols[None, :],
                    (inner[:, None] < k) & (cols[None, :] < n), other=0.)
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * n + cols[None, :], acc.to(tl.float16),
             (rows[:, None] < m) & (cols[None, :] < n))


def measure(row, baseline, custom, flops=None):
    import torch
    for label, fn in (("torch", baseline), ("triton", custom)):
        torch.cuda.nvtx.range_push(row["op"] + "_" + label)
        try:
            times = triton.testing.do_bench(fn, warmup=25, rep=100, quantiles=[.5, .2, .8])
            row[label + "_ms_p50_p20_p80"] = times
            if flops:
                row[label + "_tflops_at_p50"] = flops / (times[0] * 1e9)
        finally:
            torch.cuda.nvtx.range_pop()
    print(json.dumps(row))


def gemm(m, n, k, block):
    import torch
    # 参考矩阵乘使用 FP32，双方被测调用均用 FP16 输入和输出、FP32 累加。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    a = torch.randn((m, k), dtype=torch.float16, device="cuda")
    b = torch.randn((k, n), dtype=torch.float16, device="cuda")
    c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(m, block), triton.cdiv(n, block))

    def baseline():
        torch.mm(a, b, out=c)

    def custom():
        gemm_kernel[grid](a, b, c, m, n, k, BLOCK=block, BK=32)

    # 计算有用 FLOP。分别假定输入只读一遍、每个程序独立读取所需的输入。
    flops = 2 * m * n * k
    row = dict(op="gemm", gpu=torch.cuda.get_device_name(), shape_mnk=[m, n, k],
               block_mnk=[block, block, 32],
               flop_per_byte_once=flops / (2 * (m*k + k*n + m*n)),
               flop_per_byte_per_tile=flops / (2 * (grid[1]*m*k + grid[0]*k*n + m*n)))
    ref = a.float() @ b.float()
    for label, fn in (("torch", baseline), ("triton", custom)):
        c.fill_(float("nan"))  # 若有元素漏写，不能沿用上一轮的正确值
        fn()
        torch.testing.assert_close(c.float(), ref, rtol=.002, atol=.002)
        row[label + "_max_abs_error"] = (c.float() - ref).abs().max().item()
    del ref
    measure(row, baseline, custom, flops)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--cols", type=int, default=4093)
    p.add_argument("--tile", type=int, default=512, choices=(128, 256, 512, 1024))
    p.add_argument("--gemm", type=int, nargs=3, metavar=("M", "N", "K"),
                   help="只测 [M,K] × [K,N] 矩阵乘法")
    p.add_argument("--block", type=int, choices=(32, 64, 128), default=64,
                   help="GEMM 输出块的边长，K 方向固定每次取 32")
    a = p.parse_args()
    if a.gemm and not all(1 <= dim <= 8192 for dim in a.gemm):
        p.error("GEMM 三个维度都应在 1…8192 之间")
    if not (1 <= a.rows <= 16384 and 1 <= a.cols <= 8192):
        p.error("要求 1…16384 行，1…8192 列")
    import torch
    torch.manual_seed(336)
    if a.gemm:
        return gemm(*a.gemm, a.block)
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
        measure(row, baseline, custom)


if __name__ == "__main__":
    main()
