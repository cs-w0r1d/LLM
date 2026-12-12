"""选修算子的 CPU 解释执行。依赖 torch 与 triton，不产生 GPU 性能数据。"""
import argparse
import os


def compile_sm80():
    # 依赖 Triton 3.4.0 的编译 API。离线生成 PTX，不计时、不启动 CUDA。
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from kernels import gemm_kernel

    for block in (32, 64, 128):
        signature = dict(A="*fp16", B="*fp16", C="*fp16", m="i32", n="i32", k="i32",
                         BLOCK="constexpr", BK="constexpr")
        src = ASTSource(gemm_kernel, signature, constexprs=dict(BLOCK=block, BK=32))
        kernel = triton.compile(src, target=GPUTarget("cuda", 80, 32))
        print("SM80 PTX OK", block, "mma.sync:", "mma.sync" in kernel.asm["ptx"])


def interpret():
    import torch
    import triton
    from kernels import rms_kernel, online_kernel, gemm_kernel

    torch.manual_seed(336)
    for n in (1, 127, 128, 129, 4093):
        x = torch.randn(3, n, dtype=torch.float16)
        x[0] *= 50
        w = torch.randn(n, dtype=x.dtype)
        y = torch.empty_like(x)
        rms_kernel[(3,)](x, w, y, n, BLOCK=triton.next_power_of_2(n))
        ref = x.float()*torch.rsqrt(x.float().square().mean(1, keepdim=True)+1e-6)*w.float()
        torch.testing.assert_close(y.float(), ref, rtol=.002, atol=5e-4)
        online_kernel[(3,)](x, y, n, TILE=128)
        torch.testing.assert_close(y.float(), x.float().softmax(-1), rtol=.002, atol=5e-4)
        print("CPU interpreter OK", n)

    for block in (32, 64, 128):
        for m, n, k in ((1, 1, 1), (block, block, 32), (block + 3, block + 1, 67)):
            a = torch.randn(m, k, dtype=torch.float16)
            b = torch.randn(k, n, dtype=torch.float16)
            c = torch.full((m, n), float("nan"), dtype=torch.float16)
            grid = (triton.cdiv(m, block), triton.cdiv(n, block))
            gemm_kernel[grid](a, b, c, m, n, k, BLOCK=block, BK=32)
            ref = a.float() @ b.float()
            torch.testing.assert_close(c.float(), ref, rtol=.002, atol=.002)
            print("CPU GEMM OK", block, (m, n, k), "max_abs_error", (c.float()-ref).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-sm80", action="store_true", help="仅检查 GEMM 离线编译")
    args = parser.parse_args()
    os.environ["TRITON_INTERPRET"] = "0" if args.compile_sm80 else "1"
    if args.compile_sm80:
        compile_sm80()
    else:
        interpret()
