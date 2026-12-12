"""选修算子的 CPU 解释执行。依赖 torch 与 triton，不产生 GPU 性能数据。"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
import triton
from kernels import rms_kernel, online_kernel


def main():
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


if __name__ == "__main__":
    main()
