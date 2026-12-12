"""稠密模型的粗略训练预算，单位采用十进制 SI。无需第三方依赖。"""
from math import isclose, sqrt


def plan(devices, peak_tflops, mfu, days, ratio):
    if not (devices > 0 and peak_tflops > 0 and 0 < mfu <= 1 and days > 0 and ratio > 0):
        raise ValueError("positive resources, 0 < MFU <= 1 required")
    flops = devices * peak_tflops * 1e12 * mfu * days * 86400
    n = sqrt(flops / (6 * ratio))
    d = ratio * n
    return flops, n, d


if __name__ == "__main__":
    for ratio in (10, 20, 40):
        c, n, d = plan(8, 300, 0.4, 5, ratio)
        assert isclose(c, 4.1472e20) and isclose(6 * n * d, c)
        assert isclose(d / n, ratio)
        print(f"tokens/param={ratio:2d}  N={n/1e9:.3f}B  D={d/1e9:.2f}B  C={c:.3e}")
    _, n1, d1 = plan(8, 300, 0.4, 5, 20)
    _, n2, d2 = plan(8, 300, 0.2, 5, 20)
    assert isclose(n1 / n2, sqrt(2)) and isclose(d1 / d2, sqrt(2))
