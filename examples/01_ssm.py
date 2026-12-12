"""对比顺序递推、并行前缀扫描、平移不变卷积。仅需 NumPy。"""
import numpy as np


def sequential(a, b, h0):
    out = []
    h = h0
    for ai, bi in zip(a, b):
        h = ai * h + bi
        out.append(h)
    return np.asarray(out)


def scan(a, b, h0):
    # Hillis-Steele 扫描。每一轮用上一轮的值，防止同轮写入破坏结合关系。
    a, b = a.copy(), b.copy()
    stride = 1
    while stride < len(a):
        new_a = a[stride:] * a[:-stride]
        new_b = a[stride:] * b[:-stride] + b[stride:]
        a[stride:], b[stride:] = new_a, new_b
        stride *= 2
    return a * h0 + b


def main():
    rng = np.random.default_rng(336)
    u = rng.normal(size=65)
    h0 = 0.25
    for label, a in [("fixed", np.full_like(u, 0.95)),
                     ("selective", 1 / (1 + np.exp(-u)))]:
        seq = sequential(a, u, h0)
        par = scan(a, u, h0)
        np.testing.assert_allclose(seq, par, atol=1e-12, rtol=0)
        kernel = a[0] ** np.arange(len(u))
        conv = np.convolve(u, kernel)[:len(u)] + h0 * a[0] * kernel
        if label == "fixed":
            np.testing.assert_allclose(seq, conv, atol=1e-12, rtol=0)
        else:
            assert np.max(np.abs(seq - conv)) > 0.01
        print(f"{label}: scan error={np.max(np.abs(seq-par)):.2e}, "
              f"fixed-kernel error={np.max(np.abs(seq-conv)):.2e}")


if __name__ == "__main__":
    main()
