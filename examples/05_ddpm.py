"""验证 DDPM 的边缘分布、后验均值与后验方差。只需 NumPy。"""

import numpy as np


def main():
    rng = np.random.default_rng(2025)
    count = 100_000
    beta = np.linspace(0.002, 0.08, 32)
    alpha = 1 - beta
    abar = np.r_[1.0, np.cumprod(alpha)]  # 0 对应干净样本
    x0 = 1.7
    xt = np.full(count, x0)
    for a, b in zip(alpha, beta):
        prev = xt
        xt = np.sqrt(a) * prev + np.sqrt(b) * rng.normal(size=count)
    at, ap = abar[-1], abar[-2]
    direct = np.sqrt(at) * x0 + np.sqrt(1 - at) * rng.normal(size=count)
    target = np.array([np.sqrt(at) * x0, 1 - at])
    for label, sample in [("逐步加噪", xt), ("闭式加噪", direct)]:
        stats = np.array([sample.mean(), sample.var()])
        print(f"{label} 均值={stats[0]:.4f} 方差={stats[1]:.4f}")
        np.testing.assert_allclose(stats, target, atol=0.015, rtol=0)

    # 条件高斯有两种等价均值表示。此处已知 x0，可恢复累积噪声。
    a, b = alpha[-1], beta[-1]
    eps = (xt - np.sqrt(at) * x0) / np.sqrt(1 - at)
    mu = (xt - b * eps / np.sqrt(1 - at)) / np.sqrt(a)
    explicit = (np.sqrt(ap) * b * x0 + np.sqrt(a) * (1 - ap) * xt) / (1 - at)
    np.testing.assert_allclose(mu, explicit, atol=1e-12, rtol=0)
    residual = prev - mu
    variance = b * (1 - ap) / (1 - at)
    np.testing.assert_allclose(residual.var(), variance, rtol=0.02)
    assert abs(residual.mean()) < 0.005
    assert abs(np.corrcoef(residual, xt)[0, 1]) < 0.012
    print(f"后验残差方差={residual.var():.5f} 理论值={variance:.5f}")


if __name__ == "__main__":
    main()
