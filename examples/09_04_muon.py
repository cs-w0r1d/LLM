"""Muon 更新方向的谱实验。对照精确极分解、五次多项式和归一化动量。"""
import numpy as np


def orthogonalize(g, steps):
    x = g.T if g.shape[0] > g.shape[1] else g
    x = x / (np.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    return x.T if g.shape[0] > g.shape[1] else x


def singular_values(matrix):
    return np.linalg.svd(matrix, compute_uv=False)


def stats(g, step):
    s = singular_values(step)
    # 在相同谱范数下比较一阶目标下降，不改变上面记录的原始奇异值
    gain = (g * (step / s[0])).sum()
    return np.linalg.norm(s - 1), gain


if __name__ == "__main__":
    rng = np.random.default_rng(336)
    left = np.linalg.qr(rng.normal(size=(7, 4)))[0]
    right = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    g = left @ np.diag([20.0, 3.0, 0.2, 0.0002]) @ right.T
    u, sigma, vt = np.linalg.svd(g, full_matrices=False)
    polar = u @ vt
    np.testing.assert_allclose(polar.T @ polar, np.eye(4), atol=1e-12)
    print("method     singular values (sorted)    distance_to_polar  unit_norm_gain")
    for name, x in [("unit", g / sigma[0]), ("NS1", orthogonalize(g, 1)),
                    ("NS3", orthogonalize(g, 3)), ("NS5", orthogonalize(g, 5)),
                    ("polar", polar)]:
        dist, gain = stats(g, x)
        assert gain <= sigma.sum() + 1e-9
        print(name, np.round(singular_values(x), 6), f"{dist:.4f}", f"{gain:.4f}")
    x = orthogonalize(g, 5)
    np.testing.assert_allclose(x, orthogonalize(g.T, 5).T, atol=1e-12)
    np.testing.assert_allclose(stats(g, x)[0], np.linalg.norm(x - polar), atol=1e-10)
    np.testing.assert_allclose(stats(g, polar)[1], sigma.sum())
    assert singular_values(x)[-1] < 0.01
    assert stats(g, x)[0] < stats(g, g / sigma[0])[0]
    assert not orthogonalize(np.zeros_like(g), 5).any()
