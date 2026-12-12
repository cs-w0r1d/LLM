"""NumPy 复现分块在线 softmax，对照稠密实现。空行约定输出零。"""

import numpy as np


def dense(q, k, v, mask):
    scores = q @ k.T / np.sqrt(q.shape[1])
    scores = np.where(mask, scores, -np.inf)
    maximum = np.where(mask.any(axis=1), scores.max(axis=1), 0)
    weights = np.exp(scores - maximum[:, None])
    z = weights.sum(axis=1, keepdims=True)
    return weights @ v / np.where(z > 0, z, 1)


def tiled(q, k, v, mask, block):
    m = np.full(len(q), -np.inf)
    l = np.zeros(len(q))
    u = np.zeros((len(q), v.shape[1]))
    for start in range(0, len(k), block):
        part = slice(start, start + block)
        s = q @ k[part].T / np.sqrt(q.shape[1])
        s = np.where(mask[:, part], s, -np.inf)
        new_m = np.maximum(m, s.max(axis=1))
        # 尚未见过合法键的行暂以 0 为基准，避免 -inf - (-inf)。
        safe = np.where(np.isfinite(new_m), new_m, 0)
        a = np.exp(m - safe)
        p = np.exp(s - safe[:, None])
        u = a[:, None] * u + p @ v[part]
        l = a * l + p.sum(axis=1)
        m = new_m
    return u / np.where(l[:, None] > 0, l[:, None], 1)


def main():
    rng = np.random.default_rng(336)
    n, d = 37, 16
    q, k, v = rng.normal(size=(3, n, d))
    mask = np.tri(n, dtype=bool)
    mask[5] = False
    mask[-1, :21] = False
    for scale in (1, 1000):
        reference = dense(q * scale, k, v, mask)
        for block in (1, 8, 17, 64):
            actual = tiled(q * scale, k, v, mask, block)
            np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-10)
            assert np.all(actual[5] == 0)
            print(f"缩放 {scale}, 块长 {block}, 最大误差 {abs(actual-reference).max():.2e}")


if __name__ == "__main__":
    main()
