"""两个独立小实验：分组 INT4 重构、推测解码的一步分布验证。"""

import numpy as np


def int4_restore(w, group):
    blocks = w.reshape(-1, group)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 7
    scales = np.where(scales == 0, 1, scales)
    codes = np.clip(np.rint(blocks / scales), -7, 7)
    return (codes * scales).reshape(w.shape)


def verify_distribution(p, q, count, rng):
    token = rng.choice(len(q), size=count, p=q)
    accepted = rng.random(count) < np.minimum(1, p[token] / q[token])
    residual = np.maximum(p - q, 0)
    if not accepted.all():
        token[~accepted] = rng.choice(
            len(p), size=(~accepted).sum(), p=residual / residual.sum()
        )
    observed = np.bincount(token, minlength=len(p)) / count
    np.testing.assert_allclose(observed, p, atol=0.005)
    np.testing.assert_allclose(accepted.mean(), np.minimum(p, q).sum(), atol=0.005)
    print("目标", p, "观测", observed, "直接接受比例", accepted.mean())


def main():
    w = np.array([0.2, -0.2, 0.1, 0, 7, 4, 0, 0])
    whole = int4_restore(w, 8)
    grouped = int4_restore(w, 2)
    assert np.linalg.norm(grouped - w) < np.linalg.norm(whole - w)
    print("整层量化", whole, "按 2 个权重分组", grouped)
    rng = np.random.default_rng(336)
    p = np.array([0.7, 0.3])
    for q in (np.array([0.4, 0.6]), p, np.array([0.0, 1.0])):
        verify_distribution(p, q, 200_000, rng)


if __name__ == "__main__":
    main()
