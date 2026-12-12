"""MLA 简化实验，证明投影吸收的等价性。仅含单头，不含偏置及归一化。"""
import numpy as np


def softmax(x):
    unnormalized = np.exp(x - x.max(axis=-1, keepdims=True))
    return unnormalized / unnormalized.sum(axis=-1, keepdims=True)


def main():
    rng = np.random.default_rng(336)
    t, r, dk, dr, dv, width = 17, 5, 8, 4, 8, 32
    latent = rng.normal(size=(t, r))
    wk, wv = rng.normal(size=(r, dk)), rng.normal(size=(r, dv))
    wo = rng.normal(size=(dv, width))
    query = rng.normal(size=dk)
    # 直接生成已经旋转好的位置特征，两条路径共用。
    k_pos, q_pos = rng.normal(size=(t, dr)), rng.normal(size=dr)
    denom = np.sqrt(dk + dr)
    expanded_k = np.column_stack((latent @ wk, k_pos))
    expanded_v = latent @ wv
    scores = expanded_k @ np.r_[query, q_pos] / denom
    baseline = (softmax(scores) @ expanded_v) @ wo
    compressed = (latent @ (wk @ query) + k_pos @ q_pos) / denom
    fused = (softmax(compressed) @ latent) @ (wv @ wo)
    np.testing.assert_allclose(scores, compressed, atol=1e-12, rtol=0)
    np.testing.assert_allclose(baseline, fused, atol=1e-12, rtol=0)
    print(f"max output error={np.max(np.abs(baseline - fused)):.2e}")
    for heads in (32, 8, 1):
        byte_count = 2 * 32 * 8192 * heads * 128 * 2
        print(f"{heads:>2} KV heads: {byte_count / 2**30:.4f} GiB")
    print(f"latent cache: {32 * 8192 * (512 + 64) * 2 / 2**30:.4f} GiB")


if __name__ == "__main__":
    main()
