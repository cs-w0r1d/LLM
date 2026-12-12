"""AttnRes 教学验证：比较分块和逐层读取，再验证两阶段 softmax 的等价性。"""
import numpy as np


def read(sources, query):
    # 轴依次为来源、词元、特征。值保留原始尺度。
    keys = sources / np.sqrt(np.mean(sources**2, axis=-1, keepdims=True) + 1e-6)
    scores = keys @ query
    largest = scores.max(axis=0, keepdims=True)
    weights = np.exp(scores - largest)
    denom = weights.sum(axis=0, keepdims=True)
    summary = np.einsum("nt,ntd->td", weights / denom, sources)
    return summary, (largest + np.log(denom)).T


def merge(left, right):
    # 用各组的对数归一化常数合并，不直接平均两组输出。
    u, a = left
    v, b = right
    z = np.logaddexp(a, b)
    return np.exp(a - z) * u + np.exp(b - z) * v


def main():
    rng = np.random.default_rng(336)
    sources = rng.normal(size=(17, 32, 16))
    q = rng.normal(size=16)
    full, _ = read(sources, q)
    uniform, _ = read(sources, np.zeros_like(q))
    np.testing.assert_allclose(uniform, sources.mean(axis=0), atol=1e-12)

    for width in (1, 2, 4, 8):
        # 首个来源为嵌入，其余 16 个为预先固定的子层输出。
        summed = sources[1:].reshape(-1, width, 32, 16).sum(axis=1)
        blocks = np.concatenate([sources[:1], summed])
        ref, _ = read(blocks, q)
        history, partial = read(blocks[:-1], q), read(blocks[-1:], q)
        fused = merge(history, partial)
        naive = (history[0] + partial[0]) / 2
        np.testing.assert_allclose(fused, ref, atol=1e-12, rtol=0)
        delta = np.sqrt(np.mean((ref - full) ** 2))
        naive_err = np.sqrt(np.mean((naive - ref) ** 2))
        print(f"width={width}, sources={len(blocks)}, vs_full={delta:.5f}, "
              f"naive_rmse={naive_err:.5f}, merge_max={np.max(np.abs(fused - ref)):.2e}")
        if width == 1:
            np.testing.assert_allclose(ref, full, atol=1e-12)
        else:
            assert delta > 0
        assert naive_err > 0


if __name__ == "__main__":
    main()
