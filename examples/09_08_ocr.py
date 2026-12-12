"""DeepEncoder V2 的信息流实验。只使用合成向量，不涉及实际 OCR 识别。"""
import numpy as np


def pattern(n):
    yes = np.ones((n, n), dtype=bool)
    no = np.zeros_like(yes)
    return np.block([[yes, no], [yes, np.tril(yes)]])


def apply(x, mask, layers=2):
    """无投影的缩放点积自注意力，加入残差。"""
    for _ in range(layers):
        scores = (x @ x.T) / np.sqrt(x.shape[1])
        scores = np.where(mask, scores, -np.inf)
        weights = np.exp(scores - scores.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        np.testing.assert_allclose(weights.sum(1), 1)
        assert not weights[~mask].any()
        x = x + weights @ x
    return x


def main():
    n = 4
    x = np.random.default_rng(19).normal(size=(2*n, 8)) / 3
    masks = {"full": np.ones((2*n, 2*n), dtype=bool),
             "causal": np.tri(2*n, dtype=bool),
             "prefix": pattern(n)}
    assert masks["prefix"].sum() == 2*n*n + n*(n+1)//2
    print("mask   edges   V4→V1    Q4→Q1    V4→Q1    Q4→V1")
    for name, mask in masks.items():
        y = apply(x, mask)

        def impact(source, destination):
            altered = x.copy()
            altered[source, 0] += 2
            delta = apply(altered, mask) - y
            return np.linalg.norm(delta[destination])

        effects = np.array([impact(n-1, 0), impact(-1, n),
                            impact(n-1, n), impact(-1, 0)])
        expected = {"full": [1, 1, 1, 1], "causal": [0, 0, 1, 0],
                    "prefix": [1, 0, 1, 0]}
        np.testing.assert_array_equal(effects > 1e-10, expected[name])
        print(f"{name:<7} {mask.sum():4d}", *(f"{v:8.5f}" for v in effects))
    # 只遮右下角会留下 Q4 → V1 → Q1 的两层间接通路。
    leaky = masks["prefix"].copy()
    leaky[:n, n:] = True
    perturb = x.copy()
    perturb[-1, 0] += 2
    for depth in (1, 2):
        a = apply(x, leaky, depth)
        b = apply(perturb, leaky, depth)
        drift = np.linalg.norm(a[n] - b[n])
        print(f"leaky layers={depth}: Q4→Q1 {drift:.5f}")
        assert (drift > 1e-10) == (depth == 2)


if __name__ == "__main__":
    main()
