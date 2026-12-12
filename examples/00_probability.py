"""比较两种分布的编码代价，用八条记录验证条件平均和平方误差分解。"""
import numpy as np


def bits(p, q):
    """离散交叉熵，采用以 2 为底的对数，显式处理不可能事件。"""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.ndim != 1 or q.shape != p.shape:
        raise ValueError("需要两条等长概率向量")
    for a in (p, q):
        if np.any(a < 0) or not np.isclose(a.sum(), 1):
            raise ValueError("分布必须非负且和为 1")
    used = p > 0
    if np.any(q[used] == 0):
        return np.inf
    return float(-p[used] @ np.log2(q[used]))


def main():
    p = np.array([.5, .25, .25])
    q = np.array([.5, .375, .125])
    entropy = bits(p, p)
    cross = bits(p, q)
    forward = cross - entropy
    reverse = bits(q, p) - bits(q, q)
    print(f"H(P)={entropy:.6f}  H(P,Q)={cross:.6f}  KL(P‖Q)={forward:.6f}  KL(Q‖P)={reverse:.6f}")
    assert np.isclose(entropy, 1.5) and np.isclose(forward, .25 * np.log2(4 / 3))
    assert not np.isclose(forward, reverse)
    assert bits([1, 0], [1, 0]) == 0
    assert np.isinf(bits([.5, .5], [1, 0]))

    # 甲组和乙组分别有四条记录，1 表示当天发生了降雨。
    group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    conditional = np.array([y[group == k].mean() for k in (0, 1)])
    prob = conditional[group]
    assert np.isclose(y.mean(), prob.mean())
    residual = y - prob
    irreducible = np.mean(residual**2)
    print("分组概率", conditional, "总体概率", prob.mean())
    for estimate in (np.array([.5, .5]), conditional, np.array([.9, .1])):
        pred = estimate[group]
        extra = np.mean((prob - pred)**2)
        assert np.isclose(np.mean(residual * (prob - pred)), 0)
        assert np.isclose(np.mean((y - pred)**2), irreducible + extra)
        nll = -np.mean(np.log2(np.where(y, pred, 1 - pred)))
        print(f"预测 {estimate}  平方损失 {irreducible:.4f} + {extra:.4f}  交叉熵 {nll:.6f} bit")
    assert np.isclose(irreducible, 3/16)


if __name__ == "__main__":
    main()
