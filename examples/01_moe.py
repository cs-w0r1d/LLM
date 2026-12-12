"""比较 MoE 两种路由梯度，核对按专家派发、按词元合并和容量溢出的影响。"""
import numpy as np


def routes(logits, k, renorm=True):
    """同分时优先编号较小的专家。renorm 控制是否只对入选专家归一化。"""
    ids = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(logits, ids, axis=1)
    top = selected[:, :1]
    denom = selected if renorm else logits
    gates = np.exp(selected - top) / np.exp(denom - top).sum(axis=1, keepdims=True)
    return ids, gates


def route_gradient(k, renorm):
    """冻结专家的标量输出，中心差分测量混合结果对路由分数的导数。"""
    z = np.log(np.array([[3., 2., 1.]]))
    values = np.array([4., 1., 8.])

    def objective(x):
        ids, weights = routes(x, k, renorm)
        return np.sum(weights * values[ids])

    eps = 1e-5
    return np.array([(objective(z + eps * e) - objective(z - eps * e)) / (2 * eps)
                     for e in np.eye(z.shape[1])])


def dispatch(x, experts, ids, gates, capacity):
    """对每个专家保留派发顺序最早的 capacity 条，丢弃后不重新归一化。"""
    out = np.zeros_like(x)
    mass = np.zeros(len(x))
    for expert_id, w in enumerate(experts):
        rows, slots = np.where(ids == expert_id)
        rows, slots = rows[:capacity], slots[:capacity]
        weights = gates[rows, slots]
        np.add.at(out, rows, (x[rows] @ w) * weights[:, None])
        np.add.at(mass, rows, weights)
    return out, mass


def main():
    for k, renorm, expected in [(1, True, [0., 0., 0.]),
                                (1, False, [1., -2/3, -1/3]),
                                (2, True, [0.72, -0.72, 0.])]:
        gradient = route_gradient(k, renorm)
        np.testing.assert_allclose(gradient, expected, atol=1e-9)
        print(f"top={k}, renorm={renorm}, gradient={np.round(gradient, 6)}")

    orders = np.array([[0, 1]] * 4 + [[0, 2]] * 2 + [[0, 3], [1, 2]])
    scores = np.zeros((8, 4))
    np.put_along_axis(scores, orders, [2., 1.], axis=1)
    ids, gates = routes(scores, 2)
    counts = np.bincount(ids.ravel(), minlength=4)
    np.testing.assert_array_equal(counts, [7, 5, 3, 1])
    rng = np.random.default_rng(336)
    x = rng.normal(size=(8, 4))
    experts = rng.normal(size=(4, 4, 4))
    dense = np.zeros_like(scores)
    np.put_along_axis(dense, ids, gates, axis=1)
    reference = np.einsum("ti,eij,te->tj", x, experts, dense)
    full, mass = dispatch(x, experts, ids, gates, None)
    np.testing.assert_allclose(full, reference, atol=1e-12)
    np.testing.assert_allclose(mass, 1.)
    capacity = 5
    limited, mass = dispatch(x, experts, ids, gates, capacity)
    dropped = np.maximum(counts - capacity, 0).sum()
    affected = np.flatnonzero(mass < 1. - 1e-12)
    assert dropped == 2
    np.testing.assert_array_equal(affected, [5, 6])
    np.testing.assert_allclose(limited[mass > 0.99], reference[mass > 0.99], atol=1e-12)
    print(f"load={counts}, dropped={dropped}/{ids.size}, affected rows={affected}")
    print(f"remaining gate mass={mass[affected]}, max output change={np.max(np.abs(full-limited)):.6f}")


if __name__ == "__main__":
    main()
