"""对照可读性、冗余通路和注意力截断。所有权重与激活都是手工构造的。"""
import numpy as np


def score(h):
    # 第三维能被探针读出，但此输出根本不使用它。
    return 4 * max(h[0], h[1]) - 2


def patch(dst, src, indices):
    x = dst.copy()
    x[indices] = src[indices]
    return score(x)


def main():
    original, control = np.ones(3), np.zeros(3)
    for ids, expected in [([0], (2, 2)), ([1], (2, 2)), ([2], (-2, 2)), ([0, 1], (2, -2))]:
        restore = patch(control, original, ids)
        remove = patch(original, control, ids)
        assert (restore, remove) == expected
        print("干预坐标", ids, "恢复后", restore, "移除后", remove)
    assert abs(score(original) - score(control)) == 4

    # 只删除概率最低的一项，保持保留项之间的得分差。
    p = np.array([.6, .3, .1])
    mass = p[:2].sum()
    for values in ([1, 1, -1], [1, -1, 1/3], [.01, .01, -1]):
        v = np.array(values)
        full = p @ v
        kept = p[:2] @ v[:2] / mass
        error = abs(full - kept)
        bound = 2 * np.abs(v).max() * (1 - mass)
        assert error <= bound + 1e-12
        print("全量、截断、误差、上界", np.round([full, kept, error, bound], 5))
    assert full < 0 < kept


if __name__ == "__main__":
    main()
