"""IsoFLOPs 留出验证。用合成损失检查等算力曲线拟合、最优规模预测及边界拒绝。"""
import numpy as np

# C 以 6e17 FLOPs 为单位，N 和 D 分别以 1e8 参数、1e9 token 为单位。
# 在这些单位下有 C=N*D。损失仅是造数函数，系数不来自任何论文。
def loss(n, d):
    return 1.8 + 0.9 * n ** (-0.36) + 1.08 * d ** (-0.30)


def fit_minimum(sizes, means):
    i = int(np.argmin(means))
    if i == 0 or i == len(sizes) - 1:
        raise ValueError("曲线最小点仍在边界，先扩大候选范围")
    local = slice(i - 1, i + 2)
    # 将对数的零点放在观测最低点，使用其左右邻点做局部二次插值
    x = np.log(sizes[local] / sizes[i])
    a, b, _ = np.polyfit(x, means[local], deg=2)
    if a <= 0 or not x[0] <= -b / (2 * a) <= x[-1]:
        raise ValueError("局部曲率或顶点位置无效")
    return sizes[i] * np.exp(-b / (2 * a))


def train_fit(seed):
    rng = np.random.default_rng(seed)
    budgets = np.array([1., 4., 16., 64.])
    opts = []
    for c in budgets:
        sizes = np.sqrt(c) * 2.0 ** np.arange(-2, 2.1, 0.5)
        data = c / sizes
        means = loss(sizes, data) + rng.normal(0, 0.003, size=(4, len(sizes))).mean(0)
        opts.append(fit_minimum(sizes, means))
    slope, intercept = np.polyfit(np.log(budgets), np.log(opts), 1)
    return slope, intercept, np.array(opts)


if __name__ == "__main__":
    slope, intercept, optima = train_fit(336)
    print("fitted N / 1e8:", np.round(optima, 4))
    print(f"slope={slope:.5f}, intercept={intercept:.5f}")
    # 最大预算 C=256 未参与任何拟合。解析解由造数函数直接求导得到。
    test_c = 256.0
    predicted = np.exp(intercept) * test_c ** slope
    oracle = test_c ** (0.30 / (0.36 + 0.30))
    error = predicted / oracle - 1
    regret = loss(predicted, test_c / predicted) - loss(oracle, test_c / oracle)
    print(f"holdout N / 1e8: predicted={predicted:.5f} oracle={oracle:.5f}")
    print(f"relative size error={error:.3%}  excess loss={regret:.8f}")
    assert abs(error) < 0.1 and abs(slope - 0.30 / 0.66) < 0.03
    assert 0 <= regret < 0.001
    try:
        fit_minimum(np.array([1., 2., 4.]), np.array([3.1, 2.9, 2.8]))
    except ValueError as exc:
        print("boundary check:", exc)
    else:
        raise AssertionError("单调下降曲线不应返回内部最优点")
