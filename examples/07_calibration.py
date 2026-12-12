"""用独立校准集做温度缩放，在留出集上计算 ECE、Brier 分数和选择性风险。"""
import numpy as np


def sample(rng, n):
    """模拟二分类的答案正确性判断器，其 logit 是真实对数几率的 2.5 倍。"""
    difficulty = rng.normal(0, 1.6, size=n)
    truth = 1 / (1 + np.exp(difficulty))
    y = rng.binomial(1, truth)
    logits = -2.5 * difficulty
    return logits, y


def fit_temperature(z, y):
    """仅用校准集，按每条记录的二元负对数似然求平均。"""
    temperatures = np.geomspace(0.2, 8, 201)

    def nll(t):
        scores = z / t
        return np.mean(np.logaddexp(0, scores) - y * scores)

    return min(temperatures, key=nll)


def evaluate(p, y, bins=10, threshold=0.9):
    # 令 p=1 进入最后一箱，空箱在 ECE 中贡献为零。
    ids = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for i in range(bins):
        mask = ids == i
        if mask.any():
            gap = abs(p[mask].mean() - y[mask].mean())
            ece += mask.mean() * gap
    selected = p >= threshold
    return {
        "ece": ece,
        "brier": np.mean((p - y) ** 2),
        "coverage": selected.mean(),
        "risk": 1.0 - y[selected].mean() if selected.any() else np.nan,
    }


def main():
    rng = np.random.default_rng(336)
    # 两组数据互不重叠。测试标签仅在最终评分时使用。
    temp = fit_temperature(*sample(rng, 20_000))
    z, y = sample(rng, 40_000)
    raw = 1 / (1 + np.exp(-z))
    calibrated = 1 / (1 + np.exp(-z / temp))
    before, after = evaluate(raw, y), evaluate(calibrated, y)
    print(f"temperature={temp:.3f}")
    for name, result in [("raw", before), ("calibrated", after)]:
        print(name, *(f"{k}={v:.4f}" for k, v in result.items()))
    # 温度缩放保持 0.5 决策边界。这些改进断言只针对本合成数据。
    np.testing.assert_array_equal(raw >= 0.5, calibrated >= 0.5)
    assert before["ece"] > after["ece"]
    assert before["brier"] > after["brier"]
    # 两类流量以相同置信度通过，合并后恰好校准。
    labels = np.array([1]*50 + [1]*30 + [0]*20)
    p = np.full(len(labels), .8)
    groups = [evaluate(p[part], labels[part], threshold=.8)
              for part in (slice(None), slice(0,50), slice(50,None))]
    np.testing.assert_allclose([g["ece"] for g in groups], [0, .2, .2], atol=1e-12)
    np.testing.assert_allclose([g["risk"] for g in groups], [.2, 0, .4])
    print("总体、甲、乙的错误率", [round(float(g["risk"]), 2) for g in groups])
    p_group = np.repeat([1., .6], 50)
    assert np.isclose(evaluate(p, labels)["brier"], .16)
    assert np.isclose(evaluate(p_group, labels)["brier"], .12)
    print("零次错误时的 95% 单侧上界", [round(1 - .05**(1/n), 5) for n in (50, 300)])
    edge = evaluate(np.array([0., 1.]), np.array([0, 1]))
    assert edge["ece"] == edge["risk"] == edge["brier"] == 0
    assert np.isnan(evaluate(np.array([0.1]), np.array([0]))["risk"])


if __name__ == "__main__":
    main()
