"""固定候选不重新采样，检查步骤聚合与评分细则怎样改变偏好和策略梯度。"""
import numpy as np


def process_scores(steps):
    """输入都是各步骤在此前正确时仍正确的条件概率。"""
    p = np.asarray(steps, dtype=float)
    if not p.size or np.any((p < 0) | (p > 1)):
        raise ValueError("至少需要一个合法概率")
    return p.mean(), p.min(), p.prod()


def policy_effect(rewards):
    # 两个候选，均匀 softmax 策略。对期望奖励直接求导，用数值差分复核。
    def expected(logits):
        p = np.exp(logits - logits.max())
        return (p @ rewards) / p.sum()
    r = np.asarray(rewards, dtype=float)
    gradient = (r - r.mean()) / len(r)
    fd = np.array([(expected(d) - expected(-d)) / 2e-6 for d in np.eye(len(r)) * 1e-6])
    np.testing.assert_allclose(fd, gradient, atol=1e-9)
    return gradient


def main():
    paths = {"甲": [.95, .95, .60], "乙": [.82, .82, .82], "丙": [.9] * 6}
    scores = np.array([process_scores(p) for p in paths.values()])
    for name, row in zip(paths, scores):
        print(name, "均值、最小、乘积", row.round(6))
    assert scores.argmax(axis=0).tolist() == [2, 2, 1]
    assert scores[0, 0] > scores[1, 0] and scores[0, 2] < scores[1, 2]

    # 报告考查“数字正确、写出范围、标出来源、有对照表”。
    checks = np.array([[1, 1, 1, 0], [0, 1, 1, 1]])
    for name, weights, must_be_correct, expected in [
        ("只重呈现", [.1, .2, .2, .5], False, [.5, .9]),
        ("调整权重", [.5, .2, .2, .1], False, [.9, .5]),
        ("数字必过", [.1, .2, .2, .5], True, [.5, 0]),
    ]:
        reward = checks @ np.array(weights)
        if must_be_correct:
            reward *= checks[:, 0]
        np.testing.assert_allclose(reward, expected)
        print(name, "奖励", reward, "期望奖励对两项 logit 的梯度", policy_effect(reward))

    # 组内同时为零时，奖励没有方向。不能靠放大奖励恢复缺失的区别。
    np.testing.assert_allclose(policy_effect(np.zeros(2)), [0, 0])


if __name__ == "__main__":
    main()
