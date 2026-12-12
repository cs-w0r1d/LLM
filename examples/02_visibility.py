"""可见范围实验。用计数模型量出左右文提供的信息，比较候选答案的两种排序。"""
from collections import defaultdict
import numpy as np

# toy_data 的每行是一种（左边、缺失词、右边）组合和它出现的次数。
toy_data = [("我看见", "猫", "在叫", 3), ("我看见", "猫", "在飞", 1),
            ("我看见", "鸟", "在叫", 1), ("我看见", "鸟", "在飞", 3)]


def evaluate(with_right):
    def context(left, right):
        return (left, right) if with_right else (left,)

    counts = defaultdict(lambda: np.zeros(2))
    labels = {"猫": 0, "鸟": 1}
    for left, word, right, n in toy_data:
        counts[context(left, right)][labels[word]] += n
    # 在已知离散分布上求条件熵和最优分类正确率，不代表新文本泛化性能。
    total, nll, correct = 0, 0.0, 0
    for freq in counts.values():
        p = freq / freq.sum()
        nll -= freq @ np.log(p)
        correct += freq.max()
        total += freq.sum()
    return nll / total, correct / total


if __name__ == "__main__":
    left = evaluate(False)
    both = evaluate(True)
    np.testing.assert_allclose(left, [np.log(2), 0.5])
    np.testing.assert_allclose(both, [-0.75 * np.log(0.75) - 0.25 * np.log(0.25), 0.75])
    print("left NLL/accuracy:", np.round(left, 6))
    print("both NLL/accuracy:", np.round(both, 6))
    print(f"gain from right={left[0] - both[0]:.6f} nats")
    # 两个候选的首词不同，概率和不超过 1。约定不计 EOS。
    scores = [np.log([0.40]), np.log([0.50, 0.70])]
    sums = np.array([s.sum() for s in scores])
    means = np.array([s.mean() for s in scores])
    assert sums.argmax() == 0 and means.argmax() == 1
    print("candidate sums:", sums.round(5), "means:", means.round(5))
