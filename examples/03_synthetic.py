"""审计合成数据的谱系泄漏、筛选放大与定额采样，区分保留数量和原题覆盖。"""
import numpy as np


def ancestry_split():
    roots = np.repeat(np.arange(100), 5)  # 每道种子生成五个改写，连续存储
    by_row = np.arange(len(roots)) % 5 == 0
    by_root = roots % 5 == 0
    for label, is_test, expected in [("按行", by_row, 100), ("按原题", by_root, 0)]:
        train_roots = np.unique(roots[~is_test])
        overlaps = np.isin(roots[is_test], train_roots).sum()
        print(label, "测试行数", is_test.sum(), "其中训练见过原题", overlaps)
        assert is_test.sum() == 100 and overlaps == expected


def retained_counts(counts):
    # 在两类中按固定的通过配额筛选。这是可手算的分布实验，未运行大模型。
    fractions = np.array([.8, .4])
    return counts * fractions


def main():
    ancestry_split()
    initial = np.array([500, 500])
    current = initial.copy()
    print("初始", current, f"难题占比 {current[1] / current.sum():.2%}")
    for t, expected_pass in enumerate([.6, 2 / 3], start=1):
        submitted = current.sum()
        current = retained_counts(current)
        pass_rate = current.sum() / submitted
        hard_share = current[1] / current.sum()
        print("第", t, "轮", current, f"通过率 {pass_rate:.2%}  难题占比 {hard_share:.2%}")
        np.testing.assert_allclose(pass_rate, expected_pass)
        np.testing.assert_allclose(hard_share, 1 / (1 + 2**t))
    two_rounds = current
    assert two_rounds.tolist() == [320, 80]

    # 两轮后再从保留池采样，限制只保留相同数量或重采样补足缺额。
    unique = int(min(two_rounds))
    weights = np.repeat([.5 / n for n in two_rounds], two_rounds.astype(int))
    ess = 1 / (weights @ weights)
    print(f"不重复均衡抽样至多 {2 * unique} 道，重加权的有效样本量 {ess:.1f}")
    assert np.isclose(ess, 256)
    assert np.isclose(weights[:320].sum(), .5)

    # 验证器接受正确候选的概率为 0.9，接受错误候选的概率为 0.1。
    for prior, expected in [(.8, 36/37), (.2, 9/13)]:
        true_kept, false_kept = .9 * prior, .1 * (1 - prior)
        precision = true_kept / (true_kept + false_kept)
        print(f"生成正确率 {prior:.0%}  保留率 {true_kept+false_kept:.0%}  通过后正确率 {precision:.2%}")
        assert np.isclose(precision, expected)


if __name__ == "__main__":
    main()
