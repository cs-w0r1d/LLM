"""复算 Lost in Conversation 表 1 的汇总口径，随后做状态管理对照。"""
from itertools import permutations
import numpy as np

# 原表 DeepSeek-R1，按 Code / Database / Actions / Data-to-text / Math / Summary 排列。
full = np.array([99.4, 92.1, 97.0, 27.0, 95.5, 26.1])
concat = np.array([97.1, 89.9, 97.0, 36.7, 92.9, 24.4])
sharded = np.array([70.9, 31.5, 47.5, 20.0, 67.3, 17.2])
for mode, values in [('concat', concat), ('sharded', sharded)]:
    retention = np.mean(values/full)
    ratio_of_means = values.mean()/full.mean()
    print(f"{mode}: mean of ratios={retention:.2%}, ratio of means={ratio_of_means:.2%}")
    assert not np.isclose(retention, ratio_of_means)

# 合成约束满足问题。每个片段确定一位，默认猜 0。
# 为了隔离锁定假设这个因素，故意令旧策略不覆盖已经填入的猜测。
facts = [(0, 1), (1, 0), (2, 1), (3, 0)]
for locked in (True, False):
    correct = 0
    fields = 0
    for order in permutations(facts):
        state = {}
        for i, bit in order:
            if locked:
                state.setdefault(i, bit)
                for j in range(4):
                    state.setdefault(j, 0)
            else:
                state[i] = bit
        correct += int(state == dict(facts))
        fields += sum(state[j] == bit for j, bit in facts)
    print(f"locked={locked}: exact={correct}/24 fields={fields}/96")
    assert correct == (0 if locked else 24)
    assert fields == (60 if locked else 96)

# 教学用四格回放。四列分别是中性短、中性长、错误短、错误长。
# 两种排列的列和相同，但同一道题上的得失分布不同。
counts = np.array([86, 80, 78, 58])
aligned = np.arange(100)[:, None] < counts
rng = np.random.default_rng(336)
shuffled = np.stack([rng.permutation(col) for col in aligned.T], axis=1)
errors = []
for name, rows in [("aligned", aligned), ("shuffled", shuffled)]:
    np.testing.assert_array_equal(rows.sum(axis=0), counts)
    diff = rows @ np.array([-1, 1, 1, -1])
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    errors.append(se)
    print(f"{name}: interaction={diff.mean():.2%}, paired SE={se:.2%}")
    assert np.isclose(diff.mean(), .14)
assert errors[0] < errors[1]
