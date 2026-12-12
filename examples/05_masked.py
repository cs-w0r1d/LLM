"""精确边缘也会生成错误搭配。可直接运行，无需训练模型。"""

import numpy as np


def sample_pair(rounds, count, rng):
    # 0 表示 A，1 表示 B。训练数据仅有 AA 和 BB。
    reveal = rng.integers(0, rounds, size=(count, 2))
    first = rng.integers(0, 2, size=count)
    other = rng.integers(0, 2, size=count)
    # 同一轮同时揭示时两位置独立抽样，否则后揭示的条件分布是确定的。
    same = reveal[:, 0] == reveal[:, 1]
    second = np.where(same, other, first)
    return np.column_stack((first, second))


def main():
    rng = np.random.default_rng(336)
    for rounds in [1, 2, 4, 16, 64]:
        pairs = sample_pair(rounds, 200_000, rng)
        invalid = (pairs[:, 0] != pairs[:, 1]).mean()
        theory = 0.5 / rounds
        print(f"轮数={rounds:2} 非法搭配={invalid:.3%} 理论={theory:.3%}")
        np.testing.assert_allclose(pairs.mean(axis=0), 0.5, atol=0.005)
        assert abs(invalid - theory) < 0.004


if __name__ == "__main__":
    main()
