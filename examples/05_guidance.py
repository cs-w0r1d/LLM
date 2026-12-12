"""在双分量高斯混合密度上验证 CFG 的分数公式，并检测拼批时条件错位。"""

import numpy as np


def log_components(x):
    # 两类等概率，条件密度分别为 N(-1,1) 和 N(1,1)，略去公共常数。
    left = -0.5 * (x + 1) ** 2
    right = -0.5 * (x - 1) ** 2
    unconditional = np.logaddexp(left, right) - np.log(2)
    return unconditional, right


def score(x, positive):
    # 两个分量的后验均值为 tanh(x)。positive=True 选取右侧条件。
    return np.where(positive, 1.0, np.tanh(x)) - x


def combine(uncond, cond, weight):
    return uncond + weight * (cond - uncond)


def main():
    x = np.linspace(-12, 12, 24001)
    dx = x[1] - x[0]
    log_u, log_c = log_components(x)
    print("引导系数  均值     标准差   右半区概率")
    positive_mass = []
    for w in (0, 1, 2, 4, 8):
        log_pdf = combine(log_u, log_c, w)
        expected = combine(score(x, False), score(x, True), w)
        numeric = (log_pdf[2:] - log_pdf[:-2]) / (2 * dx)
        np.testing.assert_allclose(numeric, expected[1:-1], atol=2e-6, rtol=0)
        # 用等距网格近似积分。边界质量可忽略，分子分母中的 dx 抵消。
        mass = np.exp(log_pdf - log_pdf.max())
        mass /= mass.sum()
        mean = mass @ x
        std = np.sqrt(mass @ ((x - mean) ** 2))
        pos = mass[x > 0].sum() + 0.5 * mass[x == 0].sum()
        print(f"{w:4}     {mean:.4f}   {std:.4f}   {pos:.4f}")
        positive_mass.append(pos)
        if w == 0:
            np.testing.assert_allclose([mean, std], [0, np.sqrt(2)], atol=1e-8)
        if w == 1:
            np.testing.assert_allclose([mean, std], [1, 1], atol=1e-8)
    assert np.all(np.diff(positive_mass) > 0)

    # 同一个状态应当得到一个空条件和一个正条件结果。
    samples = np.array([-1.0, 0.0, 1.5])
    labels = np.repeat([False, True], len(samples))
    reference = combine(score(samples, False), score(samples, True), 4)
    correct = np.split(score(np.tile(samples, 2), labels), 2)
    wrong = np.split(score(np.repeat(samples, 2), labels), 2)
    np.testing.assert_allclose(combine(*correct, 4), reference)
    error = np.max(np.abs(combine(*wrong, 4) - reference))
    assert error > 1.0
    print(f"交错复制却按半批拆分，最大分数偏差 {error:.4f}")


if __name__ == "__main__":
    main()
