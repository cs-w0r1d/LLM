"""配对评测的自助法置信区间、精确 McNemar 检验与单位成功成本。"""
from math import comb, isclose
import numpy as np


def paired_accuracy(a, b, repeats=10000, seed=2026):
    """每一行代表一道相互独立的问题，a 与 b 顺序必须对齐。"""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or not a.size:
        raise ValueError("需要两个等长的非空向量")
    if not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()):
        raise ValueError("样本必须是成功或失败")
    delta = a.astype(float) - b.astype(float)
    winners_a, winners_b = (delta > 0).sum().item(), (delta < 0).sum().item()
    discordant = winners_a + winners_b
    # 零假设下，结果不同的问题由 A 获胜的条件概率为 1/2
    small = min(winners_a, winners_b)
    tail = sum(comb(discordant, i) for i in range(small + 1))
    p_value = min(1.0, (2 * tail) / 2**discordant)

    # 同时重新采样配对的行，即从差值向量中有放回抽样
    rng = np.random.default_rng(seed)
    dist = rng.choice(delta, size=(repeats, len(delta))).mean(axis=1)
    lo, hi = np.quantile(dist, [0.025, 0.975])
    return delta.mean(), lo, hi, p_value


def cost_per_success(input_counts, output_counts, passed):
    # 演示计价，每百万输入 token 1.5 元，每百万输出 token 6 元
    total = (1.5 * np.sum(input_counts) + 6 * np.sum(output_counts)) / 1_000_000
    successes = np.sum(passed)
    return total, total / successes if successes else float("inf")


def main():
    # 100 个虚构案例，依次为都成功、仅 A 成功、仅 B 成功、都失败
    a = np.array([1] * 61 + [1] * 14 + [0] * 6 + [0] * 19)
    b = np.array([1] * 61 + [0] * 14 + [1] * 6 + [0] * 19)
    d, lo, hi, p = paired_accuracy(a, b)
    assert isclose(d, 0.08) and isclose(p, 120920 / 2**20)
    assert lo <= 0 < d < hi
    assert paired_accuracy(a, a, repeats=100) == (0, 0, 0, 1)
    assert paired_accuracy(b, a)[-1] == p
    print(f"A {a.mean():.1%}，B {b.mean():.1%}，差 {d*100:.1f} 个百分点")
    print(f"配对 95% 区间 [{lo*100:.1f}, {hi*100:.1f}] 个百分点，双侧 p={p:.4f}")

    # 保持边际准确率不变，改变两个模型在哪些样本上同时出错。
    nested = np.arange(100) < 67
    # A 的前 75 项均为真，B 的全部成功都落在其中。
    nested_p = paired_accuracy(a, nested, repeats=500)[3]
    print(f"相同边际、仅八道翻转时 p={nested_p:.6f}")
    assert isclose(nested_p, 2 / 2**8)
    # 同一批问题被完全复制五次，逐行检验会把重复误认为额外证据。
    fake_p = paired_accuracy(np.repeat(a, 5), np.repeat(b, 5), repeats=500)[3]
    print(f"重复五次后错误地按行检验 p={fake_p:.7f}")
    assert fake_p < .001 < p

    costs = []
    for name, passed, out_length in [("A", a, 1000), ("B", b, 500)]:
        prompt_tokens = np.full(len(passed), 2000)
        output_tokens = np.full(len(passed), out_length)
        total, unit = cost_per_success(prompt_tokens, output_tokens, passed)
        costs.append(unit)
        print(f"{name} 总成本 {total:.3f} 元，每成功一题 {unit:.5f} 元")
    assert costs[0] > costs[1]


if __name__ == "__main__":
    main()
