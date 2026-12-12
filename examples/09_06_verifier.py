"""模拟证明审查的漏检、误报和共享盲点，比较单次检查、重复检查和元验证。"""
from math import comb

import numpy as np


def binomial_tail(n, p, k):
    return sum(comb(n, i) * p**i * (1-p)**(n-i) for i in range(k, n+1))


def simulate(n, m, k, blind, seed=17, count=40000):
    """n 次查错，m 次复核，至少 k 条通过复核的意见才判错。"""
    rng = np.random.default_rng(seed)
    rates = []
    costs = []
    for flawed in (True, False):
        # 有错证明被指出的概率为 0.35，正确证明被误报的概率为 0.04。
        find = 0.35 if flawed else 0.04
        confirm = 0.85 if flawed else 0.10
        shared = blind if flawed else 0.0
        hits = rng.binomial(n, find, size=count)
        hits[rng.random(count) < shared] = 0
        # 每条意见独立复核 m 次，严格过半通过。m=0 表示直接采信。
        accept = binomial_tail(m, confirm, m // 2 + 1) if m else 1.0
        supported = rng.binomial(hits, accept)
        alarm = (supported >= k).mean()
        expected = (1 - shared) * binomial_tail(n, find * accept, k)
        assert abs(alarm - expected) < 0.01
        rates.append(1 - alarm if flawed else alarm)
        costs.append(n + m * hits.mean())
    return rates[0], rates[1], np.mean(costs)


if __name__ == "__main__":
    configs = [(1, 0, 1, 0), (8, 0, 1, 0), (8, 3, 1, 0),
               (8, 3, 2, 0), (32, 3, 2, 0), (32, 3, 2, 0.2)]
    results = []
    for cfg in configs:
        miss, false_alarm, cost = simulate(*cfg)
        results.append((miss, false_alarm, cost))
        print(f"{cfg} 漏检 {miss:.3%} 误报 {false_alarm:.3%} 平均调用 {cost:.2f}")
    assert results[1][1] > results[0][1] > results[2][1] > results[3][1]
    assert results[3][0] > results[2][0]
    assert results[5][0] > 0.18 and results[4][0] < 0.01
