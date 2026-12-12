"""独立二分类采样的精确概率。"""
from math import comb, isclose


def compare(p, n):
    if n <= 0 or n % 2 == 0 or not 0 <= p <= 1:
        raise ValueError("请指定正奇数样本数与合法概率")
    oracle = 1 - (1 - p) ** n
    vote = sum(comb(n, k) * p**k * (1 - p)**(n-k) for k in range(n//2 + 1, n+1))
    assert vote <= oracle + 1e-12
    return oracle, vote


if __name__ == "__main__":
    for p in (0.4, 0.6):
        for n in (1, 3, 9, 31):
            oracle, vote = compare(p, n)
            print(f"p={p} n={n:2d} 至少一条正确={oracle:.5f} 多数票正确={vote:.5f}")
    assert isclose(compare(0.6, 3)[0], 0.936)
    assert isclose(compare(0.6, 3)[1], 0.648)
    assert compare(0.4, 31)[1] < 0.4 < 0.6 < compare(0.6, 31)[1]
