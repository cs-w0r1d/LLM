"""穷举多线索阅读的可见性上限，并用二维门控记忆做一次别名冲突实验。"""
from itertools import combinations
from math import comb

import numpy as np


def coverage(n, width, needles=3):
    """阅读器只看最后 width 格，所有线索位置等可能，禁止凭空猜答案。"""
    if not (1 <= needles <= n and 0 <= width <= n):
        raise ValueError("线索数量或窗口宽度超出范围")
    positions = np.array(list(combinations(range(1, n + 1), needles)))
    visible = positions > n - width
    rates = np.array([visible.mean(), visible.any(1).mean(), visible.all(1).mean()])
    exact = [width / n, 1 - comb(n - width, needles) / comb(n, needles),
             comb(width, needles) / comb(n, needles)]
    np.testing.assert_allclose(rates, exact)
    return rates


def write(state, key, value, decay=1., strength=1.):
    """S 的行对应值维度，列对应键维度。单头门控 delta 更新，键取单位向量。"""
    if not np.isclose(key @ key, 1):
        raise ValueError("本例要求单位键")
    faded = decay * state
    return faded + strength * np.outer(value - faded @ key, key)


def main():
    for width in (0, 2, 4, 8, 12, 16):
        per_fact, some, all_found = coverage(16, width)
        print(f"末 {width:2d} 格  逐条 {per_fact:.1%}  至少一条 {some:.1%}  三条全有 {all_found:.1%}")
    np.testing.assert_allclose(coverage(16, 8), [.5, .9, .1])

    # 将标量 7 写到键 e1，再把 3 写到另一个键。看原来的 7 是否仍可读出。
    e1, e2 = np.eye(2)
    state = write(np.zeros((1, 2)), e1, np.array([7.]))
    for name, key, decay, strength, expected in [
        ("正交", e2, 1, 1, 7),
        ("重叠", (e1 + e2) / np.sqrt(2), 1, 1, 3.5 + 3 / np.sqrt(2)),
        ("相同", e1, 1, 1, 3),
        ("减半写入", e1, 1, .5, 5),
        ("正交但衰减", e2, .9, 1, 6.3),
    ]:
        updated = write(state, key, np.array([3.]), decay, strength)
        original = (updated @ e1).item()
        np.testing.assert_allclose(original, expected)
        if strength == 1:
            np.testing.assert_allclose(updated @ key, [3.])
        print(name, f"从第一个键读回 {original:.4f}")


if __name__ == "__main__":
    main()
