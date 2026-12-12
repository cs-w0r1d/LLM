"""用穷举对照 CTC 前向递推。0 表示 blank，1、2 表示两个文字 token。"""
from itertools import product
import numpy as np


def collapse(path):
    # 先合并连续重复项，再去 blank。不能交换顺序。
    return tuple(x for i, x in enumerate(path)
                 if x != 0 and (i == 0 or x != path[i - 1]))


def brute_force(probs, target):
    n, k = probs.shape
    return sum(np.prod(probs[np.arange(n), path])
               for path in product(range(k), repeat=n)
               if collapse(path) == target)


def ctc_forward(probs, target):
    states = np.zeros(2 * len(target) + 1, dtype=int)
    states[1::2] = target
    prev = np.zeros(len(states))
    prev[0] = 1.0
    for step in probs:
        curr = np.zeros_like(prev)
        for j, token in enumerate(states):
            paths = prev[j]
            if j >= 1:
                paths += prev[j - 1]
            if j >= 2 and token != 0 and token != states[j - 2]:
                paths += prev[j - 2]
            curr[j] = step[token] * paths
        prev = curr
    return prev[-2:].sum()


def main():
    probs = np.array([[.1, .8, .1], [.7, .2, .1], [.1, .8, .1]])
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert collapse((1, 1, 0)) == (1,)
    assert collapse((1, 0, 1)) == (1, 1)
    assert ctc_forward(probs[:2], (1, 1)) == 0
    for target in [(), (1,), (1, 1), (1, 2), (2, 1)]:
        prob = ctc_forward(probs, target)
        np.testing.assert_allclose(prob, brute_force(probs, target))
        print(f"目标 {target}，概率 {prob:.3f}")
    np.testing.assert_allclose(ctc_forward(probs, (1, 1)), .448)


if __name__ == "__main__":
    main()
