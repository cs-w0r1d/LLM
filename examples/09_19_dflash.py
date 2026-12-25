"""DFlash 的前缀验收与 DFlash 2 的条件草稿概率，用小词表穷举。"""

from itertools import product

import numpy as np


def target(prefix):
    # 一字一个词元。对错误前缀也定义预测，模拟因果前向的每一行。
    return {"我": "爱", "我爱": "绿", "我爱红": "茶", "我爱绿": "豆"}.get(prefix, "。")


def verify(prefix, draft, remaining):
    """prefix 包含已确定的锚点。返回本轮新增词和下一轮开始前的缓存内容。"""
    assert remaining > 0 and prefix
    # 在真实系统中，这些预测来自同一次目标模型前向。
    predictions = [target(prefix + draft[:i]) for i in range(len(draft) + 1)]
    matches = np.equal(list(draft), predictions[:-1])
    accepted = int(np.cumprod(matches).sum())
    new = (draft[:accepted] + predictions[accepted])[:remaining]
    if "。" in new:
        new = new[:new.index("。") + 1]
    # 锚点已经送入目标模型，最末一个新词仍待送入。
    cached = (prefix + draft)[:len(prefix) + len(new) - 1]
    return new, cached


def check_prefix():
    new, cached = verify("我", "爱红茶", 4)
    assert (new, cached) == ("爱绿", "我爱")
    assert target(cached + new[-1]) == "豆"
    print(f"草稿=爱红茶  新增={new}  缓存={cached}  下一词={target(cached + new[-1])}")

    # 包括首词失配、全中、块内停止、预算在块内用尽。
    trials = 0
    for block in product("爱红绿茶豆。", repeat=3):
        for budget in range(1, 6):
            confirmed = "我"
            while len(confirmed) - 1 < budget and not confirmed.endswith("。"):
                left = budget - (len(confirmed) - 1)
                new, cached = verify(confirmed, "".join(block), left)
                confirmed += new
                assert cached == confirmed[:-1]
            assert confirmed == "我爱绿豆。"[:budget + 1]
            trials += 1
    print(f"贪心输出与缓存核对 {trials} 组通过")


def exact_step(p, actual, reported):
    """枚举各候选的接受与拒绝质量。故意允许传入错误的验收分布。"""
    # 没有提案概率的词不参与除法，但仍可由正残差补回。
    assert np.all(reported[actual > 0] > 0)
    ratio = np.divide(p, reported, out=np.zeros_like(p), where=reported > 0)
    retained = actual * np.minimum(1, ratio)
    residual = np.maximum(p - reported, 0)
    rejected = (actual - retained).sum()
    result = retained.copy()
    if rejected > 0:
        assert residual.sum() > 0
        result += rejected * residual / residual.sum()
    np.testing.assert_allclose(result.sum(), 1.0)
    return result, retained.sum()


def check_sampling():
    # 第一词红、绿各占一半，且提案与目标相同。第二词顺序为茶、豆、水。
    p = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]])
    # 模拟秩一选择器。先筛选，按前词修正，再在两名候选内部归一化。
    base = np.array([0.0, 0.0, -1.0])
    candidates = np.argsort(-base)[:2]
    prev = np.array([1.0, -1.0])
    following = np.array([1.0, -1.0, 0.0])
    scores = base[candidates] + np.outer(prev * np.log(3), following[candidates])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    conditional = np.zeros_like(p)
    conditional[:, candidates] = weights / weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(conditional, [[0.9, 0.1, 0], [0.1, 0.9, 0]])
    marginal = conditional.mean(axis=0)
    for first, row, q in zip("红绿", p, conditional):
        independent, a = exact_step(row, marginal, marginal)
        correct, b = exact_step(row, q, q)
        wrong, c = exact_step(row, q, marginal)
        np.testing.assert_allclose(independent, row)
        np.testing.assert_allclose(correct, row)
        np.testing.assert_allclose([a, b, c], [0.7, 0.8, 0.94])
        tv = np.abs(wrong - row).sum() / 2
        np.testing.assert_allclose(tv, 0.24)
        print(f"{first}后  正确={correct}  错用边缘分布={wrong}  总变差={tv:.2f}")
        # 有两个草稿位，第一位总是接受。耗时是假设值，单位为毫秒。
        independent_time, conditional_time = 2.4 / (2 + a), 2.6 / (2 + b)
        assert a < b and independent_time < conditional_time
        print(f"独立与条件提案：平均新增 {2+a:.2f} / {2+b:.2f}，"
              f"每词 {independent_time:.3f} / {conditional_time:.3f} 毫秒")
    equal, rate = exact_step(marginal, marginal, marginal)
    np.testing.assert_allclose(rate, 1)
    np.testing.assert_allclose(equal, marginal)


if __name__ == "__main__":
    check_prefix()
    check_sampling()
