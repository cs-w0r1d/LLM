"""贪心验收与目标缓存回退的单元测试。参数 s 由 check.py 注入。"""
import numpy as np


def case_suffix(s):
    """首错之后的命中使用了错误前缀，既不能输出也不能写回缓存"""
    # 我爱红茶 → 我爱绿。草稿末位的“茶”在错误前缀下也会命中。
    prefix, draft, predictions = [1], [2, 3, 4], [2, 5, 4, 6]
    assert s.verify(prefix, draft, predictions, 4) == ([2, 5], [1, 2])
    assert (prefix, draft, predictions) == ([1], [2, 3, 4], [2, 5, 4, 6])


def case_bonus(s):
    """全中时取最后一行的额外词，空草稿也能前进一步"""
    assert s.verify([8, 7], [3, 3], [3, 3, 5], 9) == ([3, 3, 5], [8, 7, 3, 3])
    assert s.verify([4], [], [0], 2) == ([0], [4])


def case_first(s):
    """首词失配时只能提交纠正词，已确定的锚点不用再输出"""
    assert s.verify([8, 4], [1, 2], [4, 2, 3], 3) == ([4], [8, 4])


def case_budget(s):
    """预算截在命中区内或刚好为零时，缓存仍要给末位留出位置"""
    args = ([9, 7], [2, 4, 6], [2, 4, 6, 8])
    assert s.verify(*args, 2) == ([2, 4], [9, 7, 2])
    assert s.verify(*args, 0) == ([], [9])


def case_eos(s):
    """零也可以是结束符，保留首次出现的结束符并去掉其后的所有位置"""
    assert s.verify([8], [3, 0, 5], [3, 0, 5, 0], 4, eos=0) == ([3, 0], [8, 3])
    assert s.verify([8], [1], [0, 2], 2, eos=0) == ([0], [8])
    assert s.verify([8, 0], [], [2], 1, eos=0) == ([], [8])


def case_next_anchor(s):
    """第一轮的纠正词成为下一轮的锚点，第二轮缓存不能含已拒绝的词"""
    new, cache = s.verify([1, 2], [3, 4, 5], [3, 6, 7, 8], 4)
    assert (new, cache) == ([3, 6], [1, 2, 3])
    assert s.verify(cache + new[-1:], [7], [7, 8], 2) == ([7, 8], [1, 2, 3, 6, 7])


def case_invalid(s):
    """缺锚点、预测数不匹配或预算非法时要明确报错"""
    for args in [([], [], [1], 1), ([1], [2], [2], 0), ([1], [], [2, 3], 1),
                 ([1], [], [2], -1), ([1], [], [2], 1.5), ([1], [], [2], True)]:
        with np.testing.assert_raises(ValueError):
            s.verify(*args)
