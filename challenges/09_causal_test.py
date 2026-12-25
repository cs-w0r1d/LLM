"""因果 Top-k 的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_boundary(s):
    """当前词元刚好写完一组时即可选它，前一个位置仍不可选"""
    scores = np.tile([2, 5, 9], (7, 1))
    actual = s.causal_topk(scores, [0, 3, 4, 7, 8, 11, 12], 4, 1)
    np.testing.assert_array_equal(actual, [[-1], [-1], [1], [1], [2], [2], [3]])


def case_future(s):
    """只改未来项，合法摘要不能被挤掉。保留下一次查询要用的原始分数"""
    scores = np.array([[2., 5., 9.], [2., 5., 0.]])
    original = scores.copy()
    np.testing.assert_array_equal(s.causal_topk(scores, [10, 10], 4, 1), [[2], [2]])
    np.testing.assert_array_equal(scores, original)
    np.testing.assert_array_equal(s.causal_topk(scores, [12, 12], 4, 1), [[3], [2]])


def case_ties(s):
    """分数全负也要排序，预算截在并列项中间时保留较小组号"""
    scores = [[-9, -5, -5, -5], [-2, -2, -1, -1]]
    actual = s.causal_topk(scores, [12, 9], 3, 2)
    np.testing.assert_array_equal(actual, [[2, 3], [3, 1]])


def case_precision(s):
    """降序不能让无符号零排到最大，也不能把相邻的大整数当成并列"""
    scores = np.array([[0, 2**53, 2**53 + 1, 0]], dtype=np.uint64)
    np.testing.assert_array_equal(s.causal_topk(scores, [4], 1, 3), [[3, 2, 1]])


def case_budget(s):
    """预算比表还宽时只补 -1，预算为零时仍保留二维形状"""
    scores = [[4, 7], [4, 7]]
    actual = s.causal_topk(scores, [3, 10], 2, 4)
    assert isinstance(actual, np.ndarray) and np.issubdtype(actual.dtype, np.integer)
    np.testing.assert_array_equal(actual, [[1, -1, -1, -1], [2, 1, -1, -1]])
    assert s.causal_topk(scores, [3, 10], 2, 0).shape == (2, 0)
    np.testing.assert_array_equal(s.causal_topk([[]], [3], 2, 1), [[-1]])


def case_mixed(s):
    """批量内各行有独立分数和不同长度，允许查询乱序"""
    rng = np.random.default_rng(18)
    scores = rng.integers(-3, 4, size=(31, 8))
    counts = rng.integers(0, 42, size=len(scores))
    expected = []
    for row, count in zip(scores, counts):
        choices = [j for j in range(1, 9) if j * 5 <= count]
        choices.sort(key=lambda j: (-row[j - 1], j))
        expected.append((choices + [-1] * 3)[:3])
    np.testing.assert_array_equal(s.causal_topk(scores, counts, 5, 3), expected)


def case_invalid(s):
    """形状、分数、计数、步长或预算错误时抛 ValueError"""
    for args in [
        ([1], [1], 1, 1), ([[1]], [[1]], 1, 1), ([[1]], [1, 2], 1, 1),
        ([[np.nan]], [1], 1, 1), ([[np.inf]], [1], 1, 1), ([[1j]], [1], 1, 1),
        ([[1]], [-1], 1, 1), ([[1]], [1.5], 1, 1),
        ([[1]], [1], 0, 1), ([[1]], [1], True, 1), ([[1]], [1], 1, -1),
        ([[1]], [1], 1, 0.5), ([[1]], [1], 1, False),
    ]:
        with np.testing.assert_raises(ValueError):
            s.causal_topk(*args)
