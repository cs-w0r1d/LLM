"""按问题编号计算组内优势的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_group(s):
    """组号可能跳跃，重复问题的回答可能交错"""
    result = s.advantages([8, 2, 8, 2], [0, 11, 4, 3], [1]*4)
    np.testing.assert_allclose(result, [-1, 1, 1, -1])


def case_convention(s):
    """总体标准差与样本标准差不能混用"""
    args = ([3]*4, [1, 0, 0, 0], [1]*4)
    np.testing.assert_allclose(s.advantages(*args), np.array([3, -1, -1, -1])/np.sqrt(3))
    np.testing.assert_allclose(s.advantages(*args, ddof=1), [1.5, -.5, -.5, -.5])


def case_invalid_reward(s):
    """缺失奖励必须先排除，无效位置仍在原数组中"""
    args = ([2, 2, 2, 4], [1, np.nan, 2, np.inf])
    np.testing.assert_allclose(s.advantages(*args, [1, 0, 1, 0]), [-1, 0, 1, 0])
    with np.testing.assert_raises(ValueError):
        s.advantages(*args, [1, 1, 1, 0])


def case_empty(s):
    """完全无效、单条回答及等分组都不能产生 NaN"""
    args = ([7, 8, 8, 8, 9], [0, .1, .1, .1, 999], [1, 1, 1, 1, 0])
    np.testing.assert_array_equal(s.advantages(*args, ddof=1), np.zeros(5))
    np.testing.assert_array_equal(s.advantages([], [], []), np.empty(0))


def case_floor(s):
    """稳定项取下界，不能直接加进分母"""
    result = s.advantages([3, 3], [-5e-9, 5e-9], [1, 1])
    np.testing.assert_allclose(result, [-.5, .5])


def case_invalid(s):
    """拒绝长度不齐及非法 ddof"""
    with np.testing.assert_raises(ValueError):
        s.advantages([1], [1, 2], [1])
    with np.testing.assert_raises(ValueError):
        s.advantages([1], [1], [1], ddof=2)
