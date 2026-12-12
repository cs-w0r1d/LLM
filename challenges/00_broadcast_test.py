"""把广播后的梯度还原到原形状的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_singleton(s):
    """逐位置累加副本，上游梯度未必相等"""
    got = s.unbroadcast(np.arange(6).reshape(2, 3), (1, 3))
    np.testing.assert_array_equal(got, [[3, 5, 7]])


def case_axes(s):
    """前导批次和中间单例轴同时发生广播"""
    g = np.arange(120.).reshape(2, 3, 4, 5)
    expected = np.zeros((3, 1, 5))
    for b, t, i, j in np.ndindex(g.shape):
        expected[t, 0, j] += g[b, t, i, j]
    np.testing.assert_array_equal(s.unbroadcast(g, expected.shape), expected)


def case_scalar(s):
    """标量得到零维数组，保留已有的单例维度"""
    g = np.array([[3., -1.]])
    result = s.unbroadcast(g, ())
    assert np.shape(result) == () and result == 2
    np.testing.assert_array_equal(s.unbroadcast(g, (1, 2)), g)


def case_empty(s):
    """单例轴广播成空轴，反向梯度为零"""
    np.testing.assert_array_equal(s.unbroadcast(np.ones((0, 3)), (1, 3)), [[0, 0, 0]])


def case_invalid(s):
    """原形状和结果不兼容时应抛出 ValueError"""
    for shape in [(2, 2), (1, 2, 3), (-1, 3)]:
        with np.testing.assert_raises(ValueError):
            s.unbroadcast(np.ones((2, 3)), shape)
