"""按相邻通道旋转查询与键的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_angle(s):
    """正负四分之一圈的方向与原地修改"""
    x = np.array([[[1., 0.]], [[0., 1.]]])
    old = x.copy()
    out = s.rotate(x, [np.pi/2, -np.pi/2])
    np.testing.assert_allclose(out, [[[0, 1]], [[1, 0]]], atol=1e-12)
    np.testing.assert_array_equal(x, old)


def case_frequency(s):
    """非默认基数下，每对通道使用不同频率"""
    x = np.arange(48.).reshape(3, 2, 8)
    y = s.rotate(x, [0, 2, 7], base=16)
    for t, pos in enumerate([0, 2, 7]):
        z = x[t, :, ::2] + 1j * x[t, :, 1::2]
        target = z * np.exp(1j * pos * np.array([1, .5, .25, .125]))
        np.testing.assert_allclose(y[t, :, ::2] + 1j*y[t, :, 1::2], target, atol=1e-12)


def case_inverse(s):
    """正转再反转必须还原原张量"""
    x = np.random.default_rng(7).normal(size=(5, 3, 6))
    positions = np.array([-2, -1, 0, 5, 999])
    y = s.rotate(s.rotate(x, positions), -positions)
    np.testing.assert_allclose(y, x, atol=1e-12)


def case_translation(s):
    """对查询和键共同平移位置，跨位置点积不变"""
    q, k = np.random.default_rng(3).normal(size=(2, 4, 2, 8))
    def scores(offset):
        p = np.arange(4) + offset
        return np.einsum("thd,shd->hts", s.rotate(q, p), s.rotate(k, p))
    np.testing.assert_allclose(scores(0), scores(101), atol=1e-11)


def case_invalid(s):
    """拒绝奇数通道、时间轴不齐和非法基数"""
    for d, p, base in [(3, [0], 10), (4, [0, 1], 10), (4, [0], 0), (4, [0], np.inf)]:
        with np.testing.assert_raises(ValueError):
            s.rotate(np.ones((1, 2, d)), p, base)
