"""带缓存做一步分组查询注意力的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_empty(s):
    """首个位置只有一项可读，共享组应连续排列"""
    k = np.ones((2, 2))
    v = np.array([[2., 3.], [4., 5.]])
    empty = np.zeros((0, 2, 2))
    out, ks, vs = s.decode(np.ones((6, 2)), k, v, empty, empty)
    np.testing.assert_allclose(out, np.repeat(v, 3, axis=0))
    np.testing.assert_array_equal(ks, k[None])
    np.testing.assert_array_equal(vs, v[None])


def case_sequence(s):
    """逐步解码对照显式逐头计算，检查缓存形状与历史内容"""
    rng = np.random.default_rng(336)
    for h, g in [(4, 1), (6, 2), (3, 3)]:
        q = rng.normal(size=(7, h, 5))
        k, v = rng.normal(size=(2, 7, g, 5))
        ks, vs = k[:0], v[:0]
        for t in range(len(k)):
            out, ks, vs = s.decode(q[t], k[t], v[t], ks, vs)
            np.testing.assert_array_equal(ks, k[:t+1])
            np.testing.assert_array_equal(vs, v[:t+1])
            expected = []
            for j in range(h):
                group = j // (h // g)
                a = k[:t+1, group] @ q[t, j] / np.sqrt(5)
                expected.append(np.exp(a - np.logaddexp.reduce(a)) @ v[:t+1, group])
            np.testing.assert_allclose(out, expected, atol=1e-12)


def case_large(s):
    """极大正分数不能造成指数溢出"""
    x = np.array([[1000.]])
    out, _, _ = s.decode(x, x, np.array([[7.]]), -x[None], x[None])
    np.testing.assert_allclose(out, [[7.]])


def case_immutable(s):
    """不能修改已有缓存或当步输入"""
    args = [np.arange(12.).reshape(4, 3), np.ones((2, 3)), np.ones((2, 3)),
            np.ones((5, 2, 3)), np.ones((5, 2, 3))]
    saved = [arg.copy() for arg in args]
    s.decode(*args)
    for arg, original in zip(args, saved):
        np.testing.assert_array_equal(arg, original)


def case_shape(s):
    """查询头无法均分或缓存形状错误应明确拒绝"""
    x = np.ones((2, 3))
    for h, shape in [(3, (0, 2, 3)), (4, (0, 1, 3)), (4, (1, 2, 4))]:
        cache = np.empty(shape)
        with np.testing.assert_raises(ValueError):
            s.decode(np.ones((h, 3)), x, x, cache, cache)
