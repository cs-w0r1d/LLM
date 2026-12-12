"""用中心差分核对反向传播的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_quadratic(s):
    """非单位方向、零方向和多维输入"""
    x = np.arange(6.).reshape(2, 3)
    old = x.copy()
    ds = np.stack([x, -2*x, np.zeros_like(x)])
    a, n = s.check(lambda p: np.sum(p*p), 2*x, x, ds)
    np.testing.assert_array_equal(a, [110, -220, 0])
    np.testing.assert_allclose(n, a, atol=1e-8, rtol=1e-8)
    np.testing.assert_array_equal(x, old)


def case_wrong_gradient(s):
    """只有一个探测方向时，恰好垂直的梯度错误会漏检"""
    a, n = s.check(lambda p: p[0] + p[1], [1., 4.], [8., 3.], np.eye(2))
    np.testing.assert_array_equal(a, [1., 4.])
    np.testing.assert_allclose(n, [1., 1.], atol=1e-8)


def case_central(s):
    """调用预算和给定步长都需遵守。三次函数的截断误差可解析"""
    calls = []
    def cubic(x):
        calls.append(float(x))
        return x**3
    a, n = s.check(cubic, 12., 2., [1., -2.], h=.1)
    assert len(calls) == 4, "两个方向只需四次损失求值"
    np.testing.assert_allclose(a, [12., -24.])
    np.testing.assert_allclose(n, [12.01, -24.08])


def case_bad_loss(s):
    """不能把向量损失静默求和"""
    with np.testing.assert_raises(ValueError):
        s.check(lambda p: p, [1., 2.], [1., 2.], [[1., 1.]])


def case_invalid(s):
    """拒绝隐式广播、空方向批次和非法步长"""
    for g, d, h in [([1], [[1, 2]], .1), ([1, 2], [[1]], .1),
                    ([1, 2], np.empty((0, 2)), .1), ([1, 2], [[1, 2]], 0)]:
        with np.testing.assert_raises(ValueError):
            s.check(np.sum, g, [1, 2], d, h)
