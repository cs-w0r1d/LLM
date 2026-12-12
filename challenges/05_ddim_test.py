"""用两种预测量做 DDIM 跨步采样的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_clean(s):
    """最后一步保留范围外的干净值，不能把样本截到 [−1,1]"""
    np.testing.assert_allclose(s.step([1.4, -2.4], [1., 0.], .36, 1.), [1., -4.])


def case_velocity(s):
    """速度预测和噪声预测对应同一条轨迹"""
    clean, eps = np.random.default_rng(18).normal(size=(2, 3, 4))
    x = .6*clean + .8*eps
    v = .6*eps - .8*clean
    expected = .8*clean + .6*eps
    for mode, pred in [("eps", eps), ("v", v)]:
        np.testing.assert_allclose(s.step(x, pred, .36, .64, mode), expected, atol=1e-12)


def case_composition(s):
    """完全准确的同一个噪声轨迹，分两步与直接跨步一致"""
    x = np.linspace(-1, 1, 7)
    noise = x[::-1].copy()
    midway = s.step(x, noise, .11, .42)
    np.testing.assert_allclose(s.step(midway, noise, .42, .89),
                               s.step(x, noise, .11, .89), atol=1e-12)


def case_noisy(s):
    """极低信号下，速度分支可直接用旋转逆变换还原 x₀"""
    got = s.step([1.], [-3.], 1e-30, 1., "v")
    np.testing.assert_allclose(got, [3.], atol=1e-12, rtol=0)


def case_bad_schedule(s):
    """拒绝倒向、零信号、未知预测类型和隐式广播"""
    for a, b in [(.5, .2), (0, 1), (.1, 1.2), (.2, .2)]:
        with np.testing.assert_raises(ValueError):
            s.step([1], [1], a, b)
    with np.testing.assert_raises(ValueError):
        s.step([1], [1], .1, .2, "x0")
    with np.testing.assert_raises(ValueError):
        s.step([1, 2], [1], .1, .2)
