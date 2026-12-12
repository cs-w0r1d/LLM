"""辨别论文中的两种相对保留率的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_weight(s):
    """总分比给基线较高的任务更多权重"""
    macro, pooled, excluded = s.retention([90, 10], [45, 10])
    np.testing.assert_allclose([macro, pooled], [.75, .55])
    assert excluded == []


def case_zero(s):
    """两种口径使用同一批任务，零基线的试验得分也要排除"""
    a, b, excluded = s.retention([0, 5, 0, 6], [30, 10, 0, 3])
    np.testing.assert_allclose([a, b], [1.25, 13/11])
    assert excluded == [0, 2]


def case_improvement(s):
    """正基线再小也不应自行加平滑或截断"""
    a, b, ids = s.retention([1e-12], [2e-12])
    assert ids == []
    np.testing.assert_allclose([a, b], [2., 2.])


def case_paper(s):
    """复算讲义中的六个任务，以展示值为准"""
    a, b, ids = s.retention([99.4, 92.1, 97., 27., 95.5, 26.1],
                            [70.9, 31.5, 47.5, 20., 67.3, 17.2])
    assert f"{a:.2%}" == "60.82%" and f"{b:.2%}" == "58.20%" and ids == []


def case_invalid(s):
    """没有合法分母时应明确提示，不能返回零或 NaN"""
    for a, b in [([], []), ([0], [1]), ([0, 1], [np.nan, 1]), ([1], [np.inf]),
                 ([1], [-1]), ([-1], [0]), ([1], [1, 2]), ([[1]], [[1]])]:
        with np.testing.assert_raises(ValueError):
            s.retention(a, b)
