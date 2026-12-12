"""分块更新在线 softmax 与加权和的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_weight(s):
    """两个块的输出不能直接取算术平均"""
    chunks = [(np.array([[0.]]), np.array([[3., 1.]])),
              (np.log([[9.]]), np.array([[1., 3.]]))]
    np.testing.assert_allclose(s.attend(iter(chunks)), [[1.2, 2.8]])


def case_mask(s):
    """前两块不可见、最后才可见与始终不可见都须处理"""
    scores = np.array([[-np.inf, -np.inf, -4000], [-np.inf]*3, [0, 0, -np.inf]])
    values = np.array([[1.], [5.], [-7.]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        y = s.attend((scores[:, i:i+1], values[i:i+1]) for i in range(3))
    np.testing.assert_allclose(y, [[-7.], [0.], [3.]])


def case_tiles(s):
    """不同块长均需对齐稠密参考，包含不完整尾块"""
    rng = np.random.default_rng(11)
    scores = rng.normal(size=(7, 23))
    scores[rng.random(scores.shape) < .3] = -np.inf
    values = rng.normal(size=(23, 5))
    expected = np.exp(scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)) @ values
    for k in [1, 4, 10, 46]:
        stream = ((scores[:, i:i+k], values[i:i+k]) for i in range(0, 23, k))
        np.testing.assert_allclose(s.attend(stream), expected, atol=1e-12, rtol=1e-10)


def case_large(s):
    """行最大值跃迁 2000 时保持稳定"""
    chunks = [(np.array([[t], [-t]]), np.array([[v]])) for t, v in
              [(-1000., 2.), (1000., 3.), (1000., 9.)]]
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(s.attend(iter(chunks)), [[6.], [2.]])


def case_reused_buffer(s):
    """数据流复用缓冲，保存块引用到最后才拼接会得到错误答案"""
    def stream():
        values = np.empty((2, 1))
        for i in range(4):
            values.fill(i)
            yield np.zeros((1, 2)), values
    np.testing.assert_allclose(s.attend(stream()), [[1.5]])
