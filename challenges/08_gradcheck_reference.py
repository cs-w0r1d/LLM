"""用中心差分核对反向传播。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 08-gradcheck --reference
"""
import numpy as np


def check(loss, gradient, x, directions, h=1e-5):
    """loss 接受形如 x 的浮点数组，返回一个标量。gradient 是 x 处待检验的梯度数组。

    directions 形状为 [M, *x.shape]，M≥1。输入数组有限，x 可以是任意秩。
    每个方向 d 只调用 loss 两次，用 x±h*d 做中心差分。原样保留 d 的长度。
    返回同为形状 [M] 的两个数组 (解析方向导数, 数值方向导数)。
    梯度或方向形状不合、loss 不是标量或 h 不是正有限数时抛 ValueError。
    禁止原地修改输入。不要因为发现梯度错误就抛异常，自测需要读取两组导数。
    """
    x = np.asarray(x, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    directions = np.asarray(directions, dtype=float)
    if gradient.shape != x.shape or not np.isfinite(h) or h <= 0:
        raise ValueError("检查梯度形状和步长")
    if directions.ndim != x.ndim+1 or not len(directions) or directions.shape[1:] != x.shape:
        raise ValueError("方向必须有一个额外的非空批次轴")
    analytic, numeric = [], []
    for direction in directions:
        analytic.append(np.sum(gradient * direction))
        plus = loss(x + h * direction)
        minus = loss(x - h * direction)
        if np.ndim(plus) or np.ndim(minus):
            raise ValueError("loss 必须返回标量")
        numeric.append((float(plus) - float(minus)) / (2*h))
    return np.asarray(analytic), np.asarray(numeric)
