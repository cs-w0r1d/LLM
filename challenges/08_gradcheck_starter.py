"""用中心差分核对反向传播。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 08-gradcheck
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
    # TODO 约 15 行。核对形状，计算每个方向与梯度的内积。
    # 单独调用损失函数，沿同一方向正负扰动，取中心差分。
    raise NotImplementedError("请实现 check")
