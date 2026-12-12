"""把广播后的梯度还原到原形状。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 00-broadcast
"""
import numpy as np


def unbroadcast(grad, shape):
    """输入 grad 是广播后结果的梯度，shape 是原张量形状元组。

    返回与 shape 完全一致的梯度数组，保留原有长度为 1 的轴。
    标量形状为 ()，空轴长度可以为 0。不合法的广播关系抛 ValueError。
    例如 grad 为形状 (2, 3) 的全 1，shape 为 (1, 3)，返回 [[2, 2, 2]]。
    """
    grad = np.asarray(grad, dtype=float)
    # TODO 约 10 行。验证轴是否兼容，辨认新增的轴和发生复制的轴。
    # 聚合来自全部副本的梯度。不要把原本为 1 的轴也删掉。
    raise NotImplementedError("请实现 unbroadcast")
