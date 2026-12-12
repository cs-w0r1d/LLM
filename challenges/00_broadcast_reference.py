"""把广播后的梯度还原到原形状。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 00-broadcast --reference
"""
import numpy as np


def unbroadcast(grad, shape):
    """输入 grad 是广播后结果的梯度，shape 是原张量形状元组。

    返回与 shape 完全一致的梯度数组，保留原有长度为 1 的轴。
    标量形状为 ()，空轴长度可以为 0。不合法的广播关系抛 ValueError。
    例如 grad 为形状 (2, 3) 的全 1，shape 为 (1, 3)，返回 [[2, 2, 2]]。
    """
    grad = np.asarray(grad, dtype=float)
    if len(shape) > grad.ndim:
        raise ValueError("原张量不能比广播结果多轴")
    padded = (1,) * (grad.ndim - len(shape)) + shape
    axes = []
    for axis, (source, target) in enumerate(zip(padded, grad.shape)):
        if source == 1:
            axes.append(axis)
        elif source != target:
            raise ValueError(f"轴 {axis} 的长度不符合广播条件")
    return grad.sum(axis=tuple(axes), keepdims=True).reshape(shape)
