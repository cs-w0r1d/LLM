"""按相邻通道旋转查询与键。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 01-rope --reference
"""
import numpy as np


def rotate(x, positions, base=10000.0):
    """x 为 [T, H, D]，positions 为 [T]，每个位置可为负数。

    每个头的相邻通道 (2i, 2i+1) 逆时针旋转 positions[t] * base**(-2i/D)
    弧度。返回同形状数组，不修改输入。通道数必须为正偶数，base 有限且为正，
    形状或参数非法时抛 ValueError。
    """
    x = np.asarray(x, dtype=float)
    positions = np.asarray(positions, dtype=float)
    if x.ndim != 3 or positions.shape != (len(x),):
        raise ValueError("请核对 [T, H, D] 与 [T] 的时间轴")
    d = x.shape[-1]
    if d == 0 or d % 2 or not np.isfinite(base) or base <= 0:
        raise ValueError("通道数须为正偶数，基数须为有限正数")
    freq = base ** (-np.arange(0, d, 2) / d)
    angle = positions[:, None, None] * freq
    c, s = np.cos(angle), np.sin(angle)
    even, odd = x[..., ::2], x[..., 1::2]
    result = np.empty_like(x)
    result[..., ::2] = c * even - s * odd
    result[..., 1::2] = s * even + c * odd
    return result
