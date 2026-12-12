"""按相邻通道旋转查询与键。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 01-rope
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
    # TODO 约 12 行。构造每个位置、每个通道对的 sin 和 cos。
    # 在所有头上共享角度，再按原顺序交错放回偶数和奇数通道。
    raise NotImplementedError("请实现 rotate")
