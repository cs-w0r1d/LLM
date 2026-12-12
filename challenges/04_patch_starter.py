"""拆开并还原 ViT 图块。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 04-patch
"""
import numpy as np


def patchify(x, p):
    """[B,H,W,C] 转为 [B,N,p*p*C]，p 是整数正方形边长。保持数据类型。

    块按行优先，块内按行、列、通道排布。所有轴须为正，高宽须能整除块长。
    两个函数对输入维度或尺寸错误都抛 ValueError。不填充，也不裁切。
    """
    x = np.asarray(x)
    # TODO 约 6 行。检查尺寸，拆开块号和块内坐标，再调整轴顺序。
    raise NotImplementedError("请实现 patchify")


def unpatchify(tokens, p, height, width):
    """从 [B, N, p*p*C] 恢复指定高宽。尺寸、块数或通道数不合法抛 ValueError。"""
    tokens = np.asarray(tokens)
    # TODO 约 9 行。从最后一轴还原通道数，执行前面重排的逆变换。
    raise NotImplementedError("请实现 unpatchify")
