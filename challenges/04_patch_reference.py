"""拆开并还原 ViT 图块。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 04-patch --reference
"""
import numpy as np


def patchify(x, p):
    """[B,H,W,C] 转为 [B,N,p*p*C]，p 是整数正方形边长。保持数据类型。

    块按行优先，块内按行、列、通道排布。所有轴须为正，高宽须能整除块长。
    两个函数对输入维度或尺寸错误都抛 ValueError。不填充，也不裁切。
    """
    x = np.asarray(x)
    if x.ndim != 4 or min(x.shape) <= 0 or p <= 0:
        raise ValueError("图像应为非空四维数组，块长应为正整数")
    b, h, w, c = x.shape
    if h % p or w % p:
        raise ValueError("高宽需为块长的整数倍")
    tiles = x.reshape(b, h // p, p, w // p, p, c)
    ordered = tiles.transpose(0, 1, 3, 2, 4, 5)
    return ordered.reshape(b, -1, p*p*c)


def unpatchify(tokens, p, height, width):
    """从 [B, N, p*p*C] 恢复指定高宽。尺寸、块数或通道数不合法抛 ValueError。"""
    tokens = np.asarray(tokens)
    if tokens.ndim != 3 or min(tokens.shape) <= 0 or min(height, width, p) <= 0:
        raise ValueError("需要三维非空序列和正尺寸")
    b, n, features = tokens.shape
    if height % p or width % p or features % (p*p):
        raise ValueError("指定尺寸不能还原完整的方块")
    rows, cols = height // p, width // p
    if rows * cols != n:
        raise ValueError("序列长度与块数不符")
    blocks = tokens.reshape(b, rows, cols, p, p, features // (p*p))
    return blocks.transpose(0, 1, 3, 2, 4, 5).reshape(b, height, width, -1)
