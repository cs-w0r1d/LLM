"""在已完成的压缩项里选 Top-k。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 09-causal
"""
import numpy as np


def causal_topk(scores, counts, stride, k):
    """scores 是 [查询数, 候选数] 的有限实数矩阵，列对应从 1 开始的组号。

    counts 是长度等于查询数的一维非负整数数组，给出各查询已读的有效词元数，
    含当前词元。第 j 组在读完第 j * stride 个词元时才可参与排名。
    只在表内已完成的组中按分数降序选取，分数相同则小组号优先。
    返回形状 [查询数, k] 的 NumPy 整数数组，右侧空位填 -1，不改写输入。
    stride 必须为正整数，k 为非负整数，均不接受布尔值。违反约定抛 ValueError。
    """
    scores = np.asarray(scores)
    counts = np.asarray(counts)
    # TODO 约 15 行。先校验，再按原始精度逐行处理。允许一行没有可读的组。
    raise NotImplementedError("请实现 causal_topk")
