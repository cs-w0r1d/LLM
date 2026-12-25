"""在已完成的压缩项里选 Top-k。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 09-causal --reference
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
    if scores.ndim != 2 or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all():
        raise ValueError("需要二维有限分数矩阵")
    if counts.shape != (len(scores),) or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any():
        raise ValueError("每条查询需要一个非负整数计数")
    for value in (stride, k):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("步长和预算必须为整数")
    if stride <= 0 or k < 0:
        raise ValueError("步长须为正，预算不可为负")

    result = np.full((len(scores), k), -1, dtype=int)
    for row, count in enumerate(counts):
        completed = int(count) // int(stride)
        # 保留原始精度。稳定降序不必给无符号整数取负，也不会合并相邻大整数。
        valid = scores[row, :completed]
        order = sorted(range(len(valid)), key=valid.__getitem__, reverse=True)[:k]
        result[row, :len(order)] = [i + 1 for i in order]
    return result
