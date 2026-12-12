"""分块更新在线 softmax 与加权和。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 06-online --reference
"""
import numpy as np


def attend(chunks):
    """按流式分块计算 softmax(S) @ V，不拼整张分数表。

    chunks 是只能迭代一遍的非空数据流。每项 (scores, values) 为浮点数组，
    分别形如 [B,K] 与 [K,D]。B、D 固定，K 可以变化，均为正整数。
    分数已缩放，以 −∞ 表示被遮挡位置，其余有限。v 均有限。
    输出 [B,D]，某行从未读到有效键时输出零向量。
    每个块在下次迭代时可能被覆盖，除当前块外只允许保存 O(B*D) 状态。
    """
    maximum = None
    for scores, values in chunks:
        if maximum is None:
            rows = scores.shape[0]
            maximum = np.full((rows, 1), -np.inf)
            normalizer = np.zeros((rows, 1))
            total = np.zeros((rows, values.shape[1]))
        updated = np.maximum(maximum, scores.max(axis=1, keepdims=True))
        # 空行在临时基准 0 下贡献恰为零，保存的真实最大值仍为 −∞。
        anchor = np.where(np.isfinite(updated), updated, 0)
        scale = np.exp(maximum - anchor)
        block = np.exp(scores - anchor)
        total = total * scale + block @ values
        normalizer = normalizer * scale + block.sum(axis=1, keepdims=True)
        maximum = updated
    return total / np.where(normalizer > 0, normalizer, 1)
