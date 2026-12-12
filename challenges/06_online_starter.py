"""分块更新在线 softmax 与加权和。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 06-online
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
    # TODO 约 18 行。每行维护最大值、分母和未归一化的加权和。
    # 更新最大值时，把旧统计量和当前块移到相同的指数基准。
    # 特别处理连续几个块都没有可见键的情况。
    raise NotImplementedError("请实现 attend")
