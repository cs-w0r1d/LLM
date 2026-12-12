"""按问题编号计算组内优势。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 03-grpo
"""
import numpy as np


def advantages(ids, rewards, valid, ddof=0):
    """按问题分组算优势，并返回与输入一一对应的一维浮点数组。

    ids 是整数问题号，回答可能乱序。只用 valid 为真的回答，其他位置输出 0。
    组内标准差的方差分母为 N−ddof，ddof 只接受 0 或 1。
    有效组中 N≤ddof 或所有奖励相同时，输出 0；其余组用 max(std, 1e-8) 作分母。
    长度或维度不对、有效奖励非有限或 ddof 非法时抛 ValueError。无效奖励可为 NaN。
    """
    ids = np.asarray(ids)
    rewards = np.asarray(rewards, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    # TODO 约 14 行。先检查输入，再用问题号与有效标记共同生成布尔掩码。
    # 标准化后应将结果写回原始位置。不要将同题的回答视作必然连续。
    raise NotImplementedError("请实现 advantages")
