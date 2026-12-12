"""按问题编号计算组内优势。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 03-grpo --reference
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
    if ids.ndim != 1 or ids.shape != rewards.shape or valid.shape != ids.shape:
        raise ValueError("需要三个等长的一维数组")
    if ddof not in (0, 1) or not np.isfinite(rewards[valid]).all():
        raise ValueError("检查标准差约定及有效奖励")
    out = np.zeros_like(rewards)
    for question in np.unique(ids[valid]):
        keep = (ids == question) & valid
        values = rewards[keep]
        if len(values) <= ddof or values.min() == values.max():
            continue
        scale = max(values.std(ddof=ddof), 1e-8)
        out[keep] = (values - values.mean()) / scale
    return out
