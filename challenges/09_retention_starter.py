"""辨别论文中的两种相对保留率。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 09-retention
"""
import numpy as np


def retention(baseline, trial):
    """输入是同一任务顺序的两组非负有限分数。

    为处理零基线，本题将基线为零的任务单列，两个汇总只看基线为正的共同子集。
    返回 (逐题先求比再平均, 两列分别加总再求比, 排除的零基线任务下标列表)。
    比值采用小数，不乘 100，不裁到 1。不对基线加稳定项。
    非一维、形状不一致、分数非有限或为负、没有有效任务时均抛 ValueError。
    """
    baseline = np.asarray(baseline, dtype=float)
    trial = np.asarray(trial, dtype=float)
    # TODO 约 12 行。校验原始输入，将零基线标记在同一个掩码中。
    # 输出时保留被排除的下标，让读者看见改变了哪部分分母。
    raise NotImplementedError("请实现 retention")
