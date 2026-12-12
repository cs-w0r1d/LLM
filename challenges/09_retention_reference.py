"""辨别论文中的两种相对保留率。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 09-retention --reference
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
    if baseline.ndim != 1 or trial.shape != baseline.shape:
        raise ValueError("需要等长的一维任务分数")
    for values in (baseline, trial):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("任务分数须为非负有限数")
    keep = baseline > 0
    if not keep.any():
        raise ValueError("没有可计算相对保留率的任务")
    reference, observed = baseline[keep], trial[keep]
    macro = (observed / reference).mean()
    pooled = observed.sum() / reference.sum()
    return float(macro), float(pooled), np.flatnonzero(~keep).tolist()
