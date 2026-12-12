"""用两种预测量做 DDIM 跨步采样。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 05-ddim
"""
import numpy as np


def step(x, pred, a, b, mode="eps"):
    """确定性 DDIM 一步。x 是当前样本，pred 是同形状模型预测，均为有限值。

    a、b 是当前与目标时刻的累计信号功率（标量），满足 0 < a < b ≤ 1。
    x = √a x₀ + √(1−a) ε。mode 取 "eps" 时直接预测 ε，取 "v" 时
    预测 √a ε − √(1−a) x₀。返回更干净的样本，不抽噪声也不截断。
    若形状、时间方向或预测类型错误，抛 ValueError。
    """
    x, pred = np.asarray(x, dtype=float), np.asarray(pred, dtype=float)
    # TODO 约 12 行。先根据 mode 得到 x₀ 与 ε，再按目标时刻的系数组合。
    # 终点 b=1 时应得到估计的干净样本。
    raise NotImplementedError("请实现 step")
