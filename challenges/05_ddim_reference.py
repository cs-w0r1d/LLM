"""用两种预测量做 DDIM 跨步采样。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 05-ddim --reference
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
    if x.shape != pred.shape or not 0 < a < b <= 1:
        raise ValueError("预测须同形，累计信号功率须满足 0 < a < b ≤ 1")
    alpha, sigma = np.sqrt(a), np.sqrt(1 - a)
    if mode == "eps":
        noise = pred
        clean = (x - sigma * noise) / alpha
    elif mode == "v":
        clean = alpha * x - sigma * pred
        noise = sigma * x + alpha * pred
    else:
        raise ValueError("未知的预测类型")
    return np.sqrt(b) * clean + np.sqrt(1 - b) * noise
