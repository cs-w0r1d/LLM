"""在二元策略上分离候选来源与更新规则，计算一次梯度更新的精确期望。"""
from math import comb

import numpy as np


def study(p, q, group=8):
    """学生成功率 p，教师成功率 q，组大小 group。对各成功次数精确加权。"""
    if not 0 < p < 1 or not 0 < q < 1 or group < 2:
        raise ValueError("概率必须在开区间 (0,1)，组大小至少为 2")
    k = np.arange(group + 1)
    coefficient = np.array([comb(group, i) for i in k])

    def mass(rate):
        weights = coefficient * rate**k * (1 - rate)**(group - k)
        assert np.isclose(weights.sum(), 1)
        return weights

    student, teacher = mass(p), mass(q)
    signal = (k > 0) & (k < group)
    assert np.isclose(student[signal].sum(), 1 - (1-p)**group - p**group)
    # 对每个成功次数 k，显式构造一行成功/失败动作，算组内标准化优势。
    actions = (np.arange(group)[None, :] < k[:, None]).astype(float)
    centered = actions - actions.mean(axis=1, keepdims=True)
    advantages = centered / np.maximum(actions.std(axis=1, keepdims=True), 1e-8)
    grad_rl = (advantages * (actions - p)).mean(axis=1)
    assert np.allclose(grad_rl, np.sqrt((k/group) * (1-k/group)))
    # 两个 SFT 分支均为每题至多保留一个成功动作，没有则跳过。
    grad_sft = (k > 0) * (1 - p)
    active = np.array([student[signal].sum(), student[1:].sum(), teacher[1:].sum()])
    gradient = np.array([student @ grad_rl, student @ grad_sft, teacher @ grad_sft])
    assert np.allclose(gradient[1:], active[1:] * (1 - p))
    return active, gradient


if __name__ == "__main__":
    print("三列依次为学生组内 RL、学生筛选 SFT、教师筛选 SFT")
    for p in (0.01, 0.1, 0.5, 0.95):
        active, gradient = study(p, q=0.60)
        print(f"p={p:.2f} 有信号比例 {active.round(5)} 期望梯度 {gradient.round(5)}")
    same, same_grad = study(0.1, 0.1)
    assert np.isclose(same_grad[1], same_grad[2])
    assert study(0.01, 0.6)[1][2] > study(0.01, 0.6)[1][0]
    assert study(0.95, 0.6)[1][2] < study(0.95, 0.6)[1][0]
