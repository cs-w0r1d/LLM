"""一个提示、两条回答的 Bradley–Terry 拟合、KL 正则最优策略与 DPO 对照。"""
import numpy as np


def fit(beta, p_ref=0.25, wins=8, total=10):
    # 首条回答的胜率为 q。固定第二条的奖励为 0，首条的奖励为 r。
    q = wins / total
    if not 0 < q < 1 or not 0 < p_ref < 1 or beta <= 0:
        raise ValueError("需要有限最优解、正 beta 和完整的参考分布支持集")
    r = np.log(q / (1 - q))
    z_ref = np.log(p_ref / (1 - p_ref))
    sigmoid = lambda a: np.exp(-np.logaddexp(0.0, -a))
    exact_p = sigmoid(z_ref + r / beta)
    # DPO 参数 z 代表策略对两条回答的 log odds
    z = z_ref
    for _ in range(400):
        margin = beta * (z - z_ref)
        grad = beta * (sigmoid(margin) - q)
        z -= grad / (beta * beta)
    prob = sigmoid(z)
    assert np.isclose(prob, exact_p, atol=1e-10, rtol=0)
    loss = q * np.logaddexp(0, -margin) + (1 - q) * np.logaddexp(0, margin)
    assert np.isclose(loss, -q * np.log(q) - (1 - q) * np.log(1 - q))
    print(f"β={beta:g} 奖励差={r:.4f} DPO概率={prob:.4f} 解析概率={exact_p:.4f}")
    return prob


if __name__ == "__main__":
    p1, p2, p3 = [fit(b) for b in (0.5, 1.0, 2.0)]
    assert p1 > p2 > p3 > 0.25
    assert np.isclose(p2, 4 / 7)
