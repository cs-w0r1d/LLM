"""验证 GAE 的终止处理、PPO 裁剪方向和单个提示下的组内优势。"""
import numpy as np


def gae(reward, value, terminated, gamma=1.0, lam=0.95):
    """一段连续轨迹，value 最后一项用于截断时的 bootstrap。"""
    assert len(value) == len(reward) + 1 and len(terminated) == len(reward)
    adv = np.zeros(len(reward))
    carry = 0.0
    for t in reversed(range(len(reward))):
        cont = 1 - int(terminated[t])
        delta = reward[t] + gamma * cont * value[t + 1] - value[t]
        carry = delta + gamma * lam * cont * carry
        adv[t] = carry
    return adv


def clipped(ratio, adv, eps=0.2):
    return np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)


def group_advantage(scores):
    scores = np.array(scores, dtype=float)
    return (scores - scores.mean()) / max(scores.std(), 1e-8)


if __name__ == "__main__":
    a = gae([0, 1], [0.4, 0.6, 9], [False, True])
    assert np.allclose(a, [0.58, 0.4])
    assert np.allclose(gae([0, 1], [0.4, 0.6, 9], [False, True], lam=1), [0.6, 0.4])
    assert np.allclose(gae([0], [0.4, 0.6], [False]), [0.2])
    terms = clipped(np.array([1.4, 1.4, 0.6, 0.6]), np.array([1, -1, 1, -1]))
    assert np.allclose(terms, [1.2, -1.4, 0.6, -0.8])
    g = group_advantage([1, 0, 0, 0])
    assert np.isclose(g.mean(), 0) and np.isclose(g.std(), 1)
    assert np.allclose(group_advantage([1, 1, 1, 1]), 0)
    print("GAE", a, "裁剪目标", terms, "组内优势", g.round(4))
