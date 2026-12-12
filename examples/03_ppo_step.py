"""跟踪 PPO 的两步生成样本，从参考惩罚到 GAE、策略裁剪与梯度检查。"""
import numpy as np


def clipped_objective(log_ratio, advantage, epsilon=0.2):
    """按有效 token 平均的最大化目标，输入是相对旧策略的对数概率差。"""
    ratio = np.exp(log_ratio)
    bound = np.clip(ratio, 1-epsilon, 1+epsilon)
    return np.minimum(ratio * advantage, bound * advantage).mean()


def main():
    old = np.array([0.60, 0.50])
    ref = np.array([0.30, 0.625])
    current = np.array([0.78, 0.35])
    value = np.array([0.40, 1.25, 0.0])
    # 已采到的两个动作，第二个动作之后真实终止；此处不标准化优势。
    rewards = -0.2 * (np.log(old) - np.log(ref))
    rewards[-1] += 1.0
    delta = rewards + value[1:] - value[:-1]
    adv = delta.copy()
    adv[0] += 0.95 * adv[1]
    targets = value[:-1] + adv
    assert np.allclose(targets[1], rewards[1])
    assert np.allclose(targets[0], rewards[0] + .05*value[1] + .95*rewards[1])
    log_ratio = np.log(current) - np.log(old)
    assert np.allclose(np.exp(log_ratio), [1.3, .7])
    before = clipped_objective(np.zeros_like(log_ratio), adv)
    raw = np.mean(np.exp(log_ratio) * adv)
    after = clipped_objective(log_ratio, adv)
    assert before < after < raw

    # 固定优势，沿两个独立的 log ratio 坐标做中心差分。
    def diff(u):
        h = 1e-6
        return np.array([(clipped_objective(u+h*e, adv) -
                          clipped_objective(u-h*e, adv))/(2*h)
                         for e in np.eye(len(u))])

    assert np.allclose(diff(log_ratio), 0)
    reverse = np.log([.7, 1.3])
    assert np.allclose(diff(reverse), np.exp(reverse)*adv/2)
    assert np.allclose(diff(np.zeros(2)), adv/2)
    # 二元动作的完整分布 KL 与单个动作的对数比不相同。
    exact_kl = old*np.log(old/ref) + (1-old)*np.log((1-old)/(1-ref))
    assert np.all(exact_kl >= 0) and np.log(old[1]/ref[1]) < 0
    for label, values in [("奖励", rewards), ("时序差分", delta), ("优势", adv),
                          ("价值目标", targets), ("逐状态完整 KL", exact_kl)]:
        print(label, values.round(6))
    print(f"更新前 {before:.6f} 未裁剪 {raw:.6f} 裁剪后 {after:.6f}")
    print("当前方向梯度", diff(log_ratio), "反向变化梯度", diff(reverse).round(6))


if __name__ == "__main__":
    main()
