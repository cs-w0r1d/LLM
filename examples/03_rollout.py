"""从一次同题四答到下一轮采样。用 NumPy 模拟 TRL 的损失和权重交接，无需 vLLM。"""

import numpy as np


def prob(theta):
    """题目只有两种回答，logits 为 [0, theta]，第二种答对。"""
    return np.exp(-np.logaddexp(0., -theta))


def logps(theta, actions):
    # 第一列是被采样答案的 logprob。第二列必然生成 EOS，logprob 为 0。
    first = -np.logaddexp(0., (1 - 2 * actions) * theta)
    return np.column_stack((first, np.zeros_like(first)))


def advantages(scores):
    return (scores - scores.mean()) / (scores.std(ddof=1) + 1e-4)


def loss_and_grad(theta, actions, adv, old, sampled, total_tokens):
    """单卡、按词元裁剪、无 KL。old 和 sampled 都固定，只对 theta 求导。"""
    ratio = np.exp(logps(theta, actions) - old)
    correction = np.minimum(np.exp(old - sampled), 2.)
    gains = np.minimum(ratio * adv[:, None], np.clip(ratio, .8, 1.2) * adv[:, None])
    loss = -(correction * gains).sum() / total_tokens

    # 第一列对 theta 的 logprob 导数为 action - p，第二列为 0。
    r = ratio[:, 0]
    frozen = ((r > 1.2) & (adv > 0)) | ((r < .8) & (adv < 0))
    dlogp = np.where(frozen, 0., actions - prob(theta))
    grad = -(correction[:, 0] * r * adv * dlogp).sum() / total_tokens
    return loss, grad


def rollout_step():
    theta = -np.log(3.)
    # 固定随机数使每次运行都看到讲义里的一对三。
    actions = (np.random.default_rng(29).random(4) < prob(theta)).astype(int)
    answers = np.where(actions, "21", "20")
    np.testing.assert_array_equal(answers, ["21", "20", "20", "20"])
    adv = advantages((answers == "21").astype(float))
    np.testing.assert_allclose(adv, np.array([.75, -.25, -.25, -.25]) / .5001)
    np.testing.assert_array_equal(advantages(np.zeros(4)), np.zeros(4))
    print("10 + 11 答案", answers, "优势", adv.round(6))

    old = logps(theta, actions)
    sampled = old.copy()  # 本轮两端对齐
    total = old.size
    loss, grad = loss_and_grad(theta, actions, adv, old, sampled, total)
    assert np.isclose(loss, 0.) and np.isclose(grad, -adv[0] / 8)
    # 打乱时所有字段一起移动，两个微批共用完整生成批次的分母。
    micro = [loss_and_grad(theta, actions[i], adv[i], old[i], sampled[i], total)
             for i in (np.array([2, 0]), np.array([1, 3]))]
    np.testing.assert_allclose(np.sum(micro, axis=0), [loss, grad], atol=1e-12)
    # 跨过裁剪阈值后，只有部分 token 还传梯度。两边都做中心差分。
    for point in [theta, theta + .4]:
        step = 1e-5
        low, high = [loss_and_grad(x, actions, adv, old, sampled, total)[0]
                     for x in (point - step, point + step)]
        analytic = loss_and_grad(point, actions, adv, old, sampled, total)[1]
        np.testing.assert_allclose(analytic, (high - low) / (2 * step), atol=1e-9)
    updated = theta - grad  # 教学用 SGD，学习率 1
    print(f"loss={loss:.6f} 梯度={grad:.6f} 答对概率 {prob(theta):.6f} → {prob(updated):.6f}")
    assert prob(updated) > prob(theta)
    return theta, updated


def check_logprobs():
    # 同一词元的采样记录、训练端旧策略、当前策略。截断修正与策略裁剪分别检查。
    sampled, old, now = np.log([.05, .25, .275])
    correction = min(2., np.exp(old - sampled))
    ratio = np.exp(now - old)
    np.testing.assert_allclose([correction, ratio, correction * ratio], [2., 1.1, 2.2])
    print(f"正优势为 1 时，旧/采样修正 {correction:g}，当前/旧 {ratio:g}，乘积 {correction*ratio:g}")
    # 原始概率不一定等于采样分布中的概率。
    theta = -np.log(3.)
    raw, actual = prob(theta), prob(theta / .5)
    np.testing.assert_allclose([raw, actual, actual / raw], [.25, .1, .4])
    print(f"温度 0.5，原始概率 {raw:g}，实际概率 {actual:g}，错用原始值时修正系数 {actual/raw:g}")


def check_refresh(before, after):
    # 缓存一维前缀投影，模拟旧权重产生的状态。这里只演示依赖关系，不模拟 KV 内核。
    cache = {}

    def read(weight, prefix, state):
        if prefix not in state:
            state[prefix] = weight * 1.
        return prob(state[prefix])

    prefix = "10 + 11"
    baseline = read(before, prefix, cache)
    stale = read(after, prefix, cache)
    cold = read(after, prefix, {})
    assert stale == baseline and not np.isclose(stale, cold)
    cache.clear()
    fresh = read(after, prefix, cache)
    np.testing.assert_allclose(fresh, prob(after))
    print(f"旧缓存 {stale:.6f}，清理后 {fresh:.6f}，冷启动对照 {cold:.6f}")


if __name__ == "__main__":
    old_weight, new_weight = rollout_step()
    check_logprobs()
    check_refresh(old_weight, new_weight)
