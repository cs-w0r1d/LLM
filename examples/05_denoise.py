"""从零训练一维噪声预测网络，用 DDIM 从高斯噪声生成双峰分布。"""

import numpy as np


def train(rng, abar, steps=2500):
    # 参数按顺序存放，形状为 [3, 48]、[48]、[48, 1]、[1]。
    weights = [
        rng.normal(0, 0.6, (3, 48)),
        rng.normal(0, 0.3, 48),
        rng.normal(0, 0.15, (48, 1)),
        np.zeros(1),
    ]
    ema = [w.copy() for w in weights]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]

    def forward(xt, a, b):
        features = np.column_stack(np.broadcast_arrays(xt, a, b))
        hidden = np.tanh(features @ weights[0] + weights[1])
        return features, hidden, hidden @ weights[2] + weights[3]

    batch = 192
    for i in range(1, steps + 1):
        # 数据是两组中心分别为 -1.5 和 1.5、标准差为 0.2 的高斯。
        clean = rng.choice([-1.5, 1.5], batch) + 0.2 * rng.normal(size=batch)
        t = rng.integers(1, len(abar), batch)
        a, b = np.sqrt(abar[t]), np.sqrt(1 - abar[t])
        eps = rng.normal(size=batch)
        features, h, prediction = forward(a * clean + b * eps, a, b)
        error = prediction - eps[:, None]
        dy = 2 * error / batch
        dh = (dy @ weights[2].T) * (1 - h**2)
        gradients = [features.T @ dh, dh.sum(0), h.T @ dy, dy.sum(0)]
        for j, g in enumerate(gradients):
            first[j] = 0.9 * first[j] + 0.1 * g
            second[j] = 0.999 * second[j] + 0.001 * g**2
            m = first[j] / (1 - 0.9**i)
            v = second[j] / (1 - 0.999**i)
            weights[j] -= 0.005 * m / (np.sqrt(v) + 1e-8)
            ema[j] = 0.99 * ema[j] + 0.01 * weights[j]
        if i in (1, 500, steps):
            print(f"更新={i:4d} 当前批次 MSE={np.mean(error**2):.4f}")
    weights[:] = ema  # 推理时使用参数的指数移动平均
    return forward


def main():
    rng = np.random.default_rng(336)
    # 末端留小量信号，避免除以零。训练和推理用同一组时间嵌入。
    abar = np.cos(np.linspace(0.0, 1.54, 101)) ** 2
    forward = train(rng, abar)
    # 采样噪声独立于训练步数，便于公平比较不同配置。
    x = np.random.default_rng(2025).normal(size=2048)
    before = np.mean(np.abs(x) < 0.75)
    grid = np.arange(100, -1, -5)
    for t, s in zip(grid, grid[1:]):
        a, b = np.sqrt(abar[t]), np.sqrt(1 - abar[t])
        _, _, prediction = forward(x, a, b)
        eps = prediction[:, 0]
        x0 = (x - b * eps) / a
        x = np.sqrt(abar[s]) * x0 + np.sqrt(1 - abar[s]) * eps

    central = np.mean(np.abs(x) < 0.75)
    positive = np.mean(x > 0)
    print(f"中间区域占比 {before:.2%} → {central:.2%}，右峰占比 {positive:.2%}")
    print(f"平均绝对值={np.mean(np.abs(x)):.3f}，目标约为 1.5")
    assert np.isfinite(x).all()
    assert central < 0.15 and 0.3 < positive < 0.7
    assert abs(np.mean(np.abs(x)) - 1.5) < 0.25


if __name__ == "__main__":
    main()
