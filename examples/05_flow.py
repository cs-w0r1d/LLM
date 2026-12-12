"""在一维高斯目标上检验流匹配的条件均值和数值积分。"""

import numpy as np

MU, SIGMA = 2.0, 1.5


def velocity(y, t):
    variance = (1 - t) ** 2 + (t * SIGMA) ** 2
    slope = (t * SIGMA**2 - (1 - t)) / variance
    return MU + slope * (y - t * MU)


def solve(z, steps, heun=False):
    y = z.copy()
    dt = 1 / steps
    for i in range(steps):
        t = i * dt
        speed = velocity(y, t)
        predicted = y + dt * speed
        if heun:
            speed2 = velocity(predicted, t + dt)
            y += dt * (speed + speed2) / 2
        else:
            y = predicted
    return y


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def main():
    rng = np.random.default_rng(336)
    z = rng.normal(size=100_000)
    x = rng.normal(MU, SIGMA, size=z.shape)
    # 各时刻的最优速度都是 y 的仿射函数，直接用最小二乘拟合。
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = (1 - t) * z + t * x
        features = np.column_stack((y, np.ones_like(y)))
        weights = np.linalg.lstsq(features, x - z, rcond=None)[0]
        error = rmse(features @ weights, velocity(y, t))
        print(f"t={t:.2f} 回归与解析速度的 RMSE={error:.5f}")
        assert error < 0.03

    # 独立随机配对只用于训练，ODE 的精确终点由起始噪声唯一确定。
    z = rng.normal(size=4096)
    exact = MU + SIGMA * z
    np.testing.assert_allclose(solve(z, 1), MU, atol=1e-12)
    for budget in [8, 16, 32, 64]:
        first = rmse(solve(z, budget), exact)
        second = rmse(solve(z, budget // 2, heun=True), exact)
        print(f"NFE={budget:2d} Euler RMSE={first:.6f} Heun RMSE={second:.6f}")
        assert second < first
    assert second < 0.003


if __name__ == "__main__":
    main()
