"""用一维高斯模型验证 ELBO 缺口、重参数化梯度和后验拟合。"""

import numpy as np


X = 2.0  # z ~ N(0, 1)，给定 z 时，x ~ N(z, 1)


def exact_loss(params):
    """解析负 ELBO，参数依次为均值与对数方差。"""
    mu, logvar = params
    var = np.exp(logvar)
    nll = (np.log(2 * np.pi) + (X - mu) ** 2 + var) / 2
    kl_prior = (mu**2 + var - 1 - logvar) / 2
    return nll + kl_prior


def sampled_loss_and_grad(params, eps):
    mu, logvar = params
    std = np.exp(0.5 * logvar)
    z = mu + std * eps
    residual = z - X
    nll = (np.log(2 * np.pi) + np.mean(residual**2)) / 2
    kl_prior = (mu**2 + std**2 - 1 - logvar) / 2
    grad = np.array([
        np.mean(residual) + mu,
        np.mean(residual * std * eps) / 2 + (std**2 - 1) / 2,
    ])
    return nll + kl_prior, grad


def main():
    rng = np.random.default_rng(501)
    params = np.array([0.0, 0.0])
    eps = rng.normal(size=100_000)
    # 对照同一组噪声做中心差分，比较的是同一个随机目标。
    trial = np.array([0.3, -0.4])
    sampled, grad = sampled_loss_and_grad(trial, eps)
    delta = 1e-5
    numeric = [
        (sampled_loss_and_grad(trial + d, eps)[0]
         - sampled_loss_and_grad(trial - d, eps)[0]) / (2 * delta)
        for d in np.eye(2) * delta
    ]
    np.testing.assert_allclose(numeric, grad, atol=1e-8, rtol=0)
    np.testing.assert_allclose(sampled, exact_loss(trial), atol=0.02)
    print(f"中心差分最大误差 {np.max(np.abs(grad - numeric)):.2e}")

    # x 的方差为 2。负 ELBO 与负对数证据之间恰好相差后验 KL。
    evidence_nll = 0.5 * np.log(4 * np.pi) + X**2 / 4
    print("步数  均值   方差    负ELBO    后验KL")
    for step in range(201):
        mu, logvar = params
        var = np.exp(logvar)
        gap = exact_loss(params) - evidence_nll
        kl = 0.5 * (2 * var + 2 * (mu - X / 2) ** 2 - 1 - np.log(2 * var))
        np.testing.assert_allclose(gap, kl, atol=1e-12)
        if step in (0, 20, 200):
            print(f"{step:3}  {mu:.4f} {var:.4f}  {exact_loss(params):.5f}  {gap:.6f}")
        if step < 200:
            _, grad = sampled_loss_and_grad(params, rng.normal(size=4096))
            params -= 0.1 * grad
    assert gap < 0.001
    np.testing.assert_allclose([mu, var], [1.0, 0.5], atol=0.02)


if __name__ == "__main__":
    main()
