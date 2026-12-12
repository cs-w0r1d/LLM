"""手写单头因果注意力与 RMSNorm 的反向传播，用双精度中心差分逐项验算。"""
import numpy as np


def forward(x, gain, wq, wk, wv):
    """每行一个位置，不含偏置、位置编码、随机失活和输出投影。"""
    scale = np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)
    h = gain * (x / scale)
    q, k, v = h @ wq, h @ wk, h @ wv
    scores = q @ k.T / np.sqrt(q.shape[1])
    scores = np.where(np.tri(len(x), dtype=bool), scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = weights / weights.sum(axis=1, keepdims=True)
    return x + p @ v, (scale, h, q, k, v, p)


def backward(params, cache, grad):
    """grad 是损失对残差相加之后输出的导数。"""
    x, gain, wq, wk, wv = params
    scale, h, q, k, v, p = cache
    dv = p.T @ grad
    dp = grad @ v.T
    ds = p * (dp - np.sum(dp * p, axis=1, keepdims=True))
    dq = ds @ k / np.sqrt(q.shape[1])
    dk = ds.T @ q / np.sqrt(q.shape[1])
    dh = dq @ wq.T + dk @ wk.T + dv @ wv.T
    dgain = (dh * (x / scale)).sum(axis=0)
    u = dh * gain
    dx = grad + u / scale - x * np.mean(u * x, axis=1, keepdims=True) / scale**3
    return [dx, dgain, h.T @ dq, h.T @ dk, h.T @ dv], ds


def main():
    rng = np.random.default_rng(336)
    x = rng.normal(size=(5, 4))
    gain = np.array([1., 2., 0.5, 0.7])
    weights = [rng.normal(size=(4, k)) / 2 for k in [3, 3, 4]]
    params = [x, gain, *weights]
    target = rng.normal(size=x.shape)

    def loss():
        residual = forward(*params)[0] - target
        return 0.5 * np.sum(residual**2)

    out, cache = forward(*params)
    gradients, ds = backward(params, cache, out - target)
    np.testing.assert_allclose(ds.sum(axis=1), 0., atol=1e-12)
    assert np.count_nonzero(np.triu(ds, k=1)) == 0
    assert np.count_nonzero(ds[0]) == 0
    # 损失只依赖前两个输出时，后面的位置不能经注意力或跳跃连接收到梯度。
    subset = out - target
    subset[2:] = 0
    prefix_grad, _ = backward(params, cache, subset)
    np.testing.assert_array_equal(prefix_grad[0][2:], 0.)
    for name, arr, analytic in zip(["X", "gain", "Wq", "Wk", "Wv"], params, gradients):
        estimate = np.zeros_like(arr)
        eps = 1e-5
        for index in np.ndindex(arr.shape):
            old = arr[index]
            arr[index] = old + eps
            plus = loss()
            arr[index] = old - eps
            minus = loss()
            arr[index] = old
            estimate[index] = (plus - minus) / (2 * eps)
        err = np.max(np.abs(estimate - analytic))
        print(f"{name}: {arr.size} components, max error={err:.2e}")
        np.testing.assert_allclose(estimate, analytic, atol=1e-8, rtol=1e-6)
    print("Masked gradients are zero. Prefix gradients do not depend on future inputs.")


if __name__ == "__main__":
    main()
