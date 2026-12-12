"""DiT 零初始化对照，追踪输出层、条件门与残差权重的梯度。"""

import numpy as np


def objective(params, x, c, target):
    """在单残差教学模型上，手写一次均方误差的前后向。"""
    out, gate, branch = params
    g = c @ gate
    f = np.tanh(x @ branch)
    h = x + g * f
    error = h @ out - target
    dh = error @ out.T / len(x)
    grads = (
        h.T @ error / len(x),
        c.T @ (dh * f),
        x.T @ (dh * g * (1 - f**2)),
    )
    return 0.5 * np.sum(error**2) / len(x), grads


def check_derivatives(params, batch):
    """用中心差分验证所有矩阵的每个元素，避免误把漏传梯度当成零门控。"""
    _, grads = objective(params, *batch)
    step = 1e-5
    for matrix, grad in zip(params, grads):
        approx = np.empty_like(matrix)
        for index in np.ndindex(matrix.shape):
            saved = matrix[index]
            matrix[index] = saved + step
            plus = objective(params, *batch)[0]
            matrix[index] = saved - step
            minus = objective(params, *batch)[0]
            matrix[index] = saved
            approx[index] = (plus - minus) / (2 * step)
        np.testing.assert_allclose(approx, grad, rtol=1e-6, atol=1e-9)


def main():
    rng = np.random.default_rng(909)
    batch = (rng.normal(size=(16, 4)), rng.normal(size=(16, 3)), rng.normal(size=(16, 2)))
    base = [rng.normal(0, 0.3, shape) for shape in [(4, 2), (3, 4), (4, 4)]]
    for name, zero_out, zero_gate, expected in [
        ("输出与门全零", True, True, [1, 2, 3]),
        ("仅门全零", False, True, [1, 1, 2]),
        ("均随机", False, False, [1, 1, 1]),
    ]:
        params = [p.copy() for p in base]
        if zero_out:
            params[0].fill(0.0)
        if zero_gate:
            params[1].fill(0.0)
        norms = []
        print(name, "步次、损失、梯度范数（输出层、条件门、残差分支）")
        for i in range(3):
            check_derivatives(params, batch)
            loss, grads = objective(params, *batch)
            norms.append([np.linalg.norm(g) for g in grads])
            print(i + 1, f"{loss:.6f}", *(f"{n:.8f}" for n in norms[-1]))
            for p, g in zip(params, grads):
                p -= 0.1 * g
        active = np.array(norms) > 1e-10
        assert active.any(axis=0).all()
        np.testing.assert_array_equal(active.argmax(axis=0) + 1, expected)


if __name__ == "__main__":
    main()
