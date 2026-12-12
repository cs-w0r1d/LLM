"""由雅可比矩阵算两种方向乘积，用中心差分检查线性层、共享偏置和梯度累加。"""
import numpy as np


def center(fn, x, direction, h=1e-5):
    return (fn(x + h * direction) - fn(x - h * direction)) / (2 * h)


def jacobian_demo():
    def f(p):
        x, y = p
        return np.array([x * y, x**2, x + y])

    point = np.array([2., 3.])
    target = np.array([5., 6., 2.])
    delta = f(point) - target
    jac = np.array([[3., 2.], [4., 0.], [1., 1.]])
    direction = np.array([1., -1.])

    def loss(p):
        return np.sum((f(p) - target)**2) / 2

    jvp = jac @ direction
    vjp = jac.T @ delta
    np.testing.assert_allclose(center(f, point, direction), jvp, atol=1e-8)
    np.testing.assert_allclose(vjp, [-2., 5.])
    assert np.isclose(jvp @ delta, direction @ vjp)
    assert np.isclose(center(loss, point, direction), -7.)
    print("初始损失", loss(point), "Jv", jvp, "J 转置乘上游梯度", vjp)
    for h in (1e-1, 1e-3, 1e-5, 1e-12):
        print(f"h={h:g} 方向导数估计 {center(loss, point, direction, h):.10f}")


def layer_demo():
    x = np.array([[1., 2.], [3., 4.]])
    w = np.array([[1., -1.], [2., 0.]])
    b = np.array([1., 2.])
    target = np.array([[5., 3.], [9., -5.]])
    grad = x @ w + b - target
    dx, dw, db = grad @ w.T, x.T @ grad, grad.sum(axis=0)

    def loss(inputs, weight, bias):
        return np.sum((inputs @ weight + bias - target)**2) / 2

    def check(fn, value, expected):
        result = np.empty_like(value)
        for i in np.ndindex(value.shape):
            e = np.zeros_like(value)
            e[i] = 1
            result[i] = center(fn, value, e)
        np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-8)

    check(lambda z: loss(z, w, b), x, dx)
    check(lambda z: loss(x, z, b), w, dw)
    check(lambda z: loss(x, w, z), b, db)
    print("dX", dx.tolist(), "dW", dw.tolist(), "db", db.tolist())
    assert (x @ grad).shape == dw.shape and not np.allclose(x @ grad, dw)
    assert not np.allclose(grad.mean(axis=0), db)


if __name__ == "__main__":
    jacobian_demo()
    layer_demo()
