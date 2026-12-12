"""从单位圆估计最大伸长率，比较两种矩阵更新，检验移动点云上的弱形式。"""
import numpy as np


def stretch():
    a = np.diag([3., 1.])
    angle = np.linspace(0, 2*np.pi, 360, endpoint=False)
    circle = np.stack([np.cos(angle), np.sin(angle)], axis=0)
    rot = np.array([[.6, -.8], [.8, .6]])
    for matrix in (a, rot @ a):
        u, sigma, vt = np.linalg.svd(matrix, full_matrices=False)
        lengths = np.linalg.norm(matrix @ circle, axis=0)
        np.testing.assert_allclose((u * sigma) @ vt, matrix, atol=1e-12)
        np.testing.assert_allclose(sigma, [3., 1.])
        np.testing.assert_allclose([lengths.max(), lengths.min()], sigma)
        print("奇异值", sigma, "谱范数", np.linalg.norm(matrix, ord=2))
        for direction in (matrix / sigma[0], u @ vt):
            assert np.isclose(np.linalg.norm(direction, ord=2), 1)
            print(f"一阶收益系数 {np.sum(matrix * direction):.6f}")


def transport():
    # 取四个等权重的粒子。每粒的速度就是初始坐标，随时间做匀速直线运动。
    z = np.array([-2., -1., 1., 2.])
    t, h = .5, 1e-5

    def at(time):
        return (1 + time) * z

    x = at(t)
    field = x / (1 + t)
    np.testing.assert_array_equal(z, field)
    for label, phi, derivative in [
        ("均值", lambda a: a, lambda a: np.ones_like(a)),
        ("二阶矩", lambda a: a**2, lambda a: 2*a),
        ("平滑权重", lambda a: np.exp(-a**2/2), lambda a: -a*np.exp(-a**2/2)),
    ]:
        left = (phi(at(t + h)).mean() - phi(at(t - h)).mean()) / (2*h)
        right = np.mean(derivative(x) * field)
        print(f"{label}的变化率  差分 {left:.6f}  速度场 {right:.6f}")
        assert np.isclose(left, right, atol=1e-8, rtol=1e-8)
    # 错把全部速度设为零仍能通过均值测试，但会漏掉扩散。
    assert np.isclose(field.mean(), 0)
    assert np.isclose(np.mean(2 * x * field), 7.5)


if __name__ == "__main__":
    stretch()
    transport()
