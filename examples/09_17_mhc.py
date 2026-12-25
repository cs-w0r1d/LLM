"""mHC 的残差混合：核对行列和、信号衰减与写回边界。"""

import numpy as np


def sinkhorn(logits, rounds, eps=1e-6):
    """按 TileKernels 的顺序做近似归一化，行标输入流，列标输出流。"""
    if rounds < 1:
        raise ValueError("至少需要一轮归一化")
    x = np.exp(logits - logits.max(axis=-1, keepdims=True))
    x = x / x.sum(axis=-1, keepdims=True) + eps
    for step in range(rounds):
        if step:
            x /= x.sum(axis=-1, keepdims=True) + eps
        x /= x.sum(axis=-2, keepdims=True) + eps
    return x


def mix(streams, matrix):
    # 每个输入 i 把 matrix[i,j] 这份送到输出 j，沿 i 求和。
    return matrix.T @ streams


def main():
    streams = np.array([8., 0.])
    copy = np.array([[.75, .75], [.25, .25]])
    balanced = np.array([[.75, .25], [.25, .75]])
    np.testing.assert_allclose(mix(streams, copy), [6, 6])
    np.testing.assert_allclose(mix(streams, balanced), [6, 2])

    # 两路对称矩阵转置后不变。用非对称的三路轮换单独检验方向。
    cycle = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    np.testing.assert_array_equal(mix(np.array([2, 5, 7]), cycle), [7, 2, 5])

    state = streams.copy()
    for depth in range(1, 9):
        state = mix(state, balanced)
        assert np.isclose(state.sum(), 8)
        assert np.isclose(state[0] - state[1], 8 * .5**depth)
        if depth in (1, 2, 8):
            print(f"混合 {depth} 层，输出 {state}，两路差值 {state[0] - state[1]:.6f}")

    # 四路教学分数。一列被多行同时偏爱，有限轮归一化的两项误差不同。
    logits = np.array([[5., 1., 0., 0.], [5., 0., 1., 0.],
                       [5., 0., 0., 1.], [0., 0., 0., 4.]])
    for rounds in (1, 3, 10, 20, 100):
        matrix = sinkhorn(logits, rounds)
        row_err = np.max(np.abs(matrix.sum(axis=1) - 1))
        col_err = np.max(np.abs(matrix.sum(axis=0) - 1))
        print(f"{rounds:3d} 轮  最大行和偏差 {row_err:.3e}  最大列和偏差 {col_err:.3e}")
        assert (matrix >= 0).all() and col_err < 1e-4
        if rounds == 1:
            assert row_err > .1
            exact = sinkhorn(logits, rounds, eps=0)
            np.testing.assert_allclose(exact.sum(axis=0), 1, atol=1e-15, rtol=0)
    assert row_err < 2e-6
    np.testing.assert_allclose(sinkhorn(logits + 1000, 10), sinkhorn(logits, 10))

    # 打开子层路径。两路 pre 门均为 0.5，F 为恒等，两路 post 门均为 1。
    update = np.array([.5, .5]) @ streams
    full = mix(streams, balanced) + np.ones(2) * update
    np.testing.assert_allclose(full, [10, 6])
    print(f"加上写回后 {full}，总和 {full.sum():g}")


if __name__ == "__main__":
    main()
