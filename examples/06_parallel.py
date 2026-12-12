"""用 NumPy 验证张量并行前后向、环形归约和因果注意力负载分配。"""

import numpy as np


def ring_sum(values):
    """每一行模拟一个进程，每轮沿环发送一个区段。"""
    ranks, width = values.shape
    assert width % ranks == 0
    blocks = values.reshape(ranks, ranks, -1).copy()
    i = np.arange(ranks)
    right = (i + 1) % ranks
    for t in range(ranks - 1):
        piece = (i - t) % ranks
        blocks[right, piece] += blocks[i, piece].copy()
    # 上一阶段结束时，第 i 卡持有区段 i+1 的完整和。
    np.testing.assert_allclose(blocks[i, right], values.sum(0).reshape(ranks, -1)[right])
    for t in range(ranks - 1):
        piece = (i + 1 - t) % ranks
        blocks[right, piece] = blocks[i, piece].copy()
    output = blocks.reshape(values.shape)
    expected = np.broadcast_to(values.sum(0), values.shape)
    np.testing.assert_allclose(output, expected)
    return output


def main():
    rng = np.random.default_rng(336)
    sample = np.arange(1, 17).reshape(4, 4)
    print("四卡归约后每卡持有", ring_sum(sample)[0])
    x = rng.normal(size=(6, 4))
    w1 = rng.normal(size=(4, 12))
    w2 = rng.normal(size=(12, 4))
    bias = np.arange(4, dtype=float)
    dy = rng.normal(size=(6, 4))
    h = x @ w1
    y = np.maximum(h, 0) @ w2 + bias
    dx = ((dy @ w2.T) * (h > 0)) @ w1.T
    for ranks in (1, 2, 3, 4):
        partial, gradients = [], []
        for a, b in zip(np.split(w1, ranks, axis=1), np.split(w2, ranks, axis=0)):
            local = x @ a
            partial.append((np.maximum(local, 0) @ b).ravel())
            gradients.append((((dy @ b.T) * (local > 0)) @ a.T).ravel())
        y_tp = ring_sum(np.stack(partial))[0].reshape(y.shape) + bias
        dx_tp = ring_sum(np.stack(gradients))[0].reshape(dx.shape)
        np.testing.assert_allclose(y_tp, y, atol=1e-12)
        np.testing.assert_allclose(dx_tp, dx, atol=1e-12)
        if ranks > 1:
            wrong_local = np.stack(partial).reshape(ranks, *y.shape) + bias
            wrong = ring_sum(wrong_local.reshape(ranks, -1))[0].reshape(y.shape)
            np.testing.assert_allclose((wrong - y).max(), 3 * (ranks - 1))
        print(f"TP={ranks}，输出和输入梯度的最大误差 "
              f"{abs(y_tp-y).max():.2e}、{abs(dx_tp-dx).max():.2e}")

    # 每个查询能看到自己及全部较早的键。
    work = np.arange(1, 17)
    contiguous = work.reshape(4, 4).sum(axis=1)
    chunks = work.reshape(8, 2).sum(axis=1)
    paired = chunks[:4] + chunks[:3:-1]
    np.testing.assert_array_equal(contiguous, [10, 26, 42, 58])
    np.testing.assert_array_equal(paired, [34] * 4)
    print("每卡合法配对数，连续切分", contiguous, "首尾配对", paired)


if __name__ == "__main__":
    main()
