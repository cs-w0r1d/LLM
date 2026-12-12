"""用双循环验证 einsum，定位广播和多头重排中形状正确、内容错误的情形。"""
import numpy as np


def main():
    x = np.array([[1, 2, 3], [4, 5, 6]])
    w = np.array([[1, 2], [1, 0], [0, 1]])
    y = np.einsum("td,do->to", x, w)
    np.testing.assert_array_equal(y, [[3, 5], [9, 14]])
    np.testing.assert_array_equal(y, x @ w)
    print("逐位置投影", y.tolist())

    # 恰好 B == D，少写两个单例轴也能运行。
    tokens = np.ones((2, 3, 2))
    gain = np.array([2, 5])
    by_batch = tokens * gain[:, None, None]
    by_feature = tokens * gain
    assert by_batch.shape == by_feature.shape == tokens.shape
    np.testing.assert_array_equal(by_batch[:, 0], [[2, 2], [5, 5]])
    np.testing.assert_array_equal(by_feature[:, 0], [[2, 5], [2, 5]])
    print("首个位置，按样本与按特征", by_batch[:, 0].tolist(), by_feature[:, 0].tolist())

    # 每个位置四个数，拆成两个头，每个头两个数。
    packed = np.arange(12).reshape(1, 3, 4)
    split = packed.reshape(1, 3, 2, 2).transpose(0, 2, 1, 3)
    wrong = packed.reshape(1, 2, 3, 2)
    assert split.shape == wrong.shape
    np.testing.assert_array_equal(split[0, 0, 1], [4, 5])
    np.testing.assert_array_equal(wrong[0, 0, 1], [2, 3])
    np.testing.assert_array_equal(split.transpose(0, 2, 1, 3).reshape(packed.shape), packed)
    print("第一个头的第二个位置", split[0, 0, 1], "直接改形状得到", wrong[0, 0, 1])

    # 故意让 B、H、T、S、d 互不相等，以便及早发现轴错位。
    rng = np.random.default_rng(336)
    b, h, t, s, d = 2, 3, 4, 5, 6
    q = rng.normal(size=(b, h, t, d))
    k = rng.normal(size=(b, h, s, d))
    scores = np.einsum("bhtd,bhsd->bhts", q, k)
    direct = np.empty((b, h, t, s))
    for i in range(t):
        for j in range(s):
            direct[:, :, i, j] = (q[:, :, i] * k[:, :, j]).sum(axis=-1)
    np.testing.assert_allclose(scores, direct, atol=1e-12)
    np.testing.assert_allclose(scores, q @ k.swapaxes(-2, -1), atol=1e-12)
    print("未缩放的注意力分数", scores.shape, "最大误差", np.max(np.abs(scores - direct)))


if __name__ == "__main__":
    main()
