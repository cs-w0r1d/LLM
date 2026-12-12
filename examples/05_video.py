"""验证视频分块可逆性，用移动目标解释时空分解注意力的限制。"""

import numpy as np


def pack(x, patch):
    """输入布局为帧、高、宽、通道。输出保留三个块坐标供调试。"""
    t, h, w, c = x.shape
    pt, ph, pw = patch
    if t % pt or h % ph or w % pw:
        raise ValueError("分块前请先显式补齐边界")
    cells = x.reshape(t // pt, pt, h // ph, ph, w // pw, pw, c)
    return cells.transpose(0, 2, 4, 1, 3, 5, 6).reshape(
        t // pt, h // ph, w // pw, pt * ph * pw * c
    )


def unpack(tokens, patch):
    t, h, w, d = tokens.shape
    pt, ph, pw = patch
    cells = tokens.reshape(t, h, w, pt, ph, pw, d // (pt * ph * pw))
    return cells.transpose(0, 3, 1, 4, 2, 5, 6).reshape(t * pt, h * ph, w * pw, -1)


def main():
    x = np.arange(4 * 4 * 6 * 2).reshape(4, 4, 6, 2)
    patch = (2, 2, 3)
    tokens = pack(x, patch)
    assert tokens.shape == (2, 2, 2, 24)
    np.testing.assert_array_equal(tokens[0, 0, 0], x[:2, :2, :3].reshape(-1))
    np.testing.assert_array_equal(unpack(tokens, patch), x)
    mismatch = np.mean(tokens.reshape(x.shape) != x)
    assert mismatch > 0.5
    print(f"直接 reshape 的元素错位率 {mismatch:.2%}，正确往返误差为 0")

    # 单头、固定路由、无残差。两个目标都看第 0 帧，但需读不同的空间位置。
    # 输入是三个位置的独热特征，读出向量直接记录注意力落在哪个源位置。
    source = np.eye(3)
    desired = source[[0, 2]]
    joint = np.eye(3)[[0, 2]] @ source
    np.testing.assert_array_equal(joint, desired)

    # 先空间后时间时，同一源帧、同一输出位置只能产生一次空间摘要。
    # 最小化两个目标误差的共享摘要是二者平均，并可由合法注意力权重得到。
    spatial = np.array([[0.5, 0.0, 0.5]])
    temporal = np.ones((2, 1))
    factorized = temporal @ (spatial @ source)
    sse = np.sum((factorized - desired) ** 2)
    np.testing.assert_allclose(sse, 1.0)
    for weight in np.linspace(0, 1, 101):
        alternative = weight * source[0] + (1 - weight) * source[2]
        assert np.sum((alternative - desired) ** 2) >= sse - 1e-12
    print(f"联合路由的平方误差和 0，共享空间摘要的最小平方误差和 {sse:g}")

    t, n = 16, 1024
    dense, split = (t * n) ** 2, t * n**2 + n * t**2
    assert dense * 2 / 2**20 == 512
    print(f"每头分数存储量（FP16） {dense * 2 / 2**20:g} MiB 和 {split * 2 / 2**20:g} MiB")


if __name__ == "__main__":
    main()
