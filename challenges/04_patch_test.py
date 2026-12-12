"""拆开并还原 ViT 图块的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
import numpy as np


def case_order(s):
    """同一行的相邻像素未必属于同一个块"""
    x = np.arange(8).reshape(1, 2, 4, 1)
    expected = np.array([[[0, 1, 4, 5], [2, 3, 6, 7]]])
    np.testing.assert_array_equal(s.patchify(x, 2), expected)


def case_channels(s):
    """可逆不足以证明顺序正确，另用逐块切片验证多通道顺序"""
    x = np.arange(2*4*6*3).reshape(2, 4, 6, 3)
    target = np.stack([x[:, i:i+2, j:j+2].reshape(2, -1)
                       for i in range(0, 4, 2) for j in range(0, 6, 2)], axis=1)
    np.testing.assert_array_equal(s.patchify(x, 2), target)
    np.testing.assert_array_equal(s.unpatchify(target, 2, 4, 6), x)


def case_roundtrip(s):
    """非连续数组、不同块长及像素类型都应原样还原"""
    x = np.arange(3*6*12, dtype=np.uint8).reshape(1, 6, 12, 3)[:, :, ::-1]
    for p in (1, 2, 3, 6):
        y = s.patchify(x, p)
        z = s.unpatchify(y, p, 6, 12)
        assert y.dtype == z.dtype == x.dtype
        np.testing.assert_array_equal(z, x)


def case_bad_image(s):
    """高宽无法整除、空轴、缺维和零块长均应报错"""
    for shape, p in [((1, 2, 3, 3), 2), ((1, 3, 2, 3), 2), ((1, 0, 4, 1), 1),
                     ((2, 4, 3), 2), ((1, 4, 4, 3), 0)]:
        with np.testing.assert_raises(ValueError):
            s.patchify(np.ones(shape), p)


def case_bad_tokens(s):
    """要分别核对图块数量和每个图块的宽度"""
    for shape, h, w in [((2, 3, 4), 4, 4), ((1, 3, 5), 2, 6), ((1, 1, 4), 3, 2)]:
        with np.testing.assert_raises(ValueError):
            s.unpatchify(np.ones(shape), 2, h, w)
