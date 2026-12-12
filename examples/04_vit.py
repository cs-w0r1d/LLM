"""NumPy ViT 前向检验：分块、卷积等价性、位置与排列。运行 python3 examples/04_vit.py。"""
import numpy as np


def patchify(x, p):
    """NHWC -> B, N, p*p*C。顺序为从左到右、从上到下。"""
    b, h, w, c = x.shape
    if h % p or w % p:
        raise ValueError("实验要求高宽都是块长的倍数")
    axes = x.reshape(b, h // p, p, w // p, p, c)
    return axes.transpose(0, 1, 3, 2, 4, 5).reshape(b, -1, p * p * c)


def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)


def block(x, weights, heads=4):
    """省略偏置、dropout 和 LayerNorm 的可学参数。"""
    b, n, d = x.shape
    qkv, out, up, down = weights
    y = (layer_norm(x) @ qkv).reshape(b, n, 3, heads, d // heads)
    q, k, v = y.transpose(2, 0, 3, 1, 4)
    scores = q @ k.swapaxes(-2, -1) / np.sqrt(d // heads)
    a = np.exp(scores - scores.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    np.testing.assert_allclose(a.sum(-1), 1.0)
    z = x + (a @ v).transpose(0, 2, 1, 3).reshape(b, n, d) @ out
    u = layer_norm(z) @ up
    gelu = u * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u**3)))
    return z + gelu @ down


def main():
    rng = np.random.default_rng(42)
    p, d = 4, 32
    images = rng.normal(size=(2, 16, 24, 3))
    patches = patchify(images, p)
    assert patches.shape == (2, 24, 48)
    proj = rng.normal(size=(48, d)) / np.sqrt(48)
    tokens = patches @ proj
    # 深度学习框架中的无偏置 Conv2d 实际为互相关，采用非重叠窗口。
    kernel = proj.reshape(p, p, 3, d)
    conv = np.stack([
        np.einsum("bhwc,hwcd->bd", images[:, i:i+p, j:j+p], kernel)
        for i in range(0, 16, p) for j in range(0, 24, p)
    ], axis=1)
    np.testing.assert_allclose(tokens, conv, atol=1e-12)
    weights = [rng.normal(size=(a, b)) / np.sqrt(a) for a, b in
               ((d, 3*d), (d, d), (d, 4*d), (4*d, d))]
    cls = np.zeros((2, 1, d))
    x = np.concatenate([cls, tokens], axis=1)
    perm = np.r_[0, 1 + rng.permutation(24)]
    pos = rng.normal(size=(1, 25, d))
    # 一起移动内容和位置，只是重排 token，CLS 的读出保持不变。
    original = block(x + pos, weights)[:, 0]
    reordered = block((x + pos)[:, perm], weights)[:, 0]
    np.testing.assert_allclose(original, reordered, atol=1e-12)
    # 固定位置向量，打乱图块，图像内容变了。
    scrambled = block(x[:, perm] + pos, weights)[:, 0]
    assert not np.allclose(original, scrambled)
    print("Patch 投影与卷积一致，序列形状", x.shape)
    print("打乱图块后 CLS 的 L2 变化", round(float(np.linalg.norm(scrambled-original)), 4))


if __name__ == "__main__":
    main()
