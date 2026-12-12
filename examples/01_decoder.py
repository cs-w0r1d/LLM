"""NumPy 单层 Pre-RMSNorm 解码器。核对批量计算与增量解码，无需下载权重。"""
import numpy as np


def rmsnorm(x):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)


def rotate(x, offset):
    # x 的形状为 [序列, 头, 每头维度]，相邻两个维度组成一个旋转平面。
    d = x.shape[-1]
    pos = np.arange(offset, offset + len(x))[:, None, None]
    angle = pos * 10000.0 ** (-np.arange(0, d, 2) / d)
    a, b = x[..., ::2], x[..., 1::2]
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((a*c - b*s, a*s + b*c), axis=-1).reshape(x.shape)


class Decoder:
    def __init__(self, width=32, heads=4, ff=88, vocab=23):
        assert width % heads == 0 and (width // heads) % 2 == 0
        self.heads, self.d = heads, width // heads
        rng = np.random.default_rng(336)

        def weight(m, n):
            return rng.normal(size=(m, n)) / np.sqrt(m)

        self.embedding = weight(vocab, width)
        self.qkv = weight(width, 3 * width)
        self.out = weight(width, width)
        self.gate = weight(width, ff)
        self.up = weight(width, ff)
        self.down = weight(ff, width)

    def __call__(self, ids, cache=None):
        x = self.embedding[np.asarray(ids)]
        t = len(x)
        q, k, v = (rmsnorm(x) @ self.qkv).reshape(t, 3, self.heads, self.d).transpose(1, 0, 2, 3)
        offset = 0 if cache is None else len(cache[0])
        q, k = rotate(q, offset), rotate(k, offset)
        if cache is not None:
            k = np.concatenate((cache[0], k))
            v = np.concatenate((cache[1], v))
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(self.d)
        keep = np.arange(len(k))[None, :] <= offset + np.arange(t)[:, None]
        scores = np.where(keep, scores, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        mixed = np.einsum("hts,shd->thd", weights, v).reshape(t, -1)
        x = x + mixed @ self.out
        z = rmsnorm(x)
        g = z @ self.gate
        x = x + ((g / (1 + np.exp(-g))) * (z @ self.up)) @ self.down
        return rmsnorm(x) @ self.embedding.T, (k, v)


def main():
    model = Decoder()
    prompt = [7, 0, 1, 4, 9, 13, 5]
    ref, _ = model(prompt)
    changed, _ = model(prompt[:4] + [2, 3, 6])
    np.testing.assert_allclose(ref[:4], changed[:4], atol=1e-12, rtol=0)
    for chunks in ([3, 2, 2], [1] * len(prompt)):
        saved, pos, cache = [], 0, None
        for step in chunks:
            logits, cache = model(prompt[pos:pos+step], cache)
            saved.append(logits)
            pos += step
        actual = np.concatenate(saved)
        np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
        print(f"chunks={chunks}, max logit error={np.max(np.abs(ref - actual)):.2e}")


if __name__ == "__main__":
    main()
