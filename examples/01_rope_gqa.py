"""验证 RoPE 平移不变性、分组查询和滑动窗口解码的缓存重编号。"""
import numpy as np


def rotate(x, positions):
    """x 的形状是 [位置, 头, 通道]。位置可负，用于整体平移已经旋转的键。"""
    d = x.shape[-1]
    assert d % 2 == 0
    phi = positions[:, None, None] * 10000.0 ** (-np.arange(0, d, 2) / d)
    c, s = np.cos(phi), np.sin(phi)
    x0, x1 = x[..., ::2], x[..., 1::2]
    return np.stack([x0*c - x1*s, x1*c + x0*s], axis=-1).reshape(x.shape)


def softmax(scores):
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def grouped(q, k, v, visible):
    """显式多出组内查询头这一轴，不复制 KV。"""
    n, heads, d = q.shape
    groups = k.shape[1]
    assert heads % groups == 0
    query = q.reshape(n, groups, heads // groups, d)
    scores = np.einsum("tgrd,sgd->grts", query, k) / np.sqrt(d)
    p = softmax(np.where(visible, scores, -np.inf))
    return np.einsum("grts,sgd->tgrd", p, v).reshape(n, heads, d)


def chunked(q, k, v, window, rebase):
    """按小块处理，同时保留最多 window-1 个历史键。"""
    saved_k, saved_v = k[:0], v[:0]
    outputs = []
    for start in range(0, len(q), 3):
        stop = min(start + 3, len(q))
        offset = len(saved_k)
        positions = offset + np.arange(stop - start)
        q_new = rotate(q[start:stop], positions)
        keys = np.concatenate([saved_k, rotate(k[start:stop], positions)])
        values = np.concatenate([saved_v, v[start:stop]])
        age = positions[:, None] - np.arange(len(keys))[None, :]
        outputs.append(grouped(q_new, keys, values, (0 <= age) & (age < window)))
        drop = max(0, len(keys) - (window - 1))
        saved_k, saved_v = keys[drop:], values[drop:]
        if rebase and drop:
            saved_k = rotate(saved_k, np.full(len(saved_k), -drop))
    return np.concatenate(outputs)


def main():
    rng = np.random.default_rng(336)
    t, h, g, d, window = 17, 6, 2, 8, 5
    q = rng.normal(size=(t, h, d))
    k, v = rng.normal(size=(2, t, g, d))
    pos = np.arange(t)
    qr, kr = rotate(q, pos), rotate(k, pos)
    age = pos[:, None] - pos[None, :]
    keep = (age >= 0) & (age < window)
    # 用复制头的朴素实现做参考。实际内核不应物化这些副本。
    repeated_k, repeated_v = [np.repeat(x, h // g, axis=1) for x in (kr, v)]
    scores = np.einsum("thd,shd->hts", qr, repeated_k) / np.sqrt(d)
    ref = np.einsum("hts,shd->thd", softmax(np.where(keep, scores, -np.inf)), repeated_v)
    for label, actual in [
        ("grouped", grouped(qr, kr, v, keep)),
        ("offset +100", grouped(rotate(q, pos + 100), rotate(k, pos + 100), v, keep)),
        ("rebased cache", chunked(q, k, v, window, True)),
    ]:
        np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
        print(f"{label}: max error={np.max(np.abs(actual-ref)):.2e}")
    wrong = chunked(q, k, v, window, False)
    err = np.max(np.abs(wrong - ref), axis=(1, 2))
    first = np.flatnonzero(err > 1e-8)[0]
    assert first == 6 and err.max() > 0.01
    print(f"stale positions: first mismatch={first}, max error={err.max():.5f}")
    print(f"KV bytes in float64: grouped={k.nbytes+v.nbytes}, repeated={repeated_k.nbytes+repeated_v.nbytes}")


if __name__ == "__main__":
    main()
