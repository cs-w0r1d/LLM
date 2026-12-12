"""用中心差分验证语言模型输出层的梯度，依赖 NumPy。"""
import numpy as np


def cross_entropy(h, w, labels, valid):
    """h 为 [N,D]，w 为 [D,V]。被忽略的位置允许使用任意整数标签。"""
    h, labels = h[valid], labels[valid]
    if not len(labels):
        raise ValueError("没有可用于计算损失的标签")
    z = h @ w
    shifted = z - z.max(axis=-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    rows = np.arange(len(labels))
    loss = -logp[rows, labels].mean()
    grad = np.exp(logp)
    grad[rows, labels] -= 1
    return loss, h.T @ grad / len(labels)


def main():
    rng = np.random.default_rng(336)
    h = rng.normal(size=(5, 3))
    w = rng.normal(size=(3, 7))
    labels = np.array([3, 2, -100, 1, 2])
    valid = labels != -100
    loss, grad = cross_entropy(h, w, labels, valid)
    finite = np.zeros_like(w)
    eps = 1e-5
    for idx in np.ndindex(w.shape):
        delta = np.zeros_like(w)
        delta[idx] = eps
        plus = cross_entropy(h, w + delta, labels, valid)[0]
        minus = cross_entropy(h, w - delta, labels, valid)[0]
        finite[idx] = (plus - minus) / (2 * eps)
    np.testing.assert_allclose(grad, finite, rtol=1e-6, atol=1e-9)
    # 每一行 logits 加上相同常数，概率不变。这里常数为每个 h 的分量之和乘 1000。
    shifted_loss = cross_entropy(h, w + 1000, labels, valid)[0]
    np.testing.assert_allclose(shifted_loss, loss, atol=1e-10, rtol=0)
    print(f"loss={loss:.6f}, max gradient error={np.abs(grad - finite).max():.2e}")


if __name__ == "__main__":
    main()
