"""验证打包训练的损失、梯度和文档隔离。仅需 NumPy，使用单头因果注意力。"""
import numpy as np

rng = np.random.default_rng(7)
vocab = 16
E = rng.normal(size=(vocab, 8))
W = rng.normal(size=(8, vocab))
bos, eos = 0, 1


def evaluate(docs, isolate=True):
    tokens, labels, segments, positions = [], [], [], []
    for index, doc in enumerate(docs):
        tokens.extend([bos] + doc)
        labels.extend(doc + [eos])
        segments.extend([index] * (len(doc) + 1))
        positions.extend(range(len(doc) + 1))
    seg = np.array(segments)
    mask = np.tri(len(tokens), dtype=bool)
    if isolate:
        mask &= seg[:, None] == seg[None, :]
    # 故意使用绝对位置特征，让忘记重置位置的错误也能被测试捕获
    x = E[tokens] + np.sin(np.array(positions)[:, None] / np.arange(1, 9))
    score = np.where(mask, (x @ x.T) / np.sqrt(x.shape[1]), -np.inf)
    attn = np.exp(score - score.max(1, keepdims=True))
    h = (attn / attn.sum(1, keepdims=True)) @ x
    logits = h @ W
    shifted = logits - logits.max(1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    losses = -log_p[np.arange(len(tokens)), labels]
    dlogits = np.exp(log_p) - np.eye(vocab)[labels]
    return losses, h.T @ dlogits  # 对输出矩阵 W 的损失和梯度


if __name__ == "__main__":
    a, b = [5, 4, 2], [3, 9]
    la, ga = evaluate([a])
    lb, gb = evaluate([b])
    packed, grad = evaluate([a, b])
    leaked, _ = evaluate([a, b], isolate=False)
    np.testing.assert_allclose(packed, np.r_[la, lb], atol=1e-12)
    np.testing.assert_allclose(grad, ga + gb, atol=1e-12)
    assert len(packed) == 7
    assert not np.allclose(leaked[len(la):], lb)
    print("valid targets:", len(packed), "NLL/token:", round(packed.mean(), 6))
    print("max |gradient error|:", np.abs(grad - ga - gb).max())
    print("without isolation, max |B loss change|:", np.abs(leaked[len(la):] - lb).max())
