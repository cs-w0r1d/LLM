"""直接运行，比较对比损失的批次依赖、多正例与错配。仅需 NumPy。"""
import numpy as np


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def log_softmax(s):
    z = s - s.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def clip_loss(scores, matches):
    def ce(s, m):
        if not np.all(m.any(axis=1)):
            raise ValueError("每行至少要有一个正例")
        target = m / m.sum(axis=1, keepdims=True)
        return -(target * log_softmax(s)).sum(axis=1).mean()
    return (ce(scores, matches) + ce(scores.T, matches.T)) / 2


def sigmoid_terms(scores, matches):
    labels = np.where(matches, 1, -1)
    return np.logaddexp(0, -labels * scores)


def main():
    image = normalize(np.eye(3))
    text = normalize(np.array([[1, .2, 0], [0, 1, .1], [.1, 0, 1]]))
    scores = 10 * image @ text.T
    matches = np.eye(3, dtype=bool)
    good = clip_loss(scores, matches)
    bad = clip_loss(scores[:, [1, 2, 0]], matches)
    assert good < 0.001 and bad > 5
    print(f"CLIP 正确配对 {good:.6f}，错配 {bad:.6f}")

    # 添加一份完全重复的图文对，检查同一图文对在扩充前后的概率与损失项。
    ids = np.array([0, 1, 2, 0])
    s = scores[np.ix_(ids, ids)]
    multi = ids[:, None] == ids[None, :]
    diag = np.eye(4, dtype=bool)
    p0, p1 = [np.exp(log_softmax(x)[0, 0]) for x in [scores, s]]
    assert p0 > .99 and .49 < p1 < .5
    before = sigmoid_terms(scores - 5, matches)
    after = sigmoid_terms(s - 5, multi)
    np.testing.assert_allclose(before, after[:3, :3])
    assert sigmoid_terms(s - 5, diag)[0, 3] > 4
    assert after[0, 3] < .01
    print(f"加入重复项，CLIP 首对概率 {p0:.4f} → {p1:.4f}")
    print(f"Sigmoid 首对损失项保持 {before[0, 0]:.6f}")
    print(f"重复配对按负例/正例的损失项 {sigmoid_terms(s-5,diag)[0,3]:.4f} / {after[0,3]:.4f}")


if __name__ == "__main__":
    main()
