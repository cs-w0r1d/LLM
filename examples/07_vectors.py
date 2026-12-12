"""在二维单位圆上复现向量分桶漏检，并比较单正例与多正例的梯度。"""
import numpy as np


def vec(degrees):
    a = np.deg2rad(degrees)
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def main():
    q = vec(29)
    docs = vec([10, 31, 55, 90])
    centroids = vec([0, 60])
    buckets = (docs @ centroids.T).argmax(1)
    scores = docs @ q
    oracle = int(scores.argmax())
    print("分桶", buckets, "精确相似度", scores.round(4))
    for nprobe in (1, 2):
        probes = np.argsort(-(centroids @ q))[:nprobe]
        candidates = np.flatnonzero(np.isin(buckets, probes))
        found = candidates[scores[candidates].argmax()]
        print(f"探查 {nprobe} 桶，取回 {found}，精确第一名 {oracle}")
        assert found == (0 if nprobe == 1 else oracle)
    assert oracle == 1

    # 直接对三项相似度求导。多正例损失是负对数的正例总概率。
    s = np.array([.8, .8, .6])
    tau = .1
    for npos in (1, 2):
        def loss(x):
            z = x / tau
            return np.logaddexp.reduce(z) - np.logaddexp.reduce(z[:npos])
        z = s / tau
        gradient = np.exp(z - np.logaddexp.reduce(z))
        gradient[:npos] -= np.exp(z[:npos] - np.logaddexp.reduce(z[:npos]))
        gradient /= tau
        diff = [(loss(s + h) - loss(s - h)) / 2e-6 for h in 1e-6 * np.eye(3)]
        np.testing.assert_allclose(gradient, diff, atol=1e-8)
        print("正例数", npos, "损失", round(loss(s), 5), "梯度", gradient.round(4))


if __name__ == "__main__":
    main()
