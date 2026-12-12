"""MinHash 去重实验。对照真相似度、候选概率、精排结果和文档方向覆盖率。"""
from itertools import combinations
import numpy as np


def signature(sets, rows, rng):
    # 每行对全集做一次随机排列。多篇文章必须共享这个排列。
    universe = sorted(set().union(*sets))
    if not all(sets):
        raise ValueError("空集合应在预处理时分流")
    ranks = np.stack([rng.permutation(len(universe)) for _ in range(rows)])
    return np.stack([ranks[:, [t in doc for t in universe]].min(axis=1) for doc in sets])


def candidates(sig, bands):
    # 等长分组，只有组内每行都一致时才同桶
    buckets = {}
    for index, pieces in enumerate(sig.reshape(len(sig), bands, -1)):
        for band_id, values in enumerate(pieces):
            key = band_id, tuple(values)
            buckets.setdefault(key, []).append(index)
    return set(pair for ids in buckets.values() for pair in combinations(ids, 2))


def jaccard(a, b):
    return len(a & b) / len(a | b)


def simulate(a, b, trials=5000, seed=336):
    # 连续独立随机数的相对次序等价于均匀随机排列。
    # 并集中最小项属于交集时两签名相同。只生成该事件的指示量。
    similarity = jaccard(a, b)
    same = np.random.default_rng(seed).random((trials, 128)) < similarity
    for bands in (8, 16, 32):
        rows = 128 // bands
        theory = 1 - (1 - similarity ** rows) ** bands
        freq = same.reshape(trials, bands, rows).all(axis=2).any(axis=1).mean()
        assert abs(theory - freq) < 0.025
        print(f"J={similarity:.1f} b={bands:2d} r={rows:2d} theory={theory:.4f} sample={freq:.4f}")


if __name__ == "__main__":
    a, b, c = [set(range(i, i + 9)) for i in range(3)]
    assert jaccard(a, b) == jaccard(b, c) == 0.8
    assert jaccard(a, c) < 0.8
    docs = [a, b, c, set(range(100, 109)), a.copy()]
    pairs = candidates(signature(docs, 128, np.random.default_rng(17)), 32)
    edges = {(i, j) for i, j in pairs if jaccard(docs[i], docs[j]) >= 0.8}
    assert (0, 4) in edges and (0, 2) in pairs and (0, 2) not in edges
    assert (0, 1) in edges and (1, 2) in edges
    print("candidates", sorted(pairs), "verified", sorted(edges))
    simulate(a, b)
    simulate(a, set(range(3, 12)))
    page = set(range(900))
    assert jaccard(a, page) == 0.01 and len(a & page) / len(a) == 1
    print("short passage in page: J=0.01 coverage=1.00")
