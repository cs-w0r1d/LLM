"""固定节点预算，比较草稿链、均衡树、按前缀概率展开的树。"""

from heapq import heappop, heappush

import numpy as np


def build(budget, mode, prob):
    # 字符串表示前缀。0 是草稿最倾向的下一词，1 是另一个候选。
    if mode == "chain":
        return {"0" * i for i in range(1, budget + 1)}
    tree = set()
    heap = [(-prob, "0"), (prob - 1, "1")]
    while len(tree) < budget:
        neg, path = heappop(heap)
        tree.add(path)
        heappush(heap, (neg * prob, path + "0"))
        heappush(heap, (neg * (1 - prob), path + "1"))
    return tree


def evaluate(paths, tree, p):
    accepted = np.zeros(len(paths), dtype=int)
    seen = np.zeros_like(paths, dtype=bool)
    expectation = 1.0
    for path in tree:
        assert len(path) == 1 or path[:-1] in tree
        depth = len(path)
        hit = (paths[:, :depth] == np.array(list(path), dtype=int)).all(axis=1)
        accepted += hit
        seen[hit, depth - 1] = True
        expectation += p ** path.count("0") * (1 - p) ** path.count("1")
    # 路径命中只能构成连续前缀；加一为目标模型确定的额外词。
    assert np.all(seen == (np.arange(paths.shape[1]) < accepted[:, None]))
    observed = accepted.mean() + 1
    assert abs(observed - expectation) < 0.025
    return observed, expectation


def main():
    rng = np.random.default_rng(336)
    budget = 8
    for p in (0.80, 0.50):
        paths = (rng.random((100_000, budget)) >= p).astype(np.int8)
        result = {}
        for mode, estimated in (("chain", 0.8), ("balanced", 0.5), ("confidence", 0.8)):
            tree = build(budget, mode, estimated)
            obs, exact = evaluate(paths, tree, p)
            result[mode] = exact
            print(f"真实 p={p:.2f} | {mode:10} | 提交均值 {obs:.4f} | "
                  f"理论 {exact:.4f} | 最大深度 {max(map(len, tree))}")
        best = "confidence" if p == 0.8 else "balanced"
        assert result[best] == max(result.values())
        assert result[best] > result["chain"]


if __name__ == "__main__":
    main()
