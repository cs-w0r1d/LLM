"""专家并行消融：相同路由，更换专家放置，比较最忙进程与分块开销。"""

import numpy as np


def report(name, choices, owners, tile=128):
    experts, ranks = len(owners), int(owners.max()) + 1
    counts = np.bincount(choices.ravel(), minlength=experts)
    tiles = (counts + tile - 1) // tile
    loads = np.bincount(owners, weights=counts, minlength=ranks)
    padded = np.bincount(owners, weights=tiles * tile, minlength=ranks)
    assert loads.sum() == choices.size and np.all(padded >= loads)
    print(f"{name} | 平均 {loads.mean():.0f} | 峰值 {loads.max():.0f} | "
          f"峰均比 {loads.max()/loads.mean():.3f} | "
          f"对齐后峰值 {padded.max():.0f} | 总填充比例 {1-loads.sum()/padded.sum():.2%}")
    return loads, counts, padded


def main():
    rng = np.random.default_rng(336)
    ranks, batch, experts, k = 8, 512, 256, 6
    scores = rng.standard_normal((ranks * batch, experts))
    contiguous = np.arange(experts) // (experts // ranks)
    striped = np.arange(experts) % ranks
    topk = np.argpartition(scores, -k, axis=1)[:, -k:]
    uniform, _, _ = report("均匀分数，连续放置", topk, contiguous)
    scores[:, :8] += 2
    hot = np.argpartition(scores, -k, axis=1)[:, -k:]
    a, c, p = report("热点分数，连续放置", hot, contiguous)
    b, d, q = report("热点分数，轮转放置", hot, striped)
    np.testing.assert_array_equal(c, d)
    assert p.sum() == q.sum()
    assert a.max() > b.max() and a.max() > uniform.max() and p.max() > q.max()
    # 对同一组输入，只改变执行顺序并按 token 编号归并。
    x = rng.normal(size=(len(hot), 4))
    weight = rng.normal(size=(experts, 4, 4))
    row = np.repeat(np.arange(len(hot)), k)
    expert = hot.ravel()

    def execute(owners):
        order = np.argsort(owners[expert], kind="stable")
        out = np.zeros_like(x)
        y = np.einsum("nd,ndf->nf", x[row[order]], weight[expert[order]])
        np.add.at(out, row[order], y / k)
        return out

    np.testing.assert_allclose(execute(contiguous), execute(striped), atol=1e-12)
    print("参考计算量（每进程 GFLOPs）", 6 * batch * k * 4096 * 2048 / 1e9)


if __name__ == "__main__":
    main()
