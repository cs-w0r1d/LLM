"""等预算语料筛选。比较随机抽样、全局高分和分域高分的下一词预测误差。"""
import numpy as np


def trial(seed):
    """两个领域，每条记录都是一个上下文和一个目标，测试分布已知。"""
    rng = np.random.default_rng(seed)
    domain = np.repeat([0, 1], 4000)
    context = rng.integers(0, 20, size=len(domain))
    clean = rng.random(len(domain)) < 0.60
    # 可用样本中，每个上下文都有一个不同的高概率词。
    modes = (context + 3 * domain) % 5
    signal = clean & (rng.random(len(domain)) < 0.75)
    tokens = np.where(signal, modes, rng.integers(0, 5, len(domain)))
    # 模拟偏向 A 域的质量分类器。选择阶段只使用分数，不访问 clean 标签。
    scores = clean.astype(float) + 1.4 * (domain == 0) + rng.normal(0, 0.6, len(domain))

    def top(ids, k):
        return ids[np.argsort(scores[ids])[-k:]]

    all_ids = np.arange(len(domain))
    plans = [rng.choice(all_ids, 1200, replace=False),
             top(all_ids, 1200),
             np.concatenate([top(all_ids[domain == d], 600) for d in (0, 1)])]
    preferred = (np.arange(20)[None, :] + 3 * np.arange(2)[:, None]) % 5
    target = 0.05 + 0.75 * np.eye(5)[preferred]
    results = []
    for ids in plans:
        assert len(np.unique(ids)) == 1200
        counts = np.ones((2, 20, 5))  # Laplace 平滑
        np.add.at(counts, (domain[ids], context[ids], tokens[ids]), 1)
        p = counts / counts.sum(axis=-1, keepdims=True)
        nll = -(target * np.log(p)).sum(axis=-1).mean(axis=-1)
        results.append([clean[ids].mean(), domain[ids].mean(), *nll, nll.mean()])
    return np.array(results)


if __name__ == "__main__":
    runs = np.array([trial(i) for i in range(64)])
    avg = runs.mean(axis=0)
    print("plan      clean  B_share  NLL_A  NLL_B  macro_NLL  sd_over_seeds")
    for name, row, std in zip(("random", "global", "strata"), avg, runs[:, :, -1].std(axis=0)):
        print(name, *[f"{x:.4f}" for x in [*row, std]])
    assert avg[1, 0] > avg[0, 0] and avg[1, 1] < 0.1
    assert np.isclose(avg[2, 1], 0.5)
    assert avg[1, 3] > avg[0, 3] > avg[2, 3]
    assert avg[2, -1] < avg[0, -1]
    scores = np.array([0.70, 0.65])
    baselines = np.array([0.5, 0.25])
    centered = (scores - baselines) / (1.0 - baselines)
    np.testing.assert_allclose(centered, [0.4, 8 / 15])
    print("two-task centered mean:", round(centered.mean(), 4))
