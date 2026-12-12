"""单机模拟隔离的梯度与优化器分片，无需分布式环境。"""

import numpy as np


def main():
    rng = np.random.default_rng(336)
    workers, features = 4, 16
    counts = np.array([1, 3, 4, 9])
    offsets = np.cumsum(counts)[:-1]
    x = rng.normal(size=(counts.sum(), features))
    y = rng.normal(size=len(x))
    w = rng.normal(size=features)

    # 每行对应一个有效 token，损失为 0.5*(x @ w - y)**2。
    grads = (x @ w - y)[:, None] * x
    reference = grads.mean(axis=0)
    local = np.split(grads, offsets)
    naive = np.mean([g.mean(axis=0) for g in local], axis=0)
    assert not np.allclose(naive, reference)

    # 假设通信层执行平均归约。每进程仅保留对应的参数区间。
    adjusted = np.stack([g.sum(axis=0) * workers / counts.sum() for g in local])
    shards = [chunk.mean(axis=0) for chunk in np.split(adjusted, workers, axis=1)]
    np.testing.assert_allclose(np.concatenate(shards), reference)
    norm = np.sqrt(sum(g @ g for g in shards))
    np.testing.assert_allclose(norm, np.linalg.norm(reference))
    factor = min(1, 1 / norm)
    updated = [weight - 0.01 * g * factor
               for weight, g in zip(np.split(w, workers), shards)]
    np.testing.assert_allclose(np.concatenate(updated), w - 0.01 * reference * factor)
    print("错误等权平均带来的 L2 偏差", np.linalg.norm(naive - reference))
    print("分片恢复的全局梯度范数", norm)
    print("7B 模型在八卡上的每卡状态占用（GB）")
    for name, size in [("DDP", 16), ("ZeRO-1", 4 + 12 / 8),
                       ("ZeRO-2", 2 + 14 / 8), ("ZeRO-3", 16 / 8)]:
        print(name, 7 * size)


if __name__ == "__main__":
    main()
