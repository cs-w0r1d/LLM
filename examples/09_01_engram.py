"""Engram 教学验证：固定近似参数预算，观察多头寻址碰撞和两种门控公式。"""
import numpy as np


def addresses(pairs, sizes):
    # 每行由前一个和当前 token 组成。常数为本实验自选，不依赖官方权重。
    prev, current = pairs.T
    mixed = np.bitwise_xor(prev * 2654435761, current * 2246822519)
    return mixed[:, None] % np.asarray(sizes)[None, :]


def collision_counts(indices):
    _, counts = np.unique(indices, axis=0, return_counts=True)
    return int(np.sum(counts * (counts - 1) // 2)), int(counts.max())


def gate(hidden, key, demo=False):
    def norm(x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)

    logits = np.sum(norm(hidden) * norm(key), axis=-1) / np.sqrt(key.shape[-1])
    if demo:  # 官方演示代码增加带符号的平方根
        logits = np.sign(logits) * np.sqrt(np.maximum(np.abs(logits), 1e-6))
    return 1 / (1 + np.exp(-logits))


def main():
    pairs = np.indices((64, 64)).reshape(2, -1).T.astype(np.int64)
    single = addresses(pairs, [1013])
    multi = addresses(pairs, [1009, 1019])
    # 单头每行 2 维，双头每行各 1 维。比较的是完整地址相同的无序输入对。
    for label, index, params in [("one", single, 1013 * 2), ("two", multi, 1009 + 1019)]:
        n, maximum = collision_counts(index)
        print(f"{label}: parameters={params}, pairs_colliding={n}, max_bucket={maximum}")
    assert collision_counts(multi)[0] < collision_counts(single)[0]
    assert collision_counts(multi[:, :1])[0] > 0
    # 改写未来 token，已经完成的二元组地址不变。
    original = np.array([3, 7, 2, 9])
    altered = np.array([3, 7, 2, 6])

    def lookup(sequence):
        return addresses(np.column_stack((sequence[:-1], sequence[1:])), [1009, 1019])

    np.testing.assert_array_equal(lookup(original)[:2], lookup(altered)[:2])
    key = np.ones(16)
    hidden = np.stack([key, np.tile([1., -1.], 8), -key])
    for label, demo in [("paper", False), ("demo", True)]:
        alpha = gate(hidden, key, demo)
        np.testing.assert_allclose(alpha[0] + alpha[-1], 1)
        assert alpha[0] > alpha[1] == 0.5 > alpha[2]
        print(f"{label}: {np.round(alpha, 4)}")


if __name__ == "__main__":
    main()
