"""DeepSeek-V4 压缩项的可见性。标量教学模型，无需权重或 GPU。"""
import numpy as np


def pool(values, logits):
    """沿词元轴做逐通道加权。logits 已含组内位置偏置。"""
    weights = np.exp(logits - logits.max(axis=0))
    return (values * weights).sum(axis=0) / weights.sum(axis=0)


def summaries(x, stride, overlap):
    """只生成完整的组。两套投影均取恒等映射，门分数相同。"""
    width = 2 * stride if overlap else stride
    result = []
    for end in range(stride, len(x) + 1, stride):
        part = x[max(0, end - width):end]
        result.append(pool(part, np.zeros_like(part)))
    return np.array(result)


def stream_means(chunks, stride, overlap):
    """分段输入。原始值只保留未完成部分，以及重叠所需的前一组。"""
    previous = pending = np.empty(0)
    result = []
    for chunk in chunks:
        pending = np.concatenate((pending, chunk))
        while len(pending) >= stride:
            current, pending = pending[:stride], pending[stride:]
            result.append(np.concatenate((previous, current)).mean())
            if overlap:
                previous = current.copy()
        pending = pending.copy()
    return np.array(result)


def select(scores, count, stride, budget):
    """count 包含当前词元。只给完整组排位，返回从 1 开始的组号。"""
    available = scores[:count // stride]
    return np.argsort(-available, kind="stable")[:budget] + 1


def ledger(length, window, stride, budget=None):
    """单层、单序列。只算逻辑条数，不计补齐、流水缓冲或物理访存。"""
    stored = length // stride
    read = stored if budget is None else min(stored, budget)
    return stored, min(window, length) + read


if __name__ == "__main__":
    # 两个通道分别偏向两个词元。同加 1000 不改变结果。
    logits = np.log([[1., 3.], [3., 1.]]) + 1000
    with np.errstate(over="raise"):
        mixed = pool(np.array([[2., 2.], [8., 8.]]), logits)
    np.testing.assert_allclose(mixed, [6.5, 3.5])

    x = np.array([2.] * 4 + [8.] * 4 + [10.] * 4)
    csa = summaries(x, 4, overlap=True)
    hca = summaries(x, 8, overlap=False)
    np.testing.assert_equal(csa, [2, 5, 9])
    np.testing.assert_equal(hca, [5])
    # 在每个可能的位置切一次，再试跨过两个组边界和逐词解码。
    cut_plans = [[i] for i in range(1, len(x))]
    cut_plans.extend([[6, 10], list(range(1, len(x)))])
    for cuts in cut_plans:
        chunks = np.split(x, cuts)
        np.testing.assert_equal(stream_means(chunks, 4, True), csa)
        np.testing.assert_equal(stream_means(chunks, 8, False), hca)
    # 教学用单头索引分数取 ReLU(摘要)，不模拟实际的索引器投影。
    scores = np.maximum(csa, 0)
    for t in range(1, len(x) + 1):
        # 一次处理整段再按查询遮挡，应与只处理此前缀得到相同的可见项。
        prefix = summaries(x[:t], 4, overlap=True)
        np.testing.assert_equal(csa[:t // 4], prefix)
        np.testing.assert_equal(hca[:t // 8], summaries(x[:t], 8, overlap=False))
        for k in (1, 2, 3):
            chosen = select(scores, t, 4, k)
            np.testing.assert_equal(chosen, select(np.maximum(prefix, 0), t, 4, k))
            assert len(chosen) == min(k, t // 4)
            assert np.all(chosen * 4 <= t)
    print("12 个前缀 × 3 种预算全部通过。CSA 摘要", csa, "HCA 摘要", hca)

    # 反例：即便最后剔除了越界组，先排位再过滤也会让未来改变候选集。
    t = 10
    changed = x.copy()
    changed[t:] = -26
    for seq, expected_wrong in [(x, []), (changed, [2])]:
        scores = np.maximum(summaries(seq, 4, overlap=True), 0)
        correct = select(scores, t, 4, 1)
        best = np.argmax(scores) + 1
        wrong = [int(best)] if best * 4 <= t else []
        np.testing.assert_equal(correct, [2])
        assert wrong == expected_wrong
        print(f"位置 11、12 的值为 {seq[-1]:g}，分数 {scores}，先遮挡 {correct}，后过滤 {wrong}")

    for name, stride, budget, expected in [
        ("CSA", 4, 512, (262144, 640)),
        ("HCA", 128, None, (8192, 8320)),
    ]:
        stored, read = ledger(2**20, 128, stride, budget)
        assert (stored, read) == expected
        print(f"{name} 长程主缓存 {stored} 条，含局部窗口可读 {read} 条，"
              f"按 584 字节/条计算长程主缓存 {stored * 584 / 2**20:g} MiB")
