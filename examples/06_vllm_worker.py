"""复算混合批次的位置、KV 槽位、分页注意力与可提交的采样行。"""
import numpy as np


def slots(table, positions, size):
    pages = np.asarray(table)
    logical, offset = np.divmod(positions, size)
    return pages[logical] * size + offset


def attention(query, keys, values):
    # 输入是已经做完位置变换的 Q、K。单头，只有可见的历史行会进入这里。
    scores = keys @ query / np.sqrt(len(query))
    weights = np.exp(scores - scores.max())
    return weights @ values / weights.sum()


def run(order, tables):
    # 调度实验第 2 轮。A 已算 5 个位置，B 已算 1 个位置。
    before = {"A": 5, "B": 1}
    count = {"A": 1, "B": 3}
    start = np.cumsum([0] + [count[r] for r in order])
    pos = {r: np.arange(before[r], before[r] + count[r]) for r in order}
    positions = np.concatenate([pos[r] for r in order])
    mapping = np.concatenate([slots(tables[r], pos[r], 2) for r in order])
    logits_indices = start[1:] - 1  # 每条请求保留最后一行，不含投机或填充

    rng = np.random.default_rng(337)
    qkv = {r: rng.normal(size=(3, before[r]+count[r], 4)) for r in ("A", "B")}
    head = rng.normal(size=(4, 8))
    pool = np.full((2, 16, 4), np.nan)
    for r in order:
        old = np.arange(before[r])
        pool[:, slots(tables[r], old, 2)] = qkv[r][1:, :before[r]]
    assert len(set(mapping)) == len(mapping) and np.isnan(pool[:, mapping]).all()
    pool[:, mapping] = np.concatenate([qkv[r][1:, before[r]:] for r in order], axis=1)

    hidden = []
    for r in order:
        q, k, v = qkv[r]
        for t in pos[r]:
            # 虽然这一批 KV 已写完，查询 t 只能读本请求 0..t。
            visible = slots(tables[r], np.arange(t+1), 2)
            got = attention(q[t], *pool[:, visible])
            np.testing.assert_allclose(got, attention(q[t], k[:t+1], v[:t+1]), atol=1e-12)
            hidden.append(got)
    logits = np.asarray(hidden)[logits_indices] @ head
    output = dict(zip(order, logits.argmax(axis=1).tolist()))
    print("请求", order, "起点和终点", start, "位置", positions, "槽位", mapping,
          "读出行", logits_indices, "贪心结果", output)
    if order == "AB":
        np.testing.assert_array_equal(start, [0, 1, 4])
        np.testing.assert_array_equal(positions, [5, 1, 2, 3])
        np.testing.assert_array_equal(logits_indices, [0, 3])
        # 错误对照：只做全局因果遮挡，B 的最后一行还能读 A 的历史。
        q, k, v = qkv["B"]
        joined = np.concatenate([qkv["A"][1:], qkv["B"][1:]], axis=1)
        leaked = attention(q[-1], *joined)
        gap = np.max(np.abs(leaked - hidden[-1]))
        assert gap > 1e-3
        print(f"误读另一请求后的最大偏差 {gap:.4f}")
    return output, mapping


if __name__ == "__main__":
    pages = {"A": [3, 5, 2], "B": [1, 4]}
    result, mapping = run("AB", pages)
    np.testing.assert_array_equal(mapping, [5, 3, 8, 9])
    assert result == {"A": 4, "B": 0}
    # 批内重排、页表重新分配，都不应改变请求名对应的答案。
    assert run("BA", pages)[0] == result
    assert run("AB", {"A": [6, 2, 1], "B": [4, 3]})[0] == result
    # 单独演示未完成 prompt 的输出门。第一轮 B 虽有最后一行，也不能发出词元。
    for done, expected in [([5, 1], [1, 0]), ([6, 4], [1, 1])]:
        np.testing.assert_array_equal(np.where(np.array(done) < [5, 4], 0, 1), expected)
