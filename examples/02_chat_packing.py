"""把多轮对话整理成监督批次，复算填充、标签移位与跨段注意力的区别。"""
import numpy as np


BOS, USER, ASSISTANT, END = 0, 1, 4, 7
PAD = END  # 故意共用一个 ID，检查能否分清真结束和右侧补齐。
IGNORE = -100
VOCAB = {"甲": 2, "乙": 3, "一": 5, "二": 6}


def render(messages, generate=False):
    """教学模板。训练以回答结尾，生成以提问结尾并补上助手标记。"""
    ids, supervise = [BOS], [False]
    for i, message in enumerate(messages):
        answer = i % 2 == 1
        if message["role"] != ("assistant" if answer else "user") or not message["content"]:
            raise ValueError("本模板只接受从用户开始的非空交替消息")
        content = [VOCAB[c] for c in message["content"]]
        if answer:
            content.append(END)
        ids.extend([ASSISTANT if answer else USER] + content)
        supervise.extend([False] + [answer] * len(content))
    if not messages or bool(len(messages) % 2) != generate:
        raise ValueError("检查最后一条消息的角色和是否追加生成提示")
    if generate:
        ids.append(ASSISTANT)
        supervise.append(False)
    return np.array(ids), np.array(supervise)


def padded(examples):
    """将完整会话右侧补至批内最长。真实长度决定填充掩码。"""
    shape = len(examples), max(len(ids) for ids, _ in examples)
    tokens = np.full(shape, PAD)
    keep = np.zeros(shape, dtype=bool)
    labels = np.full(shape, IGNORE)
    for row, (ids, mask) in enumerate(examples):
        n = len(ids)
        tokens[row, :n] = ids
        keep[row, :n] = True
        labels[row, :n] = np.where(mask, ids, IGNORE)
    return tokens, keep, labels


def pack(examples):
    """把多段无填充对话展平。构造稠密掩码仅用于核验边界。"""
    lengths = [len(ids) for ids, _ in examples]
    offsets = np.cumsum([0] + lengths, dtype=np.int32)
    segment = np.repeat(np.arange(len(lengths)), lengths)
    positions = np.arange(segment.size) - offsets[segment]
    visible = np.tri(segment.size, dtype=bool) & (segment[:, None] == segment[None, :])
    ids = np.concatenate([x for x, _ in examples])
    mask = np.concatenate([m for _, m in examples])
    labels = np.where(mask & (positions != 0), ids, IGNORE)
    return ids, labels, positions, offsets, visible


def shift(labels):
    """与 logits 对齐，最后一个位置没有下一个目标。"""
    return np.r_[labels[1:], IGNORE]


def attend(visible, values):
    # 所有可见键的得分相等，softmax 就是等权平均。
    return (visible @ values) / visible.sum(axis=1)


def main():
    a = [{"role": "user", "content": "甲"}, {"role": "assistant", "content": "一"}]
    b = [{"role": "user", "content": "乙"}, {"role": "assistant", "content": "二"}]
    first, second, dialog = render(a), render(b), render(a + b)
    for turn in (1, 3):
        prompt, _ = render((a + b)[:turn], generate=True)
        np.testing.assert_array_equal(prompt, dialog[0][:len(prompt)])
        assert dialog[1][len(prompt)] and prompt[-1] == ASSISTANT
    assert dialog[1].nonzero()[0].tolist() == [4, 5, 9, 10]
    assert not dialog[1][:4].any()  # 截断在第一个“答”后，监督信号消失。

    tokens, keep, targets = padded([dialog, second])
    assert tokens.shape == (2, 11) and keep.sum() == 17
    assert ((tokens == END) & keep).sum() == 3
    assert ((tokens == END) & ~keep).sum() == 5
    assert (targets != IGNORE).sum() == 6
    wrong = np.where(tokens == PAD, IGNORE, targets)
    assert (wrong != IGNORE).sum() == 3
    print("补齐后", tokens.shape, "有效输入 17，监督 6，错删结束符后只剩 3")

    ids, labels, pos, cu, visible = pack([first, second])
    np.testing.assert_array_equal(ids, [0, 1, 2, 4, 5, 7, 0, 1, 3, 4, 6, 7])
    np.testing.assert_array_equal(cu, [0, 6, 12])
    np.testing.assert_array_equal(pos, np.tile(np.arange(6), 2))
    np.testing.assert_array_equal(labels, [-100, -100, -100, -100, 5, 7, -100, -100, -100, -100, 6, 7])
    np.testing.assert_array_equal(shift(labels), np.r_[shift(labels[:6]), shift(labels[6:])])
    np.testing.assert_array_equal(np.flatnonzero(shift(labels) != IGNORE), [3, 4, 9, 10])
    print("词元", ids, "位置", pos, "累计长度", cu)
    print("原标签", labels, "对齐后的目标", shift(labels))

    # 独立会话的标量值人为指定为 1 和 0。替换第一段后第二段的输出必须不动。
    values = np.repeat([1., 0.], 6)
    causal = np.tri(len(ids), dtype=bool)
    np.testing.assert_array_equal(np.flatnonzero(visible[9]), [6, 7, 8, 9])
    clean, leaked = attend(visible, values), attend(causal, values)
    assert np.isclose(clean[9], 0) and np.isclose(leaked[9], .6)
    changed = values.copy()
    changed[:6] = 2
    np.testing.assert_array_equal(attend(visible, changed)[6:], clean[6:])
    assert np.isclose(attend(causal, changed)[9], 1.2)
    print(f"第二段的答标记，隔离后 {clean[9]:.1f}，仅因果 {leaked[9]:.1f}，扰动后 {attend(causal, changed)[9]:.1f}")

    # 同一会话的第二轮应能回看第一轮。不能按每一个 END 切段。
    _, _, _, offsets, allowed = pack([dialog, second])
    np.testing.assert_array_equal(offsets, [0, 11, 17])
    assert allowed[8, 4] and not allowed[14, 4]
    print("多轮会话和单轮会话合并后的累计长度", offsets)

    # 08.04 的两条独立会话。只改长第二个回答，检查下一步训练的监督计数。
    longer = render([b[0], {"role": "assistant", "content": "二一"}])
    _, _, train_labels = padded([first, longer])
    np.testing.assert_array_equal((train_labels != IGNORE).sum(axis=1), [2, 3])


if __name__ == "__main__":
    main()
