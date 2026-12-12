"""教学版 byte BPE。每条输入是一个训练单位，合并不跨单位，Python 3.9+。"""
from collections import Counter


def merge(seq, pair, new_id):
    out = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train(units, steps):
    words = [list(s.encode("utf-8")) for s in units]
    vocab = [bytes([n]) for n in range(256)]
    rules = []
    for _ in range(steps):
        counts = Counter(pair for word in words for pair in zip(word, word[1:]))
        if not counts:
            break
        # 频次相同，选整数对字典序最小的一对，便于复现
        pair = min(counts, key=lambda p: (-counts[p], p))
        words = [merge(word, pair, len(vocab)) for word in words]
        vocab.append(vocab[pair[0]] + vocab[pair[1]])
        rules.append(pair)
    return vocab, rules


def encode(unit, rules):
    ids = list(unit.encode("utf-8"))
    for new_id, pair in enumerate(rules, 256):
        ids = merge(ids, pair, new_id)
    return ids


def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8")


if __name__ == "__main__":
    vocab, rules = train(["low", "low", "lower"], 2)
    assert vocab[256:] == [b"lo", b"low"]
    assert encode("lower", rules) == [257, 101, 114]
    assert merge([3] * 5, (3, 3), 9) == [9, 9, 3]
    print("merges:", vocab[256:])
    for training in (["low"] * 3, ["低"] * 3):
        vocab, rules = train(training, 2)
        assert len(vocab) == 258
        for text in ("low", "低", "lower", "低🙂\n", ""):
            ids = encode(text, rules)
            assert decode(ids, vocab) == text
            if text in ("low", "低"):
                assert len(ids) == (1 if text == training[0] else 3)
                print("trained on", training[0], "text", text, "tokens", len(ids))
