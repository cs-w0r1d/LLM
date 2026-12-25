"""从合成 JSONL 追到训练分片，检查评测隔离、来源配额和重复曝光。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import random
import unicodedata


# 仅为课堂造数。许可来自示例台账，不把任意记录自报的字符串当作授权。
SOURCES = {("手册", "demo"): "短文", ("练习册", "demo"): "代码"}
LINES = """{"id":"v1","source":"手册","license":"demo","text":"订单１２点前可退"}
{"id":"v2","source":"手册","license":"demo","text":"订单12点前可退"}
{"id":"v3","source":"手册","license":"demo","text":"订单12点前可退款"}
{"id":"p1","source":"手册","license":"demo","text":"春播秋收"}
{"id":"p2","source":"手册","license":"demo","text":"日升月落"}
{"id":"p3","source":"手册","license":"demo","text":"春播秋收"}
{"id":"c1","source":"练习册","license":"demo","text":"x = a+10"}
{"id":"c2","source":"练习册","license":"demo","text":"y = b-20"}
{"id":"q1","source":"手册","license":"待核","text":"隔离待核"}
{"id":"q2","source":"手册","license":"demo","text":"  "}
{"id":"q3","source":"手册","license":"demo"}
{"id":"q4"
"""


@dataclass(frozen=True)
class Document:
    uid: str
    domain: str
    text: str
    key: str


def parse(lines):
    docs, rejected = {}, {}
    for line_no, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            rejected[line_no] = "解析失败"
            continue
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) for k in ("id", "source", "license", "text")
        ) or not row["id"].strip():
            rejected[line_no] = "字段不合格"
            continue
        domain = SOURCES.get((row["source"], row["license"]))
        if domain is None:
            rejected[line_no] = "来源或许可待核"
            continue
        uid, text = row["id"], row["text"]
        if not text.strip():
            rejected[line_no] = "空正文"
            continue
        if uid in docs:
            raise ValueError(f"无法唯一定位记录 {uid}")
        # 去重比较键独立保存，写入训练分片时始终使用原文。
        key = unicodedata.normalize("NFKC", text).strip() if domain == "短文" else text
        docs[uid] = Document(uid, domain, text, key)
    return docs, rejected


def bigrams(text):
    return {text[i:i+2] for i in range(len(text) - 1)}


def split(docs, held_out, threshold=.8):
    """先按比较键合并，再把与保留样本连通的组整体隔离。"""
    if not held_out <= docs.keys():
        raise ValueError("评测锚点缺失，需检查原始清单与拒绝记录")
    copies = defaultdict(list)
    for uid in sorted(docs):
        copies[docs[uid].key].append(uid)
    # 微型语料全量比较。单字符没有二元组，仅参与上面的精确合并。
    pieces = {key: bigrams(key) for key in copies}
    neighbors = defaultdict(set)
    for left, right in combinations(copies, 2):
        a, b = pieces[left], pieces[right]
        if a and b and len(a & b) / len(a | b) >= threshold:
            neighbors[left].add(right)
            neighbors[right].add(left)
    blocked = {docs[uid].key for uid in held_out}
    pending = list(blocked)
    while pending:
        for other in neighbors[pending.pop()] - blocked:
            blocked.add(other)
            pending.append(other)

    train, audit = [], {}
    for key, ids in copies.items():
        if key in blocked:
            for uid in ids:
                audit[uid] = "评测" if uid in held_out else "隔离"
        else:
            train.append(docs[ids[0]])
            audit[ids[0]] = "训练"
            for uid in ids[1:]:
                audit[uid] = "副本→" + ids[0]
    return train, audit


def fragments(train, domain, quota, seed):
    """每个域内按轮打乱文档，返回原文的半开区间。每个 Unicode 码点算一格。"""
    pool = sorted((doc for doc in train if doc.domain == domain), key=lambda d: d.uid)
    if not pool and quota:
        raise ValueError("有配额的域没有可用文档")
    rng = random.Random(seed)
    while quota > 0:
        rng.shuffle(pool)
        for doc in pool:
            take = min(len(doc.text), quota)
            yield doc.uid, 0, take
            quota -= take
            if not quota:
                return


def main():
    lines = LINES.splitlines()
    docs, rejected = parse(lines)
    assert len(lines) == 12 and len(docs) == 8 and len(rejected) == 4
    assert docs["v1"].key == docs["v2"].key != docs["v1"].text
    print("按行号拒绝", rejected)
    held_out = {"v2"}
    train, audit = split(docs, held_out)
    assert audit == {"v1": "隔离", "v2": "评测", "v3": "隔离", "p1": "训练",
                     "p2": "训练", "p3": "副本→p1", "c1": "训练", "c2": "训练"}
    assert len({d.key for d in docs.values()}) == 6
    print("逐条去向", audit)
    # 只按原始 ID 排除、或只做精确去重，都可能泄漏。
    naive = docs.keys() - held_out
    exact_only, _ = split(docs, held_out, threshold=1.)
    assert {"v1", "v3"} <= naive and "v3" in {d.uid for d in exact_only}
    for threshold, expected in [(.875, False), (.876, True)]:
        rows, _ = split(docs, held_out, threshold)
        assert ("v3" in {d.uid for d in rows}) == expected

    def plan(records):
        return [span for domain in ("短文", "代码") for span in fragments(records, domain, 12, seed=9)]

    spans = plan(train)
    assert spans == plan(split(parse(reversed(lines))[0], held_out)[0])
    assert sum(len(d.text) for d in train if d.domain == "代码") == 16
    assert sum(len(d.text) for d in train if d.domain == "短文") == 8
    read, seen = Counter(), Counter()
    for uid, start, end in spans:
        doc = docs[uid]
        assert audit[uid] == "训练" and 0 <= start < end <= len(doc.text)
        read[doc.domain] += end - start
        seen.update((uid, i) for i in range(start, end))
        print(f"{doc.domain} {uid}[{start}:{end}] {doc.text[start:end]!r}")
    assert read == {"短文": 12, "代码": 12}
    assert len(seen) == 20 and Counter(seen.values()) == {1: 16, 2: 4}
    print(f"读取 {sum(read.values())}，不同位置 {len(seen)}，额外重复 {sum(seen.values()) - len(seen)}")


if __name__ == "__main__":
    main()
