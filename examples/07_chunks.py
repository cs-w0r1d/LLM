"""比较表格切块、整行召回和引用完整性。每个格子只算一个教学单位。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cell:
    index: int
    text: str


TEXT = ["2025 年", "万元", "门店 一季 二季 性质",
        "东店", "16", "20", "直营＊",
        "西店", "10", "18", "加盟",
        "北店", "12", "26", "直营＊",
        "＊直营数据含线上渠道"]
TABLE = [Cell(i, text) for i, text in enumerate(TEXT)]
ROWS = [3, 7, 11]


def windows(width, step):
    assert 0 < step <= width
    for start in range(0, len(TABLE), step):
        yield TABLE[start:start + width]
        if start + width >= len(TABLE):
            break


def table_rows():
    for start in ROWS:
        row = TABLE[start:start + 4]
        foot = TABLE[-1:] if row[-1].text.endswith("＊") else []
        yield TABLE[:3] + row + foot


def evaluate(chunks):
    full_row = complete = 0
    for start in ROWS:
        store = TABLE[start]
        candidates = [c for c in chunks if store in c]
        # 表内门店名唯一。命中同一门店名时，选择其后可读格数较多的一段。
        selected = max(candidates, key=lambda c: len(c) - c.index(store))
        assert len(selected) <= 8
        ids = {c.index for c in selected}
        required = set(range(start, start + 4))
        row_ok = required <= ids
        full_row += row_ok
        # 手工答案键独立于切分逻辑，避免错切和评分共用一份标记。
        required.update({0, 1, 2})
        if store.text in {"东店", "北店"}:
            required.add(15)
        quote_ok = required <= ids
        complete += quote_ok
        print(store.text, sorted(ids), "整行", row_ok, "完整引用", quote_ok)
    return sum(map(len, chunks)), full_row, complete


def main():
    for label, method, expected in [
        ("固定", windows(6, 6), (16, 1, 0)),
        ("重叠", windows(6, 3), (28, 3, 0)),
        ("按行", table_rows(), (23, 3, 3)),
    ]:
        print(label)
        measured = evaluate(list(method))
        print("入库格数、整行数、完整引用数", measured)
        assert measured == expected
    owned = [r for r in ROWS if TABLE[r + 3].text.startswith("直营")]
    growth = sum(int(TABLE[r + 2].text) - int(TABLE[r + 1].text) for r in owned)
    print("直营两店合计净增", growth, "万元")
    assert growth == 18


if __name__ == "__main__":
    main()
