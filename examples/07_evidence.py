"""按断言选择检索证据，枚举预算内的最小完整组合并验证失效文档不会混入。"""
from itertools import combinations
from typing import NamedTuple


class Passage(NamedTuple):
    name: str
    tokens: int
    score: float
    facts: frozenset
    current: bool = True


DOCS = [
    Passage("A", 90, .98, frozenset("P")),
    Passage("B", 80, .95, frozenset("P")),
    Passage("C", 60, .81, frozenset("E")),
    Passage("D", 50, .74, frozenset("R")),
    Passage("X", 40, .99, frozenset("PER"), False),
]


def facts(group):
    return frozenset().union(*(p.facts for p in group))


def select(budget, required):
    # 仅供小规模标注集计算上界，真实系统拿不到完美的事实标签。
    valid = [p for p in DOCS if p.current]
    best = ()
    def value(group):
        return (len(facts(group) & required), -sum(p.tokens for p in group),
                sum(p.score for p in group))
    for k in range(1, len(valid) + 1):
        for group in combinations(valid, k):
            if sum(p.tokens for p in group) <= budget and value(group) > value(best):
                best = group
    return best


if __name__ == "__main__":
    required = frozenset("PER")
    for budget, expected in [(0, ""), (110, "CD"), (170, "CD"), (190, "BCD"), (200, "BCD")]:
        group = select(budget, required)
        found = "".join(p.name for p in group)
        assert found == expected
        print(budget, found or "空", "缺失", sorted(required - facts(group)))
    ranked = sorted((p for p in DOCS if p.current), key=lambda p: -p.score)
    assert facts(ranked[:2]) == {"P"}
    assert facts(select(190, required)) == required
