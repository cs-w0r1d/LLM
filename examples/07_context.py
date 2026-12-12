"""模拟上下文预算、可撤销记忆和分块前缀复用。长度已按虚构模板计入开销。"""
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Record:
    rid: str
    project: str
    valid_until: int  # 合成日历的失效日，不含当天
    length: int
    fields: frozenset


def retrieve(records, project, day, budget, required):
    if budget < 0:
        raise ValueError("必选内容已经超窗，先调整计划")
    pool = [r for r in records if r.project == project and day < r.valid_until]
    # 小规模穷举只用于有人工标签的教学语料。优先覆盖，平分时选更短的包。
    best, best_key = (), (0, 0)
    for k in range(1, len(pool) + 1):
        for group in combinations(pool, k):
            cost = sum(r.length for r in group)
            covered = required.intersection(set().union(*(r.fields for r in group)))
            key = (len(covered), -cost)
            if cost <= budget and key > best_key:
                best, best_key = group, key
    return [r.rid for r in best]


def prefix_tokens(x, y, block=16):
    """相同模型、相同缓存分区且旧块都在内存中时可复用的整块上限。"""
    if block <= 0:
        raise ValueError("块长必须为正")
    same = 0
    for left, right in zip(x, y):
        if left != right:
            break
        same += 1
    return same // block * block


def update(state, name, revision, value):
    # 只有经过外部校验的事实进入该函数。撤回时保留版本，避免旧值重放。
    if name not in state or revision > state[name][0]:
        state[name] = (revision, value)
    elif state[name] != (revision, value) and state[name][0] == revision:
        raise ValueError("相同版本有冲突，交回调用方澄清")


def main():
    window = 4096
    fixed, state, current, recent = 768, 320, 128, 640
    output = 768
    table = frozenset(["表值"])
    note = frozenset(["脚注"])
    both = table | note
    records = [
        Record("X", "乙", 99, 90, both),   # 不同项目
        Record("Y", "甲", 10, 120, both),  # 已失效
        Record("A", "甲", 99, 600, table),
        Record("B", "甲", 99, 370, note),
        Record("C", "甲", 99, 300, note),
    ]
    for future, expected in [(512, ["A", "C"]), (640, ["C"])]:
        budget = window - fixed - state - current - recent - output - future
        selected = retrieve(records, "甲", 10, budget, both)
        print("预留工具返回", future, "可检索", budget, "入选", selected)
        assert selected == expected
    assert retrieve(records, "甲", 10, 299, both) == []

    memory = {}
    for revision, value in [(1, "升序"), (3, "降序"), (2, "升序"), (4, None), (3, "降序")]:
        update(memory, "排序", revision, value)
        print("收到版本", revision, "当前", memory["排序"])
    assert memory == {"排序": (4, None)}

    stable = list(range(fixed))
    changed = stable.copy()
    changed[730] = -1
    hits = [
        prefix_tokens([9000] + stable, [9001] + stable),
        prefix_tokens(stable + [9000], stable + [9001]),
        prefix_tokens(stable, changed),
    ]
    print("可复用前缀", hits)
    assert hits == [0, 768, 720]
    assert prefix_tokens(stable[:17], stable[:17]) == 16


if __name__ == "__main__":
    main()
