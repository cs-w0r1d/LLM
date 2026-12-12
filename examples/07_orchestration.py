"""两张表的任务图与交接回放。模拟并行时延，验证过期、冲突和重复结果。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Result:
    task: str
    revision: int
    table: str
    unit: str
    value: int
    source: str


def critical_path(graph):
    """假设有充足并发槽，按依赖求理论最早完成时间。"""
    end = {}
    pending = dict(graph)
    while pending:
        ready = [name for name, (_, deps) in pending.items() if set(deps) <= end.keys()]
        if not ready:
            raise ValueError("存在环或缺少依赖")
        for name in ready:
            duration, deps = pending.pop(name)
            end[name] = duration + max((end[d] for d in deps), default=0)
    return end


def accept(store, r, task, revision):
    if (r.task, r.revision) != (task, revision):
        return "过期或其他任务"
    if r.table not in {"甲", "乙"} or not r.source or r.unit != "万元":
        return "待核验"
    if r.table in store:
        return "重复" if store[r.table] == r else "冲突"
    store[r.table] = r
    return "接收"


def main():
    graph = {
        "分解": (2, []),
        "甲取表": (4, ["分解"]), "甲抽取": (3, ["甲取表"]),
        "乙取表": (7, ["分解"]), "乙抽取": (2, ["乙取表"]),
        "合并": (1, ["甲抽取", "乙抽取"]), "复核": (3, ["合并"]),
    }
    end = critical_path(graph)
    sequential = sum(duration for duration, _ in graph.values())
    print("各步完成时刻", end, "串行总计", sequential)
    assert end["复核"] == 15 and sequential == 22
    try:
        critical_path({"甲": (1, ["乙"]), "乙": (1, ["甲"])})
    except ValueError:
        pass
    else:
        raise AssertionError("循环依赖未被发现")

    a = Result("报表", 2, "甲", "万元", 18, "甲表第6行")
    events = [
        a, a,
        Result("报表", 1, "乙", "万元", 24, "乙表旧版"),
        Result("报表", 2, "乙", "元", 200000, "乙表第4行"),
        Result("报表", 2, "乙", "万元", 20, "乙表第4行，按一万换算"),
    ]
    results, statuses = {}, []
    for event in events:
        statuses.append(accept(results, event, "报表", 2))
        print(statuses[-1], "已收齐", sorted(results))
    assert statuses == ["接收", "重复", "过期或其他任务", "待核验", "接收"]
    assert set(results) == {"甲", "乙"}
    diff = results["乙"].value - results["甲"].value
    print("乙减甲", diff, "万元")
    assert diff == 2
    # 另一个独立情形。冲突后调用方必须暂停发布，不能按先到先得裁决。
    conflict = Result("报表", 2, "乙", "万元", 22, "乙表第5行")
    assert accept(results, conflict, "报表", 2) == "冲突"
    assert results["乙"].value == 20


if __name__ == "__main__":
    main()
