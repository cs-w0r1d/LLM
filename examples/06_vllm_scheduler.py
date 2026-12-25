"""按轮追踪 vLLM V1 调度里的词元预算与 KV 页。教学简化，默认无并行或投机。"""
from dataclasses import dataclass


@dataclass
class Request:
    name: str
    prompt: int
    limit: int
    arrival: int = 1
    matched: int = 0
    computed: int = 0
    generated: int = 0

    @property
    def known(self):
        return self.prompt + self.generated


def prefix_hit(length, matched, page):
    # 普通全注意力，假设只有完整页可复用，尾词至少重算一次以取 logits。
    return min(length - 1, matched) // page * page


def simulate(budget=4, page=2, capacity=7):
    pending = [Request("A", 5, 3, matched=2), Request("B", 4, 2), Request("C", 2, 1, arrival=2)]
    running, log = [], []

    def pages(tokens):
        return (tokens + page - 1) // page

    for tick in range(1, 50):
        remaining = budget
        assigned = {}
        # 先运行中，再按到达顺序尝试接新请求。只考虑互不共享的驻留页。
        used = sum(pages(r.computed) for r in running)
        for req in running + pending.copy():
            if not remaining or req.arrival > tick:
                break
            new = req in pending
            if new and len(running) == 2:
                break
            before = prefix_hit(req.prompt, req.matched, page) if new else req.computed
            n = min(req.known - before, remaining)
            assert n > 0
            delta = pages(before + n) - (0 if new else pages(before))
            if used + delta > capacity:
                # 把首次分配失败暴露给读者。这里不实现生产环境的抢占策略。
                raise MemoryError((tick, req.name, used, delta))
            if new:
                pending.remove(req)
                running.append(req)
            used += delta
            remaining -= n
            req.computed = before + n
            assigned[req.name] = n

        # 本轮所有槽位分配完后才消费模型输出。未完成的预填充不会贡献答案。
        emitted = []
        for req in running.copy():
            if req.name in assigned and req.computed == req.known:
                req.generated += 1
                emitted.append(req.name + str(req.generated))
                assert req.known - req.computed == 1
                if req.generated == req.limit:
                    running.remove(req)
        log.append((assigned, emitted, used))
        if not pending and not running:
            return log
    raise AssertionError("没有在预期轮数内完成")


if __name__ == "__main__":
    trace = simulate()
    assert trace == [
        ({"A": 3, "B": 1}, ["A1"], 4),
        ({"A": 1, "B": 3}, ["A2", "B1"], 5),
        ({"A": 1, "B": 1}, ["A3", "B2"], 7),
        ({"C": 2}, ["C1"], 1),
    ]
    for step, record in enumerate(trace, 1):
        print(f"第 {step} 轮，分配、输出、释放前页数", *record)
    assert [prefix_hit(t, t, 4) for t in (1, 4, 8, 9)] == [0, 0, 4, 8]
    for budget in range(1, 9):
        rows = simulate(budget=budget)
        assert all(sum(plan.values()) <= budget and used <= 7 for plan, _, used in rows)
        assert sorted(tok for _, out, _ in rows for tok in out) == ["A1","A2","A3","B1","B2","C1"]
        print("预算", budget, "轮数", len(rows), "B 的首词轮次", next(i for i, (_, output, _) in enumerate(rows, 1) if "B1" in output))
    try:
        simulate(capacity=6)
    except MemoryError as err:
        assert err.args[0] == (3, "B", 6, 1)
        print("减少一页后的首次失败（轮次、请求、已用、再需）", err)
    else:
        raise AssertionError("不应超额分配")
