"""复算 Kimi K2.5 表 4、表 6，再用合成任务比较关键步、总步和有限并发耗时。"""
import numpy as np


def report_scores():
    # 第 5 节，单位均为 0 至 100 的表内分数。输入只用原表显示的精度。
    single = np.array([60.6, 72.7, 41.6])
    swarm = np.array([78.4, 79.0, 58.3])
    gain = swarm - single
    np.testing.assert_allclose(gain, [17.8, 6.3, 16.7])
    for name, delta, base in zip(("BrowseComp", "WideSearch", "In-house"), gain, single):
        print(f"{name}: 增加 {delta:.1f} 分，相对提升 {delta / base:.1%}")
    discard_all = 74.9
    assert np.isclose(swarm[0] - discard_all, 3.5)
    print(f"BrowseComp 改用 Discard-all 对照，增加 {swarm[0] - discard_all:.1f} 分")


def replay(stages, slots):
    """每个阶段先走主智能体的步数，再按给定顺序将子任务派到最早空闲的名额。"""
    critical = work = elapsed = 0
    for main, branches in stages:
        critical += main + max(branches, default=0)
        work += main + sum(branches)
        # 所有分支结束后才进下一阶段。每步等时，忽略通信，不抢占。
        free_at = [0] * slots
        for length in branches:
            slot = free_at.index(min(free_at))
            free_at[slot] += length
        elapsed += main + max(free_at)
    return critical, work, elapsed


def shop_plan(groups):
    # 主智能体派工和汇总各 1 步，每组读口径 1 步，每店查询 1 步。
    assert sum(groups) == 12 and min(groups) > 0
    return [(1, [1 + n for n in groups]), (1, [])]


def compare_plans():
    for groups, expected in [
        ((8, 4), (11, 16, 11)),
        ((4, 4, 4), (7, 17, 12)),
        ((6, 6), (9, 16, 9)),
        ((3, 3, 3, 3), (6, 18, 10)),
    ]:
        plan = shop_plan(groups)
        critical, work, elapsed = replay(plan, 2)
        print(f"{groups}: 关键步 {critical}，总步 {work}，两个名额耗时 {elapsed}")
        assert (critical, work, elapsed) == expected
        assert replay(plan, 1) == (critical, work, work)
        assert replay(plan, len(groups)) == (critical, work, critical)

    # 两轮派工的最慢分支可以不同。每一轮都必须等齐。
    assert replay([(1, [5, 1]), (1, [1, 5])], 2) == (12, 14, 12)
    # 文末练习。第 1 家店单独多查 4 步，先对半分，再从慢组移走两家。
    assert replay([(1, [11, 7]), (1, [])], 2) == (13, 20, 13)
    assert replay([(1, [9, 9]), (1, [])], 2) == (11, 20, 11)


def coverage():
    # 子任务全都完成，但协调者可能把同一批店重复派给两组。
    groups = [set(range(i, i + 4)) for i in (1, 5, 9)]
    for batches, expected in [(groups, 12), ([groups[0], groups[1], groups[0]], 8)]:
        requested = sum(map(len, batches))
        unique = len(set.union(*batches))
        print(f"完成 {requested} 条查询，覆盖 {unique}/12 家店")
        assert requested == 12 and unique == expected

    # 教学用奖励定义与权重。每行依次是创建奖励、完成率和全局覆盖率。
    policies = np.array([[0, 0, 1], [1, 1, 8 / 12]])
    early = policies @ [0.2, 0.2, 1]
    late = policies @ [0, 0, 1]
    print(f"重复派工方案的奖励从 {early[1]:.3f} 降至 {late[1]:.3f}")
    assert early[1] > early[0] and late[1] < late[0]


if __name__ == "__main__":
    report_scores()
    compare_plans()
    coverage()
