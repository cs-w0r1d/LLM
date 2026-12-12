"""在同题短答与长答的合成记录上计算预算分配、配对翻转和选择偏差。"""
from collections import Counter


def records(group, counts):
    # 每组依次是都对、仅短答对、仅长答对、都错。
    for scores, count in zip([(1, 1), (1, 0), (0, 1), (0, 0)], counts):
        for _ in range(count):
            yield group, *scores


def main():
    rows = [*records("A", [33, 3, 1, 3]), *records("B", [22, 4, 12, 22])]
    print(Counter((s, l) for _, s, l in rows))
    # 假定 A/B 类别在生成前就能由题型确定。
    policies = {
        "全短": [False] * len(rows),
        "全长": [True] * len(rows),
        "B 类长答": [group == "B" for group, _, _ in rows],
        "先看答案再选（不可部署）": [long > short for _, short, long in rows],
    }
    outputs = []
    for label, picks in policies.items():
        correct = sum(long if pick else short for pick, (_, short, long) in zip(picks, rows))
        tokens = sum(1600 if pick else 400 for pick in picks)
        print(label, "正确", correct, "选中输出长度之和", tokens)
        outputs.append((correct, tokens))
    assert outputs == [(62, 40000), (68, 160000), (70, 112000), (75, 55600)]
    # 末行只统计选中结果的长度。两份结果全生成需 200000 token。
    assert sum(n for _, n in outputs[:2]) == 200000


if __name__ == "__main__":
    main()
