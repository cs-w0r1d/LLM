"""按名次融合多路检索结果的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
from math import isclose
from unittest import TestCase


def case_joint(s):
    """单路排名第二的文档可能在融合后第一，先截断会漏掉"""
    rankings = [["A", "K"], ["B", "K"]]
    top = s.fuse(rankings, 1)
    assert len(top) == 1 and top[0][0] == "K"
    assert isclose(top[0][1], 2/62)


def case_duplicate(s):
    """路内重复项不额外计分，也不挤占别人的名次"""
    out = s.fuse([["B", "B", "A", "C"], ["A"]], 3, c=0)
    assert out == [("A", 1.5), ("B", 1.), ("C", 1/3)]


def case_tie(s):
    """同分时用 ID 排序，不能依赖遍历顺序"""
    for lists in [[["b"], ["a"]], [["a"], ["b"]]]:
        assert s.fuse(lists, 5, c=1) == [("a", .5), ("b", .5)]


def case_empty(s):
    """空榜单、零配额与缺席文档"""
    assert s.fuse([], 4) == [] and s.fuse([["d"]], 0) == []
    assert s.fuse([[], ["d"], []], 1) == [("d", 1/61)]


def case_invalid(s):
    """非法名额或平滑参数应抛出 ValueError"""
    for k, c in [(-1, 0), (2.5, 0), (True, 0), (1, -1), (2, float("inf"))]:
        with TestCase().assertRaises(ValueError):
            s.fuse([], k, c)
