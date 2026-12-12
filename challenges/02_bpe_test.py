"""实现一轮 BPE 计数与合并的单元测试。参数 s 由 check.py 注入，指向被测模块。"""
from copy import deepcopy


def case_overlap(s):
    """统计重叠对，却不能重叠替换"""
    words = [[3] * 5, [1, 2], [1, 2], [1, 2]]
    pair, result = s.merge_round(words, 9)
    assert pair == (3, 3), "四次 (3,3) 应超过三次 (1,2)"
    assert result == [[9, 9, 3], [1, 2], [1, 2], [1, 2]]


def case_tie(s):
    """平局按编号比较，不依赖样本顺序"""
    words = [[7, 2], [2, 9], [2, 3]]
    for order in [words, words[::-1]]:
        assert s.merge_round(order, 15)[0] == (2, 3)


def case_boundaries(s):
    """不跨单位合并，空单位原样保留"""
    for words in [[], [[], [1], [2], [1], [2]]]:
        pair, got = s.merge_round(words, 9)
        assert pair is None and got == words
        assert got is not words and all(a is not b for a, b in zip(words, got))


def case_immutable(s):
    """输入不能被改写或直接复用"""
    words = [[1, 2, 3], [], [1, 2], [4]]
    before = deepcopy(words)
    _, result = s.merge_round(words, 9)
    assert result == [[9, 3], [], [9], [4]]
    assert before == words and all(a is not b for a, b in zip(words, result))


def case_second_round(s):
    """下一轮必须基于新符号重计频数"""
    words = [list(b"low"), list(b"low"), list(b"lower")]
    pair, first = s.merge_round(words, 256)
    assert pair == (108, 111)
    assert s.merge_round(first, 257) == ((256, 119), [[257], [257], [257, 101, 114]])
