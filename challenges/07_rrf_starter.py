"""按名次融合多路检索结果。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 07-rrf
"""
from collections import defaultdict
import math


def fuse(rankings, k, c=60):
    """对若干路检索的文档 ID 榜单做 RRF，返回前 k 个 (文档 ID, 得分)。

    每路按首次出现稳定去重，去重后从 1 开始计名次。出现一次贡献 1/(c+rank)，
    缺席贡献 0。总分由高到低排，完全相同的分数按字符串 ID 升序。
    k 是非负整数，c 是非负有限浮点数，参数非法时抛 ValueError。
    榜单和文档 ID 列表可为空。同一文档在不同榜单上分别计分。
    """
    # TODO 约 12 行。每路重新计名次，把完整候选集合的贡献累加，再取前 k。
    raise NotImplementedError("请实现 fuse")
