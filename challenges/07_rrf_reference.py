"""按名次融合多路检索结果。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 07-rrf --reference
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
    if type(k) is not int or k < 0 or c < 0 or not math.isfinite(c):
        raise ValueError("检查 k 或 c")
    contributions = defaultdict(list)
    for ranking in rankings:
        ordered = dict.fromkeys(ranking)
        for rank, doc in enumerate(ordered, start=1):
            contributions[doc].append(1 / (c + rank))
    # 使用 fsum 减少求和顺序对相同分值的影响。
    scores = [(doc, math.fsum(parts)) for doc, parts in contributions.items()]
    scores.sort(key=lambda pair: (-pair[1], pair[0]))
    return scores[:k]
