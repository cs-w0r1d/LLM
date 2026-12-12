"""实现一轮 BPE 计数与合并。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 02-bpe --reference
"""
from collections import Counter


def merge_round(words, new_id):
    """words 为若干独立训练单位，每项都是整数 ID 列表，new_id 尚未使用。

    统计单位内部全部相邻对，选出现次数最多、并列时整数对字典序最小者。
    逐个单位从左向右做一次非重叠替换。返回 (获选二元组, 新的列表的列表)。
    没有可合并的对时返回 (None, 原内容的副本)。不修改或复用原列表。
    此处沿用本库教学脚本的平局规则，完整课程的字节串平局规则另见讲义。
    """
    counts = Counter()
    for word in words:
        counts.update(zip(word, word[1:]))
    if not counts:
        return None, [word.copy() for word in words]
    pair = min(counts, key=lambda p: (-counts[p], p))
    merged = []
    for word in words:
        out = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i+1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(word[i])
                i += 1
        merged.append(out)
    return pair, merged
