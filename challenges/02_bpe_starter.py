"""实现一轮 BPE 计数与合并。

实现下方 TODO。仓库根目录自测命令为 python3 challenges/check.py 02-bpe
"""
from collections import Counter


def merge_round(words, new_id):
    """words 为若干独立训练单位，每项都是整数 ID 列表，new_id 尚未使用。

    统计单位内部全部相邻对，选出现次数最多、并列时整数对字典序最小者。
    逐个单位从左向右做一次非重叠替换。返回 (获选二元组, 新的列表的列表)。
    没有可合并的对时返回 (None, 原内容的副本)。不修改或复用原列表。
    此处沿用本库教学脚本的平局规则，完整课程的字节串平局规则另见讲义。
    """
    # TODO 约 18 行。先统计所有单位，选出一对，再重新扫描每个单位。
    # 一次匹配成功后，要消耗掉这一对的两个符号。
    raise NotImplementedError("请实现 merge_round")
