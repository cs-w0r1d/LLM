"""验收连续草稿并回退目标缓存。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 09-verify --reference
"""


def verify(prefix, draft, predictions, remaining, eos=None):
    """返回 (本轮新增词元列表, 保留的目标缓存所对应的词元列表)，不要改写输入。

    前三个参数是整数词元 ID 列表。prefix 是已确定的前缀，末位为本轮锚点。
    draft 不含锚点。predictions[i] 是目标模型读完 prefix + draft[:i] 后
    预测的下一个词，包含草稿全部命中时的额外一项。允许空草稿。
    只接受从头连续命中的草稿，再加首处失配时的纠正词或全中的额外词。
    最多新增 remaining 个词。若指定 eos，在新增的首个 eos 处停止，保留它。
    若锚点已是 eos 或预算为零，则不新增词。无论是否结束，都按同一规则
    保留缓存，即已确定序列去掉末位，末位留作锚点。
    prefix 为空、预测数不等于草稿数加一、remaining 不是非负 Python 整数
    （布尔值不算整数）时抛 ValueError。
    """
    if not prefix or len(predictions) != len(draft) + 1:
        raise ValueError("需要锚点，且预测数应比草稿数多一")
    if type(remaining) is not int or remaining < 0:
        raise ValueError("预算须为非负整数")
    if remaining == 0 or prefix[-1] == eos:
        return [], prefix[:-1]

    accepted = 0
    while accepted < len(draft) and draft[accepted] == predictions[accepted]:
        accepted += 1
    new = (draft[:accepted] + [predictions[accepted]])[:remaining]
    if eos in new:
        new = new[:new.index(eos) + 1]

    # 目标模型读过锚点，纠正词还没有被读入。截断后也要留出末位。
    return new, prefix + new[:-1]
