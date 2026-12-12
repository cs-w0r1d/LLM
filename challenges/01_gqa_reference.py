"""带缓存做一步分组查询注意力。

参考实现。仓库根目录自测命令为 python3 challenges/check.py 01-gqa --reference
"""
import numpy as np


def decode(q, k, v, cache_k, cache_v):
    """单条序列生成一步。q 为 [H,D]，新 k、v 为 [G,D]，旧缓存为 [T,G,D]。

    输入均为浮点数组且已完成位置变换，G、H、D 大于零。相邻 H/G 个查询头
    共享一组 KV，H 必须是 G 的整数倍。仅 T 可以为 0。
    返回 (输出 [H,D], 新键缓存 [T+1,G,D], 新值缓存 [T+1,G,D])。
    使用 1/√D 缩放和稳定 softmax，包含当前位置，不修改输入。形状非法抛 ValueError。
    """
    if q.ndim != 2 or k.ndim != 2 or k.shape != v.shape:
        raise ValueError("检查新查询、键和值的头与通道")
    h, d = q.shape
    g = k.shape[0]
    if g == 0 or h == 0 or d == 0 or h % g or k.shape[1] != d:
        raise ValueError("检查查询头分组和头宽")
    if cache_k.shape[1:] != (g, d) or cache_v.shape != cache_k.shape:
        raise ValueError("缓存的形状必须为 [T,G,D]")
    keys = np.concatenate([cache_k, k[None]], axis=0)
    values = np.concatenate([cache_v, v[None]], axis=0)
    groups = q.reshape(g, h // g, d)
    logits = np.einsum("grd,tgd->grt", groups, keys) / np.sqrt(d)
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    out = np.einsum("grt,tgd->grd", weights, values)
    return out.reshape(h, d), keys, values
