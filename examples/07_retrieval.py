"""混合检索实验。比较 BM25、双塔式向量检索和 RRF，用精确搜索做基线。"""
from collections import Counter
from math import log, log2
import numpy as np

# 预先分词，以免实验依赖外部分词服务。实际系统还要对索引进行权限隔离。
records = [
    ("d1", "public", 2, "关闭 自动 续费 会员 设置"),
    ("d2", "public", 2, "取消 订单 取消 申请"),
    ("d3", "public", 2, "扣款 记录 查询 会员 账单"),
    ("d4", "public", 2, "E42 会话 到期 重新 登录"),
    ("d5", "public", 2, "E41 密码 过期 修改 密码"),
    ("d6", "staff", 2, "取消 自动 扣款 内部 说明"),
    ("d7", "public", 1, "取消 自动 扣款 已废止 流程"),
]
docs = {key: text.split() for key, role, version, text in records
        if role == "public" and version == 2}
queries = [("取消 自动 扣款", {"d1"}), ("E42 登录 失败", {"d4"})]

# 手工概念向量用于隔离研究融合排序，不代表训练得到的语义模型。
groups = ["取消 关闭", "续费 自动 扣款 会员", "订单 申请", "查询 记录 账单",
          "会话 登录 失败", "到期 过期", "密码 修改"]
basis = {word: row for row, group in zip(np.eye(len(groups)), groups)
         for word in group.split()}


def embed(tokens):
    vector = sum((basis[t] for t in tokens if t in basis), np.zeros(len(groups)))
    return vector / max(1e-12, np.linalg.norm(vector))


def dense(tokens):
    matrix = np.stack([embed(doc) for doc in docs.values()])
    return dict(zip(docs, matrix @ embed(tokens)))


def bm25(tokens, k1=1.2, b=0.75):
    n = len(docs)
    avg = sum(map(len, docs.values())) / n
    scores = dict.fromkeys(docs, 0.0)
    for t in set(tokens):
        df = sum(t in doc for doc in docs.values())
        idf = log(1 + (n - df + 0.5) / (df + 0.5))
        for key, doc in docs.items():
            tf = Counter(doc)[t]
            norm = k1 * (1 - b + b * len(doc) / avg)
            scores[key] += idf * (k1 + 1) * tf / (tf + norm)
    return scores


def rank(scores, k=2):
    return sorted((d for d in scores if scores[d] > 0), key=lambda d: (-scores[d], d))[:k]


def fuse(lists, c=60):
    scores = Counter()
    for items in lists:
        for pos, key in enumerate(items, 1):
            scores[key] += 1 / (c + pos)
    return rank(scores)


def measure(order, relevant):
    # 二元相关性下的 Recall@1、MRR@2、nDCG@2
    hits = [i for i, key in enumerate(order[:2], 1) if key in relevant]
    recall = len(set(order[:1]) & relevant) / len(relevant)
    rr = 1 / hits[0] if hits else 0.0
    dcg = sum(1 / log2(i + 1) for i in hits)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(2, len(relevant)) + 1))
    return np.array([recall, rr, dcg / ideal])


if __name__ == "__main__":
    assert set(docs) == {"d1", "d2", "d3", "d4", "d5"}
    assert rank(dense(["E42"])) == []
    assert rank(bm25(["E42"])) == ["d4"]
    metrics = []
    for query, gold in queries:
        sparse = rank(bm25(query.split()))
        semantic = rank(dense(query.split()))
        union = fuse([sparse, semantic])
        print(query, "BM25", sparse, "Dense", semantic, "RRF", union)
        assert union[0] in gold
        assert all(key in docs for key in sparse + semantic + union)
        metrics.append([measure(items, gold) for items in (sparse, semantic, union)])
    summary = np.mean(metrics, axis=0)
    assert summary[0, 0] < summary[2, 0]
    np.testing.assert_allclose(summary[2], np.ones(3))
    print("rows: BM25, Dense, RRF; columns: Recall@1, MRR@2, nDCG@2")
    print(summary.round(3))
