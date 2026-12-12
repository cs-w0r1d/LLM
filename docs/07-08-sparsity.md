# 前沿精读：稀疏计算、稀疏注意力与条件记忆

当模型不能同时读完全部历史、运行全部参数、把全部知识放进显存时，可以分别选择专家、上下文位置和查表地址。

```mermaid
flowchart LR
  N0["识别瓶颈"] --> N1["选择稀疏维度"] --> N2["构造候选"] --> N3["执行计算"] --> N4["验证质量与成本"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 三个容易混淆的 Top-k

假设一个客服问题提到了两年前的订单编号。模型既要识别订单号这种模式，又要从本次输入中找到对应条款，还可能需要查询更新过的外部订单库。不同路线能解决的问题差别很大。

| 机制 | 选择对象 | 消耗的资源 | 首先检查 |
| --- | --- | --- | --- |
| MoE | 每层少数几个专家 | 专家权重、跨卡交换 | 专家负载和丢弃率 |
| 稀疏注意力 | 当前查询相关的历史位置 | 索引计算、缓存读取 | 关键证据召回率 |
| 条件记忆 | 局部模式对应的表项 | 表空间、主机与设备传输 | 冲突、命中与传输覆盖 |
| 外部检索 | 可独立更新的文档或记录 | 索引、重排、上下文 | 时效、权限、引用一致性 |

## 从 DeepSeek-V3 到 V3.2-Exp

V3 同时使用 MLA 和专家混合。MLA 压缩要保存的键值表示，MoE 减少每个 token 实际执行的前馈计算。缓存变小后，读完整个超长历史仍然昂贵。V3.2-Exp 探索的 DSA 先让轻量索引器给已有位置打分，选择少量候选，再运行更贵的注意力。

设上下文长 $L$，候选数 $k$，每个位置的索引成本 $c_i$，完整注意力成本 $c_a$。用非常粗略的时间模型比较一次解码：

$$
T_{\mathrm{sparse}} \approx L c_i + T_{\mathrm{select}} + k c_a + T_{\mathrm{gather}},
\qquad T_{\mathrm{dense}}\approx L c_a.
$$

若 $L=65536$、$k=2048$，只看候选数会期待 32 倍收益。假设索引耗时占原稠密操作的 10%，筛选与不连续读取另占 7%，总占比约 20.1%，该操作约快 5 倍。若原来它只占请求时间的一半，整体加速仅约 1.67 倍。这里所有比例都是算例，实际需要在目标硬件上测。按位置扫描的索引器也会随历史增长，不能把整个算法称为常数时间。

```python
# 示意一个查询位置，先满足因果与文档边界，再选择候选
valid = (positions <= t) & (document_id == current_document)
ids = positions[valid]
scores = index_score(query_index, key_index[ids])
selected = ids[topk_indices(scores, min(k, len(ids)))]
result = attention(q, keys[selected], values[selected])
```

用稠密基线测候选集覆盖的注意力质量 $m=\sum_{j\in S}p_j$。若所有值向量范数不超过 $B$，对原分数只做截断再归一化，则两种输出之差的范数至多为 $2B(1-m)$。证明只需把全量输出写成入选和未入选两组均值的凸组合。该界针对单头单层，换模型或跨层累积后不能直接保证答案正确。测试要包含远距离、多跳和冲突证据。

## Engram 把哪些工作交给表

2026 年的 Engram 研究把常见局部模式的表示交给可学习的查找表。把多个长度的连续 token 组规范化后进行多头哈希，在各表取出向量，再由当前隐藏状态门控融合。哈希冲突时，相同地址可能服务于多个模式，门控能利用上下文抑制不匹配的信息。地址主要由输入决定，为提前搬运主机里的表项创造机会。

这里的常数复杂度指固定长度、固定哈希头数的单次寻址。表规模扩大后，缓存未命中、带宽与随机访问仍会限制吞吐。它也不能代替有权限校验和实时更新的订单数据库。要测试“记忆是否值得”，可以固定总参数量与训练 FLOPs，逐步将预算从专家转向记忆表，再分别比较事实问答、长尾词和多步推理。另做一次固定 GPU 显存的实验，明确是否把主机内存与传输时间计入了成本。

## 延伸阅读

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) 对照 MoE、MLA 和系统优化的分工。
- [DeepSeek-V3.2-Exp 官方实现](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) 读稀疏注意力的实验动机与对照设置。
- [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) 关注索引器的训练方式和长序列成本。
- [Engram：Conditional Memory via Scalable Lookup](https://github.com/deepseek-ai/Engram) 结合论文和实现检查条件记忆的预算分配。
