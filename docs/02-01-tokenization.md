# 分词器如何分配模型的阅读预算

同样是三个 UTF-8 字节，英文 low 和中文「低」都可能被切成一个或三个 token，差异来自训练语料和切分规则。

```mermaid
flowchart LR
  N0["采样语料"] --> N1["文本规范化"] --> N2["预切分"] --> N3["学习词表"] --> N4["编码与回环验证"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 从字节开始手算 BPE

沿着 Stanford CS336 的路线，先确定数据如何进入模型，再谈训练规模。把每个 UTF-8 字节映射到 0 至 255，保留全部字节就能表示任何合法 UTF-8 字符串。假设预切分得到 `low, low, lower`。相邻对 `lo` 和 `ow` 都出现三次，按整数对字典序选 `lo`，给它 ID 256。重新统计，`(256, w)` 出现三次，合并为 257。此时 `lower` 编码为 `[257, 101, 114]`。

```text
repeat until vocabulary reaches budget or no pair remains:
    pair = most_frequent_adjacent_pair(units)
    record(pair, next_id)
    replace_nonoverlapping_left_to_right(units, pair, next_id)
```

`aaaaa` 有四个相邻的 `aa`，左到右实际只替换两处。推理要按学到的优先级合并，不能根据新句子重新统计频率。工业实现通常对相同预切分片段计数加权，用倒排表定位受影响的片段，再局部更新相邻对。堆中旧计数应在弹出时复核，否则一次错误会改变之后的整个词表。

## Unigram 为什么可能给出另一种切分

Unigram 从较大的候选片段集合出发，假设一条切分路径的概率是各片段概率之积。给定字符串，Viterbi 算法在合法边界上找最高分路径。令 $s_0=0$，不可达位置初始为负无穷。

$$
s_j=\max_{i<j,\,x_{i:j}\in V}\{s_i+\log p(x_{i:j})\}
$$

假设 `ab` 的概率为 0.03，`a` 和 `b` 的概率分别为 0.2、0.3，那么拆分路径概率 0.06 更高。训练时用前向后向算法累计各路径下的期望计数，更新概率，再逐轮裁掉移除后损失增加较小的片段，同时保留必要的基础字符。采样多条路径可增加切分多样性。SentencePiece 可以训练 Unigram 或 BPE，具体是否规范化、是否具备字节回退要单独检查。

## 如何选择面向多语的词表

固定词表大小，分别用偏英文和偏中文的混合语料训练，评估集用同义平行句、源代码、罕见姓名和表情符号。报告每语种的平均及 P95 token 数、字节数除以 token 数、超出上下文的文档比例。比较同义句能揭示相同语义需要多少窗口，比较字节压缩率能估算存储开销，两者回答的问题不同。

扩大词表会占用参数和输出计算。隐藏维度 4096 时，多加 32,000 个条目会让一张嵌入表增加 131,072,000 个参数。权重共享时输出层可复用这张表，完整 softmax 仍要计算新增类别的分数。应同时测量单位时间处理的原始文本量。

### 最容易漏掉的三个测试

- 合并字节后再做 UTF-8 解码。单个 token 可能只占汉字的一部分，逐个解码可能引入替换字符。
- 确认回环契约。若配置了 Unicode 规范化，就比较规范化后的预期文本，尤其检查全角数字、换行与缩进。
- 保留特殊标记的独立 ID。普通文本中出现字面量结束符时，显式决定是否允许系统把它解释为控制标记。

运行 [字节 BPE 实验](../examples/02_bpe.py)，只改变训练语料，在 258 词的预算下观察中英文切分长度对调。再试着取消频次平局规则，检查不同输入顺序能否得到相同词表。

## 延伸阅读

- [Stanford CS336，2025](https://stanford-cs336.github.io/spring2025/) 从第一份作业中的分词器开始，逐步完成语言模型的训练。
- [Sennrich 等，2016，Subword Units](https://arxiv.org/abs/1508.07909) 从罕见词问题理解 BPE 在子词建模中的用途。
- [Kudo，2018，Subword Regularization](https://arxiv.org/abs/1804.10959) 重点读 Unigram 词表裁剪和切分采样。
- [Kudo 与 Richardson，2018，SentencePiece](https://arxiv.org/abs/1808.06226) 对照空白字符表示和语言无关的预处理设计。
