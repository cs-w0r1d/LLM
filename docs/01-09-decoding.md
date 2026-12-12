# 从温度采样到结构化输出

给定同一组分数，搜索目标、截断顺序与语法限制会改变最终文本，甚至改变系统能否解析它。

```mermaid
flowchart LR
  N0["读取末位分数"] --> N1["排除非法候选"] --> N2["温度缩放"] --> N3["截断与归一化"] --> N4["选择词元"] --> N5["更新语法状态"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N5 last
```

## 贪心选择为什么会错过高概率序列

假设第一个词只有 A 和 B，概率分别为 0.6 和 0.4。选 A 后第二步最可能的词概率为 0.5，选 B 后为 0.9。若第二步后总是结束，贪心路径概率为 0.3，另一条路径却达到 0.36。每一步选最高分并不能保证完整序列的联合概率最高。

束搜索（beam search）保留若干高分前缀，每次扩展后按累计对数概率剪枝。保留宽度为 2 即可解决上例，更长的序列仍可能在早期丢失最终优胜者。原始累计分数每步都不增加，易偏好短答案。长度归一化可以调整这种倾向，但会改变搜索目标。翻译等有较明确目标的任务可先试束搜索，开放式写作则需要额外评估重复度和多样性。

## 从温度到候选截断

令 $z_i$ 为调整后的分数。正温度 $\tau$ 下的采样概率为

$$
p_i=\frac{\exp((z_i-\max_j z_j)/\tau)}{\sum_j\exp((z_j-\max_j z_j)/\tau)}
$$

当 $\tau=0.5$ 时，相对概率比被平方。若原来两词概率比为 3 比 1，调整后变为 9 比 1。温度为 0 常被接口约定为贪心选择，应单独分支，防止除零。不同设备、归约顺序和并列分数处理仍可能造成输出差异。

- **Top-k** 保留得分最高的固定数量。模型高度确信时也可能纳入大量低质量候选。
- **Top-p** 按概率降序，取累计质量首次达到阈值的最短前缀。若概率为 $(0.5,0.3,0.15,0.05)$，阈值为 0.75，则保留前两项，重新归一化为 $(0.625,0.375)$。跨越阈值的项也要保留。
- **Min-p** 以最高概率的某个比例作为门槛。在分布尖锐时自动提高绝对阈值。在分布平坦时，仍可能有许多候选通过。

温度与 Top-p 的先后会改变候选集。记录采样设置时应同时记下顺序、重复惩罚、随机种子、停止词与最大 token 数。对事实问题，建议用固定问题集重复采样，分别统计正确率、重复率与拒答比例。

## 把输出约束成机器可读格式

若只允许返回 `{"flag":true}` 或 `{"flag":false}`，可以将合法集合构造成前缀树。每轮沿候选 token 对应的完整字节串试走，失败则将分数设为负无穷。仅当当前状态已接受一个完整结果时允许 EOS。约束必须先于候选截断，否则最高分候选若全都非法，会造成空集合。

```text
state = grammar.start
while budget remains:
    legal = grammar.valid_tokens(state, tokenizer)
    if legal is empty: return constraint_error
    logits = mask_invalid(model(prefix), legal)
    token = sample_with_temperature_and_top_p(logits)
    if token == EOS: return validated_parse(prefix)
    state = grammar.consume(state, token.bytes)
    prefix.append(token)
return incomplete_output
```

有限列表可直接枚举。处理任意嵌套的对象或数组时，需要能追踪栈的语法解析器，并注意引号、转义、UTF-8 跨 token 边界和一个 token 跨越多个语法符号的情况。工程实现会缓存可复用状态下的合法 token 集合，减少逐词扫描词表的成本。

运行 [受约束采样实验](../examples/01_decode.py)，非法候选 `x` 总能获得最高模型分数，程序仍应输出 100 个可解析且类型正确的结果。这里的随机分数没有事实依据。结构化输出保证的范围取决于具体约束，业务层仍需检查字段间关系、权限与数据来源，并显式处理生成被截断的情况。

## 延伸阅读

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) 阅读核采样对长尾概率、重复和多样性的影响。
- [Constrained Language Models Yield Few-Shot Semantic Parsers](https://arxiv.org/abs/2104.08768) 了解如何将形式语言约束接入增量解码。
- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) 追踪词表与有限状态机之间的预计算。
