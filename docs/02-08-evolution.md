# 从 BERT、GPT 到 Llama，怎样读懂预训练路线

沿着输入可见范围、生成接口和计算预算三条线索读原论文，可以分清模型能力变化来自训练目标、架构还是规模。

```mermaid
flowchart LR
  N0["选择下游任务"] --> N1["对照信息可见性"] --> N2["检查预训练目标"] --> N3["核算数据与算力"] --> N4["复核评测协议"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 2018 年的两条路线

先拿同一句话做实验，原句为「银行批准了贷款」。早期 GPT 在单向 Transformer 上学习续写，看到「银行批准了」时预测下一个词元。BERT 将一部分位置选作预测目标，能利用两侧上下文，从「银行 [MASK] 了贷款」恢复被遮住的片段。为简化比较，这里假设「批准」恰好是一个词元。

BERT 原论文选择约 15% 的词元作监督，其中约 80% 换成掩码，10% 换成随机词元，10% 保持原样，还训练下一句预测任务。读论文时要问双向信息是否能在部署中获得。句子分类时全文已经存在，双向编码自然合适。实时写作只能访问当前前缀，因果模型可以逐步追加输出并复用历史缓存。

## 从微调迁移到上下文示例

GPT-2 将很多任务写成自然的文本续写形式。GPT-3 系统比较零样本、单样本和少样本提示，展示大模型如何利用演示样例完成任务。上下文学习时参数固定，样例本身占据上下文窗口。监督微调把样例转成梯度，部署时通常不必重复传入相同的演示。比较两条路线还要考虑训练费用和单次请求的提示长度。

```text
for test_item in held_out_items:
    demos = select_examples(train_only, k)
    prefix = format_task(demos, test_item.input)
    for answer in candidate_answers:
        score[answer] = sum_logprob(answer, given=prefix)
    record(argmax(score), test_item.label)
```

候选答案越长，累加对数概率通常越低。需要事先决定是按整段概率、长度归一化，还是改用同长度选项标签。保持选项顺序、分隔空格和分词规则一致，并报告更换演示样例后的波动。

## T5 和 UL2 如何统一不同任务

T5 将分类、翻译、摘要都变成文本到文本任务。编码器双向读取输入，解码器自回归生成输出，借助交叉注意力读取编码结果。预训练时把若干跨度替换为不同的哨兵，解码器只生成对应的缺失片段和分隔标记。相比逐位置独立恢复，目标序列中的多个词可以互相提供生成历史。

UL2 进一步混合三类任务。R 类恢复普通短跨度，S 类给定连续前缀生成后缀，X 类用更长跨度或更高噪声率迫使模型整合更远信息。模式标记可以提示模型所需行为。理解 UL2 的关键在于把网络结构与训练目标拆开讨论，同一套编码器和解码器可以接收多种可见范围的样本。

## Llama 系列把哪些变量推高了

| 模型 | 论文披露的典型规模 | 阅读时应关注 |
| --- | --- | --- |
| LLaMA，2023 | 7B 训练约 1T token，65B 约 1.4T | Pre-Norm、RMSNorm、SwiGLU、RoPE 及较小模型的长训练 |
| Llama 2，2023 | 主系列训练 2T token，窗口 4096 | 较大模型的 GQA、基础版与聊天版不同训练阶段 |
| Llama 3.1，2024 | 405B 模型预训练约 15.6T token，支持 128K 上下文 | 词表、数据筛选、多语比例、长上下文扩展与分阶段训练 |

以 7B 参数和 1T token 为例，每个参数约对应 143 个 token，显著高于 Chinchilla 的经典案例。推理规模受限、允许增加训练开销时，这种选择可能合理。跨代比较时还要考虑词表变化，同样数量的 token 不一定覆盖同样数量的中文或代码。128K 的最终支持长度也不表示整个预训练都采用这个长度。

### 阅读练习

挑一个共同基准，用表格记录模型版本、基础版或对齐版、题库版本、样例数量、提示格式、解码与评分方式、污染检查。若其中一篇报告使用思维链，另一篇直接输出答案，就把二者标成不同协议。若要归因于某个架构改动，优先查找固定训练设置的消融实验。模型排行榜只能给出特定协议下的结果。

## 延伸阅读

- [Radford 等，2018，GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) 检查不同下游任务怎样转为有序输入。
- [Devlin 等，2018，BERT](https://arxiv.org/abs/1810.04805) 对照双向模型如何适配分类任务。
- [Radford 等，2019，GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) 阅读零样本评测如何组织文本格式。
- [Brown 等，2020，GPT-3](https://arxiv.org/abs/2005.14165) 对照几种样例数量下的上下文学习结果。
- [Raffel 等，2019 预印本，T5](https://arxiv.org/abs/1910.10683) 查看各种任务怎样统一成文本输入和文本输出。
- [Tay 等，2022，UL2](https://arxiv.org/abs/2205.05131) 追踪混合去噪目标的定义和消融。
- [Touvron 等，2023，LLaMA](https://arxiv.org/abs/2302.13971) 比较不同参数规模对应的训练 token 数。
- [Touvron 等，2023，Llama 2](https://arxiv.org/abs/2307.09288) 区分基础模型预训练和聊天模型对齐的消融。
- [Dubey 等，2024，The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) 检查数据、架构和上下文扩展章节。
