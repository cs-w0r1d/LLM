# 推理蒸馏与测试时计算

面对同一笔计算预算，可以让教师生成训练数据，也可以在每次请求时多采样几条候选，关键在于最终能否把正确答案选出来。

```mermaid
flowchart LR
  N0["生成候选"] --> N1["独立验证"] --> N2["筛选去重"] --> N3["蒸馏学生"] --> N4["预算评测"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 两种知识蒸馏保留了不同信息

**分布蒸馏**要求教师能给出 token 分布。在相同词表和相同前缀下，用温度 $T$ 平滑教师与学生的 logits，最小化教师到学生的 KL 散度，同时保留真实标签的交叉熵。

$$
L=(1-\alpha)L_{\rm CE}+\alpha T^2D_{\rm KL}\!\left(\operatorname{softmax}(z_T/T)\Vert\operatorname{softmax}(z_S/T)\right).
$$

这里 $z_T$ 表示教师 logits，$z_S$ 表示学生 logits。乘以 $T^2$ 用于补偿高温下梯度尺度的变化。教师认为次优的候选也会传递信息。若只能取得 top-k 概率，需注明尾部概率的处理方法。教师和学生分词不一致时，相同 token 编号可能指向完全不同的文本。

**序列蒸馏**使用教师生成的完整文本，学生用自己的 tokenizer 重新编码，执行监督微调。它适合异构词表和只提供文本的教师。对推理题，可保留经核验的解法和答案，比较只学答案、学习精简解法、学习多种解法三组的效果。教师写得流畅或最后数值恰好正确，都不能证明每一步都有效。

## 建立一条可审计的筛选流程

```python
# 伪代码，先按来源与模板族隔离测试集
for prompt in train_prompts:
    candidates = teacher.sample(prompt, n=8, max_tokens=2048)
    valid = [c for c in candidates if verify(prompt, c) == "pass"]
    unique = deduplicate_solutions(valid)
    selected = choose_diverse(unique, limit=2)
    for answer in selected:
        save(prompt, answer, teacher_version, verifier_version)
```

拒绝采样会让简单题贡献更多样本。逐题限制入选数，同时汇报各难度区间的覆盖率和全错比例。对全错组抽样人工检查，区分题目歧义、验证器误拒与教师能力不足。学生训练时总看到教师前缀，自己生成时一旦偏离就可能无法恢复。可额外收集学生生成中的错误前缀，安排教师纠错或基于结果验证做在线训练。

## 多次生成后怎样做决定

| 方法 | 如何使用额外预算 | 主要风险 |
| --- | --- | --- |
| 自洽投票 | 独立生成，规范化最终答案后按票数选择 | 候选共享系统性错误 |
| Best-of-N | 对完整回答打分取最高者 | 极端高分可能来自打分器漏洞 |
| 逐步搜索 | 扩展若干解题前缀，用过程分数剪枝 | 早期误判会删掉正确路径 |
| 迭代修订 | 保留上一版答案与检查反馈，再生成一版 | 缺少可靠反馈时可能改错原本正确的答案 |

设某题每次独立答对的概率为 0.6。采样三次，至少一次正确的概率是 $1-0.4^3=0.936$。在二分类情形，多数票答对要求至少两次正确，概率只有 $3\times0.6^2\times0.4+0.6^3=0.648$。当单次概率为 0.4，多数票反而降到 0.352。运行[采样预算实验](../examples/03_sampling.py)观察 31 次投票后的差距。开放式问答可能有多种错误答案并分散票数，需按实际答案分布重新评估。

### pass@k 与交付准确率分开报告

对同一道题已有 $n$ 个样本，其中 $c$ 个通过，均匀无放回抽出 $k\le n$ 个时，至少一个通过的概率是

$$
1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
$$

若 $n=10,c=2,k=3$，结果为 $1-56/120\approx46.7\%$。对各题取均值可估计 pass@3。该指标依赖事后判定，真实系统还要报告最终选中答案的正确率、总生成 token、验证器调用次数和 P95 延迟。

## 决定多花在哪里

先测单次回答，再按同一总 token 上限比较长思考和并行短采样。对高频任务，若额外蒸馏成本为 $C$，学生每次请求节约 $d>0$，达到同等质量后约需 $C/d$ 次请求摊平成本。对低频难题，可以按验证结果提前停止。预算控制规则只能在验证集调参，留出集用于最后一次对照。

## 延伸阅读

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) 推导温度与梯度尺度的关系。
- [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) 查看采样多样性与投票增益。
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) 核对 pass@k 估计式与样本数限制。
- [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) 比较不同难度下搜索与修订的预算分配。
