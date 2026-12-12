# 离散扩散语言模型：从掩码恢复到并行解码

在词表上定义“加噪”可以像随机遮住句子中的词一样简单，真正棘手的是怎样一次恢复多个位置，同时保留词与词之间的依赖。

```mermaid
flowchart LR
  N0["选取掩码率"] --> N1["破坏目标序列"] --> N2["双向预测"] --> N3["分批揭示"] --> N4["检查一致性"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 从高斯转移到离散转移

连续图像上可以加高斯噪声，token 编号之间的数值距离却没有这样的语义。D3PM 用行随机矩阵 $Q_t$ 描述第 $t$ 步从一个离散状态转移到另一个状态的概率。将干净 token 表示为独热行向量 $e_i$，则第 $t$ 步的边缘分布为 $e_i Q_1\cdots Q_t$。可以向均匀分布随机替换，也可引入专门的吸收状态 $M$。

吸收掩码过程一旦进入 $M$ 就保持掩码。设连续时间从 0 到 1，时刻 $t$ 的累计掩码概率为 $t$。给每个位置抽取一个独立的均匀随机数 $u$，当 $u\le t$ 时将它遮住，就能构造一条嵌套路径。反向从 $t$ 走到 $s<t$，当前已被遮住的位置恢复的概率为

$$
P(u>s\mid u\le t)=1-\frac{s}{t}.
$$

例如从 0.8 退到 0.6，当前掩码中平均有四分之一被揭示。对未知内容仍需模型预测，时间表只决定何时揭示。

## 训练怎样加权

在常见的掩码扩散参数化下，已知位置直接复制，模型仅对被遮住的位置预测原 token。线性累计掩码率、均匀时间采样下，连续时间负对数似然上界对应的每位置损失可写作

$$
\mathbb E_{t,x_t}\left[
-\frac{1}{Lt}\sum_{i=1}^{L}\mathbf 1[x_t^i=M]\log p_\theta(x_0^i|x_t)
\right].
$$

这里 $L$ 是有效目标长度。$1/t$ 抵消掩码数量随 $t$ 增长的趋势。若 100 个目标在 $t=0.2$ 时恰好遮住 16 个，损失分母是 20。直接除以实际遮住的 16 个会改变单样本权重。实现时避免采到精确的零，留意小时间的高方差。监督微调可保持提示词可见，仅遮住回答并从损失中排除填充区。

```python
# 伪代码，t 的形状为 [batch, 1]，每行至少含一个目标
t = sample_uniform_open_interval(batch, 1)
masked = (rand_like_float(ids) < t) & target_mask
xt = where(masked, MASK, ids)
logits = bidirectional_transformer(xt, padding_mask)
nll = cross_entropy_per_position(logits, ids)
weighted_sum = where(masked, nll, 0).sum(-1) / t.squeeze(-1)
loss = mean(weighted_sum / target_mask.sum(-1))
```

## 为什么全并行会破坏一致性

假设数据只有等概率的 AA 和 BB 两种序列。全遮住时，每个位置的最优预测都是 A 和 B 各占一半。若两个位置独立同时抽样，则 AB 与 BA 合计出现 50%，尽管单个位置的边缘概率完全正确。先抽一个位置，再条件于它重算另一个位置，可以恢复正确的联合分布。

运行 [并行揭示实验](../examples/05_masked.py)，用精确条件概率替代网络。若每个位置独立选择 $K$ 轮中一轮揭示，两个位置同轮的概率是 $1/K$，因此非法序列率恰为 $1/(2K)$。这说明减少轮数为何会损害质量，实际模型还会叠加预测误差。

## 从 LLaDA 到块扩散

LLaDA 展示了大规模预训练和指令微调下的掩码扩散语言建模。推理时可按置信度保留候选，暂缓不确定的位置。这种启发式选择会改变采样分布，过早确定的错误可能影响后续恢复。评估时应披露掩码选择规则、总轮数和目标长度。

全双向注意力下，后续内容变化会影响已揭示位置的隐藏状态，直接复用自回归 KV 缓存可能产生过期值。块扩散让已完成块仅依赖更早的块，在当前块内双向去噪，以换取前缀缓存能力和可变长度。衡量性能时同时报告首个可读块延迟、有效输出吞吐、缓存占用和相同生成质量下的总耗时。

## 延伸阅读

- [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) 比较不同转移矩阵对学习任务的影响。
- [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) 推导掩码扩散的连续时间目标。
- [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) 对照 LLaDA 的预训练、微调与采样算法。
- [Block Diffusion](https://arxiv.org/abs/2503.09573) 观察块大小与缓存复用的权衡。
