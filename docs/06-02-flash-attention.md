# FlashAttention 与 Triton：让注意力分块计算

即使两个键块的分数相差上千，也可以只保存每行的三个统计量，稳定地得到全局 softmax 加权结果。

```mermaid
flowchart LR
  N0["固定查询块"] --> N1["载入键值块"] --> N2["更新行最大值"] --> N3["重标定累计量"] --> N4["归一化写回"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 中间张量才是大头

先把注意力分数想成一张配对表。每一行对应一个正在查找信息的词，每一列对应一个可供参考的词。假设 8 个词能互相看到，包括自己，就有 64 个分数。若打分和归一化分两步做，第一步要把这 64 个数写进显存，第二步再读回来。

![左侧将八行八列的分数表写入显存再读回，右侧只在片上计算橙色的两行四列，并逐行更新最大值、指数和与加权和](figures/flash-tiles.svg)

右图用小格标出计算进度。先算前两行的左半边，把结果归纳成每行三个统计量。再算橙色的右半边，更新这些统计量，两行的答案就齐了。接着复用同一片 GPU 内部的快速存储，处理下面两行。图中只数程序对分数表的读写，实际显存流量还会受硬件缓存影响。

令每个头的 $Q,K,V$ 为 $N\times d$，朴素注意力先算 $S=QK^\top/\sqrt d$，再写出概率矩阵并与 $V$ 相乘。当 $N=8192$ 时，一个头的一张 BF16 分数矩阵已达 128 MiB。若有 32 个头，单层只算这张矩阵就要 4 GiB，还要付出反复读写的代价。

FlashAttention 用分块和算子融合把局部分数留在片上。对标准稠密注意力，前向的主要乘加次数依然随 $N^2d$ 增长。它改变了计算顺序与存储需求，浮点归约顺序变化会带来细小误差。

## 合并两个 softmax 分母

对同一条查询，已处理块的行最大值为 $m$，指数和为 $l$，未归一化向量为 $u=\sum_i e^{s_i-m}v_i$。新块分数是 $s$，取 $m'=\max(m,\max s)$，令 $a=e^{m-m'}$，则

$$
l'=al+\sum_j e^{s_j-m'},\qquad
u'=au+\sum_j e^{s_j-m'}v_j.
$$

最后输出 $u/l$。例如首块只有分数 1、值 2，次块只有分数 3、值 8。旧贡献应乘 $e^{-2}$，得到 $(2e^{-2}+8)/(e^{-2}+1)\approx7.285$。若各块独立归一化再平均，就会得到 5。

## 映射到 Triton

启动网格可以让每个程序实例负责一个批次、一个头里的一块查询行。下列是省略地址计算的 Triton 风格伪代码，运行时要为每个张量传入跨度和尾块边界。

```python
# q [BQ, d] 保留在片上，m、l、u 用 FP32
m, l, u = -inf, 0, 0
for start in range(0, N, BK):
    k, v = load_tile(start, other=0)
    s = tl.dot(q, tl.trans(k)) * scale
    s = tl.where(valid_and_causal, s, -inf)
    # 对标准因果自注意力，从第一个有效键块开始
    new_m = tl.maximum(m, tl.max(s, axis=1))
    a = tl.exp(m - new_m)
    p = tl.exp(s - new_m[:, None])
    u = u * a[:, None] + tl.dot(p.to(v.dtype), v)
    l = l * a + tl.sum(p, axis=1)
    m = new_m
store_valid_rows(u / l[:, None])
```

因果掩码应比较**全局位置**，完全处于未来的块可以跳过。任意稀疏掩码可能产生整行全遮挡，此时要单独保护负无穷之差，并定义空行的输出。反向传播可保存每行 $m+\log l$，重算局部概率来换取较低显存。启用 dropout 时须复现相同随机掩码。

## 优化点与验收

块变大有利于复用，超过寄存器预算却会溢出到更慢的存储。第二代改进了线程束间分工和序列方向并行，第三代针对 Hopper 让异步搬运、矩阵乘法与 softmax 重叠。选择实现前应分开测长序列预填充和单查询解码。

运行 [分块注意力对照实验](../examples/06_attention.py)，观察非整块长度、极端分数、全遮挡行的误差。移除旧分子的重标定再运行，验证断言能发现错误。

## 反向传播为什么不需要保存整个概率矩阵

设一行概率为 $p$，输出为 $o=\sum_j p_jv_j$，上游给出的梯度向量为 $g$。则对概率的偏导为 $g^\top v_j$，通过 softmax 的雅可比矩阵得到

$$
\frac{\partial L}{\partial s_j}=p_j\left(g^\top v_j-g^\top o\right).
$$

右侧的第二个内积对整行相同，可在进入分块循环前计算。只需从查询和键重算当前块的分数，再减去前向保存的对数归一化因子并取指数，就得到这一块的概率。对值向量的梯度贡献则是 $p_jg$。如果多个线程块同时为同一个键或值累加梯度，写入结果就可能发生冲突。工程实现可调整反向分块的方向，让一个程序实例负责固定的键值块并遍历查询，也可以把局部梯度先存进工作区，最后另做归约。前者可能需要重读更多查询，后者额外占用显存。

## 延伸阅读

- [FlashAttention](https://arxiv.org/abs/2205.14135) 读 IO 复杂度和重计算证明。
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) 追踪不同线程束分工的同步代价。
- [FlashAttention-3](https://arxiv.org/abs/2407.08608) 观察异步流水与低精度的适用条件。
- [Triton 官方融合注意力教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) 对照实际网格和反向内核。
