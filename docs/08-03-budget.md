# 实战设计：从七十亿参数到服务预算

把预训练时间、权重、优化器状态和推理缓存分别算一遍，再决定哪些实验适合一张卡，哪些需要分布式方案。

```mermaid
flowchart LR
  N0["定义目标"] --> N1["估计训练量"] --> N2["计算峰值下界"] --> N3["选择并行方案"] --> N4["估算服务容量"] --> N5["小规模复测"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N5 last
```

## 先写出可修改的假设

假设要训练一个 7B 稠密解码器，语料预算 140B token。这里取 20 倍只为演示 Chinchilla 一类实验的数量级，固定推理需求、数据质量、不同模型结构都可能改变最优比例。硬件假设为 8 张卡，每卡 BF16 稠密理论峰值 312 TFLOP/s，实测模型 FLOPs 利用率暂按 40% 估计。

训练主项 $C\approx6ND$，$N$ 是参数量，$D$ 是有效训练 token 数。忽略长上下文注意力等额外项，得到 $5.88\times10^{21}$ FLOPs。除以 $8\times312\times10^{12}\times0.4$，得到约 68.2 天。别把半精度矩阵乘的稀疏峰值误当作稠密峰值。也别在已经使用有效吞吐量时再次乘利用率。

<!-- calculator -->

## 显存如何分账

假设训练时使用 BF16 权重、BF16 梯度、FP32 主权重，以及两个 FP32 Adam 状态，每参数 16 字节。7B 需要约 104.3 GiB，单卡 80 GiB 装不下。理想八路全分片的常驻部分约每卡 13 GiB，但前向要聚合层权重，反向也有梯度缓冲，激活、分配器保留和通信工作区必须另算。具体优化器可能没有主权重，也可能用 FP32 梯度。先核实实际 dtype。

推理时删掉梯度与优化器状态。对标准未压缩 GQA 缓存，若层数为 $L$、每层键值头数 $H_{kv}$、头宽 $d$、每元素字节数 $b$，一批请求的有效总长度为 $\sum_i T_i$：

$$
M_{KV}=2LH_{kv}db\sum_i T_i.
$$

取 32 层、8 个 KV 头、每头 128 维、BF16，每个 token 对应 128 KiB。16 个请求各 8192 token 时，缓存共 16 GiB。把 KV 头数改成 32，缓存就变为 64 GiB。还要加上约 13 GiB 权重。若服务按页分配，向上取整的是每个请求的页数。使用前缀共享、滑动窗口或 MLA 后，公式需重写。

```python
# 伪代码，长度单位都是 token，显存单位是字节
tokens_allocated = sum(ceil(n / page_size) * page_size for n in lengths)
cache = 2 * layers * kv_heads * head_dim * bytes_per_element * tokens_allocated
reserve = weights + cache + runtime_workspace + safety_margin
admit = reserve <= available_bytes
```

## 让小规模测量约束决策

先在单机跑几十个稳定训练步，排除编译时间，测每秒有效 token、峰值分配、梯度范数与验证损失。再用两种序列长度判断 $6ND$ 近似的偏差。若加卡后吞吐不成比例，依次查看跨机通信、数据供给和各卡结束时间。

服务端固定一组真实长度分布，逐级增加到达率。匀速流量满足延迟目标后，再加入突发与长短混合请求。若吞吐升高但首字延迟恶化，尝试分块预填充。若空闲显存很少而计算单元利用率低，先查 KV 分配和访存。**能装下权重只回答容量问题**，最终报告应同时包含单位成功请求成本、尾延迟和准确率。

## 延伸阅读

- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) 复查最优比例的拟合条件。
- [ZeRO](https://arxiv.org/abs/1910.02054) 找出每种分片策略实际节约的状态。
- [GQA](https://arxiv.org/abs/2305.13245) 比较头共享后的质量和推理成本。
- [PagedAttention](https://arxiv.org/abs/2309.06180) 分析逻辑 token 与物理页的差异。
