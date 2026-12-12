# Scaling Laws 与训练预算的反推

给定八张卡和五天时间，先估算可负担的总计算量，再用小规模实验决定模型大小与训练 token 数的组合。

```mermaid
flowchart LR
  N0["测量持续算力"] --> N1["估算总预算"] --> N2["平衡参数和数据"] --> N3["等算力试验"] --> N4["留出规模验证"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 从矩阵乘法推到 6ND

一个稠密线性层，每处理一个 token，每个权重大约参与一次乘法和一次加法，前向约需两次浮点操作。反向还要计算权重梯度和输入梯度，各约两次。将参与主要矩阵乘的参数量记为 $N$，训练 token 数记为 $D$，得到 $C\approx6ND$。

这个估算忽略注意力分数矩阵、激活函数和其他开销。上下文变长时，注意力部分每层每序列约有 $O(T^2d)$ 的计算，不能继续忽略。MoE 要区分每个 token 激活的专家参数和存储的总参数。若要估算显存与通信，不能只看激活量。

## 一道可复算的预算题

假设有 8 张卡，每卡在所用精度下的稠密峰值为 300 TFLOP/s。以相同模型 FLOPs 口径测得有效利用率 MFU 为 40%，净训练时长为五天。总模型计算预算近似为

$$
C=8\times300\times10^{12}\times0.4\times5\times86400=4.1472\times10^{20}
$$

若五天还包括评估、维护和恢复，就先扣掉这些时间。把 $D/N$ 设为候选比例 $r$，有 $N=\sqrt{C/(6r)}$，$D=rN$。表中 B 表示十亿。

| token 与参数比 | 参数量 | 训练 token 数 |
| --- | --- | --- |
| 10 | 2.629B | 26.29B |
| 20 | 1.859B | 37.18B |
| 40 | 1.315B | 52.58B |

运行 [算力预算实验](../examples/02_budget.py) 验算三组数字。把 MFU 改成 20%，在固定比例下参数和 token 预算都会变为原来的约 70.7%。真实选型还要将参数量落到可实现的层数、宽度和头数上，重新测量吞吐及峰值显存。

还可以从吞吐做一次独立验算。第二档若要在五天内处理 37.18B token，整机需持续处理约 86,065 token/s。用准备投产的批量与上下文长度跑一段计时，排除编译和预热后若仍远低于这一门槛，就要调整模型大小、预算或训练栈。

## 为什么常有人说每个参数训练 20 个 token

Chinchilla 用约 70B 参数和 1.4T token 展示了计算量相近时较小模型配更多数据的优势。可以用可约损失加不可约常数的形式拟合观测值。

$$
L(N,D)=E+A N^{-\alpha}+B D^{-\beta}
$$

在固定 $C$ 下令 $D=C/(6N)$，对 $\log N$ 求导并令其为零，可得 $\alpha A N^{-\alpha}=\beta B D^{-\beta}$，于是 $N$ 的最优规模随 $C^{\beta/(\alpha+\beta)}$ 增长。当两个指数接近时，最优模型和数据量的增长速度接近，具体比例还取决于系数、数据质量和训练设定。20 适合当搜索起点，换分词器后同样的文本量对应的 token 数也会变化。

### 如何组织一场小型 IsoFLOP 实验

```text
for C in geometric_budget_grid:
    for N in candidate_sizes(C):
        D = floor(C / (6 * N))
        train_with_schedule_for_horizon(N, D)
        record(measured_flops, validation_nll, throughput)
    fit_minimum_over_log_model_size()
predict_and_check_held_out_budget()
```

各组使用同一验证集和数据分布，分别给模型设置合理的学习率与衰减终点。若最优值一直落在搜索边缘，需要拓宽候选规模。保留最大一档预算检验外推，按随机种子估计区间。不要将一次长训练的中途检查点直接与刚完成退火的短训练终点比较。

## 训练最优与服务成本

一个要服务大量用户的模型，每生成一个 token 都要再次读权重。设生命周期内预计处理 $Q$ 个推理 token，只考虑主要矩阵乘，总计算可粗估为 $6ND+2NQ$。当 $Q$ 很大时，用更多数据训练小模型可能降低总成本。真正投产还要以目标批量、首 token 延迟和 KV 缓存重新测量。

## 延伸阅读

- [Kaplan 等，2020，Scaling Laws](https://arxiv.org/abs/2001.08361) 阅读不同变量受限时的幂律假设。
- [Hoffmann 等，2022，Chinchilla](https://arxiv.org/abs/2203.15556) 比较等算力曲线与参数化拟合的不同估计。
- [Sardana 等，2024，Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448) 加入推理需求重新求解成本问题。
