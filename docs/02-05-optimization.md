# 从 AdamW 到学习率调度

一次参数更新的大小同时取决于梯度历史、学习率、权重衰减和累积方式，读懂这几个量才能解释训练曲线。

```mermaid
flowchart LR
  N0["累积梯度"] --> N1["同步与归一化"] --> N2["全局裁剪"] --> N3["更新一二阶矩"] --> N4["应用衰减和步长"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 从一维参数读懂 AdamW

令 $g_t$ 为本次更新中已归一化的梯度，动量 $m$ 跟踪方向，未中心化的二阶矩 $v$ 跟踪幅值，初值均为零。

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

常数梯度下，前几步的滑动平均会系统性偏小。用 $\hat m_t=m_t/(1-\beta_1^t)$ 和 $\hat v_t=v_t/(1-\beta_2^t)$ 修正，参数更新为

$$
w_t=(1-\eta_t\lambda)w_{t-1}-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

取初值 2，梯度 0.5，学习率 0.001，衰减系数 0.1，忽略极小的 $\epsilon$。第一步修正后的两个矩为 0.5 和 0.25，梯度项使参数减少 0.001，衰减另减 0.0002，结果约为 1.9988。若改用 L2 惩罚把 $\lambda w$ 加入梯度，惩罚会一起进入动量和二阶矩，第一步约为 1.999。两种策略在自适应优化器里产生不同的轨迹。

### 哪些参数需要衰减

常见配方对大矩阵使用权重衰减，对归一化增益和偏置单独分组。词嵌入的处理依赖配方，输入输出共享权重时要按参数对象去重。初始化后检查每个可训练参数恰好出现在一个组里。记录分组规则比只记录一个全局衰减系数更容易复现。

## 一次更新对应多少数据

假设数据并行度 8，每卡每次前向有两段 2048 长度的序列，累积 16 次。若所有目标有效，全局批量为 524,288 个 token。再增加张量并行卡不会增加独立样本数。把累积次数加倍，保持 token 预算不变，会让优化器的更新次数减半，滑动平均覆盖的 token 数也随之变化。

```text
for window in accumulation_windows:
    zero_grad()
    count = all_reduce_sum(valid_targets(window))
    if count == 0: continue
    for micro in window:
        backward(loss_sum(micro) * data_parallel_size / count)
    unscale_if_needed()
    clip_by_global_norm()
    if optimizer_step_succeeded():
        advance_schedule(count)
```

上面假设框架对数据并行梯度取平均，且不额外除以累积次数。分片模型的全局范数要对各个独立分片的平方和做归约，避免将重复副本多算。混合精度下若更新因溢出被跳过，记录已读取的 token 和实际参与更新的 token 两个计数。

例如裁剪阈值为 1，两个独立梯度分片的范数分别为 3 和 4，整体范数就是 5。应对两个分片都乘以 0.2。若分别将每个分片裁到 1，整体范数就会变成根号 2，而且两个分片之间的相对比例也发生了改变。

## 预热、余弦与稳定阶段

初期表示分布变化快，优化器估计只覆盖少量批次。线性预热将学习率逐渐升至峰值。余弦衰减阶段用归一化进度 $u\in[0,1]$ 表示当前所处位置。

$$
\eta(u)=\eta_{\min}+\frac{\eta_{\max}-\eta_{\min}}{2}(1+\cos(\pi u))
$$

峰值为 0.0003、终值为 0.00003 时，衰减走到一半为 0.000165。若训练总时长尚不确定，可以采用预热、稳定、衰减三段式 WSD，在稳定段保留检查点，按不同预算派生衰减阶段。比较时固定累计 token 和末段长度。

### 学习率搜索如何节省算力

固定批量，在相同数据顺序上短跑几个几何间隔的峰值，记录验证损失、非有限值、裁剪比例及分层更新范数。若某组初期下降快却持续高频裁剪，应拉长验证窗口。全局批量扩大后，线性放大学习率只是待检验的假设。可用 [AdamW 对照实验](../examples/02_adamw.py) 检查梯度累积和衰减的差别。

## 延伸阅读

- [Kingma 与 Ba，2015，Adam](https://arxiv.org/abs/1412.6980) 从偏差修正推导头几次更新。
- [Loshchilov 与 Hutter，2019，AdamW](https://arxiv.org/abs/1711.05101) 比较耦合正则与解耦衰减。
- [Hu 等，2024，MiniCPM](https://arxiv.org/abs/2404.06395) 阅读 WSD 调度如何支持训练长度实验。
