# 残差流、归一化与门控前馈网络

从一条跳跃连接的导数出发，解释深层模型为何需要控制尺度，以及 SwiGLU 如何分配参数预算。

```mermaid
flowchart LR
  N0["读取残差"] --> N1["RMSNorm"] --> N2["门控与上投影"] --> N3["逐元素相乘"] --> N4["下投影"] --> N5["残差相加"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N5 last
```

## 让信息穿过几十层

把某个位置的一行向量想成共享工作区。注意力从其他位置读信息，前馈网络在当前位置重组通道，两者依次向工作区添加更新。对带归一化 $N$ 的子层 $F$，常见的 Pre-Norm 写法为 $x'=x+F(N(x))$，局部雅可比为 $I+J_FJ_N$。反向传播除了穿过子层，还能经过恒等路径。

原始 Transformer 的 Post-Norm 写法为 $x'=N(x+F(x))$，对应雅可比 $J_N(I+J_F)$。层层连乘时，跳跃分支也会受归一化影响。理解这点有助于解释学习率预热和初始化为何会改变训练稳定性。Pre-Norm 依然可能出现残差幅值随深度增长、深层相对更新过小的问题，通常在最后一个子层之后还会做一次归一化。

### 比较 LayerNorm 和 RMSNorm

每个 token 独立沿特征轴计算统计量。记该位置向量为 $x\in\mathbb R^D$，$\mu$ 是各维均值。可学习的缩放向量为 $g$，偏移为 $b$。

$$
\mathrm{LN}(x)=g\odot\frac{x-\mu}{\sqrt{\mathrm{mean}((x-\mu)^2)+\epsilon}}+b
$$

$$
\mathrm{RMSNorm}(x)=g\odot\frac{x}{\sqrt{\mathrm{mean}(x^2)+\epsilon}}
$$

令 $g=1,b=0$，忽略小常数。对 $(3,4)$，前者输出 $(-1,1)$，后者约为 $(0.849,1.131)$。给输入整体加 10，前者保持不变，后者的方向会改变。两者对输入正数倍缩放都近似不变。实际工程中应保留 $\epsilon$ 并用足够精度计算平方均值，尤其要避免先用 FP16 平方导致上溢。

## SwiGLU 用两个分支做什么

普通两层前馈把宽度 $D$ 扩到 $4D$，做一次非线性激活再投回，总权重数为 $8D^2$。SwiGLU 从同一个向量出发分别计算门值和内容，先将门值通过 SiLU，再与内容逐元素相乘。SiLU 的形式是 $u\sigma(u)$，会保留部分负输入，门值没有被限制在 0 到 1 之间。

```python
def block(x, gamma, w_gate, w_up, w_down):
    x32 = x.astype(np.float32)
    z = x32 / np.sqrt((x32**2).mean(-1, keepdims=True) + 1e-6)
    z = z * gamma
    a = z @ w_gate
    silu = a * np.exp(-np.logaddexp(0, -a))
    return x + (silu * (z @ w_up)) @ w_down
```

若两个中间分支宽度均为 $M$，参数量是 $3DM$。保持参数量相近时取 $M\approx8D/3$。当 $D=4096$ 时理论值约 10923，对齐到 256 的倍数可以取 11008。线程块效率和并行切分还会影响最终选择。

### 在训练日志中排查

按层记录残差 RMS、更新量与残差的范数比、归一化输入的最大绝对值。若某一层先出现非有限数，分别检查残差加法之前的两条支路及平方累加。若仅最后几层更新比极小，可在固定数据的小规模训练上比较初始化尺度与学习率，不宜只凭一次损失突刺归因。可在 [解码器实现](../examples/01_decoder.py) 中插入记录，注意其中归一化缩放固定为 1。

### 反向时门控怎样影响内容分支

假设某个中间通道的门值经激活后为 0.1，内容值为 5，乘法后的输出就是 0.5。若上游梯度为 2，则内容分支收到的梯度为 0.2，激活后门值收到的梯度为 10。门分支继续反向时还要乘以激活函数的导数。因此排查训练异常时，应同时看门分支激活前的分布、乘积之后的幅度与两个投影矩阵的梯度范数。仅观察乘积的均值容易遗漏单侧极端值。

## 延伸阅读

- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) 重点看初始化时梯度尺度的分析及预热实验。
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) 追踪去掉中心化后保留的不变性。
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) 比较不同门控函数和等参数量实验。
