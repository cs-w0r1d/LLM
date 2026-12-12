# 潜空间扩散：文本条件、CFG 与 ControlNet

把提示词“蓝色小船停在红桥左侧”变成图像，需要分别处理视觉压缩、文本语义和空间约束，三个环节有各自的失效方式。

```mermaid
flowchart LR
  N0["文本与结构条件"] --> N1["初始化潜变量"] --> N2["条件去噪"] --> N3["引导与更新"] --> N4["解码图像"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 先压缩图像，再学习生成

潜空间扩散（LDM）先训练编码器 $E$ 和解码器 $D$，使 $D(E(x))$ 尽可能在感知上接近原图。像素重建、感知损失、局部对抗损失以及潜变量正则项可共同参与优化。第二阶段常冻结编解码器，在规范化后的潜变量上训练扩散模型。

以经典的 8 倍空间下采样、4 通道表示为例。$512\times512\times3$ 的图像变为 $64\times64\times4$，位置数缩小到原来的 $1/64$，标量数缩小到 $1/48$。在相同通道宽度下，若直接做全局自注意力，分数矩阵元素数缩小到 $1/4096$。实际速度还受卷积、内存搬运和编解码开销影响。

训练时潜变量通常还要按模型配置做缩放或平移，解码前逆转变换。假如本应标准化为方差 1 的输入误用了方差 4，同一时刻下信噪比便增加四倍。移植权重时应核对图像值域、编码器输出是否取样、潜变量尺度、调度器和网络预测类型。

## 文本怎样进入 U-Net

U-Net 在编码路径上降低空间分辨率，在解码路径中恢复细节，并用跳跃连接传递对应尺度的特征。时间嵌入告诉每个残差块当前去噪强度。设中间特征展平为 $H\in\mathbb R^{N\times d}$，文本编码为 $C\in\mathbb R^{L\times h}$，单头交叉注意力计算为

$$
Q=HW_Q,\quad K=CW_K,\quad V=CW_V,\quad
Y=\mathrm{softmax}(QK^\top/\sqrt{d_k})V.
$$

每个视觉位置都能从文本序列读取信息。如果 $N=4096,L=77$，每头分数矩阵含 315392 个元素。读到“左侧”这个词，不保证模型理解了船和桥的相对顺序。可固定种子交换颜色或左右关系，逐项检查对象数量、属性归属和空间关系。

## CFG 如何放大条件差异

无分类器引导（CFG）训练时随机把条件替换为空条件。推理时对同一个带噪状态分别预测有条件和空条件输出，再沿差值方向外推。以下使用 $w=1$ 对应普通条件输出的约定。

$$
\epsilon_{\rm cfg}=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing).
$$

若某维空条件预测是 0.2，有条件是 0.5，取 $w=4$ 就得到 1.4。较大引导会加强语义，也可能导致饱和、重复和多样性下降。负面提示词替换空条件后，差值含义也随之改变。

```python
# 伪代码，批量拼接两支，使用支持噪声预测的调度器
z = scheduler.initial_noise(shape)
for t in scheduler.timesteps:
    z_in = scheduler.scale_model_input(z, t)
    pair = unet(cat([z_in, z_in]), t, cat([empty, text]))
    uncond, cond = split_batch(pair)
    noise = uncond + w * (cond - uncond)
    z = scheduler.step(noise, t, z)
image = decoder(inverse_normalize(z))
```

拼批减少调用次数，但有效批量翻倍。显存紧张时可串行计算。对比不同引导力度应固定其余超参数与初始噪声，并同时观察语义匹配和画面质量。

## 用 ControlNet 锚定空间结构

要沿现有草图生成小船，可把边缘图或深度图送入可训练分支。经典 ControlNet 冻结原 U-Net，复制部分编码结构，通过零初始化卷积将多尺度残差注入主干。初始化时残差为零，训练初期先学习连接层，再逐步影响前面的特征提取器。

定位偏差时，首先叠加预处理后的条件图与目标，确认缩放和裁剪完全一致。然后在固定 CFG 下扫描控制强度。控制过强可能把草图噪点也保留下来。若形状正确但颜色错误，再单独检查文本与图像特征的结合。每轮只改一个因素，便于归因。

## 延伸阅读

- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) 阅读压缩倍率消融与交叉注意力示意图。
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) 留意原文与常用实现中引导系数的平移关系。
- [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543) 对照零卷积与冻结主干的结构图。
