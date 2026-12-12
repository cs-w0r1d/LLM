# MAE 与 DINO：没有标签时学什么

同一张没有标注的街景，既能用来训练模型补齐被遮住的路牌，也能用来训练模型识别不同裁剪来自同一场景。

```mermaid
flowchart LR
  N0["未标注图像"] --> N1["遮挡或多视图"] --> N2["共享视觉骨干"] --> N3["重建或蒸馏"] --> N4["冻结评测"] --> N5["迁移微调"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N5 last
```

## MAE 为什么可以遮掉四分之三

自然图像的相邻像素高度相关。只遮少量像素时，插值就能取得较低误差。MAE 随机抽掉大量完整图块，让模型必须利用更远的上下文。对于 224 × 224 的图像和 16 × 16 的图块，75% 遮挡会留下 49 块、隐藏 147 块。

昂贵的编码器只读取保留的图块及其原始位置。小解码器将编码后的向量投影到较窄维度，补入共享的遮挡向量，恢复原顺序，加上解码器位置，再预测每块的像素。忽略 CLS，编码器的注意力分数数量减少到原来的 $1/16$，线性投影只降到 $1/4$，还须支付解码成本。整机提速无法直接套用十六倍。

下面是单张图、按块组织的伪代码。$M$ 表示隐藏块下标，损失只覆盖这些位置。

```python
order = random_permutation(N)
keep, M = order[:N//4], order[N//4:]
visible = encoder(embed(patches[keep]) + enc_pos[keep])
shuffled = concat(project(visible), repeat(mask_token, len(M)))
restored = shuffled[argsort(order)]
pred = pixel_head(decoder(restored + dec_pos))
loss = mean((pred[M] - target[M]) ** 2)
```

例如乱序为 [2, 0, 3, 1]，恢复时要取 [1, 3, 0, 2]。若再套一次乱序，模型可能学会输出平滑纹理以降低错位误差。先给块写入唯一编号并检查来回一致，再开始训练。目标可用原始像素，也可按每块均值与方差归一化。后者强调局部结构，但归一化时要在分母加小常数以处理纯色区域。

## DINO 用谁当老师

DINO 为同一图像产生多个大小不同的视图。学生处理全局和局部裁剪，教师处理全局裁剪，两者把 CLS 表征投影到一组可学习的输出维度。教师参数由学生参数的指数移动平均更新，教师输出不参与反向传播。对于不同视图 $u,v$，可写成

$$
q_t=\mathrm{softmax}((z_t(u)-c)/T_t),\qquad p_s=\mathrm{softmax}(z_s(v)/T_s)
$$

$$
L=-\sum_k q_{t,k}\log p_{s,k},\qquad \theta_t\leftarrow m\theta_t+(1-m)\theta_s.
$$

教师中心 $c$ 跟踪批次平均 logits，降低某一维长期占优的风险。适当降低教师温度能让分布更尖锐，避免所有样本都给出接近均匀的目标。两种机制需要配合。教师更新与中心更新都要在无梯度环境中做，分布式训练则要按样本数汇总全局统计。

## 为什么不能只看损失

如果所有图都映射到同一个高置信输出，跨视图损失也可以很低。记录教师的平均单样本熵与批平均分布的熵，前者很低且后者也很低时检查模式坍缩。若二者都接近最大熵，则检查温度、中心与特征方差。DINOv2 进一步组合了图像级自蒸馏、iBOT 式被遮挡块的特征预测和分散特征的正则化，并重视大规模数据筛选。

选模型时固定同一批下游标注和评测协议，同时测冻结特征的 k 近邻分类、线性探针和全量微调。若分类很强而分割差，检查中间层的局部表征。若用局部裁剪训练医疗或文档图片，还要核查裁剪是否常常只剩空白，迫使模型从无信息区域预测整幅图语义。

## 延伸阅读

- [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) 对比了遮挡比例、像素目标和解码器深度。
- [DINO](https://arxiv.org/abs/2104.14294) 的 Algorithm 1 能帮助区分梯度更新、指数滑动平均和中心更新。
- [DINOv2](https://arxiv.org/abs/2304.07193) 可重点读数据整理和图像级、图块级损失的组合。
