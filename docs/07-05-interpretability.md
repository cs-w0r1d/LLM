# 机制可解释性与因果干预

从隐藏向量里读出一条信息只是第一步，还要设计反事实实验，检验模型做决定时是否真的依赖它。

```mermaid
flowchart LR
  N0["定义行为差异"] --> N1["构造配对样本"] --> N2["训练探针"] --> N3["替换内部激活"] --> N4["验证解释"] --> N5["跨模板复查"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N5 last
```

## 把抽象问题改成一次可测预测

构造两个长度对齐的上下文。“小禾把红球放入甲箱，把蓝球放入乙箱。红球在哪个箱？”将两处箱名交换得到对照文本。先确认“甲”和“乙”在目标位置都能用单个 token 表示，否则改用整段条件对数似然。选取分数差 $D=z_{\text{甲}}-z_{\text{乙}}$ 衡量模型的偏好。保留模型原本就无法区分的样本统计，单列基线通过率，避免把筛选后的子集当成整体能力。

### 探针能回答哪类问题

冻结模型，在第 $l$ 层最后位置的隐藏向量 $h_l$ 上训练线性分类器 $\sigma(w^\top h_l+b)$，预测正确箱名。若分类器在留出集上表现良好，说明这个表示中存在可线性读取的信号。模型自身的输出路径也可能完全忽略该方向。

对照实验应包括只看词频的基线、打乱标签的任务和不同探针容量。将成对文本放到同一个数据划分中，按人物、颜色和句型划分训练与测试。若只随机拆行，探针可能靠记住同一模板取得好成绩。对多层同时筛选的结果，另留一批样本确认峰值位置。

## 用激活替换检验因果贡献

分别运行原文本和对照文本，记录每个目标模块、每个位置的激活。第三次运行对照文本时，把其中某一处激活替换成原文本对应值，保持其他计算过程不变并重新计算下游输出。设原文本、对照文本和替换后的分数差分别为 $D_a,D_b,D_p$，可以定义恢复比例

$$
R=\frac{D_p-D_b}{D_a-D_b}
$$

例如三个值为 4、−2、1，恢复比例为 0.5。若分母接近零，报告原始差值并说明筛选规则。比例可能超出 0 到 1，因为下游组合是非线性的。对照组还应尝试换入无关位置或无关样本的激活，识别仅由扰动强度造成的变化。

```text
base, cache = run(original, save_activations=True)
control = run(counterfactual)
for site in candidate_sites:
    patched = run(counterfactual, replace={site: cache[site]})
    effect[site] = score(patched) - score(control)
verify_on_unseen_pairs(effect)
```

正向替换能检验某个信号在给定背景下能恢复多少行为。反向替换或消融能检验去掉该信号有何影响。两者都应在多组配对上重复。存在冗余路径时，单点消融可能没有效果。若替换把隐藏状态推到了罕见区域，异常输出也未必说明该位置自然承担这项功能。

## 用稀疏自编码器拆解混合方向

同一个神经元可能同时响应颜色、句法和模板边界。稀疏自编码器（SAE）用一组通常比隐藏维度更多的字典方向重建激活，每次只允许少量方向活跃。一种常见目标是

$$
f=\operatorname{ReLU}(W_e(h-b_d)+b_e),\qquad
\mathcal L=\|h-W_df-b_d\|_2^2+\lambda\|f\|_1
$$

训练时可限制解码器列范数，避免靠放大字典、缩小系数来绕开稀疏惩罚。增大 $\lambda$ 往往使活跃特征更少，也可能损失重建精度。另一种选择是只保留最大的若干激活。

### 如何验收一个特征解释

先看高激活样本，再用人为构造的最小对照区分“提到颜色”和“把物体绑定到位置”。改变单个系数时保留原重建残差，比较输出变化，并以随机方向做幅度匹配对照。报告重建引起的语言建模损失变化、平均活跃特征数、长期不激活的特征比例和独立样本上的干预效果。一个便于命名的特征未必对应唯一的因果机制。

## 延伸阅读

- [Evaluating Word Representations with Control Tasks](https://aclanthology.org/D19-1275/) 了解探针容量与控制任务之间的关系。
- [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) 阅读因果追踪中损坏输入和恢复状态的实验设计。
- [Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) 对比分数指标和干预选择带来的差异。
- [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600) 检查稀疏字典的重建质量与解释性证据。
