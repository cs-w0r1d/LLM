# LLM 与 AIinfra 的十二周联学路线

LLM 讲模型原理、推导和小实验，AIinfra 侧重系统源码、测量和故障定位。每天约 60 到 90 分钟时，可以选下面的主线。学过相应内容就直接做验收题，卡住再读原理。两库可共用这份[术语与符号表](glossary.md)。

## 第一阶段 · 第 1 到 2 周，建立直觉

先浏览 [LLM 图解集](https://cs-w0r1d.github.io/LLM/figures.html)和 [AIinfra 图解](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/pictures.md)。在网页讲义中选择“只看直觉”，第一次读到公式卡住时，先回到最小的例子。

| 周次 | 阅读与实践 | 过关条件 |
| --- | --- | --- |
| 1 | 从[张量](../docs/00-01-tensors.md)、[概率](../docs/00-03-probability.md)开始，接着读[解码器](../docs/01-02-transformer.md)和[注意力](../docs/01-03-attention.md) | 标出 Q、K、V 的形状，说明为什么改最后一个词不该影响第一个位置 |
| 2 | [分词](../docs/02-01-tokenization.md)、[目标错位](../docs/02-03-objectives.md)、[监督微调](../docs/03-01-sft.md)，运行[复制模型](../examples/08_train.py) | 能解释两个零分模型哪里坏了，补完 BPE 与梯度检查两道填空 |

如果要跟读斯坦福课程，可改走[CS336 八周对照](../docs/08-01-cs336.md)，不必把两份周计划叠加到同一周。每次实验先写预期，再只改一个变量，最后记录什么观察能推翻预期。

## 第二阶段 · 第 3 到 8 周，追踪系统开销

下面将 AIinfra 的八个单元合并为六周。第 4 和第 6 周各有两份短任务，只选对应难点。想完整练完八周的读者可以按[原课日历](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/plan.md)顺延。LLM 第 06 模块保留作概念速查，已理解原理可以直接去工程实验。

| 周次 | AIinfra 主线 | 只交一项成果 |
| --- | --- | --- |
| 3 | [01 计算与访存](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/01.md) | 对照[分块注意力](../docs/06-02-flash-attention.md)，画出实际保留的中间张量 |
| 4 | [02 训练通信](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/02.md)和[03 设备调度](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/03.md) | 画一张八卡并行组图，解释一种空闲显存足够却放不下任务的情形 |
| 5 | [04 推理服务](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/04.md) | 用一组长短请求手推调度，分开报告首段时间和后续间隔 |
| 6 | [05 压缩](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/05.md)和[06 训推一致性](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/06.md) | 在相同输入上定位首个数值分叉点，从分词、缓存、精度与归约中逐项排除 |
| 7 | [07 数据与发布](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/07.md) | 重建某一采样时刻能看到的信息，逐条排查未来数据 |
| 8 | [08 容量规划](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/08.md) | 提交有假设、误差和失败条件的容量报告，用[预算计算器](../docs/08-03-budget.md)复核量级 |

沿一个方向选两到三个[工程实验](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/reproduce.md)，再精读四到六篇[对应论文](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/research.md)。例如推理方向可选分块注意力、请求轨迹和流式测量，论文聚焦推测解码、量化、条件记忆与低精度实测。

## 第三阶段 · 第 9 到 12 周，补前沿并完成一项实测

- **第 9 周**　从[图像块](../docs/04-01-vit.md)到[多模态输入](../docs/04-04-vlm.md)，再比较[扩散采样](../docs/05-03-sampling.md)与[流匹配](../docs/05-06-flow.md)。解释少算一步的代价。
- **第 10 周**　用[表格与多跳检索](../docs/07-12-advanced-rag.md)准备证据，在[上下文预算](../docs/07-09-context.md)内完成一次问答，用[安全评测](../docs/07-11-safety.md)检查工具边界。
- **第 11 周**　从[长上下文](../docs/01-10-long-context.md)、[合成数据](../docs/03-10-synthetic.md)、[多轮对话](../docs/09-16-dialog.md)中选一个问题，先复算对照，再设计一个反例。
- **第 12 周**　从 [GPU 选修](../gpu_labs/README.md)中选一条做完整记录。单卡可以从算子或低成本微调入手。双卡再比较通信与计算重叠。没有 GPU 时，交付[填空练习](../challenges/README.md)的通过记录与待验证的预测，不填写虚构的耗时。

### 交付模板

| 项目 | 必填内容 |
| --- | --- |
| 问题与预测 | 预计什么会变好，什么结果能推翻判断 |
| 基线与改动 | 模型和代码版本、数据切分、随机种子、唯一改动 |
| 测量边界 | CPU 或 GPU 型号与卡数、精度、输入输出长度、预热、同步与重复次数 |
| 证据 | 原始日志、指标分母、失败样本、成本及计时区间 |
| 结论 | 哪条结论已测，哪条只是估算，换硬件或流量后要重测什么 |
