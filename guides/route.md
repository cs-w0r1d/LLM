# LLM 与 AIinfra 的十二周联学路线

LLM 讲模型原理、推导和小实验，AIinfra 侧重系统源码、测量和故障定位。每天约 60 到 90 分钟时，可以选下面的主线。学过相应内容就直接做验收题，卡住再读原理。两库可共用这份[术语与符号表](glossary.md)。

想先把一次请求跑通，可以穿插[从数据到训练，再到 vLLM 推理](pipeline.md)。

这份计划与 [AIinfra 联学课表](https://github.com/cs-w0r1d/AIinfra/blob/main/docs/joint.md)按周对应。两份课表任选一份跟读。这里从模型端提出问题，AIinfra 给出系统端的命令和验收步骤。下文的 AIinfra 链接固定到第六版，便于复核实验和代码行号。

## 第一阶段 · 第 1 到 2 周，建立直觉

先浏览 [LLM 的 63 张图](https://cs-w0r1d.github.io/LLM/figures.html)和 [AIinfra 的 12 张图](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/pictures.md)。打开网页讲义，选择“只看直觉”。读到公式卡住时，先回到最小的例子。

| 周次 | 阅读与实践 | 过关条件 |
| --- | --- | --- |
| 1 | 按需查[张量与广播](../docs/00-01-tensors.md)、[矩阵求导](../docs/00-02-calculus.md)、[概率与信息量](../docs/00-03-probability.md)和[矩阵几何](../docs/00-04-geometry.md)。再读[解码器](../docs/01-02-transformer.md)、[因果注意力](../docs/01-03-attention.md)、[分词](../docs/02-01-tokenization.md) | 画出三个位置各自能看到什么，完成 [BPE 与 RoPE 填空](../challenges/README.md) |
| 2 | 从[概率](../docs/00-03-probability.md)读到[训练目标](../docs/02-03-objectives.md)、[监督微调](../docs/03-01-sft.md)和 [GRPO](../docs/03-07-grpo.md)，运行[复制序列实验](../examples/08_train.py) | 比较基线、移除位置向量、只读自身三组结果，解释两个零分模型各自缺少什么信息 |

如果要跟读斯坦福课程，可改走 [CS336 八周对照](../docs/08-01-cs336.md)。每次实验先写预期，再只改一个变量，最后记录什么观察能推翻预期。

## 第二阶段 · 第 3 到 8 周，追踪系统开销

本阶段把 AIinfra 八个单元合并成六周，第 6 和第 7 周各做两项短对照。每周的命令在[工程实验表](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/joint.md#L33-L44)，从 AIinfra 仓库根目录执行。LLM 第 06 模块可作原理速查。只想学系统可以按[原课日历](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/plan.md)走完整八周。

| 周次 | AIinfra 主线 | 过关条件 |
| --- | --- | --- |
| 3 | [01 计算与访存](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/01.md)和[三代 GPU](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/hardware.md) | 用 [Roofline](../docs/06-01-roofline.md)复算瓶颈切换点，完成在线 softmax 填空 |
| 4 | [02 分布式训练](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/02.md)、[网络与 RDMA](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/network.md)、[存储与 I/O](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/storage.md) | 画出读数据、反向与归约的时间线，区分等待输入和等待通信 |
| 5 | [03 调度](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/03.md)与[集群可靠性](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/reliability.md) | 解释空闲显存充足却放不下双卡任务的原因，在 [Kineto 实测图](../gpu_labs/README.md#lab-2)上找出重复计时的区间 |
| 6 | [04 推理服务](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/04.md)与 [05 压缩](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/05.md) | 复算共享前缀的物理页数、量化文件字节数与输出误差。列出还需测量哪些数据才能判断速度 |
| 7 | [06 训推一致性](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/06.md)、[RL 流水线](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/rlinfra.md)与 [07 数据回放](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/07.md) | 给采样轨迹标明策略版本，核对同一组奖励的优势，举出一条决策时还看不到的记录 |
| 8 | [08 容量规划](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/08.md) | 写一页容量报告，分开报告总体与长请求的达标率，说明撤回条件，用[预算计算器](../docs/08-03-budget.md)复核量级 |

从[工程方向表](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/joint.md#L45-L53)选一个方向，按需用两到三个[工程实验](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/reproduce.md)和四到六篇[论文课](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/research.md)替换拓展阅读。

## 第三阶段 · 第 9 到 12 周，带着模型问题做实验

每周先做左侧任务。有对应设备再选右侧实验。记录日志时写清仓库、版本和启动参数。

**同一主题只选一套实验，两个仓库的依赖不要装进同一个虚拟环境。** 想轻量试跑、用 `lm-eval` 做 ARC-Easy 标准评测，选 [LLM 的 GPU 实验](../gpu_labs/README.md)。想追踪通信开销、对照 FP8 配方或用 BBH 做配对评测，选 [AIinfra 的 GPU 实验](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/gpu.md)。两边的算子环境分别用 PyTorch 2.8.0 / Triton 3.4.0 和 PyTorch 2.9.0 / Triton 3.5.0。服务实验另建环境，分别用 vLLM 0.10.2 和 0.35.0。

| 周次 | 模型问题与 CPU 路线 | 可选设备实验 |
| --- | --- | --- |
| 9 | [多模态网格](../docs/04-05-grounding.md)中高和宽都翻倍，视觉位置会增加几倍？用 [Triton 解释器](../gpu_labs/README.md#lab-1)检验分块矩阵乘法的尾块 | 固定矩阵形状，改变输出块大小，用 Nsight 对照实际读写字节数与两种理论估计 |
| 10 | 对比[扩散采样](../docs/05-03-sampling.md)与[流匹配](../docs/05-06-flow.md)。再用[低秩实验](../examples/03_lora.py)核对适配器参数量 | 做 [SFT 与 GRPO](../gpu_labs/README.md#lab-4)，再单独比较[量化前后的任务表现](../gpu_labs/README.md#lab-5) |
| 11 | 在[上下文预算](../docs/07-09-context.md)内完成[表格检索](../docs/07-12-advanced-rag.md)，用[多智能体编排](../docs/07-10-orchestration.md)说明谁核对证据，再用[安全评测](../docs/07-11-safety.md)检查工具边界 | 做 [vLLM 压测](../gpu_labs/README.md#lab-3)，核对长短请求的首段时延与迟发。对照[另一版服务实验](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/serving.md#L34-L81)时先核实分块设置 |
| 12 | 从 [Mega MoE](../docs/09-11-mega-moe.md)提取一个通信假设，用[并行组](../docs/06-04-parallelism.md)和 CPU 时间线找出待测项 | 有双卡时做 [FSDP2 对照](../gpu_labs/README.md#lab-2)，结合 [NCCL 基线](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/network.md#L51-L76)与 [DCGM 指标](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/reliability.md#L109-L149)解释差异 |

只有 NumPy 时，第 9 周可改做[时空切块](../examples/05_video.py)，第 12 周可改做[专家通信模拟](../examples/09_11_mega_moe.py)。按下面的表格交付一份结论，标明哪些是手算、模拟、公开记录复算或本机实测。

### 选做一次研究复核

- **架构方向**　先在 [mHC](../docs/09-17-mhc.md) 里关掉子层写回，分别报告跨流总和与差值。再到[压缩注意力](../docs/09-18-compression.md)，固定前十个词，只改未来两个词，检查可选集合。
- **推理方向**　用 [DFlash](../docs/09-19-dflash.md) 对照实际提交长度和验收率。另用 [FlashMLA 缓存布局](../docs/06-07-compression.md) 把逻辑条数换成整页分配量。说明还缺哪些实测，才能判断服务延迟。
- **智能体方向**　在 [PARL](../docs/09-20-parl.md) 中重算两种基线下的分数增幅。设计一次相同预算、相同目标分数的对比，同时记录等待时间和总工作量。

### 交付模板

| 项目 | 必填内容 |
| --- | --- |
| 问题与预测 | 预计什么会变好，什么结果能推翻判断 |
| 基线与改动 | 模型和代码版本、数据切分、随机种子、唯一改动 |
| 测量边界 | CPU 或 GPU 型号与卡数、精度、输入输出长度、预热、同步与重复次数 |
| 证据 | 原始日志、指标分母、失败样本、成本及计时区间 |
| 结论 | 哪条结论已测，哪条只是估算，换硬件或流量后要重测什么 |
