# LLM Atlas · 大模型知识库

从读懂一张成绩表，走到模型的训练与上线。全中文讲义，配套公式推导、论文导读、Mermaid 流程图与独立的 Python 数值实验。

**10 个模块 · 96 篇讲义 · 96 道互动自测 · 63 张图解 · 484 个讲义资料链接 · 96 个 CPU 实验**

**[看图入门](https://cs-w0r1d.github.io/LLM/figures.html)** · [下载 63 页图解手册 PDF](https://cs-w0r1d.github.io/LLM/LLM-Atlas.pdf) · [查看原图](docs/figures/)

**[在线阅读 LLM Atlas](https://cs-w0r1d.github.io/LLM/)** · [论文精读与实验](https://cs-w0r1d.github.io/LLM/research.html) · [论文索引](https://cs-w0r1d.github.io/LLM/papers.html) · [代码实验](https://cs-w0r1d.github.io/LLM/labs.html) · [学习路线](https://cs-w0r1d.github.io/LLM/path.html)

[CS336 八周实践](https://cs-w0r1d.github.io/LLM/08-01-cs336.html) · [逐章自测与复习](https://cs-w0r1d.github.io/LLM/practice.html) · [训练第一个 Transformer](docs/08-02-training.md) · [通义千问案例](docs/07-07-qwen.md) · [代码目录](examples/)

**2026 研究选读**　[两路残差混合后还剩多少差异？](docs/09-17-mhc.md) · [第十个词能读哪份摘要？](docs/09-18-compression.md) · [草稿猜对第三个词为什么还要丢掉？](docs/09-19-dflash.md) · [多派一组为何更慢？](docs/09-20-parl.md)

## 从一条数据追到 vLLM 的第一段回答

[七步实战路线](guides/pipeline.md) · [在线阅读与交互实验](https://cs-w0r1d.github.io/LLM/pipeline.html) · [下载实战讲义、配图和七个 CPU 脚本](https://cs-w0r1d.github.io/LLM/pipeline.zip)

- **做数据**　查清评测题的重复副本，按词元核对采样比例，再把对话变成输入、标签和注意力掩码。
- **跑训练**　手算两个微批的梯度，再用 Trainer 在 CPU 上训练、续训、导出单层 Llama。用 NumPy 读取同一份权重，逐词验收。
- **读推理源码**　沿 vLLM V1 的聊天入口、调度器和 GPU Worker 追踪一轮混合批次，最后看 TRL 如何用生成的回答更新策略。

## 按自己的基础开始

- **第一次接触张量**　从[一份成绩单](docs/00-01-tensors.md)学会读形状，用[概率与信息量](docs/00-03-probability.md)理解模型为什么会因猜错一个词受到不同程度的惩罚。
- **按层次阅读**　每篇开头有生活类比、核心问题和先修清单。网页版选“只看直觉”先读主干，选“加入推导”展开数学与源码，选“完整讲义”再看工程反例和排障。浏览器会记住选择。图册链接会自动展开对应讲解。
- **边写边验证**　[14 道算法填空](challenges/README.md)覆盖 00–09 模块，从 BPE、RoPE、GQA 写到在线 softmax、分页分配器和草稿验收。每题有模板、提示、单元测试与独立参考解。可在[网页下载整包](https://cs-w0r1d.github.io/LLM/challenges.html)。
- **准备做项目**　[GPU 选修实验](gpu_labs/README.md)介绍 Triton 分块矩阵乘法与 Nsight、双卡 FSDP2 与 Kineto、vLLM 开环压测及检索、QLoRA 微调与 GRPO、量化前后的任务评测和 vLLM V1 权重验收。选修依赖单独安装。当前验证范围见实验说明，未报告 GPU 性能数据。
- **两库联学**　按[与 AIinfra 第六版对齐的十二周路线](guides/route.md)在 LLM 学原理，在 [AIinfra](https://github.com/cs-w0r1d/AIinfra) 追源码与工程问题。对不上数字时先查[术语与符号表](guides/glossary.md)，特别留意张量轴、GB 与 GiB、GRPO 方差分母。

## 怎样把一篇讲义学透？

以[复制序列的微型模型](docs/08-02-training.md)为例。先写下预测，去掉位置向量和禁止跨位置读取，哪个模型还能分辨输入顺序？运行 `python3 examples/08_train.py`，比较三组训练日志。两种改动都使整串准确率降到零，再用交换前缀顺序的测试找出原因。最后去[随堂自测](https://cs-w0r1d.github.io/LLM/08-02-training.html#quiz)换条件复算。

[八周学习计划](docs/08-01-cs336.md)标出了斯坦福 CS336 各份作业的版本、题名和本站对应实验。可以按下表先做一轮，再回到原作业阅读完整要求。

| 主题 | 先回答的问题 | 复核方法 |
| --- | --- | --- |
| 基础实现 | 能用损失下降证明梯度正确吗？ | [注意力与归一化反向传播](examples/01_attention_backward.py)逐项核对中心差分 |
| 训练系统 | 同一个公式分成不同大小的块，结果还一致吗？ | [分块注意力](examples/06_attention.py)改变块长、分数范围和掩码 |
| 规模定律 | 最优参数量估错 3%，损失也会增加 3% 吗？ | [等算力曲线](examples/02_isoflops.py)在未参与拟合的预算上复算 |
| 训练数据 | 短文被完整收录进长文，为什么仍可能漏检？ | [近似去重](examples/02_minhash.py)比较集合相似度与包含率 |
| 强化学习 | 一组回答得分相同，还能从组内比较学到什么？ | [优势估计](examples/03_advantage.py)改变奖励和终止条件 |

每篇讲义都链接了可独立运行的实验。网页版可先做题，再查看解析。在[逐章自测](https://cs-w0r1d.github.io/LLM/practice.html)选择“只看待练习”，可集中复习尚未作答或上次答错的题。

## 第一次接触大模型，先看哪几张图？

1. [模型怎样学会回答？](https://cs-w0r1d.github.io/LLM/figures.html#fig-training-stages) 看小机器人从读书、模仿到学习用户偏好的三种练习。
2. [怎样接下一个词？](https://cs-w0r1d.github.io/LLM/figures.html#fig-transformer) 从“我爱”出发，看看为什么“茶”和“猫”都有可能被选中。
3. [现在拿一分，还是等一步？](https://cs-w0r1d.github.io/LLM/figures.html#fig-rl-choice) 跟小机器人走到岔路口，算算未来的三分今天值多少。
4. [噪声里怎么长出一艘船？](https://cs-w0r1d.github.io/LLM/figures.html#fig-ddpm-steps) 观察帆船从随机色点中逐渐成形的四个时刻。

看完这四张，再挑一个问题动手算。

- [预测偏了会多花多少比特？](https://cs-w0r1d.github.io/LLM/figures.html#fig-entropy-bits) 比较两根平均码长条形图，找出 KL 散度。
- [同一段视频怎样变成网格？](https://cs-w0r1d.github.io/LLM/figures.html#fig-mrope-grid) 先追踪小球的时空坐标，再看 [DiT 怎样把四帧切成八块](https://cs-w0r1d.github.io/LLM/figures.html#fig-dit-patches)。
- [读到“加蓝色标签”就能修改笔记吗？](https://cs-w0r1d.github.io/LLM/figures.html#fig-trust-boundary) 区分资料内容、用户授权和实际操作。

点击图片可以放大、翻页或保存原图。每张图配一道小题，先想一想，再展开参考答案。点击“阅读讲义”能回到图中的例子，继续看推导和代码。

## 没有读过论文，先从哪里开始？

从[多轮对话实验](docs/09-16-dialog.md)开始。试着解释为什么同一组分数能算出 60.82% 和 58.20% 两个结果。到[交互版](https://cs-w0r1d.github.io/LLM/09-16-dialog.html)切换输入方式，再运行 `python3 examples/09_16_dialog.py`。读完后换一组数字，独立完成页末自测。

- **第一遍**　从每篇的先修链接补齐基础，先预测结果，再揭开原表。
- **第二遍**　记录模型、数据、评价口径和基线，找出哪些变量同时变了。读论文表格时区分论文原文、作者后续实现与训练日志。
- **第三遍**　修改一个变量，运行对应 CPU 对照实验。解释一个不符合预期的结果，写下结论适用的条件。
- **隔天复习**　在[精读路线](https://cs-w0r1d.github.io/LLM/research.html)选择“只看待练习”。答题记录与阅读标记分开保存在本机浏览器。

## 怎么开始

- **直接阅读**　点击下方目录，在 GitHub 内查看讲义、公式和流程图。
- **离线阅读**　下载 [gh-pages 分支的静态站点压缩包](https://github.com/cs-w0r1d/LLM/archive/refs/heads/gh-pages.zip)，解压后在包含 `index.html` 的目录运行 `python3 -m http.server 3000 --bind 127.0.0.1`，用浏览器访问本机 3000 端口。可用全文搜索、论文筛选、代码下载和预算计算器。阅读进度由浏览器本地保存。
- **运行 CPU 实验**　使用 Python 3.10+ 和 NumPy。实验使用合成数据或小型算例，无需 GPU、模型权重或 API 密钥。文中的 PyTorch 片段和伪代码用于解释算法，独立脚本位于 `examples/`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 examples/08_train.py
python3 challenges/check.py --list
python3 challenges/check.py 02-bpe --reference
```

## 学习地图

```mermaid
flowchart TD
 Z["00 数学与张量编程"] --> A
 A["01 模型基础与架构"] --> B["02 预训练"]
 A --> D["04 视觉与多模态"]
 B --> C["03 后训练与强化学习"]
 B --> F["06 大模型系统"]
 D --> E["05 扩散与生成模型"]
 C --> G["07 应用、评测与前沿"]
 F --> H["08 课程与综合实践"]
 E --> H
 G --> H
 H --> I["09 论文精读与实验"]
 classDef intro fill:#e1ecff,stroke:#3461cd,color:#163d88
 classDef lab fill:#d9f6f1,stroke:#11887c,color:#075d56
 class Z,A,B,C intro
 class G,H lab
```

### 00 · 数学与张量编程

- [01　张量编程入门：给每个轴起个名字](docs/00-01-tensors.md)
- [02　反向传播之前：从一条斜率读到矩阵梯度](docs/00-02-calculus.md)
- [03　概率与信息量：猜对一个词到底省了多少](docs/00-03-probability.md)
- [04　几何速查：从矩阵拉伸到概率流](docs/00-04-geometry.md)

### 01 · 模型基础与架构

- [01　从交叉熵到反向传播](docs/01-01-gradients.md)
- [02　从零搭建 Transformer 解码器](docs/01-02-transformer.md)
- [03　因果注意力与掩码的边界条件](docs/01-03-attention.md)
- [04　残差流、归一化与门控前馈网络](docs/01-04-residual.md)
- [05　RoPE 位置编码与长上下文外推](docs/01-05-position.md)
- [06　KV 缓存、GQA 与 MLA 的显存账本](docs/01-06-kv.md)
- [07　混合专家 MoE 的路由与负载均衡](docs/01-07-moe.md)
- [08　从线性递推到选择性状态空间模型](docs/01-08-ssm.md)
- [09　从温度采样到结构化输出](docs/01-09-decoding.md)
- [10　长上下文，能装下的资料有多少真的用上了](docs/01-10-long-context.md)

### 02 · 预训练

- [01　分词器如何分配模型的阅读预算](docs/02-01-tokenization.md)
- [02　预训练语料的清洗、去重与配比](docs/02-02-corpus.md)
- [03　训练目标与样本拼接的边界条件](docs/02-03-objectives.md)
- [04　Scaling Laws 与训练预算的反推](docs/02-04-scaling.md)
- [05　从 AdamW 到学习率调度](docs/02-05-optimization.md)
- [06　训练稳定性与故障回放](docs/02-06-debugging.md)
- [07　评估预训练与领域继续训练](docs/02-07-evaluation.md)
- [08　从 BERT、GPT 到 Llama，怎样读懂预训练路线](docs/02-08-evolution.md)
- [09　从 JSONL 到训练分片：为什么 24 个词元只读了 20 个不同位置？](docs/02-09-data-pipeline.md)
- [10　多轮对话打包：同一行里的两个问题会互相偷看吗？](docs/02-10-packing.md)

### 03 · 后训练与强化学习

- [01　监督微调：对话模板与损失掩码](docs/03-01-sft.md)
- [02　参数高效微调：LoRA 与 QLoRA](docs/03-02-lora.md)
- [03　奖励模型：把人类比较转成学习信号](docs/03-03-reward.md)
- [04　从 MDP 到策略梯度与 GAE](docs/03-04-mdp.md)
- [05　RLHF 与 PPO：从采样到受约束更新](docs/03-05-ppo.md)
- [06　DPO 与离线偏好优化](docs/03-06-dpo.md)
- [07　GRPO、可验证奖励与 DeepSeek-R1](docs/03-07-grpo.md)
- [08　推理蒸馏与测试时计算](docs/03-08-distillation.md)
- [09　结果奖励、过程监督与开放任务评分](docs/03-09-rewards.md)
- [10　合成数据的自我改进与盲区审计](docs/03-10-synthetic.md)
- [11　TRL 与 vLLM 怎样一起训练：从四条回答到下一版权重](docs/03-11-rollout.md)

### 04 · 视觉与多模态

- [01　ViT 与 Swin：把像素变成序列](docs/04-01-vit.md)
- [02　MAE 与 DINO：没有标签时学什么](docs/04-02-self-supervision.md)
- [03　CLIP 与 SigLIP：图文对齐的两种损失](docs/04-03-clip.md)
- [04　从 BLIP-2 到 LLaVA：视觉特征如何进入语言模型](docs/04-04-vlm.md)
- [05　Qwen2.5-VL：动态分辨率、文档定位与视频时间](docs/04-05-grounding.md)
- [06　从语音识别到 Qwen2.5-Omni 全模态对话](docs/04-06-omni.md)
- [07　具身智能：视觉语言动作模型与世界模型](docs/04-07-vla.md)

### 05 · 扩散与生成模型

- [01　生成建模的起点：从似然到 VAE 与 GAN](docs/05-01-generative.md)
- [02　DDPM：把逐步生成变成一次随机去噪训练](docs/05-02-ddpm.md)
- [03　从分数函数到 DDIM：采样为什么可以加速](docs/05-03-sampling.md)
- [04　潜空间扩散：文本条件、CFG 与 ControlNet](docs/05-04-latent.md)
- [05　DiT 与视频生成：从图像块到时空序列](docs/05-05-dit-video.md)
- [06　Flow Matching 与 Rectified Flow：学习概率流的速度](docs/05-06-flow.md)
- [07　离散扩散语言模型：从掩码恢复到并行解码](docs/05-07-discrete.md)

### 06 · 大模型系统

- [01　GPU 性能与混合精度：用 Roofline 找瓶颈](docs/06-01-roofline.md)
- [02　FlashAttention 与 Triton：让注意力分块计算](docs/06-02-flash-attention.md)
- [03　数据并行与 ZeRO、FSDP：算清每卡显存](docs/06-03-sharding.md)
- [04　张量、流水、上下文与专家并行](docs/06-04-parallelism.md)
- [05　多机训练与容错：让断点恢复可验证](docs/06-05-recovery.md)
- [06　vLLM 与 PagedAttention：管理 KV 缓存和请求队列](docs/06-06-serving.md)
- [07　量化与推测解码：少搬权重，少等串行步骤](docs/06-07-compression.md)
- [08　在线压测与 SLO：找出可承诺的服务容量](docs/06-08-slo.md)
- [09　vLLM 源码一：从一条聊天请求追到第一段正文](docs/06-09-vllm-request.md)
- [10　vLLM 源码二：调度器怎样让长提示和短回答搭同一班车](docs/06-10-vllm-scheduler.md)
- [11　vLLM 源码三：GPU Worker 怎样把四个输入变成两个答案](docs/06-11-vllm-worker.md)

### 07 · 应用、评测与前沿

- [01　RAG 如何从文档得到有据可查的回答](docs/07-01-rag.md)
- [02　Embedding 对比学习与向量索引](docs/07-02-embeddings.md)
- [03　智能体：ReAct、函数调用与 MCP](docs/07-03-agents.md)
- [04　大模型评测：基准、裁判与统计判断](docs/07-04-evaluation.md)
- [05　机制可解释性与因果干预](docs/07-05-interpretability.md)
- [06　幻觉、概率校准与安全评测](docs/07-06-trust.md)
- [07　通义千问案例：从模型报告到推理配置](docs/07-07-qwen.md)
- [08　前沿精读：稀疏计算、稀疏注意力与条件记忆](docs/07-08-sparsity.md)
- [09　上下文工程：怎样在有限窗口里保留有效信息](docs/07-09-context.md)
- [10　多智能体编排：谁做决定，谁交接，谁核验](docs/07-10-orchestration.md)
- [11　智能体安全：从指令来源到可复核的行为评测](docs/07-11-safety.md)
- [12　进阶 RAG：从表格切分到多步检索与 GraphRAG](docs/07-12-advanced-rag.md)

### 08 · 课程与综合实践

- [01　按 CS336 的五类作业规划学习](docs/08-01-cs336.md)
- [02　综合实验：从零训练微型 Transformer](docs/08-02-training.md)
- [03　实战设计：从七十亿参数到服务预算](docs/08-03-budget.md)
- [04　跟着 Trainer 走一遍训练、续训与推理](docs/08-04-train-step.md)

### 09 · 论文精读与实验

五组路线按从读表、推导到迁移的顺序编排。每篇有独立的实验脚本和自测讲解。奖项以作者公开记录为据。

#### 读懂实验表与获奖工作

- [多轮对话：同一个任务，分几次说为什么做不好？](docs/09-16-dialog.md) · [实验](examples/09_16_dialog.py)
- [门控注意力：读到了，为什么还要关掉？](docs/09-13-gated-attention.md) · [实验](examples/09_13_gate.py)
- [AWQ：为什么相同的四位权重，输出误差差几十倍？](docs/09-14-awq.md) · [实验](examples/09_14_awq.py)
- [VAR：下一步生成一整张更细的图](docs/09-15-var.md) · [实验](examples/09_15_var.py)

#### 数据、训练与验证

- [等预算预训练，如何判断一次语料筛选值不值](docs/09-03-curation.md) · [实验](examples/09_03_curation.py)
- [Muon 怎样改变矩阵更新，训练日志又能证明什么](docs/09-04-muon.md) · [实验](examples/09_04_muon.py)
- [DeepSeek-R1：32B 模型该向老师学，还是自己探索？](docs/09-05-distill.md) · [实验](examples/09_05_feedback.py)
- [DeepSeekMath-V2：怎样训练模型检查自己的证明？](docs/09-06-verification.md) · [实验](examples/09_06_verifier.py)

#### 多模态与生成

- [MAE 精读：为什么故意让图像更难补全](docs/09-07-mae.md) · [实验](examples/09_07_mae.py)
- [DeepSeek-OCR 2 精读：让图块学会阅读顺序](docs/09-08-ocr.md) · [实验](examples/09_08_ocr.py)
- [精读 DiT：零初始化为何不会锁死扩散 Transformer](docs/09-09-dit-gates.md) · [实验](examples/09_09_dit_gate.py)
- [精读 RAE：重建更准，为什么生成反而更差](docs/09-10-rae.md) · [实验](examples/09_10_rae_noise.py)

#### 架构与推理系统

- [Engram 条件记忆：把常见词组交给查表](docs/09-01-engram.md) · [实验](examples/09_01_engram.py)
- [Attention Residuals：让每一层选择要读取的深度](docs/09-02-attnres.md) · [实验](examples/09_02_attnres.py)
- [DeepGEMM 的 Mega MoE 如何重叠通信与计算](docs/09-11-mega-moe.md) · [实验](examples/09_11_mega_moe.py)
- [EAGLE-3 的多步草稿训练与候选树](docs/09-12-eagle.md) · [实验](examples/09_12_draft_tree.py)

#### 2026 · 从残差流到智能体分工

网页中可以调参数，Markdown 里可以跟着图解手算。先做一次预测，再运行 CPU 实验。模型和内核版本以各篇的固定源码或技术报告为准。

| 精读与图解 | 动手改一个条件 | CPU 对照 |
| --- | --- | --- |
| [mHC 残差混合](docs/09-17-mhc.md) · [图](docs/figures/mhc.svg) | 把本路保留比例改成一半，什么量会消失？ | [双随机约束与写回](examples/09_17_mhc.py) |
| [DeepSeek-V4 压缩注意力](docs/09-18-compression.md) · [图](docs/figures/compression.svg) | 只改未来的两个数，已选摘要会变吗？ | [可见性与分段缓存](examples/09_18_compression.py) · [V4.1 存储布局](examples/06_kv_layout.py) |
| [DFlash 与 DFlash 2](docs/09-19-dflash.md) · [图](docs/figures/dflash.svg) | 把条件提案换成平均分布，验收率变高就可靠吗？ | [连续前缀和拒绝修正](examples/09_19_dflash.py) |
| [Kimi K2.5 的 PARL](docs/09-20-parl.md) · [图](docs/figures/parl.svg) | 把并发名额从三个减到两个，哪种分工更快？ | [表格复算和有限并发](examples/09_20_parl.py) |

## 本地构建、测试与发布

安装 Node.js 20+ 和 Python 依赖，在仓库根目录执行以下命令。Windows 下的 npm 命令会优先使用已激活的 Python 虚拟环境，否则尝试 `py -3` 或 `python`，并为子进程启用 UTF-8。单独运行示例时可将 `python3` 换成 `python -X utf8`。选修 GPU 实验按 Linux 环境编写。

```bash
npm ci
npm test
npm start
```

- `npm test` 生成静态站点并核验 Markdown、HTML、站内链接与插图，随后在子进程中逐个运行 CPU 实验。它还会核对先修关系、阅读层级、自测题和下载包，测试填空题参考解并运行 GPU 选修的离线自检。无需安装 GPU 依赖或访问外部论文网站。
- `npm start` 重新生成 `dist/`，并用 Python 静态服务器监听 3000 端口。资源随站点分发，阅读时无需 CDN。
- **选测网页互动**　安装 Python Playwright 和 Chromium 后，运行 `npm run build && python3 scripts/check_experiments.py`。在手机和桌面两种视口检查 06.10、09.17–09.20 的滑块、匹配框和调度结果。
- 修改图解或问答后，可运行 `npm run build && python3 scripts/handbook.py && npm run build` 重新生成 `web/LLM-Atlas.pdf` 并同步到站点。导出手册需要 Python Playwright、Chromium 和中文字体。网页图解及参考答案在 `scripts/figures.js` 中维护。
- 维护者提交源码后可运行 `npm run deploy`。脚本再次测试，以独立 Git 索引将构建结果推送至 `gh-pages` 分支，无强制推送。若需公开网页，在 GitHub 的 Settings → Pages 选择 Deploy from a branch → gh-pages → / (root)。

## 内容边界

本项目参考 [Stanford CS336](https://stanford-cs336.github.io/) 的课程主题，自行组织内容和实验。论文索引包含预印本、正式发表的论文、官方实现、技术报告与课程资料。示例数字和模拟结果用于说明原理。目标版本的模型接口、硬件性能和论文结论请结合原始来源复核。内容选择覆盖主要方法和代表性进展，不保证收录每个新模型或每篇论文。

站点资料数量按外部 URL 去重统计，包含同一篇论文的不同原表、代码、数据和日志定位。CPU 教学实验不等价于重跑论文的全部训练与评测。
