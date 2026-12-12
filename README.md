# LLM Atlas · 大模型知识库

从一个词元的梯度，读到一个模型的训练与上线。全中文讲义，配套公式推导、论文导读、Mermaid 流程图与独立的 Python 数值实验。

**8 个模块 · 58 篇讲义 · 196 份论文及资料 · 32 个 CPU 实验**

**[在线阅读 LLM Atlas](https://cs-w0r1d.github.io/LLM/)** · [论文索引](https://cs-w0r1d.github.io/LLM/papers.html) · [代码实验](https://cs-w0r1d.github.io/LLM/labs.html) · [学习路线](https://cs-w0r1d.github.io/LLM/path.html)

[八周学习计划](docs/08-01-cs336.md) · [训练第一个 Transformer](docs/08-02-training.md) · [通义千问案例](docs/07-07-qwen.md) · [代码目录](examples/)

## 怎么开始

- **直接阅读**　点击下方目录，在 GitHub 内查看讲义、公式和流程图。
- **离线阅读**　下载 [gh-pages 分支的静态站点压缩包](https://github.com/cs-w0r1d/LLM/archive/refs/heads/gh-pages.zip)，解压后在包含 `index.html` 的目录运行 `python3 -m http.server 3000 --bind 127.0.0.1`，用浏览器访问本机 3000 端口。可用全文搜索、论文筛选、代码下载和预算计算器。阅读进度由浏览器本地保存。
- **运行实验**　使用 Python 3.10+ 和 NumPy。实验使用合成数据或小型算例，无需 GPU、模型权重或 API 密钥。文中的 PyTorch 片段和伪代码用于解释算法，独立脚本位于 `examples/`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 examples/08_train.py
```

## 学习地图

```mermaid
flowchart TD
 A["01 模型基础与架构"] --> B["02 预训练"]
 A --> D["04 视觉与多模态"]
 B --> C["03 后训练与强化学习"]
 B --> F["06 大模型系统"]
 D --> E["05 扩散与生成模型"]
 C --> G["07 应用、评测与前沿"]
 F --> H["08 课程与综合实践"]
 E --> H
 G --> H
 classDef intro fill:#e1ecff,stroke:#3461cd,color:#163d88
 classDef lab fill:#d9f6f1,stroke:#11887c,color:#075d56
 class A,B,C intro
 class G,H lab
```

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

### 02 · 预训练

- [01　分词器如何分配模型的阅读预算](docs/02-01-tokenization.md)
- [02　预训练语料的清洗、去重与配比](docs/02-02-corpus.md)
- [03　训练目标与样本拼接的边界条件](docs/02-03-objectives.md)
- [04　Scaling Laws 与训练预算的反推](docs/02-04-scaling.md)
- [05　从 AdamW 到学习率调度](docs/02-05-optimization.md)
- [06　训练稳定性与故障回放](docs/02-06-debugging.md)
- [07　评估预训练与领域继续训练](docs/02-07-evaluation.md)
- [08　从 BERT、GPT 到 Llama，怎样读懂预训练路线](docs/02-08-evolution.md)

### 03 · 后训练与强化学习

- [01　监督微调：对话模板与损失掩码](docs/03-01-sft.md)
- [02　参数高效微调：LoRA 与 QLoRA](docs/03-02-lora.md)
- [03　奖励模型：把人类比较转成学习信号](docs/03-03-reward.md)
- [04　从 MDP 到策略梯度与 GAE](docs/03-04-mdp.md)
- [05　RLHF 与 PPO：从采样到受约束更新](docs/03-05-ppo.md)
- [06　DPO 与离线偏好优化](docs/03-06-dpo.md)
- [07　GRPO、可验证奖励与 DeepSeek-R1](docs/03-07-grpo.md)
- [08　推理蒸馏与测试时计算](docs/03-08-distillation.md)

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

### 07 · 应用、评测与前沿

- [01　RAG 如何从文档得到有据可查的回答](docs/07-01-rag.md)
- [02　Embedding 对比学习与向量索引](docs/07-02-embeddings.md)
- [03　智能体：ReAct、函数调用与 MCP](docs/07-03-agents.md)
- [04　大模型评测：基准、裁判与统计判断](docs/07-04-evaluation.md)
- [05　机制可解释性与因果干预](docs/07-05-interpretability.md)
- [06　幻觉、概率校准与安全评测](docs/07-06-trust.md)
- [07　通义千问案例：从模型报告到推理配置](docs/07-07-qwen.md)
- [08　前沿精读：稀疏计算、稀疏注意力与条件记忆](docs/07-08-sparsity.md)

### 08 · 课程与综合实践

- [01　按 CS336 的五类作业规划学习](docs/08-01-cs336.md)
- [02　综合实验：从零训练微型 Transformer](docs/08-02-training.md)
- [03　实战设计：从七十亿参数到服务预算](docs/08-03-budget.md)

## 本地构建、测试与发布

安装 Node.js 20+ 和 Python 依赖，在仓库根目录执行以下命令。

```bash
npm ci
npm test
npm start
```

- `npm test` 生成静态站点并核验 Markdown、HTML、站内链接与插图，随后在子进程中逐个运行 CPU 实验。它不请求外部论文网站。
- `npm start` 重新生成 `dist/`，并用 Python 静态服务器监听 3000 端口。资源随站点分发，阅读时无需 CDN。
- 维护者提交源码后可运行 `npm run deploy`。脚本再次测试，以独立 Git 索引将构建结果推送至 `gh-pages` 分支，无强制推送。若需公开网页，在 GitHub 的 Settings → Pages 选择 Deploy from a branch → gh-pages → / (root)。

## 内容边界

本项目参考 [Stanford CS336](https://stanford-cs336.github.io/) 的课程主题，自行组织内容和实验。论文索引包含预印本、正式发表的论文、官方实现、技术报告与课程资料。示例数字和模拟结果用于说明原理。目标版本的模型接口、硬件性能和论文结论请结合原始来源复核。内容选择覆盖主要方法和代表性进展，不保证收录每个新模型或每篇论文。
