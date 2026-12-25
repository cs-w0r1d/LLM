# TRL 与 vLLM 怎样一起训练：从四条回答到下一版权重

同一道加法题交给 vLLM 做四遍。它只答对一次，训练日志里的损失却是零。接下来谁改参数？下一次采样怎样才能用到新参数？

> **30 秒直觉**　把同一份练习交给学生做四遍，老师先比较四份答案，再决定下一次怎样教。学生还得拿到新版笔记，不能继续照着旧版作答。
>
> **核心问题**　生成的词已经选定，梯度从哪里来？采样端和训练端各自记下的概率有什么用？
>
> **先修**　[03.07 GRPO](03-07-grpo.md) · [01.06 KV 缓存](01-06-kv.md) · [06.06 分页与调度](06-06-serving.md)

```mermaid
flowchart LR
  N0["按题组织提示"] --> N1["vLLM 生成多条回答"] --> N2["训练端重算概率并评分"] --> N3["按组计算优势"] --> N4["反传和更新参数"] --> N5["同步参数并重置前缀缓存"]
```

## 【核心直觉】同一批词在两边各走一遍

沿用[本库实验 4](../gpu_labs/align.py)的一条训练样本。输入是“只输出十进制整数。10+11 等于多少？”，另有一列 `gold="21"`，评分时才用。把提示、采样出的回答以及对应的概率记录下来，就得到一次采样轨迹（rollout）。

1. **vLLM 生成**　假设只会回答 21 或 20，每个答案占一个词元，再接一个结束符 EOS。这次四份回答依次为 21、20、20、20。采样端返回词元编号及所选词元的对数概率。
2. **训练端打分**　去掉特殊符号、去首尾空白后与答案逐条比较，奖励为 $(1,0,0,0)$。题目、标准答案和四条轨迹的对应关系必须保留。
3. **训练端学习**　把提示和已经选好的回答拼起来，按实际选词重新做前向。训练端可以对“此时给这个词多大概率”求导。抽中了哪个离散编号、答案是否精确相等，都无须求导。
4. **交接新权重**　优化器更新后，到下一次需要新回答时，再把参数交给 vLLM，清理受旧权重影响的前缀缓存。

![vLLM 用第 0 版权重生成四条回答，训练端比较奖励，分两次反传得到第 1 版权重。下一次生成前同步权重并重置前缀缓存。](figures/rollout.svg)

这里把 vLLM 当作训练流程里的**推理引擎**。训练端持有梯度和优化器状态。做普通问答服务时，流程可以在返回回答后结束。做在线 GRPO 时，训练器继续把这批回答变成下一步的学习材料。

### 【源码机制】先区分本库实验与源码里的两条分支

以下按 **TRL 0.23.1、Transformers 4.56.2** 的普通 PyTorch 损失路径阅读，采样细节对照 **vLLM 0.10.2**。本库 `gpu_labs/align.py` 明确设了 `use_vllm=False`，用 Transformers 的 `generate` 采样。它可以帮助检查标准答案、奖励和可训练的 LoRA 权重。要沿 vLLM 分支读代码，从下面这段配置开始。

```python
from trl import GRPOConfig, GRPOTrainer

# 源码导读用的配置片段。另需模型、数据、评分函数和已经就绪的 TRL 生成服务。
cfg = GRPOConfig(
    output_dir="runs/grpo-demo", max_steps=2, per_device_train_batch_size=2,
    gradient_accumulation_steps=2, num_generations=4, num_iterations=1,
    temperature=1.0, top_p=1.0, beta=0.0, loss_type="dapo",
    max_completion_length=12, report_to="none",
    use_vllm=True, vllm_mode="server", vllm_server_host="127.0.0.1",
)
```

| [生成模式配置](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_config.py#L399-L414) | 在哪里生成 | 怎样给同一道题凑齐四份回答 |
| --- | --- | --- |
| `server` | 单独运行 `trl vllm-serve`，训练端与生成端用不同 GPU | 主训练进程汇集提示，每四个重复项取一个，调用 `VLLMClient.generate(n=4)`，再把结果分回各进程 |
| `colocate` | 训练进程内构造 `LLM`，两套模型共享 GPU 显存 | 保留四份重复的输入，默认每份生成一个回答。张量并行时还须组内汇集和切回 |

`server` 需要 TRL 提供的生成、通信和参数更新接口。能访问普通 OpenAI 兼容的 `/v1/chat/completions`，只能证明问答服务可用。本库的 [Lab 3](../gpu_labs/README.md#lab-3) 正是普通推理服务，不能直接充当上表的 TRL 服务。共卡时还要把训练激活、梯度、优化器状态与 vLLM 的权重和 KV 缓存一起算进预算。

如果手边有两张 GPU，可以把生成服务放在 GPU 1，训练进程只看 GPU 0。下面是接口衔接示例，两端需要可用的对应版本依赖和同一份受支持的本地指令模型，模型应有对话模板及 EOS。示例直接训练模型参数，显存预算与 Lab 4 的 QLoRA 不同。

```bash
# 两个终端都将 MODEL_DIR 设为同一个本地模型目录。先在服务端启动。
CUDA_VISIBLE_DEVICES=1 trl vllm-serve --model "$MODEL_DIR" --host 127.0.0.1 --port 8000
```

```python
# 训练端在上面的 cfg 后接这段，启动 Python 前设置 CUDA_VISIBLE_DEVICES=0。
import os
from datasets import Dataset
from transformers import AutoTokenizer

path = os.environ["MODEL_DIR"]
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
question = [{"role": "user", "content": "只输出十进制整数。10+11 等于多少？"}]
text = tok.apply_chat_template(question, tokenize=False, add_generation_prompt=True)
data = Dataset.from_dict({"prompt": [text], "gold": ["21"]})

def exact(completions, gold, **kwargs):
    return [float(c.strip() == g) for c, g in zip(completions, gold, strict=True)]

trainer = GRPOTrainer(model=path, args=cfg, train_dataset=data,
                      reward_funcs=exact, processing_class=tok)
trainer.train()
```

这里故意只用一题来追踪调用。真实模型可能把 21 分成多个词元，也可能四次全对，得到四个零优势。下一节的固定轨迹由 CPU 实验提供。

## 【源码机制】在六个位置停下来，看数据怎样变形

以一张训练卡、四份回答、每个微批两条为例。以下链接指向各自的版本标签，从左到右读每一行。

| 断点 | 进来什么，出去什么 | 最值得核对的数 |
| --- | --- | --- |
| [GRPOConfig](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_config.py#L648-L684) 与 [RepeatSampler](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L654-L688) | 默认每次生成覆盖的微批数等于梯度累积步数。采样器重复题目 | $1\times2\times2=4$ 条，除以每题 4 条，恰好是 1 道题 |
| [_prepare_inputs](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L971-L1003) | 先生成并评分，再把各字段一起打乱和切片 | 微步 0 产生整批，微步 1 取缓存中的第二片。同一题的优势已在打乱前算完 |
| [_generate_and_score_completions](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L1141-L1277) 与 [服务端 generate](https://github.com/huggingface/trl/blob/v0.23.1/trl/scripts/vllm_serve.py#L543-L584) | 收到 `completion_ids`、`logprobs` 后右侧补齐。`logprobs=0` 仍返回所选词的值 | 本例两张表形状都是 $[4,2]$，包含 EOS |
| [掩码和旧策略](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L1334-L1391) | 找到第一个 EOS，保留它并遮掉后续位置。在无梯度模式下按需重算旧策略对数概率 | 本例有效生成位置共 8 个。开启截断回答屏蔽时要留意，这版先统计长度、再屏蔽整行 |
| [_calculate_rewards](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L1005-L1058) 与 [组内标准化](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L1433-L1470) | `gold` 随额外字段交给奖励函数。跨进程收齐各项得分后加权，再按题分组 | 单个奖励函数时为 $[4,1]$，合并后是 $[4]$，按题看成 $[1,4]$ |
| [_compute_loss](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L1622-L1711) 与 [Trainer.training_step](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L3998-L4062) | 当前策略带梯度重算概率，得到微批损失，调用 `accelerator.backward` | 每个微批有 $[2,2]$ 个词元位置。累积后外层循环才调用 [optimizer.step](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L2737-L2752) |

**怎样对齐词和 logits？** 假设提示长 $P$，回答长 2。把完整输入送入训练模型，在从零开始的第 $P-1$ 个位置读取“21”的概率，第 $P$ 个位置读取 EOS 的概率。第 $P+1$ 个位置预测的是 EOS 后面的词，要丢弃。[概率提取函数](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L818-L836)先移除最后一行，再截取末尾两个位置，除以温度并从对数 softmax 中取实际词元对应的值。

## 【核心直觉】损失显示零，参数也能变

四个奖励的均值为 0.25。这版 TRL 在 `scale_rewards="group"` 下使用 PyTorch 默认的样本标准差，分母取 $4-1$，得到 0.5。再给标准差加 $10^{-4}$，所以四个优势约为 $(1.4997,-0.4999,-0.4999,-0.4999)$。[03.07](03-07-grpo.md) 的主算例使用总体标准差，两套数值不应混用。

把回答 21 的概率设为 0.25。刚采完样，两边概率相同，当前与旧策略也相同，所有概率比都是 1。这时四个优势相加等于零。但稍微提高 21 的概率，正优势的正确回答变得更可能，负优势的错误回答变得更不可能。这两股力量使损失向同一方向变化。

运行[一次采样和更新](../examples/03_rollout.py)，观察起点的损失和斜率。

```bash
python3 examples/03_rollout.py
```

脚本只用 NumPy，固定随机种子，先验算两次微批累积与整批梯度一致，再用中心差分检查裁剪前后的梯度。教学模型只学一个数，使用学习率 1 的 SGD。输出应为 **损失 0，梯度约 −0.187463，更新后答对概率约 0.286765**。这说明本轮更新有方向，无法据此推断真实模型的泛化表现。

### 【数学推导】为什么分母是八

令回答 21 为 $a=1$，20 为 $a=0$，模型给出 $p=\sigma(\theta)$，第二个位置必然输出 EOS。取 `beta=0`、逐词元比率和该版默认的 `loss_type="dapo"`。所有回答长度相同，单卡上每个微批的分子都除以整批的 8 个有效生成位置。标量分母在[切分微批](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/utils.py#L1738-L1751)时原样保留。

如果跟到 `Trainer.training_step`，会发现那里还有一处按累积步数做除法的代码。回头看 [GRPOTrainer 初始化](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L411-L416)，它特意把 `compute_loss_func` 设成非空值，跳过了那次除法。这里再手动把两个微批的梯度取平均，就会把更新前的梯度缩小一半。

在新旧概率相同、没有触发裁剪的点，旧概率固定，答案词的对数概率对 $\theta$ 的导数为 $a-p$。EOS 的概率恒为 1，导数是零。把两片贡献相加，

$$
\frac{\partial L}{\partial\theta}
=-\frac{1}{8}\sum_{i=1}^{4}A_i(a_i-p)
=-\frac{1.4997\ldots}{8}.
$$

若某个实现把当前概率和分母里的旧概率都连到同一张计算图，整个比率作为函数恒等于 1，这个梯度就真的消失了。检查旧概率有没有停止求导。

## 【工程反例】三行概率记录，两种比率

对同一个提示、同一个回答前缀和同一个动作，分别记录生成端返回的对数概率 $\ell_s$、训练端在生成批次准备时重算并固定的 $\ell_o$ 和本次带梯度前向算出的 $\ell_\theta$。启用该版默认的 vLLM 重要性采样修正后，先算两种系数。

$$
w=\min(2,\exp(\ell_o-\ell_s)),\qquad
r=\exp(\ell_\theta-\ell_o).
$$

$w$ 试图修正生成端和训练端的分布差，$r$ 衡量训练策略相对旧策略移动了多少。按本文配置，单个词元的策略损失是

$$
-w\min\{rA,\operatorname{clip}(r,0.8,1.2)A\}.
$$

- **晚到的样本**　假设一次复用中，三个概率依次为 0.05、0.25、0.275。取优势 1。生成差异给出 $w=\min(2,5)=2$，更新幅度给出 $r=1.1$，损失为 $-2.2$。若直接拿当前概率除以生成概率再套一次策略裁剪，得到 $-1.2$。截断也放弃了完整的重要性权重，不能保证消除异步滞后的偏差。
- **权重一样，记录的概率仍不同**　vLLM 0.10.2 的 [V1 采样器](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py#L64-L103)默认在温度和惩罚之前取原始对数概率。两个候选的概率比为 $1:3$ 时，第一项为 0.25。只把温度改为 0.5，采样概率比变成 $1:9$，第一项为 0.1。训练端除过温度，若与原始值比较，修正系数就成了 $0.1/0.25=0.4$。核对引擎版本、概率返回模式和采样参数后，才能把差异归因给旧权重。

## 【排障实战】下一轮拿到新版了吗

`_last_loaded_step` 初始为 −1。训练器在**即将生成新回答**时比较它和 `state.global_step`。若不同，执行 [_move_model_to_vllm](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L895-L968) 并记录已加载的步数。若 `num_iterations` 大于 1，训练器可以先复用已生成的批次，优化器步数增加并不意味着已经发生下一次生成。

- 在 `server` 模式，[客户端](https://github.com/huggingface/trl/blob/v0.23.1/trl/extras/vllm_client.py#L300-L339)通过 HTTP 通知参数名、数据类型和形状，再经 NCCL 广播张量。[服务端扩展](https://github.com/huggingface/trl/blob/v0.23.1/trl/scripts/vllm_serve.py#L108-L153)接收权重并调用 `load_weights`。只看到 HTTP 返回成功还不够。
- 在 `colocate` 模式，代码直接调用模型的 `load_weights`。普通 PEFT 路径先合并适配器，处理参数名并加载，之后在训练侧解合并。量化底座、分片方式和目标引擎的权重格式都要单独核对。
- 两条路径都请求重置前缀缓存。KV 由旧参数计算得出，即使提示文本完全一致，也可能无法复用。脚本用一维投影模拟这一依赖，新参数配旧缓存仍给出 0.25。清理后得到 0.286765，与同一提示冷启动的结果一致。

**反查一次状态字段。** [TRL 服务端](https://github.com/huggingface/trl/blob/v0.23.1/trl/scripts/vllm_serve.py#L647-L657)对各工作进程返回值取 `all`。vLLM 0.10.2 的 [V1 引擎包装层](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/engine/llm_engine.py#L284-L285)调用了重置方法，却没有向上返回布尔值。`None` 也会让 `all` 得到假。反过来，[块池](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/core/block_pool.py#L269-L290)在还有普通块被占用时确实可能重置失败。排障时让上一批请求先结束，查块池警告，再固定提示词元、采样设置和权重版本，比对同步后的首步概率与独立冷启动结果。

**迁移练习**　把采样和训练改成异步流水线，版本 3 的回答在训练器升到版本 5 后才返回，能把它记成版本 5 吗？

**解答**　该轨迹仍来自版本 3。额外记录题号、组内编号、生成时的权重版本、词元和概率口径，按生成版本统计延迟、概率差与截断比例。排队较长时，可以限制在途批次或重新采样，再比较每秒有效更新数。这里的异步队列是扩展设计，本文跟踪的 TRL 默认路径按生成批次同步执行。

## 延伸阅读

- [TRL 0.23.1 的 vLLM 导入](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_trainer.py#L87-L89) 依赖 `GuidedDecodingParams`，在 [vLLM 0.10.2](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/sampling_params.py#L30-L65) 中能找到。切换到 [vLLM 0.36.0](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/sampling_params.py#L105-L137) 时接口已改用 `StructuredOutputsParams`，不要直接把新版引擎装进旧版训练实验环境。
- [TRL 的生成端修正设置](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_config.py#L601-L617) 核对重要性权重的上界，和策略更新的裁剪范围分开记录。
- [本库 Lab 4](../gpu_labs/README.md#lab-4) 检查适配器变化和留出题正确率。上文仅核对了公开源码和 CPU 算例，没有运行多卡 TRL 与 vLLM 联训。
