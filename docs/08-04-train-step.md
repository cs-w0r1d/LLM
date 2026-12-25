# 跟着 Trainer 走一遍训练、续训与推理

两条对话分两次送进模型，参数应该动几次？从五个有效目标出发，跟踪一次梯度更新，再把同一份权重交给推理引擎。

> **30 秒直觉**　两张练习卷分别有两题和三题。每题同分时，两张卷的扣分合起来除以五。老师可以分两次批改，但要收齐结果才调整一次教案。
>
> **核心问题**　怎样确认分批训练仍然学到同一个目标、恢复后走在同一条轨迹上、部署时用的也是同一套输入？
>
> **先修**　[02.10 对话打包](02-10-packing.md) · [03.01 监督微调](03-01-sft.md) · [08.02 微型 Transformer](08-02-training.md)

```mermaid
flowchart LR
  N0["按批整理对话"] --> N1["统计有效目标"] --> N2["前向和反传两次"] --> N3["裁剪并更新一次"] --> N4["保存和恢复"] --> N5["只给前缀再生成"]
```

## 【核心直觉】把两条对话送进同一个优化步

沿用打包课的甲、乙两道题，把乙的答案加长一个词。现在让两条对话各占一个微批。每个汉字在教学词表里占一格，词表按 `始问甲乙答一二终` 从 0 到 7 编号。最后的“终”也是要学的目标。

| 对话 | 输入 | 计分的目标 | 提供预测的 logits 行号，从 0 起 |
| --- | --- | --- | --- |
| 甲 | 始 问 甲 答 一 终 | 一、终 | 3、4 |
| 乙 | 始 问 乙 答 二 一 终 | 二、一、终 | 3、4、5 |

假设两条对话的逐词损失分别加到 2 和 6。本步按词平均是 $(2+6)/5=1.6$。先给每份卷子求平均再平分，则得到 $(2/2+6/3)/2=1.5$。后一种算法让甲的每个词占四分之一，乙的每个词只占六分之一。先写出希望谁等权，才能选对分母。

![甲、乙两个微批分别贡献两个和三个目标，各自的损失和都除以五后反传。梯度累加后统一裁剪，AdamW 与学习率调度各前进一步。](figures/train-step.svg)

下载[训练步实验](../examples/08_train_step.py)，先在仓库根目录用 NumPy 做一次检查。

```bash
python3 examples/08_train_step.py
```

这里故意把前缀编码写成四条固定规则。读到“答”时看问题是甲还是乙，已经开始回答时看刚读到的是一还是二。只训练一个 $4\times8$ 的输出矩阵，便于把梯度逐项算出来。真实模型如何自己学出前缀特征，见后面的单层 Llama 实验。

## 【数学推导】两种损失一模一样，梯度却不同

把输出矩阵初始化为零，每个有效词的损失都是 $\ln 8\approx2.079442$。这时无论先按词平均还是先按卷平均，日志里的首个数字都会相同。看一下“甲答”预测“一”的那个参数。正确类别的 logit 对单词交叉熵的导数为 $1/8-1=-7/8$，对应参数只在这一处被用到。

| 平均方式 | 这一项梯度 |
| --- | ---: |
| 五个目标等权 | $(-7/8)/5=-0.175$ |
| 两条对话等权 | $(-7/8)/2/2=-0.21875$ |

还有一行参数被复用了两次。两条对话都在读到“一”后预测“终”，两份梯度要相加。其余三行各出现一次。单个目标的八维梯度平方和是 $(7/8)^2+7(1/8)^2=7/8$。因此第一次裁剪前的全局范数为

$$
\|g\|_2=\frac{\sqrt{(1^2+1^2+2^2+1^2)\times7/8}}{5}
\approx0.494975.
$$

脚本用中心差分核对梯度，再把总范数限制在 0.25。两种分母下的梯度差范数约为 0.066144。只比第一次 AdamW 更新后的权重也容易漏检，因为第一步的自适应归一化会让同号、不同大小的梯度产生相近的步长。**最有辨识力的检查点在最后一次反传完成、梯度裁剪开始之前。**

## 【源码机制】从 DataLoader 追到 backward

下面固定 Transformers 4.56.2、Accelerate 1.10.1 和 PyTorch 2.8.0，沿单进程 CPU、标准因果语言模型损失、无标签平滑的路径阅读。不同版本的行号、参数传递和默认优化器可能变化。

### 【源码机制】第一站，批里究竟有哪三个张量

从 [Trainer 构造 DataLoader](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L1085-L1150) 找到 `collate_fn`。采样器决定拿哪些行，整理函数把这些行变成张量。脚本中的 `collate(rows)` 把甲乙放到一起做整批对照，右侧补齐到七格。三个张量都是 $[2,7]$。

```text
input_ids        0  1  2  4  5  7  7       0  1  3  4  6  5  7
attention_mask   1  1  1  1  1  1  0       1  1  1  1  1  1  1
labels           ·  ·  ·  ·  5  7  ·       ·  ·  ·  ·  6  5  7
```

圆点代表 `-100`。甲结尾两个 7 中，前一个是该学习的结束符，后一个是填充。这里依据实际长度保留前者。若套用 [DataCollatorForLanguageModeling 的非掩码语言模型分支](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/data/data_collator.py#L1016-L1034)，它会从输入重新复制标签，把等于填充 ID 的位置都设为忽略。这样既可能抹掉真实结束符，也会重新给提示计分。使用助手区间监督时要核对整理后的标签。

### 【源码机制】第二站，先凑齐分母，再逐批前向

[内层训练循环](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L2619-L2672) 先取本次更新的一组微批。这里每个微批一条对话，累计两次。两个输入分别是 $[1,6]$ 和 $[1,7]$，次序由采样器决定。对应路径的 [get_batch_samples](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L5570-L5621) 统计所有未被忽略的标签，得到 `num_items_in_batch=5`。这一步只需要拿到标签，无须让两个微批的激活同时留在内存里。

[compute_loss](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L4088-L4110) 把分母传给支持它的模型。[LlamaModel](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/models/llama/modeling_llama.py#L364-L409) 查词嵌入、构造因果掩码、计算旋转位置表示，依次经过解码层和末尾归一化。[语言模型头](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/models/llama/modeling_llama.py#L459-L482) 把每个位置的 64 维隐藏状态投影成八个 logits。整批对照的形状依次为 $[2,7]$、$[2,7,64]$、$[2,7,8]$。

[ForCausalLMLoss](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/loss/loss_utils.py#L28-L68) 在标签右侧补一个忽略值，切掉最左一格。于是甲的第 3 行 logits 对准第 4 个下标的“一”。不要在整理器里再移一次。给定分母时，它先把本微批的交叉熵求和，再除以整步目标数。

### 【工程反例】第一格也有标签时，分母会多算吗

这版计数逻辑在移动**之前**检查原标签。如果两行首格各放一个有效标签，原标签会数出 7 项。移位后，首格都没有前一个位置能预测，实际仍只有 5 项。相同的损失和被除以 7，梯度只剩预期的 $5/7$。本例把提示全部屏蔽，两个口径一致。移植到全词监督的独立序列时，先核对下面两项。若整步没有有效目标，在进入优化步前处理空批，避免除以零。

```python
before = (labels != -100).sum()
after = (labels[:, 1:] != -100).sum()
assert before == after and after > 0
```

## 【源码机制】第三站，为什么两个 backward 只配一个 step

[training_step](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L3998-L4062) 切到训练模式、准备输入、计算损失并调用 [Accelerator.backward](https://github.com/huggingface/accelerate/blob/v1.10.1/src/accelerate/accelerator.py#L2702-L2734)。这里由 [Trainer 管理累积次数](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L5419-L5464)，脚本的 Accelerator 自身按一步处理。模型已收到整组分母，这条路径无需再除以二。换成自定义损失、独立的 Accelerate 训练循环或多卡归约，都要重新核对缩放位置。

将单进程普通精度的关键顺序摊开，手写循环可以像下面这样。这里假设 `batches` 是可重复遍历的微批列表，优化器和按步调度器已初始化。

```python
model.train()
optimizer.zero_grad(set_to_none=True)
n = sum(int((b["labels"][:, 1:] != -100).sum()) for b in batches)
if n:
    for b in batches:
        loss = model(**b, num_items_in_batch=n, use_cache=False).loss
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
    optimizer.step()
    scheduler.step()
```

每次反传都把梯度加到参数的 `.grad`。如果在两个微批之间清零，甲或乙会白算一次。如果每个微批都更新，后一个梯度就在不同的参数上求得。若各自先裁剪再相加，遇到方向相反的梯度可能抵消掉本该保留的部分。

[Trainer 的更新边界](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L2693-L2755) 先做梯度裁剪，再调优化器，把下次学习率准备好，最后清梯度。这里固定 `optim="adamw_torch"`，[AdamW](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adamw.py#L21-L50) 把解耦权重衰减开关交给 Adam。在 [普通单张量分支](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/adam.py#L400-L536) 可以找到参数衰减、两阶矩更新、偏差修正与参数步进。若混合精度溢出导致优化器跳过更新，此版本会跳过相应的按步学习率调度，但仍会增加 `global_step`。排查时应同时记录实际更新、调度和跳步标记。

## 【核心直觉】让 CPU 真的学会这两条，再从中途重跑

选做实验使用随机初始化的一层 Llama，单个注意力头宽 64，前馈中间层宽 128。它没有下载预训练权重。下面是在 Linux x86-64、Python 3.12 下从仓库根目录运行的独立环境命令。安装时需要联网，训练、导出和重新加载都在本机完成。

```bash
python3 -m venv ../llm-train-cpu
source ../llm-train-cpu/bin/activate
python3 -m pip download --no-deps --index-url https://download.pytorch.org/whl/cpu -d "$VIRTUAL_ENV/wheels" torch==2.8.0+cpu
python3 -m pip install "$VIRTUAL_ENV"/wheels/torch-*.whl numpy==2.3.5 transformers==4.56.2 accelerate==1.10.1
HF_HUB_OFFLINE=1 python3 examples/08_train_step.py --hf --export ../tiny-llama
python3 gpu_labs/verify_export.py --numpy ../tiny-llama
deactivate
```

省略 `--export ../tiny-llama` 时，模型随临时目录清理。指定导出路径时须使用新目录或空目录。按下列顺序看脚本里的断言。

1. `hf_demo` 在同一份初值上分别整批反传、分两次反传，逐个比较所有参数的梯度。模型没有 dropout。随后 `TraceTrainer.training_step` 取出真实 Trainer 第一次裁剪前的梯度，和整批结果再比一次。
2. `train` 每次更新消费两条样本，32 步共处理 160 个计分目标。第 16 步保存断点。让另一份随机初始化的模型从这里恢复，继续到第 32 步。两次终点逐个参数做容差比较。
3. 从终点导出，再用 `from_pretrained` 重新加载。只给“始问甲答”和“始问乙答”，检查贪心续写和结束符。这个测试故意让模型记住两条样本，只检验训练、续训、导出和推理能否接通。换到未见过的问题还要单独评测。

### 【源码机制】训练断点和推理目录分别装了什么

在 [Trainer._save_checkpoint](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L3318-L3365) 找到模型保存和 `save_only_model` 分支。默认训练断点还会保存优化器、调度器、随机状态以及适用的缩放器和 Trainer 状态。恢复时，[训练循环会加载优化器和调度器](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L2497-L2518)。要复现中途打乱的数据流，还得保持采样和分片配置一致，参见[断点恢复](06-05-recovery.md)。

本次交给推理端的目录只保留 `config.json`、`generation_config.json`、`model.safetensors` 和 `baseline.json`。最后一份是实验写出的验收记录，包含固定词表和按 ID 表示的输入、输出。这里直接传词元编号，不需要分词器文件。换成真实对话服务，须同步分词器、聊天模板、特殊词元与生成配置。

## 【核心直觉】把同一份卷子交给推理端

在 [generate 的逐步生成循环](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/generation/utils.py#L2858-L2927) 看第一个词怎样出现。首轮读完整提示，取最后一个位置的 logits，经过生成规则处理后贪心选最大项，拼到序列后，再检查停止条件。启用 KV 缓存后，后面的步骤复用已算过的前缀。训练时乙的“二”来自标准答案，推理时它必须由模型自己先生成，第二步才有机会接“一”。

| 提示 ID | 新生成的 ID，含首个结束符 | 对应词 |
| --- | --- | --- |
| 0、1、2、4 | 5、7 | 一、终 |
| 0、1、3、4 | 6、5、7 | 二、一、终 |

本次 CPU 实验通过上述梯度、恢复和生成检查。再看[独立前向脚本](../gpu_labs/verify_export.py)的 `--numpy` 路径。它直接读取导出的矩阵，逐词更新 KV，再把输出与基线比较。两条续写逐个 ID 一致，说明同一份训练权重能在另一套实现中完成本例。

转到独立的 vLLM 0.36.0 环境后，按 [vLLM 验收](../gpu_labs/README.md#lab-6) 运行 `python3 gpu_labs/verify_export.py ../tiny-llama`。先对齐输入 ID、贪心规则和停止条件，再比较新增 ID。如果只差最后的 7，先查结束符是否被过滤。如果第一个词就不同，先查词表、权重路径和提示末尾。相同的两条输出只能支持这两条请求上的一致性，不能据此推出精度和性能在其他负载下也相同。

## 延伸阅读

- [Trainer 训练入口](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L2216-L2356) 沿恢复参数和内层循环找到第一次前向。
- [PyTorch 梯度裁剪实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/utils/clip_grad.py#L149-L224) 核对返回的是裁剪前范数，所有参数共用同一个缩放系数。
- [两卡损失归约](03-01-sft.md) 把本例的两个微批换成两张卡，重新写出各自反传的分母。
