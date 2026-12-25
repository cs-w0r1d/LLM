# vLLM 源码三：GPU Worker 怎样把四个输入变成两个答案

上一轮发给 GPU 的是两条请求，一条只追加一个词，另一条补完三个提示词。为什么模型处理了四行，客户端只收到两个新词元？

> **30 秒直觉**　把两个人的稿纸排在一张长桌上，每格要写清三件事。它是谁的、在原稿第几行、写好后放进哪个抽屉。桌上的顺序可以改，稿子不能串。
>
> **核心问题**　怎样从一份调度计划还原位置、KV 槽、可见历史、采样行和请求 ID？
>
> **先修**　[01.03 因果注意力](01-03-attention.md) · [01.05 旋转位置编码](01-05-position.md) · [06.10 vLLM 调度器](06-10-vllm-scheduler.md)

```mermaid
flowchart LR
  N0["收到调度计划"] --> N1["整理输入与位置"] --> N2["换算物理槽位"] --> N3["逐层执行注意力和前馈"] --> N4["选行并采样"] --> N5["按请求交还结果"]
```

## 【核心直觉】不要把批内行号当成词元位置

继续复算上一章的第 2 轮。A 的提示共 5 个词元，刚采出 A1，待把它读回。B 的 4 个提示词元只算过第 1 个。取本轮排列顺序为 A、B，所有位置从 0 编号。用页长 2 方便手算，示例不要求 GPU 后端支持这种小页。

| 扁平行 | 请求及输入 | 在各自序列中的位置 | 本轮是否从此行取新词 |
| ---: | --- | ---: | --- |
| 0 | A 的回答 A1 | 5 | 是，生成 A2 |
| 1 | B 的提示第 2 个词元 | 1 | 否，后面还有提示 |
| 2 | B 的提示第 3 个词元 | 2 | 否，后面还有提示 |
| 3 | B 的提示第 4 个词元 | 3 | 是，生成 B1 |

![四行的请求归属、序列位置和槽位。物理槽为 5、3、8、9，读出行 0 和 3 分别对应 A 和 B。](figures/vllm-worker.svg)

把本轮每个请求的输入个数 `[1,3]` 做前缀和并在开头补零，得到 `query_start_loc = [0,1,4]`。左闭右开区间 `[0,1)` 给 A，`[1,4)` 给 B。区间终点减 1 得到读出行 `[0,3]`。这些数字是**本轮扁平数组的下标**。RoPE 用的是各自序列中的位置 `[5,1,2,3]`，否则 B 的答案会随着同批其他请求的长度变化。

## 【数学推导】写到哪个槽，能读哪些槽

给 A 的物理页表是 `[3,5,2]`，B 的是 `[1,4]`。在单卡、单 KV 组、普通全注意力下，页长为 $P$，序列位置为 $t$，第 $r$ 个请求的物理页表为 $B_r$。

$$
\operatorname{slot}(r,t)=P\,B_r[\lfloor t/P\rfloor]+(t\bmod P).
$$

A 的位置 5 在逻辑页 2、偏移 1，物理页为 2，槽位为 $2\times2+1=5$。B 的位置 1、2、3 分别写入 3、8、9。按请求重排时，块表还要经过 `idx_mapping` 找到请求状态中的正确一行。这里的槽号以缓存中的词元位置为单位，计算字节地址时还涉及层、头、精度与后端布局。

**写入和读取的范围不同。** A 本轮只写槽 5，计算注意力却要读 6 个位置，按时间顺序是 `[6,7,10,11,4,5]`。B 的第一行查询只能读 `[2,3]`，即使槽 8、9 也已经写好。B 的最后一行才能读 `[2,3,8,9]`。只在四行上套一个全局下三角掩码，既可能读到另一条请求，也没有说明先前已缓存的词在哪里。

## 【源码机制】从加载权重追到选词

下面按 **vLLM 0.36.0 V1**、单卡 Llama、普通自回归、无投机和无填充阅读。模型运行器在 `v1/worker/gpu/model_runner.py`。旧教程写的文件路径可能属于另一版。以下链接都固定在同一个发布标签。

1. **加载模型。** [GPU Worker 创建运行器](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu_worker.py#L619-L634)，[load_model 取得加载器](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_runner.py#L415-L446)。读 [Llama 的权重映射](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/llama.py#L348-L365) 时注意，训练文件里分开的 Q、K、V 投影可装入合并参数。只按参数名逐个比，可能把布局变化误报成缺权重。
2. **准备输入。** [prepare_inputs](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_runner.py#L1542-L1674) 准备映射、前缀和、位置和序列长度。[输入拼接内核](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/input_batch.py#L453-L493) 把上一轮采出的 ID 填回解码位置，保留提示部分并计算 `logits_indices`。
3. **定位缓存。** [prepare_attn](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_runner.py#L1752-L1773) 取得块表和待写槽位。[槽位内核](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/block_table.py#L385-L427) 把逻辑位置换成物理位置。跨卡上下文并行和无效填充行另有处理。
4. **逐层前向。** [execute_model](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_runner.py#L2242-L2327) 可回放 CUDA Graph 或调用模型。沿直接执行路径进入 [Llama 解码层](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/llama.py#L314-L332)，再进 [LlamaAttention.forward](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/llama.py#L225-L235)，能看到合并投影、拆分 Q/K/V、旋转、注意力、输出投影。KV 读写交给注意力实现，Python 层无需显式拼回整段历史。
5. **从隐藏向量取词。** [sample](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_runner.py#L1792-L1853) 在普通单卡分支中按 `logits_indices` 选行，[模型状态接口](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_states/interface.py#L272-L275) 转到 [Llama.compute_logits](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/llama.py#L530-L548)，再交给[采样器](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/sampler.py#L226-L365)。贪心选最大分数的 ID。随机采样要考虑温度、截断和其他处理器。

以隐藏宽度 4096、词表 128000 为例，四行隐藏状态形状是 $[4,4096]$。只投影两行时得到 $[2,128000]$ 个分数。若分数用 FP32，张量占 $2\times128000\times4=1024000$ 字节。投影行数减半，前面处理四个位置的注意力和前馈仍要执行。若需要提示词对数概率，或使用投机、多步预测和并行采样，读出路径会变化。

### 【工程反例】已经有分数就可以发给用户吗

把时间退回第 1 轮。B 只处理了提示的第一个位置。即使运行器给它预留了一行 logits，真实提示还没有结束。[采样计数内核](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/input_batch.py#L537-L564) 对 `seq_len < prefill_len` 的行把可提交数设成 0。需要同时检查取了几行分数和确认了几个词。若 B 额外冒出一个词，先检查分块边界，再看客户端是否重复拼接累计输出。

## 【排障实战】用两种对照抓住串请求

运行[混合批次实验](../examples/06_vllm_worker.py)。脚本用固定随机数生成已完成位置变换的四维单头 Q、K、V，按槽位读写，并用连续数组的逐请求注意力逐行核对。实验最后的投影只用于观察读出行，未加载完整模型。

```bash
python3 examples/06_vllm_worker.py
```

| 操作 | 读出行 | 预期结果 |
| --- | --- | --- |
| 原始顺序 A、B | 0、3 | A 选 ID 4，B 选 ID 0 |
| 改为 B、A | 2、3 | 第一项变为 B 的 0，第二项为 A 的 4 |
| 页表变为 A 用 6、2、1，B 用 4、3 | 0、3 | 写槽变成 3、9、6、7，答案不变 |
| 错让 B 的最后一行读入 A 的全部历史 | 不变 | 注意力输出最大绝对偏差约 0.4854 |

**迁移练习**　把 B 请求单独送入模型能答对，和其他人一起推理就错了。怎样把问题缩到一层？

**推演**　先固定权重、提示 ID 和贪心参数，检查批内 ID 到请求的映射。记录每层输入位置、可见长度和本轮写槽。再对比单独运行和混批时 B 的第一个不同隐藏向量。若注意力之前就不同，先查输入和旋转位置。若只有注意力之后不同，优先查块表、槽位、因果边界和缓存是否被提前复用。真实设备还有精度和归约顺序差异，分数接近时要同时看第一名与第二名的差距。

## 延伸阅读

- [训练、续训与导出](08-04-train-step.md) 生成一份真实权重。用[实验 6](../gpu_labs/README.md#lab-6)分别做逐词 NumPy 前向和 vLLM 验收，复核输入与输出 ID。
- [AIinfra 第 4 周的页池实验](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/labs/w04.py#L95-L110) 从另一侧核对命中页与剩余计算。
