# GPU 选修实验 · 从数值验证到真实框架

先用 [CPU 实验](../examples/) 确认“算得对”，再选下面的一条路线测“在这台机器上付出了什么代价”。六项实验可以分别选做。实验 6 会使用 08.04 导出的微型模型。每组命令从仓库根目录运行。默认测试不安装这里的包，不启动 GPU 任务。

| 实验 | 准备 | 提交什么证据 |
| --- | --- | --- |
| [1 · Triton 算子](#lab-1) | 单卡，无模型 | 误差、时延分位数、两份 Nsight 采样 |
| [2 · FSDP2](#lab-2) | **同一台机器上两张卡** | 与单副本对照的一步参数校验、每个 rank 的时间线 |
| [3 · vLLM](#lab-3) | 单卡，7B 指令模型 | 配置、开环逐请求记录、首段时延、引用核验 |
| [4 · QLoRA 与 GRPO](#lab-4) | 单卡，建议从 1.5B 开始 | 适配器、梯度与奖励日志、固定留出集结果 |
| [5 · 量化回归](#lab-5) | 单卡，先跑 1.5B，另需 ARC-Easy | 逐题配对、生成速度、峰值显存 |
| [6 · 训练到部署](#lab-6) | CPU 可验收 NumPy 路径，vLLM 另需单卡 | 同一权重、同一提示、逐个比对输出 ID |

**硬件与开销。** 建议使用 Linux x86_64、Python 3.11 或 3.12 和 SM80 及以上 NVIDIA GPU。前五项实验以兼容 CUDA 12.8 的驱动为目标。实验 6 要单独核对所选 vLLM 轮子和本机驱动的兼容性。24 GiB 可作为单卡起点，实际显存要看上下文、缓存、引擎和并发。模型下载、磁盘与租卡另计。一次只跑一项，做完服务实验用 Ctrl+C 结束进程，云端实验结束还需检查账单与实例状态。双卡实验不能靠一张卡上开两个进程替代。

**验证范围。** 仓库提供采集命令和判读方法。编写时只做了 CPU 检查、Triton 解释执行与 SM80 离线编译、双进程 Gloo 分片训练、随机小模型上的训练接口测试和合成记录的评测接口核对。没有在此环境执行真实 GPU 训练、推理与压测，也没有可报告的 Nsight 截图或公开任务分数。

## 先准备一个隔离环境

无需安装选修依赖即可运行 [selfcheck.py](selfcheck.py)，它只用标准库，检查奖励与留出集、流式响应、仿真工具结果、延迟统计、成对评测等。不能验证 GPU 内核吞吐。

```bash
python3 gpu_labs/selfcheck.py
```

按需选择 `kernels`、`serve`、`hf` 或 `v1` 之一。前两项实验用 [kernels](requirements-kernels.txt)，第三项用 [serve](requirements-serve.txt)，第四和第五项用 [hf](requirements-hf.txt)。实验 6 的推理端用 [v1](requirements-v1.txt)。四个环境独立创建，避免损坏主线环境。下面用 Bash，所有产物保存在仓库之外。每次正式实验请指定一个新的 `RUN`。

```bash
export ENVROOT="$HOME/.venvs/atlas"
export RUN="$HOME/atlas-runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
track=kernels
python3 -m venv "$ENVROOT-$track"
source "$ENVROOT-$track/bin/activate"
python -m pip install -r "gpu_labs/requirements-$track.txt"
python -m pip check
python -m pip freeze > "$RUN/packages-$track.txt"
python gpu_labs/preflight.py "$track" > "$RUN/device-$track.json"
cat "$RUN/device-$track.json"
nvidia-smi > "$RUN/driver.txt"
git rev-parse HEAD > "$RUN/commit.txt"
```

[预检脚本](preflight.py)发现设备或版本不符合示例时返回 2。请先解决 `problems` 再继续。这里固定关键接口版本，完整复现还需保存传递依赖、硬件、环境变量和模型修订号。真机测量记录用同一组输入重复，单独标出预热、编译和数据加载。监控工具缺失不妨碍普通计时。

### 只有 CPU 时怎样试框架

安装对应选修环境后，可先跑以下两个互相独立的检查。它们都无需真实模型权重，安装完整 GPU 轮子本身仍占用数 GB 磁盘。

```bash
# kernels 环境
python gpu_labs/smoke_kernels.py
# hf 环境
HF_HUB_OFFLINE=1 python gpu_labs/smoke_hf.py
```

[算子检查](smoke_kernels.py)让 Triton 解释器在 CPU 上处理列数 1、127、128、129 和 4093，覆盖边界与残块，再用 3 种块大小分别验证分块矩阵乘法。[训练检查](smoke_hf.py)临时创建随机初始化的一层 Qwen2，训练普通 LoRA 一步、保存、重载后执行一步 GRPO，再生成留出集答案。该路径禁用 4 位量化。随机模型的四条回答可能全错，奖励相同且适配器不变是可解释的结果。

### 第 3–5 项需要本地可信权重

先查看 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 和 [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) 的模型卡与许可，按所选实验只取一个模型。建议使用不可变快照目录。脚本不执行自定义远程模型代码。若已有权重，直接令 `MODEL` 指向该目录。若确认要下载，下面的命令会从公开仓库解析一次当前 SHA，再固定该修订。

```bash
export REPO=Qwen/Qwen2.5-1.5B-Instruct
# 服务实验改用 REPO=Qwen/Qwen2.5-7B-Instruct
python - "$REPO" "$RUN" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo, run = sys.argv[1:]
sha = HfApi().model_info(repo).sha
path = snapshot_download(repo, revision=sha,
                         allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
Path(run, "snapshot.json").write_text(json.dumps(dict(repo=repo, revision=sha, path=path)))
PY
export MODEL="$(python -c 'import json,os; print(json.load(open(os.environ["RUN"]+"/snapshot.json"))["path"])')"
```

<a id="lab-1"></a>
## 1 · 手写归一化、在线 softmax 和分块矩阵乘法

### 一行一个程序

[前两个算子](kernels.py)每行使用一个 Triton 程序。RMSNorm 把平方和、缩放和乘权重合在一起。softmax 第一遍按块维护运行最大值与分母，第二遍重读输入再写出全部概率。因为必须输出每个词元的概率，这里无法像融合注意力一样只保留加权输出。

若上一块的最大值是 $m$、分母为 $z$，读到更大值 $m'$ 后，旧指数和会整体缩小为 $z e^{m-m'}$。第一块只有一个 0，第二块只有一个 10，若忘了修正，分母会被算成 2，正确值应略大于 1。把这个反例与[分块注意力讲义](../docs/06-02-flash-attention.md)对照。下列实现假设有限输入，尾部无效列分别按零和负无穷填充。

```bash
python gpu_labs/kernels.py --cols 4093 --tile 512 > "$RUN/kernel-512.jsonl"
python gpu_labs/kernels.py --cols 4093 --tile 128 > "$RUN/kernel-128.jsonl"
```

先与 FP32 参考核对每个元素及概率行和，再读 Torch 与 Triton 的毫秒数，输出数组依次为 P50、P20、P80。Torch 调用会创建输出，Triton 调用复用输出。这里测当前实现的前向调用，不含反向和整模型加速承诺。小批次可能受启动延迟主导，逐块循环也可能输给单次归约。

### 一个程序算一块输出，GEMM 为什么要分块？

给定 `A[M,K]` 和 `B[K,N]`，把 `C[M,N]` 切成边长为 T 的方块。读 [gemm_kernel](kernels.py) 时，先看两个 `program_id` 怎样选中一块，再沿 K 每次取 32 项。一次 `tl.dot` 让 A 的一行参与计算 T 个输出，B 的一列也由 T 行共享。累加器在全部 K 段算完后才写回。M、N、K 尾部越界的输入以零填充，输出只写有效位置。

```bash
# CPU 解释执行和 SM80 离线编译，均无需 GPU
python gpu_labs/smoke_kernels.py
python gpu_labs/smoke_kernels.py --compile-sm80

# 以下需要 CUDA。先试三个方向都有残块的尺寸，再只改 T
python gpu_labs/kernels.py --gemm 1027 1025 515 --block 64
for t in 32 64 128; do
    python gpu_labs/kernels.py --gemm 2048 2048 2048 --block "$t" > "$RUN/gemm-$t.jsonl"
done
```

**对照方法。** `torch.mm(out=...)` 和 Triton 复用同一组 FP16 输入、输出缓冲区，均用 FP32 累加。先用关闭 TF32 的 FP32 矩阵乘逐元素验证，再分别计时。JSON 记录最大绝对误差、P50/P20/P80 毫秒数和中位时延对应的有效 TFLOPS。一次乘加按 2 FLOP 计，吞吐为 $2MNK/(t_{\mathrm{ms}}\times10^9)$，不把补零的计算计入。

**读懂两个算术强度估计。** 每个 FP16 元素占 2 字节，C 只写一次。以 2048 阶方阵、T = 64 为例。

| 假设 | 读写字节数 | 有效 FLOP/字节 |
| --- | --- | ---: |
| 输入各读一次 `flop_per_byte_once` | $2(MK+KN+MN)$ | 682.67 |
| 每块独立取数 `flop_per_byte_per_tile` | $2(\lceil N/T\rceil MK + \lceil M/T\rceil KN + MN)$ | 31.51 |

第二行里，A 的同一段会被 32 列输出块读取，B 也会被 32 行输出块读取。把 T 翻倍，看看这两个数哪个会变。按 [Roofline 讲义](../docs/06-01-roofline.md)用算术强度乘以同一存储层的带宽，再与对应精度的峰值算力取较小值。两行都是模型估计。缓存命中、访存粒度会影响真实 DRAM 流量，大块还可能增加寄存器压力。采集后，用 $2MNK$ 除以 DRAM 读写字节之和，比较实测算术强度与这两个估计值。

**本次离线核验。** PyTorch 2.8.0 CPU 版与 Triton 3.4.0 下，3 种块大小各测单元素、整块、三个维度都有残块的情况，9 组均通过。对 FP32 参考的最大绝对误差约 0.00851，逐元素容差为 $0.002+0.002\times|\mathrm{ref}|$。三种块的 SM80 PTX 均包含 `mma.sync`。这些检查无法给出 GPU 时延或吞吐。

### 采集真实截图的步骤

```bash
nsys profile --trace=cuda,nvtx,osrt -o "$RUN/norm" python gpu_labs/kernels.py
ncu --set basic --kernel-name 'regex:.*(online_kernel|rms_kernel).*' \
    --launch-count 1 -o "$RUN/tile512" python gpu_labs/kernels.py --tile 512
ncu --set basic --kernel-name 'regex:.*online_kernel.*' \
    --launch-count 1 -o "$RUN/online128" python gpu_labs/kernels.py --tile 128
ncu --set basic --kernel-name 'regex:.*online_kernel.*' \
    --launch-count 1 -o "$RUN/online512" python gpu_labs/kernels.py --tile 512
ncu --section MemoryWorkloadAnalysis --section LaunchStats --kernel-name 'regex:.*gemm_kernel.*' \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum \
    --launch-count 1 -o "$RUN/gemm64" python gpu_labs/kernels.py --gemm 2048 2048 2048 --block 64
```

1. 用 Nsight Systems 打开 `norm.nsys-rep`。定位 `rms_torch` 与 `rms_triton` 两段 NVTX，展开 GPU stream，截取相同次数调用，标出核数和空隙。`do_bench` 自身还会清缓存，别把这些操作计为模型核。
2. 用 Nsight Compute 打开两份 `online*.ncu-rep`，截取相同面板，对照 Duration、Memory Throughput 与寄存器使用。若采集器未提供某项指标，记录版本和可用指标。硬件计数器不可用时请管理员确认权限。
3. 将截图与**不带采集器**的计时放在同一报告。重放、采集与同步会改变时延。不能把 ncu 中单次重放的值当作常态吞吐。

<a id="lab-2"></a>
## 2 · 双卡 FSDP2 和 Kineto

[两卡脚本](fsdp2.py)用同一初始参数和同一组全局样本。单副本先算 128 个样本的一步 SGD，两张卡各算 64 个，核对平均损失、梯度和重新聚合后的参数。这里让集合通信做求和，由 FSDP 处理梯度缩放，可避免依赖后端对 AVG 的支持。若各卡样本数不同，就不能直接平均两个局部均值。参数聚合的验证环节不在正式采集窗口内。

```bash
python gpu_labs/preflight.py fsdp2
torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2.py --out "$RUN/traces"
```

只有 CPU 时，可在单独的虚拟环境安装 PyTorch 2.8.0 CPU 版，使用下列命令验证同一套训练逻辑和两个进程的 CPU 时间线。此时后端为 Gloo，显存字段为 null，无法观察 NCCL 或 GPU stream。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 gpu_labs/fsdp2.py --cpu --out "$RUN/cpu-traces"
```

### 看一张真实的 CPU 时间线

![双进程 Gloo 训练中，rank 0 第 4 个采样步的前向耗时 25.06 ms，包含第 1 号块的前向准备及参数收集](kineto-cpu.svg)

上方从前向开始画到 SGD 结束，不含清梯度。下方只放大前向，三行共用一条时间轴。先看最外层的 `forward_local`，再沿同一线程找到 `net[1]` 准备参数的区间。第三行落在第二行里面，所以把三行相加会重复计时。这里测到的是 CPU 主线程经过的时间，可能包括等待。无法据此推算纯通信耗时或 GPU 性能。

**动手算一算。** 这次前向准备中，落在 `all_gather (1)` 标注以外的时间有多少？

<details>
<summary>查看计算</summary>

约 8.01 − 6.80 = 1.21 ms。想知道这段时间具体做了什么，可以展开同一线程的 `FSDP::all_gather_copy_out (1)` 等事件。只看这张图无法把剩余时间全部归给复制操作。

</details>

用[标准库绘图脚本](kineto.py)在本机重绘。样图来自 PyTorch 2.8.0 CPU 版，单次采样的时长会随运行条件变化。可把文件名换为 `rank1.json`，或将 `--step` 改为 1–5 中的其他值并换个输出文件名。脚本只保留预设标签、rank、采样步和相对时间，不写入机器路径或进程号。原始记录可能包含本地信息，请留在本机。

```bash
python3 gpu_labs/kineto.py "$RUN/cpu-traces/rank0.json" --step 4 --out "$RUN/step4.svg"
```

### 双卡实验怎样看通信

双卡实验用本地 Perfetto 或 Chrome Trace 阅读 `rank0.json` 与 `rank1.json`。沿 `forward_local`、`backward_local`、`sgd_step` 查看 CPU 调用栈和 GPU stream。先定位参数 all-gather，再找反向的 reduce-scatter。两条事件的时间跨度若重叠，不能把各自耗时直接相加。小模型通信可能占据大部分时间。再把每个块的 `reshard_after_forward` 改成 `False`，使用新输出目录，比较反向通信与峰值分配。保持根模块和批量不变。

可在无业务争用时配合 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 的 `all_reduce_perf -b 8M -e 128M -f 2 -g 2` 查看通信基线，在已配置 [DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/) 的主机观察设备功耗、显存和利用率。记录拓扑与采样周期。独立集合通信测试无法直接预测模型吞吐，秒级监控也看不到微秒级调度。

<a id="lab-3"></a>
## 3 · 本机 vLLM 开环压测和检索工具

[服务与客户端](serve.py)只连接本机回环地址。使用 `serve` 隔离环境和本地 7B 指令模型。终端 A 启动服务，等待引擎就绪。

```bash
python gpu_labs/serve.py server --model "$MODEL" --chunk --cache
```

四组实验都用 `--enforce-eager` 关闭 CUDA Graph，便于固定执行方式。逐词解码时，CPU 反复发射内核的开销可能更明显。若生产服务启用了 CUDA Graph，请按生产配置重新预热和计时，单独报告延迟。

终端 B 进入仓库，设置与 A 相同的 `RUN` 目录。客户端仅用标准库。下面的输出文件名只代表该组配置，改配置要换文件名。

```bash
python gpu_labs/serve.py bench --count 32 --qps 2 --shared > "$RUN/chunk-cache-shared.json"
python gpu_labs/serve.py agent
```

| 组别 | 服务端参数 | 每轮调度词元上限 | 客户端 |
| --- | --- | ---: | --- |
| A | 无 | 4096 | `--shared` |
| B | `--chunk` | 512 | `--shared` |
| C | `--chunk --cache` | 512 | `--shared` |
| D | `--chunk --cache` | 512 | 去掉 `--shared` |

每组前重启服务并保存启动参数与日志。固定客户端种子，交替发 2048 和 128 词元请求，要求各输出 32 个词元。共享组仅让长请求复用前 1536 个 ID。客户端按计划到达，最多 16 个并发工作线程。每个请求独立 HTTP 连接，`first_ms` 从提交到首个非空文本片段，包含本机 HTTP 开销，分块发送时可能晚于首词元。`lag_ms` 是计划时间到实际开始的滞后。若它持续升高，先查客户端是否排队。失败计入总用时与失败数，延迟分位数只用成功响应。默认 32 条用于跑通，小样本的 P95 不宜当稳定结论。

A 与 B 同时改变分块与调度预算，比较的是两套配置。B 与 C 固定分块后隔离缓存开关。C 与 D 观察相同缓存配置下前缀复用机会的影响。首个长请求没有命中，后续长请求也需等缓存块可用。不要将 1536/2048 当作测得的命中率。[vLLM 0.10.2 源码](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/engine/arg_utils.py#L1617-L1630)在 V1 的生成模型上强制开启分块，因此这里只用该版本的 V0 文本模型路径。请检查启动日志与实际后端，换版本时先重新验证开关。

`agent` 让模型从两个店名中选择工具参数，宿主只允许查本地字典，再将证据回填并检查时间和出处。非法参数、答错或引用错误都会返回失败。仅用合成的只读资料，不执行模型产生的命令。保留失败样本来区分路由与回答问题。

<a id="lab-4"></a>
## 4 · QLoRA 做 SFT，再用 GRPO 更新同一份适配器

使用 `hf` 环境和本地 1.5B 指令模型。[训练实现](align.py)把底座以 NF4 加载，矩阵乘使用 BF16，只训练 q_proj、v_proj 的秩 8 LoRA。这里 QLoRA 是参数存储与更新方式，SFT 与 GRPO 分别规定优化信号。加法样本按无序操作数对分组，同一道题交换顺序也不会跨切分。

```bash
python gpu_labs/align.py check --model "$MODEL" > "$RUN/base.json"
python gpu_labs/align.py sft --model "$MODEL" --steps 8 --lr 0.0001 --out "$RUN/sft"
python gpu_labs/align.py check --model "$MODEL" --adapter "$RUN/sft" > "$RUN/after-sft.json"
python gpu_labs/align.py grpo --model "$MODEL" --adapter "$RUN/sft" --steps 8 --out "$RUN/grpo"
python gpu_labs/align.py check --model "$MODEL" --adapter "$RUN/grpo" > "$RUN/after-grpo.json"
```

- SFT 使用模型自带的对话模板。脚本检查第一条样本的监督范围和首个答案词元，提示位置不计分。适配器与 `run.json` 在新的输出目录保存。
- GRPO 将 SFT 权重作为可训练的适配器重载。每设备批量 2，累积 2 次，一个生成批共 4 条，恰好容纳一题四答。奖励只接受去除首尾空白后完全匹配十进制标准答案的回答。这里取 `beta=0`，未加入 KL 约束，仅演示短程训练。
- 观察奖励标准差、梯度范数、`max_abs_delta` 与留出集完整命中数。四答全对或全错时，均值相减后没有可用方向。若经常出现，另建更合适难度的训练题并固定新的验证方案，不能靠多跑几步宣称有提升。检查截断和格式错误时保留原始回复。
- 保持原底座快照不变。适配器需要与原模型一起加载。不能把单独的适配器目录当成完整权重，也不能把留出集准确率当作通用数学能力。

<a id="lab-5"></a>
## 5 · 比较量化前后真实任务与生成速度

同一 `hf` 环境，固定**未量化**的本地基座快照。首次执行会下载 [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) 公开数据，运行前先确认许可、网络和磁盘。脚本按 [lm-eval 的任务定义](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.1/lm_eval/tasks/arc/arc_easy.yaml)做零样本、多选题似然评测，不套用对话模板。

```bash
python gpu_labs/compare.py run --model "$MODEL" --mode bf16 --limit 32 --out "$RUN/bf16.json"
python gpu_labs/compare.py run --model "$MODEL" --mode nf4 --limit 32 --out "$RUN/nf4.json"
python gpu_labs/compare.py diff "$RUN/bf16.json" "$RUN/nf4.json"
```

**更换分词器时**，先核对两份结果中的 `setup.pad_token_id`。脚本保留已有的填充符（包括 ID 0）。若缺少 PAD，就在评测与生成前统一借用 EOS。两者都缺失时会报告配置错误。

[评测实现](compare.py)使用未做长度归一化的 `acc`。前 32 题只用来检查代码。正式评测两边都传 `--limit 0` 才跑完整测试集，并使用新文件。题目、提示、目标哈希或环境设置不同会拒绝配对。报告量化后新答对与新答错各多少题，净变化使用百分点。若要检验统计不确定性，参考[配对检验](../examples/07_eval.py)。

生成速度是单独的一项测试。固定提示、批量 1、32 个新词元、贪心生成，预热 2 次，记录 5 次模型端预填充与生成总用时，前后同步，取中位数。加速比是 BF16 中位时间除以 NF4 中位时间。`peak_bytes` 是这一阶段 PyTorch 峰值分配，包含已驻留权重。量化可能节省显存却增加反量化开销。单请求速度、开环服务吞吐和 ARC 正确率应分别报告。

<a id="lab-6"></a>
## 6 · 同一份权重，从训练走到 vLLM

**要验证什么？** 从 [08.04 的训练脚本](../examples/08_train_step.py) 导出一个单层、单头、64 维的 Llama。让两个后端读取同一份 `model.safetensors`，和训练端重载后的贪心基线逐个词元对照。样本只有两条，适合检查权重和输入交接。它们不能衡量泛化，也不代表服务性能。

### 先用 CPU 跑通交接

按 [08.04 的训练环境](../docs/08-04-train-step.md) 安装 PyTorch CPU 版和 Transformers。先在训练环境运行下面两条命令。若已导出到同一目录，直接从第二条开始。脚本拒绝覆盖非空目录。

```bash
HF_HUB_OFFLINE=1 python3 examples/08_train_step.py --hf --export ../tiny-llama
python3 gpu_labs/verify_export.py --numpy ../tiny-llama
```

[verify_export.py](verify_export.py) 的 `numpy_generate` 用 safetensors 读权重。逐个送入嵌入，做 RMSNorm、Q/K 旋转、单头注意力、残差与门控前馈。每次只把新 K/V 追加到当前请求的列表。第一轮喂完整提示，下一轮只喂上一个生成词元。推理端没有优化器，也没有把答案作为输入。对照文件 `baseline.json` 中的答案只在完成生成后用于验收。

| 提示 ID | HF 贪心基线 | 独立 NumPy 前向 | 解释 |
| --- | --- | --- | --- |
| 0、1、2、4 | 5、7 | 5、7 | 始问甲答 → 一终 |
| 0、1、3、4 | 6、5、7 | 6、5、7 | 始问乙答 → 二一终 |

### 再让 vLLM 读同一份权重

在另一终端进入仓库。用新的 Linux 环境安装 [vLLM 0.36.0](requirements-v1.txt)，先核对 GPU、驱动、Python 版本和安装包要求。此环境和实验 3 的 0.10.2 V0 分开。

```bash
python3 -m venv ../atlas-v1
source ../atlas-v1/bin/activate
python -m pip install -r gpu_labs/requirements-v1.txt
python -m pip check
python gpu_labs/preflight.py v1
python gpu_labs/verify_export.py ../tiny-llama
```

模型只定义了 8 个 ID，没有通用分词器。读 `vllm_generate` 时留意四个选择。

1. `skip_tokenizer_init=True` 配合 `prompt_token_ids` 和 `detokenize=False`，不经过字符串编码。
2. `temperature=0` 和相同的最大新增长度，明确把 7 设为停止 ID，比较时保留它。
3. 单卡、单精度、`enforce_eager=True`，先简化执行路径。即使用微型模型，引擎仍要为运行时和 KV 池预留显存。
4. 先检查返回的提示 ID 与请求顺序，再核对每一条回答。只差最后一个 ID，检查停止符。首步就分叉，检查权重、模板、位置与计算精度。两条都一致也只能说明这两条提示的贪心输出一致。

本次实际运行了 CPU 训练、恢复、导出、HF 重载和 NumPy 逐词前向。vLLM 分支已按源码检查参数，未在 GPU 上运行。继续读 [V1 引擎入口](../docs/06-09-vllm-request.md)、[调度器](../docs/06-10-vllm-scheduler.md)和 [GPU Worker](../docs/06-11-vllm-worker.md)。想了解谁负责把新参数交给生成服务，转到 [TRL 与 vLLM 训练闭环](../docs/03-11-rollout.md)。

## 源码核对点

- [PyTorch FSDP2 2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py) 与 [Triton 3.4.0 计时工具](https://github.com/triton-lang/triton/blob/v3.4.0/python/triton/testing.py)。
- [TRL 的 PEFT 处理](https://github.com/huggingface/trl/blob/v0.23.1/trl/models/utils.py#L514-L564)、[SFT 掩码](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/sft_trainer.py#L243-L255)、[GRPO 批量约束](https://github.com/huggingface/trl/blob/v0.23.1/trl/trainer/grpo_config.py#L648-L685)。
- [vLLM 流式请求字段](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/entrypoints/openai/protocol.py#L964-L1012) 与 [lm-eval 逐题记录](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.1/lm_eval/evaluator.py#L634-L660)。
