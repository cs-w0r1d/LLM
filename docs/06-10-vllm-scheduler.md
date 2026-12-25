# vLLM 源码二：调度器怎样让长提示和短回答搭同一班车

两个请求同一轮都进了 GPU，为什么只有一个拿到新词？把词元预算从 4 提到 6，为什么还得等同样多轮？

> **30 秒直觉**　一本书已经读到第 5 页，刚发下来的第 6 页还没读。另一本书只读了 1 页，还缺 3 页。这次最多读 4 页，正好可以一起处理。
>
> **核心问题**　怎样从请求已知的词元数、已经安排计算的词元数和剩余 KV 页，推回这一轮的批次？
>
> **先修**　[06.06 分页缓存](06-06-serving.md) · [06.09 从请求到流式响应](06-09-vllm-request.md)

```mermaid
flowchart LR
  N0["核对已知和已算长度"] --> N1["分配本轮词元额度"] --> N2["检查可用 KV 页"] --> N3["生成调度计划"] --> N4["接收采样结果"] --> N5["释放或继续"]
```

## 【核心直觉】从刚生成但还没读过的词开始

设提示有 5 个词元。模型算完这 5 个位置的前向，用最后一行分数选出第 6 个词元。此时已知序列长 6，KV 中只有前 5 个位置。下一次前向要把刚选出的第 6 个词元作为输入，才能选出第 7 个。**决定它是什么和计算它的 KV 是前后两件事。**

在 vLLM 0.36.0 V1 的 [Request](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/request.py) 和 [Scheduler.schedule 的开头](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L802-L836)，先认三个计数。

| 名字 | 本篇同步算例中的意思 | 第一个新词刚采样完 |
| --- | --- | ---: |
| `num_prompt_tokens` | 提示的长度 | 5 |
| `num_tokens` | 提示加已经确认的输出 | 6 |
| `num_computed_tokens` | 这一轮结算后已有计算结果的前缀长度 | 5 |

先只看没有在途计算、没有投机的轮次边界。已知长度减去已算长度，就是还要送进模型的词元数。预填充刚开始可能差几千，正常逐词解码往往只差 1。调度器能把两类工作放在一张表里。

## 【核心直觉】在纸上跑四轮

教学设置为每轮最多处理 4 个输入词元，同时最多两条活跃请求，页长 2，可用 7 页。先服务正在运行的请求，再按到达顺序接单。假设没有提前结束、没有其他长度限制，各请求的活跃页互不共享。A 匹配的热前缀已经在池中，计入占用。

| 请求 | 到达轮 | 提示长度 | 可复用的提示长度 | 最多生成 |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | 5 | 2 | 3 |
| B | 1 | 4 | 0 | 2 |
| C | 2 | 2 | 0 | 1 |

![四轮调度。第一轮 A 算 3 个位置，B 算 1 个。第二轮 A 算 1 个位置，B 算 3 个。第三轮各算 1 个，完成后释放。第四轮 C 才能进入。](figures/vllm-schedule.svg)

- **第 1 轮**　A 还缺 $5-2=3$ 个输入，算完便产生 A1。B 只分到 1 个位置，离读完提示还差 3 个。两条请求分别占 3 页和 1 页。
- **第 2 轮**　A 读入 A1，B 读完另外 3 个位置，分别产生 A2、B1。此时 C 已经到达，但两条活跃名额都有人。
- **第 3 轮**　A、B 各消耗 1 个输入位置，分别产生 A3、B2。分配时两者还没完成，剩余 2 个词元额度也不能让 C 入场。此时 KV 长度为 7、5，向上取整共需 $4+3=7$ 页。结果交回后才释放。
- **第 4 轮**　C 一次读完提示并生成 C1。整个例子用了 12 个输入位置，输出 6 个词元。也可独立验算，新算提示共 $3+4+2=9$ 个，读回上轮输出共 $2+1+0=3$ 个。

<!-- explore schedule -->

## 【源码机制】从主循环走到一次分配

先读 [EngineCore.step](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/core.py#L699-L729)。下列是压缩后的阅读顺序，省略了计时、异常处理和文法约束的准备。

```python
plan = scheduler.schedule(...)
future = model_executor.execute_model(plan, non_block=True)
output = wait_for_output(future)
if output is None:
    output = model_executor.sample_tokens(grammar_output)
process_aborts_queue()
scheduler.update_from_output(plan, output)
```

`execute_model` 可以只留下等待采样的中间状态。这里的 `None` 不能直接统计为一次生成失败。启用批次队列后，[入口会选择 step_with_batch_queue](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/core.py#L266-L277)，提交与回收可以重叠。下面沿同一请求 ID 跟踪，别只按日志打印顺序配对。

| 看哪个位置 | 带着哪一个数读 |
| --- | --- |
| [运行中请求的差额](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L907-L925) | A 在第 2 轮差 1。实际表达式还考虑草稿、输出占位、分块阈值、输入预算与模型长度 |
| [KVCacheManager.get_computed_blocks](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_manager.py#L317-L378) | 首次接入 A，查到可复用的完整前缀。只在连续匹配的范围内跳过计算 |
| [等待请求的预算](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L1470-L1545) 与 [预留槽位](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L1627-L1664) | 第 1 轮留给 B 的是 1 个位置。算力额度足够，还要能分到页 |
| [SchedulerOutput](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/output.py#L260-L297) | 第 2 轮的 `num_scheduled_tokens` 是 `{"A": 1, "B": 3}`，总量是 4。新请求与已缓存请求的元数据分开传 |
| [更新已安排的长度](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L2096-L2120) | 调度计划保留原起点，随后在调度器这侧推进 `num_computed_tokens`，同时增加 `num_in_flight_tokens` |
| [结果回写](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L2790-L2818) 与 [停止判断](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/utils.py#L98-L123) | 追加确认的 ID，检查 EOS、指定停止词元和长度上限。结束后回收请求资源 |

这也解释了一个读日志的陷阱。若断点下在提交之后，A 的已算计数可能已从 5 变成 6，设备仍在工作。此时不能据此宣布第 6 个 KV 已经写完。异步调度、投机拒绝和延迟释放都会影响观测口径。

### 【数学推导】相同的 8 个词元为什么只复用 4 个

先限定本地全注意力、页长 $P$、只命中完整页，且没有额外缓存限制。令新提示长 $T>0$，已连续匹配 $M$ 个词元。普通 KV 里没有最终的下一词分数，至少要重新算末位置。按 [Request 的命中上界](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/request.py#L360-L368) 可得

$$
H=P\left\lfloor\frac{\min(M,T-1)}{P}\right\rfloor.
$$

取 $P=4$，若 $T=M=8$，上界是 7，完整页只覆盖 4 个。再追加一个词元，$T=9,M=8$，就能复用 8 个。计算量从 4 变为 1。这里假定旧页还在，也没有因模板、模型版本或其他隔离条件导致失配。

## 【排障实战】预算还有余量，为什么分不了一页

运行[逐轮调度实验](../examples/06_vllm_scheduler.py)。脚本把分配和消费结果拆成两个循环，避免将本轮尚未完成的请求提前释放。

```bash
python3 examples/06_vllm_scheduler.py
```

先把页池从 7 页改成 6 页。第 3 轮为 A 扩容后 6 页全满，B 虽然只想再算一个词元，却必须另开一页。实验在第一次失败处停下并核对现场。真实引擎在[运行中分配失败分支](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py#L975-L1079)可能抢占请求，随后重新排队和计算。重复计算上涨时，要把抢占次数、缓存使用率和请求长度一起看。

生产调度还有准入检查。0.36.0 的 [scheduler_reserve_full_isl 默认开启](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/scheduler.py#L232-L242)，会预先判断完整输入能否放下，实际分配仍按当前分块进行。上面的 7 页指扣除保留块后可用的页数，示例中两条提示都能通过准入检查。脚本只在已准入的前提下核算页数。

再把预算从 4 改成 6。两者都用 4 轮，因为 B 首轮最多拿到 3 个位置，仍得等第 2 轮才生成 B1。预算到 7 时 B 首轮即可生成，第二轮结束后能腾出名额，C 在第 3 轮完成。轮数下降不直接给出毫秒加速比，每轮的工作量和访存不同。

**迁移练习**　保持预算为 4，单独把并发名额调到 3 会怎样？

**推演**　第 3 轮有两个空闲词元额度，C 可以算完提示，但 A 与 B 的 7 页已经用满。要让三者同时成功驻留，还需多出一页，或改变调度策略。这是三个独立的上限。

## 延伸阅读

- [GPU Worker 怎样解释第 2 轮的四个位置](06-11-vllm-worker.md) 给出从逻辑位置到物理槽的逐项核对。
- [AIinfra 的请求轨迹导读](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/trace.md#L29-L38) 对照连续命中、页长与重计算。
