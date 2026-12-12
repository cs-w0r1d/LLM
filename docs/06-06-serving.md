# vLLM 与 PagedAttention：管理 KV 缓存和请求队列

推理服务的调度器要同时守住三份预算，分别是本轮能算多少 token、显存能装多少历史、已开始回答的用户还能等多久。

```mermaid
flowchart LR
  N0["请求入队"] --> N1["探测前缀缓存"] --> N2["预留物理块"] --> N3["混合调度"] --> N4["采样与释放"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N4 last
```

## 预填充和解码争用的资源

预填充（prefill）并行处理一段提示词，生成每层的键值并给出首个生成位置的 logits。随后的解码（decode）通常每条序列每轮处理一个新 token，用它的查询读取历史 KV。长提示常能形成较大的矩阵乘法，单条解码反复读取权重和缓存，更容易受带宽限制。

对不压缩、未跨设备切分的缓存，每个 token 需要 $2L H_{kv}d_h b$ 字节，分别来自 K、V 两份张量，层数、KV 头数、每头维度和单元素字节数。若 $L=32,H_{kv}=8,d_h=128,b=2$，每个 token 恰好占 128 KiB。8192 个 token 就是 1 GiB，32 条这样的序列需要 32 GiB，尚未算模型权重和临时工作区。

## 分页把地址连续的要求移交给内核

为每条序列维护逻辑块到物理块的表。若块长为 16，第 37 号位置（从 0 开始）在第 2 个逻辑块、块内偏移 5。内核通过块表定位物理地址，分配器只在跨块时取新页。这样无需为每条请求预留其最大生成长度，但最后一块仍有内部碎片。

三个长度分别为 17、31、33 的请求一共 81 个 token，要用 $2+2+3=7$ 块，分配 112 个位置，尾部浪费 31 个。更小的页能减少尾部浪费，也会增加块表访问和调度开销。共享相同完整前缀页时可以维护引用计数，修改共享尾块前应先写时复制。判断可共享性时还要区分模型版本、适配器、位置配置和租户隔离要求。

## 为何按轮调度

静态批处理等最慢样本结束再补新任务。连续批处理让已结束的请求立即腾出位置。若一次插入数万 token 的预填充，其他请求可能很久收不到下一个字。分块预填充可以限制每轮前缀计算量，以下为一种偏向解码的调度伪代码。

```python
while queued or running:
    plan = reserve_decode_slots(running, token_budget, free_pages)
    for req in waiting_by_age():
        size = min(req.remaining_prompt, plan.remaining, chunk_limit)
        if size > 0 and can_reserve_pages(req, size):
            plan.add_prefill(req, size)
    if plan.empty():
        resolve_memory_pressure_or_reject()
        continue
    update_and_free_finished(execute(plan))
```

只优先解码可能导致新请求饥饿，需给等待过久的预填充留配额。对预计无法在可用容量中完成的请求应设明确上限，避免反复抢占与重算。部署预填充和解码分离时，还应比较跨设备传输 KV 的时间与节省的排队时间。

## 动手算容量

运行 [分页与写时复制实验](../examples/06_pages.py)，跟踪长短请求分配、复制与释放之后的引用计数。将页长从 16 换成 8，先预测总碎片再观测实验结果。实际部署还要记录缓存命中率、抢占次数和逐 token 延迟的高分位，才能判断变化是否值得。

## 缓存命中与首词时间

命中很长的共享前缀可以省去重复的前向计算，却仍需为新查询读取这段历史。若多个请求只共享短系统提示，按请求统计的命中率可能很高，实际节省的计算却很少。可同时统计复用位置数占全部提示位置数的比例，按提示长度分桶比较首词时间，避免把短请求变多误认为缓存优化。

## 延伸阅读

- [PagedAttention 与 vLLM](https://arxiv.org/abs/2309.06180) 细读逻辑块、物理块和共享采样分支。
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) 比较预填充分块对停顿和吞吐的影响。
- [DistServe](https://arxiv.org/abs/2401.09670) 估算分离部署的通信与服务目标。
- [FlashInfer](https://arxiv.org/abs/2501.01005) 观察缓存布局如何影响注意力内核的负载均衡。
