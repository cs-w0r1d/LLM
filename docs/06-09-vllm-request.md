# vLLM 源码一：从一条聊天请求追到第一段正文

客户端第 9 毫秒收到了事件，第 17 毫秒才看到“北”。要优化这 8 毫秒，应该先看推理引擎，还是先看客户端？

> **30 秒直觉**　舞台报幕和第一句台词是两件事。聊天服务也可能先发助手角色，过一会儿才发正文。
>
> **核心问题**　谁把聊天消息变成词元，谁安排计算，谁把生成的 ID 还原成流式文本？
>
> **先修**　[02.01 分词](02-01-tokenization.md) · [06.06 分页与队列](06-06-serving.md) · [06.08 服务指标](06-08-slo.md)

```mermaid
flowchart LR
  N0["接收消息"] --> N1["套模板并编码"] --> N2["按请求登记"] --> N3["引擎调度与执行"] --> N4["增量解码"] --> N5["流式发送"]
```

## 【核心直觉】先弄清手里拿的是哪种输入

训练时，训练器用已知答案算损失、反向传播并更新权重。服务时，vLLM 加载一份可供推理的权重，把许多请求的前向计算排在一起。做强化学习时，训练器也可以请 vLLM 批量生成候选回答，再把奖励和回答交给训练端。看日志时先分清是谁在改参数，谁在使用这些参数。

本篇和后两篇对照 **vLLM 0.36.0 的 V1 引擎**。源码行号来自 [PyPI 0.36.0 源码包](https://pypi.org/project/vllm/0.36.0/#files)，包内版本文件记录提交前缀 `770a0d5ea`。下面固定普通文本模型、单个候选、无工具、无投机。不同版本的文件路径会移动。

| 入口 | 调用者交给谁 | 谁负责对话模板 |
| --- | --- | --- |
| `LLM.generate` | 本地 Python 引擎，输入字符串或 `prompt_token_ids` | 已经是生成提示，调用者保证格式正确 |
| `LLM.chat` | 本地 Python 引擎，输入角色消息 | 按模型的聊天模板渲染 |
| `POST /v1/chat/completions` | 在线服务，输入 JSON 消息 | 服务端按请求和模型配置渲染 |
| `POST /v1/completions` | 在线服务，输入已有提示或词元 ID | 不自动把普通提示改写为对话 |

例如训练序列为“始 问 甲 答 一 终”，服务只给“始 问 甲 答”。末尾的“答”提示模型接下来轮到助手。若训练时用的模板没有“答”，或者推理时又加了一次“始”，即使肉眼看到的问题相同，预测所依据的前缀也已改变。对照[多轮对话打包](02-10-packing.md)逐项打印 ID 是最短的排查路径。

## 【源码机制】沿着在线调用栈读六处代码

设本机已有名为 `atlas` 的聊天服务。下面的请求只用标准 HTTP 接口，模型要有可用的聊天模板。命令中的 `-N` 让 curl 收到数据后及时显示。

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"atlas","messages":[{"role":"user","content":"只回答中国的首都叫什么。"}],"temperature":0,"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

每跳只追一个问题。表中的顺序是数据依赖，中间可以跨进程、异步交接。

| 在哪里下断点 | 到这里要找什么 |
| --- | --- |
| [api_router.py 的 create_chat_completion](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/openai/chat_completion/api_router.py#L40-L83) | 解析出的请求对象，处理器返回普通响应还是事件流 |
| [serving.py 的 _create_chat_completion](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/openai/chat_completion/serving.py#L305-L434) | `render_chat_request` 得到引擎输入，`to_sampling_params` 确定生成限制，再调 `engine_client.generate` |
| [AsyncLLM.add_request](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/async_llm.py#L528-L630) | 输入处理、内部请求 ID、输出队列登记和 `engine_core.add_request_async`。先登记收件处，才投递计算请求 |
| [EngineCore.add_request](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/core.py#L550-L590) | 请求交给调度器。等待队列里已有的其他请求会影响它的首轮计算时间 |
| [输出处理器](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/output_processor.py#L766-L900) 与 [异步生成循环](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/async_llm.py#L819-L857) | 按内部 ID 找状态，把词元增量转成请求输出，从相应队列取出结果。断开时还要走取消路径 |
| [聊天流封装](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/openai/chat_completion/serving.py#L474-L510) | 把对象序列化为一条条 `data:` 事件，最后写入 `[DONE]` |

建议只记录测试请求的 ID、输入长度、输出计数和单调时钟。服务端内部 ID 可能带后缀，多候选还会分成子请求。跨进程排查时先建立映射，避免拿两条请求的时间相减。

### 【源码机制】离线调用从哪里汇合

把模型路径替换为本地可信模型目录。以下调用直接喂原始提示，适合测试续写。希望使用聊天格式时改用 `llm.chat`，不要手工渲染后再套一次模板。

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(model="/path/to/local-model")
    params = SamplingParams(temperature=0, max_tokens=16)
    for result in llm.generate(["中国的首都是", "法国的首都是"], params):
        print(result.prompt_token_ids, result.outputs[0].token_ids, result.outputs[0].text)
```

从 [LLM.generate](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/llm.py#L466-L530) 跳到 [_run_completion](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/common/offline.py#L350-L373)，再看 [add_request 与 _run_engine](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/common/offline.py#L595-L664)。后者在还有未完成请求时反复调用 `llm_engine.step()`。[LLMEngine](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/llm_engine.py#L318-L387) 通过引擎客户端提交请求并取回结果。离线入口没有 HTTP 或 SSE，仍然需要同一类调度、KV 分配与采样工作。看到 `step` 时先看所属类，前端取一次输出与 GPU 做一次前向没有一一对应关系。

## 【核心直觉】读一段流，先画四个时间点

假设请求从客户端发出时记作 0。下面是有意构造的单候选聊天流，采用 vLLM 发送的单行 JSON 事件格式。

| 到达时间 | 收到的内容 | 能确定什么 |
| ---: | --- | --- |
| 9 ms | 助手角色，正文为空 | 第一条事件到了 |
| 12 ms | “北”的 UTF-8 字节只到一部分 | 还不能独立解析整行 |
| 17 ms | 第一行非空正文完整到达 | 用户看到了“北” |
| 25 ms | “京”和停止原因在同一批字节中到达 | 内容结束 |
| 27 ms | 用量报告 `completion_tokens=3` | 以服务端词元统计为准 |
| 28 ms | `[DONE]` | 流结束 |

![第 9 毫秒收到角色事件，第 17 毫秒才收到首段完整正文，流在第 28 毫秒结束](figures/vllm-stream.svg)

vLLM 0.36.0 在[拿到第一份生成结果](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/openai/chat_completion/serving.py#L580-L649)后才构造角色帧，因此不能把收到角色帧的时间当作入队时刻。

这里能测出首事件 9 ms、首段可见文本 17 ms、端到端 28 ms。用首事件代替首段文本会少报 8 ms。用两个汉字推断生成了两个 token 也不可靠，特殊词元可能不显示，连续若干词元也可能共同解出一段文字。单凭这份记录无法知道 GPU 在哪一毫秒产生第一个 token。

运行[聊天流回放](../examples/06_vllm_stream.py)。脚本会把相同字节流从每个可能的切口拆为两份，核对文本、停止原因和用量。再分别删掉尾标记、删掉用量、插入错误事件。第二条命令仅在本机已有服务时运行。

```bash
python3 examples/06_vllm_stream.py
python3 examples/06_vllm_stream.py --port 8000 --model atlas
```

## 【排障实战】HTTP 200，为什么仍会少算一次失败

响应头已发出后，流中仍能出现错误对象。这个实验要求 `n=1`、有普通正文、明确请求用量且收到结束标记。遇到工具调用、仅有推理字段或多候选时，应该按相应协议分别记录。实际服务中还应记录业务是否接受 `finish_reason="length"`，文本被截短的请求可能在传输上完整。

**迁移练习**　角色事件在 4 ms，推理字段在 7 ms，第一段普通正文在 24 ms，用户界面只展示普通正文。此时应该向产品报告哪个时间？

**答案**　报告首段可见文本 24 ms，并单列其他两项来定位延迟。若界面也展示推理字段，第一次可见内容则变为 7 ms。换展示规则时要重算，不能把它记成模型加速。

## 延伸阅读

- 继续走到 [V1 的每轮调度](06-10-vllm-scheduler.md)，再追 [GPU Worker 的槽位和采样行](06-11-vllm-worker.md)。
- [本库实验 3](../gpu_labs/README.md#lab-3) 使用 0.10.2 的 V0。压测走 completions 的 `choices[].text`，上面的聊天流读 `choices[].delta.content`，字段不同。
- [AIinfra 的服务对照](https://github.com/cs-w0r1d/AIinfra/blob/3fdf7eb37f909ed5f811e71cc8e0c7bc570afc12/docs/serving.md#L34-L81) 用 0.35.0。保持负载与计时起点一致，再比较服务设置。
