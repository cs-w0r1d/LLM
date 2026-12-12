# 智能体：ReAct、函数调用与 MCP

让模型查找论文、核对实验数据再写出综述，需要一个能保存证据、执行工具并在失败后恢复的控制循环。

```mermaid
flowchart LR
  N0["分解目标"] --> N1["选择工具"] --> N2["校验参数"] --> N3["执行与观察"] --> N4["更新记忆"] --> N5["核验交付"]
  classDef first fill:#e1ecff,stroke:#3461cd,color:#163d88
  classDef last fill:#d9f6f1,stroke:#11887c,color:#075d56
  class N0 first
  class N5 last
```

## 从一次函数调用看 ReAct

设任务为“核对两篇论文在相同评测设置下的准确率差异，并给出表格位置”。先把验收条件写清楚，至少需要论文版本、数据集切分、推理预算、指标定义、原始数值和表格编号。若两篇使用的测试集版本不同，应明确说明无法直接比较。

ReAct 将推理与行动交替组织。模型根据已有证据选择下一步动作，执行器返回观察，模型再修订计划。例如，检索到两篇同名预印本后，先核对版本再读取表格。第一份表格没有列出推理预算时，改查实验附录。运行日志仅需保留任务状态、调用参数、结果引用和简短的决策依据。

### 工具签名怎样表达

函数调用让模型提交结构化请求。下面的 JSON Schema 只允许指定已登记论文的编号和表格序号。

```json
{
  "type": "object",
  "properties": {
    "paper_id": {"type": "string", "enum": ["paper_a", "paper_b"]},
    "table": {"type": "integer", "minimum": 1}
  },
  "required": ["paper_id", "table"],
  "additionalProperties": false
}
```

应用先检查参数，再验证用户是否有权读取该论文和表格是否存在。模型返回合法 JSON 只说明请求形状有效。执行器负责实际调用，并用调用 ID 将结果与请求配对。并行读取相互独立的两张表可以降低延迟，比较数字则必须等两侧证据都齐备。

## MCP 放在架构的哪一层

模型上下文协议（MCP）为宿主应用与外部服务约定了基于 JSON-RPC 的消息交互。宿主维护模型会话和用户权限，客户端与服务端协商协议版本及能力。服务端可暴露可调用的工具、可读取的资源和可选的提示模板。不同能力是否可用以协商结果为准。

| 层次 | 负责的问题 | 本例中的对象 |
| --- | --- | --- |
| 智能体控制器 | 何时行动、何时结束 | 两份证据齐备后验证差值 |
| 模型函数调用 | 用什么结构描述动作 | 读取 paper_a 的表 2 |
| MCP 客户端 | 怎样发现工具、发送调用 | `tools/list` 和 `tools/call` |
| 服务端与资源系统 | 如何取数、授权和报告错误 | 返回版本、页码、列名和原值 |

把服务端列出的工具转换成模型支持的签名时，需要保留参数约束和名称映射。工具描述和外部文档都可能带有无关指令，应作为数据解释。权限、资源范围和写入确认由宿主独立执行。

## 长任务需要可恢复的状态

```python
# 伪代码，每次执行后保存已核验的状态
state = load_checkpoint(task_id)
while state.has_budget() and not verified(state):
    action = propose(goal, state.summary(), enabled_tools)
    validate_schema_and_scope(action, user)
    result = run_with_deadline(action, state.remaining_time())
    state.record(action, result.status, result.source_ref, result.cost)
    state.merge_validated_fields(result)
    save_checkpoint(task_id, state)
return report(state.evidence, state.unresolved)
```

**工作记忆**只放当前步骤、最近观察与尚缺字段。**长期记忆**保存带来源、版本和有效期的可检索记录。**执行日志**保留工具输入摘要、状态、耗时和结果引用。压缩上下文时优先保留原始数字和引用，摘要用于导航。若新版本论文更新了结果，应保留版本差异，避免新旧值被无声合并。

对超时的只读请求设置有限重试和退避。对于有副作用的操作，在执行前持久化意图和幂等键，恢复时先查询原动作是否完成。结果未知时直接重做，可能产生重复订单或重复写入。总步数、时间和费用应各有上限，连续几轮没有新增证据时改换路径或结束并列清缺项。

## 用状态变化评估可靠性

假设每一步在此前均成功的条件下有 95% 的成功率，十步全通过的概率约为 $0.95^{10}\approx59.9\%$。记录最终成功、证据可追溯、无效调用、恢复成功和单次成本等指标。测试时刻意让某张表缺列、某次请求超时，或让两份资料使用不同的分母，检查智能体会不会仍然输出看似精确的差值。

## 延伸阅读

- [ReAct](https://arxiv.org/abs/2210.03629) 阅读交替行动与观察的任务轨迹，关注工具结果怎样改变下一步。
- [Toolformer](https://arxiv.org/abs/2302.04761) 查看训练数据中如何筛选真正有助于预测的工具调用。
- [Model Context Protocol Specification](https://modelcontextprotocol.io/specification/2025-06-18) 对照固定版本的初始化、工具、资源和提示规范。
- [MemGPT](https://arxiv.org/abs/2310.08560) 研究分层记忆与有限上下文之间的数据迁移。
- [τ-bench](https://arxiv.org/abs/2406.12045) 理解多轮工具使用中怎样核验最终数据库状态与多次运行可靠性。
