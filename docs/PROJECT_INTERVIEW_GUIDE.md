# ShopGraph × ShoppingBench 项目面试说明

> 本文用于解释项目目标、设计选择、实现状态和实验路线。面试时应明确区分“已经实现并验证”与“下一阶段计划”，不要把尚未完成的 SFT/GRPO 描述为已有结果。

## 1. 一句话介绍

ShopGraph 是一个基于 LangGraph 的约束感知购物 Agent：LangChain 提供模型、消息和工具抽象，LangGraph 负责编排显式状态机，ShoppingBench 提供 274 万级商品检索环境，确定性 Verifier 在最终推荐前检查数量、证据、店铺、服务、预算和优惠券约束。

项目同时实现了 LangChain `create_agent` ReAct 基线，使 ShopGraph 与通用 ReAct 在同一模型、工具和任务上进行配对比较。后续训练路线是使用学校 API 采集教师轨迹，完成 Action-only LoRA SFT，再将 ShoppingBench Reward 接入在线 GRPO。

## 2. 当前完成度

### 已实现并验证

- ShoppingBench 官方仓库、商品数据、OpenJDK 21、Pyserini 与 Lucene 索引；
- 2,746,368 条商品文档索引，构建过程 0 error、0 skipped；
- `find_product` 和 `view_product_information` 真实 HTTP 服务；
- 学校 OpenAI-compatible API：`SJTU_API_KEY` + `https://models.sjtu.edu.cn/api/v1`；
- LangGraph ShopGraph Agent；
- LangChain `create_agent` ReAct 对照组；
- Constraint Ledger、候选池、Tool Use 轨迹和确定性 Verifier；
- 单任务运行、JSONL 批量运行、断点续跑、官方 rollout 导出和对比报告；
- 真实 Qwen → LangGraph → ShoppingBench 端到端运行；
- 17 个单元测试和 Ruff 静态检查。

### 尚未完成

- 大规模教师轨迹采集；
- 严格的训练/验证/测试集 manifest 与程序级防泄漏；
- Action-only SFT 数据转换和 LoRA 训练入口；
- ShoppingBench 训练 Reward；
- veRL/TRL 在线 GRPO；
- Base / SFT / SFT+GRPO 的正式量化结果。

准确的阶段定位是：**真实环境与 Agent 基线已跑通，后训练闭环尚未落地。**

## 3. 为什么选择 LangGraph，而不是只用 ReAct

普通 ReAct 让模型根据历史消息自主决定“继续调用工具还是结束”。实现简单，但购物任务存在一些不适合完全交给概率模型的硬规则：

- 用户要求一个商品时不能推荐两个；
- 推荐的商品必须确实出现在搜索结果中；
- 推荐前必须查看详情；
- Shop 任务可能要求商品来自同一家店；
- 商品必须满足 free shipping、COD 等服务要求；
- 优惠券门槛和折后预算必须精确计算。

ShopGraph 将这些规则从 Prompt 中移入显式状态和确定性代码：

```text
用户 Query
   ↓
Intent extraction / Constraint Ledger
   ↓
LLM Agent
   ↓
ShoppingBench Tool
   ↓
Observation → Candidate Pool
   ↓
LLM 提议 recommend_product
   ↓
Deterministic Verifier
   ├── 通过 → Success
   └── 拒绝 → 把错误作为 ToolMessage 返回 LLM，继续规划
```

这里不是 LangChain 和 LangGraph 二选一：

- LangChain 是组件层：`ChatOpenAI`、Message、StructuredTool、`create_agent`；
- LangGraph 是编排层：State、Node、Edge、Loop、Conditional Routing；
- ReAct 与 ShopGraph 是两个实验组，而不是两个无关项目。

核心实现：

- `src/shopgraph/graph.py`：ShopGraph 状态机；
- `src/shopgraph/baseline.py`：ReAct 对照组；
- `src/shopgraph/domain.py`：State、Intent、Candidate 等领域对象。

## 4. 系统架构与数据流

```text
                     ┌────────────────────────────┐
                     │ SJTU OpenAI-compatible API │
                     │ qwen / deepseek-chat       │
                     └──────────────┬─────────────┘
                                    │ tool calling
Query ─→ Intent ─→ LangGraph Agent ─┼─→ ShoppingBenchClient
                  │                 │        │
                  │                 │        ├─ find_product
                  │                 │        └─ view_product_information
                  │                 │
                  │                 └─→ recommend / terminate
                  │                            │
                  └──── Candidate Pool ←───────┘
                               │
                               ▼
                    Deterministic Verifier
                               │
                    trace / official rollout
                               │
                       evaluator / report
```

主要边界：

1. 模型负责语义理解、搜索词生成和候选决策；
2. ShoppingBench 负责真实商品检索和详情数据；
3. LangGraph 负责流程和状态；
4. Verifier 负责可确定计算的硬规则；
5. ShoppingBench 官方 evaluator 负责最终 benchmark 语义正确性。

## 5. Tool Use 设计

### 5.1 工具集合

工具定义位于 `src/shopgraph/tools.py`，主要包括：

- `find_product`：按关键词、页码、店铺、价格、排序和服务筛选商品；
- `view_product_information`：读取商品描述、属性和 SKU；
- `recommend_product`：模型提出最终商品 ID；
- `terminate`：模型认为无法继续时显式结束；
- Web 类任务所需的外部搜索工具。

工具没有直接把“模型推荐”当成最终答案。`recommend_product` 是一个**提议动作**，必须经过 Verifier。

### 5.2 为什么限制每轮一个工具调用

模型通过 `bind_tools(..., parallel_tool_calls=False)` 每轮只产生一个 Tool Call，系统 Prompt 也明确要求一次一个动作。

原因是：

- 购物动作具有顺序依赖，详情查询依赖搜索产生的商品 ID；
- 更容易将 Tool Call 与 Observation 一一对应；
- 方便记录轨迹和计算 step-level reward；
- 避免并行调用导致候选池更新顺序不确定；
- 后续 Action-only SFT 的监督边界更清晰。

### 5.3 HTTP 客户端

`src/shopgraph/client.py` 负责与 ShoppingBench 的 HTTP 契约对接：

- 验证空查询、页码和商品 ID；
- 将响应统一解析为 `list[dict]`；
- 把 HTTP/JSON 错误转换为 `ShoppingBenchError`；
- 使用 `trust_env=False`，防止系统代理把 localhost 请求转发后产生 502。

这一点来自真实调试：模型 API 调用成功后，首次工具调用被环境代理截获。修复客户端后，学校 Qwen 完成了真实端到端运行。

## 6. Agent Loop

核心循环位于 `src/shopgraph/graph.py`。

### 6.1 State

每条任务维护：

- `messages`：模型、用户和工具消息；
- `query`、`task_type`；
- `intent`：结构化约束账本；
- `candidates`：已经搜索到的商品池；
- `actions`：工具名、参数和结果；
- `step_count`、`repeat_count`；
- `selected_product_ids`；
- `verification`、`status`、`final_answer`。

### 6.2 Node

1. `parse_intent`：提取显式约束；
2. `agent`：把 Constraint Ledger 注入 SystemMessage，请模型决策；
3. `tools`：LangGraph `ToolNode` 执行工具；
4. `observe`：解析工具输出并更新 Candidate Pool；
5. `validate`：校验推荐商品；
6. `finish`：处理文本回答、主动终止和步数耗尽。

### 6.3 Conditional Edge

模型输出后按动作路由：

```text
无 Tool Call          → finish
recommend_product    → validate
terminate            → finish
其他合法 Tool Call    → tools → observe → agent
Verifier 拒绝        → agent
Verifier 通过        → END
```

`max_steps` 和 LangGraph `recursion_limit` 提供双重循环上限。

### 6.4 Observation 与 Candidate Pool

`observe` 不只是把结果放回上下文，还将结果投影成结构化 Candidate：

- 搜索结果写入 `product_id`、`shop_id`、`title`、`price`、`service`；
- 详情结果将 `inspected=True`，并保存 attributes、description、SKU；
- 工具名和参数哈希后用于重复动作检测；
- 每次工具调用保存到 `actions`，供报告、SFT 和失败分析使用。

## 7. Constraint Ledger 与 Intent Extraction

实现位于 `src/shopgraph/intent.py` 和 `src/shopgraph/domain.py`。

`IntentSpec` 保存：

- 任务类型：Product / Shop / Voucher / Web；
- 需要的商品数量；
- 是否必须同店；
- 预算；
- 必须具备的服务；
- 用户文本需求；
- 优惠券类型、门槛、折扣和封顶。

提取采用两级策略：

1. 优先调用模型的 structured output；
2. 模型不支持或解析失败时，使用保守规则回退。

回退规则只提取可明确识别的数字约束，不尝试自行判断复杂商品语义。这是为了避免在 Agent 和官方 evaluator 之间维护两套互相漂移的语义规则。

## 8. Deterministic Verifier

实现位于 `src/shopgraph/verifier.py`。

当前检查：

1. 推荐数量是否符合 `requested_count`；
2. 是否存在重复商品 ID；
3. 商品是否真实出现在搜索结果中；
4. 是否查看过每个商品的详情；
5. Shop 任务是否同店；
6. 是否满足 required services；
7. 总价和折后价是否超过预算；
8. Shop voucher 是否满足同店和门槛。

Verifier 失败时不会直接结束任务，而是生成一个带错误原因的 `ToolMessage` 返回模型。例如真实运行中：

```text
模型第一次推荐两个商品
→ Verifier: expected 1 product, received 2
→ 模型收到反馈
→ 改为推荐一个商品
→ Verifier 通过
```

当前限制：Verifier 只保证结构和硬约束合法，不保证官方 gold product ID 命中。因此内部应区分：

- Agent 是否完成；
- Verifier 是否通过；
- 官方 evaluator 是否成功。

## 9. ReAct 对照组

实现位于 `src/shopgraph/baseline.py`。

ReAct 使用 LangChain `create_agent`，与 ShopGraph 共用：

- 同一个学校模型；
- 同一组 ShoppingBench 工具；
- 同一批任务；
- 相同的最大步数概念。

主要差异：

| ReAct | ShopGraph |
|---|---|
| 对话历史隐式保存约束 | 显式 Constraint Ledger |
| 模型自行决定终止 | 条件边控制终止 |
| 没有外部 Verifier | 推荐必须经过 Verifier |
| 通用 Agent 基线 | 项目的主要方法 |

对照实验要回答：

- 显式状态机是否提高成功率；
- Verifier 是否减少约束违规；
- 是否减少重复搜索和无效调用；
- 额外模型调用、token、延迟成本是多少。

## 10. ShoppingBench 环境

官方环境位于 `/mnt/pool/wbr/code/ShoppingBench`，项目通过 HTTP 与其解耦。

已完成：

- Git LFS 商品压缩数据下载和 SHA-256 校验；
- 解压约 5.1GB 商品数据；
- 隔离 Python 3.11 和 OpenJDK 21；
- CPU-only PyTorch/Pyserini 运行环境；
- Lucene 索引；
- 端口 `127.0.0.1:5631` 搜索服务。

环境检查位于 `src/shopgraph/doctor.py`，不会打印密钥值，检查：

- 模型 API key 是否为真实配置而非 `replace-me`；
- 模型 Base URL；
- ShoppingBench HTTP 服务；
- Java；
- 商品数据；
- Lucene 索引；
- Web 任务所需 Serper key。

## 11. 学校模型 API

模型构建位于 `src/shopgraph/cli.py` 的 `_model`：

```text
SJTU_API_KEY
https://models.sjtu.edu.cn/api/v1
model=qwen
```

因为学校服务兼容 OpenAI Chat Completions 与 Tool Calling，所以通过 LangChain `ChatOpenAI` 接入，不需要为学校 API 重写一套 Agent。

设计上把两个 Base URL 分开：

- `--model-base-url`：学校模型服务；
- `--base-url`：ShoppingBench 搜索服务。

这样避免把模型 API 和购物环境 API 混为一谈。

## 12. 轨迹与产物

实现位于 `src/shopgraph/artifacts.py`。

### Trace

保存内容包括：

- Query 和任务类型；
- Intent；
- 最终状态和商品 ID；
- Verifier 结果；
- step/repeat 数；
- 完整 Tool Action；
- Message 历史；
- 最终答案。

### Official rollout

将结果转换为 ShoppingBench 官方 evaluator 可消费的 recommendation/termination 结构。

需要注意：当前 official rollout 是评分适配产物，不应直接作为 SFT 数据。后续 SFT 必须从原始真实轨迹构造，不能使用重新拼装的 `<think>` 或伪动作。

## 13. 批量评测与报告

入口位于 `src/shopgraph/cli.py`：

- `shopgraph run`：运行一条任务；
- `shopgraph benchmark`：运行 JSONL 数据集；
- `shopgraph official-eval`：调用官方 evaluator；
- `shopgraph report`：比较多个 Agent run；
- `shopgraph doctor`：环境预检。

`src/shopgraph/report.py` 当前统计：

- 选择率；
- Verifier 通过率；
- 平均步骤数；
- 平均工具数；
- 重复率；
- no search / no inspection / no recommendation；
- verifier rejected / tool error。

正式实验还应补充稳定 task ID、官方 reward、模型调用数、token、延迟以及 ReAct/ShopGraph 的 paired win-tie-loss。

## 14. 数据集构建：现在有什么，后面怎么做

### 当前实现

项目能够读取 ShoppingBench JSONL，使用 `query` 运行 Agent，并保存轨迹与官方 rollout。官方 test 文件只用于评测，不传递 reward/gold 字段给 Agent。

目前已经实现教师轨迹过滤、测试集 overlap guard、accepted/rejected 拆分、文件哈希和
Action-only SFT 数据构建。5 条端到端 smoke 轨迹中有 2 条通过过滤；这只能证明管线可运行，
不能作为模型效果结论。

### 计划中的教师数据管线

```text
独立合成任务池
   ↓
学校 Teacher API 多轮 Tool Rollout
   ↓
保存 raw.jsonl
   ↓
ShoppingBench evaluator + 结构检查
   ├── accepted.jsonl
   └── rejected.jsonl + reasons
   ↓
按 task_id 去重和零泄漏检查
   ↓
train.jsonl / validation.jsonl / metadata.json
   ↓
Action-only tokenization
```

严格接受条件建议包括：

- 无 API、工具和环境错误；
- 正常终止；
- 至少进行搜索和详情查看；
- 没有非法或并行 Tool Call；
- Verifier 通过；
- 精确 gold match（用于当前教师轨迹的保守过滤）；
- task ID 不属于最终测试集；
- 同一 task ID 不同时出现在训练和验证集。

### Action-only SFT

SFT 的输入仍然保留完整上下文：用户需求、模型 Tool Call 和环境 Observation；但 Loss 只计算 Assistant 动作 token：

```text
User instruction       labels = -100
Tool observation       labels = -100
Assistant tool call    labels = token_id
Assistant final action labels = token_id
```

这样模型学习如何规划和调用工具，而不是背诵商品数据库返回内容。

## 15. SFT 与 GRPO 的职责

### SFT

目标是先让本地小模型学会：

- 生成合法 Tool Call；
- 先搜索再查看详情；
- 从 Observation 提取候选；
- 根据 Verifier 反馈纠错；
- 在正确时机推荐和终止。

### GRPO

目标不是重新教会工具格式，而是在 SFT 已经能够稳定交互后优化策略：

- 哪种搜索词更有效；
- 查看哪些候选；
- 如何减少循环；
- 如何更准确选择满足要求的商品；
- 如何在成功与步骤成本之间权衡。

初始 Reward 设计可以拆成：

```text
R = official_task_reward
  + structural_constraint_reward
  + valid_tool_call_reward
  + evidence_inspection_reward
  - invalid_action_penalty
  - repeated_action_penalty
  - excess_step_penalty
```

其中官方任务 Reward 与结构奖励必须分别记录，不能只报告一个混合总分。

## 16. 一次真实实验说明了什么

测试 Query：寻找 B20 cast bronze、crash cymbal、hybrid ghost 商品。

执行路径：

```text
Qwen
→ find_product
→ view_product_information
→ recommend_product(两个商品)
→ Verifier 拒绝：任务要求一个
→ recommend_product(一个商品)
→ Graph 正常结束
```

成功部分：

- 学校 API Tool Calling 正常；
- LangGraph Agent Loop 正常；
- ShoppingBench 检索和详情正常；
- Verifier 能反馈并促使模型纠错；
- 最终链路正常结束。

不足部分：

- Agent 推荐 `684368150`；
- 官方标注为 `591486855`；
- 推荐商品在属性和 SKU 上有合理匹配，但没有命中官方唯一商品 ID。

因此该任务是“系统完成、Verifier 通过、官方精确命中失败”。这个案例说明结构合法性与语义正确性必须分开评估，也说明后续 Reward 和候选排序是项目的核心研究问题。

## 17. 测试策略

测试位于 `tests/`，覆盖：

- ShoppingBench HTTP 请求与参数；
- Intent 回退解析；
- Verifier 数量、同店、服务、预算和优惠券；
- LangGraph 搜索—查看—推荐流程；
- ReAct 结果归一化；
- Trace 与官方 rollout 格式；
- 官方 evaluator 命令和指标解析；
- 报告生成；
- doctor 的 Java、数据和凭据检查。

当前测试偏向 Agent 原型。进入训练阶段后还需要增加数据重叠、轨迹过滤、token mask、Reward、GRPO adapter 和断点恢复测试。

## 18. 面试常见问题

### Q1：为什么不用一个 Prompt 让模型自己检查约束？

LLM 对语义判断有优势，但不适合稳定执行数量、金额、同店和优惠券计算。把硬规则写入 Verifier，可以降低随机性、提供明确错误反馈，并使失败可解释。模型负责“理解和搜索”，代码负责“确定性约束”。

### Q2：LangGraph 带来了什么，不只是画流程图吗？

它将 Agent 的状态、路由、循环和终止条件变成程序对象。推荐动作必须经过 `validate` Node；失败通过 Edge 返回 Agent；最大步数和最终状态由 Graph 控制。这些控制在普通 ReAct 的消息循环中主要依赖 Prompt。

### Q3：为什么还需要 ReAct？

ReAct 是对照组。只有在同模型、同工具、同任务下比较，才能判断显式状态和 Verifier 是否真正带来提升，而不是模型或数据变化造成的。

### Q4：Verifier 通过为什么官方评测仍失败？

Verifier 当前检查结构性硬约束，不承担完整语义 Reward。真实案例中推荐商品具有相关 SKU，但不是官方唯一 gold ID。因此项目必须分别报告 Verifier pass 和 official success。

### Q5：如何避免 SFT 数据泄漏？

后续会固定 test manifest，按 task ID 和内容哈希检查重叠。教师采集只使用独立合成任务；训练/验证按 task ID 划分；训练入口在发现测试 ID 时直接拒绝运行。

### Q6：为什么先 SFT 再 GRPO？

GRPO 适合优化已有策略。如果 Base Model 连合法工具格式、终止和环境交互都不稳定，大量 rollout 会是无效样本。SFT 先学习基本行为，GRPO 再优化搜索、选择与效率。

### Q7：为什么用学校 API？

学校服务兼容 OpenAI Tool Calling，可作为教师和在线强基线；学生模型仍计划使用本地 Qwen LoRA。API Teacher 与本地 Student 分离，使轨迹采集和训练成本可控。

### Q8：这个项目相对 shopping-grpo-longhorizon 的差异是什么？

参考项目已经完成 ShopSimulator 上的 SFT/GRPO 闭环；本项目强调 ShoppingBench 四类任务、LangGraph 显式状态机、Constraint Ledger 和 ReAct 对照。目前 Agent、教师数据过滤和 Action-only LoRA 入口已完成，并在 RTX 3090 上完成 1-step 反向传播 smoke test；规模训练与 GRPO 尚未完成。可以复用参考项目的数据治理和训练工程方法，但 Reward 和终止语义必须按 ShoppingBench 重写。

## 19. 简历表述

当前可以准确写：

> 基于 LangChain 构建模型与 Tool 层，使用 LangGraph 编排带 Constraint Ledger、Candidate Pool 和 Deterministic Verifier 的购物 Agent；接入 ShoppingBench 274 万商品 Lucene 环境及学校 OpenAI-compatible Qwen API，实现搜索、详情核验、约束反馈与推荐闭环，并构建 LangChain ReAct 配对基线、官方评测适配和失败分析报告。

完成训练后才能增加：

> 构建无测试集泄漏的教师轨迹过滤与 Action-only LoRA SFT 管线，并将 ShoppingBench Reward 接入在线 GRPO，对 Base、ReAct、ShopGraph、SFT 与 SFT+GRPO 进行固定测试集消融。

在没有正式结果前，不应写“GRPO 提升了成功率 X%”。

## 20. 核心代码索引

| 模块 | 文件 | 面试重点 |
|---|---|---|
| LangGraph Agent Loop | `src/shopgraph/graph.py` | State、Node、Conditional Edge、Verifier feedback |
| ReAct baseline | `src/shopgraph/baseline.py` | `create_agent`、公平对照、结果归一化 |
| Tool Use | `src/shopgraph/tools.py` | 运行工具与 SFT Tool Schema、recommend 是提议动作 |
| ShoppingBench Client | `src/shopgraph/client.py` | HTTP 契约、错误边界、localhost proxy |
| Intent / Ledger | `src/shopgraph/intent.py` | structured output + conservative fallback |
| Domain models | `src/shopgraph/domain.py` | IntentSpec、Candidate、ShopState |
| Deterministic Verifier | `src/shopgraph/verifier.py` | 数量、证据、店铺、服务、预算、优惠券 |
| Trace / rollout | `src/shopgraph/artifacts.py` | 审计轨迹与官方评分格式 |
| Official evaluator | `src/shopgraph/official_eval.py` | 评分环境复用、指标解析 |
| Experiment report | `src/shopgraph/report.py` | 失败分类、Agent 对比 |
| Dataset governance | `src/shopgraph/dataset.py` | 稳定 task ID、manifest、overlap guard |
| Teacher filtering | `src/shopgraph/collection.py` | gold 标注、accepted/rejected、SFT JSONL |
| Action-only LoRA | `src/shopgraph/sft.py` | Qwen chat template、label mask、LoRA smoke |
| CLI / model API | `src/shopgraph/cli.py` | 学校 API、run/benchmark/eval/report |
| Environment doctor | `src/shopgraph/doctor.py` | 凭据、Java、数据、索引、服务检查 |
| Tests | `tests/` | 当前行为契约 |

## 21. 下一阶段最小实施顺序

1. 将 `agent_completed`、`verifier_passed`、`official_success` 分开；
2. 为任务增加稳定 task ID，并建立 split manifest 和 overlap guard；
3. 用学校 API 采集 100–200 条教师轨迹；
4. 保存 accepted/rejected 和拒绝原因；
5. 构建 Action-only SFT JSONL；
6. 用本地 Qwen 做一次小规模 LoRA SFT smoke run；
7. 固定任务比较 Base / ReAct / ShopGraph / SFT；
8. Reward 稳定后再接在线 GRPO。

这条顺序优先保证数据和评测可信，避免先搭建昂贵的 GRPO runtime，却发现 Reward、轨迹或数据划分不可用。
