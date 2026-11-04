# ShopGraph Harness v2

Harness v2 把 ShoppingBench 的无状态搜索 API 包成可审计的 trajectory-local 交互层。它参考
`shopping-grpo-longhorizon` 的 session、action guard、observation projection、terminal contract
和 normalized trajectory 思路，但保留 LangGraph + ShoppingBench 的轻量架构，不依赖 veRL、
Ray 或 ShopSimulator。

## 生命周期

```text
task
  -> ShoppingSession(task_id, query)
  -> LangGraph agent turn
  -> action guard
  -> ShoppingBench HTTP tool
  -> bounded model-visible observation
  -> deterministic verifier
  -> terminal contract
  -> canonical trajectory
```

`ShoppingSession` 在一次 `invoke` 内有效，并在结束后解除绑定。采集器使用每任务独立子进程，
因此任务超时既不会泄漏 session，也不会阻塞后续 rollout。

## 动作契约

- `find_product` 更新“最新搜索页”允许操作的商品 ID；
- `view_product_information` 只能查看最新搜索结果中的 ID；
- `recommend_product` 只能提交已查看详情的 ID；
- schema 外参数和未知工具会被拒绝；
- guard rejection 不调用环境，会作为 Tool observation 返回模型；
- 重复动作按整条 trajectory 的历史签名统计，而不只检查相邻两步。

这解决了旧 harness 中直接查看任意商品 ID、绕过搜索证据链的问题。

## Observation 与 context

搜索 observation 预算为 12,000 字符，详情 observation 为 16,000 字符。投影器优先保留
`product_id`、标题、价格、店铺、服务、描述、属性、规格与 SKU；所有投影都记录 raw/visible
长度和是否截断。

模型上下文默认预算为 50,000 字符。超过预算时保留原始用户请求和最近的完整
Assistant/Tool 交互组，避免留下孤立 ToolMessage。

## 终止契约

- `verified_recommendation`：Verifier 通过的正常成功；
- `agent_terminated`：模型明确放弃；
- `self_declared_success_without_recommendation`：模型绕过推荐直接宣称成功；
- `assistant_text_without_terminal`：未调用终止工具；
- `parallel_tool_calls`：单轮输出多个工具；
- `max_steps`：达到最大模型回合；
- `infrastructure_error`：模型服务或 ShoppingBench 基础设施失败。

只有 `verified_recommendation` 会成为 ShopGraph 成功。基础设施错误通过
`infrastructure_invalid=true` 与模型行为失败分离。

## 轨迹契约

每条 trace 包含：

- `schema_version=shopgraph-trajectory-v2`；
- 完整 LangChain messages 和兼容旧流水线的 actions；
- harness/environment/observation/tool/prompt 五类版本；
- action attempts、blocked actions、projection 统计和 context 统计；
- canonical `trajectory.events`，区分 `tool_step` 与 `guard_rejection`；
- terminal status、reason、Verifier、选择结果、基础设施错误。

`validate_canonical_trajectory` 可在评测或训练数据准备前拒绝损坏、乱序或版本不兼容的轨迹。

## 数据版本

旧数据保留在 `artifacts/teacher-product-v1-pilot20`，仅作为 baseline。Harness v2 的正式轨迹
写入 `artifacts/teacher-product-v2`，SFT 产物写入 `data/sft-product-v2`，两种协议不混训。

后台采集器：

```bash
bash scripts/collect_until_sft_target.sh 100
```

它每批运行 5 个未见任务、重建 SFT 数据，达到目标 accepted 数量后自动停止。
