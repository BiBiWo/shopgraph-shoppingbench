# 数据构造与 ShoppingBench 官方流程对照

任务构造依赖 ShoppingBench 的商品目录和搜索服务。执行协议见 [工具调用与校验](HARNESS_V2.md)，强化学习流程见 [阶段式 GRPO](GRPO.md)。

## 当前完整流程

```text
ShoppingBench 商品目录
  -> 官方 run_synthesize.py 生成 raw Product/Shop/Voucher/Web 题目
  -> shopgraph harden-synthesis 严格校验并冻结题目
  -> shopgraph benchmark 调用 Teacher Agent 采集工具轨迹
  -> build-sft-data 过滤失败轨迹并隔离测试商品
  -> SFT train/validation JSONL
  -> 官方 evaluator / 本项目确定性 reward 评测
```

现有 Product v2 也可以使用本项目的确定性构造器：

```text
商品目录 -> build-retrieval-pool -> build-constraint-tasks
         -> benchmark -> build-sft-data
```

`build-retrieval-pool` 只证明短标题提示可以召回商品。`build-constraint-tasks` 会再用最终用户 Query 做正式检索校验，二者不再混为同一个指标。

## 官方功能实现情况

| 官方阶段/能力 | 当前状态 | 本项目对应代码 |
|---|---|---|
| Product 题目生成 | 已实现官方 raw 加固和确定性本地生成 | `synthesis.py`, `constraint_tasks.py` |
| Shop raw 题目接入 | 已实现校验和冻结 | `synthesis.py` |
| Voucher raw 题目接入 | 已实现商品、同店、门槛、折扣和预算校验 | `synthesis.py` |
| Web raw 题目接入 | 仅实现通用格式、catalog 和 retrieval 校验 | `synthesis.py` |
| 多步 Agent rollout | 已实现 | `graph.py`, `cli.py benchmark` |
| 工具轨迹落盘 | 已实现 OpenAI messages 和官方 rollout 两种格式 | `artifacts.py`, `collection.py` |
| Teacher rollout 断点恢复 | 已实现 | `cli.py` |
| Product reward | 已实现官方 Rule Score；Exact-GT 独立统计 | `reward.py` |
| Shop reward | 已实现逐位置 Rule Score + 同店校验 | `reward.py` |
| Voucher reward | 已实现逐位置 Rule Score + 实际价格优惠预算校验 | `reward.py` |
| 官方 evaluator | 已封装调用 | `official_eval.py`, `shopgraph official-eval` |
| 多进程 rollout | 官方支持；本项目目前按任务隔离但串行 | `cli.py` |

## 对官方脚本问题的处理

以下问题没有直接修改 ShoppingBench 仓库，而是在本项目入口中规避或补强，便于继续更新官方仓库。

1. 官方合成结果没有训练/测试隔离。
   - `harden-synthesis` 按 `reward.product_id` 排除 protected datasets。
   - `build-sft-data` 冻结时再次做 task ID 和商品 ID 双重检查。
2. 官方只检查 LLM 是否返回 Query，没有验证 Query 是否可解。
   - 严格模式使用完整最终 Query 搜索，并要求全部目标商品在限定页数内出现。
3. LLM 可能生成与结构化 reward 不一致的描述。
   - 重新对照 catalog 检查 title、attributes、SKU、service 和 price。
4. Shop/Voucher 结构可能不合法。
   - Shop 检查所有目标商品同店；Voucher 重算门槛、折扣、cap 和预算。
5. 相同 Query 可能对应不同 reward。
   - 保存 `label_hash`；resume 遇到同 task ID、不同标签时记录 `task_label_conflict`。
6. 官方 rollout 缺少远端 API 卡死保护。
   - 支持连接超时、请求超时、任务总超时、失败重试、最大失败次数和子进程隔离。
7. 官方合成文件缺少审计信息。
   - accepted/rejected 分开保存，并记录文件 SHA256、模型、validator version 和拒绝原因。

## 本项目新增能力

- 可复现的 easy/medium/hard Product 约束任务生成。
- 可恢复的可检索商品池。
- 最终 Query 级召回验证，而不是只验证标题关键词。
- 商品级防测试集泄漏。
- 严格模式：缺少 catalog 或 retrieval 校验就拒绝数据。
- Teacher API 断线后逐任务恢复。
- 失败轨迹保留原因，成功重试可以覆盖先前失败尝试。
- SFT 数据包含工具 schema、Teacher 模型和数据哈希。
- Product、Shop、Voucher 分类型确定性 reward。
- 替代商品只要满足全部官方约束即可成功，不再强制命中合成时的商品 ID。

## 适用范围

- Product、Shop、Voucher 均支持构造与评分。Web 仅做部分输入校验，不能据此计算完整任务成功率。
- 重启后处理可使用 `--resume`。上游原始题目生成与后处理使用独立的输出文件，重新运行上游前需确认输出位置。
- 常规评分按需求顺序匹配。阶段式 GRPO 另算一份商品与需求一对一匹配的得分，保留原始评分供核对。

## Rule Score 与官方的一致性

- Exact-GT 命中仍直接得到满 Rule Score，但只作为单独指标记录。
- 非 GT 商品逐项检查 title、price、service、SKU 和 attributes。
- title 使用官方 `Qwen/Qwen3-Embedding-0.6B`，阈值同为 0.5。
- price 的 less-than、greater-than、between 边界与官方一样采用包含边界。
- SKU 和 attributes 与官方一样，在每个 SKU 组合中选择匹配数最高的组合。
- Shop 按需求位置评分，并要求全部商品同店。
- Voucher 按替代商品实际价格重新计算 threshold、fixed/percentage discount、cap 和 budget。
- SFT/GRPO 的 `success` 使用 Constraint Success；`gold_match` 不再是接受门槛。

语义标题评分需要安装 evaluation extra：

```bash
pip install -e '.[evaluation]'
```

如果 embedding 依赖或模型不可用，相关轨迹会标记为 `reward_valid=false`，不会退化成未经验证的词面分数。

## 严格加固命令

```bash
.venv/bin/shopgraph harden-synthesis \
  --raw /path/to/official_raw.jsonl \
  --output-dir output/synthesis-product-v1 \
  --task-type product \
  --generator-model deepseek-chat \
  --base-url http://127.0.0.1:5631 \
  --protected-dataset /path/to/ShoppingBench/product_test.jsonl \
  --resume
```

默认是严格模式。只有 smoke test 才应使用 `--allow-unchecked`。
