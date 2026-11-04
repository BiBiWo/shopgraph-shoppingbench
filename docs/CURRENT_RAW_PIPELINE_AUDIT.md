# 当前 Raw 数据与代码链路审计

本文档把“磁盘上已经产生的数据”和“当前代码已经具备但尚未运行的能力”分开描述。

## 1. 名词

本项目中容易被统称为 raw 的文件实际有三层：

1. **Raw task**：`query + reward (+ voucher)`，还没有 Agent 工具轨迹。
2. **Raw trajectory**：Teacher 对 raw task 执行搜索、详情查看和推荐后留下的完整轨迹。
3. **SFT row**：通过 reward、Verifier 和工具协议过滤后，转换成 OpenAI messages 的训练样本。

## 2. 当前磁盘上真正使用过的 Product v2 链路

```text
ShoppingBench/resources/documents.jsonl
  -> build-retrieval-pool
  -> data/retrieval-pool-v1/products.jsonl             500 商品
  -> build-constraint-tasks
  -> data/constraint-product-v2/train.jsonl             300 raw tasks
  -> scripts/collect_constraint_v2.sh + DeepSeek API
  -> artifacts/teacher-constraint-v2/*.traces.jsonl     421 attempts / 300 tasks
  -> build-sft-data
  -> data/sft-constraint-v2/accepted.jsonl              202
  -> data/sft-constraint-v2/rejected.jsonl               98
  -> train.jsonl 182 / validation.jsonl 20
```

### 2.1 可检索商品池

入口：`shopgraph build-retrieval-pool`

代码：

- CLI：`src/shopgraph/cli.py::retrieval_pool`
- 实现：`src/shopgraph/constraint_tasks.py::build_retrieval_pool`
- 单商品分页检查：`src/shopgraph/constraint_tasks.py::_find_target_page`

输入是 ShoppingBench 的 250 万级商品目录。流程为：

1. 读取 catalog 商品；
2. 排除 protected datasets 中出现的商品 ID；
3. 使用固定 seed 和商品 ID hash 做稳定抽样；
4. 从商品标题生成短 `search_hint`；
5. 调 ShoppingBench `find_product(search_hint, page)`；
6. 保存能召回目标商品的商品详情和检索证据。

现有产物：

- accepted 500；
- rejected 185；
- 搜索请求 685；
- seed `20261102`；
- 1 个搜索页；
- 4 workers。

注意：这一层只证明短 `search_hint` 能召回商品，不证明最终用户 Query 可解。

### 2.2 Raw Product task 生成

入口：`shopgraph build-constraint-tasks`

代码：

- 约束候选：`src/shopgraph/constraint_tasks.py::_constraint_candidates`
- 标题提示：`src/shopgraph/constraint_tasks.py::_title_hint`
- 单题构造：`src/shopgraph/constraint_tasks.py::_task_for_product`
- 批量构造：`src/shopgraph/constraint_tasks.py::build_constraint_tasks`

每个商品的 raw task 生成过程：

1. 从真实 catalog 读取 title、attributes、SKU、service、price；
2. easy/medium/hard 分别抽取 1/2/3 个约束；
3. price 随机覆盖 less-than、greater-than、between；
4. 从 6 个 Query 模板中稳定选择一个；
5. reward 保留目标 `product_id` 和结构化约束；
6. 排除完整标题和 product ID 泄漏；
7. 当前代码使用最终完整 Query 再检索一次目标商品；
8. 输出 task ID、Query、reward、难度和检索证据。

### 2.3 Teacher trajectory 采集

实际脚本：`scripts/collect_constraint_v2.sh`

调用链：

```text
shopgraph benchmark
  -> cli.py::benchmark
  -> build_shop_graph
  -> find_product
  -> view_product_information
  -> recommend_product
  -> trace_record + official_rollout_record
```

实际 Teacher 是学校接口的 `deepseek-chat`，当前脚本配置：

- RPM 8；
- model timeout 180 秒；
- task timeout 600 秒；
- max steps 8；
- 每批 10 条；
- 子进程任务隔离；
- 错误最多重新记录 2 次；
- `--resume --retry-errors`。

轨迹文件同时保存详细 ShopGraph trace 和 ShoppingBench 官方兼容 rollout。

### 2.4 SFT 过滤

入口：`shopgraph build-sft-data`

代码：`src/shopgraph/collection.py::build_sft_artifacts`

当前代码要求：

- Agent 正常完成；
- Verifier 通过；
- 官方式 Constraint Success 通过；
- 调用过搜索和详情工具；
- 没有重复动作和工具错误；
- 训练任务与 protected datasets 在 task ID 和商品 ID 上均不重合。

`gold_match` 只做统计，不再是接受条件。

## 3. 一个必须注意的历史数据版本问题

现有 `data/constraint-product-v2/train.jsonl` 在“最终 Query 检索修复”之前生成。第一条记录可以看到：

```json
"query": "Please recommend ... model ... cable length ... price ...",
"retrieval_check": {
  "query": "Baseus 5A/40W USB Type"
}
```

也就是说，现有 300 条只用短 `search_hint` 验证过召回；当前代码已经改成完整 Query，但旧文件不会自动变化。

同样，现有 `data/sft-constraint-v2/metadata.json` 是旧 Exact-GT 评分生成的，仍含 `gold_not_matched` 拒绝原因。新的 Rule Score 代码不会自动重写冻结产物。

因此：

- 现有 LoRA 训练集仍是当时冻结的 202 条；
- 若要使用新检索与新 Rule Score，必须重新生成/复核 raw tasks，并重新执行 `build-sft-data`；
- 不应把现有 metadata 当作新评分逻辑的结果。

## 4. 官方 raw synthesis 链路：代码存在，但本项目尚未实际产出

官方入口：`/mnt/pool/wbr/code/ShoppingBench/src/agent/run_synthesize.py`

```text
synthesize_product/shop/voucher/web
  -> 从 catalog 抽目标商品
  -> generate_target_product 生成结构化 reward
  -> generate_query_and_write 调 LLM 改写 Query
  -> data/synthesize_<type>.jsonl
```

官方默认配置：

- `ShoppingBench/config/synthesize/product.json`；
- `ShoppingBench/config/synthesize/shop.json`；
- `ShoppingBench/config/synthesize/voucher.json`。

我们的后处理入口：`shopgraph harden-synthesis`

```text
官方 raw JSONL
  -> ShoppingBenchSynthesisBuilder
  -> protected 商品排除
  -> catalog/reward 一致性检查
  -> 最终 Query 检索检查
  -> Shop 同店检查
  -> Voucher 数学检查
  -> accepted.jsonl / rejected.jsonl / metadata.json
```

代码位置：

- CLI：`src/shopgraph/cli.py::harden_synthesis`
- 加固实现：`src/shopgraph/synthesis.py::ShoppingBenchSynthesisBuilder`

当前项目目录下没有用这条新链路生成的 Product/Shop/Voucher/Web accepted raw 数据。它目前是有测试覆盖的代码能力，不是已经完成的数据采集结果。

## 5. 四种任务的真实状态

| 类型 | 我们自己的 raw 生成 | 官方 raw 后处理 | Teacher rollout | Rule Score | 现有训练数据 |
|---|---|---|---|---|---|
| Product | 已实现并实际运行 | 已实现，未实际运行 | 已实际运行 | 已实现 | 202 条旧版冻结 SFT |
| Shop | 未实现；依赖官方生成 | 已实现，未实际运行 | Agent 支持，未批量运行 | 已实现 | 无 |
| Voucher | 未实现；依赖官方生成 | 已实现，未实际运行 | Agent 支持，未批量运行 | 已实现 | 无 |
| Web | 未实现；依赖官方生成 | 仅通用检查 | Agent 可运行，未批量运行 | 未实现 | 无 |

## 6. 建议检查顺序

1. 检查 `constraint_tasks.py::_task_for_product` 是否存在 Query 泄漏或模板偏置；
2. 检查现有 `train.jsonl` 的 `query` 与 `retrieval_check.query` 不一致问题；
3. 检查 `collect_constraint_v2.sh` 的 timeout、retry 和批次策略；
4. 检查 `reward.py::official_rule_score` 与官方 `rewards/orm.py`；
5. 检查 `collection.py::acceptance_reasons` 是否适合作为 SFT 门槛；
6. 最后检查尚未实际运行的 Shop/Voucher 官方 raw + harden 链路。
