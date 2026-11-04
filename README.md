# ShopGraph for ShoppingBench

基于 LangGraph 的约束感知长程购物 Agent。LangGraph 管理状态机，LangChain 提供模型与
工具抽象，ShoppingBench 提供 250 万级商品沙箱和 Product、Shop、Voucher、Web 四类任务。

项目不是简单 ReAct 包装：它维护显式 Constraint Ledger，在推荐前用确定性 Verifier 检查
商品是否已经检索和查看、数量、同店、服务、预算及优惠券规则；校验失败会把原因返回模型
并触发重新规划。

完整设计、实现状态、核心代码索引与面试问答见
[`docs/PROJECT_INTERVIEW_GUIDE.md`](docs/PROJECT_INTERVIEW_GUIDE.md)。

数据构造、官方功能对照和当前未实现项见
[`docs/DATA_COLLECTION_OFFICIAL_PARITY.md`](docs/DATA_COLLECTION_OFFICIAL_PARITY.md)。
当前磁盘数据的真实来源、数量和历史版本差异见
[`docs/CURRENT_RAW_PIPELINE_AUDIT.md`](docs/CURRENT_RAW_PIPELINE_AUDIT.md)。

## 架构

```text
Task -> ShoppingSession -> Agent -> Action guard -> ShoppingBench tools
            |             ^                            |
            |             +-- projected observation <--+
            +-> canonical trajectory -> Verifier -> terminal contract
```

职责边界：

- LangGraph：循环、分支、状态和终止；
- LangChain：ChatModel、Tool 和 Message；
- ShoppingBench：商品搜索与详情服务；
- `harness.py`：trajectory-local session、动作守卫、observation/context budget 和版本契约；
- `verifier.py`：不依赖 LLM 的预算、同店、优惠券和证据检查；
- `artifacts.py`：详细轨迹和官方评测兼容输出。

## 1. 安装

```bash
uv sync --extra dev
cp .env.example .env
```

加载环境变量后，准备官方 ShoppingBench：

```bash
git clone https://github.com/yjwjy/ShoppingBench.git
cd ShoppingBench
gunzip -c resources/documents.jsonl.gz > resources/documents.jsonl
./init_env.sh
```

官方搜索服务默认监听 `http://127.0.0.1:5631`。

运行环境预检不会打印密钥内容：

```bash
uv run shopgraph doctor --shoppingbench-root /mnt/pool/wbr/code/ShoppingBench
```

它会检查模型凭据、搜索服务、Java（包括 ShoppingBench 的 `.conda-env`）、Git LFS
商品数据和 Lucene index 是否就绪。HTTP 检查会忽略系统代理，确保 localhost 请求不会
被代理误报为 502。

## 2. 运行一个任务

项目使用 OpenAI-compatible Chat Completions 接口，默认配置与 SW-negro 的交大
模型服务一致：

```bash
export SJTU_API_KEY=...

uv run shopgraph run \
  --model qwen \
  --model-base-url https://models.sjtu.edu.cn/api/v1 \
  --api-key-env SJTU_API_KEY \
  --agent shopgraph \
  --task-type product \
  "Find one pair of running shoes under 100 with free shipping."
```

Web 类任务还需要 `SERPER_API_KEY`。

## 3. 跑 ShoppingBench

测试文件只用于评测，不能出现在训练或提示样例中：

```bash
uv run shopgraph benchmark \
  --agent shopgraph \
  --task-type voucher \
  --dataset /path/to/ShoppingBench/data/synthesize_voucher_test.jsonl \
  --output-dir artifacts/voucher-gpt4o-mini \
  --limit 20
```

学校接口偶发断联时，默认按学校文档采用 30 秒连接超时、600 秒读取超时，并将调用限制为
8 RPM（低于默认 10 RPM 配额）。使用 `--resume` 默认跳过已有记录并推进未见任务；加
`--retry-errors` 才会重跑 error 任务。可通过 `--model-connect-timeout`、
`--model-timeout`、`--model-rpm`、`--task-retries` 和 `--retry-backoff` 调整策略。
`--task-timeout` 默认 1800 秒，限制包含多次模型调用的一整次 Agent attempt。
`--isolate-tasks` 把每条 trajectory 放进可回收子进程，使底层 HTTP 卡死也能被硬超时终止。

输出：

- `voucher.shopgraph.traces.jsonl`：完整状态、动作、候选、校验结果；
- `voucher.shopgraph.official-rollout.jsonl`：兼容官方 evaluator 的推荐结果。

使用官方 evaluator 时，把配置中的 `rollout_file` 指向生成的
`*.official-rollout.jsonl`，`synthesize_file` 指向对应官方测试集，然后执行
`src/agent/run_evaluate.py`。官方 evaluator 依赖其 Lucene index 和 embedding 模型，因而
保留在 ShoppingBench 环境中运行，ShopGraph 不复制一份可能漂移的评分代码。

也可以由 ShopGraph 调用官方脚本并把控制台指标保存为 JSON：

```bash
uv run shopgraph official-eval \
  --shoppingbench-root /path/to/ShoppingBench \
  --python /path/to/ShoppingBench/.venv/bin/python \
  --task-type voucher \
  --dataset /path/to/ShoppingBench/data/synthesize_voucher_test.jsonl \
  --rollout artifacts/voucher-gpt4o-mini/voucher.shopgraph.official-rollout.jsonl \
  --output artifacts/voucher-gpt4o-mini/voucher.shopgraph.metrics.json
```

命令会同时保存原始 evaluator 日志，便于审计评分环境和失败原因。

## 4. ReAct 配对基线与报告

ReAct 和 ShopGraph 共用模型、工具及任务，区别只是 ReAct 没有显式约束账本和确定性
Verifier：

```bash
uv run shopgraph benchmark \
  --agent react \
  --task-type voucher \
  --dataset /path/to/ShoppingBench/data/synthesize_voucher_test.jsonl \
  --output-dir artifacts/voucher-gpt4o-mini \
  --limit 20

uv run shopgraph report \
  --run react=artifacts/voucher-gpt4o-mini/voucher.react.traces.jsonl \
  --run shopgraph=artifacts/voucher-gpt4o-mini/voucher.shopgraph.traces.jsonl \
  --output artifacts/voucher-gpt4o-mini/comparison.html
```

报告同时生成 `comparison.html` 和 `comparison.json`，包含选择率、Verifier 通过率、平均
步骤、平均工具数、重复率，以及 `no_search`、`no_inspection`、`no_recommendation`、
`verifier_rejected`、`tool_error` 等失败分类。最终任务成功率仍以官方 evaluator 为准。

## 5. 关键设计

### Constraint Ledger

`IntentSpec` 只保存用户可见约束，不读取测试行中的 `reward`、gold product ID 或私有评分
字段。优先使用模型结构化输出，失败时回退到保守的规则解析。

### Deterministic Verifier

推荐必须满足：

1. 数量正确且无重复商品；
2. 商品确实出现在搜索结果中；
3. 每个商品都调用过详情工具；
4. Shop 任务满足同店约束；
5. 服务要求满足；
6. 优惠券门槛、适用范围和折后预算满足。

商品语义匹配仍由模型和 ShoppingBench 官方 evaluator 判断，避免在本项目里复制一套不一致
的语义 Reward。

### Harness v2 与可审计轨迹

每条任务绑定独立 `ShoppingSession`。详情工具只能访问最新搜索 observation 中出现的商品；
非法动作不执行，而是作为 `guard_rejection` 返回模型纠错。工具 observation 和模型上下文均有
确定性预算，并保留商品 ID、价格、服务等关键字段。

每次运行保存 Intent、动作参数、模型可见 observation、被阻断动作、候选池、校验错误、
上下文压缩、终止原因以及 harness/environment/tool/prompt 版本。`trajectory` 字段使用稳定的
`shopgraph-trajectory-v2` event stream；官方 rollout 只是 ShoppingBench evaluator 兼容视图。

### 构造复杂约束任务

从真实商品字段生成可验证的 easy/medium/hard Product 任务，并排除官方与本项目保留集：

```bash
shopgraph build-constraint-tasks \
  --documents /path/to/ShoppingBench/resources/documents.jsonl \
  --output data/constraint-product-v1/train.jsonl \
  --protected-dataset /path/to/ShoppingBench/data/synthesize_product_test.jsonl \
  --protected-dataset data/product-v1/validation.jsonl \
  --protected-dataset data/product-v1/evaluation.jsonl \
  --easy 100 --medium 100 --hard 100 --seed 42 \
  --base-url http://127.0.0.1:5631 --search-pages 2 --search-timeout 10
```

约束和 GT 来自真实 catalog；生成器不会把完整标题或 product ID 写进 Query。相邻的
`*.metadata.json` 记录难度分布、保护商品数量、输出哈希和随机种子。CLI 默认要求目标
商品能由最终完整 Query 在指定搜索页内找到；仅做离线代码测试时可传 `--skip-retrieval-check`。
检索命中后会立即停止翻页；单次请求默认 10 秒超时，避免坏连接卡住整批生成。
当前生成器只支持 Product，Shop、Voucher 和 Web 留给后续版本。
后续做
Action-only LoRA SFT 时可以从成功轨迹生成训练数据；训练集必须来自单独合成任务，不能使用
官方 test JSONL。

详细契约和与参考 long-horizon harness 的映射见
[`docs/HARNESS_V2.md`](docs/HARNESS_V2.md)。

## 6. 教师数据与 Action-only SFT

`build-sft-data` 会按 task ID 和商品 ID 检查测试集重叠，要求轨迹正常完成、Verifier 通过、
搜索和详情查看齐全且通过官方式 Constraint Success，然后输出 accepted/rejected、训练/验证集及文件哈希。`gold_match` 只作为分析指标：

```bash
uv run shopgraph build-sft-data \
  --task-type product \
  --dataset data/seeds/product-smoke.jsonl \
  --traces artifacts/teacher-smoke/product.shopgraph.traces.jsonl \
  --output-dir data/sft-smoke \
  --protected-dataset /path/to/ShoppingBench/data/synthesize_product_test.jsonl
```

训练样本保留完整 User/Tool 上下文和 Tool Schema，但 labels 只覆盖 Assistant 工具动作。
本地 Qwen 编码检查及 LoRA smoke 命令：

```bash
uv sync --extra sft
uv run shopgraph-sft \
  --model-path /mnt/pool/wbr/models/Qwen2.5-0.5B-Instruct \
  --data data/sft-smoke/train.jsonl \
  --output-dir artifacts/lora-smoke \
  --max-steps 1
```

先加 `--dry-run` 可只验证 chat template、token 长度和 loss mask，不加载模型。LoRA 训练需要
CUDA；教师 API 的精确 gold 命中率与 ShoppingBench 官方 evaluator 成功率是两个独立指标。

## 7. 测试

```bash
uv run pytest -q
uv run ruff check .
```

测试不需要大模型或 ShoppingBench 索引，覆盖 HTTP 契约、约束解析、优惠券计算、同店校验
和官方产物格式。

## 8. 后续路线

1. 先比较 `ReAct baseline` 与 `ShopGraph + Verifier`；
2. 从非测试任务采集并过滤教师轨迹；
3. 对 Qwen3/3.5 进行 Action-only LoRA SFT；
4. 有稳定 Reward 和无泄漏数据后，再将 LangGraph rollout 接入 veRL GRPO。

## 9. 冻结评测与最小 GRPO

项目已提供不依赖 veRL 的单机 GRPO 核心，包括组内 Advantage、零方差过滤、Action-token
PPO clipping、Reference KL 和本地 Qwen 在线 rollout。当前冻结 Product 数据为 500/50/100：

```bash
uv run shopgraph prepare-grpo-data \
  --dataset data/product-v1/train.jsonl \
  --traces artifacts/repeated-rollouts.jsonl \
  --output-dir data/grpo \
  --protected-dataset data/product-v1/validation.jsonl \
  --protected-dataset data/product-v1/evaluation.jsonl
```

实现状态和真实 smoke 诊断见
[`docs/PHASE_2_REWARD_GRPO.md`](docs/PHASE_2_REWARD_GRPO.md)。
