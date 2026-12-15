# ShopGraph for ShoppingBench

基于 LangGraph 的多轮购物 Agent，支持商品检索、同店选购和优惠券组合。

<p align="center">
  <a href="#系统架构"><strong>系统架构</strong></a> &ensp;│&ensp;
  <a href="#评测结果"><strong>评测结果</strong></a> &ensp;│&ensp;
  <a href="#运行示例"><strong>运行示例</strong></a> &ensp;│&ensp;
  <a href="#数据与训练"><strong>数据与训练</strong></a> &ensp;│&ensp;
  <a href="datasets/shopgraph-sft-v1/README.md"><strong>SFT 数据集</strong></a> &ensp;│&ensp;
  <a href="#项目结构"><strong>项目结构</strong></a> &ensp;│&ensp;
  <a href="#快速开始"><strong>快速开始</strong></a> &ensp;│&ensp;
  <a href="#下一步工作"><strong>Future Work</strong></a>
</p>

---

## 项目简介

本项目以 [ShoppingBench](https://github.com/yjwjy/ShoppingBench) 为基准，研究购物 Agent 如何根据用户对规格、店铺和预算的要求配齐商品。

ShoppingBench项目沙箱中的250万件商品来自阿里巴巴旗下的东南亚电商平台 [Lazada](https://www.alibabagroup.com/en-US/about-alibaba-businesses-1747704957009657856)。ShopGraph 通过沙箱的 [Flask 接口与 Lucene 索引](https://github.com/yjwjy/ShoppingBench/blob/2f4d132500d4962d7ee3143e103b93499c82aca0/src/search_engine/server.py) 搜索商品、查看详情。遇到跨店或超预算等问题时，模型可根据校验器的反馈调整推荐。

| 任务 | 需要解决的问题 |
| --- | --- |
| **Product** | 选出同时满足属性、价格和服务要求的商品。 |
| **Shop** | 找到能配齐多件商品的同一家店铺，逐件核对要求。 |
| **Voucher** | 核算优惠券适用范围、使用门槛和折扣上限，控制实付金额。 |

## 系统架构

![ShopGraph 通过 HTTP GET 搜索商品、查询详情，ShoppingBench 返回 JSON。推荐由本地校验器核验，未通过时将原因反馈给模型。](docs/shopgraph-sandbox.png)

[查看 PNG 大图](docs/shopgraph-sandbox.png) · [查看 SVG 矢量图](docs/shopgraph-sandbox.svg)

搜索和查看详情通过 HTTP 请求沙箱。提交推荐时，`recommend_product` 由 ShopGraph 在本地处理。通过购物篮校验后，评测器还会依据题目要求判断整单是否成功。

## 评测结果

在 ShoppingBench 测试题中固定抽取 **150 题**，每类 50 题。三个阶段都使用 Qwen2.5-7B-Instruct，按本项目规则判断每次推荐是否成功。

![按模型阶段分组的任务成功率。原始模型、LoRA SFT 和强化学习阶段的总成功率分别为 15.33%、32.67% 和 37.33%。](docs/results/success-by-stage.svg?v=2)

| 模型阶段 | Product | Shop | Voucher | 总成功率 |
| --- | ---: | ---: | ---: | ---: |
| 原始模型 | 13/50 | 4/50 | 6/50 | 23/150 · 15.33% |
| LoRA SFT | 24/50 | 11/50 | **14/50** | 49/150 · 32.67% |
| 阶段式 GRPO | **26/50** | **17/50** | 13/50 | **56/150 · 37.33%** |

## 运行示例

### 同一家店，能配齐两件商品吗？

[Shop 第 66 题](https://github.com/yjwjy/ShoppingBench/blob/2f4d132500d4962d7ee3143e103b93499c82aca0/data/synthesize_shop_test.jsonl#L66)（`official_shop_065`）要求在**同一家店**买齐两件商品。

- **黑色男士手链**，需参加 LazFlash 限时闪购。
- **蓝色父亲节礼品花环**，需包邮，价格在 23 至 198 菲律宾比索（₱）之间。

| 模型阶段 | 实际推荐过程 | 结果 | 是否通过 |
| --- | --- | --- | --- |
| 原始模型 | 分别搜索两件商品，提交的商品来自两家店。收到同店校验提示后，又提交了相同的组合。 | 未通过同店校验 | ❌ |
| LoRA SFT | 用花环所在店铺的 `shop_id` 搜索手链，找到了符合要求的手链，最终却提交了同店的两条手链。 | 满足同店要求，缺少花环 | ❌ |
| 阶段式 GRPO | 找到 ₱100 的包邮花环后，在该店搜到参加闪购的 ₱10 黑色 8 号球串珠手链。核对两件商品的详情后，一并推荐。 | **首次提交即通过全部约束** | ✅️ |

关键差别出现在查看详情时。两个微调模型都搜到了目标商品，但 LoRA SFT 只查看了三条手链。阶段式 GRPO 则把手链和花环一起传给 `view_product_information`，核对了两件商品的颜色选项。

```mermaid
flowchart LR
    Q["用户需求"] --> A["Agent 选择动作"]
    A -->|搜索或查详情| T["商品工具"]
    T -->|返回商品信息| A
    A -->|提交商品 ID| V["核验购物篮"]
    V -->|返回具体错误| A
    V -->|通过| R["保存推荐与轨迹"]
```

## 数据与训练

**任务构建**　1,164 道训练题中，901 道沿用 [ShoppingBench 官方任务合成模块](https://github.com/yjwjy/ShoppingBench/blob/2f4d132500d4962d7ee3143e103b93499c82aca0/src/agent/run_synthesize.py)，从商品目录抽取结构化约束，再调用 LLM 生成题面。其余 263 道 Product 题由本地模板生成，其中 182 道按约束数量分为 Easy、Medium、Hard 三档。

**轨迹采集**　ShopGraph 检查训练题与测试题的题面和目标商品是否重叠，再调用多个教师模型执行购物任务，对部分失败题进行补采。

**SFT**　按题面去重后，每题保留一条成功教师轨迹，优先选择重复调用少、轮数短的候选。训练时以历史消息和工具返回为上下文，只监督当前 assistant 输出。

| 任务 | 训练轨迹 | 候选监督轮次 | 验证轨迹 |
| --- | ---: | ---: | ---: |
| Product | 460 | 1,498 | 20 |
| Shop | 354 | 1,359 | 20 |
| Voucher | 350 | 1,399 | 7 |
| **合计** | **1,164** | **4,256** | **47** |

[训练集](datasets/shopgraph-sft-v1/train.jsonl.gz) · [验证集](datasets/shopgraph-sft-v1/validation.jsonl.gz) · [数据格式、筛选与校验](datasets/shopgraph-sft-v1/README.md)

### 阶段式 GRPO

从 LoRA SFT 权重出发，每批选取 12 道题，每题采样 4 条轨迹。训练初期，模型即使只满足部分要求也能得分。随着训练推进，奖励逐步聚焦于整单是否成功。

| 训练阶段 | 奖励模式 | 计分方式 |
| --- | --- | --- |
| 商品匹配 | SUM | 任务成功分 + 0.4 × 商品约束满足率 + 0.2 × 整体约束满足率 |
| 购物篮核验 | MACRO | 任务成功分 + 0.4 × 整体约束满足率 |
| 任务完成 | SUCCESS | 任务成功得 1 分，否则得 0 分 |

商品约束逐件核对属性、规格、价格和服务等要求。整体约束检查商品是否配齐、每件是否达标，以及同店、用券后预算等要求是否满足。

- **策略更新**　训练覆盖 52 道不同任务，共采样 240 条轨迹。过滤 25 个零方差组后，对剩余 35 组的奖励做组内标准化，计算相对优势。更新 LoRA 时仅对模型输出计算损失，以初始 SFT 策略为参考施加 KL 约束。
- **困难题回流**　同题 4 条轨迹中至少 3 条失败时，将该题纳入回流候选池。除首批外，每批选取 10 道新题和 2 道困难题，用当前策略重新采样。
- **教师补训**　在 SUM 与 MACRO 阶段之间，将 7 道困难题的教师成功轨迹与 34 道历史题的示范混合，拆分为 154 个监督样本。完成补充 SFT 后继续 GRPO 训练。

## 项目结构

| 目录或入口 | 用途 |
| --- | --- |
| [src/shopgraph/graph.py](src/shopgraph/graph.py) · [baseline.py](src/shopgraph/baseline.py) | LangGraph 执行流程和 ReAct 对照实现 |
| [tools.py](src/shopgraph/tools.py) · [client.py](src/shopgraph/client.py) | 定义工具参数，将搜索和详情查询转换为 HTTP GET 请求 |
| [harness.py](src/shopgraph/harness.py) · [verifier.py](src/shopgraph/verifier.py) | 跟踪搜索、查看和推荐记录，核对购物篮约束 |
| [collection.py](src/shopgraph/collection.py) · [sft.py](src/shopgraph/sft.py) | 筛选教师轨迹、按轮次拆分监督样本、训练 LoRA |
| [local_rollout.py](src/shopgraph/local_rollout.py) · [reward.py](src/shopgraph/reward.py) · [grpo/](src/shopgraph/grpo/) | 本地模型采样、规则评分和 GRPO 更新 |
| [datasets/](datasets/shopgraph-sft-v1/) · [评测图表](docs/results/success-by-stage.svg) | SFT 数据与三类任务的成功率对比 |
| [configs/](configs/) · [tests/](tests/) | 任务配置与离线测试 |

## 快速开始

### 1. 离线运行

准备 Python 3.11 和 [uv](https://docs.astral.sh/uv/)。以下测试使用模拟商品工具，无需 GPU、模型密钥或搜索服务。

```bash
git clone https://github.com/BiBiWo/shopgraph-shoppingbench.git
cd shopgraph-shoppingbench
uv sync --extra dev
uv run shopgraph --help
uv run pytest -q tests/test_graph.py tests/test_harness.py tests/test_verifier.py
```

### 2. 读取 SFT 数据

数据随仓库提供。以下命令校验文件并解压训练集，原始压缩包会保留。

```bash
(cd datasets/shopgraph-sft-v1 && sha256sum -c SHA256SUMS)
mkdir -p output/sft
gzip -dc datasets/shopgraph-sft-v1/train.jsonl.gz > output/sft/train.jsonl
wc -l output/sft/train.jsonl
```

<details>
<summary>已有本地 Qwen 模型时，检查 8K 上下文能容纳的样本数</summary>

将模型路径替换为本地目录。此命令安装训练依赖并运行分词检查，不更新权重。

```bash
uv run --extra sft shopgraph-sft \
  --model-path /path/to/Qwen2.5-7B-Instruct \
  --data output/sft/train.jsonl --output-dir output/sft/adapter \
  --max-length 8192 --dry-run
```

</details>

### 3. 运行商品检索

按 [ShoppingBench 安装说明](https://github.com/yjwjy/ShoppingBench#environment-setup) 准备目录和索引，启动搜索服务。下例假定两个仓库位于同一父目录，商品服务监听 `127.0.0.1:5631`。

```bash
cp .env.example .env
```

在 `.env` 设置模型接口 `MODEL_BASE_URL`，用 `MODEL_API_KEY_ENV` 指定存放密钥的环境变量名，并将 `SHOPPINGBENCH_ROOT` 改为 `../ShoppingBench`。把 `YOUR_MODEL` 换成支持工具调用的模型名。以下推理会调用配置的模型接口。

```bash
uv run shopgraph doctor --shoppingbench-root ../ShoppingBench
uv run shopgraph run --model YOUR_MODEL --task-type product \
  "Find one pair of running shoes under 100 with free shipping."
```

<details>
<summary>在同一题单上比较 ShopGraph 和 ReAct</summary>

两个 Agent 共用商品工具。ReAct 依据对话和观测选择动作，ShopGraph 额外维护约束状态，并在提交时运行确定性校验器。此处比较执行方式，首页结果表比较模型阶段。

```bash
for agent in shopgraph react; do
  uv run shopgraph benchmark --agent "$agent" --model YOUR_MODEL \
    --task-type voucher --dataset ../ShoppingBench/data/synthesize_voucher_test.jsonl \
    --output-dir "output/voucher-$agent" --limit 20
done
```

批量评测支持 `--resume`，加上 `--retry-errors` 可补跑出错题目。

</details>

## 范围与参考

当前公开代码提供三类购物任务的执行、SFT 和基础 GRPO 组件。历史实验的完整训练调度、模型权重和商品索引未随仓库发布，Web 任务的完整评分尚未实现。

- [ShoppingBench 原项目与商品环境](https://github.com/yjwjy/ShoppingBench)
- [工具与轨迹格式](docs/HARNESS_V2.md)
- [任务构造与教师采集](docs/DATA_COLLECTION_OFFICIAL_PARITY.md)
- [本地采样与 GRPO](docs/PHASE_2_REWARD_GRPO.md)

## 下一步工作

在[同店选购示例](#运行示例)中，两个模型都搜到了手链和花环。**如果只改变查看详情时选中的商品，模型配齐整单的概率会提高多少？** 当前阶段式 GRPO 为整条轨迹计算一个相对优势，很难单独回答这个问题。以下是计划验证的三个方向，尚未计入上文结果。

### 1. 用反事实采样估计关键步骤的贡献

在搜索、查看详情和提交推荐前保存交互状态。从同一状态分出两条路径，一条执行模型原动作，另一条执行教师基于相同可见信息提出的替代动作。例如，保留同一组搜索结果，只把查看列表中的一条手链替换为花环。

固定模型权重、采样参数和剩余工具调用预算，让模型分别从两个分支多次完成选购。用两组的**最终成功率之差**估计替换该动作的收益。若增益在重复采样中稳定出现，就提高该步动作在策略更新中的权重，避免整条轨迹中的无关操作获得同等强化。

### 2. 按决策环节回流困难题，构建动作级偏好对

将训练中的困难题按最早可定位的决策问题分流，优先在对应步骤尝试替代动作，减少教师重跑完整轨迹的成本。

| 决策环节 | 轨迹中的信号 | 优先比较的动作 |
| --- | --- | --- |
| 商品检索 | 搜索结果尚未覆盖所需品类 | 改写查询、翻页或限定店铺 |
| 详情核验 | 候选商品已出现，关键规格或服务仍未核实 | 调整查看列表，补查缺失信息 |
| 组合决策 | 已有足够信息，购物篮仍未满足同店或券后预算要求 | 替换单件商品或重新组合购物篮 |

只保留上下文相同、两个动作均可执行且后续成功率差异稳定的样本。按分支表现确定偏好方向，排除工具异常和依赖隐藏答案的建议，再用动作级 DPO 训练模型在这一决策点做出选择。

### 3. 区分首次推荐成功与反馈后纠错

计划在 `SUCCESS` 阶段引入首次推荐奖励。**整单满足全部任务约束**才能获得成功分。首次推荐即成功时额外加分，收到校验反馈后修正成功仍保留完整基础分。仅通过本地购物篮校验无法获得加分，避免模型只优化校验器能检查的条件。

**消融实验设计**　从同一份 LoRA SFT 权重出发，以现有阶段式 GRPO 为基线，逐项引入上述机制。统一工具接口、采样参数和推理预算，按 Product、Shop、Voucher 分别报告**首次推荐成功率、最终成功率、拦截后纠错率和平均工具调用次数**。其中，纠错率仅在首次推荐被拦截的任务中计算，用于检验鼓励一次选对是否会削弱模型利用反馈的能力。
