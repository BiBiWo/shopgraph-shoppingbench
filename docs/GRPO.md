# 阶段式 GRPO

`shopgraph-train` 串联学生采样、评分、困难题回流、LoRA 更新和最终评测。单独更新已采集的数据可用 `shopgraph-grpo`。调度代码见 [pipeline.py](../src/shopgraph/training/pipeline.py)。

## 从哪读起

1. 从 [Run.execute](../src/shopgraph/training/pipeline.py) 看五轮训练顺序。每轮的题目选择、采样、过滤和更新集中在同一个文件的 `run_round`。
2. 从 [rollout](../src/shopgraph/training/rollout.py) 看一次推荐如何产生。[工具调用解析](../src/shopgraph/agent/actions.py) 和 [购物篮校验](../src/shopgraph/environment/verifier.py) 决定模型能看到什么反馈。
3. [整题评分](../src/shopgraph/reward/scorer.py) 计算任务是否成功。[训练数据准备](../src/shopgraph/training/grpo/data.py) 选用阶段奖励，随后由 [core.py](../src/shopgraph/training/grpo/core.py) 计算组内优势和损失。[train.py](../src/shopgraph/training/grpo/train.py) 负责更新 LoRA。
4. [training/replay](../src/shopgraph/training/replay/) 管理困难题、教师轨迹和历史示范。[experiments](../src/shopgraph/experiments/) 单独存放反事实分支、加权纠错和后续奖励实验。启用教师配置时调度器会尝试分支采样，产生有效偏好对才会触发 DPO。常规五轮训练不会自动执行加权纠错或第二阶段奖励。

原有命令行名称保持不变。使用 `python -m` 的脚本可按下表迁移，更新后先按下节重新安装项目。

| 命令 | 原模块 | 当前模块 |
| --- | --- | --- |
| `shopgraph-sft` | `shopgraph.sft` | `shopgraph.training.sft.train` |
| `shopgraph-local-rollout` | `shopgraph.local_rollout` | `shopgraph.training.rollout` |
| `shopgraph-grpo` | `shopgraph.grpo.train` | `shopgraph.training.grpo.train` |
| `shopgraph-train` | `shopgraph.grpo.enhanced_run` | `shopgraph.training.pipeline` |

## 准备与启动

使用 Linux、Python 3.11 或更高版本和支持 BF16 的 CUDA 设备。需另备 ShoppingBench 商品服务、本地基座、包含 `adapter_model.safetensors` 的初始 SFT 适配器和题单。下面的路径为示例。

题单是 JSONL，每行包含唯一的 `task_id`、`task_type`、`query` 和 ShoppingBench 的 `reward`，优惠券等任务还要保留原有约束字段。训练集至少 52 题。评测集和 `--protected` 指定的保留集按题目 ID 和目标商品 ID 排除训练泄漏，检测到重合就终止启动。可多次传入 `--protected`。已导出的 SFT 对话不能直接充当 RL 题单。

```bash
uv sync --locked --extra dev --extra sft --extra evaluation
export SHOPPINGBENCH_BASE_URL=http://127.0.0.1:5631
export SHOPGRAPH_EMBEDDING_MODEL=models/Qwen3-Embedding-0.6B
.venv/bin/shopgraph-train --model-path models/base --adapter-path models/sft-adapter \
    --tasks tasks/train.jsonl --evaluation tasks/eval.jsonl --protected tasks/test.jsonl \
    --output-dir output/grpo-run --hours 6
```

输出目录必须是新目录。运行时间预算最多 6 小时。阶段超时可能减少实际采样和更新数量，采样中断时只使用完整组。商品服务断联会停止任务。最终评测只统计已完成的记录，报告时需同时给出实际样本数和计划样本数。

## 五轮采样与更新

首轮采 12 道新题，之后每轮 10 道新题，另从失败池选最多 2 道重新采样。每题 4 条学生轨迹，五轮合计最多 52 道新题、240 条主训练轨迹。每轮可包含多个优化器步。

[失败池](../src/shopgraph/training/replay/failure_pool.py)按题更新。最近一组中至少 3 条有效失败才有资格回流。优先选择回流次数少、历史成功率低的题，尽量覆盖不同失败类型。基础设施异常不计为模型失败。

| 轮次 | 阶段 | 训练奖励 |
| --- | --- | --- |
| 1、2 | SUM | `success + 0.4 × fine + 0.2 × macro` |
| 3、4 | MACRO | `success + 0.4 × macro` |
| 5 | SUCCESS | `success` |

[奖励实现](../src/shopgraph/reward/curriculum.py)中，`fine` 是逐件商品约束得分的均值，商品与需求按一对一匹配。缺失的商品记零。`macro` 取购物篮完整、商品全部满足要求以及适用的同店或优惠券约束等判定的均值。`success` 是整题成功标记。组内归一化前过滤无效样本和零方差组，初始 SFT 适配器作为各轮 KL 参考策略。

## 可选教师补训

默认不调用教师。启用时在上述命令后同时添加 `--teacher-config local/teacher.json --old-sft local/train.jsonl`，并在环境中设置教师配置指定的密钥和接口地址。旧数据使用未压缩的 SFT 训练 JSONL。教师和学生使用同一商品服务。

以下配置展示实验时的模型别名。运行前核对服务端模型可用性和 [teacher_budget.py](../src/shopgraph/common/teacher_budget.py) 的历史单价。预算账本是本地估算，不能代替服务端限额。

```json
{
  "shopping_url": "http://127.0.0.1:5631",
  "budget_usd": 3,
  "teachers": [
    {"name": "terra", "model": "gpt-6.1-terra", "paid": true,
     "key_env": "OPENAI_KEY", "url_env": "OPENAI_BASE_URL", "max_output": 1024, "rpm": 12}
  ]
}
```

前两轮将候选题交给教师。第三轮前，合格的教师轨迹与历史样本混合做 SFT，历史动作 token 的目标量为新增动作的约 3 倍。分支采样比较同一前缀下的原动作和教师建议，只有得到有效偏好对才执行 DPO。可用同格式的 `credit_teacher` 单独指定分支教师。

运行记录保存在 `reports/`，其中 `manifest.json` 记录输入与代码指纹，`stages.jsonl` 记录各阶段执行情况，`failure-pool.json` 保存回流状态，`final-paired-scores.jsonl` 并列保存原顺序评分和一对一匹配评分。权重位于 `checkpoints/`。
