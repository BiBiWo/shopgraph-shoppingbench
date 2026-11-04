# 阶段一：教师数据与 Action-only SFT 管线

## 已完成

本阶段把“Agent 能跑”推进到了“训练数据可治理、可编码、可审计”：

1. 用 SHA-256 生成稳定 `task_id`，manifest 记录数据行数、任务 ID 和文件哈希；
2. 构造独立商品任务时排除四个 ShoppingBench test split 中的 1,818 个商品 ID；
3. 学校 Qwen API 驱动 LangGraph 完成搜索、详情查看、推荐和确定性校验；
4. 单条 API 超时不会中断整个 batch，而是保存 error trace 并继续；
5. 轨迹按完成、Verifier、搜索、详情、重复动作、工具错误和 gold match 过滤；
6. 输出 accepted/rejected/train/validation JSONL、拒绝原因统计和 SHA-256；
7. SFT 保留完整上下文及 Tool Schema，只监督 Assistant 工具动作；
8. 提供 Qwen2.5 LoRA 入口，支持 tokenizer/loss-mask dry-run 和 CUDA 训练。

学校 API 采集支持任务级指数退避、错误任务断点续跑和多次尝试择优。一次真实恢复测试中，
同一任务先记录超时，随后 `--resume` 成功完成 3 步轨迹；SFT 构建器最终得到 1 条 accepted、
0 条 rejected，并记录 `duplicate_attempts=1`，证明断联不会污染训练标签。

## 实际 smoke 结果

数据源是 5 条与官方测试集隔离的商品标题任务。学校 API 运行结果为 2 条成功、3 条超时；
过滤后得到 2 条 accepted、3 条 rejected，并按 1/1 划分 train/validation。使用本地
`Qwen2.5-0.5B-Instruct` 的真实 chat template 完成 dry-run：训练文件产生 3 个 Assistant
动作样本，长度为 600–1514 tokens。

随后在一张 RTX 3090 上完成真实 LoRA 反向传播 smoke test：`Qwen2.5-0.5B-Instruct`、
batch size 1、3 个动作样本、1 个 optimizer step，loss 为 `0.755882`。生成的约 17 MB
adapter 位于 `artifacts/lora-smoke/adapter_model.safetensors`，超参数和 loss 记录在同目录的
`adapter_config.json` 与 `training.json`。该结果证明训练链路贯通，不代表模型质量提升。

这里的 `gold_match` 是推荐商品 ID 与数据参考答案精确相等；`verifier_passed` 是本项目的
硬约束检查；`official_success` 只应来自 ShoppingBench 官方 evaluator。三者不能混用。

## 面试怎么讲

核心不是“我生成了几条 JSON”，而是保证训练信号可信：任务级去重防止同题跨 split，保护集
检查防止 test 泄漏，失败轨迹保留原因而不是静默丢弃，Action-only mask 防止模型学习复述
商品 Observation。Teacher 使用学校 API，Student 使用本地 Qwen LoRA，两者职责分离。

核心代码：

- `src/shopgraph/dataset.py`：task ID、manifest、保护集隔离；
- `src/shopgraph/collection.py`：轨迹标注、过滤、拆分和哈希；
- `src/shopgraph/tools.py`：运行时工具与训练 Tool Schema；
- `src/shopgraph/sft.py`：chat template、Action-only labels、LoRA 训练；
- `tests/test_dataset.py`、`tests/test_collection.py`、`tests/test_sft.py`：数据边界测试。

## 当前不能声称的内容

- 5 条 smoke 数据不足以评价模型提升；
- 目前只完成 1-step LoRA 工程验证，尚未用规模数据完成正式 epoch；
- 当前只完成 Product 教师样本，Shop/Voucher/Web 尚未规模化采集；
- GRPO adapter、稳定的官方 reward 回传和 Base/ReAct/ShopGraph/SFT 消融尚未完成。

## 下一步

在 GPU 节点安装 `.[sft]`，先用 50–200 条 accepted 轨迹跑 1 epoch LoRA，并在固定验证集
比较合法 Tool Call 率、任务完成率、Verifier pass、官方 success 和平均步数。只有官方 reward
能够稳定逐题回传后，再开始 GRPO，避免对错误代理指标做强化学习。
