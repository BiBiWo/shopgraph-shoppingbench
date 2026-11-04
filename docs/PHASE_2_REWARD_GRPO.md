# 阶段二：冻结评测、在线 Rollout 与最小 GRPO

## 本阶段完成

- 从 274 万级商品目录确定性抽样，建立 500 train / 50 validation / 100 evaluation；
- 三个 split 的 task ID 零重叠，并排除官方测试集中的 1,818 个商品 ID；
- 为 Product 轨迹实现逐题 Reward contract；
- 基础设施错误标记为 `reward_valid=false`，不参与策略更新；
- 成功、Verifier、工具协议、完成、非法调用、重复动作和步数分别记账；
- 实现组内 Advantage 标准化、零方差 group 过滤和诊断；
- 实现 Action-token 级 PPO clipping、Reference KL 和 clip fraction；
- 实现本地 Qwen + LoRA → ShoppingBench → Verifier → Reward 在线 rollout；
- 实现重复轨迹评分和 GRPO JSONL 构建。
- 实现单机 LoRA GRPO optimizer、old/reference log-prob 预计算、checkpoint 和 metrics；
- 教师采集增加任务总 deadline，防止底层连接不响应时无限阻塞。

冻结数据位于 `data/product-v1/`，manifest 记录路径、行数、SHA-256 和完整 task ID。

## 真实在线 Smoke

使用 `Qwen2.5-0.5B-Instruct` 和阶段一的 1-step LoRA adapter，在 RTX 3090 上对一个冻结
train task 采样两条轨迹。两条轨迹都成功生成并执行第一次 `find_product`，但第二步生成的
`recommend_product` 参数格式不合法，并跳过了 `view_product_information`。

两条轨迹获得相同 Reward，因此诊断为：

```json
{
  "input_rollouts": 2,
  "selected_groups": 0,
  "zero_variance_groups": 1,
  "invalid_rollouts": 0
}
```

训练器正确拒绝该组。这个结果说明在线链路已经贯通，同时证明 1-step SFT 数据不足；不能为了
让 GRPO 开始更新而保留零方差组或伪造 Advantage。

另使用同一任务的教师成功轨迹与学生失败轨迹组成 Reward-varying group，完成一次明确标记为
engineering smoke 的 GRPO 反向传播：46 个 Action tokens、Reference KL `4.8e-05`、
clip fraction `0`，并成功保存 checkpoint。由于轨迹不是全部由同一个 old policy 采样，该
结果只证明 optimizer 工程链路，不作为算法实验或模型提升证据。

## 核心代码

- `src/shopgraph/reward.py`：逐题 Reward contract；
- `src/shopgraph/dataset.py`：冻结任务与 split manifest；
- `src/shopgraph/local_rollout.py`：本地模型在线工具交互；
- `src/shopgraph/grpo/core.py`：Advantage、clipped loss、KL 与诊断；
- `src/shopgraph/grpo/data.py`：轨迹评分、分组与训练数据输出。
- `src/shopgraph/grpo/train.py`：log-prob 缓存、LoRA 更新、指标和 checkpoint。

## 下一步门槛

先采集 200–500 条教师轨迹并完成正式 SFT，使本地模型稳定执行
`find_product → view_product_information → recommend_product`。随后用 group size 4 采样，
只有在 Reward-varying group 比例足够时才运行 GRPO 参数更新。正式报告需比较 Base、ReAct、
ShopGraph、SFT 和 SFT+GRPO，并同时报告零方差率，避免只展示最终成功率。
