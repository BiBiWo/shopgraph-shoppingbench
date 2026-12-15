# Qwen2.5-7B-Instruct 在 150 道购物题上的表现

[首页](../../README.md) · [逐题结果](eval150.csv) · [结果图](success.svg)

## 评测口径

从 [ShoppingBench](https://github.com/yjwjy/ShoppingBench/tree/2f4d132500d4962d7ee3143e103b93499c82aca0/data) 的 Product、Shop、Voucher 测试文件各取 50 题，保留原有 30 题并扩充 120 题。CSV 列出全部题号。题号末尾的数字是对应 `synthesize_<类型>_test.jsonl` 的从零开始的记录下标，例如 `official_product_006` 对应第 7 条。

每题一条轨迹，使用本地 `shopgraph-reward-v2-cardinality` 的 `success` 字段。CSV 中 1 表示成功，0 表示失败。三次评测各有 150 个有效判定，均无无效样本。结果不代表 ShoppingBench 官方全量成绩。

| 阶段 | 每轮生成上限 | 任务轮数上限 | 温度 | 成功题数 |
| --- | --- | ---: | ---: | ---: |
| 基础模型 | 512 tokens | 12 | 0 | 23 |
| LoRA SFT 第 2 轮 | 512 tokens | 12 | 0 | 49 |
| 课程式 GRPO 第 5 轮 | 1,024 tokens，可续写一次，总计最多 2,048 | 12 | 0 | 56 |

最后一行使用更新后的生成配置，允许一轮发起最多两个只读调用，且调整了提示和截断恢复策略。实验中还穿插了教师补训。最后一行复用了同一模型和设置下已完成的 30 题，只新增推理 120 题。历史争议题的单独复测没有混入表内。

## 逐题变化

| SFT 第 2 轮 → GRPO 第 5 轮 | 两次成功 | 失败转成功 | 成功转失败 | 两次失败 |
| --- | ---: | ---: | ---: | ---: |
| Product | 24 | 2 | 0 | 24 |
| Shop | 7 | 10 | 4 | 29 |
| Voucher | 11 | 2 | 3 | 34 |
| **合计** | **42** | **14** | **7** | **87** |

只有一次固定题单评测，且生成设置有变。净增 7 题描述的是两次运行的观察差异，无法区分训练、补训与执行框架各自的影响。

## 训练记录

从第 2 轮 SFT adapter 出发，每轮对 12 道题各采样 4 条轨迹。从第 2 轮开始，每轮安排 2 道历史失败题重新采样。共覆盖 52 道不同题目，采样 240 条轨迹。按同题奖励是否有差异筛选后，保留 35 组共 140 条轨迹。

| 轮次 | 奖励阶段 | 新题 | 回流题 | 保留组 | 零方差组 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | SUM | 12 | 0 | 8 | 4 |
| 2 | SUM | 10 | 2 | 9 | 3 |
| 3 | MACRO | 10 | 2 | 7 | 5 |
| 4 | MACRO | 10 | 2 | 5 | 7 |
| 5 | SUCCESS | 10 | 2 | 6 | 6 |

第 2 轮后，使用 7 道新教师题和 34 道历史题做了一次补充 SFT。以上记录对应历史研究版本，公开仓库仅包含基础 GRPO 组件。

## 复核统计

在仓库根目录执行以下代码即可从逐题记录重算成绩，无需模型或商品服务。

```python
import csv
from collections import Counter

with open("docs/results/eval150.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == len({r["task_id"] for r in rows}) == 150
for column in ("base", "sft_epoch2", "grpo_round5"):
    by_type = Counter(r["task_type"] for r in rows if r[column] == "1")
    print(column, dict(by_type), f"{sum(by_type.values()) / len(rows):.2%}")

print(Counter((r["sft_epoch2"], r["grpo_round5"]) for r in rows))
```
