# ShopGraph SFT v1

用于训练购物 Agent 的多轮工具调用数据。每行 JSONL 保存一道题的一条教师轨迹，包含工具定义、用户需求、模型动作和商品工具返回。可直接离线读取。

[训练集](train.jsonl.gz) · [验证集](validation.jsonl.gz) · [完整示例](voucher-example.json) · [文件校验值](SHA256SUMS)

| 划分 | Product | Shop | Voucher | 轨迹 | assistant 轮次 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 460 | 354 | 350 | 1,164 | 4,256 |
| 验证 | 20 | 20 | 7 | 47 | 173 |

验证集用于开发。首页报告的 150 道评测题来自 ShoppingBench 测试集，与这里的验证集分开。

## 读取一条轨迹

在仓库根目录运行，只需要 Python 标准库。

```python
import gzip
import json

with gzip.open("datasets/shopgraph-sft-v1/train.jsonl.gz", "rt", encoding="utf-8") as f:
    row = json.loads(next(f))

print(row["task_id"], row["metadata"]["task_type"])
for message in row["messages"]:
    if message["role"] == "user":
        print(message["content"])
    for call in message.get("tool_calls", []):
        fn = call["function"]
        print(fn["name"], json.loads(fn["arguments"]))
```

| 字段 | 含义 |
| --- | --- |
| `task_id` | 任务标识。同一题只保留一条轨迹。 |
| `messages` | 按执行顺序排列的消息。部分历史轨迹没有 system 消息。 |
| `tools` | 当时提供给教师的函数定义。 |
| `metadata.task_type` | `product`、`shop` 或 `voucher`。 |
| `metadata.teacher_model` | 采集时记录的接口别名。来源未记录的条目保留 `unknown` 或 `null`。 |

### 一条轨迹怎样变成多个样本

[示例轨迹](voucher-example.json) 有 **7 轮 assistant 输出、9 次工具调用**。首轮同时搜索三件商品，训练时整轮作为一个预测目标。最后两轮先提交超预算的组合，收到拒绝反馈后再换掉冰袋。

[训练代码](../../src/shopgraph/training/sft/train.py) 在每个 assistant 轮次构建一个前缀样本。历史 token 的标签置为 `-100`，只监督当前回复。超过长度限制的样本会跳过，因此 4,256 是分词与长度过滤前的候选数。

## 来源与筛选

- 根据 [ShoppingBench](https://github.com/yjwjy/ShoppingBench/tree/2f4d132500d4962d7ee3143e103b93499c82aca0) 商品目录构建任务，合并多批教师调用记录。教师来自不同接口，部分任务经过补采，每题的教师覆盖不同。
- 排除与验证集重叠的记录后，在 1,269 条候选轨迹中按规范化题面去重。优先减少相同工具调用的重复次数，再比较 assistant 轮次，最终保留 1,164 条，舍弃 105 条备选。
- 原始数据清单记录了训练与验证间的题面、目标商品检查，以及训练数据和官方测试题的题面、目标与最终推荐商品检查。检索候选仍可能共享同一商品目录。
- 成功筛选针对整条轨迹。训练集中仅 2 条包含多次推荐，不能据此假设模型已充分学会被拒后的修正。

## 发布处理

本版只保留任务类型与教师别名两项元数据，并对每条轨迹内的工具调用 ID 重新编号。10 条工具返回消息中的部分字符串因含外链、联系信息或类似模式而替换为 `[redacted]`。题目、教师动作参数和划分不变。发布文件与原始训练文件的哈希不同。

商品观测摘自上游项目，保留其 [Apache 2.0 许可文本](LICENSE-ShoppingBench)。本数据包不含完整商品索引、原始请求日志、评测答案或模型权重。
