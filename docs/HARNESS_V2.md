# 工具调用与校验

ShopGraph 通过 HTTP 访问 ShoppingBench。每道题独立维护一个 `ShoppingSession`，保存模型已看到的商品、已查看的详情和被拒绝的动作。任务结束时释放会话。

| 动作 | 校验规则 |
| --- | --- |
| `find_product` | 搜索结果中的可见商品 ID 在后续轮次都可用，翻页不会清空记录。 |
| `view_product_information` | 只能查看本轮开始前已经搜索到的商品。 |
| `recommend_product` | 只能提交已查看详情的商品。购物篮交给本地校验器检查，未通过时返回原因。 |
| `terminate` | 单独结束任务。模型自报成功不能代替评分。 |

同一轮可发出多个独立的查询。执行器先校验整批动作，再按原顺序执行，每个调用都有对应的工具回复。推荐和终止必须单独提交。本地模型使用 `bounded-v1` 时每轮最多两次只读调用。混合终止动作或截断的调用不会只执行前半段。

商品数量优先读取任务中的 `requested_count`。对于有结构化需求的购物篮，可以从 `reward` 列表长度取得件数，参考商品 ID 不会注入提示词。缺少结构化数量时再解析题面，避免把优惠券编号当作件数。

搜索和详情返回分别限制在 12,000 和 16,000 个字符内。超长返回会裁剪，未展示给模型的商品不计入可操作范围。重复调用次数单独记录。购物篮通过校验只说明执行完成，最终成功还要核对任务约束。

## 运行本地评测

准备好本地模型和 JSONL 题单后，在仓库根目录运行。依赖与题单格式见[阶段式 GRPO](GRPO.md)。

```bash
export SHOPPINGBENCH_BASE_URL=http://127.0.0.1:5631
bash scripts/run_local_eval.sh models/base tasks/eval.jsonl output/eval models/sft-adapter
```

省略最后一个参数可评测基座。默认最多评测 150 题，每题最多 12 轮。中断后使用相同模型和题单，在原命令前加 `RESUME=1`。输出目录中的 `traces.jsonl` 保存执行记录，`official.jsonl` 用于对接上游评测器。
