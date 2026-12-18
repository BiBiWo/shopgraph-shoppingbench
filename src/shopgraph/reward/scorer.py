from __future__ import annotations

from pydantic import BaseModel, Field

from shopgraph.reward.matching import aligned_scores
from shopgraph.reward.rules import TitleSimilarity, official_rule_score

SCORING_VERSION = "shopgraph-reward-v2-cardinality"


class RewardResult(BaseModel):
    """Auditable per-trajectory reward; invalid infrastructure samples are never trained."""

    scoring_version: str = SCORING_VERSION
    reward: float
    reward_valid: bool
    success: bool
    outcome: str
    components: dict[str, float] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


def gold_product_ids(row: dict) -> list[str]:
    reward = row.get("reward")
    rewards = reward if isinstance(reward, list) else [reward]
    return [
        str(item["product_id"])
        for item in rewards
        if isinstance(item, dict) and item.get("product_id") is not None
    ]


def _viewed_products(trace: dict) -> dict[str, dict]:
    """Return inspected products, retaining shop metadata from search results.

    ShoppingBench's detail endpoint does not consistently repeat ``shop_id``.
    A Shop/Voucher scorer nevertheless needs that field to check a same-shop
    constraint, so combine the prior search observation with the later detail
    observation rather than treating an omitted detail field as an empty shop.
    """
    observed: dict[str, dict] = {}
    products: dict[str, dict] = {}
    for action in trace.get("actions") or []:
        if action.get("tool") == "find_product":
            result = action.get("result")
            for product in result if isinstance(result, list) else []:
                if isinstance(product, dict) and product.get("product_id") is not None:
                    observed[str(product["product_id"])] = dict(product)
            continue
        if action.get("tool") != "view_product_information":
            continue
        result = action.get("result")
        for product in result if isinstance(result, list) else []:
            if isinstance(product, dict) and product.get("product_id") is not None:
                product_id = str(product["product_id"])
                products[product_id] = {**observed.get(product_id, {}), **product}
    return products


def _constraint_success(
    trace: dict,
    benchmark_row: dict,
    task_type: str,
    title_similarity: TitleSimilarity | None,
    *,
    order_independent: bool = False,
) -> tuple[bool, float, list[str]]:
    if task_type == "web":
        return False, 0.0, ["web_reward_not_implemented"]
    rewards = benchmark_row.get("reward")
    rewards = rewards if isinstance(rewards, list) else [rewards]
    if not rewards or not all(isinstance(reward, dict) for reward in rewards):
        return False, 0.0, ["missing_reward"]
    selected = [str(value) for value in trace.get("selected_product_ids") or []]
    needed = 1 if task_type == "product" else len(rewards)
    if len(selected) < needed:
        return False, 0.0, ["not_enough_selected_products"]
    if len(selected) > needed:
        return False, 0.0, ["too_many_selected_products"]
    if len(set(selected)) != len(selected):
        return False, 0.0, ["duplicate_selected_products"]
    expected = gold_product_ids(benchmark_row)
    if task_type == "product" and expected and selected[0] == expected[0]:
        return True, 1.0, []
    products = _viewed_products(trace)
    selected_products = [products.get(product_id) for product_id in selected[:needed]]
    if any(product is None for product in selected_products):
        return False, 0.0, ["selected_product_not_inspected"]
    concrete = [product for product in selected_products if product is not None]
    # Exact gold selections do not need an embedding-model title comparison.
    # We still validate Shop/Voucher constraints from the observed product data
    # below, rather than blindly trusting the gold IDs.
    exact_selection = len(expected) >= needed and selected[:needed] == expected[:needed]
    if order_independent:
        scores = aligned_scores(concrete, rewards, title_similarity)
        rule_score = sum(scores) / len(rewards)
    elif exact_selection:
        rule_score = 1.0
    else:
        scores = [
            official_rule_score(product, reward, title_similarity=title_similarity)[0]
            for product, reward in zip(concrete, rewards)
        ]
        rule_score = sum(scores) / len(rewards)
    if rule_score < 1.0:
        return False, rule_score, ["constraints_not_met"]
    if task_type == "product":
        return True, rule_score, []

    passed, reasons = basket_constraint_success(concrete, benchmark_row, task_type)
    return passed, rule_score, reasons


def basket_constraint_success(
    concrete: list[dict], benchmark_row: dict, task_type: str
) -> tuple[bool, list[str]]:
    shops = {str(product.get("shop_id") or "") for product in concrete}
    if task_type == "shop":
        return (
            (True, [])
            if "" not in shops and len(shops) == 1
            else (
                False,
                ["shop_constraint_not_met"],
            )
        )
    if task_type != "voucher":
        return False, ["unsupported_task_type"]

    voucher = benchmark_row.get("voucher")
    if not isinstance(voucher, dict):
        return False, ["missing_voucher"]
    try:
        total = sum(float(product["price"]) for product in concrete)
        budget = float(voucher["budget"])
        if total <= budget:
            return True, []
        if voucher.get("voucher_type") == "shop" and ("" in shops or len(shops) != 1):
            return False, ["shop_voucher_crosses_shops"]
        if total < float(voucher["threshold"]):
            return False, ["voucher_threshold_not_met"]
        if voucher.get("discount_type") == "fixed":
            total -= float(voucher["face_value"])
        elif voucher.get("discount_type") == "percentage":
            total = max(total * (1 - float(voucher["discount"])), total - float(voucher["cap"]))
        else:
            return False, ["unknown_discount_type"]
        return (
            (True, [])
            if total <= budget
            else (
                False,
                ["voucher_budget_not_met"],
            )
        )
    except (KeyError, TypeError, ValueError):
        return False, ["invalid_voucher_data"]


def score_trace(
    trace: dict,
    benchmark_row: dict,
    task_type: str | None = None,
    *,
    title_similarity: TitleSimilarity | None = None,
    order_independent: bool = False,
) -> RewardResult:
    """Score Product/Shop/Voucher like ShoppingBench while retaining shaping diagnostics."""

    if trace.get("error") or trace.get("infrastructure_invalid") or trace.get("status") == "error":
        return RewardResult(
            reward=0.0,
            reward_valid=False,
            success=False,
            outcome="infrastructure_invalid",
            reasons=["run_error"],
        )
    actions = trace.get("actions") or []
    if any(
        isinstance(action.get("result"), dict)
        and (action["result"].get("error") or action["result"].get("infrastructure_error"))
        for action in actions
    ):
        return RewardResult(
            reward=0.0,
            reward_valid=False,
            success=False,
            outcome="infrastructure_invalid",
            reasons=["tool_error"],
        )

    resolved_task_type = str(task_type or benchmark_row.get("task_type") or "product")
    expected = gold_product_ids(benchmark_row)
    selected = [str(value) for value in trace.get("selected_product_ids") or []]
    exact_gt = bool(expected) and selected == expected
    try:
        success, rule_score, task_reasons = _constraint_success(
            trace,
            benchmark_row,
            resolved_task_type,
            title_similarity,
            order_independent=order_independent,
        )
    except RuntimeError as exc:
        return RewardResult(
            reward=0.0,
            reward_valid=False,
            success=False,
            outcome="scorer_unavailable",
            components={"exact_gt": float(exact_gt)},
            reasons=[str(exc)],
        )

    tools = [action.get("tool") for action in actions]
    protocol = "find_product" in tools and "view_product_information" in tools
    completed = trace.get("agent_completed") is True
    verified = trace.get("verifier_passed") is True
    protocol_errors = sum(
        action.get("tool") == "invalid_tool_call"
        or (isinstance(action.get("result"), dict) and "model_protocol_error" in action["result"])
        for action in actions
    )
    repeats = int(trace.get("repeat_count", 0))
    step_penalty = min(int(trace.get("step_count", 0)) * 0.002, 0.05)
    components = {
        "task_success": float(success),
        "constraint_score": rule_score,
        "exact_gt": float(exact_gt),
        "verifier": 0.10 * float(verified),
        "tool_protocol": 0.05 * float(protocol),
        "completion": 0.05 * float(completed),
        "protocol_penalty": -min(0.20 * protocol_errors, 0.40),
        "repeat_penalty": -min(0.05 * repeats, 0.20),
        "step_penalty": -step_penalty,
    }
    reward = float(success) + sum(
        value
        for name, value in components.items()
        if name not in {"task_success", "constraint_score", "exact_gt"}
    )
    reasons = list(task_reasons)
    if not verified:
        reasons.append("verifier_not_passed")
    if not protocol:
        reasons.append("incomplete_tool_protocol")
    if repeats:
        reasons.append("repeated_action")
    if protocol_errors:
        reasons.append("invalid_tool_call")
    return RewardResult(
        scoring_version=("shopgraph-reward-v3-matching" if order_independent else SCORING_VERSION),
        reward=reward,
        reward_valid=True,
        success=success,
        outcome=f"{resolved_task_type}_constraint_success" if success else "task_failure",
        components=components,
        reasons=reasons,
    )
