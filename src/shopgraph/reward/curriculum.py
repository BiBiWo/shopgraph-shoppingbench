from shopgraph.reward.rules import official_rule_score
from shopgraph.reward.scorer import _viewed_products, basket_constraint_success


def reward_phase(round_index: int, total_rounds: int) -> str:
    if not 1 <= round_index <= total_rounds:
        raise ValueError("Curriculum requires 1 <= reward round <= total reward rounds")
    if round_index * 5 <= total_rounds * 2:
        return "SUM"
    if round_index * 5 <= total_rounds * 4:
        return "MACRO"
    return "SUCCESS"


def curriculum_reward(
    trace: dict, task: dict, detail: dict, phase: str, *, order_independent: bool = False
) -> float:
    if phase not in {"SUM", "MACRO", "SUCCESS"}:
        raise ValueError(f"Unknown reward phase: {phase}")
    success = float(detail["success"])
    if phase == "SUCCESS":
        return success

    task_type = task.get("task_type") or "product"
    if task_type not in {"product", "shop", "voucher"}:
        raise ValueError(f"Unsupported curriculum task type: {task_type}")
    rewards = task.get("reward")
    rewards = rewards if isinstance(rewards, list) else [rewards]
    if not rewards or any(not isinstance(item, dict) for item in rewards):
        return success
    if task_type == "product":
        rewards = rewards[:1]

    selected = [str(product_id) for product_id in trace.get("selected_product_ids") or []]
    products = _viewed_products(trace)
    inspected = [products.get(product_id) for product_id in selected]
    complete = len(selected) == len(rewards) and len(set(selected)) == len(selected)
    complete = complete and all(product is not None for product in inspected)

    # Award a slot only once, and use the same positional alignment as the task scorer.
    scores = []
    seen = set()
    for product_id, product, expected in (
        [] if order_independent else zip(selected, inspected, rewards)
    ):
        if product is None or product_id in seen:
            scores.append(0.0)
        else:
            scores.append(official_rule_score(product, expected)[0])
        seen.add(product_id)

    if order_independent:
        from shopgraph.reward.matching import aligned_scores

        scores = aligned_scores(inspected, rewards)
    fine = sum(scores) / len(rewards)
    groups = [complete, complete and all(score == 1 for score in scores)]
    if task_type in {"shop", "voucher"}:
        groups.append(complete and basket_constraint_success(inspected, task, task_type)[0])
    macro = sum(groups) / len(groups)
    if phase == "SUM":
        return success + 0.4 * fine + 0.2 * macro
    return success + 0.4 * macro
