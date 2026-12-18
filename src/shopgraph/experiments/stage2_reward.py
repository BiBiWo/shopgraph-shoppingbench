"""Stage II only. Preserve the evaluation score and expose all training terms."""

import json
import math
from collections import Counter

from shopgraph.reward.matching import aligned_scores
from shopgraph.reward.rules import official_rule_score
from shopgraph.reward.scorer import _viewed_products, basket_constraint_success


def evidence_and_cost(trace):
    """Use observed IDs, not argument counts. Different pages are different searches."""
    evidence = {}
    found = set()
    queries = set()
    counts = Counter()
    for a in trace.get("actions", []):
        name, args, result = a["tool"], a.get("args", {}), a.get("result")
        error = result if isinstance(result, dict) else {}
        if a.get("guard_rejected") or error.get("action_guard_rejected"):
            counts["uninspected" if name == "recommend_product" else "illegal"] += 1
            continue
        if name == "invalid_tool_call" or error.get("model_protocol_error"):
            counts["illegal"] += 1
            continue
        if not isinstance(result, list):
            continue
        ids = {
            str(r["product_id"]): r
            for r in result
            if isinstance(r, dict) and r.get("product_id") is not None
        }
        if name == "find_product":
            key = json.dumps(args, sort_keys=True)
            if key in queries and not (ids.keys() - found):
                counts["search_repeat"] += 1
            queries.add(key)
            found.update(ids)
        elif name == "view_product_information":
            valid = {
                i: d
                for i, d in ids.items()
                if i in found
                and any(
                    d.get(k)
                    for k in (
                        "description",
                        "short_description",
                        "attributes",
                        "sku_options",
                        "title",
                    )
                )
            }
            if valid and all(evidence.get(i) == d for i, d in valid.items()):
                counts["detail_repeat"] += 1
            evidence.update(valid)
    repeats = counts["search_repeat"] + counts["detail_repeat"]
    cost = min(0.15, 0.03 * repeats + 0.10 * (counts["illegal"] + counts["uninspected"]))
    return evidence, cost, dict(counts)


def best_coverage(products, requirements, task, similarity=None):
    """Exact matching over <=4 slots. Add each observed item at most once.

    The best score over accumulated evidence never decreases. Its final value
    equals the sum of positive increments. Keep alternative prices because a
    voucher may become applicable only above its threshold.
    """
    kind = task["task_type"]
    voucher = task.get("voucher") or {}
    shop_sensitive = kind == "shop" or (kind == "voucher" and voucher.get("voucher_type") == "shop")
    n = len(requirements)
    if not 1 <= n <= 4:
        raise ValueError("Expected one to four requirements for stage II")
    states = {(0, None, 0.0): 0.0}
    best = 0.0
    for item in products:
        shop = str(item.get("shop_id") or "") if shop_sensitive else ""
        if kind == "shop" and not shop:
            continue
        price = float(item["price"]) if kind == "voucher" else 0.0
        if price < 0 or not math.isfinite(price):
            continue
        scores = [
            official_rule_score(item, r, title_similarity=similarity)[0] for r in requirements
        ]
        for (mask, prev_shop, spent), score in tuple(states.items()):
            combined = shop if prev_shop is None or shop == prev_shop else ""
            if kind == "shop" and not combined:
                continue
            total = spent + price
            feasible = (
                kind != "voucher"
                or basket_constraint_success([{"price": total, "shop_id": combined}], task, kind)[0]
            )
            for j, value in enumerate(scores):
                if mask & (1 << j) or value <= 0:
                    continue
                key = (mask | (1 << j), combined, total)
                candidate = score + value
                if candidate <= states.get(key, -1):
                    continue
                if key[0] != (1 << n) - 1:
                    states[key] = candidate
                if feasible:
                    best = max(candidate, best)
        if best >= n:
            return 1.0
    return best / n


def stage2_reward(trace, task, detail, round_number, *, similarity=None):
    if not 6 <= round_number <= 10 or not detail["reward_valid"]:
        raise ValueError("Stage II needs a valid trajectory in rounds 6..10")
    success = float(detail["success"])
    if round_number == 10:
        return {"success": success, "reward": success, "phase": "SUCCESS"}
    requirements = task["reward"]
    if not isinstance(requirements, list):
        requirements = [requirements]
    seen = _viewed_products(trace)
    selected = [str(i) for i in trace.get("selected_product_ids", [])]
    inspected = [seen.get(i) for i in selected]
    scores = aligned_scores(inspected, requirements, title_similarity=similarity)
    complete = len(selected) == len(requirements) == len(set(selected)) and all(inspected)
    criteria = [complete, complete and min(scores) == 1]
    if task["task_type"] != "product":
        criteria.append(
            complete and basket_constraint_success(inspected, task, task["task_type"])[0]
        )
    fine, macro = sum(scores) / len(requirements), sum(criteria) / len(criteria)
    evidence, penalty, reasons = evidence_and_cost(trace)
    progress = best_coverage([seen[k] for k in evidence], requirements, task, similarity)
    early = round_number <= 7
    reward = (
        success
        + 0.2 * macro
        + (0.2 * fine if early else 0)
        + (0.10 if early else 0.05) * progress
        - penalty
    )
    return {
        "success": success,
        "fine": fine,
        "macro": macro,
        "progress": progress,
        "penalty": penalty,
        "violations": reasons,
        "reward": reward,
        "phase": "SUM_PROGRESS" if early else "MACRO_PROGRESS",
    }
