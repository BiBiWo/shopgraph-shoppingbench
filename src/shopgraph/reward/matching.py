"""One-to-one product alignment for the enhanced reward, independent of list order."""

import math
from functools import lru_cache

from shopgraph.reward.rules import official_rule_score


def maximum_assignment(scores: list[list[float]]) -> tuple[float, tuple[int, ...]]:
    """Return total score and a distinct product index for each requirement.

    Rows are requirements, columns are inspected products. Unfilled slots score
    zero and use index -1. A product can never satisfy two requirements.
    """
    width = len(scores[0]) if scores else 0
    if any(len(row) != width for row in scores):
        raise ValueError("ragged score matrix")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for row in scores for value in row):
        raise ValueError("scores must be finite fractions")
    if width > 16:
        raise ValueError("assignment supports at most 16 selected products")

    @lru_cache(None)
    def solve(slot, used):
        if slot == len(scores):
            return 0.0, ()
        tail_score, tail = solve(slot + 1, used)
        best = tail_score, (-1, *tail)
        for product in range(width):
            if used & (1 << product):
                continue
            rest, assignment = solve(slot + 1, used | (1 << product))
            candidate = scores[slot][product] + rest
            if candidate > best[0]:
                best = candidate, (product, *assignment)
        return best

    return solve(0, 0)


def aligned_scores(products, rewards, title_similarity=None):
    """Return one score per requirement, with missing/duplicate evidence removed."""

    unique = {}
    for product in products:
        if product is not None and product.get("product_id") is not None:
            unique.setdefault(str(product["product_id"]), product)
    products = list(unique.values())
    # Fully matching gold baskets need no title embedding lookup.
    by_id = {str(product["product_id"]): product for product in products}
    expected = [str(reward.get("product_id")) for reward in rewards]
    if len(set(expected)) == len(expected) and all(key in by_id for key in expected):
        return [1.0] * len(rewards)
    matrix = [
        [
            official_rule_score(product, reward, title_similarity=title_similarity)[0]
            for product in products
        ]
        for reward in rewards
    ]
    _, assignment = maximum_assignment(matrix)
    return [matrix[slot][index] if index >= 0 else 0.0 for slot, index in enumerate(assignment)]
