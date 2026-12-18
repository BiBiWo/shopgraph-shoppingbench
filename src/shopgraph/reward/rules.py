"""ShoppingBench product-level rules and optional semantic title scoring."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from functools import lru_cache

TitleSimilarity = Callable[[str, str], float]


@lru_cache(maxsize=1)
def _sentence_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "alternative-product title scoring requires the 'evaluation' dependencies"
        ) from exc
    model_name = os.environ.get("SHOPGRAPH_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    device = os.environ.get("SHOPGRAPH_EMBEDDING_DEVICE", "cpu")
    return SentenceTransformer(model_name, device=device)


def _official_title_similarity(left: str, right: str) -> float:
    model = _sentence_model()
    embeddings = model.encode([left, right])
    return float(model.similarity(embeddings, embeddings)[0][1])


def official_rule_score(
    product: dict,
    reward: dict,
    *,
    title_similarity: TitleSimilarity | None = None,
) -> tuple[float, Counter, Counter]:
    """Port of ShoppingBench ``rule_score_reward`` with its 0.5 title threshold."""

    total = hit = 0
    totals: Counter = Counter()
    hits: Counter = Counter()
    if str(product.get("product_id")) == str(reward.get("product_id")):
        return 1.0, totals, hits

    similarity = title_similarity or _official_title_similarity
    for title in reward.get("title") or []:
        total += 1
        totals["title"] += 1
        product_title = str(product.get("title") or "")
        matched = product_title.casefold() == str(title).casefold()
        if matched or similarity(product_title, str(title)) >= 0.5:
            hit += 1
            hits["title"] += 1

    try:
        price = float(product.get("price"))
    except (TypeError, ValueError):
        price = None
    for price_range in reward.get("price") or []:
        for mode, bounds in price_range.items():
            lower, upper = bounds
            total += 1
            totals["price"] += 1
            matched = price is not None and (
                mode == "less than"
                and upper is not None
                and price <= float(upper)
                or mode == "greater than"
                and lower is not None
                and price >= float(lower)
                or mode == "between"
                and lower is not None
                and upper is not None
                and float(lower) <= price <= float(upper)
            )
            if matched:
                hit += 1
                hits["price"] += 1

    services = {str(value) for value in product.get("service") or []}
    for service in reward.get("service") or []:
        total += 1
        totals["service"] += 1
        if str(service) in services:
            hit += 1
            hits["service"] += 1

    sku_sets = [set()]
    for option in (product.get("sku_options") or {}).values():
        if isinstance(option, dict):
            sku_sets.append({(str(key), str(value)) for key, value in option.items()})
    attributes = {
        (str(key), str(value))
        for key, values in (product.get("attributes") or {}).items()
        for value in values or []
    }
    best_total = best_hit = 0
    for sku in sku_sets:
        required = [
            (str(key), str(value))
            for option in reward.get("sku_options") or []
            for key, value in option.items()
        ] + [
            (str(key), str(value))
            for attribute in reward.get("attributes") or []
            for key, values in attribute.items()
            for value in values
        ]
        current_hit = sum(value in sku or value in attributes for value in required)
        best_total = max(best_total, len(required))
        best_hit = max(best_hit, current_hit)
    total += best_total
    hit += best_hit
    totals["sku & attrs"] += best_total
    hits["sku & attrs"] += best_hit

    return (hit / total if total else 0.0), totals, hits
