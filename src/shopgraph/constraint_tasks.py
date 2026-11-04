from __future__ import annotations

import hashlib
import heapq
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dataset import jsonl_objects, stable_task_id

GENERATOR_VERSION = "shopgraph-constraint-tasks-v1"
DIFFICULTY_CONSTRAINTS = {"easy": 1, "medium": 2, "hard": 3}
_SERVICE_TEXT = {
    "official": "an official-store listing",
    "freeShipping": "free shipping",
    "COD": "cash on delivery",
    "flashsale": "flash-sale availability",
}
_TITLE_NOISE = {"for", "new", "onhand", "stock", "cod", "sale", "with"}
_QUERY_TEMPLATES = (
    "I'm looking for {hint}. My requirements are {requirements}.",
    "Can you help me find {hint}? I need {requirements}.",
    "Please recommend a {hint} option with {requirements}.",
    "I need a product like {hint}; it must offer {requirements}.",
    "Show me a suitable {hint} that has {requirements}.",
    "Find a {hint} product for me. The constraints are {requirements}.",
)


def _reward_product_ids(row: dict) -> set[str]:
    reward = row.get("reward")
    values = reward if isinstance(reward, list) else [reward]
    return {
        str(value["product_id"])
        for value in values
        if isinstance(value, dict) and value.get("product_id") is not None
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _title_hint(title: str) -> str:
    tokens = re.findall(r"[^\W_]+(?:[+./-][^\W_]+)*", title, flags=re.UNICODE)
    tokens = [token for token in tokens if token.casefold() not in _TITLE_NOISE]
    if not tokens:
        return ""
    if len(tokens) == 1:
        token = tokens[0]
        return token[: max(2, min(10, len(token) - 1))] if len(token) > 2 else ""
    return " ".join(tokens[: min(4, len(tokens) - 1)])


def _price_constraint(price: float, rng: random.Random) -> tuple[str, dict, str]:
    mode = rng.choice(("less than", "greater than", "between"))
    lower = max(0, math.floor(float(price) * 0.8))
    upper = max(math.floor(float(price)) + 1, math.ceil(float(price) * 1.2))
    if mode == "less than":
        bounds = [0, upper]
        phrase = f"a maximum budget of {upper} Philippine pesos"
    elif mode == "greater than":
        bounds = [lower, None]
        phrase = f"a minimum price of {lower} Philippine pesos"
    else:
        bounds = [lower, upper]
        phrase = f"a price between {lower} and {upper} Philippine pesos"
    return "price", {"price": {mode: bounds}}, phrase


def _constraint_candidates(
    product: dict, rng: random.Random
) -> list[tuple[str, dict, str]]:
    candidates: list[tuple[str, dict, str]] = []
    for key, values in sorted((product.get("attributes") or {}).items()):
        clean_values = [_clean(value) for value in values or [] if _clean(value)]
        if clean_values:
            value = clean_values[0]
            candidates.append(
                (
                    "attribute",
                    {"attributes": {str(key): [value]}},
                    f"{_clean(key).replace('_', ' ')} {value}",
                )
            )

    seen_sku = set()
    for option in (product.get("sku_options") or {}).values():
        if not isinstance(option, dict):
            continue
        for key, raw_value in sorted(option.items()):
            value = _clean(raw_value)
            identity = (str(key), value)
            if value and identity not in seen_sku:
                seen_sku.add(identity)
                candidates.append(
                    (
                        "sku",
                        {"sku_options": {str(key): value}},
                        f"{_clean(key).replace('_', ' ')} {value}",
                    )
                )

    for service in sorted(set(product.get("service") or [])):
        if service in _SERVICE_TEXT:
            candidates.append(
                ("service", {"service": service}, _SERVICE_TEXT[service])
            )

    price = product.get("price")
    if isinstance(price, (int, float)) and price > 0:
        candidates.append(_price_constraint(float(price), rng))
    return candidates


def _task_for_product(product: dict, difficulty: str, seed: int) -> dict | None:
    required = DIFFICULTY_CONSTRAINTS[difficulty]
    product_id = str(product.get("product_id") or "")
    title = _clean(product.get("title") or "")
    if not product_id or not title:
        return None

    rng = random.Random(f"{seed}:{product_id}:{difficulty}")
    hint = _title_hint(title)
    if not hint:
        return None
    candidates = _constraint_candidates(product, rng)
    rng.shuffle(candidates)
    selected, used_kinds, remaining = [], set(), []
    for candidate in candidates:
        kind = candidate[0]
        if kind in used_kinds:
            remaining.append(candidate)
            continue
        selected.append(candidate)
        used_kinds.add(kind)
        if len(selected) == required:
            break
    if len(selected) < required:
        selected.extend(remaining[: required - len(selected)])
    if len(selected) != required:
        return None

    reward: dict = {"product_id": product_id, "title": [title]}
    clauses = []
    for kind, payload, clause in selected:
        clauses.append(clause)
        if kind == "attribute":
            reward.setdefault("attributes", []).append(payload["attributes"])
        elif kind == "sku":
            reward.setdefault("sku_options", []).append(payload["sku_options"])
        elif kind == "service":
            reward.setdefault("service", []).append(payload["service"])
        elif kind == "price":
            reward.setdefault("price", []).append(payload["price"])

    requirements = (
        clauses[0]
        if len(clauses) == 1
        else f"{', '.join(clauses[:-1])}, and {clauses[-1]}"
    )
    query = rng.choice(_QUERY_TEMPLATES).format(hint=hint, requirements=requirements)
    if title.casefold() in query.casefold() or product_id in query:
        return None
    return {
        "task_id": stable_task_id(query, "product"),
        "query": query,
        "task_type": "product",
        "search_hint": hint,
        "reward": reward,
        "difficulty": difficulty,
        "constraint_count": required,
        "source": GENERATOR_VERSION,
    }


def _find_target_page(
    retriever: Callable[[str, int], list[dict]],
    query: str,
    product_id: str,
    search_pages: int,
) -> tuple[int | None, int]:
    """Return the first result page and request count, stopping on a hit."""
    requests = 0
    for page in range(1, search_pages + 1):
        results = retriever(query, page)
        requests += 1
        if any(str(result.get("product_id")) == product_id for result in results):
            return page, requests
    return None, requests


def build_retrieval_pool(
    *,
    documents: Path,
    output: Path,
    protected_datasets: Iterable[Path],
    target: int,
    seed: int = 42,
    retriever: Callable[[str, int], list[dict]],
    search_pages: int = 2,
    workers: int = 4,
    resume: bool = False,
) -> dict:
    """Persist retrievable products so task generation never repeats live searches."""
    if target <= 0 or search_pages <= 0 or workers <= 0:
        raise ValueError("target, search_pages, and workers must be positive")
    rejected_path = output.with_suffix(".rejected.jsonl")
    metadata_path = output.with_suffix(".metadata.json")
    if not resume and (output.exists() or rejected_path.exists()):
        raise ValueError("retrieval pool output exists; pass resume or choose another path")

    protected_ids = {
        product_id
        for path in protected_datasets
        for row in jsonl_objects(path)
        for product_id in _reward_product_ids(row)
    }
    accepted_rows = list(jsonl_objects(output)) if output.exists() else []
    rejected_rows = list(jsonl_objects(rejected_path)) if rejected_path.exists() else []
    processed_ids = {
        str(row["product_id"])
        for row in [*accepted_rows, *rejected_rows]
        if row.get("product_id") is not None
    }
    accepted_ids = {str(row["product_id"]) for row in accepted_rows}
    search_requests = sum(int(row.get("search_requests", 0)) for row in [*accepted_rows, *rejected_rows])

    heap: list[tuple[int, str, dict, str]] = []
    with documents.open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            product = value.get("product") if isinstance(value, dict) else None
            if not isinstance(product, dict):
                continue
            product_id = str(product.get("product_id") or "")
            if not product_id or product_id in protected_ids or product_id in processed_ids:
                continue
            task = _task_for_product(product, "hard", seed)
            if task is None:
                continue
            priority = int.from_bytes(
                hashlib.sha256(f"pool:{seed}:{product_id}".encode()).digest()[:8], "big"
            )
            item = (-priority, product_id, product, task["search_hint"])
            if len(heap) < target * 20:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    candidates = [(item[2], item[3]) for item in sorted(heap, reverse=True)]

    def validate(candidate: tuple[dict, str]) -> tuple[dict, str, int | None, int]:
        product, hint = candidate
        page, requests = _find_target_page(
            retriever, hint, str(product["product_id"]), search_pages
        )
        return product, hint, page, requests

    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    with output.open(mode, encoding="utf-8") as accepted_handle, rejected_path.open(
        mode, encoding="utf-8"
    ) as rejected_handle, ThreadPoolExecutor(max_workers=workers) as executor:
        batch_size = workers * 2
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            for product, hint, matched_page, requests in executor.map(validate, batch):
                product_id = str(product["product_id"])
                search_requests += requests
                if matched_page is None:
                    row = {
                        "product_id": product_id,
                        "search_hint": hint,
                        "reason": "not_found",
                        "search_requests": requests,
                    }
                    rejected_rows.append(row)
                    rejected_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rejected_handle.flush()
                    continue
                row = {
                    "product_id": product_id,
                    "search_hint": hint,
                    "matched_page": matched_page,
                    "max_pages": search_pages,
                    "search_requests": requests,
                    "product": product,
                }
                accepted_rows.append(row)
                accepted_ids.add(product_id)
                accepted_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                accepted_handle.flush()
                if len(accepted_ids) >= target:
                    break
            if len(accepted_ids) >= target:
                break

    summary = {
        "schema_version": "shopgraph-retrieval-pool-v1",
        "target": target,
        "accepted": len(accepted_ids),
        "rejected": len(rejected_rows),
        "complete": len(accepted_ids) >= target,
        "protected_product_ids": len(protected_ids),
        "search_pages": search_pages,
        "search_requests": search_requests,
        "workers": workers,
        "seed": seed,
        "path": str(output.resolve()),
        "sha256": _sha256(output),
        "rejected_path": str(rejected_path.resolve()),
    }
    metadata_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not summary["complete"]:
        raise ValueError(f"only found {len(accepted_ids)} retrievable products")
    return summary


def build_constraint_tasks(
    *,
    documents: Path,
    output: Path,
    protected_datasets: Iterable[Path],
    difficulty_counts: dict[str, int],
    seed: int = 42,
    retriever: Callable[[str, int], list[dict]] | None = None,
    search_pages: int = 2,
    retrieval_pool: Path | None = None,
) -> dict:
    if set(difficulty_counts) != set(DIFFICULTY_CONSTRAINTS):
        raise ValueError(f"difficulty counts must contain {sorted(DIFFICULTY_CONSTRAINTS)}")
    if any(int(count) < 0 for count in difficulty_counts.values()):
        raise ValueError("difficulty counts must be non-negative")
    target = sum(int(count) for count in difficulty_counts.values())
    if target <= 0:
        raise ValueError("at least one task is required")
    if search_pages < 1:
        raise ValueError("search_pages must be positive")

    protected_ids = {
        product_id
        for path in protected_datasets
        for row in jsonl_objects(path)
        for product_id in _reward_product_ids(row)
    }
    pool_checks: dict[str, dict] = {}
    heap: list[tuple[int, str, dict]] = []
    if retrieval_pool is not None:
        source_products = []
        for value in jsonl_objects(retrieval_pool):
            product = value.get("product")
            if isinstance(product, dict):
                source_products.append(product)
                pool_checks[str(product.get("product_id"))] = {
                    "query": value.get("search_hint"),
                    "max_pages": value.get("max_pages"),
                    "matched_page": value.get("matched_page"),
                    "target_found": True,
                }
    else:
        source_products = (
            value.get("product")
            for value in (
                json.loads(line) for line in documents.open(encoding="utf-8")
            )
            if isinstance(value, dict)
        )
    for product in source_products:
            if not isinstance(product, dict):
                continue
            product_id = str(product.get("product_id") or "")
            if not product_id or product_id in protected_ids or not product.get("title"):
                continue
            priority = int.from_bytes(
                hashlib.sha256(f"{seed}:{product_id}".encode()).digest()[:8], "big"
            )
            item = (-priority, product_id, product)
            if len(heap) < target * 20:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    requested = [
        difficulty
        for difficulty in ("hard", "medium", "easy")
        for _ in range(int(difficulty_counts[difficulty]))
    ]
    rows, used_products, used_queries = [], set(), set()
    retrieval_rejections = 0
    search_requests = 0
    retrieval_cache: dict[tuple[str, str], int | None] = {}
    candidates = [item[2] for item in sorted(heap, reverse=True)]
    for difficulty in requested:
        for product in candidates:
            product_id = str(product["product_id"])
            if product_id in used_products:
                continue
            row = _task_for_product(product, difficulty, seed)
            if row is None or row["query"] in used_queries:
                continue
            if retriever is not None:
                cache_key = (row["query"], product_id)
                if cache_key not in retrieval_cache:
                    target_page, requests = _find_target_page(
                        retriever, row["query"], product_id, search_pages
                    )
                    retrieval_cache[cache_key] = target_page
                    search_requests += requests
                target_page = retrieval_cache[cache_key]
                if target_page is None:
                    retrieval_rejections += 1
                    continue
                row["retrieval_check"] = {
                    "query": row["query"],
                    "max_pages": search_pages,
                    "matched_page": target_page,
                    "target_found": True,
                }
                if product_id in pool_checks:
                    row["candidate_retrieval_check"] = pool_checks[product_id]
            elif product_id in pool_checks:
                # The pool proves only that the short candidate hint is searchable.
                row["candidate_retrieval_check"] = pool_checks[product_id]
            rows.append(row)
            used_products.add(product_id)
            used_queries.add(row["query"])
            break
        else:
            raise ValueError(f"not enough eligible products for {difficulty} tasks")

    rng = random.Random(seed)
    rng.shuffle(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    actual_counts = Counter(row["difficulty"] for row in rows)
    summary = {
        "schema_version": GENERATOR_VERSION,
        "task_type": "product",
        "rows": len(rows),
        "difficulty_counts": dict(sorted(actual_counts.items())),
        "protected_product_ids": len(protected_ids),
        "unique_product_ids": len(used_products),
        "seed": seed,
        "retrieval_checked": retriever is not None,
        "candidate_pool_checked": retrieval_pool is not None,
        "retrieval_pool": str(retrieval_pool.resolve()) if retrieval_pool else None,
        "search_pages": search_pages if retriever is not None else None,
        "search_requests": search_requests if retriever is not None else 0,
        "retrieval_rejections": retrieval_rejections,
        "path": str(output.resolve()),
        "sha256": _sha256(output),
    }
    metadata_path = output.with_suffix(".metadata.json")
    summary["metadata_path"] = str(metadata_path.resolve())
    metadata_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
