"""Deterministic, non-destructive cleaning for synthesized ShoppingBench tasks."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from shopgraph.common.domain import TaskType
from shopgraph.data.dataset import jsonl_objects, stable_task_id
from shopgraph.data.synthesis import (
    _reward_errors,
    _voucher_errors,
    load_catalog_products,
    reward_product_ids,
)

CLEANER_VERSION = "shopgraph-taskbank-clean-v1"
SPLITS = ("train", "validation", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalised_template(query: str) -> str:
    value = query.casefold()
    value = re.sub(r"\d+(?:\.\d+)?", "<number>", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _title_leaked(query: str, products: list[dict]) -> bool:
    query = query.casefold()
    return any(
        (title := str(product.get("title") or "").strip()) and title.casefold() in query
        for product in products
    )


def _constraint_errors(row: dict, task_type: TaskType, products: list[dict]) -> list[str]:
    errors = []
    rewards = row.get("reward") if isinstance(row.get("reward"), list) else [row.get("reward")]
    for reward, product in zip(rewards, products):
        if isinstance(reward, dict):
            errors.extend(_reward_errors(reward, product))
    if task_type == "shop" and products:
        shops = {str(product.get("shop_id") or "") for product in products}
        if "" in shops or len(shops) != 1:
            errors.append("shop_task_crosses_shops")
    if task_type == "voucher":
        errors.extend(_voucher_errors(row, products))
    return list(dict.fromkeys(errors))


def _protected_product_ids(paths: list[Path]) -> set[str]:
    return {
        product_id
        for path in paths
        for row in jsonl_objects(path)
        for product_id in reward_product_ids(row)
    }


def _components(rows: list[dict]) -> list[list[dict]]:
    """Group rows sharing a target product, so no product can cross a split."""
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    owner: dict[str, int] = {}
    for index, row in enumerate(rows):
        for product_id in row["product_ids"]:
            if product_id in owner:
                union(index, owner[product_id])
            else:
                owner[product_id] = index
    groups: dict[int, list[dict]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[find(index)].append(row)
    return list(groups.values())


def _split_rows(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    """Greedily assign product-disjoint connected components near 80/10/10."""
    target = {"train": len(rows) * 0.8, "validation": len(rows) * 0.1, "test": len(rows) * 0.1}
    splits = {role: [] for role in SPLITS}
    sizes = Counter()
    components = _components(rows)
    components.sort(
        key=lambda group: hashlib.sha256(
            f"{seed}:{','.join(sorted(row['task_id'] for row in group))}".encode()
        ).hexdigest()
    )
    for group in components:
        role = min(
            SPLITS, key=lambda candidate: (sizes[candidate] / max(target[candidate], 1), candidate)
        )
        splits[role].extend(group)
        sizes[role] += len(group)
    return splits


def clean_taskbank(
    *,
    inputs: dict[TaskType, Path],
    documents: Path,
    protected_datasets: list[Path],
    output_dir: Path,
    seed: int = 42,
) -> dict:
    """Clean raw taskbank files without modifying them and write frozen splits."""
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_rows = {task_type: list(jsonl_objects(path)) for task_type, path in inputs.items()}
    all_ids = {
        product_id
        for rows in raw_rows.values()
        for row in rows
        for product_id in reward_product_ids(row)
    }
    catalog = load_catalog_products(documents, all_ids)
    protected_ids = _protected_product_ids(protected_datasets)
    templates = Counter(
        _normalised_template(str(row.get("query") or ""))
        for rows in raw_rows.values()
        for row in rows
        if isinstance(row.get("query"), str)
    )
    stage_removed = Counter()
    accepted, rejected, audit = [], [], []
    for task_type, rows in raw_rows.items():
        for index, row in enumerate(rows, start=1):
            query = row.get("query")
            product_ids = reward_product_ids(row)
            reasons = []
            if not isinstance(query, str) or not query.strip() or not product_ids:
                reasons.append("invalid_task_schema")
            products = [catalog[product_id] for product_id in product_ids if product_id in catalog]
            if product_ids and len(products) != len(product_ids):
                reasons.append("product_missing_from_catalog")
            if not reasons:
                reasons.extend(_constraint_errors(row, task_type, products))
            if product_ids and set(product_ids) & protected_ids:
                reasons.append("protected_product_overlap")
            template = _normalised_template(query) if isinstance(query, str) else ""
            record = {
                "task_type": task_type,
                "raw_path": str(inputs[task_type].resolve()),
                "raw_line": index,
                "task_id": stable_task_id(str(query or ""), task_type),
                "product_ids": product_ids,
                "hard_failures": list(dict.fromkeys(reasons)),
                "annotations": {
                    "full_title_leak": _title_leaked(query, products)
                    if isinstance(query, str)
                    else False,
                    "template_cluster_size": templates[template],
                    "retrieval_rank": None,
                    "retrieval_checked": False,
                },
            }
            audit.append(record)
            if reasons:
                rejected.append({**row, **record})
                for reason in reasons:
                    stage_removed[reason] += 1
            else:
                accepted.append({**row, **record})

    splits = _split_rows(accepted, seed)
    output_paths = {}
    for role, rows in splits.items():
        path = output_dir / f"{role}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        output_paths[role] = path
    (output_dir / "rejected.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rejected), encoding="utf-8"
    )
    (output_dir / "audit.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audit), encoding="utf-8"
    )
    split_ids = {
        role: {product_id for row in rows for product_id in row["product_ids"]}
        for role, rows in splits.items()
    }
    if any(
        split_ids[left] & split_ids[right] for left in SPLITS for right in SPLITS if left < right
    ):
        raise AssertionError("product-disjoint split invariant failed")
    summary = {
        "schema_version": CLEANER_VERSION,
        "seed": seed,
        "raw": {
            task_type: {
                "path": str(path.resolve()),
                "rows": len(raw_rows[task_type]),
                "sha256": _sha256(path),
            }
            for task_type, path in inputs.items()
        },
        "hard_cleaning": {
            "input_rows": sum(map(len, raw_rows.values())),
            "accepted_rows": len(accepted),
            "rejected_rows": len(rejected),
            "reason_counts": dict(sorted(stage_removed.items())),
            "protected_product_ids": len(protected_ids),
        },
        "soft_annotations": {
            "full_title_leak": sum(row["annotations"]["full_title_leak"] for row in audit),
            "template_clusters_over_one": sum(
                row["annotations"]["template_cluster_size"] > 1 for row in audit
            ),
            "retrieval_checked": 0,
        },
        "splits": {
            role: {
                "rows": len(rows),
                "unique_product_ids": len(split_ids[role]),
                "path": str(output_paths[role].resolve()),
                "sha256": _sha256(output_paths[role]),
            }
            for role, rows in splits.items()
        },
        "files": {
            "audit": str((output_dir / "audit.jsonl").resolve()),
            "rejected": str((output_dir / "rejected.jsonl").resolve()),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
