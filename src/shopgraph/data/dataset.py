from __future__ import annotations

import hashlib
import heapq
import json
from collections.abc import Iterable
from pathlib import Path

from shopgraph.common.domain import TaskType


def stable_task_id(query: str, task_type: TaskType) -> str:
    payload = json.dumps([task_type, query.strip()], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_manifest(path: Path, role: str, task_type: TaskType) -> dict:
    task_ids = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict) or not isinstance(value.get("query"), str):
                raise TypeError(f"{path}:{line_number}: expected an object with a query string")
            task_ids.append(str(value.get("task_id") or stable_task_id(value["query"], task_type)))
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"{path}: duplicate task IDs")
    return {
        "role": role,
        "task_type": task_type,
        "path": str(path.resolve()),
        "rows": len(task_ids),
        "sha256": _sha256(path),
        "task_ids": sorted(task_ids),
    }


def build_split_manifest(splits: dict[str, Path], task_type: TaskType) -> dict:
    datasets = {
        role: dataset_manifest(path, role, task_type) for role, path in sorted(splits.items())
    }
    roles = list(datasets)
    for index, left in enumerate(roles):
        left_ids = set(datasets[left]["task_ids"])
        for right in roles[index + 1 :]:
            overlap = sorted(left_ids & set(datasets[right]["task_ids"]))
            if overlap:
                raise ValueError(
                    f"dataset split overlap between {left!r} and {right!r}: {overlap[:10]}"
                )
    return {"schema_version": "shopgraph-dataset-manifest-v1", "datasets": datasets}


def write_split_manifest(splits: dict[str, Path], task_type: TaskType, output: Path) -> dict:
    manifest = build_split_manifest(splits, task_type)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _reward_product_ids(row: dict) -> set[str]:
    reward = row.get("reward")
    values = reward if isinstance(reward, list) else [reward]
    return {
        str(value["product_id"])
        for value in values
        if isinstance(value, dict) and value.get("product_id") is not None
    }


def build_product_seed_dataset(
    *,
    documents: Path,
    output: Path,
    protected_datasets: Iterable[Path],
    limit: int,
) -> dict:
    if limit <= 0:
        raise ValueError("limit must be positive")
    protected_ids = {
        product_id
        for path in protected_datasets
        for row in jsonl_objects(path)
        for product_id in _reward_product_ids(row)
    }
    rows = []
    with documents.open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            product = value.get("product") if isinstance(value, dict) else None
            if not isinstance(product, dict):
                continue
            product_id = str(product.get("product_id") or "")
            title = str(product.get("title") or "").strip()
            if not product_id or not title or product_id in protected_ids:
                continue
            query = f'Find the product titled "{title}".'
            rows.append(
                {
                    "task_id": stable_task_id(query, "product"),
                    "query": query,
                    "reward": {"product_id": product_id, "title": [title]},
                    "source": "shoppingbench-product-catalog-smoke-v1",
                }
            )
            if len(rows) >= limit:
                break
    if len(rows) != limit:
        raise ValueError(f"only found {len(rows)} eligible products, expected {limit}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return {
        "schema_version": "shopgraph-seed-dataset-v1",
        "rows": len(rows),
        "path": str(output.resolve()),
        "sha256": _sha256(output),
        "protected_product_ids": len(protected_ids),
    }


def build_product_task_splits(
    *,
    documents: Path,
    output_dir: Path,
    protected_datasets: Iterable[Path],
    split_sizes: dict[str, int],
    seed: int = 42,
) -> dict:
    """Build deterministic, product-disjoint exact-title task splits without loading the catalog."""

    if not split_sizes or any(size <= 0 for size in split_sizes.values()):
        raise ValueError("every split size must be positive")
    protected_ids = {
        product_id
        for path in protected_datasets
        for row in jsonl_objects(path)
        for product_id in _reward_product_ids(row)
    }
    target = sum(split_sizes.values())
    heap: list[tuple[int, str, str]] = []
    with documents.open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            product = value.get("product") if isinstance(value, dict) else None
            if not isinstance(product, dict):
                continue
            product_id = str(product.get("product_id") or "")
            title = str(product.get("title") or "").strip()
            if not product_id or not title or product_id in protected_ids:
                continue
            priority = int.from_bytes(
                hashlib.sha256(f"{seed}:{product_id}".encode()).digest()[:8], "big"
            )
            item = (-priority, product_id, title)
            if len(heap) < target * 3:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)

    selected, seen_queries = [], set()
    for negative_priority, product_id, title in sorted(heap, reverse=True):
        query = f'Find the product titled "{title}".'
        if query in seen_queries:
            continue
        seen_queries.add(query)
        selected.append((-negative_priority, product_id, title, query))
        if len(selected) == target:
            break
    if len(selected) != target:
        raise ValueError(f"only found {len(selected)} unique eligible tasks, expected {target}")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths, offset = {}, 0
    for role, size in split_sizes.items():
        path = output_dir / f"{role}.jsonl"
        rows = []
        for _, product_id, title, query in selected[offset : offset + size]:
            rows.append(
                {
                    "task_id": stable_task_id(query, "product"),
                    "query": query,
                    "reward": {"product_id": product_id, "title": [title]},
                    "source": "shoppingbench-product-catalog-v1",
                }
            )
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        paths[role] = path
        offset += size
    manifest = build_split_manifest(paths, "product")
    manifest["seed"] = seed
    manifest["protected_product_ids"] = len(protected_ids)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def jsonl_objects(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: expected an object")
            yield value
