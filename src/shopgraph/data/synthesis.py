from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from shopgraph.common.domain import TaskType
from shopgraph.data.dataset import jsonl_objects, stable_task_id

Check = Callable[[dict], bool | tuple[bool, str]]
ProductLookup = Callable[[str], dict | None]
VALIDATOR_VERSION = "shopgraph-hardened-synthesis-v2"


def reward_product_ids(row: dict) -> list[str]:
    reward = row.get("reward")
    values = reward if isinstance(reward, list) else [reward]
    return [
        str(value["product_id"])
        for value in values
        if isinstance(value, dict) and value.get("product_id") is not None
    ]


def load_catalog_products(documents: Path, product_ids: set[str]) -> dict[str, dict]:
    """Load only this raw batch's products from the multi-million-row catalog."""
    products = {}
    with documents.open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            product = value.get("product") if isinstance(value, dict) else None
            if not isinstance(product, dict):
                continue
            product_id = str(product.get("product_id") or "")
            if product_id in product_ids:
                products[product_id] = product
                if len(products) == len(product_ids):
                    break
    return products


def retrieval_targets(row: dict, task_type: TaskType) -> list[tuple[str, set[str]]]:
    """Product uses the user query; multi-product tasks require decomposed searches."""
    product_ids = reward_product_ids(row)
    if task_type == "product":
        return [(str(row.get("query") or ""), set(product_ids))]
    reward = row.get("reward")
    rewards = reward if isinstance(reward, list) else [reward]
    targets = []
    for product_id, item in zip(product_ids, rewards):
        titles = item.get("title") if isinstance(item, dict) else None
        title = str(titles[0]) if isinstance(titles, list) and titles else ""
        tokens = re.findall(r"[^\W_]+(?:[+./-][^\W_]+)*", title, flags=re.UNICODE)
        targets.append((" ".join(tokens[:6]), {product_id}))
    return targets


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_result(check: Check, row: dict, default_reason: str) -> str | None:
    result = check(row)
    if isinstance(result, tuple):
        passed, reason = result
        return None if passed else str(reason or default_reason)
    return None if result else default_reason


def _voucher_errors(row: dict, products: list[dict]) -> list[str]:
    voucher = row.get("voucher")
    if not isinstance(voucher, dict):
        return ["missing_voucher"]
    required = {"voucher_type", "threshold", "discount_type", "price_after_voucher", "budget"}
    if not required.issubset(voucher):
        return ["incomplete_voucher"]
    try:
        threshold = float(voucher["threshold"])
        expected = float(voucher["price_after_voucher"])
        budget = float(voucher["budget"])
    except (TypeError, ValueError):
        return ["invalid_voucher_number"]
    errors = []
    if min(threshold, expected, budget) < 0 or budget + 1e-6 < expected:
        errors.append("invalid_voucher_budget")
    if not products:
        return errors
    try:
        subtotal = sum(float(product["price"]) for product in products)
    except (KeyError, TypeError, ValueError):
        return [*errors, "missing_product_price"]
    # ShoppingBench defines the voucher as valid only when the total *exceeds* threshold.
    if subtotal <= threshold + 1e-6:
        errors.append("voucher_threshold_not_met")
    if voucher["voucher_type"] == "shop":
        shops = {str(product.get("shop_id") or "") for product in products}
        if "" in shops or len(shops) != 1:
            errors.append("shop_voucher_crosses_shops")
    if voucher["discount_type"] == "fixed":
        actual = max(0.0, subtotal - float(voucher.get("face_value") or 0))
    elif voucher["discount_type"] == "percentage":
        discount = float(voucher.get("discount") or 0)
        cap = float(voucher.get("cap") or 0)
        actual = max(subtotal * (1 - discount), subtotal - cap)
    else:
        return [*errors, "unknown_discount_type"]
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6):
        errors.append("voucher_total_mismatch")
    return errors


def _reward_errors(reward: dict, product: dict) -> list[str]:
    """Check that structured constraints still describe the catalog product."""
    errors = []
    if reward.get("title") and str(product.get("title") or "") not in reward["title"]:
        errors.append("reward_title_mismatch")
    attributes = product.get("attributes") or {}
    for requirement in reward.get("attributes") or []:
        for key, values in requirement.items():
            actual = {str(value) for value in attributes.get(key, [])}
            if not {str(value) for value in values}.issubset(actual):
                errors.append("reward_attribute_mismatch")
    sku_options = product.get("sku_options") or {}
    available_skus = [option for option in sku_options.values() if isinstance(option, dict)]
    for requirement in reward.get("sku_options") or []:
        if not any(
            all(str(option.get(key)) == str(value) for key, value in requirement.items())
            for option in available_skus
        ):
            errors.append("reward_sku_mismatch")
    actual_services = {str(value) for value in product.get("service") or []}
    if not {str(value) for value in reward.get("service") or []}.issubset(actual_services):
        errors.append("reward_service_mismatch")
    try:
        price = float(product.get("price"))
        for requirement in reward.get("price") or []:
            for mode, bounds in requirement.items():
                lower, upper = bounds
                matched = (
                    mode == "less than"
                    and upper is not None
                    and price < float(upper)
                    or mode == "greater than"
                    and lower is not None
                    and price > float(lower)
                    or mode == "between"
                    and lower is not None
                    and upper is not None
                    and float(lower) < price < float(upper)
                )
                if not matched:
                    errors.append("reward_price_mismatch")
    except (TypeError, ValueError):
        if reward.get("price"):
            errors.append("invalid_catalog_price")
    return list(dict.fromkeys(errors))


def _label_hash(row: dict) -> str:
    payload = {"reward": row.get("reward"), "voucher": row.get("voucher")}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


class ShoppingBenchSynthesisBuilder:
    """Harden raw rows emitted by ShoppingBench's ``run_synthesize.py``."""

    def __init__(
        self,
        *,
        task_type: TaskType,
        protected_datasets: Iterable[Path] = (),
        generator_model: str,
        product_lookup: ProductLookup | None = None,
        retrieval_check: Check | None = None,
        consistency_check: Check | None = None,
        strict: bool = False,
    ) -> None:
        self.task_type = task_type
        self.generator_model = generator_model
        self.product_lookup = product_lookup
        self.retrieval_check = retrieval_check
        self.consistency_check = consistency_check
        self.strict = strict
        self.protected_ids = {
            product_id
            for path in protected_datasets
            for row in jsonl_objects(path)
            for product_id in reward_product_ids(row)
        }

    def _validate(self, row: dict, used_products: set[str]) -> tuple[list[str], list[str]]:
        query = row.get("query")
        product_ids = reward_product_ids(row)
        errors = []
        if not isinstance(query, str) or not query.strip():
            errors.append("missing_query")
        if not product_ids:
            errors.append("missing_reward_product")
        if len(product_ids) != len(set(product_ids)):
            errors.append("duplicate_product_in_task")
        if set(product_ids) & self.protected_ids:
            errors.append("protected_product_overlap")
        if set(product_ids) & used_products:
            errors.append("product_reused_across_tasks")
        if isinstance(query, str) and any(product_id in query for product_id in product_ids):
            errors.append("product_id_leaked_in_query")

        products = []
        rewards = row.get("reward") if isinstance(row.get("reward"), list) else [row.get("reward")]
        if self.product_lookup is not None:
            products = [self.product_lookup(product_id) for product_id in product_ids]
            if any(product is None for product in products):
                errors.append("product_missing_from_catalog")
            products = [product for product in products if product is not None]
            if isinstance(query, str) and any(
                str(product.get("title") or "").strip().casefold() in query.casefold()
                for product in products
                if str(product.get("title") or "").strip()
            ):
                errors.append("full_title_leaked_in_query")
            if self.task_type == "shop" and products:
                shops = {str(product.get("shop_id") or "") for product in products}
                if "" in shops or len(shops) != 1:
                    errors.append("shop_task_crosses_shops")
            if len(products) == len(rewards):
                for reward, product in zip(rewards, products):
                    if isinstance(reward, dict):
                        errors.extend(_reward_errors(reward, product))
        elif self.strict:
            errors.append("catalog_check_required")
        if self.task_type == "voucher":
            errors.extend(_voucher_errors(row, products))
        if self.retrieval_check is not None:
            reason = _check_result(self.retrieval_check, row, "retrieval_failed")
            if reason:
                errors.append(reason)
        elif self.strict:
            errors.append("retrieval_check_required")
        if self.consistency_check is not None:
            reason = _check_result(self.consistency_check, row, "query_reward_inconsistent")
            if reason:
                errors.append(reason)
        return list(dict.fromkeys(errors)), product_ids

    def build(self, *, raw: Path, output_dir: Path, resume: bool = False) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        accepted_path = output_dir / "accepted.jsonl"
        rejected_path = output_dir / "rejected.jsonl"
        metadata_path = output_dir / "metadata.json"
        if not resume and (accepted_path.exists() or rejected_path.exists()):
            raise FileExistsError("synthesis outputs exist; pass resume or use another directory")

        accepted = list(jsonl_objects(accepted_path)) if accepted_path.exists() else []
        rejected = list(jsonl_objects(rejected_path)) if rejected_path.exists() else []
        processed = {
            str(row["task_id"]): row.get("label_hash")
            for row in [*accepted, *rejected]
            if row.get("task_id") is not None
        }
        used_products = {product_id for row in accepted for product_id in reward_product_ids(row)}
        rejection_reasons = Counter(reason for row in rejected for reason in row.get("reasons", []))
        mode = "a" if resume else "w"
        with (
            accepted_path.open(mode, encoding="utf-8") as accepted_handle,
            rejected_path.open(mode, encoding="utf-8") as rejected_handle,
        ):
            for candidate in jsonl_objects(raw):
                query = candidate.get("query")
                task_id = stable_task_id(str(query or ""), self.task_type)
                label_hash = _label_hash(candidate)
                if task_id in processed:
                    if processed[task_id] not in (None, label_hash):
                        record = {
                            "task_id": task_id,
                            "query": query,
                            "product_ids": reward_product_ids(candidate),
                            "label_hash": label_hash,
                            "reasons": ["task_label_conflict"],
                        }
                        rejected_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        rejected_handle.flush()
                        rejected.append(record)
                        rejection_reasons.update(record["reasons"])
                    continue
                reasons, product_ids = self._validate(candidate, used_products)
                if reasons:
                    record = {
                        "task_id": task_id,
                        "query": query,
                        "product_ids": product_ids,
                        "label_hash": label_hash,
                        "reasons": reasons,
                    }
                    rejected_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    rejected_handle.flush()
                    rejected.append(record)
                    rejection_reasons.update(reasons)
                else:
                    record = {
                        **candidate,
                        "task_id": task_id,
                        "task_type": self.task_type,
                        "source": "shoppingbench-run_synthesize+hardened-v1",
                        "generator_model": self.generator_model,
                        "label_hash": label_hash,
                        "validator_version": VALIDATOR_VERSION,
                        "checks": {
                            "protected_products": True,
                            "catalog": self.product_lookup is not None,
                            "retrieval": self.retrieval_check is not None,
                            "query_reward_consistency": self.consistency_check is not None,
                        },
                    }
                    accepted_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    accepted_handle.flush()
                    accepted.append(record)
                    used_products.update(product_ids)
                processed[task_id] = label_hash

        summary = {
            "schema_version": VALIDATOR_VERSION,
            "task_type": self.task_type,
            "generator_model": self.generator_model,
            "raw": str(raw.resolve()),
            "raw_sha256": _sha256(raw),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "protected_product_ids": len(self.protected_ids),
            "unique_accepted_products": len(used_products),
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
            "checks": {
                "strict": self.strict,
                "catalog": self.product_lookup is not None,
                "retrieval": self.retrieval_check is not None,
                "query_reward_consistency": self.consistency_check is not None,
            },
            "files": {
                "accepted": {
                    "path": str(accepted_path.resolve()),
                    "sha256": _sha256(accepted_path),
                },
                "rejected": {
                    "path": str(rejected_path.resolve()),
                    "sha256": _sha256(rejected_path),
                },
            },
        }
        metadata_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary
