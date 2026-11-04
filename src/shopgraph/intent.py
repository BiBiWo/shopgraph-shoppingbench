from __future__ import annotations

import re

from .domain import IntentSpec, TaskType, VoucherSpec

_BUDGET_PATTERNS = (
    re.compile(
        r"budget\s+(?:(?:is|of)\s+)?(?:only\s+)?`?([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
    re.compile(r"预算(?:为|是|只有|不超过)?\s*`?([0-9]+(?:\.[0-9]+)?)"),
)


def infer_intent(query: str, task_type: TaskType) -> IntentSpec:
    """Safe fallback when structured model output is unavailable.

    It deliberately extracts only objective numeric constraints. Product semantics remain in
    ``requirements`` for the model to reason over.
    """

    budget = None
    for pattern in _BUDGET_PATTERNS:
        match = pattern.search(query)
        if match:
            budget = float(match.group(1))
            break

    requested_count = 1
    numbered = re.findall(r"(?:^|[;\n])\s*\(?([1-9][0-9]?)\)?[.)]", query)
    if numbered:
        requested_count = max(int(value) for value in numbered)

    same_shop = task_type == "shop" or "same shop" in query.lower() or "同一店" in query
    voucher = None
    if task_type == "voucher":
        threshold_match = re.search(
            r"(?:exceeds|满|threshold)\s*`?([0-9]+(?:\.[0-9]+)?)",
            query,
            re.IGNORECASE,
        )
        fixed_match = re.search(
            r"(?:fixed discount of|减)\s*`?([0-9]+(?:\.[0-9]+)?)",
            query,
            re.IGNORECASE,
        )
        voucher = VoucherSpec(
            voucher_type="shop" if "shop voucher" in query.lower() else "platform",
            threshold=float(threshold_match.group(1)) if threshold_match else 0,
            discount_type="fixed",
            face_value=float(fixed_match.group(1)) if fixed_match else 0,
        )

    return IntentSpec(
        task_type=task_type,
        requested_count=requested_count,
        same_shop=same_shop,
        budget=budget,
        requirements=[query],
        voucher=voucher,
    )


def extract_intent(model, query: str, task_type: TaskType) -> IntentSpec:
    """Use structured output when supported and fall back to deterministic parsing."""

    try:
        extractor = model.with_structured_output(IntentSpec)
        result = extractor.invoke(
            "Extract only constraints explicitly stated in this shopping request. "
            "Do not invent prices, services, products, shops, or voucher rules.\n\n"
            f"Known benchmark task type: {task_type}\nRequest: {query}"
        )
        result.task_type = task_type
        return result
    except Exception:  # noqa: BLE001 - model/provider failures must use the safe parser.
        return infer_intent(query, task_type)
