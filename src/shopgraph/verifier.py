from __future__ import annotations

from .domain import Candidate, IntentSpec, VerificationResult


def _discounted_total(subtotal: float, intent: IntentSpec, shop_count: int) -> float:
    voucher = intent.voucher
    if voucher is None or subtotal < voucher.threshold:
        return subtotal
    if voucher.voucher_type == "shop" and shop_count != 1:
        return subtotal
    if voucher.discount_type == "fixed":
        return max(0.0, subtotal - float(voucher.face_value or 0))
    percentage_total = subtotal * (1 - float(voucher.discount or 0))
    capped_total = subtotal - float(voucher.cap or 0)
    return max(0.0, max(percentage_total, capped_total))


def verify_selection(
    product_ids: list[str],
    intent: IntentSpec,
    candidates: dict[str, Candidate],
) -> VerificationResult:
    errors: list[str] = []
    if len(product_ids) != intent.requested_count:
        errors.append(f"expected {intent.requested_count} product(s), received {len(product_ids)}")
    if len(product_ids) != len(set(product_ids)):
        errors.append("duplicate product IDs are not allowed")

    missing = [product_id for product_id in product_ids if product_id not in candidates]
    if missing:
        errors.append(f"products were not observed in search results: {', '.join(missing)}")
    selected = [candidates[product_id] for product_id in product_ids if product_id in candidates]

    uninspected = [item.product_id for item in selected if not item.inspected]
    if uninspected:
        errors.append(f"inspect product details before recommendation: {', '.join(uninspected)}")

    shops = {item.shop_id for item in selected if item.shop_id}
    if intent.same_shop and len(selected) == intent.requested_count and len(shops) != 1:
        errors.append("selected products must come from the same shop")

    for service in intent.required_services:
        offenders = [item.product_id for item in selected if service not in item.service]
        if offenders:
            errors.append(f"service {service!r} missing for: {', '.join(offenders)}")

    prices = [item.price for item in selected]
    subtotal = (
        None if any(price is None for price in prices) else sum(float(price) for price in prices)
    )
    total_after_discount = None
    if subtotal is not None:
        total_after_discount = _discounted_total(subtotal, intent, len(shops))
        if intent.budget is not None and total_after_discount > intent.budget:
            errors.append(f"total {total_after_discount:.2f} exceeds budget {intent.budget:.2f}")
    elif intent.budget is not None:
        errors.append("cannot verify budget because at least one price is missing")

    return VerificationResult(
        valid=not errors,
        errors=errors,
        subtotal=subtotal,
        total_after_discount=total_after_discount,
    )
