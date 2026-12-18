from __future__ import annotations

import json
import re

from shopgraph.common.domain import Candidate, IntentSpec, VerificationResult


def _normalise_evidence(value: object) -> str:
    return " ".join(re.findall(r"[^\W_]+", str(value).casefold(), flags=re.UNICODE))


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
    semantic_requirements_checked = 0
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

    if intent.product_requirements and len(intent.product_requirements) == len(product_ids):
        semantic_requirements_checked = len(intent.product_requirements)
        for index, (item, requirement) in enumerate(
            zip(selected, intent.product_requirements), start=1
        ):
            evidence = json.dumps(
                {"title": item.title, "service": item.service, "details": item.details},
                ensure_ascii=False,
                sort_keys=True,
            )
            normalised_evidence = _normalise_evidence(evidence)
            missing_terms = [
                term
                for term in requirement.required_terms
                if _normalise_evidence(term) not in normalised_evidence
            ]
            if missing_terms:
                errors.append(
                    f"product {index} lacks required evidence: {', '.join(missing_terms)}"
                )

            details = item.details or {}
            attributes = {
                str(key).casefold(): values
                for key, values in (details.get("attributes") or {}).items()
            }
            for key, values in requirement.attributes.items():
                actual = {
                    _normalise_evidence(value) for value in attributes.get(str(key).casefold(), [])
                }
                missing = [value for value in values if _normalise_evidence(value) not in actual]
                if missing:
                    errors.append(
                        f"product {index} attribute {key!r} lacks: {', '.join(map(str, missing))}"
                    )

            available_skus = [
                {
                    _normalise_evidence(key): _normalise_evidence(value)
                    for key, value in option.items()
                }
                for option in (details.get("sku_options") or {}).values()
                if isinstance(option, dict)
            ]
            for option in requirement.sku_options:
                required_option = {
                    _normalise_evidence(key): _normalise_evidence(value)
                    for key, value in option.items()
                }
                if not any(
                    required_option.items() <= candidate.items() for candidate in available_skus
                ):
                    errors.append(f"product {index} has no matching SKU option: {option}")

            services = {str(value).casefold() for value in item.service}
            missing_services = [
                service
                for service in requirement.required_services
                if str(service).casefold() not in services
            ]
            if missing_services:
                errors.append(
                    f"product {index} lacks required service: {', '.join(missing_services)}"
                )
            if item.price is not None:
                price = float(item.price)
                if (
                    requirement.min_price_exclusive is not None
                    and price <= requirement.min_price_exclusive
                ):
                    errors.append(
                        f"product {index} price {price:.2f} must exceed "
                        f"{requirement.min_price_exclusive:.2f}"
                    )
                if (
                    requirement.max_price_exclusive is not None
                    and price >= requirement.max_price_exclusive
                ):
                    errors.append(
                        f"product {index} price {price:.2f} must be below "
                        f"{requirement.max_price_exclusive:.2f}"
                    )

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
        semantic_requirements_checked=semantic_requirements_checked,
    )
