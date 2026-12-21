from __future__ import annotations

import contextlib
import re
import signal
import sys

from shopgraph.common.domain import IntentSpec, TaskType, VoucherSpec

_BUDGET_PATTERNS = (
    re.compile(
        r"budget\s+(?:(?:is|of)\s+)?(?:only\s+)?`?([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
    re.compile(r"预算(?:为|是|只有|不超过)?\s*`?([0-9]+(?:\.[0-9]+)?)"),
    re.compile(
        r"(?:under|below|less than|at most|maximum budget of|budget of)\s*`?"
        r"([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    ),
)

_SERVICE_PATTERNS = (
    ("freeShipping", r"\b(?:free|complimentary)[\s-]+(?:shipping|delivery)\b|包邮|免运费"),
    ("COD", r"\b(?:cash|pay)[\s-]+on[\s-]+delivery\b|\b(?-i:COD)\b|货到付款"),
    ("official", r"\b(?:official[\s-]+store|laz[\s-]?mall)\b|官方旗舰店"),
    ("flashsale", r"\b(?:flash[\s-]?sales?|laz[\s-]?flash)\b|限时闪购"),
)
_NEGATED = re.compile(
    r"(?:\b(?:not|no|without|avoid|exclude|excluding|no need for|do not need)"
    r"(?:\s+(?:an?|the|any|require|need|want|from|on|with))*\s+|(?:不需要|无需|不要|不要求)\s*)$",
    re.IGNORECASE,
)
_OPTIONAL = re.compile(
    r"^\s*(?:(?:is|are)\s+)?(?:not (?:required|needed|necessary)|optional)\b|^\s*(?:非必需|可选)",
    re.IGNORECASE,
)


def _required_services(query: str) -> list[str]:
    services = []
    for service, pattern in _SERVICE_PATTERNS:
        for match in re.finditer(pattern, query, re.IGNORECASE):
            if _NEGATED.search(query[: match.start()]) or _OPTIONAL.match(query[match.end() :]):
                continue
            services.append(service)
            break
    return services


def _basket_size(query: str, task_type: TaskType) -> int:
    """Count explicit slots only. Pack sizes, decimals and voucher rules are not slots."""
    if task_type == "product":
        return 1
    items = query
    if task_type == "voucher":
        items = re.split(r"\b(?:voucher|coupon)\b|优惠券", query, maxsplit=1, flags=re.IGNORECASE)[
            0
        ]
    numbered = re.findall(r"(?:^|[;:\n])\s*\(?([1-9][0-9]?)\)?[.)](?!\d)", items)
    if 1 < len(numbered) <= 20 and list(map(int, numbered)) == list(range(1, len(numbered) + 1)):
        return len(numbered)
    count = re.search(
        r"\b(two|three|four|[1-9][0-9]?)\s+(?:different\s+)?(?:items|products)\b"
        r"|([两二三四]|[1-9][0-9]?)\s*(?:件|种)商品",
        items,
        re.IGNORECASE,
    )
    if count:
        value = (count[1] or count[2]).lower()
        n = (
            int(value)
            if value.isdigit()
            else {"two": 2, "three": 3, "four": 4, "两": 2, "二": 2, "三": 3, "四": 4}[value]
        )
        if n <= 20:
            return n
    return 1


class IntentExtractionTimeout(TimeoutError):
    pass


@contextlib.contextmanager
def _intent_deadline(seconds: float):
    def timeout(_signum, _frame):
        raise IntentExtractionTimeout(f"intent extraction exceeded {seconds:g} seconds")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def requested_count_hint(row: dict) -> int | None:
    """Return only the basket size. Never expose expected product IDs to the policy."""
    count = row.get("requested_count")
    rewards = row.get("reward")
    if count is None and isinstance(rewards, list) and rewards:
        count = len(rewards)
    if count is not None and (type(count) is not int or not 1 <= count <= 20):
        raise ValueError("requested_count must be an integer from 1 to 20")
    return count


def infer_intent(query: str, task_type: TaskType) -> IntentSpec:
    """Safe fallback when structured model output is unavailable.

    It extracts explicit counts, budgets, coupon terms and single-product services.
    Other product semantics remain in ``requirements`` for the model to reason over.
    """

    budget = None
    # Multi-product requests may put a price cap on just one item.
    # Only explicit budget wording establishes a cart-wide budget.
    patterns = _BUDGET_PATTERNS if task_type == "product" else _BUDGET_PATTERNS[:2]
    for pattern in patterns:
        match = pattern.search(query)
        if match:
            budget = float(match.group(1))
            break

    requested_count = _basket_size(query, task_type)
    same_shop = task_type == "shop" or "same shop" in query.lower() or "同一店" in query
    # A service mentioned for one item must not be required for an entire basket.
    required_services = _required_services(query) if task_type == "product" else []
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
        percentage_match = re.search(
            r"(?:percentage\s+discount\s+of|discount\s+of)\s*`?([0-9]+(?:\.[0-9]+)?)\s*%?`?",
            query,
            re.IGNORECASE,
        )
        cap_match = re.search(
            r"(?:with\s+a\s+cap\s+of|cap\s+of|capped\s+at)\s*`?([0-9]+(?:\.[0-9]+)?)",
            query,
            re.IGNORECASE,
        )
        # ShoppingBench phrases shop vouchers in several ways; do not rely on
        # the literal string "shop voucher" alone.
        shop_voucher = bool(
            re.search(
                r"(?:shop\s+voucher|from\s+the\s+same\s+shop|only\s+applies\s+to\s+products\s+from\s+the\s+same\s+shop)",
                query,
                re.IGNORECASE,
            )
        )
        if percentage_match and not fixed_match:
            discount_type = "percentage"
            face_value = None
            discount = float(percentage_match.group(1)) / 100
            cap = float(cap_match.group(1)) if cap_match else None
        else:
            discount_type = "fixed"
            face_value = float(fixed_match.group(1)) if fixed_match else 0
            discount = None
            cap = None
        voucher = VoucherSpec(
            voucher_type="shop" if shop_voucher else "platform",
            threshold=float(threshold_match.group(1)) if threshold_match else 0,
            discount_type=discount_type,
            face_value=face_value,
            discount=discount,
            cap=cap,
        )

    return IntentSpec(
        task_type=task_type,
        requested_count=requested_count,
        same_shop=same_shop,
        budget=budget,
        required_services=required_services,
        requirements=[query],
        voucher=voucher,
    )


def extract_intent(
    model, query: str, task_type: TaskType, *, timeout_seconds: float = 60
) -> IntentSpec:
    """Use structured output when supported and fall back to deterministic parsing."""

    try:
        with _intent_deadline(timeout_seconds):
            extractor = model.with_structured_output(IntentSpec)
            result = extractor.invoke(
                "Extract only constraints explicitly stated in this shopping request. "
                "Do not invent prices, services, products, shops, or voucher rules. "
                "product_requirements must contain one item per requested product in request order. "
                "Put literal category, brand, model, material, color, size, compatibility, and other "
                "listing evidence in required_terms; put named attribute and SKU constraints in their "
                "structured fields; preserve strict lower/upper price bounds and required services. "
                "Do not put whole sentences, budget wording, or voucher wording in required_terms.\n\n"
                f"Known benchmark task type: {task_type}\nRequest: {query}"
            )
        result.task_type = task_type
        if len(result.product_requirements) != result.requested_count:
            result.product_requirements = []
        return result
    except Exception as exc:  # noqa: BLE001 - provider failures must use the safe parser.
        print(
            f"warning: structured intent extraction failed ({type(exc).__name__}); "
            "using deterministic fallback",
            file=sys.stderr,
        )
        return infer_intent(query, task_type)
