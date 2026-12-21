import time

from shopgraph.agent.intent import extract_intent, infer_intent


def test_fallback_extracts_shoppingbench_voucher_constraints():
    intent = infer_intent(
        "My budget is only `425`. The voucher is valid when total exceeds `170` "
        "and provides a fixed discount of `34`.",
        "voucher",
    )
    assert intent.budget == 425
    assert intent.voucher is not None
    assert intent.voucher.threshold == 170
    assert intent.voucher.face_value == 34


def test_fallback_extracts_common_product_budget_and_services():
    intent = infer_intent(
        "Find running shoes under 100 with free shipping and cash on delivery.",
        "product",
    )
    assert intent.budget == 100
    assert intent.required_services == ["freeShipping", "COD"]


def test_fallback_extracts_percentage_shop_voucher_and_cap():
    intent = infer_intent(
        "My budget is only `553`, but the voucher only applies to products from the same shop. "
        "It is valid when total exceeds `543` and provides a percentage discount of `22%` with a cap of `346`.",
        "voucher",
    )
    assert intent.same_shop is True
    assert intent.voucher is not None
    assert intent.voucher.voucher_type == "shop"
    assert intent.voucher.threshold == 543
    assert intent.voucher.discount_type == "percentage"
    assert intent.voucher.discount == 0.22
    assert intent.voucher.cap == 346


def test_shop_tasks_require_same_shop_and_count_numbered_items():
    intent = infer_intent("Find one shop with: (1) shoes; (2) socks; (3) a hat", "shop")
    assert intent.same_shop
    assert intent.requested_count == 3


def test_structured_intent_timeout_falls_back_without_losing_task_type():
    class SlowExtractor:
        def invoke(self, _prompt):
            time.sleep(1)

    class SlowModel:
        def with_structured_output(self, _schema):
            return SlowExtractor()

    started = time.monotonic()
    intent = extract_intent(
        SlowModel(),
        "Find one shop with: (1) shoes; (2) socks",
        "shop",
        timeout_seconds=0.01,
    )

    assert time.monotonic() - started < 0.5
    assert intent.task_type == "shop"
    assert intent.requested_count == 2
    assert intent.same_shop is True


def test_shop_item_price_and_service_are_not_cart_wide_constraints():
    intent = infer_intent(
        "Find one shop with a fanny pack under 1039 PHP, a game board with cash on "
        "delivery over 310 PHP, and a watch strap.",
        "shop",
    )
    assert intent.budget is None
    assert intent.required_services == []
    assert intent.same_shop


def test_multi_product_explicit_cart_budget_remains_checked():
    intent = infer_intent("My budget is 500. Find one shop with shoes under 300 and socks.", "shop")
    assert intent.budget == 500


def test_voucher_rule_numbers_are_not_quantities():
    query = (
        "I need: (1) shoes; (2) socks. I have a voucher with rules:\n"
        "1. Applies to all items.\n2. Total exceeds 100.\n3. Fixed discount of 20."
    )
    assert infer_intent(query, "voucher").requested_count == 2


def test_count_hint_accepts_explicit_quantity_or_benchmark_slots_only():
    import pytest

    from shopgraph.agent.intent import requested_count_hint

    assert requested_count_hint({"reward": [{"product_id": "a"}, {"product_id": "b"}]}) == 2
    assert requested_count_hint({"requested_count": 3}) == 3
    assert requested_count_hint({"reward": []}) is None
    for invalid in [True, 0, -1, 21, "two"]:
        with pytest.raises(ValueError, match="requested_count"):
            requested_count_hint({"requested_count": invalid})


def test_catalog_service_aliases_and_scope():
    q = "LazMall with complimentary shipping, COD and LAZ-FLASH sale"
    assert infer_intent(q, "product").required_services == [
        "freeShipping",
        "COD",
        "official",
        "flashsale",
    ]
    for kind in ("shop", "voucher"):
        assert not infer_intent(q, kind).required_services
    assert infer_intent("LazFlash deals with free delivery", "product").required_services == [
        "freeShipping",
        "flashsale",
    ]
    assert not infer_intent(
        "cod fish without LazFlash, LazMall is optional", "product"
    ).required_services
    assert not infer_intent("LazMallory, no free shipping", "product").required_services
    assert infer_intent("无需包邮，支持货到付款", "product").required_services == ["COD"]


def test_count_is_a_request_for_slots_not_sizes_or_coupon_rules():
    assert infer_intent("Size: 28.5 cm; 2.5 mm", "product").requested_count == 1
    assert infer_intent("Size: 28.5 cm; 2.5 mm", "shop").requested_count == 1
    assert infer_intent("Find two different products in a shop", "shop").requested_count == 2
    assert infer_intent("同一店里挑三件商品", "shop").requested_count == 3
    assert infer_intent("Items: 1. pen; 2. bag; 3. hat", "shop").requested_count == 3
    assert infer_intent("Shoes: 28. Model X", "voucher").requested_count == 1
