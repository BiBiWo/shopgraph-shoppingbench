from shopgraph.intent import infer_intent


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


def test_shop_tasks_require_same_shop_and_count_numbered_items():
    intent = infer_intent("Find one shop with: (1) shoes; (2) socks; (3) a hat", "shop")
    assert intent.same_shop
    assert intent.requested_count == 3
