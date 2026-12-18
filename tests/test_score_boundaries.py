from shopgraph.reward.scorer import score_trace


def test_extra_product_cannot_turn_partial_basket_into_success():
    result = score_trace({"selected_product_ids": ["a", "b"]}, {"reward": {"product_id": "a"}})
    assert result.reward_valid and not result.success
    assert "too_many_selected_products" in result.reasons
    assert result.components["exact_gt"] == 0


def test_duplicate_products_are_not_two_purchases():
    result = score_trace(
        {"selected_product_ids": ["a", "a"]},
        {"reward": [{"product_id": "a"}, {"product_id": "a"}]},
        "shop",
    )
    assert not result.success
    assert "duplicate_selected_products" in result.reasons


def test_tool_infrastructure_failure_is_not_a_valid_negative():
    result = score_trace(
        {"actions": [{"result": {"infrastructure_error": "timeout"}}]},
        {"reward": {"product_id": "a"}},
    )
    assert not result.reward_valid
