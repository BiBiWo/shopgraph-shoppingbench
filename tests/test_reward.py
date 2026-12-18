from shopgraph.reward.scorer import score_trace


def test_reward_success_dominates_shaping():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["p1"],
        "step_count": 3,
        "repeat_count": 0,
        "actions": [
            {"tool": "find_product", "result": []},
            {"tool": "view_product_information", "result": []},
        ],
    }
    result = score_trace(trace, {"reward": {"product_id": "p1"}})
    assert result.reward_valid and result.success
    assert result.outcome == "product_constraint_success"
    assert result.components["task_success"] == 1.0
    assert result.reward > 1.0


def test_reward_marks_api_errors_invalid_instead_of_negative():
    result = score_trace(
        {"status": "error", "error": {"type": "TimeoutError"}},
        {"reward": {"product_id": "p1"}},
    )
    assert not result.reward_valid
    assert result.reward == 0
    assert result.outcome == "infrastructure_invalid"


def test_failure_shaping_cannot_equal_success_reward():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["wrong"],
        "step_count": 2,
        "actions": [
            {"tool": "find_product", "result": []},
            {"tool": "view_product_information", "result": []},
        ],
    }
    result = score_trace(trace, {"reward": {"product_id": "p1"}})
    assert result.reward_valid and not result.success
    assert result.reward < 0.25


def test_invalid_model_tool_call_is_negative_but_reward_valid():
    result = score_trace(
        {
            "status": "failure",
            "actions": [{"tool": "invalid_tool_call", "result": "bad syntax"}],
            "step_count": 1,
        },
        {"reward": {"product_id": "p1"}},
    )
    assert result.reward_valid
    assert result.components["protocol_penalty"] == -0.2
    assert "invalid_tool_call" in result.reasons


def test_shop_reward_requires_selected_products_from_one_shop():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["p1", "p2"],
        "actions": [
            {"tool": "find_product", "result": []},
            {
                "tool": "view_product_information",
                "result": [
                    {"product_id": "p1", "shop_id": "s1"},
                    {"product_id": "p2", "shop_id": "s2"},
                ],
            },
        ],
    }
    result = score_trace(
        trace,
        {"reward": [{"product_id": "p1"}, {"product_id": "p2"}]},
        "shop",
    )
    assert not result.success
    assert "shop_constraint_not_met" in result.reasons


def test_shop_reward_keeps_shop_id_from_search_when_detail_omits_it():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["p1", "p2"],
        "actions": [
            {
                "tool": "find_product",
                "result": [
                    {"product_id": "p1", "shop_id": "s1"},
                    {"product_id": "p2", "shop_id": "s1"},
                ],
            },
            {
                "tool": "view_product_information",
                "result": [{"product_id": "p1"}, {"product_id": "p2"}],
            },
        ],
    }
    result = score_trace(
        trace,
        {"reward": [{"product_id": "p1"}, {"product_id": "p2"}]},
        "shop",
    )
    assert result.success


def test_voucher_reward_checks_discounted_budget():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["p1", "p2"],
        "actions": [
            {"tool": "find_product", "result": []},
            {
                "tool": "view_product_information",
                "result": [
                    {"product_id": "p1", "shop_id": "s1", "price": 60},
                    {"product_id": "p2", "shop_id": "s1", "price": 55},
                ],
            },
        ],
    }
    result = score_trace(
        trace,
        {
            "reward": [{"product_id": "p1"}, {"product_id": "p2"}],
            "voucher": {
                "voucher_type": "shop",
                "threshold": 100,
                "discount_type": "fixed",
                "face_value": 15,
                "budget": 100,
            },
        },
        "voucher",
    )
    assert result.success


def test_alternative_product_can_pass_all_official_rules():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["alternative"],
        "actions": [
            {"tool": "find_product", "result": []},
            {
                "tool": "view_product_information",
                "result": [
                    {
                        "product_id": "alternative",
                        "title": "Equivalent Running Shoes",
                        "price": 500,
                        "service": ["COD"],
                        "sku_options": {"1": {"color": "red", "size": "42"}},
                        "attributes": {"material": ["mesh"]},
                    }
                ],
            },
        ],
    }
    benchmark = {
        "reward": {
            "product_id": "gold",
            "title": ["Running Shoes"],
            "price": [{"between": [400, 500]}],
            "service": ["COD"],
            "sku_options": [{"color": "red", "size": "42"}],
            "attributes": [{"material": ["mesh"]}],
        }
    }

    result = score_trace(trace, benchmark, title_similarity=lambda _left, _right: 0.8)

    assert result.success
    assert result.components["constraint_score"] == 1.0
    assert result.components["exact_gt"] == 0.0


def test_alternative_shop_products_must_match_rules_and_share_a_shop():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["a1", "a2"],
        "actions": [
            {"tool": "find_product", "result": []},
            {
                "tool": "view_product_information",
                "result": [
                    {"product_id": "a1", "title": "Phone", "shop_id": "s1"},
                    {"product_id": "a2", "title": "Case", "shop_id": "s1"},
                ],
            },
        ],
    }
    benchmark = {
        "reward": [
            {"product_id": "g1", "title": ["Phone"]},
            {"product_id": "g2", "title": ["Case"]},
        ]
    }

    result = score_trace(trace, benchmark, "shop")

    assert result.success
    assert result.components["exact_gt"] == 0.0


def test_alternative_voucher_products_use_their_actual_prices():
    trace = {
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["a1", "a2"],
        "actions": [
            {"tool": "find_product", "result": []},
            {
                "tool": "view_product_information",
                "result": [
                    {"product_id": "a1", "title": "Phone", "shop_id": "s1", "price": 60},
                    {"product_id": "a2", "title": "Case", "shop_id": "s1", "price": 55},
                ],
            },
        ],
    }
    benchmark = {
        "reward": [
            {"product_id": "g1", "title": ["Phone"]},
            {"product_id": "g2", "title": ["Case"]},
        ],
        "voucher": {
            "voucher_type": "shop",
            "threshold": 100,
            "discount_type": "fixed",
            "face_value": 15,
            "budget": 100,
        },
    }

    result = score_trace(trace, benchmark, "voucher")

    assert result.success
    assert result.components["exact_gt"] == 0.0
