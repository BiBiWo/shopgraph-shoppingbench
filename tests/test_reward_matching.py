from shopgraph.reward.matching import maximum_assignment


def test_reversed_products_match_without_reusing_slots():
    assert maximum_assignment([[0, 1], [1, 0]]) == (2, (1, 0))
    score, assignment = maximum_assignment([[1, 0], [1, 0]])
    assert score == 1
    assert len([i for i in assignment if i == 0]) == 1


def test_assignment_finds_global_solution_and_handles_missing_products():
    assert maximum_assignment([[0.9, 0.8], [0.85, 0]]) == (1.65, (1, 0))
    assert maximum_assignment([[], []]) == (0, (-1, -1))


def test_enhanced_reward_fixes_order_but_keeps_basket_checks():
    from shopgraph.reward.curriculum import curriculum_reward
    from shopgraph.reward.scorer import score_trace

    products = [
        {"product_id": "b", "shop_id": "same", "title": "boots"},
        {"product_id": "a", "shop_id": "same", "title": "hat"},
    ]
    task = {
        "task_type": "shop",
        "reward": [
            {"product_id": "a", "title": ["hat"]},
            {"product_id": "b", "title": ["boots"]},
        ],
    }
    trace = {
        "selected_product_ids": ["b", "a"],
        "actions": [{"tool": "view_product_information", "result": products}],
    }

    def similarity(left, right):
        return float(left == right)

    assert not score_trace(trace, task, title_similarity=similarity).success
    enhanced = score_trace(trace, task, title_similarity=similarity, order_independent=True)
    assert enhanced.success
    assert enhanced.scoring_version == "shopgraph-reward-v3-matching"
    import pytest

    assert curriculum_reward(
        trace, task, enhanced.model_dump(), "SUM", order_independent=True
    ) == pytest.approx(1.6)
    products[0]["shop_id"] = "other"
    assert not score_trace(trace, task, title_similarity=similarity, order_independent=True).success
