import pytest

from shopgraph.experiments.stage2_reward import best_coverage, evidence_and_cost, stage2_reward


def item(pid, shop="a", price=10):
    return {"product_id": pid, "shop_id": shop, "title": pid, "price": price}


def test_one_to_one_and_budget():
    a, b = item("one"), item("two", "b")
    requirements = [{"product_id": x, "title": [x]} for x in ("one", "two")]

    def coverage(products, kind, **kw):
        return best_coverage(
            products, requirements, dict(task_type=kind, **kw), lambda x, y: float(x == y)
        )

    assert coverage([a, b], "shop") == 0.5
    assert coverage([b, a], "shop") == 0.5
    assert coverage([a, item("two")], "shop") == 1
    assert coverage([a], "shop") == 0.5
    voucher = {"budget": 15, "threshold": 18, "discount_type": "fixed", "face_value": 5}
    assert coverage([a, b], "voucher", voucher=voucher) == 1
    assert coverage([a, b], "voucher", voucher=dict(voucher, voucher_type="shop")) == 0.5
    assert coverage([a, b], "voucher", voucher=dict(voucher, face_value=4)) == 0.5
    assert coverage([a, item("two")], "voucher", voucher=dict(voucher, voucher_type="shop")) == 1


def test_guard_progress_repeat_and_success():
    a = item("one")
    s = {"tool": "find_product", "args": {"q": "one"}, "result": [a]}
    v = {"tool": "view_product_information", "result": [a]}
    bad = {"tool": "recommend_product", "result": {"action_guard_rejected": True}}
    trace = {"actions": [s, v, s, v], "selected_product_ids": ["one"]}
    good = {"success": True, "reward_valid": True}
    task = {"task_type": "product", "reward": {"product_id": "one"}}
    assert stage2_reward(trace, task, good, 6)["reward"] == pytest.approx(1.44)
    assert stage2_reward(trace, task, good, 8)["reward"] == pytest.approx(1.19)
    assert stage2_reward(trace, task, good, 10)["reward"] == 1
    assert evidence_and_cost({"actions": [s, v, bad, bad]})[1] == 0.15
    assert not evidence_and_cost({"actions": [s, dict(v, result=[])]})[0]
    assert not evidence_and_cost({"actions": [v]})[0]
    assert evidence_and_cost({"actions": [s, dict(s, result=[item("other")])]})[1] == 0
    with pytest.raises(ValueError):
        stage2_reward(trace, task, dict(good, reward_valid=False), 6)
