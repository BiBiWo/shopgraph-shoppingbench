from shopgraph.domain import Candidate, IntentSpec, VoucherSpec
from shopgraph.verifier import verify_selection


def test_verifier_accepts_same_shop_purchase_under_discounted_budget():
    intent = IntentSpec(
        task_type="voucher",
        requested_count=2,
        same_shop=True,
        budget=100,
        voucher=VoucherSpec(
            voucher_type="shop",
            threshold=100,
            discount_type="fixed",
            face_value=20,
        ),
    )
    candidates = {
        "p1": Candidate(product_id="p1", shop_id="s1", price=60, inspected=True),
        "p2": Candidate(product_id="p2", shop_id="s1", price=55, inspected=True),
    }
    result = verify_selection(["p1", "p2"], intent, candidates)
    assert result.valid
    assert result.subtotal == 115
    assert result.total_after_discount == 95


def test_verifier_rejects_uninspected_cross_shop_products():
    intent = IntentSpec(task_type="shop", requested_count=2, same_shop=True)
    candidates = {
        "p1": Candidate(product_id="p1", shop_id="s1", price=10, inspected=True),
        "p2": Candidate(product_id="p2", shop_id="s2", price=20),
    }
    result = verify_selection(["p1", "p2"], intent, candidates)
    assert not result.valid
    assert any("same shop" in error for error in result.errors)
    assert any("inspect" in error for error in result.errors)
