from shopgraph.common.domain import Candidate, IntentSpec, ProductRequirement, VoucherSpec
from shopgraph.environment.verifier import verify_selection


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
    assert result.semantic_requirements_checked == 0
    assert any("same shop" in error for error in result.errors)
    assert any("inspect" in error for error in result.errors)


def test_verifier_checks_query_derived_product_evidence_without_gold_labels():
    intent = IntentSpec(
        task_type="product",
        requested_count=1,
        product_requirements=[
            ProductRequirement(
                required_terms=["running shoe", "Nike"],
                attributes={"color": ["red"]},
                sku_options=[{"size": "42"}],
                required_services=["freeShipping"],
                max_price_exclusive=100,
            )
        ],
    )
    wrong = Candidate(
        product_id="p1",
        title="Blue beach sandal",
        price=120,
        service=[],
        inspected=True,
        details={
            "attributes": {"color": ["blue"]},
            "sku_options": {"1": {"size": "41"}},
        },
    )

    result = verify_selection(["p1"], intent, {"p1": wrong})

    assert not result.valid
    assert result.semantic_requirements_checked == 1
    assert any("lacks required evidence" in error for error in result.errors)
    assert any("attribute 'color'" in error for error in result.errors)
    assert any("no matching SKU" in error for error in result.errors)
    assert any("freeShipping" in error for error in result.errors)
    assert any("must be below" in error for error in result.errors)
