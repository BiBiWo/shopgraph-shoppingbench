import json

from shopgraph.synthesis import (
    ShoppingBenchSynthesisBuilder,
    load_catalog_products,
    retrieval_targets,
)


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_hardens_official_rows_and_rejects_test_leakage(tmp_path):
    protected = tmp_path / "official-test.jsonl"
    raw = tmp_path / "raw.jsonl"
    _jsonl(protected, [{"query": "held out", "reward": {"product_id": "test-id"}}])
    _jsonl(
        raw,
        [
            {"query": "find safe shoes", "reward": {"product_id": "safe-id"}},
            {"query": "find held-out shoes", "reward": {"product_id": "test-id"}},
        ],
    )
    builder = ShoppingBenchSynthesisBuilder(
        task_type="product",
        protected_datasets=[protected],
        generator_model="deepseek-chat",
        retrieval_check=lambda row: "safe" in row["query"],
        consistency_check=lambda _row: True,
    )

    summary = builder.build(raw=raw, output_dir=tmp_path / "out")

    assert summary["accepted"] == 1
    assert summary["rejected"] == 1
    accepted = json.loads((tmp_path / "out/accepted.jsonl").read_text())
    assert accepted["source"] == "shoppingbench-run_synthesize+hardened-v1"
    assert accepted["checks"]["retrieval"] is True
    rejected = json.loads((tmp_path / "out/rejected.jsonl").read_text())
    assert "protected_product_overlap" in rejected["reasons"]


def test_validates_shop_and_voucher_facts_and_resume(tmp_path):
    catalog = {
        "101": {"product_id": "101", "shop_id": "s1", "price": 60},
        "102": {"product_id": "102", "shop_id": "s1", "price": 55},
        "103": {"product_id": "103", "shop_id": "s2", "price": 20},
    }
    shop_raw = tmp_path / "shop.jsonl"
    _jsonl(
        shop_raw,
        [
            {"query": "same shop", "reward": [{"product_id": "101"}, {"product_id": "102"}]},
            {"query": "wrong shop", "reward": [{"product_id": "101"}, {"product_id": "103"}]},
        ],
    )
    shop = ShoppingBenchSynthesisBuilder(
        task_type="shop", generator_model="ds", product_lookup=catalog.get
    )
    first = shop.build(raw=shop_raw, output_dir=tmp_path / "shop-out")
    second = shop.build(raw=shop_raw, output_dir=tmp_path / "shop-out", resume=True)
    assert first["accepted"] == second["accepted"] == 1
    assert first["rejected"] == second["rejected"] == 1

    voucher_raw = tmp_path / "voucher.jsonl"
    _jsonl(
        voucher_raw,
        [
            {
                "query": "use a shop voucher",
                "reward": [{"product_id": "101"}, {"product_id": "102"}],
                "voucher": {
                    "voucher_type": "shop",
                    "threshold": 100,
                    "discount_type": "fixed",
                    "face_value": 15,
                    "price_after_voucher": 100,
                    "budget": 105,
                },
            }
        ],
    )
    voucher = ShoppingBenchSynthesisBuilder(
        task_type="voucher", generator_model="ds", product_lookup=catalog.get
    )
    summary = voucher.build(raw=voucher_raw, output_dir=tmp_path / "voucher-out")
    assert summary["accepted"] == 1
    assert summary["rejected"] == 0


def test_strict_synthesis_requires_catalog_and_retrieval_checks(tmp_path):
    raw = tmp_path / "raw.jsonl"
    _jsonl(raw, [{"query": "find shoes", "reward": {"product_id": "p1"}}])
    builder = ShoppingBenchSynthesisBuilder(
        task_type="product", generator_model="ds", strict=True
    )

    summary = builder.build(raw=raw, output_dir=tmp_path / "out")

    assert summary["accepted"] == 0
    rejected = json.loads((tmp_path / "out/rejected.jsonl").read_text())
    assert "catalog_check_required" in rejected["reasons"]
    assert "retrieval_check_required" in rejected["reasons"]


def test_catalog_constraints_are_validated(tmp_path):
    raw = tmp_path / "raw.jsonl"
    _jsonl(
        raw,
        [
            {
                "query": "find blue shoes",
                "reward": {
                    "product_id": "p1",
                    "attributes": [{"color": ["red"]}],
                },
            }
        ],
    )
    builder = ShoppingBenchSynthesisBuilder(
        task_type="product",
        generator_model="ds",
        product_lookup=lambda _product_id: {
            "product_id": "p1",
            "title": "shoes",
            "attributes": {"color": ["blue"]},
        },
    )

    summary = builder.build(raw=raw, output_dir=tmp_path / "out")

    assert summary["accepted"] == 0
    rejected = json.loads((tmp_path / "out/rejected.jsonl").read_text())
    assert "reward_attribute_mismatch" in rejected["reasons"]


def test_resume_rejects_same_query_with_a_changed_label(tmp_path):
    raw = tmp_path / "raw.jsonl"
    _jsonl(raw, [{"query": "same query", "reward": {"product_id": "p1"}}])
    builder = ShoppingBenchSynthesisBuilder(task_type="product", generator_model="ds")
    builder.build(raw=raw, output_dir=tmp_path / "out")
    _jsonl(raw, [{"query": "same query", "reward": {"product_id": "p2"}}])

    summary = builder.build(raw=raw, output_dir=tmp_path / "out", resume=True)

    assert summary["accepted"] == 1
    assert summary["rejected"] == 1
    assert summary["rejection_reasons"]["task_label_conflict"] == 1


def test_loads_only_requested_products_from_catalog(tmp_path):
    documents = tmp_path / "documents.jsonl"
    _jsonl(
        documents,
        [
            {"product": {"product_id": "p1", "price": 10}},
            {"product": {"product_id": "p2", "price": 20}},
        ],
    )

    products = load_catalog_products(documents, {"p2"})

    assert products == {"p2": {"product_id": "p2", "price": 20}}


def test_multi_product_retrieval_is_decomposed_by_reward_title():
    row = {
        "query": "buy a phone and case from one shop",
        "reward": [
            {"product_id": "p1", "title": ["Brand Phone Model X Black"]},
            {"product_id": "p2", "title": ["Protective Case Model X Blue"]},
        ],
    }

    assert retrieval_targets(row, "shop") == [
        ("Brand Phone Model X Black", {"p1"}),
        ("Protective Case Model X Blue", {"p2"}),
    ]
    assert retrieval_targets(row, "product") == [
        ("buy a phone and case from one shop", {"p1", "p2"})
    ]
