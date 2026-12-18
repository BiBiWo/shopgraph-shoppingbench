import json

from shopgraph.taskbank_cleaning import clean_taskbank


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_cleans_four_hard_conditions_and_keeps_soft_annotations(tmp_path):
    documents = tmp_path / "documents.jsonl"
    _jsonl(
        documents,
        [
            {
                "product": {
                    "product_id": "p1",
                    "title": "Red Shoe",
                    "shop_id": "s1",
                    "price": 60,
                    "attributes": {"color": ["red"]},
                }
            },
            {"product": {"product_id": "p2", "title": "Blue Hat", "shop_id": "s1", "price": 55}},
            {"product": {"product_id": "p3", "title": "Green Bag", "shop_id": "s2", "price": 50}},
        ],
    )
    protected = tmp_path / "official.jsonl"
    _jsonl(protected, [{"query": "held", "reward": {"product_id": "p3"}}])
    product, voucher, shop = (tmp_path / f"{kind}.jsonl" for kind in ("product", "voucher", "shop"))
    _jsonl(
        product,
        [
            {
                "query": "Find Red Shoe",
                "reward": {"product_id": "p1", "attributes": [{"color": ["red"]}]},
            },
            {"query": "missing", "reward": {"product_id": "gone"}},
            {"query": "held", "reward": {"product_id": "p3"}},
        ],
    )
    _jsonl(
        voucher,
        [
            {
                "query": "voucher",
                "reward": [{"product_id": "p2"}],
                "voucher": {
                    "voucher_type": "platform",
                    "threshold": 10,
                    "discount_type": "fixed",
                    "face_value": 6,
                    "discount": None,
                    "cap": None,
                    "price_after_voucher": 49,
                    "budget": 50,
                },
            }
        ],
    )
    _jsonl(shop, [{"query": "bad shop", "reward": [{"product_id": "p1"}, {"product_id": "p3"}]}])

    summary = clean_taskbank(
        inputs={"product": product, "voucher": voucher, "shop": shop},
        documents=documents,
        protected_datasets=[protected],
        output_dir=tmp_path / "out",
    )

    assert summary["hard_cleaning"]["accepted_rows"] == 2
    assert summary["hard_cleaning"]["reason_counts"]["product_missing_from_catalog"] == 1
    assert summary["hard_cleaning"]["reason_counts"]["protected_product_overlap"] == 2
    assert summary["soft_annotations"]["full_title_leak"] == 1
    assert sum(part["rows"] for part in summary["splits"].values()) == 2
