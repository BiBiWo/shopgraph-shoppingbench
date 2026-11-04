import json

import pytest

from shopgraph.dataset import (
    build_product_seed_dataset,
    build_product_task_splits,
    build_split_manifest,
    stable_task_id,
)


def _write(path, queries):
    path.write_text(
        "".join(json.dumps({"query": query}) + "\n" for query in queries), encoding="utf-8"
    )


def test_stable_task_id_is_content_based():
    assert stable_task_id("same query", "product") == stable_task_id("same query", "product")
    assert stable_task_id("same query", "product") != stable_task_id("same query", "shop")


def test_manifest_rejects_cross_split_overlap(tmp_path):
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    _write(train, ["shared"])
    _write(test, ["shared"])

    with pytest.raises(ValueError, match="split overlap"):
        build_split_manifest({"train": train, "test": test}, "product")


def test_manifest_records_hash_and_rows(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    _write(train, ["one", "two"])
    _write(validation, ["three"])

    manifest = build_split_manifest(
        {"train": train, "validation": validation}, "product"
    )

    assert manifest["datasets"]["train"]["rows"] == 2
    assert len(manifest["datasets"]["train"]["sha256"]) == 64


def test_seed_dataset_excludes_protected_product_ids(tmp_path):
    documents = tmp_path / "documents.jsonl"
    protected = tmp_path / "test.jsonl"
    output = tmp_path / "seed.jsonl"
    documents.write_text(
        "\n".join(
            json.dumps(
                {"product": {"product_id": product_id, "title": title}}
            )
            for product_id, title in [("blocked", "Blocked"), ("safe", "Safe Product")]
        )
        + "\n",
        encoding="utf-8",
    )
    protected.write_text(
        json.dumps({"query": "test", "reward": {"product_id": "blocked"}}) + "\n",
        encoding="utf-8",
    )

    summary = build_product_seed_dataset(
        documents=documents,
        output=output,
        protected_datasets=[protected],
        limit=1,
    )

    assert summary["rows"] == 1
    assert json.loads(output.read_text())["reward"]["product_id"] == "safe"


def test_product_splits_are_deterministic_and_disjoint(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "".join(
            json.dumps({"product": {"product_id": str(index), "title": f"Product {index}"}})
            + "\n"
            for index in range(20)
        ),
        encoding="utf-8",
    )
    first = build_product_task_splits(
        documents=documents,
        output_dir=tmp_path / "first",
        protected_datasets=[],
        split_sizes={"train": 4, "validation": 2, "evaluation": 3},
        seed=7,
    )
    second = build_product_task_splits(
        documents=documents,
        output_dir=tmp_path / "second",
        protected_datasets=[],
        split_sizes={"train": 4, "validation": 2, "evaluation": 3},
        seed=7,
    )
    first_ids = {
        role: dataset["task_ids"] for role, dataset in first["datasets"].items()
    }
    second_ids = {
        role: dataset["task_ids"] for role, dataset in second["datasets"].items()
    }
    assert first_ids == second_ids
    assert sum(len(ids) for ids in first_ids.values()) == len(
        {task_id for ids in first_ids.values() for task_id in ids}
    )
