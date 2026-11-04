import json

import pytest

from shopgraph.constraint_tasks import (
    _price_constraint,
    _title_hint,
    build_constraint_tasks,
    build_retrieval_pool,
)


def _product(index: int) -> dict:
    return {
        "product_id": f"pid-{index}",
        "title": f"Brand Product {index} Useful Device",
        "price": 100 + index,
        "service": ["freeShipping", "COD"],
        "sku_options": {"1": {"color_family": f"blue-{index}"}},
        "attributes": {
            "brand": [f"brand-{index}"],
            "material": ["steel"],
        },
    }


def test_constraint_tasks_are_deterministic_balanced_and_protected(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "".join(json.dumps({"product": _product(index)}) + "\n" for index in range(40)),
        encoding="utf-8",
    )
    protected = tmp_path / "protected.jsonl"
    protected.write_text(
        json.dumps({"query": "held out", "reward": {"product_id": "pid-0"}}) + "\n",
        encoding="utf-8",
    )
    counts = {"easy": 2, "medium": 2, "hard": 2}
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    summary = build_constraint_tasks(
        documents=documents,
        output=first,
        protected_datasets=[protected],
        difficulty_counts=counts,
        seed=7,
    )
    build_constraint_tasks(
        documents=documents,
        output=second,
        protected_datasets=[protected],
        difficulty_counts=counts,
        seed=7,
    )

    rows = [json.loads(line) for line in first.read_text().splitlines()]
    assert first.read_text() == second.read_text()
    assert json.loads(first.with_suffix(".metadata.json").read_text())["sha256"] == summary[
        "sha256"
    ]
    assert summary["difficulty_counts"] == counts
    assert len({row["task_id"] for row in rows}) == 6
    assert len({row["query"].split()[0] for row in rows}) > 1
    assert len({row["reward"]["product_id"] for row in rows}) == 6
    assert all(row["reward"]["product_id"] != "pid-0" for row in rows)
    for row in rows:
        assert row["constraint_count"] == {"easy": 1, "medium": 2, "hard": 3}[
            row["difficulty"]
        ]
        assert row["reward"]["title"][0].casefold() not in row["query"].casefold()
        assert row["reward"]["product_id"] not in row["query"]


def test_title_hint_supports_unicode_without_a_generic_fallback():
    assert _title_hint("儿童透气运动鞋蓝色款") == "儿童透气运动鞋蓝色"
    assert _title_hint("🔥 新款 儿童 运动鞋 蓝色") == "新款 儿童 运动鞋"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("less than", [0, 120]),
        ("greater than", [80, None]),
        ("between", [80, 120]),
    ],
)
def test_price_constraints_cover_all_supported_modes(mode, expected):
    class FixedChoice:
        def choice(self, _values):
            return mode

    _, payload, _ = _price_constraint(100, FixedChoice())
    assert payload["price"][mode] == expected


def test_constraint_tasks_can_require_search_reachability(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "".join(json.dumps({"product": _product(index)}) + "\n" for index in range(20)),
        encoding="utf-8",
    )
    calls = []

    def retrieve(query, page):
        calls.append((query, page))
        return [{"product_id": f"pid-{index}"} for index in range(20)]

    output = tmp_path / "tasks.jsonl"
    summary = build_constraint_tasks(
        documents=documents,
        output=output,
        protected_datasets=[],
        difficulty_counts={"easy": 1, "medium": 1, "hard": 1},
        retriever=retrieve,
        search_pages=2,
    )

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert summary["retrieval_checked"] is True
    assert calls
    assert all(row["retrieval_check"]["target_found"] is True for row in rows)
    assert all(row["retrieval_check"]["matched_page"] == 1 for row in rows)
    assert {row["retrieval_check"]["query"] for row in rows} == {
        row["query"] for row in rows
    }
    assert all(page == 1 for _, page in calls)
    assert summary["search_requests"] == 3


def test_retrieval_failures_are_cached_across_difficulties(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "".join(json.dumps({"product": _product(index)}) + "\n" for index in range(20)),
        encoding="utf-8",
    )
    calls = []

    def retrieve(query, page):
        calls.append((query, page))
        return [{"product_id": "pid-0"}]

    with pytest.raises(ValueError, match="not enough eligible products"):
        build_constraint_tasks(
            documents=documents,
            output=tmp_path / "tasks.jsonl",
            protected_datasets=[],
            difficulty_counts={"easy": 1, "medium": 1, "hard": 1},
            retriever=retrieve,
            search_pages=2,
        )

    # Every distinct final query is checked once; easy/medium/hard are different queries.
    assert len(calls) == len(set(calls))


def test_retrieval_pool_resumes_and_drives_task_generation(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "".join(json.dumps({"product": _product(index)}) + "\n" for index in range(20)),
        encoding="utf-8",
    )

    def retrieve(_query, _page):
        return [{"product_id": f"pid-{index}"} for index in range(20)]

    pool = tmp_path / "pool.jsonl"
    build_retrieval_pool(
        documents=documents,
        output=pool,
        protected_datasets=[],
        target=2,
        retriever=retrieve,
        workers=2,
    )
    summary = build_retrieval_pool(
        documents=documents,
        output=pool,
        protected_datasets=[],
        target=3,
        retriever=retrieve,
        workers=2,
        resume=True,
    )
    assert summary["accepted"] == 3

    tasks = tmp_path / "tasks.jsonl"
    task_summary = build_constraint_tasks(
        documents=documents,
        output=tasks,
        protected_datasets=[],
        difficulty_counts={"easy": 1, "medium": 1, "hard": 1},
        retrieval_pool=pool,
        retriever=retrieve,
    )
    rows = [json.loads(line) for line in tasks.read_text().splitlines()]
    assert task_summary["retrieval_checked"] is True
    assert all(row["retrieval_check"]["target_found"] for row in rows)
    assert all("candidate_retrieval_check" in row for row in rows)


def test_constraint_tasks_reject_an_empty_request(tmp_path):
    documents = tmp_path / "documents.jsonl"
    documents.write_text(json.dumps({"product": _product(1)}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="at least one task"):
        build_constraint_tasks(
            documents=documents,
            output=tmp_path / "tasks.jsonl",
            protected_datasets=[],
            difficulty_counts={"easy": 0, "medium": 0, "hard": 0},
        )
