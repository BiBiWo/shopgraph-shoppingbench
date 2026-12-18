import json

import pytest

from shopgraph.data.collection import acceptance_reasons, build_sft_artifacts, label_trace
from shopgraph.data.dataset import stable_task_id


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _successful_trace(query="find exact product"):
    task_id = stable_task_id(query, "product")
    return {
        "task_id": task_id,
        "query": query,
        "task_type": "product",
        "system_prompt": "teacher system prompt\nConstraint ledger:\n{}",
        "teacher_model": "deepseek-chat",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": ["p1"],
        "repeat_count": 0,
        "step_count": 3,
        "actions": [
            {"tool": "find_product", "result": [{"product_id": "p1"}]},
            {"tool": "view_product_information", "result": [{"product_id": "p1"}]},
        ],
        "messages": [
            {"type": "human", "content": query},
            {
                "type": "ai",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "find_product", "args": {"q": "exact"}}],
            },
            {
                "type": "tool",
                "content": "[]",
                "tool_call_id": "c1",
                "name": "find_product",
            },
        ],
    }


def test_label_and_accept_strict_gold_match():
    trace = label_trace(_successful_trace(), {"reward": {"product_id": "p1"}})
    assert trace["gold_match"] is True
    assert acceptance_reasons(trace) == []


def test_build_sft_artifacts_converts_messages(tmp_path):
    query = "find exact product"
    dataset = tmp_path / "source.jsonl"
    traces = tmp_path / "traces.jsonl"
    _write_jsonl(dataset, [{"query": query, "reward": {"product_id": "p1"}}])
    _write_jsonl(traces, [_successful_trace(query)])

    summary = build_sft_artifacts(
        dataset=dataset,
        traces=traces,
        output_dir=tmp_path / "sft",
        task_type="product",
        protected_datasets=[],
        validation_ratio=0,
    )

    assert summary["accepted"] == 1
    row = json.loads((tmp_path / "sft/train.jsonl").read_text())
    assert row["messages"][0] == {
        "role": "system",
        "content": "teacher system prompt\nConstraint ledger:\n{}",
    }
    assert row["messages"][2]["tool_calls"][0]["function"]["name"] == "find_product"
    assert row["tools"][0]["function"]["name"] == "find_product"
    assert row["metadata"]["teacher_model"] == "deepseek-chat"


def test_build_sft_artifacts_rejects_protected_overlap(tmp_path):
    query = "do not train on me"
    source = tmp_path / "source.jsonl"
    protected = tmp_path / "test.jsonl"
    traces = tmp_path / "traces.jsonl"
    _write_jsonl(source, [{"query": query, "reward": {"product_id": "p1"}}])
    _write_jsonl(protected, [{"query": query, "reward": {"product_id": "p1"}}])
    _write_jsonl(traces, [_successful_trace(query)])

    with pytest.raises(ValueError, match="overlaps protected"):
        build_sft_artifacts(
            dataset=source,
            traces=traces,
            output_dir=tmp_path / "sft",
            task_type="product",
            protected_datasets=[protected],
        )


def test_build_sft_artifacts_rejects_same_product_with_different_query(tmp_path):
    source = tmp_path / "source.jsonl"
    protected = tmp_path / "test.jsonl"
    traces = tmp_path / "traces.jsonl"
    _write_jsonl(source, [{"query": "training wording", "reward": {"product_id": "p1"}}])
    _write_jsonl(protected, [{"query": "held-out wording", "reward": {"product_id": "p1"}}])
    _write_jsonl(traces, [_successful_trace("training wording")])

    with pytest.raises(ValueError, match="overlaps protected"):
        build_sft_artifacts(
            dataset=source,
            traces=traces,
            output_dir=tmp_path / "sft",
            task_type="product",
            protected_datasets=[protected],
        )


def test_successful_retry_wins_over_prior_error(tmp_path):
    query = "find exact product"
    dataset = tmp_path / "source.jsonl"
    traces = tmp_path / "traces.jsonl"
    failed = {
        "task_id": stable_task_id(query, "product"),
        "query": query,
        "status": "error",
        "error": {"type": "OpenAITimeoutError"},
    }
    _write_jsonl(dataset, [{"query": query, "reward": {"product_id": "p1"}}])
    _write_jsonl(traces, [failed, _successful_trace(query)])

    summary = build_sft_artifacts(
        dataset=dataset,
        traces=traces,
        output_dir=tmp_path / "sft",
        task_type="product",
        protected_datasets=[],
        validation_ratio=0,
    )

    assert summary["accepted"] == 1
    assert summary["rejected"] == 0
    assert summary["duplicate_attempts"] == 1


def test_sft_accepts_a_rule_matching_alternative_product(tmp_path):
    query = "find matching product"
    dataset = tmp_path / "source.jsonl"
    traces = tmp_path / "traces.jsonl"
    trace = _successful_trace(query)
    trace["selected_product_ids"] = ["alternative"]
    trace["actions"][1]["result"] = [{"product_id": "alternative", "title": "Same Product"}]
    _write_jsonl(
        dataset, [{"query": query, "reward": {"product_id": "gold", "title": ["Same Product"]}}]
    )
    _write_jsonl(traces, [trace])

    summary = build_sft_artifacts(
        dataset=dataset,
        traces=traces,
        output_dir=tmp_path / "sft",
        task_type="product",
        protected_datasets=[],
        validation_ratio=0,
    )

    assert summary["accepted"] == 1
