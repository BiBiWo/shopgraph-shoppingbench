import json

from shopgraph.local_rollout import (
    completed_samples,
    parse_tool_call,
    row_task_id,
    write_official_rollouts,
)


def test_parse_qwen_tool_call():
    call = parse_tool_call(
        '<tool_call>{"name":"find_product","arguments":{"q":"blue shoes"}}</tool_call>'
    )
    assert call == {"name": "find_product", "arguments": {"q": "blue shoes"}}


def test_rejects_non_tool_text():
    assert parse_tool_call("I would search for shoes") is None


def test_resume_counts_and_official_export(tmp_path):
    traces = tmp_path / "traces.jsonl"
    rows = [
        {"task_id": "a", "query": "q1", "selected_product_ids": ["11"], "status": "success"},
        {"task_id": "a", "query": "q1", "selected_product_ids": ["11"], "status": "success"},
        {"task_id": "b", "query": "q2", "selected_product_ids": [], "status": "failure"},
    ]
    traces.write_text("".join(json.dumps(row) + "\n" for row in rows))

    assert completed_samples(traces) == {"a": 2, "b": 1}
    official = tmp_path / "official.jsonl"
    write_official_rollouts(traces, official)
    exported = [json.loads(line) for line in official.read_text().splitlines()]
    assert exported[0][0]["completion"]["message"]["tool_call"][0]["name"] == "recommend_product"
    assert len(exported[2]) == 1


def test_resume_ignores_an_interrupted_jsonl_record(tmp_path):
    traces = tmp_path / "traces.jsonl"
    traces.write_text('{"task_id":"ok"}\n{"task_id":\n', encoding="utf-8")

    assert completed_samples(traces) == {"ok": 1}


def test_official_rows_get_stable_distinct_task_ids():
    first = {"query": "find blue shoes"}
    second = {"query": "find red shoes"}
    assert row_task_id(first) == row_task_id(first)
    assert row_task_id(first) != row_task_id(second)


def test_task_ids_separate_task_types():
    assert row_task_id({"query": "same", "task_type": "shop"}) != row_task_id(
        {"query": "same", "task_type": "voucher"}
    )
