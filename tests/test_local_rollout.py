import json

import pytest

from shopgraph.agent.actions import parse_tool_call
from shopgraph.training.rollout import (
    LocalShoppingAgent,
    completed_samples,
    prepare_rollout_output,
    row_task_id,
    write_official_rollouts,
)


def test_rollout_executes_read_only_batch_with_one_response_per_call(monkeypatch):
    class Client:
        def find_product(self, q):
            return [{"product_id": q, "title": q}]

        def view_product_information(self, product_ids):
            assert product_ids == "11"
            return [{"product_id": product_ids}]

    agent = LocalShoppingAgent(None, None, Client(), max_steps=4)

    def tool(name, arguments):
        return f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>"

    turns = iter(
        [
            tool("find_product", {"q": "11"}) + tool("find_product", {"q": "22"}),
            tool("find_product", {"q": "33"})
            + tool("view_product_information", {"product_ids": "33"})
            + tool("view_product_information", {"product_ids": "11"})
            + tool("find_product", {"q": "11"}),
            tool("recommend_product", {"product_ids": "11"}),
        ]
    )
    monkeypatch.setattr(agent, "_generate", lambda *args, **kwargs: next(turns))
    trace = agent.rollout({"query": "Find one product", "reward": {"product_id": "11"}})

    assert trace["reward_detail"]["success"]
    assert trace["step_count"] == 3
    assert [a["tool"] for a in trace["actions"]] == [
        "find_product",
        "find_product",
        "find_product",
        "view_product_information",
        "view_product_information",
        "find_product",
        "recommend_product",
    ]
    assert trace["actions"][3]["guard_rejected"]
    assert [m["tool_call_id"] for m in trace["messages"] if m["role"] == "tool"] == [
        call["id"] for m in trace["messages"] for call in m.get("tool_calls", [])
    ]


def test_rollout_rejects_terminal_and_search_in_same_turn(monkeypatch):
    agent = LocalShoppingAgent(None, None, None)
    monkeypatch.setattr(
        agent,
        "_generate",
        lambda *args, **kwargs: (
            '<tool_call>{"name":"find_product","arguments":{"q":"shoes"}}</tool_call>'
            '<tool_call>{"name":"recommend_product","arguments":{"product_ids":"11"}}</tool_call>'
        ),
    )
    trace = agent.rollout({"query": "Find shoes", "reward": {"product_id": "11"}})
    assert [a["tool"] for a in trace["actions"]] == ["invalid_tool_call"]
    assert trace["reward_detail"]["reward_valid"]
    assert not trace["agent_completed"]


def test_parse_qwen_tool_call():
    call = parse_tool_call(
        '<tool_call>{"name":"find_product","arguments":{"q":"blue shoes"}}</tool_call>'
    )
    assert call == {"name": "find_product", "arguments": {"q": "blue shoes"}}


def test_single_call_parser_never_silently_drops_the_rest_of_a_batch():
    text = '<tool_call>{"name":"find_product","arguments":{"q":"a"}}</tool_call>'
    assert parse_tool_call(text * 2) is None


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


def test_resume_checks_generation_config_before_append(tmp_path):
    path = tmp_path / "traces.jsonl"
    generation = LocalShoppingAgent(
        None, None, None, generation_policy="bounded-v1"
    ).generation_config(0, 1024)
    config = {"generation": generation, "model_path": "fixed-model"}
    assert not prepare_rollout_output(path, config, resume=False)
    original = json.dumps({"task_id": "a", "generation_config": generation}) + "\n"
    path.write_text(original)
    assert prepare_rollout_output(path, config, resume=True) == {"a": 1}
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_rollout_output(path, {**config, "model_path": "other-model"}, resume=True)
    with pytest.raises(ValueError, match="refusing to overwrite"):
        prepare_rollout_output(path, config, resume=False)
    assert path.read_text() == original


def test_bounded_resume_refuses_historical_rows_without_metadata(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text('{"task_id":"a"}\n')
    config = {"generation": {"policy": "bounded-v1"}}
    with pytest.raises(ValueError, match="no generation metadata"):
        prepare_rollout_output(path, config, resume=True)


def test_resume_refuses_truncated_or_unterminated_jsonl(tmp_path):
    path = tmp_path / "traces.jsonl"
    config = {"generation": {"policy": "bounded-v1"}}
    prepare_rollout_output(path, config, resume=False)
    path.write_text('{"task_id":')
    with pytest.raises(ValueError, match="incomplete record"):
        prepare_rollout_output(path, config, resume=True)
    path.write_text(json.dumps({"task_id": "a", "generation_config": config["generation"]}))
    with pytest.raises(ValueError, match="needs a newline"):
        prepare_rollout_output(path, config, resume=True)


@pytest.mark.parametrize("kind", ["shop", "voucher"])
def test_two_product_rollout_uses_only_basket_size_and_executes_both_searches(kind):
    class Catalog:
        def find_product(self, q):
            return [{"product_id": q, "shop_id": "seller", "price": 12}]

        def view_product_information(self, product_ids):
            return [{"product_id": pid} for pid in product_ids.split(",")]

    def call(name, **kwargs):
        payload = json.dumps({"name": name, "arguments": kwargs})
        return f"<tool_call>{payload}</tool_call>"

    turns = iter(
        [
            call("find_product", q="1") + call("find_product", q="2"),
            call("view_product_information", product_ids="1,2"),
            call("recommend_product", product_ids="1,2"),
        ]
    )
    task = {
        "query": "Find a shop selling pencils and paper.",
        "task_type": kind,
        "reward": [{"product_id": "1", "title": ["hidden-title"]}, {"product_id": "2"}],
    }
    if kind == "voucher":
        task["query"] += (
            "\nVoucher rules:\n1. All items.\n2. Total exceeds 10.\n3. Fixed discount of 4."
        )
    agent = LocalShoppingAgent(None, None, Catalog(), generation_policy="bounded-v1", max_steps=4)
    agent._generate = lambda *args, **kwargs: next(turns)
    trace = agent.rollout(task)
    assert trace["intent"]["requested_count"] == 2
    assert trace["selected_product_ids"] == ["1", "2"]
    assert "hidden-title" not in trace["messages"][0]["content"]
    assert [a["tool"] for a in trace["actions"]] == [
        "find_product",
        "find_product",
        "view_product_information",
        "recommend_product",
    ]
