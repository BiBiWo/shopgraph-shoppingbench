import json

from shopgraph.dataset import stable_task_id
from shopgraph.grpo.data import prepare_grpo_artifacts


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _trace(query, selected):
    return {
        "task_id": stable_task_id(query, "product"),
        "query": query,
        "status": "success",
        "agent_completed": True,
        "verifier_passed": True,
        "selected_product_ids": [selected],
        "step_count": 2,
        "repeat_count": 0,
        "actions": [
            {"tool": "find_product", "result": []},
            {"tool": "view_product_information", "result": []},
        ],
        "messages": [{"type": "human", "content": query}],
    }


def test_prepare_grpo_keeps_only_reward_varying_groups(tmp_path):
    query = "find p1"
    dataset = tmp_path / "tasks.jsonl"
    traces = tmp_path / "traces.jsonl"
    _write(dataset, [{"query": query, "reward": {"product_id": "p1"}}])
    _write(traces, [_trace(query, "p1"), _trace(query, "wrong")])

    metadata = prepare_grpo_artifacts(
        dataset=dataset,
        trace_files=[traces],
        output_dir=tmp_path / "grpo",
        protected_datasets=[],
    )

    assert metadata["diagnostics"]["selected_groups"] == 1
    train = [json.loads(line) for line in (tmp_path / "grpo/train.jsonl").read_text().splitlines()]
    assert len(train) == 2
    assert {row["reward_detail"]["success"] for row in train} == {True, False}
    assert round(sum(row["advantage"] for row in train), 6) == 0
