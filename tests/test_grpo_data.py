import json

from shopgraph.data.dataset import stable_task_id
from shopgraph.training.grpo.data import prepare_grpo_artifacts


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


def test_curriculum_changes_only_training_reward_and_filters_invalid(tmp_path):
    query = "two products from the same shop"
    task_id = "shop-1"
    task = {
        "task_id": task_id,
        "query": query,
        "task_type": "shop",
        "reward": [{"product_id": "one"}, {"product_id": "two"}],
    }
    trace = _trace(query, "one")
    trace.update(task_id=task_id, selected_product_ids=["one", "two"])
    trace["actions"][1]["result"] = [
        {"product_id": "one", "shop_id": "A"},
        {"product_id": "two", "shop_id": "B"},
    ]
    missing = {**trace, "selected_product_ids": ["one"]}
    invalid = {**trace, "infrastructure_invalid": True}
    dataset, traces = tmp_path / "tasks.jsonl", tmp_path / "traces.jsonl"
    _write(dataset, [task])
    _write(traces, [trace, missing, invalid])

    for round_index, phase, kept in [(2, "SUM", 2), (4, "MACRO", 2), (5, "SUCCESS", 0)]:
        output = tmp_path / phase
        metadata = prepare_grpo_artifacts(
            dataset=dataset,
            trace_files=[traces],
            output_dir=output,
            protected_datasets=[],
            reward_round=round_index,
            reward_total_rounds=5,
        )
        assert metadata["reward_curriculum"]["phase"] == phase
        assert metadata["diagnostics"]["invalid_rollouts"] == 1
        assert metadata["diagnostics"]["selected_rollouts"] == kept
        scored = [
            json.loads(line) for line in (output / "scored-rollouts.jsonl").read_text().splitlines()
        ]
        assert not any(row["reward_detail"]["success"] for row in scored)
        if kept:
            assert scored[0]["reward_detail"]["reward"] > scored[1]["reward_detail"]["reward"]


def test_curriculum_round_boundaries():
    from shopgraph.reward.curriculum import reward_phase

    assert [reward_phase(i, 5) for i in range(1, 6)] == ["SUM", "SUM", "MACRO", "MACRO", "SUCCESS"]
