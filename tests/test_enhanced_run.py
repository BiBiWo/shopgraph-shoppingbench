import pytest

from shopgraph.training.pipeline import training_order


def task(i):
    return {
        "task_id": str(i),
        "task_type": ["product", "shop", "voucher"][i % 3],
        "query": str(i),
        "reward": {"product_id": "p" + str(i)},
    }


def test_new_task_order_is_balanced_and_excludes_test_products():
    tasks = [task(i) for i in range(60)]
    ordered = training_order(tasks, [task(100)])
    assert ordered == training_order(tasks, [task(100)])
    assert len({r["task_id"] for r in ordered[:52]}) == 52
    assert [r["task_type"] for r in ordered[:3]] == ["product", "shop", "voucher"]
    protected = task(100)
    protected["reward"]["product_id"] = "p0"
    with pytest.raises(ValueError, match="leakage"):
        training_order(tasks, [protected])


def test_chunked_log_probs_preserve_gradients():
    torch = pytest.importorskip("torch")
    from shopgraph.training.grpo.core import token_log_probs

    logits = torch.randn(1, 132, 9, requires_grad=True)
    ids = torch.randint(0, 9, (1, 132))
    expected = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    actual = token_log_probs(logits, ids)
    assert torch.allclose(actual, expected, atol=1e-6)
    first = torch.autograd.grad(actual.sum(), logits, retain_graph=True)[0]
    second = torch.autograd.grad(expected.sum(), logits)[0]
    assert torch.allclose(first, second, atol=1e-6)


def test_behavior_log_probs_match_huggingface_repetition_processor():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from shopgraph.training.grpo.core import token_log_probs

    torch.manual_seed(42)
    logits = torch.randn(2, 132, 9, requires_grad=True)
    ids = torch.randint(0, 9, (2, 132))
    penalties = torch.tensor([1.05, 1.2])
    expected = []
    for batch in range(2):
        processor = transformers.RepetitionPenaltyLogitsProcessor(float(penalties[batch]))
        values = []
        for position in range(131):
            # HF's inference scatter gives duplicated source indices duplicate gradients.
            # Deduplication preserves its forward values and the intended once-per-token penalty.
            scores = processor(
                ids[batch, : position + 1].unique().unsqueeze(0),
                logits[batch : batch + 1, position].float(),
            )
            values.append(scores.log_softmax(-1)[0, ids[batch, position + 1]])
        expected.append(torch.stack(values))
    expected = torch.stack(expected)
    actual = token_log_probs(logits, ids, repetition_penalty=penalties)
    assert torch.allclose(actual, expected, atol=1e-6)
    first = torch.autograd.grad(actual.sum(), logits, retain_graph=True)[0]
    second = torch.autograd.grad(expected.sum(), logits)[0]
    assert torch.allclose(first, second, atol=1e-6)


def test_only_inflight_partial_append_can_be_excluded(tmp_path):
    from shopgraph.training.records import saved_traces

    path = tmp_path / "traces.jsonl"
    path.write_bytes(b'{"task_id":"a"}\n{"task_id":')
    assert saved_traces(path) == [{"task_id": "a"}]
    assert path.with_suffix(".interrupted-append").exists()
    path.write_bytes(b'broken\n{"task_id":"a"}\n')
    with pytest.raises(ValueError, match="before final append"):
        saved_traces(path)


def test_stage_failure_stops_instead_of_silently_using_old_adapter(tmp_path):
    import json
    import time
    from types import SimpleNamespace

    from shopgraph.training.pipeline import Run

    run = Run(SimpleNamespace(output_dir=tmp_path, hours=6, adapter_path=tmp_path / "initial"))
    with pytest.raises(RuntimeError, match="stage broken failed"):
        run.command("json.tool", [tmp_path / "does-not-exist.json"], "broken", time.time() + 10)
    record = json.loads((tmp_path / "reports/stages.jsonl").read_text())
    assert record["exit_code"] != 0
    assert run.adapter == tmp_path / "initial"
    assert run.child is None


@pytest.mark.parametrize(
    ("use_teacher", "vary_rewards"), [(False, False), (False, True), (True, False)]
)
def test_five_cycle_orchestration_never_runs_initial_evaluation(
    tmp_path, monkeypatch, use_teacher, vary_rewards
):
    """Exercise scheduling/data boundaries with fake model processes, not a model-effect test."""
    import json
    from types import SimpleNamespace

    from shopgraph.training.pipeline import Run
    from shopgraph.training.records import write_rows

    if use_teacher:
        pytest.importorskip("transformers")
        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: None)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    training = inputs / "train.jsonl"
    evaluation = inputs / "eval.jsonl"
    old_sft = inputs / "sft.jsonl"
    protected = inputs / "protected.jsonl"
    write_rows(training, [task(i) for i in range(60)])
    write_rows(evaluation, [task(100)])
    write_rows(protected, [task(101)])
    write_rows(old_sft, [])
    adapter = inputs / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"test-only fixture")
    args = SimpleNamespace(
        output_dir=tmp_path / "run",
        hours=6,
        adapter_path=adapter,
        tasks=training,
        protected=[protected],
        evaluation=evaluation,
        old_sft=old_sft,
        model_path=inputs,
        max_length=32768,
        base_url="http://unused.example",
        teacher_config=inputs / "teacher.json",
    )
    if not use_teacher:
        args.teacher_config = args.old_sft = None
    run = Run(args)
    sampled, enqueued, auxiliary = [], [], []
    updated = []

    def update(module, arguments, name, deadline):
        assert module == "shopgraph.training.grpo.train"
        opts = {
            key: arguments[i + 1]
            for i, key in enumerate(arguments)
            if key in {"--adapter-path", "--reference-adapter-path", "--output-dir", "--data"}
        }
        assert opts["--adapter-path"] == (updated[-1] if updated else adapter)
        assert opts["--reference-adapter-path"] == adapter
        assert opts["--data"].stat().st_size
        final = opts["--output-dir"] / "final"
        final.mkdir(parents=True)
        (final / "adapter_model.safetensors").write_bytes(b"simulated update")
        updated.append(final)
        return True

    monkeypatch.setattr(run, "command", update)

    def sample(dataset, directory, count, group, deadline, temperature):
        sampled.append((directory.name, group, temperature))
        rows = []
        for row in map(json.loads, dataset.open()):
            for index in range(group):
                rows.append(
                    {
                        "task_id": row["task_id"],
                        "task_type": row["task_type"],
                        "messages": [],
                        "actions": [],
                        "selected_product_ids": [],
                        "reward_detail": {"reward_valid": True, "success": False},
                        "infrastructure_invalid": False,
                    }
                )
                if vary_rewards and index == 0 and row["task_type"] == "product":
                    rows[-1].update(
                        selected_product_ids=[row["reward"]["product_id"]],
                        actions=[
                            {"tool": "find_product", "result": [row["reward"]]},
                            {"tool": "view_product_information", "result": [row["reward"]]},
                        ],
                        status="success",
                        verifier_passed=True,
                        agent_completed=True,
                    )
        write_rows(directory / "traces.jsonl", rows)
        return True

    monkeypatch.setattr(run, "sample", sample)
    monkeypatch.setattr(run, "enqueue", lambda rows: enqueued.extend(r["task_id"] for r in rows))
    monkeypatch.setattr(run, "auxiliary", lambda *a: auxiliary.append(True))
    run.execute()
    assert len(sampled) == 6
    assert all(group == 4 and temperature == 1 for _, group, temperature in sampled[:5])
    assert sampled[-1] == ("final", 1, 0)
    assert auxiliary == ([True] if use_teacher else [])
    assert bool(enqueued) == use_teacher
    result = json.loads((run.root / "reports/RESULT.json").read_text())
    assert result["distinct_sampled_training_tasks"] == 52
    assert result["saved_main_trajectories"] == 240
    assert not result["initial_evaluation"]
    assert len(updated) == (5 if vary_rewards else 0)
    assert result["adapter"] == str(updated[-1] if updated else adapter)
    phases = [
        json.loads((run.root / f"data/scored-{i}/metadata.json").read_text())["reward_curriculum"][
            "phase"
        ]
        for i in range(1, 6)
    ]
    assert phases == ["SUM", "SUM", "MACRO", "MACRO", "SUCCESS"]


def test_training_subprocesses_expose_cli_entry_points(tmp_path, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    from shopgraph.training.pipeline import Run

    args = SimpleNamespace(
        output_dir=tmp_path,
        model_path=tmp_path / "model",
        hours=6,
        adapter_path=tmp_path / "initial",
        base_url="http://unused.example",
        max_length=32768,
        teacher_config=tmp_path / "teacher.json",
    )
    run = Run(args)
    calls = []

    def command(module, arguments, name, deadline):
        assert callable(import_module(module).main)
        calls.append(module)
        return False

    monkeypatch.setattr(run, "command", command)
    run.sample(tmp_path / "tasks", tmp_path / "samples", 12, 4, run.deadline, 1)
    run.update_policy(1, tmp_path, run.deadline)
    run.auxiliary(tmp_path / "sources", tmp_path / "tasks", None)
    run.aux_update("sft", tmp_path / "examples", run.deadline)
    assert calls == [
        "shopgraph.training.rollout",
        "shopgraph.training.grpo.train",
        "shopgraph.experiments.branch_run",
        "shopgraph.training.replay.auxiliary",
    ]
    assert run.adapter == args.adapter_path
