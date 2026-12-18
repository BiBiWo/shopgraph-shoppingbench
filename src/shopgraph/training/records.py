"""Run manifests, interrupted JSONL reads and paired evaluation summaries."""

import hashlib
import json
import time
from pathlib import Path

from shopgraph.reward.scorer import score_trace


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def saved_traces(path):
    """A deadline may interrupt only the final append; never accept earlier corruption."""
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if any(value.strip() for value in lines[index + 1 :]):
                raise ValueError("corrupt trajectory before final append") from None
            path.with_suffix(".interrupted-append").write_bytes(line)
    return rows


def write_manifest(args, started, deadline):
    manifest = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "protected"
    }
    manifest.update(
        started=started,
        deadline=deadline,
        initial_evaluation=False,
        input_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [args.tasks, args.evaluation, args.old_sft, *args.protected]
            if p is not None
        },
        target_unique_tasks=52,
        target_main_trajectories=240,
    )
    manifest["code_sha256"] = {
        str(p.relative_to(Path(__file__).resolve().parent.parent)): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in Path(__file__).resolve().parent.parent.rglob("*.py")
    }
    manifest["initial_adapter_sha256"] = hashlib.sha256(
        (args.adapter_path / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    write_json(args.output_dir / "reports/manifest.json", manifest)


def write_summary(root, evaluation, pool, adapter, started):
    final_file = root / "eval/final/traces.jsonl"
    results = []
    eval_tasks = {r["task_id"]: r for r in evaluation}
    if final_file.exists():
        for trace in saved_traces(final_file):
            enhanced = score_trace(
                trace, eval_tasks[trace["task_id"]], order_independent=True
            ).model_dump()
            results.append(
                {
                    "task_id": trace["task_id"],
                    "task_type": trace["task_type"],
                    "original": trace["reward_detail"],
                    "enhanced": enhanced,
                }
            )
    write_rows(root / "reports/final-paired-scores.jsonl", results)
    saved = [
        r for p in (root / "trajectories").glob("round-*/traces.jsonl") for r in saved_traces(p)
    ]
    updates = {
        str(p.relative_to(root)): json.loads(p.read_text())
        for p in (root / "checkpoints").glob("*/training.json")
    }
    for field, path in [
        ("teacher_attempts", root / "teacher/trajectories/started.jsonl"),
        ("branch_attempts", root / "credit/attempts.jsonl"),
    ]:
        if path.exists():
            for tid in {r["task_id"] for r in saved_traces(path)}:
                if tid in pool.state["tasks"]:
                    pool.state["tasks"][tid][field] = 1
    pool.save()
    write_json(
        root / "reports/RESULT.json",
        {
            "adapter": str(adapter),
            "evaluated": len(results),
            "planned_evaluation": len(evaluation),
            "original_success": sum(r["original"]["success"] for r in results),
            "enhanced_success": sum(r["enhanced"]["success"] for r in results),
            "invalid": sum(not r["enhanced"]["reward_valid"] for r in results),
            "wall_seconds": time.time() - started,
            "initial_evaluation": False,
            "saved_main_trajectories": len(saved),
            "distinct_sampled_training_tasks": len({t["task_id"] for t in saved}),
            "updates": updates,
            "comparison_note": "Historical scores remain reference only when harness/scorer differs.",
        },
    )
