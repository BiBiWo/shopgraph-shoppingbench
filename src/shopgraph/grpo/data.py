from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..collection import openai_messages
from ..dataset import stable_task_id
from ..report import load_jsonl
from ..reward import score_trace
from ..tools import openai_tool_schemas
from .core import group_advantages


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows),
        encoding="utf-8",
    )


def prepare_grpo_artifacts(
    *,
    dataset: Path,
    trace_files: list[Path],
    output_dir: Path,
    protected_datasets: list[Path],
) -> dict:
    """Score repeated Product rollouts and keep only reward-varying task groups."""

    rows = load_jsonl(dataset)
    by_id = {
        str(row.get("task_id") or stable_task_id(row["query"], "product")): row for row in rows
    }
    protected_ids = {
        str(row.get("task_id") or stable_task_id(row["query"], "product"))
        for path in protected_datasets
        for row in load_jsonl(path)
    }
    overlap = sorted(set(by_id) & protected_ids)
    if overlap:
        raise ValueError(f"GRPO source overlaps protected datasets: {overlap[:10]}")

    rollouts = []
    for path in trace_files:
        for trace in load_jsonl(path):
            task_id = str(trace.get("task_id") or stable_task_id(trace["query"], "product"))
            if task_id not in by_id:
                raise ValueError(f"trace task is not present in GRPO source: {task_id}")
            detail = score_trace(trace, by_id[task_id]).model_dump()
            rollouts.append(
                {
                    "task_id": task_id,
                    "messages": openai_messages(trace),
                    "tools": openai_tool_schemas(),
                    "reward_detail": detail,
                    "metadata": {"source_trace": str(path.resolve())},
                }
            )

    selected, diagnostics = group_advantages(rollouts)
    selected_path = output_dir / "train.jsonl"
    all_path = output_dir / "scored-rollouts.jsonl"
    _write_jsonl(selected_path, selected)
    _write_jsonl(all_path, rollouts)
    metadata = {
        "schema_version": "shopgraph-grpo-data-v1",
        "source_dataset": str(dataset.resolve()),
        "trace_files": [str(path.resolve()) for path in trace_files],
        "diagnostics": diagnostics,
        "files": {
            "train": {
                "path": str(selected_path.resolve()),
                "sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
            },
            "scored_rollouts": {
                "path": str(all_path.resolve()),
                "sha256": hashlib.sha256(all_path.read_bytes()).hexdigest(),
            },
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
