from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shopgraph.data.collection import openai_messages
from shopgraph.data.dataset import stable_task_id
from shopgraph.environment.tools import openai_tool_schemas
from shopgraph.evaluation.report import load_jsonl
from shopgraph.reward.curriculum import curriculum_reward, reward_phase
from shopgraph.reward.scorer import gold_product_ids, score_trace
from shopgraph.training.grpo.core import group_advantages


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
    reward_round: int | None = None,
    reward_total_rounds: int | None = None,
    order_independent: bool = False,
    stage2_round: int | None = None,
) -> dict:
    """Score repeated rollouts and keep only reward-varying task groups."""

    if (reward_round is None) != (reward_total_rounds is None):
        raise ValueError("Provide both curriculum round and total rounds")
    phase = (
        reward_phase(reward_round, reward_total_rounds)
        if reward_round is not None and reward_total_rounds is not None
        else None
    )
    if stage2_round is not None:
        if phase or not order_independent or not 6 <= stage2_round <= 10:
            raise ValueError(
                "Stage II requires enhanced matching, rounds 6..10 and no other curriculum"
            )
        from shopgraph.experiments.stage2_reward import stage2_reward

    rows = load_jsonl(dataset)
    by_id = {
        str(
            row.get("task_id") or stable_task_id(row["query"], row.get("task_type") or "product")
        ): row
        for row in rows
    }
    if len(by_id) != len(rows):
        raise ValueError("duplicate GRPO task IDs")
    protected_ids = {
        str(row.get("task_id") or stable_task_id(row["query"], row.get("task_type") or "product"))
        for path in protected_datasets
        for row in load_jsonl(path)
    }
    overlap = sorted(set(by_id) & protected_ids)
    if overlap:
        raise ValueError(f"GRPO source overlaps protected datasets: {overlap[:10]}")
    if order_independent:
        protected_products = {
            product_id
            for path in protected_datasets
            for row in load_jsonl(path)
            for product_id in gold_product_ids(row)
        }
        product_overlap = sorted(
            {pid for row in rows for pid in gold_product_ids(row)} & protected_products
        )
        if product_overlap:
            raise ValueError(
                f"GRPO source shares protected target products: {product_overlap[:10]}"
            )

    rollouts = []
    for path in trace_files:
        for trace in load_jsonl(path):
            task_id = str(
                trace.get("task_id")
                or stable_task_id(trace["query"], trace.get("task_type") or "product")
            )
            if task_id not in by_id:
                raise ValueError(f"trace task is not present in GRPO source: {task_id}")
            legacy_detail = score_trace(trace, by_id[task_id]).model_dump()
            detail = (
                score_trace(trace, by_id[task_id], order_independent=True).model_dump()
                if order_independent
                else legacy_detail
            )
            rollout_metadata = {"source_trace": str(path.resolve())}
            if order_independent:
                rollout_metadata["legacy_reward_detail"] = legacy_detail
            if stage2_round is not None and detail["reward_valid"]:
                rollout_metadata["fixed_reward"] = detail["reward"]
                terms = stage2_reward(trace, by_id[task_id], detail, stage2_round)
                rollout_metadata["stage2"] = terms
                detail["reward"] = terms["reward"]
            if phase is not None:
                rollout_metadata["fixed_reward"] = detail["reward"]
                if detail["reward_valid"]:
                    detail["reward"] = curriculum_reward(
                        trace, by_id[task_id], detail, phase, order_independent=order_independent
                    )
            rollouts.append(
                {
                    "task_id": task_id,
                    "messages": openai_messages(trace),
                    "tools": openai_tool_schemas(),
                    "reward_detail": detail,
                    "metadata": rollout_metadata,
                    **(
                        {"generation_events": trace.get("generation_events", [])}
                        if trace.get("generation_events")
                        else {}
                    ),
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
        "order_independent": order_independent,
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
    if phase is not None:
        metadata["reward_curriculum"] = {
            "phase": phase,
            "round": reward_round,
            "total_rounds": reward_total_rounds,
        }
    if stage2_round is not None:
        metadata["stage2_round"] = stage2_round
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
