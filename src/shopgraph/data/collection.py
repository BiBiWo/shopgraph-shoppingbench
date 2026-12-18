from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from shopgraph.common.domain import TaskType
from shopgraph.data.dataset import stable_task_id
from shopgraph.environment.tools import openai_tool_schemas
from shopgraph.evaluation.report import load_jsonl
from shopgraph.reward.scorer import gold_product_ids, score_trace


def label_trace(trace: dict, benchmark_row: dict, task_type: TaskType = "product") -> dict:
    expected = gold_product_ids(benchmark_row)
    selected = [str(value) for value in trace.get("selected_product_ids") or []]
    labeled = dict(trace)
    labeled["gold_match"] = bool(expected) and selected == expected
    labeled["gold_product_ids"] = expected
    labeled["reward_detail"] = score_trace(labeled, benchmark_row, task_type).model_dump()
    return labeled


def acceptance_reasons(trace: dict) -> list[str]:
    reasons = []
    if trace.get("agent_completed") is not True:
        reasons.append("agent_not_completed")
    if trace.get("verifier_passed") is not True:
        reasons.append("verifier_not_passed")
    reward_detail = trace.get("reward_detail")
    if not isinstance(reward_detail, dict) or reward_detail.get("reward_valid") is not True:
        reasons.append("reward_invalid")
    elif reward_detail.get("success") is not True:
        reasons.append("constraints_not_met")
    tools = [action.get("tool") for action in trace.get("actions") or []]
    if "find_product" not in tools:
        reasons.append("missing_search")
    if "view_product_information" not in tools:
        reasons.append("missing_inspection")
    if int(trace.get("repeat_count", 0)):
        reasons.append("repeated_action")
    if any(
        isinstance(action.get("result"), dict) and action["result"].get("error")
        for action in trace.get("actions") or []
    ):
        reasons.append("tool_error")
    return reasons


def openai_messages(trace: dict) -> list[dict]:
    messages = trace.get("messages") or []
    if messages and all(isinstance(message, dict) and "role" in message for message in messages):
        result = list(messages)
        if trace.get("system_prompt") and result[0].get("role") != "system":
            result.insert(0, {"role": "system", "content": trace["system_prompt"]})
        return result
    result = []
    for message in messages:
        message_type = message.get("type")
        if message_type == "human":
            result.append({"role": "user", "content": message.get("content", "")})
        elif message_type == "ai":
            converted = {"role": "assistant", "content": message.get("content") or None}
            calls = message.get("tool_calls") or []
            if calls:
                converted["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False),
                        },
                    }
                    for call in calls
                ]
            result.append(converted)
        elif message_type == "tool":
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": message.get("tool_call_id"),
                    "name": message.get("name"),
                    "content": message.get("content", ""),
                }
            )
    if trace.get("system_prompt") and (not result or result[0].get("role") != "system"):
        result.insert(0, {"role": "system", "content": trace["system_prompt"]})
    return result


def sft_row(trace: dict) -> dict:
    return {
        "task_id": trace["task_id"],
        "messages": openai_messages(trace),
        "tools": openai_tool_schemas(),
        "metadata": {
            "task_type": trace.get("task_type"),
            "step_count": trace.get("step_count", 0),
            "teacher_model": trace.get("teacher_model"),
            "source": "shopgraph-teacher-rollout",
        },
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_sft_artifacts(
    *,
    dataset: Path,
    traces: Path,
    output_dir: Path,
    task_type: TaskType,
    protected_datasets: list[Path],
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    if not 0 <= validation_ratio < 1:
        raise ValueError("validation_ratio must be in [0, 1)")
    benchmark_rows = load_jsonl(dataset)
    by_id = {
        str(row.get("task_id") or stable_task_id(row["query"], task_type)): row
        for row in benchmark_rows
    }
    protected_task_ids = {
        str(row.get("task_id") or stable_task_id(row["query"], task_type))
        for path in protected_datasets
        for row in load_jsonl(path)
    }
    protected_product_ids = {
        product_id
        for path in protected_datasets
        for row in load_jsonl(path)
        for product_id in gold_product_ids(row)
    }
    task_overlap = sorted(set(by_id) & protected_task_ids)
    source_product_ids = {
        product_id for row in benchmark_rows for product_id in gold_product_ids(row)
    }
    product_overlap = sorted(source_product_ids & protected_product_ids)
    if task_overlap or product_overlap:
        details = task_overlap[:5] + product_overlap[:5]
        raise ValueError(f"training source overlaps protected datasets: {details}")

    accepted, rejected = [], []
    rejection_counts = Counter()
    attempts_by_task: dict[str, list[tuple[dict, list[str]]]] = {}
    for trace in load_jsonl(traces):
        task_id = str(trace.get("task_id") or stable_task_id(trace["query"], task_type))
        if task_id in by_id:
            labeled = label_trace(trace, by_id[task_id], task_type)
            reasons = acceptance_reasons(labeled)
        else:
            labeled = dict(trace)
            reasons = ["task_not_in_source"]
        attempts_by_task.setdefault(task_id, []).append((labeled, reasons))

    duplicate_attempts = 0
    for task_id, attempts in attempts_by_task.items():
        duplicate_attempts += len(attempts) - 1
        successful = next((labeled for labeled, reasons in attempts if not reasons), None)
        if successful is not None:
            accepted.append(sft_row(successful))
            continue
        _, reasons = min(reversed(attempts), key=lambda attempt: len(attempt[1]))
        rejection_counts.update(reasons)
        rejected.append({"task_id": task_id, "reasons": reasons})

    Random(seed).shuffle(accepted)
    validation_size = round(len(accepted) * validation_ratio)
    if validation_ratio and len(accepted) > 1:
        validation_size = max(1, min(validation_size, len(accepted) - 1))
    validation = accepted[:validation_size]
    train = accepted[validation_size:]
    paths = {
        "accepted": output_dir / "accepted.jsonl",
        "rejected": output_dir / "rejected.jsonl",
        "train": output_dir / "train.jsonl",
        "validation": output_dir / "validation.jsonl",
    }
    _write_jsonl(paths["accepted"], accepted)
    _write_jsonl(paths["rejected"], rejected)
    _write_jsonl(paths["train"], train)
    _write_jsonl(paths["validation"], validation)
    summary = {
        "schema_version": "shopgraph-sft-collection-v1",
        "source_dataset": str(dataset.resolve()),
        "source_traces": str(traces.resolve()),
        "task_type": task_type,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "duplicate_attempts": duplicate_attempts,
        "train": len(train),
        "validation": len(validation),
        "validation_ratio": validation_ratio,
        "seed": seed,
        "rejection_reasons": dict(sorted(rejection_counts.items())),
        "files": {
            name: {"path": str(path.resolve()), "sha256": _sha256(path)}
            for name, path in paths.items()
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
