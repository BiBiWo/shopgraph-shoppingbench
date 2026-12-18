from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.messages import BaseMessage

from shopgraph.agent.harness import TRAJECTORY_VERSION, harness_metadata


def _message_dict(message: BaseMessage) -> dict:
    if isinstance(message, dict):
        return dict(message)
    return {
        "type": message.type,
        "content": message.content,
        "tool_calls": getattr(message, "tool_calls", None) or [],
        "name": getattr(message, "name", None),
        "tool_call_id": getattr(message, "tool_call_id", None),
    }


def trace_record(state: dict) -> dict:
    record = {
        "schema_version": TRAJECTORY_VERSION,
        "teacher_model": state.get("teacher_model"),
        "task_id": state.get("task_id"),
        "query": state.get("query"),
        "task_type": state.get("task_type"),
        "intent": state.get("intent"),
        "system_prompt": state.get("system_prompt"),
        "status": state.get("status"),
        "selected_product_ids": state.get("selected_product_ids", []),
        "verification": state.get("verification"),
        "agent_completed": state.get("agent_completed", False),
        "verifier_passed": state.get("verifier_passed"),
        "gold_match": state.get("gold_match"),
        "official_success": state.get("official_success"),
        "error": state.get("error"),
        "termination_reason": state.get("termination_reason"),
        "infrastructure_invalid": state.get("infrastructure_invalid", False),
        "attempt_count": state.get("attempt_count", 1),
        "step_count": state.get("step_count", 0),
        "repeat_count": state.get("repeat_count", 0),
        "actions": state.get("actions", []),
        "tool_call_batches": state.get("tool_call_batches", []),
        "messages": [_message_dict(message) for message in state.get("messages", [])],
        "context": state.get("context", {}),
        "harness": state.get("harness") or harness_metadata(),
        "final_answer": state.get("final_answer", ""),
    }
    record["trajectory"] = canonical_trajectory(record)
    return record


def canonical_trajectory(trace: dict) -> dict:
    events = []
    for index, action in enumerate(trace.get("actions") or []):
        events.append(
            {
                "event_id": f"e{index + 1:04d}",
                "event_type": ("guard_rejection" if action.get("guard_rejected") else "tool_step"),
                "tool": action.get("tool"),
                "arguments": action.get("args") or {},
                "actor_visible_observation": action.get("result"),
                "executed": not bool(action.get("guard_rejected")),
            }
        )
    return {
        "schema_version": TRAJECTORY_VERSION,
        "task_id": trace.get("task_id"),
        "query": trace.get("query"),
        "environment": {
            key: (trace.get("harness") or {}).get(key)
            for key in (
                "harness_version",
                "environment_version",
                "observation_version",
                "tool_schema_version",
                "prompt_version",
            )
        },
        "events": events,
        "terminal": {
            "status": trace.get("status"),
            "reason": trace.get("termination_reason"),
            "selected_product_ids": trace.get("selected_product_ids") or [],
            "verifier_passed": trace.get("verifier_passed"),
            "infrastructure_invalid": bool(trace.get("infrastructure_invalid")),
            "error": trace.get("error"),
        },
    }


def validate_canonical_trajectory(trajectory: object) -> None:
    if not isinstance(trajectory, dict):
        raise TypeError("trajectory must be an object")
    if trajectory.get("schema_version") != TRAJECTORY_VERSION:
        raise ValueError("unsupported trajectory schema version")
    environment = trajectory.get("environment")
    if not isinstance(environment, dict) or not environment.get("harness_version"):
        raise ValueError("trajectory environment metadata is missing")
    events = trajectory.get("events")
    if not isinstance(events, list):
        raise TypeError("trajectory events must be a list")
    for index, event in enumerate(events, start=1):
        if not isinstance(event, dict) or event.get("event_id") != f"e{index:04d}":
            raise ValueError("trajectory event IDs must be consecutive")
        if event.get("event_type") not in {"tool_step", "guard_rejection"}:
            raise ValueError("trajectory contains an unknown event type")
        if not isinstance(event.get("arguments"), dict):
            raise TypeError("trajectory event arguments must be an object")
    terminal = trajectory.get("terminal")
    if not isinstance(terminal, dict) or not terminal.get("status"):
        raise ValueError("trajectory terminal status is missing")


def official_rollout_record(state: dict) -> list[dict]:
    """Emit ShoppingBench's compatibility view; trace_record is authoritative."""

    product_ids = ",".join(state.get("selected_product_ids", []))
    recommend_call = {
        "name": "recommend_product",
        "parameters": {"product_ids": product_ids},
    }
    terminate_call = {
        "name": "terminate",
        "parameters": {"status": state.get("status", "failure")},
    }
    query = state.get("query")
    steps = [
        {
            "completion": {
                "message": {"tool_call": [recommend_call]},
                "content": (
                    "<think>Verified the selected products.</think>"
                    f"<tool_call>{json.dumps([recommend_call])}</tool_call>"
                ),
            },
            "extra_info": {"query": query, "step": state.get("step_count", 0)},
        },
        {
            "completion": {
                "message": {
                    "tool_call": [terminate_call],
                    "response": state.get("final_answer", ""),
                },
                "content": (
                    "<think>The task is complete.</think>"
                    f"<tool_call>{json.dumps([terminate_call])}</tool_call>"
                ),
            },
            "extra_info": {"query": query, "step": state.get("step_count", 0) + 1},
        },
    ]
    return steps if product_ids else steps[1:]


def append_jsonl(path: Path, record: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
