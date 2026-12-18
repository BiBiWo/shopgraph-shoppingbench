"""Persistent training-only failure statistics and replay selection."""

import json
from collections import Counter, defaultdict
from pathlib import Path


def failure_category(detail):
    reasons = set(detail.get("reasons", []))
    if not detail.get("reward_valid"):
        return "infrastructure"
    if detail.get("success"):
        return "success"
    if "invalid_tool_call" in reasons:
        return "protocol"
    if "constraints_not_met" in reasons or any("budget" in r for r in reasons):
        return "constraints"
    if "repeated_action" in reasons:
        return "repetition"
    return "unfinished"


class FailurePool:
    def __init__(self, path: Path, training_ids: set[str]):
        self.path = Path(path)
        self.training_ids = training_ids
        self.state = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {
                "schema": "shopgraph-failure-pool-v1",
                "groups": [],
                "tasks": {},
            }
        )
        if set(self.state["tasks"]) - training_ids:
            raise ValueError("failure pool includes non-training tasks")

    def update(self, traces, policy_id, group_id):
        if group_id in self.state["groups"]:
            raise ValueError("group batch already recorded")
        grouped = defaultdict(list)
        for trace in traces:
            if trace["task_id"] not in self.training_ids:
                raise ValueError("non-training task in failure pool update")
            grouped[trace["task_id"]].append(trace["reward_detail"])
        for task_id, details in grouped.items():
            valid = [d for d in details if d["reward_valid"]]
            old = self.state["tasks"].setdefault(
                task_id,
                {
                    "groups": 0,
                    "attempts": 0,
                    "successes": 0,
                    "invalid": 0,
                    "replays": 0,
                    "teacher_attempts": 0,
                    "branch_attempts": 0,
                },
            )
            old["invalid"] += len(details) - len(valid)
            if not valid:
                continue
            old["groups"] += 1
            old["attempts"] += len(valid)
            successes = sum(d["success"] for d in valid)
            old["successes"] += successes
            old["last_successes"] = successes
            old["last_size"] = len(valid)
            old["last_zero_variance"] = len({d["reward"] for d in valid}) == 1
            old["last_policy"] = policy_id
            failures = [failure_category(d) for d in valid if not d["success"]]
            old["category"] = Counter(failures).most_common(1)[0][0] if failures else "success"
            old["eligible"] = len(failures) >= 3
        self.state["groups"].append(group_id)
        self.save()

    def select(self, limit=2, exclude=()):
        eligible = [
            (tid, data)
            for tid, data in self.state["tasks"].items()
            if data.get("eligible") and tid not in exclude
        ]
        eligible.sort(
            key=lambda item: (
                item[1]["replays"],
                item[1]["successes"] / max(1, item[1]["attempts"]),
                item[0],
            )
        )
        chosen = []
        categories = set()
        for diverse in (True, False):
            for tid, data in eligible:
                if len(chosen) >= limit:
                    break
                if tid in chosen or (diverse and data["category"] in categories):
                    continue
                chosen.append(tid)
                categories.add(data["category"])
        return chosen

    def mark(self, task_id, kind):
        field = {"replay": "replays", "teacher": "teacher_attempts", "branch": "branch_attempts"}[
            kind
        ]
        self.state["tasks"][task_id][field] += 1
        self.save()

    def teacher_candidates(self, limit=12):
        eligible = [
            (tid, data)
            for tid, data in self.state["tasks"].items()
            if data.get("eligible") and not data["teacher_attempts"]
        ]
        eligible.sort(
            key=lambda item: (
                not (item[1]["last_zero_variance"] and item[1]["last_successes"] == 0),
                item[1]["successes"],
                item[0],
            )
        )
        return [tid for tid, _ in eligible[:limit]]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(self.path)
