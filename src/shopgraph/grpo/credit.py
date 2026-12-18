"""Controlled same-prefix action interventions using the shared local harness."""

import json
from statistics import mean

from ..local_rollout import LocalShoppingAgent, bounded_tool_calls, valid_tool_turn


def canonical_messages(messages):
    """Tool-call IDs are transport identifiers, not part of the policy state."""
    result = []
    for message in messages:
        row = {
            key: value
            for key, value in message.items()
            if key not in {"tool_call_id", "raw_content"}
        }
        if row.get("tool_calls"):
            row["tool_calls"] = [call["function"] for call in row["tool_calls"]]
        result.append(row)
    return result


def branch_pivot(trace, *, max_steps=12, continuation_turns=3):
    """Prefer the first repeated action while reserving actual student continuation."""
    events = trace.get("generation_events", [])
    last = min(len(events) - 1, max_steps - continuation_turns - 1)
    if last < 1:
        return None
    seen = set()
    for index, event in enumerate(events[: last + 1]):
        calls = bounded_tool_calls(event["attempts"][-1]["raw_content"])
        signature = json.dumps(calls, sort_keys=True, ensure_ascii=False)
        if index >= 1 and calls and signature in seen:
            return index
        seen.add(signature)
    return last


class InterventionAgent(LocalShoppingAgent):
    def __init__(self, *args, source_trace, pivot, action, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_trace, self.pivot, self.action = source_trace, pivot, action
        self.replay_index = 0
        self.pivot_prompt = None

    def _generate(self, messages, **kwargs):
        index = self.replay_index
        self.replay_index += 1
        if index > self.pivot:
            return super()._generate(messages, **kwargs)
        prior_assistants = [
            i for i, m in enumerate(self.source_trace["messages"]) if m["role"] == "assistant"
        ]
        boundary = (
            prior_assistants[index]
            if index < len(prior_assistants)
            else len(self.source_trace["messages"])
        )
        expected = self.source_trace["messages"][:boundary]
        if canonical_messages(messages) != canonical_messages(expected):
            raise ValueError("prefix replay observations changed; counterfactual is invalid")
        if index == self.pivot:
            self.pivot_prompt = messages.copy()
            return self.action
        return self.source_trace["generation_events"][index]["attempts"][-1]["raw_content"]


def preference_pair(
    original, alternative, original_results, alternative_results, *, minimum_gap=0.25
):
    """Only use consistently better terminal outcomes; dense reward alone is insufficient."""
    if len(original_results) < 2 or len(alternative_results) < 2:
        return None
    if any(not r["reward_valid"] for r in original_results + alternative_results):
        return None
    if not valid_tool_turn(bounded_tool_calls(alternative), 2):
        return None
    if original == alternative:
        return None
    old = [float(r["success"]) for r in original_results]
    new = [float(r["success"]) for r in alternative_results]
    # With two continuations this deliberately requires reproducible separation.
    if mean(new) - mean(old) < minimum_gap or min(new) <= max(old):
        return None
    return {
        "chosen": alternative,
        "rejected": original,
        "original_success": old,
        "alternative_success": new,
        "method": "same-prefix-teacher-action-student-continuations-v1",
    }


def serialized_action(calls):
    return "\n".join(
        "<tool_call>\n"
        + json.dumps(
            {"name": call["name"], "arguments": call.get("args", call.get("arguments", {}))},
            ensure_ascii=False,
        )
        + "\n</tool_call>"
        for call in calls
    )
