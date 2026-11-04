from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def failure_reasons(trace: dict) -> list[str]:
    reasons = []
    if trace.get("termination_reason") and trace.get("status") != "success":
        reasons.append(str(trace["termination_reason"]))
    actions = trace.get("actions") or []
    tools = [action.get("tool") for action in actions]
    if "find_product" not in tools:
        reasons.append("no_search")
    if trace.get("selected_product_ids") and "view_product_information" not in tools:
        reasons.append("no_inspection")
    if not trace.get("selected_product_ids"):
        reasons.append("no_recommendation")
    verification = trace.get("verification")
    if isinstance(verification, dict) and verification.get("valid") is False:
        reasons.append("verifier_rejected")
    if int(trace.get("repeat_count", 0)) > 0:
        reasons.append("repeated_action")
    if trace.get("status") == "failure":
        reasons.append("terminated_failure")
    if trace.get("status") == "error" or trace.get("error"):
        reasons.append("run_error")
    if any(
        isinstance(action.get("result"), dict) and action["result"].get("error")
        for action in actions
    ):
        reasons.append("tool_error")
    return reasons or ["none"]


def summarize(traces: list[dict]) -> dict:
    if not traces:
        return {
            "tasks": 0,
            "agent_completion_rate": 0.0,
            "selection_rate": 0.0,
            "verified_rate": None,
            "gold_match_rate": None,
            "official_success_rate": None,
            "average_steps": 0.0,
            "average_actions": 0.0,
            "repeat_action_rate": 0.0,
            "guard_rejection_rate": 0.0,
            "infrastructure_invalid_rate": 0.0,
            "context_compaction_rate": 0.0,
            "failure_reasons": {},
        }
    verified = [
        trace
        for trace in traces
        if isinstance(trace.get("verification"), dict)
        and trace["verification"].get("valid") is True
    ]
    verifiable = [trace for trace in traces if isinstance(trace.get("verification"), dict)]
    officially_scored = [
        trace for trace in traces if isinstance(trace.get("official_success"), bool)
    ]
    gold_scored = [trace for trace in traces if isinstance(trace.get("gold_match"), bool)]
    failures = Counter(reason for trace in traces for reason in failure_reasons(trace))
    total_actions = sum(len(trace.get("actions") or []) for trace in traces)
    total_repeats = sum(int(trace.get("repeat_count", 0)) for trace in traces)
    guard_rejections = sum(
        bool(action.get("guard_rejected"))
        for trace in traces
        for action in trace.get("actions") or []
    )
    return {
        "tasks": len(traces),
        "agent_completion_rate": sum(bool(trace.get("agent_completed")) for trace in traces)
        / len(traces),
        "selection_rate": sum(bool(trace.get("selected_product_ids")) for trace in traces)
        / len(traces),
        "verified_rate": len(verified) / len(verifiable) if verifiable else None,
        "gold_match_rate": (
            sum(trace["gold_match"] for trace in gold_scored) / len(gold_scored)
            if gold_scored
            else None
        ),
        "official_success_rate": (
            sum(trace["official_success"] for trace in officially_scored)
            / len(officially_scored)
            if officially_scored
            else None
        ),
        "average_steps": mean(int(trace.get("step_count", 0)) for trace in traces),
        "average_actions": mean(len(trace.get("actions") or []) for trace in traces),
        "repeat_action_rate": total_repeats / total_actions if total_actions else 0.0,
        "guard_rejection_rate": (
            guard_rejections / total_actions if total_actions else 0.0
        ),
        "infrastructure_invalid_rate": sum(
            bool(trace.get("infrastructure_invalid")) for trace in traces
        )
        / len(traces),
        "context_compaction_rate": sum(
            bool((trace.get("context") or {}).get("compacted")) for trace in traces
        )
        / len(traces),
        "failure_reasons": dict(sorted(failures.items())),
    }


def comparison_report(runs: dict[str, list[dict]]) -> tuple[dict, str]:
    summaries = {label: summarize(traces) for label, traces in runs.items()}
    rows = []
    for label, summary in summaries.items():
        verified = summary["verified_rate"]
        verified_text = "n/a" if verified is None else f"{verified:.1%}"
        official = summary["official_success_rate"]
        official_text = "n/a" if official is None else f"{official:.1%}"
        gold = summary["gold_match_rate"]
        gold_text = "n/a" if gold is None else f"{gold:.1%}"
        rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{summary['tasks']}</td>"
            f"<td>{summary['agent_completion_rate']:.1%}</td>"
            f"<td>{summary['selection_rate']:.1%}</td>"
            f"<td>{verified_text}</td>"
            f"<td>{gold_text}</td>"
            f"<td>{official_text}</td>"
            f"<td>{summary['average_steps']:.2f}</td>"
            f"<td>{summary['average_actions']:.2f}</td>"
            f"<td>{summary['repeat_action_rate']:.1%}</td>"
            "</tr>"
        )
    failure_sections = []
    for label, summary in summaries.items():
        items = "".join(
            f"<li><code>{html.escape(reason)}</code>: {count}</li>"
            for reason, count in summary["failure_reasons"].items()
        )
        failure_sections.append(f"<h3>{html.escape(label)}</h3><ul>{items}</ul>")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ShopGraph comparison</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:9px;text-align:left}}
th{{background:#f5f5f5}}code{{background:#f2f2f2;padding:2px 5px}}</style></head>
<body><h1>ShopGraph experiment comparison</h1><table><thead><tr>
<th>Run</th><th>Tasks</th><th>Agent completed</th><th>Selection</th><th>Verified</th>
<th>Exact gold match</th><th>Official success</th><th>Avg steps</th>
<th>Avg actions</th><th>Repeat rate</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<h2>Failure taxonomy</h2>{"".join(failure_sections)}</body></html>"""
    return summaries, document


def write_comparison_report(runs: dict[str, Path], output: Path) -> dict:
    loaded = {label: load_jsonl(path) for label, path in runs.items()}
    summaries, document = comparison_report(loaded)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    output.with_suffix(".json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summaries
