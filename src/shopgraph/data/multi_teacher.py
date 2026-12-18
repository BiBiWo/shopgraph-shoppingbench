"""Bounded multi-teacher collection using the existing ShoppingBench graph."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI

from shopgraph.agent.graph import build_shop_graph
from shopgraph.agent.intent import requested_count_hint
from shopgraph.common.artifacts import append_jsonl, trace_record
from shopgraph.common.rate_limit import SharedFileRateLimiter
from shopgraph.common.teacher_budget import Budget, BudgetExhausted, validate_teacher
from shopgraph.data.collection import acceptance_reasons, sft_row
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.reward.scorer import score_trace


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def query_text(row):
    if "query" in row:
        return row["query"]
    return next((m["content"] for m in row.get("messages", []) if m["role"] == "user"), "")


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def prepare(source: Path, protected: list[Path], run: Path, per_type=20):
    """Exclude exact/near lexical task duplicates; shared catalogs are permitted."""
    if (run / "data/tasks.jsonl").exists():
        return rows(run / "data/tasks.jsonl")
    candidates = rows(source)
    guards = [r for p in protected for r in rows(p)]
    protected_ids = {r.get("task_id") for r in guards if r.get("task_id")}
    guard_words = [words(query_text(r)) for r in guards if query_text(r)]
    pool = defaultdict(list)
    excluded = []
    seen = set()
    for row in candidates:
        tokens = words(row["query"])
        similarity = max((len(tokens & w) / len(tokens | w) for w in guard_words), default=0)
        reason = None
        if row["task_id"] in protected_ids or similarity >= 0.85:
            reason = "protected_task_or_near_lexical_query"
        elif row["task_id"] in seen:
            reason = "duplicate_task"
        elif row.get("annotations", {}).get("full_title_leak"):
            reason = "full_title_leak"
        if reason:
            excluded.append({"task_id": row["task_id"], "reason": reason})
            continue
        seen.add(row["task_id"])
        pool[row["task_type"]].append(row)
    rng = random.Random(20261125)
    tasks = []
    for kind in ["product", "shop", "voucher"]:
        rng.shuffle(pool[kind])
        if len(pool[kind]) < per_type:
            raise ValueError(f"Insufficient eligible {kind} tasks")
        tasks.extend(pool[kind][:per_type])
    # Interleave task types so early budget stops do not exclude Voucher entirely.
    tasks = [tasks[j * per_type + i] for i in range(per_type) for j in range(3)]
    for task in tasks:
        append_jsonl(run / "data/tasks.jsonl", task)
    write_json(
        run / "reports/screening.json",
        {
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "protected": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected},
            "eligible": {k: len(v) for k, v in pool.items()},
            "excluded": excluded,
            "selected": len(tasks),
            "seed": 20261125,
            "limitations": [
                "Lexical dedup is not complete semantic dedup",
                "Catalog feasibility and retrieval checked separately; no hidden gold shown to teachers",
            ],
        },
    )
    return tasks


class Teacher:
    """Thin graph model adapter adding durable accounting and per-call progress."""

    def __init__(self, config, run, task_id, budget):
        self.config, self.run, self.task_id, self.budget = config, run, task_id, budget
        self.tools = []
        self.history = []
        rpm = config.get("rpm", 12)
        self.limiter = (
            None
            if rpm is None
            else SharedFileRateLimiter(
                run / "logs" / (config["name"] + ".rate"),
                requests_per_second=rpm / 60,
            )
        )
        validate_teacher(config["model"], config["paid"])
        key = os.environ.get(config["key_env"])
        if not key:
            raise ValueError(f"Missing {config['key_env']}")
        settings = {
            "model": config["model"],
            "api_key": key,
            "base_url": os.environ[config["url_env"]],
            "max_retries": 0,
            "timeout": 90,
            "max_tokens": config["max_output"],
            # Some cloud images bundle an incompatible Brotli decoder; JSON needs no compression.
            "default_headers": {"Accept-Encoding": "identity"},
        }
        if config.get("http_proxy"):
            settings["openai_proxy"] = config["http_proxy"]
        if config["paid"]:
            settings.update(
                use_responses_api=True,
                reasoning={"effort": config.get("reasoning_effort", "low")},
                service_tier="default",
                output_version="v0",
            )
        else:
            settings.update(temperature=0.7)
        self.model = ChatOpenAI(**settings)
        self.bound = self.model

    def bind_tools(self, tools, **kwargs):
        obj = copy.copy(self)
        obj.tools = [convert_to_openai_tool(t) for t in tools]
        obj.bound = self.model.bind_tools(tools, **kwargs)
        return obj

    def invoke(self, messages):
        if not self.config.get("retry_transient", True):
            return self._invoke_once(messages)
        for attempt in range(2):
            try:
                return self._invoke_once(messages)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                transient = (
                    status == 429
                    or (status is not None and status >= 500)
                    or type(exc).__name__
                    in {
                        "APIConnectionError",
                        "APITimeoutError",
                        "OpenAIConnectionError",
                        "OpenAITimeoutError",
                    }
                )
                if attempt or not transient:
                    raise
                time.sleep(5)
        raise AssertionError("unreachable")

    def _invoke_once(self, messages):
        if self.limiter is not None:
            self.limiter.acquire()
        self.history[:] = messages
        call_id = None
        if self.config["paid"]:
            payload = json.dumps(
                [m.model_dump() for m in messages], ensure_ascii=False, default=str
            )
            bound = len(payload.encode()) + len(json.dumps(self.tools).encode()) + 8192
            if bound > 250_000:
                raise BudgetExhausted("Input too large for configured short-context rate")
            call_id = self.budget.reserve(self.config["model"], bound, self.config["max_output"])
        start = time.monotonic()
        try:
            response = self.bound.invoke(messages)
        except Exception as exc:
            append_jsonl(
                self.run / "logs/model_calls.jsonl",
                {
                    "task_id": self.task_id,
                    "teacher": self.config["name"],
                    "call_id": call_id,
                    "error_type": type(exc).__name__,
                    "http_status": getattr(exc, "status_code", None),
                    "seconds": time.monotonic() - start,
                },
            )
            raise
        if call_id is not None:
            self.budget.settle(call_id, response.usage_metadata)
        self.history.append(response)
        append_jsonl(
            self.run / "trajectories/turns.jsonl",
            {
                "task_id": self.task_id,
                "teacher": self.config["name"],
                "response": response.model_dump(),
                "input_messages": [m.model_dump() for m in messages],
                "usage": response.usage_metadata,
                "seconds": time.monotonic() - start,
            },
        )
        append_jsonl(
            self.run / "logs/model_calls.jsonl",
            {
                "task_id": self.task_id,
                "teacher": self.config["name"],
                "call_id": call_id,
                "usage": response.usage_metadata,
                "seconds": time.monotonic() - start,
            },
        )
        return response


def features(trace):
    actions = trace.get("actions", [])
    sequence = [a["tool"] for a in actions if not a.get("guard_rejected")]
    searches = [a for a in actions if a["tool"] == "find_product"]
    inspected = {
        str(p["product_id"])
        for a in actions
        if a["tool"] == "view_product_information"
        for p in (a.get("result") if isinstance(a.get("result"), list) else [])
        if isinstance(p, dict) and "product_id" in p
    }
    errors = [
        i
        for i, a in enumerate(actions)
        if a.get("guard_rejected")
        or (isinstance(a.get("result"), dict) and a["result"].get("valid") is False)
    ]
    # Coarse behavioral fingerprints, not proof of different reasoning strategies.
    signature = (
        tuple(sequence),
        any(a.get("args", {}).get("shop_id") for a in searches),
        any(a.get("args", {}).get("price") for a in searches),
        min(len(inspected), 6),
        bool(errors),
    )
    return {
        "signature": repr(signature),
        "steps": len(actions),
        "repeats": trace.get("repeat_count", 0),
        "recovered_errors": len(errors),
        "inspected_count": len(inspected),
    }


def eligibility(trace):
    reasons = acceptance_reasons(trace)
    # Preserve successful corrections; repetition is a selection cost, not automatic rejection.
    reasons = [r for r in reasons if r != "repeated_action"]
    if any(
        isinstance(a.get("result"), dict) and a["result"].get("tool_execution_error")
        for a in trace.get("actions", [])
    ):
        reasons.append("tool_infrastructure_error")
    inspected = {
        str(p["product_id"])
        for a in trace.get("actions", [])
        if a.get("tool") == "view_product_information"
        for p in (a.get("result") if isinstance(a.get("result"), list) else [])
        if isinstance(p, dict) and p.get("product_id") is not None
    }
    if not set(trace.get("selected_product_ids", [])) <= inspected:
        reasons.append("missing_recommendation_evidence")
    return reasons


def export(run, budget=None):
    if budget is None:
        config_path = run / "config.json"
        limit = json.loads(config_path.read_text())["budget_usd"] if config_path.exists() else 3.0
        budget = Budget(run / "reports/budget.sqlite", limit)
    trace_path = run / "trajectories/completed.jsonl"
    traces = rows(trace_path) if trace_path.exists() else []
    groups = defaultdict(list)
    summary = defaultdict(Counter)
    for trace in traces:
        key = trace["teacher_model"] + ":" + trace["task_type"]
        summary[key]["attempted"] += 1
        reasons = eligibility(trace)
        summary[key]["accepted"] += int(not reasons)
        summary[key]["invalid"] += int(
            not trace.get("reward_detail", {}).get("reward_valid", False)
        )
        if not reasons:
            groups[trace["task_id"]].append(trace)
    selected, baseline = [], []
    counts = Counter()
    rng = random.Random(42)
    for task_id, candidates in sorted(groups.items()):
        # Greedy teacher balance before efficiency; no teacher wins every tie by ordering.
        rng.shuffle(candidates)
        candidates.sort(
            key=lambda t: (counts[t["teacher_model"]], features(t)["repeats"], features(t)["steps"])
        )
        first = candidates[0]
        picked = [first]
        alternative = next(
            (t for t in candidates[1:] if features(t)["signature"] != features(first)["signature"]),
            None,
        )
        if alternative:
            picked.append(alternative)
        random_picked = rng.sample(candidates, len(picked))
        for dest, items in [(selected, picked), (baseline, random_picked)]:
            for trace in items:
                row = sft_row(trace)
                row["metadata"].update(
                    {
                        "selection_version": "multiteacher-v1",
                        "task_weight": 1 / len(items),
                        "features": features(trace),
                    }
                )
                dest.append(row)
        counts.update(t["teacher_model"] for t in picked)
    for name, content in [("selected_sft.jsonl", selected), ("random_sft.jsonl", baseline)]:
        path = run / "data" / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in content))
        tmp.replace(path)
    write_json(
        run / "reports/progress.json",
        {
            "completed": len(traces),
            "by_teacher_type": dict(summary),
            "unique_accepted_tasks": len(groups),
            "selected_trajectories": len(selected),
            "budget": budget.summary(),
            "note": "task_weight is metadata; training sampler must honor it. No training launched.",
        },
    )


def collect(config, run):
    from shopgraph.agent.baseline import normalize_react_result

    cfg = json.loads(config.read_text())
    for teacher in cfg["teachers"]:
        validate_teacher(teacher["model"], teacher["paid"])
    tasks = rows(run / "data/tasks.jsonl")
    budget = Budget(run / "reports/budget.sqlite", cfg["budget_usd"])
    score_lock = threading.Lock()
    completed_path = run / "trajectories/completed.jsonl"
    completed = rows(completed_path) if completed_path.exists() else []
    done = {(t["task_id"], t["teacher_model"]) for t in completed}
    started_path = run / "trajectories/started.jsonl"
    started = rows(started_path) if started_path.exists() else []
    done.update((t["task_id"], t["teacher_model"]) for t in started)
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs in collection input")

    def worker(teacher, shard, shards):
        for index in range(shard, len(tasks), shards):
            task = tasks[index]
            if teacher.get("task_limit") is not None and index >= teacher["task_limit"]:
                break
            if (task["task_id"], teacher["model"]) in done:
                continue
            # Sol replaces a main-teacher slot; each task has at most 3 candidates.
            if teacher["name"] == "deepseek" and index < cfg.get("sol_tasks", 0):
                continue
            model = Teacher(teacher, run, task["task_id"], budget)
            if not teacher.get("retry_transient", True):
                with score_lock:
                    append_jsonl(
                        started_path,
                        {"task_id": task["task_id"], "teacher_model": teacher["model"]},
                    )
            start = time.monotonic()
            error = None
            try:
                with ShoppingBenchClient(cfg["shopping_url"], timeout=30) as client:
                    agent = build_shop_graph(
                        model, client, max_steps=cfg["max_steps"], intent_mode="rules_only"
                    )
                    state = agent.invoke(
                        task["query"],
                        task["task_type"],
                        task_id=task["task_id"],
                        requested_count=requested_count_hint(task),
                    )
                trace = trace_record(state)
            except Exception as exc:  # noqa: BLE001 - persist partial trajectories
                error = exc
                # Save all visible partial interactions even when an API fails mid-trajectory.
                messages = [m for m in model.history if m.type != "system"]
                state = normalize_react_result(
                    task["query"], task["task_type"], messages, task_id=task["task_id"]
                )
                trace = trace_record(state)
                trace.update(
                    status="error",
                    infrastructure_invalid=True,
                    error=type(exc).__name__,
                    termination_reason="budget_pause"
                    if isinstance(exc, BudgetExhausted)
                    else "provider_or_runtime_error",
                )
            trace.update(
                teacher_model=teacher["model"],
                teacher_name=teacher["name"],
                elapsed_seconds=time.monotonic() - start,
                collection_version="multiteacher-v2-scoped-intent",
                intent_mode="rules_only",
            )
            append_jsonl(run / "trajectories/raw.jsonl", trace)
            with score_lock:
                trace["reward_detail"] = score_trace(trace, task, task["task_type"]).model_dump()
                trace["selection_reasons"] = eligibility(trace)
                append_jsonl(completed_path, trace)
                export(run, budget)
            print(
                json.dumps(
                    {
                        "teacher": teacher["name"],
                        "task_id": task["task_id"],
                        "type": task["task_type"],
                        "accepted": not trace["selection_reasons"],
                        "error": trace.get("error"),
                        "seconds": round(trace["elapsed_seconds"], 1),
                    }
                ),
                flush=True,
            )
            if isinstance(error, BudgetExhausted) or getattr(error, "status_code", None) in {
                401,
                402,
                403,
                404,
            }:
                break
            time.sleep(teacher.get("task_delay", 1))

    with ThreadPoolExecutor(max_workers=cfg.get("max_workers", 4)) as executor:
        futures = []
        for teacher in cfg["teachers"]:
            shards = teacher.get("task_workers", 1)
            futures.extend(
                executor.submit(worker, teacher, shard, shards) for shard in range(shards)
            )
        for future in futures:
            future.result()
    export(run, budget)
    write_json(
        run / "reports/collector_finished.json", {"time": time.time(), "budget": budget.summary()}
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "export"])
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        export(args.run_dir)
    else:
        # Keep embedding scoring on CPU and avoid CPU oversubscription.
        os.environ.setdefault("SHOPGRAPH_EMBEDDING_DEVICE", "cpu")
        import torch

        torch.set_num_threads(4)
        collect(args.run_dir / "config.json", args.run_dir)


if __name__ == "__main__":
    main()
