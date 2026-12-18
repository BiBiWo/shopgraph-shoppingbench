"""Teacher repair through existing API accounting and the same student tool harness."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import convert_to_messages

from shopgraph.agent.actions import serialized_action
from shopgraph.common.artifacts import append_jsonl
from shopgraph.common.teacher_budget import Budget, BudgetExhausted
from shopgraph.data.multi_teacher import Teacher
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.environment.tools import openai_tool_schemas
from shopgraph.reward.scorer import score_trace
from shopgraph.training.rollout import LocalShoppingAgent

TRANSIENT_ERRORS = {
    "APIConnectionError",
    "APITimeoutError",
    "OpenAIConnectionError",
    "OpenAITimeoutError",
    "TimeoutError",
    "WorkerInterrupted",
}


class TeacherUnavailable(RuntimeError):
    pass


def recoverable_tasks(started, errors, completed):
    """Recover infrastructure only; a verified decoder repair allows one extra attempt."""
    counts = Counter(row["task_id"] for row in started)
    last_error = {row["task_id"]: row for row in errors}
    completed_ids = {row["task_id"] for row in completed}
    result = set()
    for tid, count in counts.items():
        kind = last_error.get(tid, {}).get("error_type")
        limit = 3 if kind == "TransportDecoderError" else 2
        if (
            count < limit
            and tid not in completed_ids
            and (kind in TRANSIENT_ERRORS or kind == "TransportDecoderError")
        ):
            result.add(tid)
    return result


def next_teacher_action(config, run, task_id, budget, messages, deadline):
    if config.get("requests_paused"):
        raise TeacherUnavailable("teacher requests paused while network authorization is pending")
    if time.time() >= deadline:
        raise TimeoutError("teacher task deadline reached")
    teacher = Teacher(config, run, task_id, budget)
    teacher.model.request_timeout = min(90, max(1, deadline - time.time()))
    teacher = teacher.bind_tools(openai_tool_schemas(), parallel_tool_calls=True)
    clean = [{k: v for k, v in m.items() if k != "raw_content"} for m in messages]
    response = teacher.invoke(convert_to_messages(clean))
    if not response.tool_calls:
        raise ValueError("teacher did not return a tool action")
    return serialized_action(response.tool_calls)


class TeacherAgent(LocalShoppingAgent):
    def __init__(self, client, *, config, run, task_id, budget, deadline, max_steps=12):
        super().__init__(None, None, client, max_steps=max_steps, generation_policy="bounded-v1")
        self.config, self.run, self.task_id = config, run, task_id
        self.budget, self.deadline = budget, deadline

    def _generate(self, messages, **kwargs):
        return next_teacher_action(
            self.config,
            self.run,
            self.task_id,
            self.budget,
            messages,
            self.deadline,
        )


def verify_teacher(trace, task):
    detail = score_trace(trace, task, order_independent=True).model_dump()
    trace["legacy_reward_detail"] = trace["reward_detail"]
    trace["reward_detail"] = detail
    inspected = {
        str(p["product_id"])
        for action in trace["actions"]
        if action["tool"] == "view_product_information"
        for p in (action["result"] if isinstance(action["result"], list) else [])
        if isinstance(p, dict) and "product_id" in p
    }
    protocol = {a["tool"] for a in trace["actions"]}
    accepted = (
        detail["reward_valid"]
        and detail["success"]
        and trace["agent_completed"]
        and trace["verifier_passed"]
        and {"find_product", "view_product_information"} <= protocol
        and bool(trace["selected_product_ids"])
        and set(trace["selected_product_ids"]) <= inspected
    )
    return accepted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--retry-infrastructure", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    budget = Budget(args.run / "reports/budget.sqlite", config["budget_usd"])
    done = set()
    output = args.run / "trajectories/completed.jsonl"
    if output.exists():
        done = {json.loads(line)["task_id"] for line in output.open() if line.strip()}
    started = args.run / "trajectories/started.jsonl"
    if started.exists():
        started_rows = [json.loads(line) for line in started.open() if line.strip()]
        done.update(row["task_id"] for row in started_rows)
        errors_path = args.run / "logs/errors.jsonl"
        if args.retry_infrastructure and errors_path.exists():
            errors = [json.loads(line) for line in errors_path.open() if line.strip()]
            completed = (
                [json.loads(line) for line in output.open() if line.strip()]
                if output.exists()
                else []
            )
            done.difference_update(recoverable_tasks(started_rows, errors, completed))
    os.environ["SHOPGRAPH_EMBEDDING_DEVICE"] = "cpu"
    while time.time() < args.deadline:
        queue = args.run / "data/queue.json"
        tasks = json.loads(queue.read_text()) if queue.exists() else []
        pending = [t for t in tasks if t["task_id"] not in done]
        if not pending:
            if (args.run / "closed").exists():
                break
            time.sleep(1)
            continue
        task = pending[0]
        done.add(task["task_id"])
        append_jsonl(args.run / "trajectories/started.jsonl", {"task_id": task["task_id"]})
        for teacher_config in config["teachers"]:
            try:
                with ShoppingBenchClient(config["shopping_url"], timeout=20) as client:
                    agent = TeacherAgent(
                        client,
                        config=teacher_config,
                        run=args.run,
                        task_id=task["task_id"],
                        budget=budget,
                        deadline=min(args.deadline, time.time() + 300),
                    )
                    trace = agent.rollout(task)
                trace["teacher_model"] = teacher_config["model"]
                trace["accepted"] = verify_teacher(trace, task)
                append_jsonl(output, trace)
                break
            except BudgetExhausted:
                (args.run / "reports/budget_exhausted").write_text("stopped\n")
                return
            except Exception as exc:  # noqa: BLE001 - persist provider failures, never train them
                append_jsonl(
                    args.run / "logs/errors.jsonl",
                    {
                        "task_id": task["task_id"],
                        "teacher": teacher_config["model"],
                        "error_type": type(exc).__name__,
                    },
                )
                status = getattr(exc, "status_code", None)
                transient = (
                    type(exc).__name__ in TRANSIENT_ERRORS
                    or status == 429
                    or (status is not None and status >= 500)
                )
                if not transient:
                    break
        (args.run / "reports/budget.json").write_text(json.dumps(budget.summary(), indent=2))
    (args.run / "finished").write_text("complete\n")


if __name__ == "__main__":
    main()
