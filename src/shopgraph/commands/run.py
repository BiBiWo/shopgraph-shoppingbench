"""Single-task execution and batch inference with retry and resume."""

from __future__ import annotations

import contextlib
import copy
import json
import multiprocessing
import os
import re
import signal
import sys
import tempfile
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import httpx
from langchain_openai import ChatOpenAI

from shopgraph.agent.baseline import build_react_baseline
from shopgraph.agent.graph import build_shop_graph
from shopgraph.agent.intent import requested_count_hint
from shopgraph.common.artifacts import append_jsonl, official_rollout_record, trace_record
from shopgraph.common.domain import TaskType
from shopgraph.common.rate_limit import SharedFileRateLimiter
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.reward.scorer import gold_product_ids, score_trace


class TaskDeadlineError(TimeoutError):
    pass


def _safe_error_message(exc: Exception) -> str:
    """Preserve provider diagnostics without persisting an echoed API key."""
    return re.sub(r"(api_key\s*[:=]\s*)[^,\s.]+", r"\1[REDACTED]", str(exc), flags=re.IGNORECASE)


@contextlib.contextmanager
def _task_deadline(seconds: float | None):
    if not seconds:
        yield
        return

    def timeout(_signum, _frame):
        raise TaskDeadlineError(f"agent task exceeded {seconds:g} seconds")

    previous_handler = signal.signal(signal.SIGALRM, timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def _model(args):
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise SystemExit(f"missing model API key environment variable: {args.api_key_env}")
    model_rpm = getattr(args, "model_rpm", 6.0)
    limiter_key = sha256(f"{args.model_base_url}|{args.model}".encode()).hexdigest()[:16]
    limiter_path = getattr(args, "model_rate_limit_file", None) or (
        Path(tempfile.gettempdir()) / f"shopgraph-rate-limit-{limiter_key}.lock"
    )
    rate_limiter = (
        SharedFileRateLimiter(limiter_path, requests_per_second=model_rpm / 60)
        if model_rpm > 0
        else None
    )
    # The school endpoint is reached through the environment-configured proxy.
    # Do not reuse proxy-side TCP connections: the gateway can close an idle
    # keep-alive socket without surfacing a prompt error, leaving a later model
    # turn to wait until its timeout.  ``trust_env=True`` preserves the proxy.
    http_client = httpx.Client(
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=50),
        trust_env=True,
    )
    http_async_client = httpx.AsyncClient(
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=50),
        trust_env=True,
    )
    return ChatOpenAI(
        model=args.model,
        temperature=0,
        max_tokens=getattr(args, "model_max_tokens", 768),
        api_key=api_key,
        base_url=args.model_base_url,
        timeout=httpx.Timeout(
            args.model_timeout,
            connect=getattr(args, "model_connect_timeout", 30),
        ),
        max_retries=args.model_retries,
        rate_limiter=rate_limiter,
        http_client=http_client,
        http_async_client=http_async_client,
        http_socket_options=(),
    )


def _agent(args, client):
    model = _model(args)
    if args.agent == "react":
        return build_react_baseline(model, client, max_steps=args.max_steps)
    return build_shop_graph(
        model,
        client,
        max_steps=args.max_steps,
        intent_mode=getattr(args, "intent_mode", "deterministic"),
    )


def _run_one(args, agent, query: str, task_type: TaskType) -> dict:
    state = agent.invoke(query, task_type)
    print(json.dumps(trace_record(state), ensure_ascii=False, indent=2, default=str))
    return state


def _transient_model_error(exc: Exception) -> bool:
    if type(exc).__name__ in {
        "APIConnectionError",
        "APITimeoutError",
        "APIStatusError",
        "BadGatewayError",
        "GatewayTimeoutError",
        "InternalServerError",
        "OpenAIConnectionError",
        "OpenAITimeoutError",
        "RateLimitError",
        "ServiceUnavailableError",
        "TaskDeadlineError",
    }:
        return True
    status = getattr(exc, "status_code", None)
    return status is not None and status >= 500


def _fatal_collection_error(exc: Exception | None) -> bool:
    """Stop a batch when retrying cannot fix credentials or depleted balance."""
    return getattr(exc, "status_code", None) in {401, 402, 403}


def _run_task_with_retries(
    agent,
    query: str,
    task_type: TaskType,
    task_id: str | None,
    requested_count: int | None = None,
    *,
    retries: int,
    backoff: float,
    task_timeout: float | None = None,
    sleep=time.sleep,
) -> tuple[dict | None, int, Exception | None]:
    for attempt in range(retries + 1):
        try:
            with _task_deadline(task_timeout):
                invoke_kwargs = {"task_id": task_id}
                if requested_count is not None:
                    invoke_kwargs["requested_count"] = requested_count
                state = agent.invoke(query, task_type, **invoke_kwargs)
            return state, attempt + 1, None
        except Exception as exc:  # noqa: BLE001 - return the isolated task failure
            if attempt == retries or not _transient_model_error(exc):
                return None, attempt + 1, exc
            sleep(min(backoff * (2**attempt), 30))
    raise AssertionError("unreachable")


def _invoke_in_child(
    args,
    query: str,
    task_type: TaskType,
    task_id: str | None,
    requested_count: int | None,
    connection,
) -> None:
    """Run one rollout in a disposable process so a stuck HTTP stack is recoverable."""
    client = ShoppingBenchClient(args.base_url)
    try:
        state = _agent(args, client).invoke(
            query, task_type, task_id=task_id, requested_count=requested_count
        )
        state["teacher_model"] = args.model
        connection.send(("ok", state))
    except Exception as exc:  # noqa: BLE001
        connection.send(
            (
                "error",
                type(exc).__name__,
                _safe_error_message(exc),
                getattr(exc, "status_code", None),
            )
        )
    finally:
        client.close()
        connection.close()


def _attempt_args(args, attempt: int):
    """Switch to the configured school-endpoint fallback after a transient failure."""
    fallback_model = getattr(args, "fallback_model", None)
    if attempt == 0 or not fallback_model:
        return args
    adjusted = copy.copy(args)
    adjusted.model = fallback_model
    fallback_timeout = getattr(args, "fallback_task_timeout", None)
    if fallback_timeout is not None:
        adjusted.task_timeout = fallback_timeout
    return adjusted


def _run_isolated_task_with_retries(
    args,
    query: str,
    task_type: TaskType,
    task_id: str | None,
    requested_count: int | None = None,
) -> tuple[dict | None, int, Exception | None]:
    """Hard timeout wrapper for remote teacher endpoints that can hang below HTTP."""
    if not args.task_timeout:
        raise ValueError("--isolate-tasks requires --task-timeout")
    context = multiprocessing.get_context("fork")
    for attempt in range(args.task_retries + 1):
        parent, child = context.Pipe(duplex=False)
        attempt_args = _attempt_args(args, attempt)
        timeout = attempt_args.task_timeout
        process = context.Process(
            target=_invoke_in_child,
            args=(attempt_args, query, task_type, task_id, requested_count, child),
        )
        process.start()
        child.close()
        process.join(timeout)
        if process.is_alive():
            process.terminate()
            process.join()
            error: Exception = TaskDeadlineError(f"agent task exceeded {timeout:g} seconds")
        elif parent.poll():
            result = parent.recv()
            if result[0] == "ok":
                parent.close()
                return result[1], attempt + 1, None
            remote_error = type(result[1], (RuntimeError,), {})
            error = remote_error(result[2])
            if result[3] is not None:
                error.status_code = result[3]
        else:
            error = RuntimeError(f"rollout worker exited with code {process.exitcode}")
        parent.close()
        if attempt == args.task_retries or not _transient_model_error(error):
            return None, attempt + 1, error
        time.sleep(min(args.retry_backoff * (2**attempt), 30))
    raise AssertionError("unreachable")


def run(args) -> None:
    client = ShoppingBenchClient(args.base_url)
    agent = _agent(args, client)
    try:
        _run_one(args, agent, args.query, args.task_type)
    finally:
        client.close()


def benchmark(args) -> None:
    prefix = f"{args.task_type}.{args.agent}"
    trace_path = Path(args.output_dir) / f"{prefix}.traces.jsonl"
    official_path = Path(args.output_dir) / f"{prefix}.official-rollout.jsonl"
    for path in (trace_path, official_path):
        if path.exists() and not args.resume:
            raise SystemExit(
                f"refusing to overwrite {path}; pass --resume or choose another directory"
            )

    completed: set[str] = set()
    excluded_task_ids: set[str] = set()
    for source in getattr(args, "exclude_success_trace", []):
        with Path(source).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    previous = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"warning: ignoring malformed external trace at {source}:{line_number}",
                        file=sys.stderr,
                    )
                    continue
                if (
                    previous.get("termination_reason") == "verified_recommendation"
                    and previous.get("verifier_passed") is True
                    and previous.get("task_id") is not None
                ):
                    excluded_task_ids.add(str(previous["task_id"]))
    error_attempts: Counter[str] = Counter()
    if args.resume and trace_path.exists():
        # A process can be interrupted between opening a JSONL file and finishing
        # its final record.  Keep the completed records usable rather than making
        # the whole collection impossible to resume.
        for line_number, line in enumerate(trace_path.open(encoding="utf-8"), start=1):
            if line.strip():
                try:
                    previous = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"warning: ignoring malformed prior trace at {trace_path}:{line_number}",
                        file=sys.stderr,
                    )
                    continue
                query = str(previous["query"])
                if previous.get("status") == "error":
                    error_attempts[query] += 1
                    if not getattr(args, "retry_errors", False):
                        completed.add(query)
                else:
                    completed.add(query)
        max_error_attempts = getattr(args, "max_error_attempts", None)
        if max_error_attempts is not None:
            completed.update(
                query
                for query, attempts in error_attempts.items()
                if attempts >= max_error_attempts
            )

    isolated = getattr(args, "isolate_tasks", False)
    client = None if isolated else ShoppingBenchClient(args.base_url)
    agent = None if isolated else _agent(args, client)
    try:
        count = 0
        with Path(args.dataset).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                query = str(row["query"])
                task_id = str(row.get("task_id")) if row.get("task_id") is not None else None
                requested_count = requested_count_hint(row)
                if query in completed or task_id in excluded_task_ids:
                    continue
                if isolated:
                    state, attempts, exc = _run_isolated_task_with_retries(
                        args, query, args.task_type, task_id, requested_count
                    )
                else:
                    state, attempts, exc = _run_task_with_retries(
                        agent,
                        query,
                        args.task_type,
                        task_id,
                        requested_count=requested_count,
                        retries=args.task_retries,
                        backoff=args.retry_backoff,
                        task_timeout=args.task_timeout,
                    )
                if state is None:
                    state = {
                        "task_id": task_id,
                        "query": query,
                        "task_type": args.task_type,
                        "status": "error",
                        "agent_completed": False,
                        "verifier_passed": False,
                        "gold_match": None,
                        "official_success": None,
                        "termination_reason": "infrastructure_error",
                        "infrastructure_invalid": True,
                        "error": {"type": type(exc).__name__, "message": _safe_error_message(exc)},
                    }
                state["attempt_count"] = attempts
                state["teacher_model"] = state.get("teacher_model", getattr(args, "model", None))
                record = trace_record(state)
                if args.task_type == "product":
                    reward = score_trace(record, row, args.task_type)
                    expected = gold_product_ids(row)
                    selected = [str(value) for value in record.get("selected_product_ids") or []]
                    record["gold_match"] = bool(expected) and selected[: len(expected)] == expected
                    record["reward_detail"] = reward.model_dump()
                append_jsonl(trace_path, record)
                append_jsonl(official_path, official_rollout_record(state))
                count += 1
                print(
                    f"[{count}] {state.get('status')} steps={state.get('step_count')} {query[:80]}"
                )
                if state.get("status") == "error":
                    error = state.get("error") or {}
                    print(
                        f"  task_id={task_id} error={error.get('type')}: "
                        f"{error.get('message')} (moving to next task)",
                        file=sys.stderr,
                        flush=True,
                    )
                    if _fatal_collection_error(exc):
                        print(
                            "fatal provider error; stopping this collection worker", file=sys.stderr
                        )
                        break
                if args.limit and count >= args.limit:
                    break
    finally:
        if client is not None:
            client.close()


def register(subparsers):
    def common(command):
        command.add_argument("--model", default="gpt-4o-mini")
        command.add_argument(
            "--model-base-url",
            default=os.getenv("MODEL_BASE_URL", "https://models.sjtu.edu.cn/api/v1"),
        )
        command.add_argument(
            "--api-key-env", default=os.getenv("MODEL_API_KEY_ENV", "SJTU_API_KEY")
        )
        command.add_argument(
            "--base-url",
            default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
        )
        command.add_argument(
            "--task-type", choices=("product", "shop", "voucher", "web"), default="product"
        )
        command.add_argument("--max-steps", type=int, default=30)
        command.add_argument("--model-connect-timeout", type=float, default=30)
        command.add_argument("--model-timeout", type=float, default=90)
        command.add_argument(
            "--model-max-tokens",
            type=int,
            default=768,
            help="maximum tokens per model response; limits slow verbose tool decisions",
        )
        command.add_argument(
            "--model-rpm",
            type=float,
            default=6,
            help="global request budget shared by isolated rollout workers",
        )
        command.add_argument(
            "--model-rate-limit-file",
            help="optional shared limiter state path; default is derived from model and endpoint",
        )
        command.add_argument("--model-retries", type=int, default=2)
        command.add_argument(
            "--fallback-model",
            help="same-endpoint model used only after a transient isolated-task failure",
        )
        command.add_argument(
            "--fallback-task-timeout",
            type=float,
            help="optional task deadline used after switching to --fallback-model",
        )
        command.add_argument("--task-retries", type=int, default=1)
        command.add_argument("--retry-backoff", type=float, default=15)
        command.add_argument(
            "--task-timeout", type=float, default=240, help="Total seconds per task attempt"
        )
        command.add_argument(
            "--intent-mode",
            choices=("deterministic", "structured"),
            default="deterministic",
            help=(
                "deterministic keeps non-Product parsing local; Product still tries "
                "structured extraction and falls back when unsupported"
            ),
        )
        command.add_argument("--agent", choices=("shopgraph", "react"), default="shopgraph")

    one = subparsers.add_parser("run", help="Run one shopping task")
    common(one)
    one.add_argument("query")
    one.set_defaults(function=run)

    batch = subparsers.add_parser("benchmark", help="Run a ShoppingBench JSONL task file")
    common(batch)
    batch.add_argument("--dataset", required=True)
    batch.add_argument("--output-dir", default="artifacts")
    batch.add_argument("--limit", type=int)
    batch.add_argument("--resume", action="store_true")
    batch.add_argument(
        "--exclude-success-trace",
        action="append",
        default=[],
        help="repeatable trace JSONL; skip only task IDs with verified recommendations",
    )
    batch.add_argument(
        "--retry-errors",
        action="store_true",
        help="with --resume, retry prior error tasks instead of advancing to unseen tasks",
    )
    batch.add_argument(
        "--max-error-attempts",
        type=int,
        help="skip a task after this many recorded error attempts",
    )
    batch.add_argument(
        "--isolate-tasks",
        action="store_true",
        help="run each rollout in a child process so task-timeout can stop stuck HTTP calls",
    )
    batch.set_defaults(function=benchmark)
