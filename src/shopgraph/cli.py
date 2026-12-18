from __future__ import annotations

import argparse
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
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from .artifacts import append_jsonl, official_rollout_record, trace_record
from .baseline import build_react_baseline
from .client import ShoppingBenchClient
from .collection import build_sft_artifacts
from .constraint_tasks import build_constraint_tasks, build_retrieval_pool
from .dataset import build_product_seed_dataset, build_product_task_splits, write_split_manifest
from .doctor import environment_status
from .domain import TaskType
from .graph import build_shop_graph
from .grpo.data import prepare_grpo_artifacts
from .intent import requested_count_hint
from .official_eval import run_official_evaluator
from .rate_limit import SharedFileRateLimiter
from .report import load_jsonl, write_comparison_report
from .reward import gold_product_ids, score_trace
from .synthesis import (
    ShoppingBenchSynthesisBuilder,
    load_catalog_products,
    retrieval_targets,
    reward_product_ids,
)
from .taskbank_cleaning import clean_taskbank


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


def report(args) -> None:
    runs = {}
    for item in args.run:
        if "=" not in item:
            raise SystemExit("--run must use LABEL=TRACE_JSONL")
        label, raw_path = item.split("=", 1)
        if not label or label in runs:
            raise SystemExit(f"invalid or duplicate run label: {label!r}")
        path = Path(raw_path)
        if not path.is_file():
            raise SystemExit(f"trace file does not exist: {path}")
        runs[label] = path
    summary = write_comparison_report(runs, Path(args.output))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def official_eval(args) -> None:
    metrics = run_official_evaluator(
        shoppingbench_root=Path(args.shoppingbench_root),
        python=Path(args.python),
        task_type=args.task_type,
        dataset=Path(args.dataset),
        rollout=Path(args.rollout),
        output=Path(args.output),
    )
    print(json.dumps(metrics, indent=2))


def dataset_manifest(args) -> None:
    splits = {}
    for item in args.split:
        if "=" not in item:
            raise SystemExit("--split must use ROLE=JSONL")
        role, raw_path = item.split("=", 1)
        if not role or role in splits:
            raise SystemExit(f"invalid or duplicate split role: {role!r}")
        splits[role] = Path(raw_path)
    manifest = write_split_manifest(splits, args.task_type, Path(args.output))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_sft_data(args) -> None:
    summary = build_sft_artifacts(
        dataset=Path(args.dataset),
        traces=Path(args.traces),
        output_dir=Path(args.output_dir),
        task_type=args.task_type,
        protected_datasets=[Path(path) for path in args.protected_dataset],
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def seed_dataset(args) -> None:
    summary = build_product_seed_dataset(
        documents=Path(args.documents),
        output=Path(args.output),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def product_splits(args) -> None:
    manifest = build_product_task_splits(
        documents=Path(args.documents),
        output_dir=Path(args.output_dir),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        split_sizes={
            "train": args.train,
            "validation": args.validation,
            "evaluation": args.evaluation,
        },
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def constraint_tasks(args) -> None:
    client = (
        None
        if args.skip_retrieval_check
        else ShoppingBenchClient(args.base_url, timeout=args.search_timeout)
    )
    try:
        summary = build_constraint_tasks(
            documents=Path(args.documents),
            output=Path(args.output),
            protected_datasets=[Path(path) for path in args.protected_dataset],
            difficulty_counts={
                "easy": args.easy,
                "medium": args.medium,
                "hard": args.hard,
            },
            seed=args.seed,
            retriever=client.find_product if client is not None else None,
            search_pages=args.search_pages,
            retrieval_pool=Path(args.retrieval_pool) if args.retrieval_pool else None,
        )
    finally:
        if client is not None:
            client.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def retrieval_pool(args) -> None:
    with ShoppingBenchClient(args.base_url, timeout=args.search_timeout) as client:
        summary = build_retrieval_pool(
            documents=Path(args.documents),
            output=Path(args.output),
            protected_datasets=[Path(path) for path in args.protected_dataset],
            target=args.target,
            seed=args.seed,
            retriever=client.find_product,
            search_pages=args.search_pages,
            workers=args.workers,
            resume=args.resume,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def harden_synthesis(args) -> None:
    if not args.allow_unchecked and not args.documents:
        raise SystemExit("strict harden-synthesis requires --documents")
    client = (
        None
        if args.allow_unchecked
        else ShoppingBenchClient(args.base_url, timeout=args.search_timeout)
    )
    raw_rows = load_jsonl(Path(args.raw))
    target_ids = {product_id for row in raw_rows for product_id in reward_product_ids(row)}
    product_cache = (
        load_catalog_products(Path(args.documents), target_ids) if args.documents else {}
    )

    def lookup(product_id: str) -> dict | None:
        return product_cache.get(product_id)

    def retrieval_check(row: dict) -> tuple[bool, str]:
        for query, target_ids in retrieval_targets(row, args.task_type):
            found = set()
            for page in range(1, args.search_pages + 1):
                found.update(
                    str(result.get("product_id"))
                    for result in client.find_product(query, page)
                    if result.get("product_id") is not None
                )
                if target_ids.issubset(found):
                    break
            if not target_ids.issubset(found):
                return False, "target_not_retrievable"
        if retrieval_targets(row, args.task_type):
            return True, ""
        return False, "target_not_retrievable_from_final_query"

    try:
        builder = ShoppingBenchSynthesisBuilder(
            task_type=args.task_type,
            protected_datasets=[Path(path) for path in args.protected_dataset],
            generator_model=args.generator_model,
            product_lookup=lookup if args.documents else None,
            retrieval_check=retrieval_check if client else None,
            strict=not args.allow_unchecked,
        )
        summary = builder.build(
            raw=Path(args.raw), output_dir=Path(args.output_dir), resume=args.resume
        )
    finally:
        if client is not None:
            client.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def clean_taskbank_command(args) -> None:
    inputs = {
        "product": Path(args.product_raw),
        "voucher": Path(args.voucher_raw),
        "shop": Path(args.shop_raw),
    }
    summary = clean_taskbank(
        inputs=inputs,
        documents=Path(args.documents),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        output_dir=Path(args.output_dir),
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def prepare_grpo(args) -> None:
    metadata = prepare_grpo_artifacts(
        dataset=Path(args.dataset),
        trace_files=[Path(path) for path in args.traces],
        output_dir=Path(args.output_dir),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        reward_round=args.reward_round,
        reward_total_rounds=args.reward_total_rounds,
        order_independent=args.order_independent,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def doctor(args) -> None:
    root = Path(args.shoppingbench_root) if args.shoppingbench_root else None
    status = environment_status(args.base_url, root)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if not status["ready_for_product_tasks"]:
        raise SystemExit(1)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Constraint-aware LangGraph agent for ShoppingBench")
    subparsers = root.add_subparsers(dest="command", required=True)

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

    report_command = subparsers.add_parser("report", help="Compare trace JSONL runs")
    report_command.add_argument(
        "--run", action="append", required=True, help="Repeat as LABEL=TRACE_JSONL"
    )
    report_command.add_argument("--output", default="output/reports/comparison.html")
    report_command.set_defaults(function=report)

    evaluator = subparsers.add_parser(
        "official-eval", help="Run ShoppingBench's official evaluator and save metrics"
    )
    evaluator.add_argument("--shoppingbench-root", required=True)
    evaluator.add_argument("--python", default=sys.executable)
    evaluator.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    evaluator.add_argument("--dataset", required=True)
    evaluator.add_argument("--rollout", required=True)
    evaluator.add_argument("--output", required=True)
    evaluator.set_defaults(function=official_eval)

    manifest_command = subparsers.add_parser(
        "dataset-manifest", help="Hash dataset splits and reject task overlap"
    )
    manifest_command.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    manifest_command.add_argument(
        "--split", action="append", required=True, help="Repeat as ROLE=JSONL"
    )
    manifest_command.add_argument("--output", required=True)
    manifest_command.set_defaults(function=dataset_manifest)

    sft_data = subparsers.add_parser(
        "build-sft-data", help="Filter teacher traces and build action-only SFT splits"
    )
    sft_data.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    sft_data.add_argument("--dataset", required=True)
    sft_data.add_argument("--traces", required=True)
    sft_data.add_argument("--output-dir", required=True)
    sft_data.add_argument("--protected-dataset", action="append", default=[])
    sft_data.add_argument("--validation-ratio", type=float, default=0.1)
    sft_data.add_argument("--seed", type=int, default=42)
    sft_data.set_defaults(function=build_sft_data)

    seed = subparsers.add_parser(
        "seed-dataset", help="Build a protected-disjoint product smoke dataset"
    )
    seed.add_argument("--documents", required=True)
    seed.add_argument("--output", required=True)
    seed.add_argument("--protected-dataset", action="append", default=[])
    seed.add_argument("--limit", type=int, default=10)
    seed.set_defaults(function=seed_dataset)

    splits = subparsers.add_parser(
        "build-product-splits", help="Freeze disjoint Product train/validation/evaluation tasks"
    )
    splits.add_argument("--documents", required=True)
    splits.add_argument("--output-dir", required=True)
    splits.add_argument("--protected-dataset", action="append", default=[])
    splits.add_argument("--train", type=int, default=500)
    splits.add_argument("--validation", type=int, default=50)
    splits.add_argument("--evaluation", type=int, default=100)
    splits.add_argument("--seed", type=int, default=42)
    splits.set_defaults(function=product_splits)

    constraints = subparsers.add_parser(
        "build-constraint-tasks",
        help="Build protected-disjoint Product tasks from real catalog constraints",
    )
    constraints.add_argument("--documents", required=True)
    constraints.add_argument("--output", required=True)
    constraints.add_argument("--protected-dataset", action="append", default=[])
    constraints.add_argument("--easy", type=int, default=100)
    constraints.add_argument("--medium", type=int, default=100)
    constraints.add_argument("--hard", type=int, default=100)
    constraints.add_argument("--seed", type=int, default=42)
    constraints.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    constraints.add_argument("--search-pages", type=int, default=2)
    constraints.add_argument("--search-timeout", type=float, default=10)
    constraints.add_argument("--retrieval-pool")
    constraints.add_argument("--skip-retrieval-check", action="store_true")
    constraints.set_defaults(function=constraint_tasks)

    pool = subparsers.add_parser(
        "build-retrieval-pool",
        help="Build a resumable pool of products reachable through ShoppingBench search",
    )
    pool.add_argument("--documents", required=True)
    pool.add_argument("--output", required=True)
    pool.add_argument("--protected-dataset", action="append", default=[])
    pool.add_argument("--target", type=int, default=500)
    pool.add_argument("--seed", type=int, default=42)
    pool.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    pool.add_argument("--search-pages", type=int, default=2)
    pool.add_argument("--search-timeout", type=float, default=30)
    pool.add_argument("--workers", type=int, default=4)
    pool.add_argument("--resume", action="store_true")
    pool.set_defaults(function=retrieval_pool)

    synthesis = subparsers.add_parser(
        "harden-synthesis",
        help="Validate and freeze raw rows emitted by ShoppingBench run_synthesize.py",
    )
    synthesis.add_argument("--raw", required=True)
    synthesis.add_argument("--output-dir", required=True)
    synthesis.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    synthesis.add_argument("--generator-model", required=True)
    synthesis.add_argument(
        "--documents",
        help="ShoppingBench documents.jsonl; required by strict Shop/Voucher validation",
    )
    synthesis.add_argument("--protected-dataset", action="append", default=[])
    synthesis.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    synthesis.add_argument("--search-pages", type=int, default=2)
    synthesis.add_argument("--search-timeout", type=float, default=30)
    synthesis.add_argument("--resume", action="store_true")
    synthesis.add_argument(
        "--allow-unchecked",
        action="store_true",
        help="smoke tests only: accept rows without catalog and final-query retrieval checks",
    )
    synthesis.set_defaults(function=harden_synthesis)

    cleaning = subparsers.add_parser(
        "clean-taskbank",
        help="Audit raw Product/Voucher/Shop tasks and write product-disjoint frozen splits",
    )
    cleaning.add_argument("--product-raw", required=True)
    cleaning.add_argument("--voucher-raw", required=True)
    cleaning.add_argument("--shop-raw", required=True)
    cleaning.add_argument("--documents", required=True)
    cleaning.add_argument("--protected-dataset", action="append", default=[])
    cleaning.add_argument("--output-dir", required=True)
    cleaning.add_argument("--seed", type=int, default=42)
    cleaning.set_defaults(function=clean_taskbank_command)

    grpo_data = subparsers.add_parser(
        "prepare-grpo-data", help="Score repeated rollouts and retain reward-varying groups"
    )
    grpo_data.add_argument("--dataset", required=True)
    grpo_data.add_argument("--traces", action="append", required=True)
    grpo_data.add_argument("--output-dir", required=True)
    grpo_data.add_argument("--protected-dataset", action="append", default=[])
    grpo_data.add_argument("--reward-round", type=int, help="One-based curriculum round")
    grpo_data.add_argument("--reward-total-rounds", type=int, help="Planned curriculum rounds")
    grpo_data.add_argument("--order-independent", action="store_true")
    grpo_data.set_defaults(function=prepare_grpo)

    doctor_command = subparsers.add_parser("doctor", help="Check model and ShoppingBench runtime")
    doctor_command.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    doctor_command.add_argument("--shoppingbench-root", default=os.getenv("SHOPPINGBENCH_ROOT"))
    doctor_command.set_defaults(function=doctor)
    return root


def main() -> None:
    load_dotenv()
    args = parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
