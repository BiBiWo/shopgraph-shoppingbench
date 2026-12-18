"""Evaluation reports and environment diagnostics."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from shopgraph.common.doctor import environment_status
from shopgraph.evaluation.official import run_official_evaluator
from shopgraph.evaluation.report import write_comparison_report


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


def doctor(args) -> None:
    root = Path(args.shoppingbench_root) if args.shoppingbench_root else None
    status = environment_status(args.base_url, root)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if not status["ready_for_product_tasks"]:
        raise SystemExit(1)


def register_reports(subparsers):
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


def register_doctor(subparsers):
    doctor_command = subparsers.add_parser("doctor", help="Check model and ShoppingBench runtime")
    doctor_command.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    doctor_command.add_argument("--shoppingbench-root", default=os.getenv("SHOPPINGBENCH_ROOT"))
    doctor_command.set_defaults(function=doctor)
