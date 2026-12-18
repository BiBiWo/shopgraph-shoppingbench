"""Time-bounded curriculum GRPO with failure replay and teacher repair stages."""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from shopgraph.common.artifacts import append_jsonl
from shopgraph.data.dataset import jsonl_objects
from shopgraph.reward.scorer import gold_product_ids, score_trace
from shopgraph.training.grpo.data import prepare_grpo_artifacts
from shopgraph.training.processes import StageRunner
from shopgraph.training.records import (
    saved_traces,
    write_json,
    write_manifest,
    write_rows,
    write_summary,
)
from shopgraph.training.replay.data import prepare_replay
from shopgraph.training.replay.failure_pool import FailurePool
from shopgraph.training.rollout import row_task_id


def training_order(tasks, protected, seed=42):
    protected_ids = {row_task_id(t) for t in protected}
    protected_products = {pid for t in protected for pid in gold_product_ids(t)}
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate training tasks")
    for task in tasks:
        if task["task_id"] in protected_ids or set(gold_product_ids(task)) & protected_products:
            raise ValueError("training/evaluation leakage")
    kinds = defaultdict(list)
    rng = random.Random(seed)
    for task in tasks:
        if task["task_type"] not in {"product", "shop", "voucher"}:
            raise ValueError("unsupported training task type")
        kinds[task["task_type"]].append(task)
    for kind in kinds:
        rng.shuffle(kinds[kind])
    ordered = []
    while any(kinds.values()):
        for kind in ("product", "shop", "voucher"):
            if kinds[kind]:
                ordered.append(kinds[kind].pop())
    if len(ordered) < 52:
        raise ValueError("need at least 52 eligible training tasks")
    return ordered


class Run(StageRunner):
    """Coordinate the five sampling rounds, teacher break and final evaluation."""

    def __init__(self, args):
        super().__init__(args)
        self.started = time.time()
        self.deadline = self.started + args.hours * 3600
        self.scale = args.hours / 6
        self.adapter = args.adapter_path

    def at(self, minutes):
        return self.started + minutes * 60 * self.scale

    def sample(self, dataset, directory, count, group, deadline, temperature):
        directory.mkdir(parents=True, exist_ok=True)
        return self.command(
            "shopgraph.training.rollout",
            [
                "--model-path",
                self.args.model_path,
                "--adapter-path",
                self.adapter,
                "--dataset",
                dataset,
                "--output",
                directory / "traces.jsonl",
                "--official-output",
                directory / "official.jsonl",
                "--base-url",
                self.args.base_url,
                "--generation-policy",
                "bounded-v1",
                "--temperature",
                temperature,
                "--max-new-tokens",
                1024,
                "--max-steps",
                12,
                "--limit",
                count,
                "--group-size",
                group,
                "--seed",
                42,
                "--bf16",
            ],
            directory.name + "-sample",
            deadline,
        )

    def enqueue(self, tasks):
        path = self.root / "teacher/data/queue.json"
        old = json.loads(path.read_text()) if path.exists() else []
        by_id = {t["task_id"]: t for t in old}
        for task in tasks:
            if len(by_id) < 12:
                by_id.setdefault(task["task_id"], task)
        write_json(path, list(by_id.values()))
        if self.teacher is None:
            path = self.root / "logs/teacher.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w") as log:
                self.teacher = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "shopgraph.training.replay.teacher",
                        "--run",
                        str(self.root / "teacher"),
                        "--config",
                        str(self.args.teacher_config),
                        "--deadline",
                        str(self.at(175)),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

    def auxiliary(self, sources, task_path, tokenizer):
        # Allocate branch sampling first; reserve the end of the window for actual updates.
        self.command(
            "shopgraph.experiments.branch_run",
            [
                "--model-path",
                self.args.model_path,
                "--adapter-path",
                self.adapter,
                "--tasks",
                task_path,
                "--sources",
                sources,
                "--output-dir",
                self.root / "credit",
                "--teacher-config",
                self.args.teacher_config,
                "--deadline",
                self.at(163),
                "--limit",
                4,
            ],
            "credit",
            self.at(164),
        )
        if self.teacher is not None:
            try:
                self.teacher.wait(timeout=max(0, self.at(175) - time.time()))
            except subprocess.TimeoutExpired:
                self.stop()
            else:
                if self.teacher.returncode:
                    raise RuntimeError("teacher process failed; inspect logs/teacher.log")
        teacher_file = self.root / "teacher/trajectories/completed.jsonl"
        teachers = [r for r in saved_traces(teacher_file) if r.get("accepted")]
        self.apply_auxiliary(teachers, tokenizer, self.at(177), self.at(180), self.at(184))

    def apply_auxiliary(self, teachers, tokenizer, prepare_by, sft_by, dpo_by):
        count, data = prepare_replay(teachers, tokenizer, self.root, self.args, prepare_by)
        if data is not None:
            self.aux_update("sft", data, sft_by)
        preferences = self.root / "credit/preferences.jsonl"
        if preferences.exists() and preferences.stat().st_size:
            self.aux_update("dpo", preferences, dpo_by)
        write_json(
            self.root / "reports/auxiliary.json",
            {
                "teacher_attempted_tasks": len(
                    list(jsonl_objects(self.root / "teacher/trajectories/started.jsonl"))
                )
                if (self.root / "teacher/trajectories/started.jsonl").exists()
                else 0,
                "teacher_accepted": len(teachers),
                "teacher_action_examples": count,
                "preference_pairs": len(list(jsonl_objects(preferences)))
                if preferences.exists()
                else 0,
            },
        )

    def aux_update(self, mode, data, deadline):
        output = self.root / "checkpoints" / ("aux-" + mode)
        success = self.command(
            "shopgraph.training.replay.auxiliary",
            [
                "--model-path",
                self.args.model_path,
                "--adapter-path",
                self.adapter,
                "--data",
                data,
                "--output-dir",
                output,
                "--mode",
                mode,
                "--max-length",
                self.args.max_length,
                "--deadline",
                deadline - 30,
            ],
            "aux-" + mode,
            deadline,
        )
        if success and (output / "final/adapter_model.safetensors").exists():
            self.adapter = output / "final"

    def update_policy(self, index, scored, deadline):
        output = self.root / "checkpoints" / f"round-{index}"
        success = self.command(
            "shopgraph.training.grpo.train",
            [
                "--model-path",
                self.args.model_path,
                "--adapter-path",
                self.adapter,
                "--reference-adapter-path",
                self.args.adapter_path,
                "--data",
                scored / "train.jsonl",
                "--output-dir",
                output,
                "--bf16",
                "--max-length",
                self.args.max_length,
                "--deadline",
                deadline - 30,
            ],
            f"round-{index}-update",
            deadline,
        )
        if success and (output / "final/adapter_model.safetensors").exists():
            self.adapter = output / "final"

    def run_round(self, index, fresh, by_id, pool, deadline):
        """Resample the selected questions, score complete groups and update the policy."""
        args = self.args
        replay = pool.select(2, exclude=[r["task_id"] for r in fresh]) if index > 1 else []
        for tid in replay:
            pool.mark(tid, "replay")
        batch = fresh + [by_id[tid] for tid in replay]
        dataset = self.root / "data" / f"round-{index}.jsonl"
        write_rows(dataset, batch)
        directory = self.root / "trajectories" / f"round-{index}"
        sample_deadline = deadline - 240 * self.scale
        self.sample(dataset, directory, len(batch), 4, sample_deadline, 1.0)
        traces_file = directory / "traces.jsonl"
        if not traces_file.exists():
            return []
        # A killed in-flight record is never converted into a failure.
        traces = saved_traces(traces_file)
        if any(trace.get("infrastructure_invalid") for trace in traces):
            raise ConnectionError("tool infrastructure disconnected; training stopped as requested")
        groups = defaultdict(list)
        for trace in traces:
            groups[trace["task_id"]].append(trace)
        traces = [r for group in groups.values() if len(group) == 4 for r in group]
        valid_file = directory / "complete-groups.jsonl"
        write_rows(valid_file, traces)
        enhanced_traces = []
        for trace in traces:
            trace = dict(trace)
            trace["reward_detail"] = score_trace(
                trace, by_id[trace["task_id"]], order_independent=True
            ).model_dump()
            enhanced_traces.append(trace)
        pool.update(enhanced_traces, str(self.adapter), f"round-{index}")
        if index <= 2 and args.teacher_config is not None:
            self.enqueue([by_id[tid] for tid in pool.teacher_candidates()])
        scored = self.root / "data" / f"scored-{index}"
        metadata = prepare_grpo_artifacts(
            dataset=dataset,
            trace_files=[valid_file],
            output_dir=scored,
            protected_datasets=args.protected + [args.evaluation],
            reward_round=index,
            reward_total_rounds=5,
            order_independent=True,
        )
        if metadata["diagnostics"]["selected_groups"]:
            self.update_policy(index, scored, deadline)
        write_json(
            self.root / "reports/state.json",
            {"completed_round": index, "adapter": str(self.adapter)},
        )
        return traces

    def execute(self):
        """Run the five stages from the initial SFT adapter through final evaluation."""
        args = self.args
        self.root.mkdir(parents=True, exist_ok=False)
        tasks = list(jsonl_objects(args.tasks))
        protected = [r for p in args.protected for r in jsonl_objects(p)]
        evaluation = list(jsonl_objects(args.evaluation))
        ordered = training_order(tasks, protected + evaluation)
        by_id = {t["task_id"]: t for t in tasks}
        write_rows(self.root / "data/candidate-order.jsonl", ordered[:52])
        write_rows(self.root / "data/evaluation.jsonl", evaluation)
        write_manifest(args, self.started, self.deadline)
        pool = FailurePool(self.root / "reports/failure-pool.json", set(by_id))
        cursor = 0
        sources = []
        deadlines = [self.at(65), self.at(129), self.at(215), self.at(245), self.at(275)]
        for index, deadline in enumerate(deadlines, start=1):
            if index == 3 and args.teacher_config is not None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
                (self.root / "teacher").mkdir(parents=True, exist_ok=True)
                (self.root / "teacher/closed").touch()
                write_rows(self.root / "data/credit-sources.jsonl", sources)
                self.auxiliary(self.root / "data/credit-sources.jsonl", args.tasks, tokenizer)
            if time.time() + 120 >= deadline:
                append_jsonl(
                    self.root / "reports/skipped-rounds.jsonl",
                    {"round": index, "reason": "time_budget"},
                )
                continue
            count = 12 if index == 1 else 10
            fresh = ordered[cursor : cursor + count]
            cursor += count
            traces = self.run_round(index, fresh, by_id, pool, deadline)
            if index <= 2 and args.teacher_config is not None:
                sources.extend(traces)

        self.sample(
            self.root / "data/evaluation.jsonl",
            self.root / "eval/final",
            len(evaluation),
            1,
            self.at(335),
            0,
        )
        write_summary(self.root, evaluation, pool, self.adapter, self.started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "adapter-path", "tasks", "evaluation", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protected", type=Path, action="append", required=True)
    parser.add_argument(
        "--base-url", default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631")
    )
    parser.add_argument(
        "--teacher-config",
        type=Path,
        help="Enable external teacher calls and branch sampling with this JSON config",
    )
    parser.add_argument("--old-sft", type=Path, help="Historical SFT JSONL for teacher replay")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--max-length", type=int, default=32768)
    args = parser.parse_args()
    if not 0 < args.hours <= 6:
        parser.error("hours must be in (0,6]")
    if args.output_dir.exists():
        parser.error("choose a new output directory")
    if (args.teacher_config is None) != (args.old_sft is None):
        parser.error("provide --teacher-config and --old-sft together")
    if args.teacher_config:
        from shopgraph.common.teacher_budget import validate_teacher

        config = json.loads(args.teacher_config.read_text())
        if not config.get("teachers"):
            parser.error("teacher config requires at least one teacher")
        if not 0 < float(config["budget_usd"]) <= 26:
            parser.error("teacher budget must be in (0, 26] USD")
        if config["shopping_url"].rstrip("/") != args.base_url.rstrip("/"):
            parser.error("teachers and students must use the same shopping service")
        teachers = list(config["teachers"])
        if "credit_teacher" in config:
            teachers.append(config["credit_teacher"])
        for teacher in teachers:
            validate_teacher(teacher["model"], teacher["paid"])
            for field in ("key_env", "url_env"):
                if not os.environ.get(teacher[field]):
                    parser.error(f"missing teacher environment variable {teacher[field]}")
    run = Run(args)

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        run.execute()
    except BaseException as exc:
        if run.root.exists():
            write_json(
                run.root / "reports/stopped.json",
                {
                    "exception_type": type(exc).__name__,
                    "time": time.time(),
                    "last_complete_adapter": str(run.adapter),
                },
            )
        raise
    finally:
        run.stop()


if __name__ == "__main__":
    main()
