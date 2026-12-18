"""Time-bounded curriculum GRPO with failure replay and teacher repair stages."""

import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from ..artifacts import append_jsonl
from ..dataset import jsonl_objects
from ..local_rollout import BOUNDED_INSTRUCTION, row_task_id
from ..reward import gold_product_ids, score_trace
from ..sft import load_examples, training_messages
from .data import prepare_grpo_artifacts
from .failure_pool import FailurePool


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def saved_traces(path):
    """A deadline may interrupt only the final append; never accept earlier corruption."""
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if any(value.strip() for value in lines[index + 1 :]):
                raise ValueError("corrupt trajectory before final append") from None
            path.with_suffix(".interrupted-append").write_bytes(line)
    return rows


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


class Run:
    def __init__(self, args):
        self.args = args
        self.root = args.output_dir
        self.started = time.time()
        self.deadline = self.started + args.hours * 3600
        self.scale = args.hours / 6
        self.adapter = args.adapter_path
        self.teacher = None
        self.child = None

    def at(self, minutes):
        return self.started + minutes * 60 * self.scale

    def command(self, module, arguments, name, deadline):
        if time.time() + 5 >= deadline:
            return False
        path = self.root / "logs" / (name + ".log")
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", module, *map(str, arguments)]
        record = {"stage": name, "command": command, "started": time.time()}
        with path.open("w") as log:
            self.child = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                next_health = time.time() + 30
                while self.child.poll() is None:
                    if time.time() >= deadline:
                        raise subprocess.TimeoutExpired(command, deadline - record["started"])
                    time.sleep(1)
                    if time.time() >= next_health:
                        # HTTP 404 also proves a live tunnel; only transport failures stop the run.
                        from urllib.error import HTTPError
                        from urllib.request import urlopen

                        try:
                            with urlopen(self.args.base_url, timeout=5):
                                pass
                        except HTTPError:
                            pass
                        except OSError as exc:
                            self.stop()
                            raise ConnectionError(
                                "tool tunnel disconnected; activity stopped"
                            ) from exc
                        next_health = time.time() + 30
                record["exit_code"] = self.child.returncode
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGTERM)
                try:
                    self.child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    self.child.wait()
                record["deadline_exceeded"] = True
                record["exit_code"] = self.child.returncode
        self.child = None
        record["finished"] = time.time()
        append_jsonl(self.root / "reports/stages.jsonl", record)
        if record["exit_code"] != 0 and not record.get("deadline_exceeded"):
            raise RuntimeError(f"stage {name} failed; inspect {path}")
        return record["exit_code"] == 0

    def stop(self):
        for child in (self.child, self.teacher):
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()

    def sample(self, dataset, directory, count, group, deadline, temperature):
        directory.mkdir(parents=True, exist_ok=True)
        return self.command(
            "shopgraph.local_rollout",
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
                        "shopgraph.grpo.teacher",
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
            "shopgraph.grpo.branch_run",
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
        teacher_examples = []
        for trace in teachers:
            from ..collection import sft_row

            single = self.root / "data" / "teacher-example.jsonl"
            write_rows(single, [sft_row(trace)])
            teacher_examples.extend(
                (trace["task_id"], e)
                for e in load_examples(tokenizer, single, self.args.max_length)
            )
        if teacher_examples and time.time() < prepare_by:
            # Build a bounded stream by action-token mass, rather than trajectory count.
            old_rows = list(jsonl_objects(self.args.old_sft))
            random.Random(42).shuffle(old_rows)
            old_examples = []
            target = 3 * sum(sum(token != -100 for token in e.labels) for _, e in teacher_examples)
            old_tokens = 0
            for row in old_rows:
                row["messages"] = training_messages(row)
                row["messages"][0]["content"] += BOUNDED_INSTRUCTION
                single = self.root / "data" / "old-example.jsonl"
                write_rows(single, [row])
                try:
                    examples = load_examples(tokenizer, single, self.args.max_length)
                except ValueError:
                    continue
                old_examples.extend((row["task_id"], e) for e in examples)
                old_tokens += sum(sum(t != -100 for t in e.labels) for e in examples)
                if old_tokens >= target:
                    break
            stream = []
            for kind, examples in [("new_teacher", teacher_examples), ("old_replay", old_examples)]:
                for task_id, example in examples:
                    boundary = next(i for i, value in enumerate(example.labels) if value != -100)
                    stream.append(
                        {
                            "task_id": task_id,
                            "source": kind,
                            "prompt_ids": example.input_ids[:boundary],
                            "action_ids": example.input_ids[boundary:],
                        }
                    )
            write_rows(self.root / "data/auxiliary-sft.jsonl", stream)
            self.aux_update("sft", self.root / "data/auxiliary-sft.jsonl", sft_by)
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
                "teacher_action_examples": len(teacher_examples),
                "preference_pairs": len(list(jsonl_objects(preferences)))
                if preferences.exists()
                else 0,
            },
        )

    def aux_update(self, mode, data, deadline):
        output = self.root / "checkpoints" / ("aux-" + mode)
        success = self.command(
            "shopgraph.grpo.auxiliary",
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

    def execute(self):
        args = self.args
        self.root.mkdir(parents=True, exist_ok=False)
        tasks = list(jsonl_objects(args.tasks))
        protected = [r for p in args.protected for r in jsonl_objects(p)]
        evaluation = list(jsonl_objects(args.evaluation))
        ordered = training_order(tasks, protected + evaluation)
        by_id = {t["task_id"]: t for t in tasks}
        write_rows(self.root / "data/candidate-order.jsonl", ordered[:52])
        write_rows(self.root / "data/evaluation.jsonl", evaluation)
        manifest = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "protected"
        }
        manifest.update(
            started=self.started,
            deadline=self.deadline,
            initial_evaluation=False,
            input_hashes={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [args.tasks, args.evaluation, args.old_sft, *args.protected]
                if p is not None
            },
            target_unique_tasks=52,
            target_main_trajectories=240,
        )
        manifest["code_sha256"] = {
            str(p.relative_to(Path(__file__).resolve().parent.parent)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in Path(__file__).resolve().parent.parent.rglob("*.py")
        }
        manifest["initial_adapter_sha256"] = hashlib.sha256(
            (args.adapter_path / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        write_json(self.root / "reports/manifest.json", manifest)
        pool = FailurePool(self.root / "reports/failure-pool.json", set(by_id))
        cursor = 0
        sources = []
        deadlines = [self.at(65), self.at(129), self.at(215), self.at(245), self.at(275)]
        for index in range(1, 6):
            if index == 3 and args.teacher_config is not None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
                (self.root / "teacher").mkdir(parents=True, exist_ok=True)
                (self.root / "teacher/closed").touch()
                write_rows(self.root / "data/credit-sources.jsonl", sources)
                self.auxiliary(self.root / "data/credit-sources.jsonl", args.tasks, tokenizer)
            if time.time() + 120 >= deadlines[index - 1]:
                append_jsonl(
                    self.root / "reports/skipped-rounds.jsonl",
                    {"round": index, "reason": "time_budget"},
                )
                continue
            count = 12 if index == 1 else 10
            fresh = ordered[cursor : cursor + count]
            cursor += count
            replay = pool.select(2, exclude=[r["task_id"] for r in fresh]) if index > 1 else []
            for tid in replay:
                pool.mark(tid, "replay")
            batch = fresh + [by_id[tid] for tid in replay]
            dataset = self.root / "data" / f"round-{index}.jsonl"
            write_rows(dataset, batch)
            directory = self.root / "trajectories" / f"round-{index}"
            sample_deadline = deadlines[index - 1] - 240 * self.scale
            self.sample(dataset, directory, len(batch), 4, sample_deadline, 1.0)
            traces_file = directory / "traces.jsonl"
            if not traces_file.exists():
                continue
            # A killed in-flight record is never converted into a failure.
            traces = saved_traces(traces_file)
            if any(trace.get("infrastructure_invalid") for trace in traces):
                raise ConnectionError(
                    "tool infrastructure disconnected; training stopped as requested"
                )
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
                sources.extend(traces)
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
                output = self.root / "checkpoints" / f"round-{index}"
                success = self.command(
                    "shopgraph.grpo.train",
                    [
                        "--model-path",
                        args.model_path,
                        "--adapter-path",
                        self.adapter,
                        "--reference-adapter-path",
                        args.adapter_path,
                        "--data",
                        scored / "train.jsonl",
                        "--output-dir",
                        output,
                        "--bf16",
                        "--max-length",
                        args.max_length,
                        "--deadline",
                        deadlines[index - 1] - 30,
                    ],
                    f"round-{index}-update",
                    deadlines[index - 1],
                )
                if success and (output / "final/adapter_model.safetensors").exists():
                    self.adapter = output / "final"
            write_json(
                self.root / "reports/state.json",
                {"completed_round": index, "adapter": str(self.adapter)},
            )
        self.sample(
            self.root / "data/evaluation.jsonl",
            self.root / "eval/final",
            len(evaluation),
            1,
            self.at(335),
            0,
        )
        final_file = self.root / "eval/final/traces.jsonl"
        results = []
        eval_tasks = {r["task_id"]: r for r in evaluation}
        if final_file.exists():
            for trace in saved_traces(final_file):
                enhanced = score_trace(
                    trace, eval_tasks[trace["task_id"]], order_independent=True
                ).model_dump()
                results.append(
                    {
                        "task_id": trace["task_id"],
                        "task_type": trace["task_type"],
                        "original": trace["reward_detail"],
                        "enhanced": enhanced,
                    }
                )
        write_rows(self.root / "reports/final-paired-scores.jsonl", results)
        saved = [
            r
            for p in (self.root / "trajectories").glob("round-*/traces.jsonl")
            for r in saved_traces(p)
        ]
        updates = {
            str(p.relative_to(self.root)): json.loads(p.read_text())
            for p in (self.root / "checkpoints").glob("*/training.json")
        }
        for field, path in [
            ("teacher_attempts", self.root / "teacher/trajectories/started.jsonl"),
            ("branch_attempts", self.root / "credit/attempts.jsonl"),
        ]:
            if path.exists():
                for tid in {r["task_id"] for r in saved_traces(path)}:
                    if tid in pool.state["tasks"]:
                        pool.state["tasks"][tid][field] = 1
        pool.save()
        write_json(
            self.root / "reports/RESULT.json",
            {
                "adapter": str(self.adapter),
                "evaluated": len(results),
                "planned_evaluation": len(evaluation),
                "original_success": sum(r["original"]["success"] for r in results),
                "enhanced_success": sum(r["enhanced"]["success"] for r in results),
                "invalid": sum(not r["enhanced"]["reward_valid"] for r in results),
                "wall_seconds": time.time() - self.started,
                "initial_evaluation": False,
                "saved_main_trajectories": len(saved),
                "distinct_sampled_training_tasks": len({t["task_id"] for t in saved}),
                "updates": updates,
                "comparison_note": "Historical scores remain reference only when harness/scorer differs.",
            },
        )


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
        from ..teacher_budget import validate_teacher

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
