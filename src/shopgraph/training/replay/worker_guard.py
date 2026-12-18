"""Tie a recovered teacher worker to the original training parent and deadline."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def parent_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] in {"Z", "X"} else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def guard(parent_pid, deadline, command, log_path, *, stop_file=None):
    identity = parent_identity(parent_pid)
    if identity is None:
        raise ProcessLookupError("training parent is no longer alive")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    reason = "worker_finished"
    with log_path.open("a") as log:
        child = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while child.poll() is None:
                if parent_identity(parent_pid) != identity:
                    reason = "training_parent_stopped"
                    break
                if time.time() >= deadline or (stop_file is not None and stop_file.exists()):
                    reason = "deadline_or_stop"
                    break
                time.sleep(0.5)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
    return {"worker_pid": child.pid, "returncode": child.returncode, "reason": reason}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    result = guard(
        args.parent,
        args.deadline,
        [
            sys.executable,
            "-u",
            "-m",
            "shopgraph.training.replay.teacher",
            "--run",
            str(args.run),
            "--config",
            str(args.config),
            "--deadline",
            str(args.deadline),
            "--retry-infrastructure",
        ],
        args.run.parent / "logs/teacher-recovered.log",
        stop_file=args.run.parent / "reports/stopped.json",
    )
    result.update(guardian_pid=os.getpid(), parent_pid=args.parent)
    (args.run / f"reports/worker-guard-{os.getpid()}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (args.run / "reports/recovered-worker.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
