"""Supervise deadline-bound subprocesses and their shared shopping service."""

import os
import signal
import subprocess
import sys
import time

from shopgraph.common.artifacts import append_jsonl


class StageRunner:
    def __init__(self, args):
        self.args = args
        self.root = args.output_dir
        self.teacher = None
        self.child = None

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
