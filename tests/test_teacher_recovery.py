import os
import subprocess
import sys
import time

from shopgraph.training.replay.teacher import recoverable_tasks
from shopgraph.training.replay.worker_guard import guard, parent_identity


def test_only_uncompleted_infrastructure_tasks_retry_once():
    started = [
        {"task_id": t}
        for t in ["network", "semantic", "complete", "twice", "twice", "decoder", "decoder"]
    ]
    errors = [
        {"task_id": t, "error_type": e}
        for t, e in [
            ("network", "OpenAIConnectionError"),
            ("semantic", "ValueError"),
            ("complete", "OpenAIConnectionError"),
            ("twice", "TimeoutError"),
            ("decoder", "TransportDecoderError"),
        ]
    ]
    assert recoverable_tasks(started, errors, [{"task_id": "complete"}]) == {"network", "decoder"}


def test_recovered_worker_stops_when_training_parent_dies(tmp_path, monkeypatch):
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    # The local exec sandbox's /proc mount may use a different PID namespace.
    # Use the real subprocess handle for parent liveness while testing actual child termination.
    monkeypatch.setattr(
        "shopgraph.training.replay.worker_guard.parent_identity",
        lambda pid: "same-start-time" if parent.poll() is None else None,
    )
    try:
        result = guard(
            parent.pid,
            time.time() + 15,
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path / "worker.log",
        )
        assert result["reason"] == "training_parent_stopped"
        assert result["returncode"] != 0
    finally:
        parent.wait()
    import pytest

    with pytest.raises(ProcessLookupError):
        os.kill(result["worker_pid"], 0)


def test_parent_identity_uses_start_time_and_rejects_zombies(monkeypatch):
    from pathlib import Path

    fields = ["R"] + ["0"] * 18 + ["unique-start-time"]
    monkeypatch.setattr(Path, "read_text", lambda path: "123 (worker name) " + " ".join(fields))
    assert parent_identity(123) == "unique-start-time"
    fields[0] = "Z"
    assert parent_identity(123) is None


def test_teacher_can_use_explicit_proxy_without_contacting_network(tmp_path, monkeypatch):
    from shopgraph.common.teacher_budget import Budget
    from shopgraph.data.multi_teacher import Teacher

    monkeypatch.setenv("TEST_TEACHER_KEY", "unit-test-placeholder")
    monkeypatch.setenv("TEST_TEACHER_URL", "https://api.openai.com/v1")
    config = {
        "name": "terra",
        "model": "gpt-6.1-terra",
        "paid": True,
        "key_env": "TEST_TEACHER_KEY",
        "url_env": "TEST_TEACHER_URL",
        "max_output": 32,
        "rpm": None,
        "http_proxy": "http://127.0.0.1:1",
    }
    teacher = Teacher(config, tmp_path, "test-task", Budget(tmp_path / "budget.sqlite", 3))
    assert teacher.model.openai_proxy == "http://127.0.0.1:1"
    assert teacher.model.default_headers["Accept-Encoding"] == "identity"


def test_paused_teacher_never_instantiates_client_or_reserves_budget(tmp_path, monkeypatch):
    import pytest

    from shopgraph.training.replay.teacher import TeacherUnavailable, next_teacher_action

    def unexpected_call(*args, **kwargs):
        raise AssertionError("paused teacher must not reach network client or budget")

    monkeypatch.setattr("shopgraph.training.replay.teacher.Teacher", unexpected_call)
    with pytest.raises(TeacherUnavailable):
        next_teacher_action({"requests_paused": True}, tmp_path, "task", None, [], time.time() + 60)
