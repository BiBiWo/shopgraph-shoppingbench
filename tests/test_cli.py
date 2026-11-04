import argparse
import json
import time

import httpx

from shopgraph import cli


class _BrokenAgent:
    def invoke(self, *_args, **_kwargs):
        raise TimeoutError("teacher timed out")


class _FlakyAgent:
    def __init__(self):
        self.calls = 0

    def invoke(self, query, task_type, task_id=None):
        self.calls += 1
        if self.calls < 3:
            error = type("OpenAITimeoutError", (Exception,), {})
            raise error("temporary")
        return {"query": query, "task_type": task_type, "task_id": task_id}


def test_model_uses_sjtu_timeout_and_rate_limit(monkeypatch):
    captured = {}
    monkeypatch.setenv("TEST_MODEL_KEY", "configured")
    monkeypatch.setattr(cli, "ChatOpenAI", lambda **kwargs: captured.update(kwargs) or kwargs)
    args = argparse.Namespace(
        api_key_env="TEST_MODEL_KEY",
        model="qwen",
        model_base_url="https://models.sjtu.edu.cn/api/v1",
        model_connect_timeout=30,
        model_timeout=600,
        model_rpm=8,
        model_retries=2,
    )

    cli._model(args)

    assert isinstance(captured["timeout"], httpx.Timeout)
    assert captured["timeout"].connect == 30
    assert captured["timeout"].read == 600
    assert captured["max_retries"] == 2
    assert captured["rate_limiter"] is not None


def test_benchmark_records_per_task_errors(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps({"task_id": "t1", "query": "q"}) + "\n")
    monkeypatch.setattr(cli, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(cli, "ShoppingBenchClient", lambda *_args: _Client())
    args = argparse.Namespace(
        task_type="product",
        agent="shopgraph",
        output_dir=str(tmp_path / "out"),
        resume=False,
        base_url="http://example.test",
        dataset=str(dataset),
        limit=None,
        task_retries=0,
        retry_backoff=0,
        task_timeout=None,
    )

    cli.benchmark(args)

    trace = json.loads((tmp_path / "out/product.shopgraph.traces.jsonl").read_text())
    assert trace["task_id"] == "t1"
    assert trace["status"] == "error"
    assert trace["error"]["type"] == "TimeoutError"
    assert "task_id=t1 error=TimeoutError: teacher timed out (moving to next task)" in capsys.readouterr().err


def test_task_retry_recovers_transient_model_errors():
    agent = _FlakyAgent()
    state, attempts, error = cli._run_task_with_retries(
        agent, "q", "product", "id", retries=3, backoff=0, sleep=lambda _: None
    )
    assert error is None
    assert attempts == 3
    assert state["task_id"] == "id"


def test_benchmark_resume_skips_an_interrupted_jsonl_record(tmp_path, monkeypatch):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps({"task_id": "t1", "query": "q"}) + "\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "product.shopgraph.traces.jsonl").write_text('{"query": "partial')
    monkeypatch.setattr(cli, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(cli, "ShoppingBenchClient", lambda *_args: _Client())
    args = argparse.Namespace(
        task_type="product", agent="shopgraph", output_dir=str(out), resume=True,
        base_url="http://example.test", dataset=str(dataset), limit=None,
        task_retries=0, retry_backoff=0, task_timeout=None,
    )
    cli.benchmark(args)
    assert '"task_id": "t1"' in (out / "product.shopgraph.traces.jsonl").read_text()


def test_benchmark_stops_retrying_after_error_attempt_cap(tmp_path, monkeypatch):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps({"task_id": "t1", "query": "q"}) + "\n")
    out = tmp_path / "out"
    out.mkdir()
    trace = {"task_id": "t1", "query": "q", "status": "error"}
    (out / "product.shopgraph.traces.jsonl").write_text(
        json.dumps(trace) + "\n" + json.dumps(trace) + "\n"
    )
    monkeypatch.setattr(cli, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(cli, "ShoppingBenchClient", lambda *_args: _Client())
    args = argparse.Namespace(
        task_type="product", agent="shopgraph", output_dir=str(out), resume=True,
        retry_errors=True, max_error_attempts=2, base_url="http://example.test",
        dataset=str(dataset), limit=None, task_retries=0, retry_backoff=0,
        task_timeout=None,
    )

    cli.benchmark(args)

    assert len((out / "product.shopgraph.traces.jsonl").read_text().splitlines()) == 2


def test_task_deadline_stops_hung_attempt():
    class SlowAgent:
        def invoke(self, *_args, **_kwargs):
            time.sleep(1)

    state, attempts, error = cli._run_task_with_retries(
        SlowAgent(),
        "q",
        "product",
        "id",
        retries=0,
        backoff=0,
        task_timeout=0.01,
    )
    assert state is None
    assert attempts == 1
    assert isinstance(error, cli.TaskDeadlineError)


class _Client:
    def close(self):
        pass
