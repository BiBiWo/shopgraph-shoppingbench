import argparse
import asyncio
import json
import time

import httpx

from shopgraph.cli import parser
from shopgraph.commands import run
from shopgraph.common.rate_limit import SharedFileRateLimiter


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
    monkeypatch.setattr(run, "ChatOpenAI", lambda **kwargs: captured.update(kwargs) or kwargs)
    args = argparse.Namespace(
        api_key_env="TEST_MODEL_KEY",
        model="qwen",
        model_base_url="https://models.sjtu.edu.cn/api/v1",
        model_connect_timeout=30,
        model_timeout=600,
        model_max_tokens=768,
        model_rpm=6,
        model_retries=2,
    )

    run._model(args)

    assert isinstance(captured["timeout"], httpx.Timeout)
    assert captured["timeout"].connect == 30
    assert captured["timeout"].read == 600
    assert captured["max_retries"] == 2
    assert captured["max_tokens"] == 768
    assert captured["rate_limiter"] is not None
    assert isinstance(captured["rate_limiter"], SharedFileRateLimiter)
    assert captured["http_client"].trust_env is True
    assert captured["http_client"]._transport._pool._max_keepalive_connections == 0
    assert captured["http_async_client"].trust_env is True
    assert captured["http_async_client"]._transport._pool._max_keepalive_connections == 0
    assert captured["http_socket_options"] == ()
    captured["http_client"].close()
    asyncio.run(captured["http_async_client"].aclose())


def test_default_task_deadline_bounds_recovery_time():
    args = parser().parse_args(["run", "find shoes"])

    assert args.task_timeout == 240
    assert args.model_timeout == 90
    assert args.intent_mode == "deterministic"


def test_fallback_model_is_used_after_first_attempt():
    args = argparse.Namespace(
        model="deepseek-chat", fallback_model="qwen", task_timeout=60, fallback_task_timeout=300
    )

    assert run._attempt_args(args, 0) is args
    assert run._attempt_args(args, 1).model == "qwen"
    assert run._attempt_args(args, 1).task_timeout == 300
    assert args.model == "deepseek-chat"


def test_benchmark_records_per_task_errors(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps({"task_id": "t1", "query": "q"}) + "\n")
    monkeypatch.setattr(run, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(run, "ShoppingBenchClient", lambda *_args: _Client())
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

    run.benchmark(args)

    trace = json.loads((tmp_path / "out/product.shopgraph.traces.jsonl").read_text())
    assert trace["task_id"] == "t1"
    assert trace["status"] == "error"
    assert trace["error"]["type"] == "TimeoutError"
    assert (
        "task_id=t1 error=TimeoutError: teacher timed out (moving to next task)"
        in capsys.readouterr().err
    )


def test_task_retry_recovers_transient_model_errors():
    agent = _FlakyAgent()
    state, attempts, error = run._run_task_with_retries(
        agent, "q", "product", "id", retries=3, backoff=0, sleep=lambda _: None
    )
    assert error is None
    assert attempts == 3
    assert state["task_id"] == "id"


def test_transient_model_error_accepts_restored_remote_5xx_status():
    remote_error = type("UnknownProviderError", (RuntimeError,), {})("gateway failed")
    remote_error.status_code = 503

    assert run._transient_model_error(remote_error)


def test_fatal_collection_error_stops_auth_and_balance_failures():
    error = type("ProviderError", (RuntimeError,), {})()
    error.status_code = 402

    assert run._fatal_collection_error(error)
    assert not run._fatal_collection_error(None)


def test_error_message_redacts_provider_api_key_echo():
    assert "secret" not in run._safe_error_message(Exception("api_key: secret, rate limited"))


def test_benchmark_resume_skips_an_interrupted_jsonl_record(tmp_path, monkeypatch):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps({"task_id": "t1", "query": "q"}) + "\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "product.shopgraph.traces.jsonl").write_text('{"query": "partial')
    monkeypatch.setattr(run, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(run, "ShoppingBenchClient", lambda *_args: _Client())
    args = argparse.Namespace(
        task_type="product",
        agent="shopgraph",
        output_dir=str(out),
        resume=True,
        base_url="http://example.test",
        dataset=str(dataset),
        limit=None,
        task_retries=0,
        retry_backoff=0,
        task_timeout=None,
    )
    run.benchmark(args)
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
    monkeypatch.setattr(run, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(run, "ShoppingBenchClient", lambda *_args: _Client())
    args = argparse.Namespace(
        task_type="product",
        agent="shopgraph",
        output_dir=str(out),
        resume=True,
        retry_errors=True,
        max_error_attempts=2,
        base_url="http://example.test",
        dataset=str(dataset),
        limit=None,
        task_retries=0,
        retry_backoff=0,
        task_timeout=None,
    )

    run.benchmark(args)

    assert len((out / "product.shopgraph.traces.jsonl").read_text().splitlines()) == 2


def test_benchmark_excludes_only_verified_external_successes(tmp_path, monkeypatch):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"task_id": task_id, "query": query})
            for task_id, query in (("done", "already solved"), ("retry", "run this one"))
        )
        + "\n"
    )
    prior = tmp_path / "prior.jsonl"
    prior.write_text(
        json.dumps(
            {
                "task_id": "done",
                "termination_reason": "verified_recommendation",
                "verifier_passed": True,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(run, "_agent", lambda *_args: _BrokenAgent())
    monkeypatch.setattr(run, "ShoppingBenchClient", lambda *_args: _Client())
    args = argparse.Namespace(
        task_type="product",
        agent="shopgraph",
        output_dir=str(tmp_path / "out"),
        resume=False,
        exclude_success_trace=[str(prior)],
        base_url="http://example.test",
        dataset=str(dataset),
        limit=None,
        task_retries=0,
        retry_backoff=0,
        task_timeout=None,
    )

    run.benchmark(args)

    trace = json.loads((tmp_path / "out/product.shopgraph.traces.jsonl").read_text())
    assert trace["task_id"] == "retry"


def test_task_deadline_stops_hung_attempt():
    class SlowAgent:
        def invoke(self, *_args, **_kwargs):
            time.sleep(1)

    state, attempts, error = run._run_task_with_retries(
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
    assert isinstance(error, run.TaskDeadlineError)


class _Client:
    def close(self):
        pass


def test_console_scripts_resolve_to_importable_functions():
    import importlib
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert set(project["scripts"]) == {
        "shopgraph",
        "shopgraph-sft",
        "shopgraph-local-rollout",
        "shopgraph-grpo",
        "shopgraph-train",
    }
    for entry in project["scripts"].values():
        module, function = entry.split(":")
        assert callable(getattr(importlib.import_module(module), function))
