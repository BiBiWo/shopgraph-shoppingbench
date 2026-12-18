from concurrent.futures import ThreadPoolExecutor

import pytest

from shopgraph.common.artifacts import append_jsonl
from shopgraph.common.teacher_budget import Budget, BudgetExhausted, validate_teacher
from shopgraph.data.multi_teacher import eligibility, prepare


def test_budget_concurrent_and_unknown_calls_remain_reserved(tmp_path):
    budget = Budget(tmp_path / "budget.sqlite", 0.12)

    def call(_):
        try:
            return budget.reserve("gpt-6.1-terra", 10000, 2000)
        except BudgetExhausted:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(call, range(8)))
    assert sum(i is not None for i in ids) == 2
    assert budget.summary()["accounted_usd"] <= 0.12
    budget.settle(next(i for i in ids if i), {"input_tokens": 100, "output_tokens": 100})
    assert Budget(tmp_path / "budget.sqlite", 0.12).summary()["accounted_usd"] < 0.06


def test_forbidden_models():
    for model, paid in [("gpt-6.2-astra", True), ("ASTRA", False), ("gpt-4.1", True)]:
        with pytest.raises(ValueError):
            validate_teacher(model, paid)


def test_authorized_sol61_uses_verified_standard_rates(tmp_path):
    validate_teacher("gpt-6.1-sol", True)
    budget = Budget(tmp_path / "sol61.sqlite", 0.1)
    call = budget.reserve("gpt-6.1-sol", 1000, 128)
    budget.settle(call, {"input_tokens": 100, "output_tokens": 100})
    assert budget.summary()["by_model"]["gpt-6.1-sol"]["accounted_usd"] == pytest.approx(0.0012)


def test_recovery_allowed_but_no_evidence_rejected():
    trace = {
        "agent_completed": True,
        "verifier_passed": True,
        "repeat_count": 1,
        "reward_detail": {"reward_valid": True, "success": True},
        "selected_product_ids": ["p"],
        "actions": [
            {"tool": "find_product", "result": []},
            {"tool": "view_product_information", "result": [{"product_id": "p"}]},
        ],
    }
    assert eligibility(trace) == []
    trace["selected_product_ids"] = ["unknown"]
    assert "missing_recommendation_evidence" in eligibility(trace)


def test_prepare_excludes_protected_and_interleaves(tmp_path):
    source, protected = tmp_path / "source.jsonl", tmp_path / "protected.jsonl"
    protected.write_text('{"task_id":"p","query":"do not train this"}\n')
    for kind in ["product", "shop", "voucher"]:
        append_jsonl(
            source, {"task_id": kind, "task_type": kind, "query": kind + " independent task"}
        )
    append_jsonl(source, {"task_id": "p", "task_type": "product", "query": "do not train this"})
    (tmp_path / "reports").mkdir()
    result = prepare(source, [protected], tmp_path, per_type=1)
    assert [t["task_type"] for t in result] == ["product", "shop", "voucher"]


def test_budget_missing_usage_keeps_reservation(tmp_path):
    budget = Budget(tmp_path / "budget.sqlite", 0.06)
    call = budget.reserve("gpt-6.1-terra", 10000, 2000)
    budget.settle(call, None)
    with pytest.raises(BudgetExhausted):
        budget.reserve("gpt-6.1-terra", 10000, 2000)


def test_graph_rules_only_does_not_extract_teacher_intent():
    from langchain_core.messages import AIMessage

    from shopgraph.agent.graph import build_shop_graph

    class Model:
        def bind_tools(self, *args, **kwargs):
            return self

        def with_structured_output(self, *args, **kwargs):
            raise AssertionError("Teacher-specific intent extraction is forbidden in pilot")

        def invoke(self, messages):
            return AIMessage(content="No result.")

    state = build_shop_graph(Model(), object(), intent_mode="rules_only").invoke("Find headphones")
    assert state["intent"]["requested_count"] == 1


def test_astra_standard_pricing_counts_cache_once(tmp_path):
    model = "gpt-6.3-astra"
    validate_teacher(model, True)
    with pytest.raises(ValueError):
        validate_teacher(model, False)
    budget = Budget(tmp_path / "astra.sqlite", 1, standard_30m=True)
    call = budget.reserve(model, 10000, 1000)
    budget.settle(
        call,
        {
            "input_tokens": 1000,
            "output_tokens": 200,
            "input_token_details": {"cache_read": 500, "cache_creation": 400},
        },
    )
    assert budget.summary()["accounted_usd"] == pytest.approx(0.013)
    missing = budget.reserve(model, 10000, 1000)
    budget.settle(
        missing, {"input_tokens": 20, "output_tokens": 1, "input_token_details": {"cache_read": 30}}
    )
    assert budget.summary()["by_model"][model]["unsettled"] == 1
