from shopgraph.agent.actions import serialized_action
from shopgraph.experiments.credit import preference_pair


def result(success, valid=True):
    return {"success": success, "reward_valid": valid}


def test_credit_requires_reliable_terminal_difference():
    alternative = '<tool_call>{"name":"find_product","arguments":{"q":"hat"}}</tool_call>'
    assert preference_pair("bad", alternative, [result(False)] * 2, [result(True)] * 2)
    assert (
        preference_pair("bad", alternative, [result(False)] * 2, [result(True), result(False)])
        is None
    )
    assert (
        preference_pair("bad", alternative, [result(False, False)] * 2, [result(True)] * 2) is None
    )
    assert preference_pair("bad", "not a tool", [result(False)] * 2, [result(True)] * 2) is None


def test_intervention_replays_real_observations_and_rejects_changed_state(monkeypatch):
    import pytest

    from shopgraph.experiments.credit import InterventionAgent
    from shopgraph.training.rollout import LocalShoppingAgent

    class Client:
        changed = False

        def find_product(self, q):
            return [{"product_id": "a", "title": "changed" if self.changed else "hat"}]

        def view_product_information(self, product_ids):
            return [{"product_id": "a", "title": "hat"}]

    calls = [
        {"name": "find_product", "args": {"q": "hat"}},
        {"name": "view_product_information", "args": {"product_ids": "a"}},
        {"name": "recommend_product", "args": {"product_ids": "a"}},
    ]
    client = Client()
    original = LocalShoppingAgent(None, None, client, max_steps=3, generation_policy="bounded-v1")
    actions = iter(serialized_action([c]) for c in calls)
    monkeypatch.setattr(original, "_generate", lambda *a, **kw: next(actions))
    task = {"query": "Find one hat", "reward": {"product_id": "a"}}
    source = original.rollout(task)
    source["generation_events"] = [
        {"attempts": [{"raw_content": serialized_action([c])}]} for c in calls
    ]

    def agent():
        return InterventionAgent(
            None,
            None,
            client,
            source_trace=source,
            pivot=2,
            action=serialized_action([calls[-1]]),
            max_steps=3,
            generation_policy="bounded-v1",
        )

    assert agent().rollout(task)["reward_detail"]["success"]
    client.changed = True
    with pytest.raises(ValueError, match="observations changed"):
        agent().rollout(task)


def test_pivot_reserves_student_turns_and_targets_repetition():
    from shopgraph.experiments.credit import branch_pivot

    events = [
        {
            "attempts": [
                {
                    "raw_content": serialized_action(
                        [{"name": "find_product", "args": {"q": str(i)}}]
                    )
                }
            ]
        }
        for i in range(12)
    ]
    assert branch_pivot({"generation_events": events}) == 8
    events[3] = events[1]
    assert branch_pivot({"generation_events": events}) == 3
    assert branch_pivot({"generation_events": events[:2]}) == 1
    assert branch_pivot({"generation_events": events[:1]}) is None
