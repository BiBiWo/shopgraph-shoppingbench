import json

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from shopgraph.agent.graph import build_shop_graph
from shopgraph.agent.harness import (
    SessionHandle,
    ShoppingSession,
    compact_messages,
    project_observation,
)
from shopgraph.common.artifacts import trace_record, validate_canonical_trajectory
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.environment.tools import build_tools


def test_action_guard_blocks_details_never_seen_in_search():
    requests = []

    def handler(request):
        requests.append(request.url.path)
        return httpx.Response(200, json=[])

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        handle = SessionHandle(ShoppingSession(task_id="t1", query="q"))
        tools = {tool.name: tool for tool in build_tools(client, lambda: handle.session)}
        payload = json.loads(
            tools["view_product_information"].invoke({"product_ids": "not-visible"})
        )

    assert payload["action_guard_rejected"] is True
    assert payload["reason"].startswith("product_not_discovered_by_search")
    assert requests == []


def test_action_guard_allows_details_from_an_earlier_search_page():
    session = ShoppingSession(task_id="t1", query="q")
    session.record_search([{"product_id": "old"}], {})
    session.record_search([{"product_id": "new"}], {})

    assert session.guard("view_product_information", {"product_ids": "old"}) is None


def test_observation_projection_preserves_product_ids():
    payload = [{"product_id": "p1", "title": "x" * 20_000, "description": "y" * 20_000}]
    visible, metadata = project_observation("find_product", payload)
    assert visible[0]["product_id"] == "p1"
    assert metadata["truncated"] is True
    assert metadata["visible_chars"] <= metadata["budget_chars"]


def test_context_compaction_keeps_complete_recent_tool_group():
    messages = [
        HumanMessage(content="find shoes"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "find_product", "args": {"q": "old"}, "id": "old", "type": "tool_call"}
            ],
        ),
        ToolMessage(content="old" * 100, tool_call_id="old"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "find_product", "args": {"q": "new"}, "id": "new", "type": "tool_call"}
            ],
        ),
        ToolMessage(content="new result", tool_call_id="new"),
    ]
    visible, metadata = compact_messages(messages, budget_chars=200)
    assert [message.type for message in visible] == ["human", "ai", "tool"]
    assert visible[-1].content == "new result"
    assert metadata["compacted"] is True


def test_trace_record_contains_canonical_executed_and_blocked_events():
    record = trace_record(
        {
            "task_id": "t1",
            "query": "q",
            "status": "failure",
            "termination_reason": "max_steps",
            "actions": [
                {"tool": "find_product", "args": {"q": "q"}, "result": []},
                {
                    "tool": "view_product_information",
                    "args": {"product_ids": "p1"},
                    "result": {"action_guard_rejected": True},
                    "guard_rejected": True,
                },
            ],
        }
    )
    trajectory = record["trajectory"]
    validate_canonical_trajectory(trajectory)
    assert trajectory["schema_version"] == "shopgraph-trajectory-v2"
    assert [event["event_type"] for event in trajectory["events"]] == [
        "tool_step",
        "guard_rejection",
    ]
    assert trajectory["terminal"]["reason"] == "max_steps"


def test_graph_recovers_after_guard_rejects_direct_detail_call():
    class Model:
        def __init__(self):
            self.turn = 0

        def bind_tools(self, _tools, **_kwargs):
            return self

        def invoke(self, _messages):
            calls = [
                ("view_product_information", {"product_ids": "p1"}),
                ("find_product", {"q": "shoe", "page": 1}),
                ("view_product_information", {"product_ids": "p1"}),
                ("recommend_product", {"product_ids": "p1"}),
            ]
            name, args = calls[self.turn]
            self.turn += 1
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": args, "id": f"c{self.turn}", "type": "tool_call"}
                ],
            )

    detail_requests = 0

    def handler(request):
        nonlocal detail_requests
        if request.url.path == "/find_product":
            return httpx.Response(
                200,
                json=[{"product_id": "p1", "title": "shoe", "price": 10, "service": []}],
            )
        detail_requests += 1
        return httpx.Response(200, json=[{"product_id": "p1", "description": "shoe"}])

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        result = build_shop_graph(Model(), client, max_steps=6).invoke("find a shoe")

    assert result["status"] == "success"
    assert detail_requests == 1
    assert [action["tool"] for action in result["actions"]][-1] == "recommend_product"
    assert result["harness"]["blocked_actions"][0]["tool"] == "view_product_information"
