import httpx
from langchain_core.messages import AIMessage

from shopgraph.client import ShoppingBenchClient
from shopgraph.domain import IntentSpec
from shopgraph.graph import build_shop_graph


class FakeStructuredModel:
    def invoke(self, _prompt):
        return IntentSpec(task_type="product", requested_count=1, budget=100)


class FakeToolCallingModel:
    def __init__(self):
        self.turn = 0

    def with_structured_output(self, _schema):
        return FakeStructuredModel()

    def bind_tools(self, _tools, **_kwargs):
        return self

    def invoke(self, _messages):
        calls = [
            ("find_product", {"q": "running shoes", "page": 1}),
            ("view_product_information", {"product_ids": "p1"}),
            ("recommend_product", {"product_ids": "p1"}),
        ]
        name, args = calls[self.turn]
        self.turn += 1
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"call-{self.turn}", "type": "tool_call"}
            ],
        )


def test_graph_runs_search_inspection_and_verified_recommendation():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/find_product":
            return httpx.Response(
                200,
                json=[
                    {
                        "product_id": "p1",
                        "shop_id": "s1",
                        "title": "Running shoes",
                        "price": 90,
                        "service": [],
                    }
                ],
            )
        return httpx.Response(
            200,
            json=[{"product_id": "p1", "description": "Lightweight running shoes"}],
        )

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        graph = build_shop_graph(FakeToolCallingModel(), client, max_steps=5)
        result = graph.invoke("Find running shoes with a budget of 100", "product")

    assert result["status"] == "success"
    assert result["agent_completed"] is True
    assert result["verifier_passed"] is True
    assert result["official_success"] is None
    assert len(result["task_id"]) == 24
    assert result["selected_product_ids"] == ["p1"]
    assert [action["tool"] for action in result["actions"]] == [
        "find_product",
        "view_product_information",
        "recommend_product",
    ]
    assert result["verification"]["valid"] is True
