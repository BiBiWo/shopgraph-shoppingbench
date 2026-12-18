import httpx
from langchain_core.messages import AIMessage

from shopgraph.agent.graph import build_shop_graph
from shopgraph.common.domain import IntentSpec
from shopgraph.environment.client import ShoppingBenchClient


class FakeStructuredModel:
    def invoke(self, _prompt):
        return IntentSpec(task_type="product", requested_count=1, budget=100)


class FakeToolCallingModel:
    def __init__(self):
        self.turn = 0
        self.bound_tool_sets = []

    def with_structured_output(self, _schema):
        return FakeStructuredModel()

    def bind_tools(self, _tools, **_kwargs):
        self.bound_tool_sets.append([tool.name for tool in _tools])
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


class FakeBatchedSearchModel(FakeToolCallingModel):
    def invoke(self, _messages):
        calls = [
            [
                {
                    "name": "find_product",
                    "args": {"q": "running shoes", "page": 1},
                    "id": "search-1",
                    "type": "tool_call",
                },
                {
                    "name": "find_product",
                    "args": {"q": "trail shoes", "page": 1},
                    "id": "search-2",
                    "type": "tool_call",
                },
            ],
            [
                {
                    "name": "view_product_information",
                    "args": {"product_ids": "p1"},
                    "id": "view-1",
                    "type": "tool_call",
                }
            ],
            [
                {
                    "name": "recommend_product",
                    "args": {"product_ids": "p1"},
                    "id": "recommend-1",
                    "type": "tool_call",
                }
            ],
        ]
        tool_calls = calls[self.turn]
        self.turn += 1
        return AIMessage(content="", tool_calls=tool_calls)


class FakeBatchedReadModel(FakeToolCallingModel):
    """Search once, then inspect two already-observed candidates in one turn."""

    def invoke(self, _messages):
        calls = [
            [
                {
                    "name": "find_product",
                    "args": {"q": "running shoes", "page": 1},
                    "id": "search-1",
                    "type": "tool_call",
                }
            ],
            [
                {
                    "name": "view_product_information",
                    "args": {"product_ids": "p1"},
                    "id": "view-1",
                    "type": "tool_call",
                },
                {
                    "name": "view_product_information",
                    "args": {"product_ids": "p1"},
                    "id": "view-2",
                    "type": "tool_call",
                },
            ],
            [
                {
                    "name": "recommend_product",
                    "args": {"product_ids": "p1"},
                    "id": "recommend-1",
                    "type": "tool_call",
                }
            ],
        ]
        tool_calls = calls[self.turn]
        self.turn += 1
        return AIMessage(content="", tool_calls=tool_calls)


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

    model = FakeToolCallingModel()
    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        graph = build_shop_graph(model, client, max_steps=5)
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
    assert result["system_prompt"].startswith("You are ShopGraph")
    assert '"budget": 100.0' in result["system_prompt"]
    assert "web_search" not in model.bound_tool_sets[0]
    assert "web_search" in model.bound_tool_sets[1]


def test_graph_serializes_independent_search_batch_and_audits_it():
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
            200, json=[{"product_id": "p1", "description": "Lightweight running shoes"}]
        )

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        result = build_shop_graph(FakeBatchedSearchModel(), client, max_steps=5).invoke(
            "Find running shoes with a budget of 100"
        )

    assert result["status"] == "success"
    assert [action["tool"] for action in result["actions"]] == [
        "find_product",
        "find_product",
        "view_product_information",
        "recommend_product",
    ]
    assert result["tool_call_batches"][0]["execution_mode"] == "sequential_readonly_batch"
    assert [call["id"] for call in result["tool_call_batches"][0]["calls"]] == [
        "search-1",
        "search-2",
    ]


def test_graph_allows_batch_of_independent_product_views():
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
            200, json=[{"product_id": "p1", "description": "Lightweight running shoes"}]
        )

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        result = build_shop_graph(FakeBatchedReadModel(), client, max_steps=5).invoke(
            "Find running shoes with a budget of 100"
        )

    assert result["status"] == "success"
    assert result["tool_call_batches"][1]["execution_mode"] == "sequential_readonly_batch"
    assert [action["tool"] for action in result["actions"]] == [
        "find_product",
        "view_product_information",
        "view_product_information",
        "recommend_product",
    ]


def test_dataset_count_hint_overrides_fallback_count():
    class FailingStructuredModel(FakeToolCallingModel):
        def with_structured_output(self, _schema):
            raise RuntimeError("structured output unavailable")

    model = FailingStructuredModel()
    with ShoppingBenchClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=[]))
    ) as client:
        graph = build_shop_graph(model, client, max_steps=1)
        result = graph.invoke("Find shoes and socks from one shop", "shop", requested_count=2)

    assert result["intent"]["requested_count"] == 2
    assert result["intent"]["same_shop"] is True


def test_deterministic_intent_mode_never_requests_structured_output():
    class StructuredOutputForbiddenModel(FakeToolCallingModel):
        def with_structured_output(self, _schema):
            raise AssertionError("structured output must not be requested")

    model = StructuredOutputForbiddenModel()
    with ShoppingBenchClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=[]))
    ) as client:
        result = build_shop_graph(model, client, max_steps=1).invoke(
            "Find shoes and socks from one shop", "shop", requested_count=2
        )

    assert result["intent"]["requested_count"] == 2
    assert result["intent"]["same_shop"] is True


def test_product_uses_structured_constraints_in_default_mode():
    class ProductIntentModel(FakeToolCallingModel):
        def with_structured_output(self, _schema):
            class Extractor:
                def invoke(self, _prompt):
                    return IntentSpec(
                        task_type="product",
                        requested_count=1,
                        product_requirements=[
                            {
                                "required_terms": ["running shoes"],
                                "max_price_exclusive": 100,
                            }
                        ],
                    )

            return Extractor()

    model = ProductIntentModel()
    with ShoppingBenchClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=[]))
    ) as client:
        result = build_shop_graph(model, client, max_steps=1).invoke(
            "Find running shoes under 100", "product"
        )

    assert result["intent"]["product_requirements"][0]["max_price_exclusive"] == 100


def test_view_cannot_use_a_product_first_discovered_in_the_same_turn():
    class GuessedViewModel(FakeBatchedSearchModel):
        def invoke(self, messages):
            message = super().invoke(messages)
            if self.turn == 1:
                message.tool_calls[1].update(
                    name="view_product_information", args={"product_ids": "p1"}
                )
            return message

    paths = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(
            200,
            json=[{"product_id": "p1", "title": "Running shoes", "price": 90, "shop_id": "s1"}],
        )

    with ShoppingBenchClient(transport=httpx.MockTransport(handler)) as client:
        result = build_shop_graph(GuessedViewModel(), client, max_steps=5).invoke(
            "Find running shoes with a budget of 100"
        )

    assert result["actions"][1]["guard_rejected"]
    assert result["actions"][1]["result"]["reason"] == "product_not_discovered_by_search:p1"
    assert not result["actions"][2]["guard_rejected"]
    assert result["status"] == "success"
    assert paths == ["/find_product", "/view_product_information"]
