import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from shopgraph.agent.baseline import normalize_react_result


def test_react_result_normalizes_tools_and_recommendation():
    messages = [
        HumanMessage(content="find shoes"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "find_product",
                    "args": {"q": "shoes", "page": 1},
                    "id": "search",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=json.dumps([{"product_id": "p1", "shop_id": "s1", "price": 20, "service": []}]),
            tool_call_id="search",
            name="find_product",
        ),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "recommend_product",
                    "args": {"product_ids": "p1"},
                    "id": "recommend",
                    "type": "tool_call",
                }
            ],
        ),
    ]
    result = normalize_react_result("find shoes", "product", messages)
    assert result["status"] == "success"
    assert result["selected_product_ids"] == ["p1"]
    assert result["actions"][0]["tool"] == "find_product"
