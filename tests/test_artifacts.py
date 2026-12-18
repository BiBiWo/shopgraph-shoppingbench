from langchain_core.messages import HumanMessage

from shopgraph.common.artifacts import official_rollout_record, trace_record


def test_official_export_contains_recommend_product_shape():
    state = {
        "query": "find shoes",
        "selected_product_ids": ["p1", "p2"],
        "step_count": 4,
        "final_answer": "done",
    }
    record = official_rollout_record(state)
    call = record[0]["completion"]["message"]["tool_call"][0]
    assert call["name"] == "recommend_product"
    assert call["parameters"]["product_ids"] == "p1,p2"


def test_trace_messages_are_json_serializable_shapes():
    record = trace_record({"query": "q", "messages": [HumanMessage(content="q")]})
    assert record["messages"][0]["type"] == "human"
