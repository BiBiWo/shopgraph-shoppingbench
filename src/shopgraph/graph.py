from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .client import ShoppingBenchClient
from .dataset import stable_task_id
from .domain import Candidate, IntentSpec, ShopState, TaskType
from .harness import (
    SessionHandle,
    ShoppingSession,
    bind_session,
    compact_messages,
)
from .intent import extract_intent, infer_intent
from .prompts import SYSTEM_PROMPT
from .tools import build_tools
from .verifier import verify_selection


# 获取消息里所有工具调用
def _tool_calls(message) -> list[dict]:
    return list(getattr(message, "tool_calls", None) or [])

# 解析逗号分隔的字符串为列表 拆出具体产品送给verifier
def _ids(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


@dataclass
class ShopGraph:
    graph: object
    client: ShoppingBenchClient
    session_handle: SessionHandle
    max_steps: int = 30
    context_char_budget: int = 50_000

    def invoke(
        self, query: str, task_type: TaskType = "product", task_id: str | None = None
    ) -> dict:
        resolved_task_id = task_id or stable_task_id(query, task_type)
        initial: ShopState = {
            "messages": [HumanMessage(content=query)],
            "task_id": resolved_task_id,
            "query": query,
            "task_type": task_type,
            "candidates": {},  # 候选商品池
            "actions": [],    # 动作记录
            "step_count": 0,  # 状态机步数
            "repeat_count": 0,
            "status": "running",
            "agent_completed": False,
            "verifier_passed": False,   # 校验是否通过
            "official_success": None,  # 官方评分结果
            "termination_reason": None,
            "infrastructure_invalid": False,
            "action_signatures": [],
        }
        session = ShoppingSession(task_id=resolved_task_id, query=query)
        self.session_handle.session = session
        try:
            with bind_session(session):
                result = self.graph.invoke(
                    initial, config={"recursion_limit": self.max_steps * 4 + 10}
                )
        finally:
            self.session_handle.session = None
        result["harness"] = session.snapshot()
        result["repeat_count"] = session.repeat_action_count
        return result


def build_shop_graph(
    model,
    client: ShoppingBenchClient,
    *,
    max_steps: int = 30,
    context_char_budget: int = 50_000,
) -> ShopGraph:
    session_handle = SessionHandle()
    tools = build_tools(client, lambda: session_handle.session)
    model_with_tools = model.bind_tools(tools, parallel_tool_calls=False)
    tool_node = ToolNode(tools)

    def parse_intent(state: ShopState) -> dict:
        intent = (
            infer_intent(state["query"], state["task_type"])
            if state["task_type"] == "product"
            else extract_intent(model, state["query"], state["task_type"])
        )
        return {"intent": intent.model_dump()}

    def agent(state: ShopState) -> dict:
        intent = IntentSpec.model_validate(state["intent"])
        ledger = json.dumps(intent.model_dump(), ensure_ascii=False)
        context = SystemMessage(content=f"{SYSTEM_PROMPT}\nConstraint ledger:\n{ledger}")
        visible_messages, context_meta = compact_messages(
            state["messages"], budget_chars=context_char_budget
        )
        response = model_with_tools.invoke([context, *visible_messages])
        return {
            "messages": [response],
            "step_count": int(state.get("step_count", 0)) + 1,
            "context": context_meta,
        }

    def observe(state: ShopState) -> dict:
        messages = state["messages"]
        tool_message = messages[-1]
        previous_ai = next(
            (message for message in reversed(messages[:-1]) if isinstance(message, AIMessage)), None
        )
        call = _tool_calls(previous_ai)[0] if previous_ai and _tool_calls(previous_ai) else {}
        name = call.get("name") or getattr(tool_message, "name", "")
        args = call.get("args") or {}
        raw_content = tool_message.content
        try:
            payload = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
        except json.JSONDecodeError:
            payload = {"raw": raw_content}

        candidates = dict(state.get("candidates", {}))
        if name == "find_product" and isinstance(payload, list):
            for product in payload:
                if not isinstance(product, dict) or "product_id" not in product:
                    continue
                product_id = str(product["product_id"])
                existing = Candidate.model_validate(
                    candidates.get(product_id, {"product_id": product_id})
                )
                merged = existing.model_copy(
                    update={
                        "shop_id": str(product.get("shop_id")) if product.get("shop_id") else None,
                        "title": str(product.get("title", existing.title)),
                        "price": product.get("price", existing.price),
                        "service": list(product.get("service") or existing.service),
                    }
                )
                candidates[product_id] = merged.model_dump()
        elif name == "view_product_information" and isinstance(payload, list):
            for details in payload:
                if not isinstance(details, dict) or "product_id" not in details:
                    continue
                product_id = str(details["product_id"])
                if product_id not in candidates:
                    continue
                existing = Candidate.model_validate(candidates[product_id])
                candidates[product_id] = existing.model_copy(
                    update={"inspected": True, "details": details}
                ).model_dump()

        signature = hashlib.sha256(
            json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        signatures = list(state.get("action_signatures", []))
        repeat = signature in signatures
        action = {
            "tool": name,
            "args": args,
            "result": payload,
            "guard_rejected": bool(
                isinstance(payload, dict) and payload.get("action_guard_rejected")
            ),
        }
        return {
            "candidates": candidates,
            "actions": [*state.get("actions", []), action],
            "last_action_signature": signature,
            "action_signatures": [*signatures, signature],
            "repeat_count": int(state.get("repeat_count", 0)) + int(repeat),
        }

    def validate_recommendation(state: ShopState) -> dict:
        message = state["messages"][-1]
        call = _tool_calls(message)[0]
        product_ids = _ids((call.get("args") or {}).get("product_ids", ""))
        session = session_handle.session
        if session is not None:
            arguments = call.get("args") or {}
            session.record_attempt("recommend_product", arguments)
            reason = session.guard("recommend_product", arguments)
            if reason:
                rejected = session.reject("recommend_product", arguments, reason)
                return {
                    "messages": [
                        ToolMessage(
                            content=json.dumps(rejected, ensure_ascii=False),
                            tool_call_id=call["id"],
                            name="recommend_product",
                        )
                    ],
                    "actions": [
                        *state.get("actions", []),
                        {
                            "tool": "recommend_product",
                            "args": arguments,
                            "result": rejected,
                            "guard_rejected": True,
                        },
                    ],
                    "verifier_passed": False,
                }
        candidates = {
            key: Candidate.model_validate(value)
            for key, value in state.get("candidates", {}).items()
        }
        verification = verify_selection(
            product_ids,
            IntentSpec.model_validate(state["intent"]),
            candidates,
        )
        if verification.valid:
            return {
                "actions": [
                    *state.get("actions", []),
                    {
                        "tool": "recommend_product",
                        "args": call.get("args") or {},
                        "result": verification.model_dump(),
                        "guard_rejected": False,
                    },
                ],
                "selected_product_ids": product_ids,
                "verification": verification.model_dump(),
                "agent_completed": True,
                "verifier_passed": True,
                "status": "success",
                "termination_reason": "verified_recommendation",
                "final_answer": f"Recommended product IDs: {', '.join(product_ids)}",
            }
        error = "; ".join(verification.errors)
        return {
            "messages": [
                ToolMessage(
                    content=f"Recommendation rejected by deterministic verifier: {error}",
                    tool_call_id=call["id"],
                    name="recommend_product",
                )
            ],
            "actions": [
                *state.get("actions", []),
                {
                    "tool": "recommend_product",
                    "args": call.get("args") or {},
                    "result": verification.model_dump(),
                    "guard_rejected": False,
                },
            ],
            "verification": verification.model_dump(),
            "verifier_passed": False,
        }

    def finish(state: ShopState) -> dict:
        message = state["messages"][-1]
        calls = _tool_calls(message)
        if int(state.get("step_count", 0)) >= max_steps:
            return {
                "agent_completed": False,
                "status": "failure",
                "termination_reason": "max_steps",
                "final_answer": "Agent reached the maximum number of model turns.",
            }
        if len(calls) > 1:
            return {
                "agent_completed": False,
                "status": "failure",
                "termination_reason": "parallel_tool_calls",
                "final_answer": "Agent emitted more than one tool call in a turn.",
            }
        if calls and calls[0].get("name") == "terminate":
            args = calls[0].get("args") or {}
            session = session_handle.session
            if session is not None:
                session.record_attempt("terminate", args)
            declared = str(args.get("status", "failure"))
            return {
                "actions": [
                    *state.get("actions", []),
                    {
                        "tool": "terminate",
                        "args": args,
                        "result": {"accepted": True, "declared_status": declared},
                        "guard_rejected": False,
                    },
                ],
                "agent_completed": True,
                "status": "failure",
                "termination_reason": (
                    "self_declared_success_without_recommendation"
                    if declared == "success"
                    else "agent_terminated"
                ),
                "final_answer": str(args.get("reason", "Agent terminated.")),
            }
        content = getattr(message, "content", "")
        return {
            "agent_completed": bool(content),
            "status": "failure",
            "termination_reason": (
                "assistant_text_without_terminal" if content else "empty_assistant_response"
            ),
            "final_answer": str(content or "Agent stopped without a result."),
        }

    def route_after_agent(state: ShopState) -> str:
        if int(state.get("step_count", 0)) >= max_steps:
            return "finish"
        calls = _tool_calls(state["messages"][-1])
        if not calls:
            return "finish"
        if len(calls) != 1:
            return "finish"
        name = calls[0].get("name")
        if name == "recommend_product":
            return "validate"
        if name == "terminate":
            return "finish"
        if name not in {"find_product", "view_product_information", "web_search"}:
            return "finish"
        return "tools"

    def route_after_validation(state: ShopState) -> str:
        return END if state.get("status") == "success" else "agent"

    workflow = StateGraph(ShopState)
    workflow.add_node("parse_intent", parse_intent)
    workflow.add_node("agent", agent)
    workflow.add_node("tools", tool_node)
    workflow.add_node("observe", observe)
    workflow.add_node("validate", validate_recommendation)
    workflow.add_node("finish", finish)
    workflow.add_edge(START, "parse_intent")
    workflow.add_edge("parse_intent", "agent")
    workflow.add_conditional_edges("agent", route_after_agent)
    workflow.add_edge("tools", "observe")
    workflow.add_edge("observe", "agent")
    workflow.add_conditional_edges("validate", route_after_validation)
    workflow.add_edge("finish", END)
    return ShopGraph(
        graph=workflow.compile(),
        client=client,
        session_handle=session_handle,
        max_steps=max_steps,
        context_char_budget=context_char_budget,
    )
