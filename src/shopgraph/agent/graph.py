from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from shopgraph.agent.harness import (
    SessionHandle,
    ShoppingSession,
    bind_session,
    compact_messages,
)
from shopgraph.agent.intent import extract_intent, infer_intent
from shopgraph.agent.prompts import system_prompt_for
from shopgraph.common.domain import Candidate, IntentSpec, ShopState, TaskType
from shopgraph.data.dataset import stable_task_id
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.environment.tools import build_tools
from shopgraph.environment.verifier import verify_selection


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
        self,
        query: str,
        task_type: TaskType = "product",
        task_id: str | None = None,
        requested_count: int | None = None,
    ) -> dict:
        resolved_task_id = task_id or stable_task_id(query, task_type)
        initial: ShopState = {
            "messages": [HumanMessage(content=query)],
            "task_id": resolved_task_id,
            "query": query,
            "task_type": task_type,
            "requested_count_hint": requested_count,
            "candidates": {},  # 候选商品池
            "actions": [],  # 动作记录
            "tool_call_batches": [],  # 同一模型轮次内的安全只读批次
            "step_count": 0,  # 状态机步数
            "repeat_count": 0,
            "status": "running",
            "agent_completed": False,
            "verifier_passed": False,  # 校验是否通过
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
    intent_mode: str = "deterministic",
) -> ShopGraph:
    if intent_mode not in {"deterministic", "structured", "rules_only"}:
        raise ValueError("unsupported intent_mode")
    session_handle = SessionHandle()
    tools = build_tools(client, lambda: session_handle.session)
    non_web_tools = [tool for tool in tools if tool.name != "web_search"]
    # A single model turn may safely batch independent read-only calls.  This is
    # especially useful for Shop tasks, where several already-observed products
    # often need inspection.  Terminal actions are still validated as singletons
    # below, so a batch can never bypass the deterministic verifier.
    model_with_non_web_tools = model.bind_tools(non_web_tools, parallel_tool_calls=True)
    model_with_web_tools = model.bind_tools(tools, parallel_tool_calls=True)
    tool_by_name = {tool.name: tool for tool in tools}

    def parse_intent(state: ShopState) -> dict:
        # Product constraints are too rich for the numeric-only fallback. Try
        # structured extraction for Product even in deterministic mode; the
        # extractor falls back safely when the provider does not support it.
        intent = (
            extract_intent(model, state["query"], state["task_type"])
            if intent_mode != "rules_only"
            and (state["task_type"] == "product" or intent_mode == "structured")
            else infer_intent(state["query"], state["task_type"])
        )
        requested_count = state.get("requested_count_hint")
        if requested_count is not None:
            intent.requested_count = int(requested_count)
            if len(intent.product_requirements) != intent.requested_count:
                intent.product_requirements = []
        return {"intent": intent.model_dump(), "system_prompt": system_prompt_for(intent)}

    def agent(state: ShopState) -> dict:
        context = SystemMessage(content=state["system_prompt"])
        coaching = []
        if int(state.get("repeat_count", 0)) > 0:
            coaching.append(
                "A repeated tool call was detected. Do not issue the same tool+arguments again; "
                "change the query/page or inspect an already observed candidate."
            )
        candidates = state.get("candidates", {})
        if candidates and not any(
            Candidate.model_validate(value).inspected for value in candidates.values()
        ):
            coaching.append(
                "You have observed candidates but none are inspected. Call "
                "view_product_information on observed IDs before recommending or terminating."
            )
        if coaching:
            context = SystemMessage(
                content=state["system_prompt"] + "\n\nRuntime guard:\n- " + "\n- ".join(coaching)
            )
        visible_messages, context_meta = compact_messages(
            state["messages"], budget_chars=context_char_budget
        )
        model_for_task = (
            model_with_web_tools if state["task_type"] == "web" else model_with_non_web_tools
        )
        response = model_for_task.invoke([context, *visible_messages])
        return {
            "messages": [response],
            "step_count": int(state.get("step_count", 0)) + 1,
            "context": context_meta,
        }

    def execute_readonly_tools(state: ShopState) -> dict:
        """Execute a model-emitted independent read-only batch in stable order.

        Calls are deliberately executed serially at the HTTP layer: this keeps
        ShoppingBench observations deterministic and avoids multiplying load on
        the remote search service.  They nevertheless share one *agent turn*,
        eliminating needless model round trips.  A view using an ID not observed
        before this turn is rejected by the existing session guard.
        """
        calls = _tool_calls(state["messages"][-1])
        session = session_handle.session
        guards = [
            session.guard(call["name"], call.get("args") or {}) if session else None
            for call in calls
        ]
        results = []
        for call, reason in zip(calls, guards, strict=True):
            name = call["name"]
            args = call.get("args") or {}
            try:
                if reason and session:
                    session.record_attempt(name, args)
                    content = json.dumps(session.reject(name, args, reason), ensure_ascii=False)
                else:
                    content = tool_by_name[name].invoke(args)
            except (httpx.HTTPError, ValueError) as exc:
                content = json.dumps({"tool_execution_error": str(exc)}, ensure_ascii=False)
            results.append(ToolMessage(content=str(content), tool_call_id=call["id"], name=name))
        batch = {
            "model_turn": int(state.get("step_count", 0)),
            "execution_mode": "sequential_readonly_batch" if len(calls) > 1 else "single",
            "calls": [
                {
                    "id": call["id"],
                    "name": call["name"],
                    "args": call.get("args") or {},
                    "execution_index": index,
                }
                for index, call in enumerate(calls)
            ],
        }
        return {
            "messages": results,
            "tool_call_batches": [*state.get("tool_call_batches", []), batch],
        }

    def observe(state: ShopState) -> dict:
        messages = state["messages"]
        previous_ai_index = max(
            index for index, message in enumerate(messages) if isinstance(message, AIMessage)
        )
        calls = {call.get("id"): call for call in _tool_calls(messages[previous_ai_index])}
        candidates = dict(state.get("candidates", {}))
        signatures = list(state.get("action_signatures", []))
        actions = list(state.get("actions", []))
        repeat_count = int(state.get("repeat_count", 0))
        for tool_message in messages[previous_ai_index + 1 :]:
            if not isinstance(tool_message, ToolMessage):
                continue
            call = calls.get(tool_message.tool_call_id, {})
            name = call.get("name") or tool_message.name
            args = call.get("args") or {}
            raw_content = tool_message.content
            try:
                payload = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
            except json.JSONDecodeError:
                payload = {"raw": raw_content}
            if name == "find_product" and isinstance(payload, list):
                for product in payload:
                    if not isinstance(product, dict) or "product_id" not in product:
                        continue
                    product_id = str(product["product_id"])
                    existing = Candidate.model_validate(
                        candidates.get(product_id, {"product_id": product_id})
                    )
                    candidates[product_id] = existing.model_copy(
                        update={
                            "shop_id": str(product.get("shop_id"))
                            if product.get("shop_id")
                            else None,
                            "title": str(product.get("title", existing.title)),
                            "price": product.get("price", existing.price),
                            "service": list(product.get("service") or existing.service),
                        }
                    ).model_dump()
            elif name == "view_product_information" and isinstance(payload, list):
                for details in payload:
                    if isinstance(details, dict) and str(details.get("product_id")) in candidates:
                        product_id = str(details["product_id"])
                        existing = Candidate.model_validate(candidates[product_id])
                        candidates[product_id] = existing.model_copy(
                            update={"inspected": True, "details": details}
                        ).model_dump()
            signature = hashlib.sha256(
                json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            repeat_count += int(signature in signatures)
            signatures.append(signature)
            actions.append(
                {
                    "tool": name,
                    "args": args,
                    "result": payload,
                    "guard_rejected": bool(
                        isinstance(payload, dict) and payload.get("action_guard_rejected")
                    ),
                }
            )
        return {
            "candidates": candidates,
            "actions": actions,
            "last_action_signature": signatures[-1] if signatures else None,
            "action_signatures": signatures,
            "repeat_count": repeat_count,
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
                "final_answer": "Agent mixed a terminal action with other tool calls.",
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
        readonly_tools = {"find_product", "view_product_information", "web_search"}
        if len(calls) > 1:
            # Read-only calls are valid as a batch.  recommend_product and
            # terminate must remain exclusive to make completion unambiguous.
            return (
                "tools" if all(call.get("name") in readonly_tools for call in calls) else "finish"
            )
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
    workflow.add_node("tools", execute_readonly_tools)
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
