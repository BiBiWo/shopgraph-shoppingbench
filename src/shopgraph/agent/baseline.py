from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from shopgraph.agent.harness import SessionHandle, ShoppingSession, bind_session
from shopgraph.common.domain import Candidate, TaskType
from shopgraph.data.dataset import stable_task_id
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.environment.tools import build_tools

REACT_PROMPT = """You are a ShoppingBench ReAct baseline.

Use one tool call at a time. Search for products, inspect promising results, recommend the product IDs
that answer the request, then terminate. Do not invent product IDs. This baseline has no external
constraint ledger or deterministic verifier; reason from the conversation and tool observations.
"""


def _content(message) -> object:
    value = message.content
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def normalize_react_result(
    query: str,
    task_type: TaskType,
    messages: list,
    *,
    task_id: str | None = None,
    recursion_exhausted: bool = False,
) -> dict:
    calls: dict[str, dict] = {}
    actions: list[dict] = []
    candidates: dict[str, Candidate] = {}
    selected_product_ids: list[str] = []
    signatures: set[str] = set()
    repeat_count = 0
    step_count = 0

    for message in messages:
        if isinstance(message, AIMessage):
            tool_calls = list(message.tool_calls or [])
            if tool_calls:
                step_count += 1
            for call in tool_calls:
                calls[call["id"]] = call
                if call["name"] == "recommend_product":
                    selected_product_ids = [
                        value.strip()
                        for value in str(call.get("args", {}).get("product_ids", "")).split(",")
                        if value.strip()
                    ]
        if not isinstance(message, ToolMessage):
            continue
        call = calls.get(message.tool_call_id, {})
        name = call.get("name") or message.name or "unknown"
        args = call.get("args") or {}
        payload = _content(message)
        signature = hashlib.sha256(
            json.dumps([name, args], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        repeat_count += int(signature in signatures)
        signatures.add(signature)
        guard_rejected = bool(isinstance(payload, dict) and payload.get("action_guard_rejected"))
        actions.append(
            {
                "tool": name,
                "args": args,
                "result": payload,
                "guard_rejected": guard_rejected,
            }
        )
        if name == "recommend_product" and guard_rejected:
            selected_product_ids = []

        if name == "find_product" and isinstance(payload, list):
            for product in payload:
                if not isinstance(product, dict) or "product_id" not in product:
                    continue
                product_id = str(product["product_id"])
                candidates[product_id] = Candidate(
                    product_id=product_id,
                    shop_id=str(product.get("shop_id")) if product.get("shop_id") else None,
                    title=str(product.get("title", "")),
                    price=product.get("price"),
                    service=list(product.get("service") or []),
                )
        elif name == "view_product_information" and isinstance(payload, list):
            for details in payload:
                if not isinstance(details, dict) or "product_id" not in details:
                    continue
                product_id = str(details["product_id"])
                if product_id not in candidates:
                    continue
                current = candidates[product_id]
                candidates[product_id] = current.model_copy(
                    update={"inspected": True, "details": details}
                )

    final_content = next(
        (
            str(message.content)
            for message in reversed(messages)
            if isinstance(message, AIMessage) and message.content
        ),
        "",
    )
    status = "failure" if recursion_exhausted else "success" if selected_product_ids else "finished"
    return {
        "messages": messages,
        "task_id": task_id or stable_task_id(query, task_type),
        "query": query,
        "task_type": task_type,
        "intent": None,
        "candidates": {key: value.model_dump() for key, value in candidates.items()},
        "selected_product_ids": selected_product_ids,
        "actions": actions,
        "step_count": step_count,
        "repeat_count": repeat_count,
        "verification": None,
        "agent_completed": bool(selected_product_ids or final_content),
        "verifier_passed": None,
        "official_success": None,
        "status": status,
        "termination_reason": (
            "recursion_limit"
            if recursion_exhausted
            else "recommended_without_verifier"
            if selected_product_ids
            else "assistant_finished_without_terminal"
        ),
        "infrastructure_invalid": False,
        "final_answer": final_content or ("recursion limit reached" if recursion_exhausted else ""),
    }


@dataclass
class ReactBaseline:
    agent: object
    session_handle: SessionHandle
    max_steps: int = 30

    def invoke(
        self,
        query: str,
        task_type: TaskType = "product",
        task_id: str | None = None,
        requested_count: int | None = None,
    ) -> dict:
        resolved_task_id = task_id or stable_task_id(query, task_type)
        session = ShoppingSession(task_id=resolved_task_id, query=query)
        self.session_handle.session = session
        initial = [HumanMessage(content=query)]
        try:
            try:
                with bind_session(session):
                    result = self.agent.invoke(
                        {"messages": initial},
                        config={"recursion_limit": self.max_steps * 2 + 4},
                    )
                normalized = normalize_react_result(
                    query, task_type, result["messages"], task_id=resolved_task_id
                )
            except GraphRecursionError:
                normalized = normalize_react_result(
                    query,
                    task_type,
                    initial,
                    task_id=resolved_task_id,
                    recursion_exhausted=True,
                )
        finally:
            self.session_handle.session = None
        normalized["harness"] = session.snapshot()
        normalized["repeat_count"] = session.repeat_action_count
        return normalized


def build_react_baseline(
    model,
    client: ShoppingBenchClient,
    *,
    max_steps: int = 30,
) -> ReactBaseline:
    session_handle = SessionHandle()
    agent = create_agent(
        model=model,
        tools=build_tools(client, lambda: session_handle.session),
        system_prompt=REACT_PROMPT,
    )
    return ReactBaseline(agent=agent, session_handle=session_handle, max_steps=max_steps)
