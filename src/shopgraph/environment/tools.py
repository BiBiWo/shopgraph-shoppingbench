from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Literal

import httpx

from shopgraph.agent.harness import (
    ShoppingSession,
    current_session,
    guard_or_error,
    project_observation,
)
from shopgraph.environment.client import ShoppingBenchClient


def openai_tool_schemas() -> list[dict]:
    """Schemas supplied to Qwen's tool-aware chat template during SFT."""

    def schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        schema(
            "find_product",
            "Search up to ten ShoppingBench products. Pages range from 1 to 5.",
            {
                "q": {"type": "string"},
                "page": {"type": "integer", "default": 1},
                "shop_id": {"type": ["string", "null"], "default": None},
                "price": {"type": ["string", "null"], "default": None},
                "sort": {
                    "type": "string",
                    "enum": ["priceasc", "pricedesc", "order", "default"],
                    "default": "default",
                },
                "service": {"type": ["string", "null"], "default": None},
            },
            ["q"],
        ),
        schema(
            "view_product_information",
            "Inspect descriptions, SKU options, and attributes for comma-separated product IDs.",
            {"product_ids": {"type": "string"}},
            ["product_ids"],
        ),
        schema(
            "web_search",
            "Search the public web when a task requires external factual knowledge.",
            {"query": {"type": "string"}},
            ["query"],
        ),
        schema(
            "recommend_product",
            "Recommend comma-separated product IDs after searching and inspecting every product.",
            {"product_ids": {"type": "string"}},
            ["product_ids"],
        ),
        schema(
            "terminate",
            "Stop only after completing the task or exhausting useful search strategies.",
            {
                "status": {"type": "string", "enum": ["success", "failure"]},
                "reason": {"type": "string"},
            },
            ["status", "reason"],
        ),
    ]


def build_tools(
    client: ShoppingBenchClient,
    session_provider: Callable[[], ShoppingSession | None] = current_session,
) -> list:
    from langchain_core.tools import StructuredTool

    def find_product(
        q: str,
        page: int = 1,
        shop_id: str | None = None,
        price: str | None = None,
        sort: Literal["priceasc", "pricedesc", "order", "default"] = "default",
        service: str | None = None,
    ) -> str:
        """Search up to ten ShoppingBench products. Pages range from 1 to 5."""
        arguments = {
            "q": q,
            "page": page,
            "shop_id": shop_id,
            "price": price,
            "sort": sort,
            "service": service,
        }
        session, rejected = guard_or_error("find_product", arguments, session_provider())
        if rejected:
            return json.dumps(rejected, ensure_ascii=False)
        raw = client.find_product(q, page, shop_id, price, sort, service)
        visible, projection = project_observation("find_product", raw)
        if session is not None:
            session.record_search(visible, projection)
        return json.dumps(visible, ensure_ascii=False)

    def view_product_information(product_ids: str) -> str:
        """Inspect descriptions, SKU options, and attributes for comma-separated product IDs."""
        arguments = {"product_ids": product_ids}
        session, rejected = guard_or_error(
            "view_product_information", arguments, session_provider()
        )
        if rejected:
            return json.dumps(rejected, ensure_ascii=False)
        raw = client.view_product_information(product_ids)
        visible, projection = project_observation("view_product_information", raw)
        if session is not None:
            session.record_details(visible, projection)
        return json.dumps(visible, ensure_ascii=False)

    def web_search(query: str) -> str:
        """Search the public web when a task requires external factual knowledge."""
        _, rejected = guard_or_error("web_search", {"query": query}, session_provider())
        if rejected:
            return json.dumps(rejected, ensure_ascii=False)
        api_key = os.getenv("SERPER_API_KEY")
        if not api_key:
            return json.dumps({"error": "SERPER_API_KEY is not configured"})
        response = httpx.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query},
            timeout=30,
        )
        response.raise_for_status()
        return json.dumps(response.json(), ensure_ascii=False)

    def recommend_product(product_ids: str) -> str:
        """Recommend comma-separated product IDs after searching and inspecting every product."""
        _, rejected = guard_or_error(
            "recommend_product", {"product_ids": product_ids}, session_provider()
        )
        if rejected:
            return json.dumps(rejected, ensure_ascii=False)
        return json.dumps({"product_ids": product_ids})

    def terminate(status: Literal["success", "failure"], reason: str) -> str:
        """Stop only after completing the task or exhausting useful search strategies."""
        _, rejected = guard_or_error(
            "terminate", {"status": status, "reason": reason}, session_provider()
        )
        if rejected:
            return json.dumps(rejected, ensure_ascii=False)
        return json.dumps({"status": status, "reason": reason}, ensure_ascii=False)

    return [
        StructuredTool.from_function(find_product),
        StructuredTool.from_function(view_product_information),
        StructuredTool.from_function(web_search),
        StructuredTool.from_function(recommend_product),
        StructuredTool.from_function(terminate),
    ]
