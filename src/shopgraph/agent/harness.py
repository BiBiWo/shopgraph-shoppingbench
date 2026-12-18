from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

HARNESS_VERSION = "shopgraph-harness-v2"
ENVIRONMENT_VERSION = "shoppingbench-search-api-v1"
OBSERVATION_VERSION = "shopgraph-observation-v2"
TOOL_SCHEMA_VERSION = "shopgraph-tools-v2"
PROMPT_VERSION = "shopgraph-system-v3"
TRAJECTORY_VERSION = "shopgraph-trajectory-v2"

_TOOL_ARGUMENTS = {
    "find_product": {"q", "page", "shop_id", "price", "sort", "service"},
    "view_product_information": {"product_ids"},
    "web_search": {"query"},
    "recommend_product": {"product_ids"},
    "terminate": {"status", "reason"},
}


def harness_metadata() -> dict:
    return {
        "harness_version": HARNESS_VERSION,
        "environment_version": ENVIRONMENT_VERSION,
        "observation_version": OBSERVATION_VERSION,
        "tool_schema_version": TOOL_SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
    }


def product_ids(value: object) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _json_chars(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str))


def _compact(value: object, *, string_limit: int, list_limit: int, depth: int = 0) -> object:
    if depth >= 4:
        return str(value)[:string_limit]
    if isinstance(value, str):
        return value if len(value) <= string_limit else value[:string_limit] + "…"
    if isinstance(value, list):
        return [
            _compact(item, string_limit=string_limit, list_limit=list_limit, depth=depth + 1)
            for item in value[:list_limit]
        ]
    if isinstance(value, dict):
        priority = (
            "product_id",
            "shop_id",
            "title",
            "price",
            "service",
            "description",
            "attributes",
            "specifications",
            "options",
            "variations",
            "sku",
            "skus",
        )
        keys = [key for key in priority if key in value]
        keys.extend(key for key in value if key not in keys)
        return {
            str(key): _compact(
                value[key], string_limit=string_limit, list_limit=list_limit, depth=depth + 1
            )
            for key in keys[:24]
        }
    return value


def project_observation(tool_name: str, payload: object) -> tuple[object, dict]:
    """Bound model-visible tool data while preserving product IDs and shopping facts."""
    budget = 12_000 if tool_name == "find_product" else 16_000
    raw_chars = _json_chars(payload)
    visible = payload
    if raw_chars > budget:
        for string_limit, list_limit in ((1024, 20), (512, 12), (256, 8), (128, 5)):
            visible = _compact(payload, string_limit=string_limit, list_limit=list_limit)
            if _json_chars(visible) <= budget:
                break
    visible_chars = _json_chars(visible)
    if visible_chars > budget:
        raise ValueError(f"{tool_name} observation cannot fit the {budget}-character budget")
    return visible, {
        "observation_version": OBSERVATION_VERSION,
        "tool": tool_name,
        "budget_chars": budget,
        "raw_chars": raw_chars,
        "visible_chars": visible_chars,
        "truncated": visible_chars < raw_chars,
    }


@dataclass
class ShoppingSession:
    task_id: str
    query: str
    latest_search_ids: set[str] = field(default_factory=set)
    discovered_ids: set[str] = field(default_factory=set)
    inspected_ids: set[str] = field(default_factory=set)
    action_attempts: int = 0
    repeat_action_count: int = 0
    action_signatures: set[str] = field(default_factory=set)
    blocked_actions: list[dict] = field(default_factory=list)
    observation_projections: list[dict] = field(default_factory=list)

    def guard(self, name: str, arguments: dict) -> str | None:
        allowed = _TOOL_ARGUMENTS.get(name)
        if allowed is None:
            return "unknown_tool"
        extra = sorted(set(arguments) - allowed)
        if extra:
            return "schema_extra_arguments:" + ",".join(extra)
        if name == "view_product_information":
            requested = product_ids(arguments.get("product_ids"))
            if not requested:
                return "empty_product_ids"
            missing = [value for value in requested if value not in self.discovered_ids]
            if missing:
                return "product_not_discovered_by_search:" + ",".join(missing)
        if name == "recommend_product":
            requested = product_ids(arguments.get("product_ids"))
            missing = [value for value in requested if value not in self.inspected_ids]
            if not requested:
                return "empty_product_ids"
            if missing:
                return "product_not_inspected:" + ",".join(missing)
        return None

    def record_attempt(self, name: str, arguments: dict) -> None:
        self.action_attempts += 1
        signature = hashlib.sha256(
            json.dumps([name, arguments], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        self.repeat_action_count += int(signature in self.action_signatures)
        self.action_signatures.add(signature)

    def reject(self, name: str, arguments: dict, reason: str) -> dict:
        event = {
            "index": self.action_attempts - 1,
            "tool": name,
            "arguments": arguments,
            "reason": reason,
        }
        self.blocked_actions.append(event)
        return {
            "action_guard_rejected": True,
            "reason": reason,
            "discovered_product_ids": sorted(self.discovered_ids),
            "correction": "Use only product IDs observed in a prior search result.",
        }

    def record_search(self, payload: object, projection: dict) -> None:
        rows = payload if isinstance(payload, list) else []
        ids = {
            str(row["product_id"])
            for row in rows
            if isinstance(row, dict) and row.get("product_id") is not None
        }
        self.latest_search_ids = ids
        self.discovered_ids.update(ids)
        self.observation_projections.append(projection)

    def record_details(self, payload: object, projection: dict) -> None:
        rows = payload if isinstance(payload, list) else []
        self.inspected_ids.update(
            str(row["product_id"])
            for row in rows
            if isinstance(row, dict) and row.get("product_id") is not None
        )
        self.observation_projections.append(projection)

    def snapshot(self) -> dict:
        return {
            **harness_metadata(),
            "action_attempts": self.action_attempts,
            "repeat_action_count": self.repeat_action_count,
            "discovered_product_ids": sorted(self.discovered_ids),
            "inspected_product_ids": sorted(self.inspected_ids),
            "blocked_actions": self.blocked_actions,
            "observation_projections": self.observation_projections,
        }


@dataclass
class SessionHandle:
    """One active session per built agent; collector workers build one agent per task."""

    session: ShoppingSession | None = None


_current_session: ContextVar[ShoppingSession | None] = ContextVar(
    "shopgraph_shopping_session", default=None
)


def current_session() -> ShoppingSession | None:
    return _current_session.get()


@contextmanager
def bind_session(session: ShoppingSession) -> Iterator[ShoppingSession]:
    token = _current_session.set(session)
    try:
        yield session
    finally:
        _current_session.reset(token)


def guard_or_error(
    name: str,
    arguments: dict,
    session: ShoppingSession | None = None,
) -> tuple[ShoppingSession | None, dict | None]:
    session = session or current_session()
    if session is None:
        return None, None
    session.record_attempt(name, arguments)
    reason = session.guard(name, arguments)
    return session, session.reject(name, arguments, reason) if reason else None


def _message_chars(message: object) -> int:
    return len(str(getattr(message, "content", ""))) + len(
        json.dumps(getattr(message, "tool_calls", None) or [], ensure_ascii=False, default=str)
    )


def compact_messages(messages: list, *, budget_chars: int) -> tuple[list, dict]:
    """Keep the user request and newest complete assistant/tool interaction groups."""
    if not messages:
        return [], {"raw_chars": 0, "visible_chars": 0, "removed_messages": 0}
    head = [messages[0]]
    groups: list[list] = []
    for message in messages[1:]:
        if getattr(message, "type", "") == "ai" or not groups:
            groups.append([message])
        else:
            groups[-1].append(message)
    selected: list[list] = []
    used = sum(_message_chars(message) for message in head)
    if used > budget_chars:
        raise ValueError("user request exceeds the context character budget")
    for group in reversed(groups):
        group_chars = sum(_message_chars(message) for message in group)
        if used + group_chars > budget_chars:
            continue
        selected.append(group)
        used += group_chars
    visible = [*head, *(message for group in reversed(selected) for message in group)]
    raw_chars = sum(_message_chars(message) for message in messages)
    return visible, {
        "raw_chars": raw_chars,
        "visible_chars": used,
        "removed_messages": len(messages) - len(visible),
        "compacted": len(visible) != len(messages),
    }
