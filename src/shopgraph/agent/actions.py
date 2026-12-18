"""Tool-turn parsing, stop boundaries and teacher action serialization."""

import json
import re

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
READ_ONLY_TOOLS = {"find_product", "view_product_information"}


def _parse_tool_call(payload: str) -> dict | None:
    try:
        call = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return None
    arguments = call.get("arguments", call.get("parameters", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    return {"name": call["name"], "arguments": arguments}


def parse_tool_calls(text: str) -> list[dict]:
    remainder = TOOL_CALL.sub("", text)
    if "<tool_call>" in remainder or "</tool_call>" in remainder:
        return []
    calls = []
    for match in TOOL_CALL.finditer(text):
        call = _parse_tool_call(match.group(1))
        if call is None:
            return []
        calls.append(call)
    return calls


def parse_tool_call(text: str) -> dict | None:
    calls = parse_tool_calls(text)
    return calls[0] if len(calls) == 1 else None


def bounded_tool_calls(text: str) -> list[dict]:
    # A token limit may split even the opening tag, which the legacy regex cannot see.
    tail = text.rstrip()
    # Qwen's decoded EOS must not hide an unfinished tag immediately before it.
    while tail.endswith(("<|im_end|>", "<|endoftext|>")):
        tail = tail[: tail.rfind("<|")].rstrip()
    if any(
        tail.endswith(marker[:length])
        for marker in ("<tool_call>", "</tool_call>")
        for length in range(1, len(marker))
    ):
        return []
    return parse_tool_calls(tail)


def valid_tool_turn(calls: list[dict], max_calls: int | None = None) -> bool:
    return (
        bool(calls)
        and (max_calls is None or len(calls) <= max_calls)
        and (len(calls) == 1 or all(call["name"] in READ_ONLY_TOOLS for call in calls))
    )


class ToolCallBoundary:
    """Stop only after a complete legal turn, never execute a partial prefix."""

    def __init__(self, tokenizer, prompt_length: int, max_calls: int = 2):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.max_calls = max_calls
        self.stopped = False

    def __call__(self, input_ids, scores=None, **kwargs):
        generated = input_ids[0, self.prompt_length :]
        tail = self.tokenizer.decode(generated[-16:], skip_special_tokens=False)
        if not tail.rstrip().endswith("</tool_call>"):
            return False
        calls = parse_tool_calls(self.tokenizer.decode(generated, skip_special_tokens=False))
        self.stopped = valid_tool_turn(calls, self.max_calls) and (
            len(calls) == self.max_calls
            or (len(calls) == 1 and calls[0]["name"] in {"recommend_product", "terminate"})
        )
        return self.stopped


def serialized_action(calls):
    return "\n".join(
        "<tool_call>\n"
        + json.dumps(
            {"name": call["name"], "arguments": call.get("args", call.get("arguments", {}))},
            ensure_ascii=False,
        )
        + "\n</tool_call>"
        for call in calls
    )
