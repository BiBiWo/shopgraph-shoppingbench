from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from .artifacts import official_rollout_record
from .client import ShoppingBenchClient, ShoppingBenchError
from .dataset import jsonl_objects, stable_task_id
from .domain import Candidate
from .harness import ShoppingSession, project_observation
from .intent import infer_intent, requested_count_hint
from .prompts import SYSTEM_PROMPT, system_prompt_for
from .reward import gold_product_ids, score_trace
from .tools import openai_tool_schemas
from .verifier import verify_selection

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
READ_ONLY_TOOLS = {"find_product", "view_product_information"}
GENERATION_POLICIES = ("legacy", "bounded-v1")
BOUNDED_INSTRUCTION = """\nLocal generation policy bounded-v1:
Return tool calls directly, without explanatory prose. Use at most two independent
read-only calls per turn, then wait for their results. A recommend_product or
terminate call must be the only call in its turn. Keep arguments concise.
"""


def completed_samples(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not path.exists():
        return counts
    for line in path.open(encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        counts[str(row.get("task_id"))] += 1
    return counts


def write_official_rollouts(traces: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for trace in jsonl_objects(traces):
            handle.write(json.dumps(official_rollout_record(trace), ensure_ascii=False) + "\n")


def row_task_id(row: dict) -> str:
    task_type = str(row.get("task_type") or "product")
    return str(row.get("task_id") or stable_task_id(str(row["query"]), task_type))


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


def _assistant_message(text: str, calls: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{random.getrandbits(64):016x}",
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                },
            }
            for call in calls
        ],
        "raw_content": text,
    }


class LocalShoppingAgent:
    def __init__(
        self,
        model,
        tokenizer,
        client: ShoppingBenchClient,
        *,
        max_steps: int = 8,
        generation_policy: str = "legacy",
    ):
        if generation_policy not in GENERATION_POLICIES or max_steps < 1:
            raise ValueError("invalid generation policy or max_steps")
        self.model = model
        self.tokenizer = tokenizer
        self.client = client
        self.max_steps = max_steps
        self.generation_policy = generation_policy
        self.last_generation = None
        self.tools = openai_tool_schemas()

    def generation_config(self, temperature: float, max_new_tokens: int) -> dict:
        bounded = self.generation_policy == "bounded-v1"
        return {
            "policy": self.generation_policy,
            "max_new_tokens": max_new_tokens,
            "max_total_new_tokens_per_turn": max_new_tokens * (2 if bounded else 1),
            "max_tool_calls_per_turn": 2 if bounded else None,
            "max_length_continuations": 1 if bounded else 0,
            "max_steps": self.max_steps,
            "temperature": temperature,
        }

    def _generate(self, messages: list[dict], *, temperature: float, max_new_tokens: int) -> str:
        import torch

        encoded = self.tokenizer.apply_chat_template(
            messages,
            tools=self.tools,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"] if hasattr(encoded, "get") else encoded
        input_ids = input_ids.to(self.model.device)
        prompt_length = input_ids.shape[1]
        bounded = self.generation_policy == "bounded-v1"
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        attempts = []
        repetition_penalty = float(
            getattr(getattr(self.model, "generation_config", None), "repetition_penalty", 1.0)
        )
        for attempt in range(2 if bounded else 1):
            boundary = ToolCallBoundary(self.tokenizer, prompt_length) if bounded else None
            options = {}
            if boundary is not None:
                from transformers import StoppingCriteriaList

                options["stopping_criteria"] = StoppingCriteriaList([boundary])
            with torch.no_grad():
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=temperature > 0,
                    temperature=max(temperature, 1e-5),
                    **(
                        {"top_p": 1.0, "top_k": 0, "repetition_penalty": repetition_penalty}
                        if bounded
                        else {}
                    ),
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                    **options,
                )
            new_tokens = output.shape[1] - input_ids.shape[1]
            generated = output[0, prompt_length:]
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            if new_tokens and int(output[0, -1]) in eos_ids:
                finish = "eos"
            elif boundary is not None and boundary.stopped:
                finish = "tool_call_limit"
            elif new_tokens >= max_new_tokens:
                finish = "length"
            else:
                finish = "unknown"
            attempts.append(
                {
                    "generated_tokens": new_tokens,
                    "finish_reason": finish,
                    "raw_content": text,
                }
            )
            if (
                bounded
                and attempt == 0
                and finish == "length"
                and not valid_tool_turn(bounded_tool_calls(text), 2)
            ):
                # Continue the exact sampled token prefix; no tools ran and no resampling occurs.
                input_ids = output
                continue
            break
        self.last_generation = {
            "generated_tokens": int(generated.shape[0]),
            "finish_reason": finish,
            "continued": len(attempts) > 1,
            "attempts": attempts,
            "prompt_token_ids": output[0, :prompt_length].tolist(),
            "generated_token_ids": generated.tolist(),
            "sampling": {
                "temperature": temperature,
                "top_p": 1.0 if bounded else None,
                "top_k": 0 if bounded else None,
                "repetition_penalty": repetition_penalty,
            },
        }
        return text

    def rollout(self, row: dict, *, temperature: float = 0.8, max_new_tokens: int = 256) -> dict:
        if max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature nonnegative")
        query = str(row["query"])
        task_type = str(row.get("task_type") or "product")
        task_id = row_task_id(row)
        session = ShoppingSession(task_id=task_id, query=query)
        intent = infer_intent(query, task_type)
        count = requested_count_hint(row)
        if count is not None:
            intent.requested_count = count
        system_prompt = system_prompt_for(intent)
        if self.generation_policy == "bounded-v1":
            system_prompt += BOUNDED_INSTRUCTION
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
        candidates: dict[str, Candidate] = {}
        actions, selected, status, completed = [], [], "running", False
        run_error = None
        generation_events = []
        stopped_reason = "local_rollout_stopped"
        for turn in range(self.max_steps):
            self.last_generation = None
            text = self._generate(messages, temperature=temperature, max_new_tokens=max_new_tokens)
            if self.last_generation is not None:
                generation_events.append({"turn": turn + 1, **self.last_generation})
            calls = (
                bounded_tool_calls(text)
                if self.generation_policy == "bounded-v1"
                else parse_tool_calls(text)
            )
            max_calls = 2 if self.generation_policy == "bounded-v1" else None
            if not valid_tool_turn(calls, max_calls):
                actions.append({"tool": "invalid_tool_call", "args": {}, "result": text})
                if self.generation_policy == "bounded-v1":
                    stopped_reason = (
                        "generation_length_exhausted"
                        if (self.last_generation or {}).get("finish_reason") == "length"
                        else "invalid_tool_call"
                    )
                break
            assistant = _assistant_message(text, calls)
            messages.append(assistant)
            # Validate all calls against the evidence available before this turn.
            guards = [session.guard(call["name"], call["arguments"]) for call in calls]
            for call, message_call, guard_reason in zip(calls, assistant["tool_calls"], guards):
                name, arguments = call["name"], call["arguments"]
                session.record_attempt(name, arguments)
                if run_error:
                    result = {"skipped": "previous tool in the batch failed"}
                elif guard_reason:
                    result = session.reject(name, arguments, guard_reason)
                else:
                    try:
                        if name == "find_product":
                            raw = self.client.find_product(**arguments)
                            result, projection = project_observation(name, raw)
                            session.record_search(result, projection)
                            for product in result:
                                product_id = str(product["product_id"])
                                existing = candidates.get(product_id) or Candidate(
                                    product_id=product_id
                                )
                                shop_id = product.get("shop_id")
                                candidates[product_id] = existing.model_copy(
                                    update={
                                        "shop_id": str(shop_id) if shop_id else existing.shop_id,
                                        "title": str(product.get("title", existing.title)),
                                        "price": product.get("price", existing.price),
                                        "service": list(product.get("service") or existing.service),
                                    }
                                )
                        elif name == "view_product_information":
                            raw = self.client.view_product_information(
                                arguments.get("product_ids", "")
                            )
                            result, projection = project_observation(name, raw)
                            session.record_details(result, projection)
                            for details in result:
                                product_id = str(details["product_id"])
                                if product_id not in candidates:
                                    continue
                                candidate = candidates[product_id]
                                candidates[product_id] = candidate.model_copy(
                                    update={"inspected": True, "details": details}
                                )
                        elif name == "recommend_product":
                            result = {"product_ids": arguments.get("product_ids", "")}
                            proposed = [
                                value.strip()
                                for value in str(arguments.get("product_ids", "")).split(",")
                                if value.strip()
                            ]
                            verification = verify_selection(proposed, intent, candidates)
                            if verification.valid:
                                selected, status, completed = proposed, "success", True
                            else:
                                result["verifier_errors"] = verification.errors
                        elif name == "terminate":
                            result = arguments
                            status, completed = str(arguments.get("status", "failure")), True
                        else:
                            result = {"model_protocol_error": f"unsupported tool: {name}"}
                    except (ShoppingBenchError, TypeError, ValueError) as exc:
                        result = {"infrastructure_error": str(exc)}
                        run_error = {"type": type(exc).__name__, "message": str(exc)}
                actions.append(
                    {
                        "tool": name,
                        "args": arguments,
                        "result": result,
                        "guard_rejected": bool(
                            isinstance(result, dict) and result.get("action_guard_rejected")
                        ),
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": message_call["id"],
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            if completed or run_error:
                break
        if status == "running":
            status = "failure"
        trace = {
            "task_id": task_id,
            "query": query,
            "task_type": task_type,
            "intent": intent.model_dump(),
            "system_prompt": system_prompt,
            "status": status,
            "agent_completed": completed,
            "verifier_passed": bool(selected),
            "selected_product_ids": selected,
            "step_count": sum(message["role"] == "assistant" for message in messages),
            "repeat_count": session.repeat_action_count,
            "actions": actions,
            "messages": messages,
            "termination_reason": ("verified_recommendation" if selected else stopped_reason),
            "infrastructure_invalid": bool(run_error),
            "harness": session.snapshot(),
            "generation_config": self.generation_config(temperature, max_new_tokens),
            "generation_events": generation_events,
        }
        trace["harness"]["local_generation_policy"] = self.generation_policy
        if self.generation_policy == "bounded-v1":
            trace["harness"]["prompt_version"] += "-bounded-v1"
        if run_error:
            trace["error"] = run_error
        trace["reward_detail"] = score_trace(trace, row, task_type).model_dump()
        expected = gold_product_ids(row)
        trace["gold_match"] = bool(expected) and selected[: len(expected)] == expected
        return trace


def prepare_rollout_output(output: Path, config: dict, *, resume: bool) -> Counter:
    """Reject mixed evaluation settings before loading a model or appending any rows."""
    metadata = output.with_suffix(output.suffix + ".meta.json")
    populated = output.exists() and output.stat().st_size > 0
    if populated and not resume:
        raise ValueError(f"refusing to overwrite {output}; use a new run directory or --resume")
    if metadata.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved != config:
            raise ValueError(
                f"generation/run configuration differs from {metadata}; use a new output"
            )
    elif populated and config["generation"]["policy"] != "legacy":
        raise ValueError(f"{output} has no generation metadata; cannot resume with bounded-v1")
    if populated:
        for line_number, line in enumerate(output.open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                trace = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{output}:{line_number}: incomplete record; repair before resume"
                ) from exc
            if not isinstance(trace, dict) or not isinstance(trace.get("task_id"), str):
                raise TypeError(f"{output}:{line_number}: invalid trajectory record")
            trace_config = trace.get("generation_config")
            if (trace_config is not None and trace_config != config["generation"]) or (
                trace_config is None and config["generation"]["policy"] != "legacy"
            ):
                raise ValueError(
                    f"{output}:{line_number}: missing or incompatible generation_config"
                )
        with output.open("rb") as handle:
            handle.seek(-1, 2)
            if handle.read(1) != b"\n":
                raise ValueError(f"{output}: final record needs a newline before resume")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Legacy files without metadata retain the legacy resume contract.
    if not metadata.exists() and not populated:
        metadata.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return completed_samples(output) if resume else Counter()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Qwen rollouts for ShoppingBench")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--task-type",
        choices=("product", "shop", "voucher", "web"),
        help="Evaluate only this task type from a mixed dataset.",
    )
    parser.add_argument("--task-ids-from", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:5631")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--generation-policy",
        choices=GENERATION_POLICIES,
        default="legacy",
        help="bounded-v1 limits read-only batches to two and continues a truncated turn once",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.max_steps, args.group_size, args.limit) < 1:
        parser.error("token/step limits, group-size and limit must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    config = {
        "generation": LocalShoppingAgent(
            None,
            None,
            None,
            max_steps=args.max_steps,
            generation_policy=args.generation_policy,
        ).generation_config(args.temperature, args.max_new_tokens),
        "model_path": str(args.model_path.resolve()),
        "adapter_path": str(args.adapter_path.resolve()) if args.adapter_path else None,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "task_ids_sha256": (
            hashlib.sha256(args.task_ids_from.read_bytes()).hexdigest()
            if args.task_ids_from
            else None
        ),
        "task_type": args.task_type,
        "group_size": args.group_size,
        "limit": args.limit,
        "seed": args.seed,
        "base_url": args.base_url,
        "dtype": "bfloat16" if args.bf16 else "float16",
        "prompt_sha256": hashlib.sha256(
            (
                SYSTEM_PROMPT
                + (BOUNDED_INSTRUCTION if args.generation_policy == "bounded-v1" else "")
            ).encode()
        ).hexdigest(),
        "tool_schema_sha256": hashlib.sha256(
            json.dumps(openai_tool_schemas(), sort_keys=True).encode()
        ).hexdigest(),
    }
    try:
        prior_samples = prepare_rollout_output(args.output, config, resume=args.resume)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
    ).to("cuda")
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    with (
        ShoppingBenchClient(args.base_url) as client,
        args.output.open(mode, encoding="utf-8") as out,
    ):
        agent = LocalShoppingAgent(
            model,
            tokenizer,
            client,
            max_steps=args.max_steps,
            generation_policy=args.generation_policy,
        )
        selected_ids = (
            {row_task_id(row) for row in jsonl_objects(args.task_ids_from)}
            if args.task_ids_from
            else None
        )
        row_count = 0
        for row in jsonl_objects(args.dataset):
            if args.task_type and str(row.get("task_type") or "product") != args.task_type:
                continue
            task_id = row_task_id(row)
            if selected_ids is not None and task_id not in selected_ids:
                continue
            if args.generation_policy == "bounded-v1":
                if row_count >= args.limit:
                    break
                row_count += 1
            completed = min(prior_samples[task_id], args.group_size)
            if completed >= args.group_size:
                continue
            if args.generation_policy == "legacy":
                if row_count >= args.limit:
                    break
                row_count += 1
            for sample in range(completed, args.group_size):
                trace = agent.rollout(
                    row,
                    temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens,
                )
                out.write(json.dumps(trace, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    json.dumps(
                        {
                            "task_id": trace["task_id"],
                            "sample": sample,
                            "reward": trace["reward_detail"]["reward"],
                            "success": trace["reward_detail"]["success"],
                        }
                    )
                )
    if args.official_output:
        write_official_rollouts(args.output, args.official_output)


if __name__ == "__main__":
    main()
