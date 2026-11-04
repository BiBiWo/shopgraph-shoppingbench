from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .artifacts import official_rollout_record
from .client import ShoppingBenchClient, ShoppingBenchError
from .dataset import jsonl_objects, stable_task_id
from .domain import Candidate
from .harness import ShoppingSession, project_observation
from .intent import infer_intent
from .prompts import SYSTEM_PROMPT
from .reward import gold_product_ids, score_trace
from .tools import openai_tool_schemas
from .verifier import verify_selection

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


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


def parse_tool_call(text: str) -> dict | None:
    match = TOOL_CALL.search(text)
    if not match:
        return None
    try:
        call = json.loads(match.group(1))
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


def _assistant_message(text: str, call: dict) -> dict:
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
        ],
        "raw_content": text,
    }


class LocalShoppingAgent:
    def __init__(self, model, tokenizer, client: ShoppingBenchClient, *, max_steps: int = 8):
        self.model = model
        self.tokenizer = tokenizer
        self.client = client
        self.max_steps = max_steps
        self.tools = openai_tool_schemas()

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
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=False)

    def rollout(
        self, row: dict, *, temperature: float = 0.8, max_new_tokens: int = 256
    ) -> dict:
        query = str(row["query"])
        task_type = str(row.get("task_type") or "product")
        task_id = row_task_id(row)
        session = ShoppingSession(task_id=task_id, query=query)
        intent = infer_intent(query, task_type)
        ledger = json.dumps(intent.model_dump(), ensure_ascii=False)
        messages = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\nConstraint ledger:\n{ledger}"},
            {"role": "user", "content": query},
        ]
        candidates: dict[str, Candidate] = {}
        actions, selected, status, completed = [], [], "running", False
        run_error = None
        for _ in range(self.max_steps):
            text = self._generate(
                messages, temperature=temperature, max_new_tokens=max_new_tokens
            )
            call = parse_tool_call(text)
            if call is None:
                actions.append({"tool": "invalid_tool_call", "args": {}, "result": text})
                break
            assistant = _assistant_message(text, call)
            messages.append(assistant)
            name, arguments = call["name"], call["arguments"]
            session.record_attempt(name, arguments)
            guard_reason = session.guard(name, arguments)
            if guard_reason:
                result = session.reject(name, arguments, guard_reason)
                actions.append(
                    {
                        "tool": name,
                        "args": arguments,
                        "result": result,
                        "guard_rejected": True,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": assistant["tool_calls"][0]["id"],
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                continue

            try:
                if name == "find_product":
                    raw = self.client.find_product(**arguments)
                    result, projection = project_observation(name, raw)
                    session.record_search(raw, projection)
                    for product in result:
                        product_id = str(product["product_id"])
                        candidates[product_id] = Candidate(
                            product_id=product_id,
                            shop_id=str(product.get("shop_id")) if product.get("shop_id") else None,
                            title=str(product.get("title", "")),
                            price=product.get("price"),
                            service=list(product.get("service") or []),
                        )
                elif name == "view_product_information":
                    raw = self.client.view_product_information(
                        arguments.get("product_ids", "")
                    )
                    result, projection = project_observation(name, raw)
                    session.record_details(raw, projection)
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
                {"tool": name, "args": arguments, "result": result, "guard_rejected": False}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": assistant["tool_calls"][0]["id"],
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            if selected or name == "terminate" or run_error:
                break
        if status == "running":
            status = "failure"
        trace = {
            "task_id": task_id,
            "query": query,
            "task_type": task_type,
            "status": status,
            "agent_completed": completed,
            "verifier_passed": bool(selected),
            "selected_product_ids": selected,
            "step_count": sum(message["role"] == "assistant" for message in messages),
            "repeat_count": session.repeat_action_count,
            "actions": actions,
            "messages": messages,
            "termination_reason": (
                "verified_recommendation" if selected else "local_rollout_stopped"
            ),
            "infrastructure_invalid": bool(run_error),
            "harness": session.snapshot(),
        }
        if run_error:
            trace["error"] = run_error
        trace["reward_detail"] = score_trace(trace, row, task_type).model_dump()
        expected = gold_product_ids(row)
        trace["gold_match"] = bool(expected) and selected[: len(expected)] == expected
        return trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Qwen rollouts for ShoppingBench")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--task-ids-from", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:5631")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, torch_dtype=torch.float16
    ).to("cuda")
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prior_samples = completed_samples(args.output) if args.resume else Counter()
    mode = "a" if args.resume else "w"
    with ShoppingBenchClient(args.base_url) as client, args.output.open(mode, encoding="utf-8") as out:
        agent = LocalShoppingAgent(model, tokenizer, client, max_steps=args.max_steps)
        selected_ids = (
            {row_task_id(row) for row in jsonl_objects(args.task_ids_from)}
            if args.task_ids_from
            else None
        )
        row_count = 0
        for row in jsonl_objects(args.dataset):
            task_id = row_task_id(row)
            if selected_ids is not None and task_id not in selected_ids:
                continue
            completed = min(prior_samples[task_id], args.group_size)
            if completed >= args.group_size:
                continue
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
