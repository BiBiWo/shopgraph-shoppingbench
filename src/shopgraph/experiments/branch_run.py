"""Bounded GPU student continuations for teacher action interventions."""

import argparse
import json
import time
from pathlib import Path

from shopgraph.common.artifacts import append_jsonl
from shopgraph.common.teacher_budget import Budget, BudgetExhausted
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.environment.tools import openai_tool_schemas
from shopgraph.experiments.credit import InterventionAgent, branch_pivot, preference_pair
from shopgraph.reward.scorer import score_trace
from shopgraph.training.replay.auxiliary import action_ids
from shopgraph.training.replay.teacher import next_teacher_action


def main():
    parser = argparse.ArgumentParser()
    for name in ("model-path", "adapter-path", "tasks", "sources", "output-dir", "teacher-config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = PeftModel.from_pretrained(
        AutoModelForCausalLM.from_pretrained(
            args.model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
        ).to("cuda"),
        args.adapter_path,
    ).eval()
    config = json.loads(args.teacher_config.read_text())
    proposal_teacher = config.get("credit_teacher", config["teachers"][0])
    budget = Budget(args.output_dir.parent / "teacher/reports/budget.sqlite", config["budget_usd"])
    tasks = {t["task_id"]: t for t in map(json.loads, args.tasks.open())}
    sources = list(map(json.loads, args.sources.open()))
    seen = set()
    attempted = pairs = 0
    for source in sources:
        if attempted >= args.limit or time.time() + 120 >= args.deadline:
            break
        tid = source["task_id"]
        detail = score_trace(source, tasks[tid], order_independent=True)
        if (
            tid in seen
            or not detail.reward_valid
            or detail.success
            or not source.get("generation_events")
        ):
            continue
        seen.add(tid)
        pivot = branch_pivot(source)
        if pivot is None:
            continue
        attempted += 1
        assistant_indices = [
            i for i, m in enumerate(source["messages"]) if m["role"] == "assistant"
        ]
        boundary = (
            assistant_indices[pivot] if pivot < len(assistant_indices) else len(source["messages"])
        )
        prompt = source["messages"][:boundary]
        original = source["generation_events"][pivot]["attempts"][-1]["raw_content"]
        try:
            alternative = next_teacher_action(
                proposal_teacher,
                args.output_dir.parent / "teacher",
                tid,
                budget,
                prompt,
                min(args.deadline, time.time() + 90),
            )
            outcomes = {}
            for label, action in [("original", original), ("alternative", alternative)]:
                outcomes[label] = []
                for sample in range(2):
                    if time.time() >= args.deadline:
                        raise TimeoutError("branch deadline")
                    torch.manual_seed(8000 + sample)
                    with ShoppingBenchClient(config["shopping_url"], timeout=20) as client:
                        agent = InterventionAgent(
                            model,
                            tokenizer,
                            client,
                            source_trace=source,
                            pivot=pivot,
                            action=action,
                            generation_policy="bounded-v1",
                            max_steps=12,
                        )
                        trace = agent.rollout(tasks[tid], temperature=1.0, max_new_tokens=1024)
                    trace["reward_detail"] = score_trace(
                        trace, tasks[tid], order_independent=True
                    ).model_dump()
                    trace["intervention"] = {
                        "pivot": pivot,
                        "branch": label,
                        "sample": sample,
                        "policy": str(args.adapter_path),
                        "proposal_teacher": proposal_teacher["model"],
                    }
                    append_jsonl(args.output_dir / "continuations.jsonl", trace)
                    outcomes[label].append(trace["reward_detail"])
            pair = preference_pair(
                original, alternative, outcomes["original"], outcomes["alternative"]
            )
            append_jsonl(
                args.output_dir / "attempts.jsonl",
                {
                    "task_id": tid,
                    "pivot": pivot,
                    "outcomes": outcomes,
                    "preference_created": bool(pair),
                    "remaining_student_turns": 12 - pivot - 1,
                    "teacher_model": proposal_teacher["model"],
                },
            )
            if pair:
                prefix, chosen = action_ids(tokenizer, prompt, alternative, openai_tool_schemas())
                sampled_prompt = source["generation_events"][pivot]["prompt_token_ids"]
                if prefix != sampled_prompt:
                    raise ValueError("pivot token prefix changed")
                pair.update(
                    task_id=tid,
                    prompt_ids=prefix,
                    chosen_ids=chosen,
                    teacher_model=proposal_teacher["model"],
                    rejected_ids=source["generation_events"][pivot]["generated_token_ids"],
                )
                append_jsonl(args.output_dir / "preferences.jsonl", pair)
                pairs += 1
        except BudgetExhausted:
            break
        except Exception as exc:  # noqa: BLE001 - persist failed interventions without manufacturing pairs
            append_jsonl(
                args.output_dir / "errors.jsonl",
                {
                    "task_id": tid,
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:200],
                },
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "candidate_states": attempted,
                "preference_pairs": pairs,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
