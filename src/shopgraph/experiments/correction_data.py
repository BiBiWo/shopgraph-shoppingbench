"""Compile verified assistant turns into masked training examples, entirely offline."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from shopgraph.agent.actions import bounded_tool_calls, valid_tool_turn
from shopgraph.agent.harness import product_ids
from shopgraph.environment.tools import openai_tool_schemas
from shopgraph.experiments.repair_pool import norm, records, targets
from shopgraph.training.rollout import BOUNDED_INSTRUCTION, row_task_id
from shopgraph.training.sft.train import _ids, training_messages


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def signature(text):
    """Compare executed arguments, ignoring presentation and omitted search defaults."""
    calls = bounded_tool_calls(text)
    check(valid_tool_turn(calls, 2), "invalid action")
    result = []
    for c in calls:
        args = dict(c["arguments"])
        if c["name"] == "find_product":
            for name, default in {
                "page": 1,
                "sort": "default",
                "shop_id": None,
                "price": None,
                "service": None,
            }.items():
                if args.get(name) == default:
                    args.pop(name, None)
        result.append((c["name"], json.dumps(args, sort_keys=True)))
    return result


def divergence(chosen, rejected):
    """Mark the first differing turn vs the negative with the longest matching prefix."""
    good = list(map(signature, chosen))
    pivots = []
    for path in rejected:
        bad = list(map(signature, path))
        diff = next((i for i, (a, b) in enumerate(zip(good, bad)) if a != b), None)
        check(diff is not None, "no distinct decision to credit")
        pivots.append(diff)
    return max(pivots), pivots


def compatible_history(msgs):
    for msg in msgs:
        if msg["role"] != "assistant":
            continue
        names = [c["function"]["name"] for c in msg.get("tool_calls", [])]
        if not valid_tool_turn([{"name": n} for n in names], 2):
            return False
    return True


def encode(tokenizer, history, action):
    tools = openai_tool_schemas()

    def render(msgs, generate):
        return list(
            _ids(
                tokenizer.apply_chat_template(
                    msgs, tools=tools, tokenize=True, add_generation_prompt=generate
                )
            )
        )

    prompt = render(history, True)
    full = render([*history, action], False)
    check(full[: len(prompt)] == prompt and len(full) > len(prompt), "action boundary changed")
    target = full[len(prompt) :]
    calls = bounded_tool_calls(tokenizer.decode(target, skip_special_tokens=False))
    check(valid_tool_turn(calls, 2), "incompatible supervision target")
    return prompt, target


def branches(v1, v2):
    saved = {r["key"]: r["trace"] for r in records(v1 / "trajectories/verified.jsonl")}
    audit = json.loads((v1 / "reports/audit.json").read_text())
    for filename, size in [("preferences.jsonl", 1), ("inspection_candidates.jsonl", 2)]:
        file = v1 / "data" / filename
        check(sha(file) == audit["by_file"][filename]["sha256"], "changed v1 input")
        for row in records(file):
            trace = saved[row["key"]]
            check(
                row["accepted"]
                and row["before"]["reward_valid"]
                and not row["before"]["success"]
                and row["after"]["success"]
                and row["ordered"]["success"]
                and trace["task_id"] == row["task_id"]
                and not trace["infrastructure_invalid"]
                and trace["verifier_passed"],
                "unverified original repair",
            )
            msgs = trace["messages"]
            start = [i for i, m in enumerate(msgs) if m["role"] == "assistant"][-size]
            check(
                [m["raw_content"] for m in msgs[start:] if m["role"] == "assistant"]
                == row["decisions"]
                and len(row["decisions"]) == size,
                "teacher action mismatch",
            )
            yield row, msgs[:start], msgs[start:], [[row["rejected"]]], size == 1
    file = v2 / "data/clean_suffixes.jsonl"
    check(
        sha(file) == json.loads((v2 / "reports/audit.json").read_text())["clean_sha256"],
        "changed v2 input",
    )
    for row in records(file):
        check(not row["warnings"], "unclean suffix")
        yield (
            row,
            row["prefix"],
            row["chosen_messages"],
            [p["actions"] for p in row["rejected_paths"]],
            False,
        )


def selected_ids(msgs):
    final = next(m for m in reversed(msgs) if m["role"] == "assistant")
    function = final["tool_calls"][0]["function"]
    check(function["name"] == "recommend_product", "not a recommendation")
    args = function["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    return set(product_ids(args["product_ids"]))


def build(args, tokenizer):
    held = [r for file in args.protected for r in records(file)]
    ids = {row_task_id(r) for r in held}
    queries = {norm(r["query"]) for r in held}
    exclude = set().union(*(targets(r) for r in held))

    def query(msgs):
        return norm(next(m["content"] for m in msgs if m["role"] == "user"))

    def eligible(tid, msgs):
        return tid not in ids and query(msgs) not in queries and not selected_ids(msgs) & exclude

    training = []
    pairs = []
    sources = []
    fixed = set()
    fixed_queries = set()
    for row, history, suffix, negatives, single in branches(args.v1, args.v2):
        tid = row["task_id"]
        check(eligible(tid, history + suffix), "protected evaluation overlap")
        fixed.add(tid)
        fixed_queries.add(query(history))
        turns = [m["raw_content"] for m in suffix if m["role"] == "assistant"]
        key, indices = divergence(turns, negatives)
        sources.append(
            {
                "key": row["key"],
                "task_id": tid,
                "teacher": row["teacher"],
                "turns": len(turns),
                "divergence": key + 1,
                "per_negative": [i + 1 for i in indices],
            }
        )
        msgs = training_messages({"messages": history + suffix, "task_type": row["task_type"]})
        number = 0
        for i in range(len(history), len(msgs)):
            action = msgs[i]
            if action["role"] != "assistant":
                continue
            prompt, target = encode(tokenizer, msgs[:i], action)
            if number == 0 and "prompt_ids" in row:
                check(prompt == row["prompt_ids"], "v1 context differs")
            training.append(
                {
                    "task_id": tid,
                    "task_type": row["task_type"],
                    "key": row["key"],
                    "turn": number + 1,
                    "kind": "divergence" if number == key else "continuation",
                    "weight": args.weight if number == key else 1.0,
                    "prompt_ids": prompt,
                    "action_ids": target,
                }
            )
            if single:
                # Render both actions with the same template and end marker as SFT.
                calls = bounded_tool_calls(row["rejected"])
                rejected = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": c["name"],
                                "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                            },
                        }
                        for c in calls
                    ],
                }
                prev, bad = encode(tokenizer, msgs[:i], rejected)
                check(prev == prompt and target != bad, "invalid preference")
                pairs.append(
                    {
                        "task_id": tid,
                        "key": row["key"],
                        "prompt_ids": prompt,
                        "chosen_ids": target,
                        "rejected_ids": bad,
                    }
                )
            number += 1
    # One rehearsal decision per distinct verified task; cycle task types and action types.
    old = records(args.rehearsal)
    rng = random.Random(args.seed)
    rng.shuffle(old)
    replay = []
    taken = set()
    kinds = ["product", "shop", "voucher"]
    actions = ["find_product", "view_product_information", "recommend_product"]
    for r in old:
        if len(replay) >= args.count:
            break
        tid = r["task_id"]
        task_type = r["metadata"]["task_type"]
        if task_type != kinds[len(replay) % 3] or tid in fixed or tid in taken:
            continue
        msgs = training_messages(r)
        if not compatible_history(msgs):
            continue
        if BOUNDED_INSTRUCTION not in msgs[0]["content"]:
            msgs[0]["content"] += BOUNDED_INSTRUCTION
        if query(msgs) in fixed_queries or not eligible(tid, msgs):
            continue
        want = actions[(len(replay) // 3) % 3]
        options = [
            i
            for i, m in enumerate(msgs)
            if m["role"] == "assistant"
            and m.get("tool_calls")
            and m["tool_calls"][0]["function"]["name"] == want
        ]
        if not options:
            continue
        i = rng.choice(options)
        prompt, target = encode(tokenizer, msgs[:i], msgs[i])
        if len(prompt) + len(target) > args.max_length:
            continue
        taken.add(tid)
        replay.append(
            {
                "task_id": tid,
                "task_type": task_type,
                "kind": "rehearsal",
                "weight": 1.0,
                "prompt_ids": prompt,
                "action_ids": target,
            }
        )
    check(len(replay) == args.count, "insufficient distinct rehearsal tasks")
    check(len({r["key"] for r in sources}) == len(sources), "duplicate repair")
    all_steps = training + replay
    lengths = [len(r["prompt_ids"]) + len(r["action_ids"]) for r in all_steps]
    check(
        max(lengths) <= args.max_length
        and all(
            len(r["prompt_ids"]) + max(len(r["chosen_ids"]), len(r["rejected_ids"]))
            <= args.max_length
            for r in pairs
        ),
        "context limit exceeded",
    )
    check(
        len({(tuple(r["prompt_ids"]), tuple(r["action_ids"])) for r in all_steps})
        == len(all_steps),
        "duplicate training example",
    )
    dest = args.run / "data"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {
        "examples": len(all_steps),
        "sft_repairs": len(training),
        "trajectories": len(sources),
        "tasks": len(fixed),
        "preferences": len(pairs),
        "max_tokens": max(lengths),
        "weight": args.weight,
        "seed": args.seed,
        "kinds": dict(Counter(x["kind"] for x in all_steps)),
        "first_divergence": dict(Counter(str(x["divergence"]) for x in sources)),
        "rehearsal_types": dict(Counter(x["task_type"] for x in replay)),
        "protected_files": {p.name: sha(p) for p in args.protected},
        "tokenizer": {
            n: sha(args.tokenizer / n) for n in ("tokenizer.json", "tokenizer_config.json")
        },
        "sha256": {},
    }
    for name, rows in [
        ("weighted.jsonl", all_steps),
        ("single_dpo.jsonl", pairs),
        ("sources.jsonl", sources),
    ]:
        path = dest / name
        with path.open("x") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        manifest["sha256"][name] = sha(path)
    with (dest / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    for arg in ("v1", "v2", "rehearsal", "run", "tokenizer"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--protected", required=True, type=Path, nargs="+")
    parser.add_argument("--weight", type=float, default=2.0)
    parser.add_argument("--max-length", type=int, default=24576)
    parser.add_argument("--count", type=int, default=110)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    print(
        json.dumps(
            build(args, AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True))
        )
    )


if __name__ == "__main__":
    main()
