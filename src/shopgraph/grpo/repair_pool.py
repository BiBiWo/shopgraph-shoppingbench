"""Stream eligible training decision prefixes, without copying evaluation traces or weights."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def records(p):
    return [json.loads(s) for s in p.open() if s.strip()]


def targets(row):
    rewards = row["reward"]
    return {str(r["product_id"]) for r in (rewards if isinstance(rewards, list) else [rewards])}


def norm(s):
    return " ".join(s.casefold().split())


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def extract(first, second):
    protected = records(second / "data/protected-tasks.jsonl") + records(
        second / "data/full150.jsonl"
    )
    excluded_ids = {r.get("task_id") for r in protected}
    queries = {norm(r["query"]) for r in protected}
    products = set().union(*(targets(r) for r in protected))
    counts = Counter()
    pool = []
    successes = defaultdict(set)
    for i in range(1, 11):
        run = first if i <= 5 else second
        ds = {t["task_id"]: t for t in records(run / f"data/round-{i}.jsonl")}
        path = run / f"trajectories/round-{i}/traces.jsonl"
        for line, t in enumerate(records(path), 1):
            counts["total"] += 1
            tid = t["task_id"]
            row = ds[tid]
            if tid in excluded_ids or norm(row["query"]) in queries or targets(row) & products:
                counts["protected"] += 1
                continue
            if t["query"] != row["query"] or t["task_type"] != row["task_type"]:
                raise ValueError("source mismatch")
            if t.get("infrastructure_invalid") or not t["reward_detail"]["reward_valid"]:
                counts["invalid"] += 1
                continue
            if t["reward_detail"]["success"]:
                counts["success"] += 1
                successes[tid].add(frozenset(map(str, t["selected_product_ids"])))
                continue
            counts["failure"] += 1
            pool.append((i, line, row, t))
    unique = {}
    for i, line, row, t in pool:
        tid = row["task_id"]
        baskets = successes[tid] | {frozenset(targets(row))}
        turns = [j for j, m in enumerate(t["messages"]) if m["role"] == "assistant"]
        events = t["generation_events"]
        if not turns or len(events) != len(turns):
            counts["missing_or_malformed_last_action"] += 1
            continue
        pivot = len(turns) - 1
        prefix = t["messages"][: turns[pivot]]
        event = events[pivot]
        seen = set()
        found = set()
        for m in prefix:
            if m["role"] != "tool":
                continue
            result = json.loads(m["content"])
            if not isinstance(result, list):
                continue
            if m["name"] in ("find_product", "view_product_information"):
                dest = found if m["name"] == "find_product" else seen
                dest.update(str(x["product_id"]) for x in result if "product_id" in x)
        direct = any(b and b <= seen for b in baskets)
        view = any(b and b <= found for b in baskets)
        if direct:
            mode = "direct"
        elif view and pivot <= 10 and t["selected_product_ids"]:
            mode = "inspect"
        elif t["selected_product_ids"] and seen and len(seen) > len(targets(row)):
            mode = "alternate"
        else:
            counts["no_local_candidate"] += 1
            continue
        key = fingerprint(event["prompt_token_ids"])
        old = t["messages"][turns[pivot]]["raw_content"]
        item = {
            "key": key,
            "mode": mode,
            "round": i,
            "line": line,
            "task_id": tid,
            "task_type": t["task_type"],
            "pivot": pivot,
            "prefix": prefix,
            "rejected": old,
            "prompt_ids": event["prompt_token_ids"],
            "rejected_ids": event["generated_token_ids"],
            "task": row,
            "before": t["reward_detail"],
            "source_sha256": fingerprint(t),
        }
        if key not in unique:
            unique[key] = item
        else:
            counts["duplicate_prefix"] += 1
    counts.update(t["mode"] for t in unique.values())
    print(json.dumps(dict(counts)), file=sys.stderr)
    for t in unique.values():
        print(json.dumps(t, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    extract(args.first, args.second)
