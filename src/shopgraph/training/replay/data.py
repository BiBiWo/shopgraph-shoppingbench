"""Mix teacher repairs with historical demonstrations by supervised token count."""

import random
import time

from shopgraph.data.collection import sft_row
from shopgraph.data.dataset import jsonl_objects
from shopgraph.training.records import write_rows
from shopgraph.training.rollout import BOUNDED_INSTRUCTION
from shopgraph.training.sft.train import load_examples, training_messages


def prepare_replay(teachers, tokenizer, root, args, prepare_by):
    teacher_examples = []
    for trace in teachers:
        single = root / "data" / "teacher-example.jsonl"
        write_rows(single, [sft_row(trace)])
        teacher_examples.extend(
            (trace["task_id"], e) for e in load_examples(tokenizer, single, args.max_length)
        )
    if teacher_examples and time.time() < prepare_by:
        # Build a bounded stream by action-token mass, rather than trajectory count.
        old_rows = list(jsonl_objects(args.old_sft))
        random.Random(42).shuffle(old_rows)
        old_examples = []
        target = 3 * sum(sum(token != -100 for token in e.labels) for _, e in teacher_examples)
        old_tokens = 0
        for row in old_rows:
            row["messages"] = training_messages(row)
            row["messages"][0]["content"] += BOUNDED_INSTRUCTION
            single = root / "data" / "old-example.jsonl"
            write_rows(single, [row])
            try:
                examples = load_examples(tokenizer, single, args.max_length)
            except ValueError:
                continue
            old_examples.extend((row["task_id"], e) for e in examples)
            old_tokens += sum(sum(t != -100 for t in e.labels) for e in examples)
            if old_tokens >= target:
                break
        stream = []
        for kind, examples in [("new_teacher", teacher_examples), ("old_replay", old_examples)]:
            for task_id, example in examples:
                boundary = next(i for i, value in enumerate(example.labels) if value != -100)
                stream.append(
                    {
                        "task_id": task_id,
                        "source": kind,
                        "prompt_ids": example.input_ids[:boundary],
                        "action_ids": example.input_ids[boundary:],
                    }
                )
        write_rows(root / "data/auxiliary-sft.jsonl", stream)

        return len(teacher_examples), root / "data/auxiliary-sft.jsonl"
    return len(teacher_examples), None
