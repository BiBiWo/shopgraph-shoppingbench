import json

import pytest

from shopgraph.training.sft.train import load_examples, training_messages


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
        assert tools and tokenize
        ids = [1]
        for message in messages:
            ids += [2 if message["role"] == "user" else 3, len(str(message))]
        if add_generation_prompt:
            ids += [3]
        return ids


def test_action_only_labels_mask_context(tmp_path):
    path = tmp_path / "train.jsonl"
    row = {
        "messages": [
            {"role": "user", "content": "find it"},
            {"role": "assistant", "content": "call"},
        ],
        "tools": [{"type": "function", "function": {"name": "find_product"}}],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    example = load_examples(FakeTokenizer(), path, max_length=20)[0]

    assert example.labels[:-1] == [-100] * (len(example.labels) - 1)
    assert example.labels[-1] != -100


def test_rejects_when_no_action_fits(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "q"}], "tools": [{}]}) + "\n"
    )

    with pytest.raises(ValueError, match="no assistant actions"):
        load_examples(FakeTokenizer(), path, max_length=20)


def test_allows_final_prompt_token_to_merge_with_assistant(tmp_path):
    class MergedBoundaryTokenizer(FakeTokenizer):
        def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
            return [1, 2, 3] if add_generation_prompt else [1, 2, 4, 5]

    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "find it"},
                    {"role": "assistant", "content": "call"},
                ],
                "tools": [{"type": "function", "function": {"name": "find_product"}}],
            }
        )
        + "\n"
    )

    example = load_examples(MergedBoundaryTokenizer(), path, max_length=20)[0]

    assert example.labels == [-100, -100, 4, 5]


def test_training_messages_adds_the_runtime_system_prompt():
    messages = training_messages(
        {
            "metadata": {"task_type": "product"},
            "messages": [{"role": "user", "content": "Find one item."}],
        }
    )

    assert messages[0]["role"] == "system"
    assert "requested_count" in messages[0]["content"]
    assert messages[1]["role"] == "user"


def test_training_messages_removes_teacher_rationale_before_a_tool_call():
    messages = training_messages(
        {
            "metadata": {"task_type": "product"},
            "messages": [
                {"role": "user", "content": "Find one item."},
                {"role": "assistant", "content": "Long analysis", "tool_calls": [{"id": "x"}]},
            ],
        }
    )

    assert messages[2]["content"] is None
    assert messages[2]["tool_calls"] == [{"id": "x"}]


def test_teacher_replay_counts_action_tokens_and_masks_prompt(tmp_path):
    from types import SimpleNamespace

    from shopgraph.data.collection import sft_row
    from shopgraph.training.records import write_rows
    from shopgraph.training.replay.data import prepare_replay

    teacher = {
        "task_id": "teacher",
        "task_type": "product",
        "messages": [
            {"role": "user", "content": "find shoes"},
            {"role": "assistant", "content": "action"},
        ],
    }
    old_sft = tmp_path / "old.jsonl"
    write_rows(old_sft, [sft_row(dict(teacher, task_id=str(i))) for i in range(6)])
    args = SimpleNamespace(old_sft=old_sft, max_length=64)
    count, path = prepare_replay([teacher], FakeTokenizer(), tmp_path, args, float("inf"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]

    assert count == 1
    assert [row["source"] for row in rows] == ["new_teacher"] + ["old_replay"] * 3
    assert len({row["task_id"] for row in rows}) == 4
    for row in rows:
        assert row["prompt_ids"] and len(row["action_ids"]) == 1
        assert -100 not in row["action_ids"]
