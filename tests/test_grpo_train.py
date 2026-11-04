import json

from shopgraph.grpo.train import load_examples


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt):
        assert tools and tokenize
        ids = [1]
        for message in messages:
            ids += [2 if message["role"] == "user" else 3, len(str(message))]
        if add_generation_prompt:
            ids += [3]
        return ids


def test_grpo_examples_mask_only_assistant_action(tmp_path):
    path = tmp_path / "grpo.jsonl"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "q"},
                    {"role": "assistant", "content": "action"},
                ],
                "tools": [{"type": "function"}],
                "advantage": 0.75,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    example = load_examples(FakeTokenizer(), path, 20)[0]
    assert example.advantage == 0.75
    assert example.action_mask[:-1] == [0] * (len(example.action_mask) - 1)
    assert example.action_mask[-1] == 1
