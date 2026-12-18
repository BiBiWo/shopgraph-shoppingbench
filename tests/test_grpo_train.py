import json

from shopgraph.training.grpo.train import load_examples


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


def test_exact_samples_do_not_render_or_append_eos(tmp_path):
    path = tmp_path / "exact.jsonl"
    path.write_text(
        json.dumps(
            {
                "advantage": -1,
                "generation_events": [
                    {
                        "prompt_token_ids": [10, 11],
                        "generated_token_ids": [20, 21],
                        "sampling": {
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "top_k": 0,
                            "repetition_penalty": 1.05,
                        },
                    }
                ],
            }
        )
        + "\n"
    )
    example = load_examples(None, path, 4)[0]
    assert example.input_ids == [10, 11, 20, 21]
    assert example.action_mask == [0, 0, 1, 1]
    assert example.repetition_penalty == 1.05
    import pytest

    with pytest.raises(ValueError, match="exceeds max_length"):
        load_examples(None, path, 3)


def test_missing_penalty_requires_verified_default(tmp_path):
    import pytest

    path = tmp_path / "exact.jsonl"
    path.write_text(
        json.dumps(
            {
                "advantage": 1,
                "generation_events": [
                    {
                        "prompt_token_ids": [1, 2],
                        "generated_token_ids": [3],
                        "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
                    }
                ],
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="repetition penalty missing"):
        load_examples(None, path, 10)
    example = load_examples(None, path, 10, default_repetition_penalty=1.05)[0]
    assert example.repetition_penalty == 1.05
