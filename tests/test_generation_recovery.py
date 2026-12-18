import json
from types import SimpleNamespace

import pytest

from shopgraph.training.rollout import LocalShoppingAgent, prepare_rollout_output

SEARCH = '<tool_call>{"name":"find_product","arguments":{"q":"shoes"}}</tool_call>'
SECOND_SEARCH = '<tool_call>{"name":"find_product","arguments":{"q":"boots"}}</tool_call>'
TERMINATE = '<tool_call>{"name":"terminate","arguments":{"status":"failure"}}</tool_call>'


class ScriptedTokenizer:
    eos_token_id = 1
    prompt = (0, 2)

    def __init__(self, torch, pieces):
        self.torch = torch
        self.pieces = {1: "<|im_end|>", **dict(enumerate(pieces, start=3))}

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": self.torch.tensor([self.prompt])}

    def decode(self, token_ids, **kwargs):
        return "".join(self.pieces[int(token_id)] for token_id in token_ids)


class ScriptedModel:
    device = "cpu"
    generation_config = SimpleNamespace(eos_token_id=ScriptedTokenizer.eos_token_id)

    def __init__(self, torch, segments):
        self.torch = torch
        self.segments = iter(segments)
        self.inputs = []

    def generate(
        self, *, input_ids, attention_mask, max_new_tokens, stopping_criteria=None, **kwargs
    ):
        assert attention_mask.tolist() == [[1] * input_ids.shape[1]]
        self.inputs.append((input_ids[0].tolist(), max_new_tokens))
        segment = next(self.segments)
        generated = input_ids[0].tolist()
        for token in segment[:max_new_tokens]:
            generated.append(token)
            output = self.torch.tensor([generated])
            stopped = any(bool(criterion(output, None)) for criterion in stopping_criteria or [])
            if stopped or token == self.generation_config.eos_token_id:
                break
        return self.torch.tensor([generated])


class Client:
    def __init__(self):
        self.queries = []

    def find_product(self, q):
        self.queries.append(q)
        return [{"product_id": q, "title": q}]


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def make_agent(torch, pieces, segments):
    pytest.importorskip("transformers")
    tokenizer = ScriptedTokenizer(torch, pieces)
    model = ScriptedModel(torch, segments)
    return LocalShoppingAgent(
        model, tokenizer, Client(), max_steps=1, generation_policy="bounded-v1"
    )


@pytest.mark.parametrize("split_at", [len("<tool_call>"), len("<tool_cal")])
def test_length_recovery_extends_original_prefix_and_executes_each_call_once(torch, split_at):
    first_piece, second_piece = SECOND_SEARCH[:split_at], SECOND_SEARCH[split_at:]
    agent = make_agent(torch, [SEARCH, first_piece, second_piece, "unused"], [[3, 4], [5, 6]])

    trace = agent.rollout({"query": "Find shoes and boots"}, max_new_tokens=2)

    assert agent.model.inputs == [([0, 2], 2), ([0, 2, 3, 4], 2)]
    assert agent.client.queries == ["shoes", "boots"]
    assert [action["tool"] for action in trace["actions"]] == ["find_product", "find_product"]
    assert trace["step_count"] == 1
    assert trace["generation_config"]["policy"] == "bounded-v1"
    assert len(trace["generation_events"]) == 1
    event = trace["generation_events"][0]
    assert event["generated_tokens"] == 3
    assert event["finish_reason"] == "tool_call_limit"
    assert event["continued"] is True
    assert [attempt["generated_tokens"] for attempt in event["attempts"]] == [2, 1]
    assert [attempt["finish_reason"] for attempt in event["attempts"]] == [
        "length",
        "tool_call_limit",
    ]
    assert [attempt["raw_content"] for attempt in event["attempts"]] == [
        SEARCH + first_piece,
        SEARCH + SECOND_SEARCH,
    ]


@pytest.mark.parametrize(("limit", "reason"), [(1, "length"), (2, "eos"), (3, "eos")])
def test_one_complete_read_only_call_does_not_continue(torch, limit, reason):
    agent = make_agent(torch, [SEARCH], [[3, 1]])

    trace = agent.rollout({"query": "Find shoes"}, max_new_tokens=limit)

    assert agent.model.inputs == [([0, 2], limit)]
    assert agent.client.queries == ["shoes"]
    assert trace["generation_events"][0]["finish_reason"] == reason
    assert trace["generation_events"][0]["continued"] is False


@pytest.mark.parametrize("malformed", ["<tool_call>{broken", SEARCH + "<tool_cal"])
def test_malformed_eos_at_length_limit_does_not_continue(torch, malformed):
    agent = make_agent(torch, [malformed], [[3, 1]])

    trace = agent.rollout({"query": "Find shoes"}, max_new_tokens=2)

    assert agent.model.inputs == [([0, 2], 2)]
    assert agent.client.queries == []
    assert [action["tool"] for action in trace["actions"]] == ["invalid_tool_call"]
    event = trace["generation_events"][0]
    assert event["finish_reason"] == "eos"
    assert event["attempts"][0]["raw_content"] == malformed + "<|im_end|>"


def test_second_length_stop_rejects_entire_incomplete_turn(torch):
    partial = '<tool_call>{"name":"find_product",'
    agent = make_agent(torch, [SEARCH, partial, '"arguments":', '{"q":"boots"}'], [[3, 4], [5, 6]])

    trace = agent.rollout({"query": "Find shoes"}, max_new_tokens=2)

    assert agent.model.inputs == [([0, 2], 2), ([0, 2, 3, 4], 2)]
    assert agent.client.queries == []
    assert [action["tool"] for action in trace["actions"]] == ["invalid_tool_call"]
    assert trace["step_count"] == 0
    assert trace["reward_detail"]["reward_valid"]
    event = trace["generation_events"][0]
    assert event["finish_reason"] == "length"
    assert event["generated_tokens"] == 4
    assert event["continued"] is True


@pytest.mark.parametrize(
    ("pieces", "stops"),
    [
        ([SEARCH, SECOND_SEARCH[:-5], SECOND_SEARCH[-5:]], [False, False, True]),
        ([TERMINATE[:-5], TERMINATE[-5:]], [False, True]),
        ([SEARCH, TERMINATE], [False, False]),
        (["<tool_call>{", SEARCH, SECOND_SEARCH], [False, False, False]),
    ],
)
def test_tool_call_boundary_stops_only_for_complete_allowed_batches(torch, pieces, stops):
    from shopgraph.agent.actions import ToolCallBoundary

    tokenizer = ScriptedTokenizer(torch, pieces)
    boundary = ToolCallBoundary(tokenizer, len(tokenizer.prompt), max_calls=2)
    sequence = list(tokenizer.prompt)
    for token, expected in enumerate(stops, start=3):
        sequence.append(token)
        assert bool(boundary(torch.tensor([sequence]), None)) is expected
        assert boundary.stopped is expected


def test_resume_rejects_bounded_trace_copied_without_its_metadata(tmp_path):
    output = tmp_path / "traces.jsonl"
    trace = {"task_id": "existing", "generation_config": {"policy": "bounded-v1"}}
    output.write_text(json.dumps(trace) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="configuration|generation_config"):
        prepare_rollout_output(output, {"generation": {"policy": "legacy"}}, resume=True)
