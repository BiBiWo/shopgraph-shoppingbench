import json

import pytest

from shopgraph.experiments.correction_train import action_score, groups, weighted_backward


def test_default_arguments_are_not_a_divergence():
    from shopgraph.experiments.correction_data import divergence

    def action(name, **kw):
        return "<tool_call>" + json.dumps({"name": name, "arguments": kw}) + "</tool_call>"

    first = action("find_product", q="shirt")
    same = action("find_product", page=1, q="shirt", sort="default", shop_id=None)
    new = action("view_product_information", product_ids="B")
    bad = action("view_product_information", product_ids="A")
    assert divergence([first, new], [[same, bad], [bad]]) == (1, [1, 0])
    with pytest.raises(ValueError):
        divergence([first], [[same]])


def test_every_turn_once():
    batches = groups(list(range(329)), 8, 42)
    assert len(batches) == 42
    assert {len(b) for b in batches} == {7, 8}
    assert sorted(x for b in batches for x in b) == list(range(329))


def test_weighted_suffix_and_reference_on_tiny_qwen(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(1)
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        use_cache=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    base = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)
    model = get_peft_model(
        base, LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    )
    model.save_pretrained(tmp_path)
    model = PeftModel.from_pretrained(model.unload(), tmp_path, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    a = {"prompt_ids": [1, 2, 3, 4], "action_ids": [5, 6], "weight": 2.0}
    b = {"prompt_ids": [3, 4], "action_ids": [7], "weight": 1.0}

    def ce(row):
        p, y = row["prompt_ids"], row["action_ids"]
        ids = torch.tensor([p + y])
        return model(input_ids=ids, labels=torch.tensor([[-100] * len(p) + y])).loss

    loss = (2 * ce(a) + ce(b)) / 3
    loss.backward()
    grad = [p.grad.clone() for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    result = weighted_backward(model, [a, b], "sft", 0.1)
    assert result == pytest.approx(float(loss.detach()), abs=1e-5)
    actual = [p.grad for p in model.parameters() if p.requires_grad]
    assert sum(g.abs().sum().item() for g in actual) > 0
    for g, h in zip(actual, grad, strict=True):
        torch.testing.assert_close(g, h, rtol=0.03, atol=2e-4)
    model.zero_grad(set_to_none=True)
    pair = {"prompt_ids": [1, 2], "chosen_ids": [3], "rejected_ids": [4]}
    with torch.no_grad():
        pair["reference_margin"] = float(
            action_score(model, [1, 2], [3]) - action_score(model, [1, 2], [4])
        )
    assert weighted_backward(model, [pair], "dpo", 0.1) == pytest.approx(0.693147, abs=1e-5)
    assert sum(p.grad.abs().sum().item() for p in model.parameters() if p.requires_grad) > 0


def test_rehearsal_rejects_turns_over_harness_limit():
    from shopgraph.experiments.correction_data import compatible_history

    def turn(*names):
        return {"role": "assistant", "tool_calls": [{"function": {"name": name}} for name in names]}

    assert compatible_history([turn("find_product", "find_product"), turn("recommend_product")])
    assert not compatible_history([turn("find_product", "find_product", "find_product")])
    assert not compatible_history([turn("recommend_product", "find_product")])


def test_checkpoint_and_dpo_chain_on_cpu(tmp_path, monkeypatch):
    """Exercise persistence on synthetic tokens without opening any project weights."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from shopgraph.experiments import correction_train as runner

    config = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        use_cache=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(7)
    base = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)
    bare = tmp_path / "base"
    base.save_pretrained(bare)
    old = tmp_path / "old"
    get_peft_model(
        base, LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    ).save_pretrained(old)
    monkeypatch.setattr(
        runner,
        "validate_data",
        lambda args: [
            {
                "prompt_ids": [1, i],
                "action_ids": [4, 5],
                "weight": 1,
                "chosen_ids": [5],
                "rejected_ids": [4],
            }
            for i in (2, 3, 4)
        ],
    )
    args = SimpleNamespace(
        mode="sft",
        model_path=bare,
        adapter_path=old,
        adapter_sha256=None,
        data=bare / "config.json",
        manifest=bare / "config.json",
        beta=0.1,
        seed=42,
        accumulate=2,
        max_length=128,
        learning_rate=1e-4,
        output_dir=tmp_path / "sft",
        resume=False,
        checkpoint_every=1,
        dry_run=False,
    )
    runner.train(args, device="cpu")
    first = args.output_dir
    assert json.loads((first / "training.json").read_text())["steps"] == 2
    args.output_dir = tmp_path / "resumed"
    args.output_dir.mkdir()
    (args.output_dir / "checkpoint-0001").symlink_to(first / "checkpoint-0001")
    args.resume = True
    runner.train(args, device="cpu")
    assert runner.verify_adapter(first / "final") == runner.verify_adapter(
        args.output_dir / "final"
    )
    args.mode = "dpo"
    args.resume = False
    args.adapter_path = first / "final"
    args.output_dir = tmp_path / "dpo"
    runner.train(args, device="cpu")
    assert runner.verify_adapter(first / "final") != runner.verify_adapter(
        args.output_dir / "final"
    )
