from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from shopgraph.training.grpo.core import clipped_grpo_loss, token_log_probs


@dataclass
class GRPOExample:
    input_ids: list[int]
    action_mask: list[int]
    advantage: float
    old_log_probs: object | None = None
    reference_log_probs: object | None = None
    repetition_penalty: float = 1.0


def _ids(rendered):
    return rendered.get("input_ids", rendered) if hasattr(rendered, "get") else rendered


def load_examples(
    tokenizer, path: Path, max_length: int, *, default_repetition_penalty=None
) -> list[GRPOExample]:
    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            events = row.get("generation_events", [])
            if events:
                for event in events:
                    prefix = event.get("prompt_token_ids")
                    sampled = event.get("generated_token_ids")
                    if not prefix or not sampled:
                        raise ValueError(
                            "rollout lacks exact sampled token IDs; recollect before training"
                        )
                    if event.get("sampling", {}).get("temperature") != 1.0:
                        raise ValueError(
                            "exact GRPO currently requires temperature=1, top_p=1, top_k=0"
                        )
                    if event["sampling"].get("top_p") != 1.0 or event["sampling"].get("top_k") != 0:
                        raise ValueError(
                            "truncated sampling distribution is unsupported for exact GRPO"
                        )
                    penalty = event["sampling"].get(
                        "repetition_penalty", default_repetition_penalty
                    )
                    if penalty is None:
                        raise ValueError(
                            "sampling repetition penalty missing; specify verified model default"
                        )
                    full = prefix + sampled
                    if len(full) > max_length:
                        raise ValueError(
                            "sampled action exceeds max_length; increase context, never silently drop it"
                        )
                    examples.append(
                        GRPOExample(
                            input_ids=full,
                            action_mask=[0] * len(prefix) + [1] * len(sampled),
                            advantage=float(row["advantage"]),
                            repetition_penalty=float(penalty),
                        )
                    )
                continue
            for index, message in enumerate(row["messages"]):
                if message["role"] != "assistant":
                    continue
                prefix = _ids(
                    tokenizer.apply_chat_template(
                        row["messages"][:index],
                        tools=row["tools"],
                        tokenize=True,
                        add_generation_prompt=True,
                    )
                )
                full = _ids(
                    tokenizer.apply_chat_template(
                        row["messages"][: index + 1],
                        tools=row["tools"],
                        tokenize=True,
                        add_generation_prompt=False,
                    )
                )
                boundary = next(
                    (i for i, (a, b) in enumerate(zip(prefix, full)) if a != b),
                    min(len(prefix), len(full)),
                )
                if boundary < len(prefix) - 1:
                    raise ValueError("chat template did not preserve the assistant prefix")
                if len(full) <= max_length and len(full) > boundary:
                    examples.append(
                        GRPOExample(
                            input_ids=full,
                            action_mask=[0] * boundary + [1] * (len(full) - boundary),
                            advantage=float(row["advantage"]),
                        )
                    )
    if not examples:
        raise ValueError("no reward-varying assistant actions fit max_length")
    return examples


def _precompute(model, examples, device):
    import torch

    model.eval()
    values = []
    with torch.no_grad():
        for example in examples:
            ids = torch.tensor([example.input_ids], device=device)
            values.append(
                token_log_probs(
                    model(input_ids=ids).logits, ids, repetition_penalty=example.repetition_penalty
                )[0].cpu()
            )
    return values


def _collate(examples, pad_token_id):
    import torch

    width = max(len(example.input_ids) for example in examples)
    token_width = width - 1

    def pad(values, size, value):
        return list(values) + [value] * (size - len(values))

    return {
        "input_ids": torch.tensor(
            [pad(example.input_ids, width, pad_token_id) for example in examples]
        ),
        "attention_mask": torch.tensor(
            [pad([1] * len(example.input_ids), width, 0) for example in examples]
        ),
        "action_mask": torch.tensor(
            [pad(example.action_mask[1:], token_width, 0) for example in examples]
        ),
        "advantages": torch.tensor([example.advantage for example in examples]),
        "repetition_penalties": torch.tensor([example.repetition_penalty for example in examples]),
        "old_log_probs": torch.stack(
            [
                torch.nn.functional.pad(
                    example.old_log_probs, (0, token_width - len(example.old_log_probs))
                )
                for example in examples
            ]
        ),
        "reference_log_probs": torch.stack(
            [
                torch.nn.functional.pad(
                    example.reference_log_probs,
                    (0, token_width - len(example.reference_log_probs)),
                )
                for example in examples
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-node Action-only GRPO for ShopGraph")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--reference-adapter-path", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="load policy/reference bases with bitsandbytes NF4 (QLoRA fallback for 24GB GPUs)",
    )
    args = parser.parse_args()

    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GRPO training")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    generation_path = args.model_path / "generation_config.json"
    generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
    default_penalty = float(generation.get("repetition_penalty", 1.0))
    examples = load_examples(
        tokenizer, args.data, args.max_length, default_repetition_penalty=default_penalty
    )
    device = torch.device("cuda")

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    quantization_config = None
    if args.load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("--load-in-4bit requires transformers bitsandbytes support") from exc
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    def base_model():
        kwargs = {
            "local_files_only": True,
            "dtype": dtype,
        }
        if quantization_config is not None:
            kwargs.update({"quantization_config": quantization_config, "device_map": {"": 0}})
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
        return model if quantization_config is not None else model.to(device)

    policy_base = base_model()
    if quantization_config is not None:
        policy_base = prepare_model_for_kbit_training(policy_base)
    policy = PeftModel.from_pretrained(policy_base, args.adapter_path, is_trainable=True)
    policy.config.use_cache = False
    old_values = _precompute(policy, examples, device)
    same_reference = (
        args.reference_adapter_path or args.adapter_path
    ).resolve() == args.adapter_path.resolve()
    if same_reference:
        reference_values = old_values
    else:
        reference = PeftModel.from_pretrained(
            base_model(), args.reference_adapter_path or args.adapter_path
        ).eval()
        reference.config.use_cache = False
        reference_values = _precompute(reference, examples, device)
        del reference
    for example, old, ref in zip(examples, old_values, reference_values, strict=True):
        example.old_log_probs, example.reference_log_probs = old, ref
    torch.cuda.empty_cache()

    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: _collate(batch, tokenizer.pad_token_id),
    )
    optimizer = AdamW(
        (parameter for parameter in policy.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"
    policy.config.use_cache = False
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Keep checkpointing active, but remove dropout to match the sampled old policy.
    policy.train()
    for module in policy.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    step = 0
    for _ in range(args.epochs):
        for batch in loader:
            if args.deadline and time.time() >= args.deadline:
                break
            batch = {name: value.to(device) for name, value in batch.items()}
            current = token_log_probs(
                policy(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits,
                batch["input_ids"],
                repetition_penalty=batch["repetition_penalties"],
            )
            loss, diagnostics = clipped_grpo_loss(
                current_log_probs=current,
                old_log_probs=batch["old_log_probs"],
                reference_log_probs=batch["reference_log_probs"],
                action_mask=batch["action_mask"],
                advantages=batch["advantages"],
                clip_ratio=args.clip_ratio,
                beta=args.beta,
            )
            optimizer.zero_grad()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite GRPO loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            record = {"step": step, "loss": float(loss.detach()), **diagnostics}
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record))
            if args.save_every and step % args.save_every == 0:
                policy.save_pretrained(args.output_dir / f"checkpoint-{step}")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break
        if args.deadline and time.time() >= args.deadline:
            break
    policy.save_pretrained(args.output_dir / "final")
    tokenizer.save_pretrained(args.output_dir / "final")
    (args.output_dir / "training.json").write_text(
        json.dumps(
            {
                "model_path": str(args.model_path),
                "adapter_path": str(args.adapter_path),
                "data": str(args.data),
                "examples": len(examples),
                "steps": step,
                "reference_adapter_path": str(args.reference_adapter_path or args.adapter_path),
                "deadline_reached": bool(args.deadline and time.time() >= args.deadline),
                "behavior_repetition_penalties": sorted(
                    {example.repetition_penalty for example in examples}
                ),
                "reference_cache_reused": same_reference,
                "model_generation_config_sha256": hashlib.sha256(
                    generation_path.read_bytes()
                ).hexdigest()
                if generation_path.exists()
                else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
