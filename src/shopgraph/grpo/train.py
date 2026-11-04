from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .core import clipped_grpo_loss, token_log_probs


@dataclass
class GRPOExample:
    input_ids: list[int]
    action_mask: list[int]
    advantage: float
    old_log_probs: object | None = None
    reference_log_probs: object | None = None


def _ids(rendered):
    return rendered.get("input_ids", rendered) if hasattr(rendered, "get") else rendered


def load_examples(tokenizer, path: Path, max_length: int) -> list[GRPOExample]:
    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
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
                if full[: len(prefix)] != prefix:
                    raise ValueError("chat template did not preserve the assistant prefix")
                if len(full) <= max_length and len(full) > len(prefix):
                    examples.append(
                        GRPOExample(
                            input_ids=full,
                            action_mask=[0] * len(prefix) + [1] * (len(full) - len(prefix)),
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
            values.append(token_log_probs(model(input_ids=ids).logits, ids)[0].cpu())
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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GRPO training")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(tokenizer, args.data, args.max_length)
    device = torch.device("cuda")

    def base_model():
        return AutoModelForCausalLM.from_pretrained(
            args.model_path, local_files_only=True, dtype=torch.float16
        ).to(device)

    policy = PeftModel.from_pretrained(base_model(), args.adapter_path, is_trainable=True)
    reference = PeftModel.from_pretrained(base_model(), args.adapter_path).eval()
    old_values = _precompute(policy, examples, device)
    reference_values = _precompute(reference, examples, device)
    for example, old, ref in zip(examples, old_values, reference_values, strict=True):
        example.old_log_probs, example.reference_log_probs = old, ref
    del reference
    torch.cuda.empty_cache()

    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: _collate(batch, tokenizer.pad_token_id),
    )
    optimizer = AdamW((parameter for parameter in policy.parameters() if parameter.requires_grad), lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"
    policy.train()
    step = 0
    for _ in range(args.epochs):
        for batch in loader:
            batch = {name: value.to(device) for name, value in batch.items()}
            current = token_log_probs(
                policy(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                ).logits,
                batch["input_ids"],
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
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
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
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
