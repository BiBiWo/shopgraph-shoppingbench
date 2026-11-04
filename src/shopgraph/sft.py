"""Minimal action-only LoRA SFT for Qwen tool-use trajectories."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]


def _ids(rendered) -> list[int]:
    if hasattr(rendered, "get"):
        return rendered.get("input_ids", rendered)
    return rendered


def load_examples(tokenizer, path: Path, max_length: int) -> list[Example]:
    """Create one example per assistant action and mask all context tokens."""

    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            messages, tools = record["messages"], record["tools"]
            for index, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue
                prefix = _ids(
                    tokenizer.apply_chat_template(
                        messages[:index], tools=tools, tokenize=True, add_generation_prompt=True
                    )
                )
                full = _ids(
                    tokenizer.apply_chat_template(
                        messages[: index + 1],
                        tools=tools,
                        tokenize=True,
                        add_generation_prompt=False,
                    )
                )
                boundary = next(
                    (i for i, (left, right) in enumerate(zip(prefix, full)) if left != right),
                    min(len(prefix), len(full)),
                )
                # Qwen can merge the final prompt newline with the assistant's first token.
                if boundary < len(prefix) - 1:
                    raise ValueError("chat template did not preserve the assistant prefix")
                if len(full) <= max_length and len(full) > boundary:
                    examples.append(Example(full, [-100] * boundary + full[boundary:]))
    if not examples:
        raise ValueError("no assistant actions fit max_length; increase --max-length")
    return examples


def collate(examples: list[Example], pad_token_id: int):
    import torch

    width = max(len(example.input_ids) for example in examples)
    return {
        "input_ids": torch.tensor(
            [example.input_ids + [pad_token_id] * (width - len(example.input_ids)) for example in examples]
        ),
        "labels": torch.tensor(
            [example.labels + [-100] * (width - len(example.labels)) for example in examples]
        ),
        "attention_mask": torch.tensor(
            [[1] * len(example.input_ids) + [0] * (width - len(example.input_ids)) for example in examples]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Action-only LoRA SFT for Qwen tool trajectories")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means every epoch")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("SFT dry-run requires transformers") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(tokenizer, args.data, args.max_length)
    lengths = [len(example.input_ids) for example in examples]
    print(json.dumps({"examples": len(examples), "min_tokens": min(lengths), "max_tokens": max(lengths)}))
    if args.dry_run:
        return
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from torch.optim import AdamW
        from torch.utils.data import DataLoader
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "LoRA training dependencies are missing; install the project with the sft extra"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LoRA training")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
            ],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    step, losses = 0, []
    pending, pending_loss = 0, 0.0
    optimizer.zero_grad()
    for _ in range(args.epochs):
        for batch in loader:
            batch = {name: value.to("cuda") for name, value in batch.items()}
            raw_loss = model(**batch).loss
            (raw_loss / args.gradient_accumulation).backward()
            pending += 1
            pending_loss += float(raw_loss.detach())
            if pending == args.gradient_accumulation:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                losses.append(pending_loss / pending)
                pending, pending_loss = 0, 0.0
                print(json.dumps({"step": step, "loss": losses[-1]}))
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
    if pending and (not args.max_steps or step < args.max_steps):
        scale = args.gradient_accumulation / pending
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        losses.append(pending_loss / pending)
        print(json.dumps({"step": step, "loss": losses[-1]}))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "training.json").write_text(
        json.dumps(
            {
                "model_path": str(args.model_path),
                "data": str(args.data),
                "examples": len(examples),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "gradient_accumulation": args.gradient_accumulation,
                "learning_rate": args.learning_rate,
                "max_length": args.max_length,
                "steps": step,
                "losses": losses,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
