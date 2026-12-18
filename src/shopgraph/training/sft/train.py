"""Minimal action-only LoRA SFT for Qwen tool-use trajectories."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from shopgraph.agent.intent import infer_intent
from shopgraph.agent.prompts import system_prompt_for


@dataclass
class Example:
    input_ids: list[int]
    labels: list[int]


def _ids(rendered) -> list[int]:
    if hasattr(rendered, "get"):
        return rendered.get("input_ids", rendered)
    return rendered


def training_messages(record: dict) -> list[dict]:
    """Match the system prompt used by local rollout during SFT.

    Teacher trajectories store only user/assistant/tool messages.  Training them
    without the runtime system prompt creates a material train/inference context
    mismatch for a tool-use agent, so add the deterministic prompt here.
    """

    messages = []
    for message in record["messages"]:
        normalized = dict(message)
        # Rollout serializes an assistant tool call with ``content=None``.
        # Teacher traces include lengthy natural-language rationales before the
        # same call; preserving them trains the model to spend its generation
        # budget narrating instead of emitting the next tool call.
        if normalized.get("role") == "assistant" and normalized.get("tool_calls"):
            normalized["content"] = None
        messages.append(normalized)
    if messages and messages[0].get("role") == "system":
        return messages
    query = next(
        (str(message.get("content", "")) for message in messages if message.get("role") == "user"),
        "",
    )
    metadata = record.get("metadata") or {}
    task_type = str(record.get("task_type") or metadata.get("task_type") or "product")
    return [
        {"role": "system", "content": system_prompt_for(infer_intent(query, task_type))},
        *messages,
    ]


def load_examples(
    tokenizer, path: Path, max_length: int, recommend_repeat: int = 1
) -> list[Example]:
    """Create one example per assistant action and mask all context tokens."""

    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            messages, tools = training_messages(record), record["tools"]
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
                    example = Example(full, [-100] * boundary + full[boundary:])
                    repeat = 1
                    if message.get("tool_calls"):
                        names = []
                        for call in message["tool_calls"]:
                            function = call.get("function", call)
                            if isinstance(function, dict):
                                names.append(function.get("name"))
                        if "recommend_product" in names:
                            repeat = max(1, recommend_repeat)
                    examples.extend([example] * repeat)
    if not examples:
        raise ValueError("no assistant actions fit max_length; increase --max-length")
    return examples


def collate(examples: list[Example], pad_token_id: int):
    import torch

    width = max(len(example.input_ids) for example in examples)
    return {
        "input_ids": torch.tensor(
            [
                example.input_ids + [pad_token_id] * (width - len(example.input_ids))
                for example in examples
            ]
        ),
        "labels": torch.tensor(
            [example.labels + [-100] * (width - len(example.labels)) for example in examples]
        ),
        "attention_mask": torch.tensor(
            [
                [1] * len(example.input_ids) + [0] * (width - len(example.input_ids))
                for example in examples
            ]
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
    parser.add_argument(
        "--init-adapter",
        type=Path,
        help="Continue SFT from an existing LoRA adapter (used between curriculum stages).",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="0 means every epoch")
    parser.add_argument(
        "--recommend-repeat",
        type=int,
        default=1,
        help="Repeat final recommend actions in the SFT stream to upweight selection decisions.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save a resumable LoRA checkpoint after this many optimizer steps; 0 disables it.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        help="Resume from a checkpoint directory created by this command.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("SFT dry-run requires transformers") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(tokenizer, args.data, args.max_length, args.recommend_repeat)
    lengths = [len(example.input_ids) for example in examples]
    print(
        json.dumps(
            {"examples": len(examples), "min_tokens": min(lengths), "max_tokens": max(lengths)}
        )
    )
    if args.dry_run:
        return
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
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
    if args.init_adapter and args.resume_from_checkpoint:
        raise ValueError("--init-adapter and --resume-from-checkpoint cannot be used together")
    adapter_path = args.resume_from_checkpoint or args.init_adapter
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    resume_state: dict[str, int] = {}
    if args.resume_from_checkpoint:
        state_path = args.resume_from_checkpoint / "training_state.json"
        if not state_path.exists():
            raise FileNotFoundError(f"missing checkpoint state: {state_path}")
        resume_state = json.loads(state_path.read_text(encoding="utf-8"))
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    step = int(resume_state.get("step", 0))
    start_epoch = int(resume_state.get("next_epoch", 0))
    start_batch = int(resume_state.get("next_batch", 0))
    losses = []
    pending, pending_loss = 0, 0.0
    optimizer.zero_grad()

    def save_checkpoint(next_epoch: int, next_batch: int) -> None:
        checkpoint_dir = args.output_dir / f"checkpoint-{step:05d}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        (checkpoint_dir / "training_state.json").write_text(
            json.dumps({"step": step, "next_epoch": next_epoch, "next_batch": next_batch}),
            encoding="utf-8",
        )
        print(json.dumps({"checkpoint": str(checkpoint_dir), "step": step}))

    for epoch in range(start_epoch, args.epochs):
        generator = torch.Generator().manual_seed(20261109 + epoch)
        loader = DataLoader(
            examples,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
        )
        for batch_index, batch in enumerate(loader):
            if epoch == start_epoch and batch_index < start_batch:
                continue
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
                if args.checkpoint_every and step % args.checkpoint_every == 0:
                    save_checkpoint(epoch, batch_index + 1)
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
                "init_adapter": str(args.init_adapter) if args.init_adapter else None,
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
