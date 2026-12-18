"""Bounded BF16 adapter updates for verified teacher actions and local preferences."""

import argparse
import json
import random
import time
from pathlib import Path

from shopgraph.training.grpo.core import token_log_probs


def action_ids(tokenizer, prompt, text, tools):
    prefix = tokenizer.apply_chat_template(
        prompt,
        tools=tools,
        tokenize=True,
        add_generation_prompt=True,
    )
    return list(prefix), tokenizer.encode(text, add_special_tokens=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["sft", "dpo"], required=True)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--deadline", type=float, help="Unix time for the legacy bounded run")
    parser.add_argument("--manifest", type=Path, help="Run one epoch on verified corrective data")
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        if args.deadline is not None:
            parser.error("correction epochs do not accept the legacy deadline")
        from shopgraph.experiments.correction_train import train

        return train(args)
    if args.deadline is None or args.dry_run or args.resume or args.adapter_sha256:
        parser.error("legacy mode requires --deadline; correction options require --manifest")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    data = [json.loads(line) for line in args.data.open() if line.strip()]
    if not data:
        raise ValueError("no verified auxiliary examples")
    for row in data:
        for name in ("chosen_ids", "rejected_ids") if args.mode == "dpo" else ("action_ids",):
            if not row.get("prompt_ids") or not row.get(name):
                raise ValueError("empty prompt/action")
            if len(row["prompt_ids"]) + len(row[name]) > args.max_length:
                raise ValueError("auxiliary context exceeds capacity")
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter_path, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()
    behavior_penalty = float(getattr(model.generation_config, "repetition_penalty", 1.0))

    def log_probability(row, name):
        prefix = row["prompt_ids"]
        ids = torch.tensor([prefix + row[name]], device="cuda")
        values = token_log_probs(
            model(input_ids=ids).logits,
            ids,
            repetition_penalty=behavior_penalty if args.mode == "dpo" else 1.0,
        )
        return values[0, len(prefix) - 1 :].sum()

    if args.mode == "dpo":
        with torch.no_grad():
            for row in data:
                row["reference_margin"] = float(
                    log_probability(row, "chosen_ids") - log_probability(row, "rejected_ids")
                )
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
    )
    random.Random(42).shuffle(data)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics = []
    for row in data:
        if time.time() >= args.deadline:
            break
        optimizer.zero_grad()
        if args.mode == "dpo":
            margin = log_probability(row, "chosen_ids") - log_probability(row, "rejected_ids")
            loss = -torch.nn.functional.logsigmoid(args.beta * (margin - row["reference_margin"]))
        else:
            loss = -log_probability(row, "action_ids") / len(row["action_ids"])
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite auxiliary loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = {
            "step": len(metrics) + 1,
            "mode": args.mode,
            "loss": float(loss.detach()),
            "grad_norm": float(norm),
            "task_id": row["task_id"],
        }
        metrics.append(record)
        with (args.output_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    model.save_pretrained(args.output_dir / "final")
    (args.output_dir / "training.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "steps": len(metrics),
                "available_examples": len(data),
                "adapter_path": str(args.adapter_path),
                "learning_rate": args.learning_rate,
                "beta": args.beta,
                "deadline_reached": time.time() >= args.deadline,
                "repetition_penalty": behavior_penalty if args.mode == "dpo" else 1.0,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
