"""Verified suffix-only SFT and optional single-turn DPO for Qwen LoRA adapters."""

import hashlib
import json
import math
import random
from collections import Counter

from shopgraph.training.grpo.core import token_log_probs


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def action_score(model, prompt, target):
    """Compute only assistant log probabilities, including the end of turn."""
    import torch

    ids = torch.tensor([prompt + target], device=next(model.parameters()).device)
    keep = len(target) + 1
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=keep).logits
    check(logits.shape[1] == keep, "model must support logits_to_keep")
    return token_log_probs(logits, ids[:, -keep:]).sum()


def groups(rows, size, seed):
    """Balance the last batches so that a single tail example cannot dominate an update."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    count = math.ceil(len(rows) / size)
    return [shuffled[i::count] for i in range(count)]


def weighted_backward(model, batch, mode, beta):
    import torch

    total = sum(row.get("weight", 1.0) for row in batch)
    loss_sum = 0.0
    for row in batch:

        def score(key, row=row):
            return action_score(model, row["prompt_ids"], row[key])

        if mode == "sft":
            loss = -score("action_ids") / len(row["action_ids"])
        else:
            margin = score("chosen_ids") - score("rejected_ids")
            loss = -torch.nn.functional.logsigmoid(beta * (margin - row["reference_margin"]))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite correction loss")
        scaled = loss * (row.get("weight", 1.0) / total)
        scaled.backward()
        loss_sum += float(scaled.detach())
    return loss_sum


def validate_data(args):
    from transformers import AutoConfig

    manifest = json.loads(args.manifest.read_text())
    sft = args.mode == "sft"
    expected = "weighted.jsonl" if sft else "single_dpo.jsonl"
    check(
        args.data.name == expected and digest(args.data) == manifest["sha256"][expected],
        "unexpected training file",
    )
    for name, sha in manifest["tokenizer"].items():
        check(digest(args.model_path / name) == sha, "tokenizer mismatch")
    config = AutoConfig.from_pretrained(args.model_path, local_files_only=True)
    check(
        config.model_type == "qwen2" and args.max_length <= config.max_position_embeddings,
        "model or context mismatch",
    )
    rows = [json.loads(line) for line in args.data.open() if line.strip()]
    check(len(rows) == manifest["examples" if sft else "preferences"] > 0, "incomplete examples")
    maximum = 0
    for row in rows:
        prefix = row["prompt_ids"]
        for key in ("action_ids",) if sft else ("chosen_ids", "rejected_ids"):
            ids = prefix + row[key]
            check(
                prefix and row[key] and 0 <= min(ids) <= max(ids) < config.vocab_size,
                "invalid tokens",
            )
            check(len(ids) <= args.max_length, "example too long")
            maximum = max(maximum, len(ids))
        if sft:
            w = row["weight"]
            check(
                math.isfinite(w)
                and w > 0
                and w == (manifest["weight"] if row["kind"] == "divergence" else 1.0),
                "wrong action weight",
            )
        else:
            check(row["chosen_ids"] != row["rejected_ids"], "identical DPO pair")
    if sft:
        check(Counter(x["kind"] for x in rows) == manifest["kinds"], "wrong sample mix")
        keys = Counter(x["key"] for x in rows if x["kind"] == "divergence")
        check(
            len(keys) == manifest["trajectories"] and set(keys.values()) == {1}, "duplicate weight"
        )
    print(
        json.dumps(
            {
                "validated": args.mode,
                "examples": len(rows),
                "max_tokens": maximum,
                "optimizer_steps": math.ceil(len(rows) / args.accumulate),
            }
        ),
        flush=True,
    )
    return rows


def verify_adapter(path, expected=None):
    import torch
    from safetensors import safe_open

    adapter = path / "adapter_model.safetensors"
    sha = digest(adapter)
    check(not expected or sha == expected, "adapter hash mismatch")
    with safe_open(adapter, framework="pt", device="cpu") as f:
        check(len(f.keys()) > 0, "empty adapter")
        for name in f.keys():  # noqa: SIM118 - safe_open exposes keys()
            check(torch.isfinite(f.get_tensor(name)).all().item(), "invalid LoRA weights")
    return sha


def train(args, *, device="cuda"):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    check(
        args.accumulate > 0 and args.learning_rate > 0 and args.beta > 0, "invalid hyperparameters"
    )
    rows = validate_data(args)
    initial = verify_adapter(args.adapter_path, args.adapter_sha256)
    out = args.output_dir
    batches = groups(rows, args.accumulate, args.seed)
    meta = {
        "mode": args.mode,
        "model_path": str(args.model_path),
        "adapter_path": str(args.adapter_path),
        "adapter_sha256": initial,
        "data_sha256": digest(args.data),
        "manifest_sha256": digest(args.manifest),
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "seed": args.seed,
        "accumulate": args.accumulate,
        "max_length": args.max_length,
        "examples": len(rows),
    }
    if args.dry_run:
        return
    if device == "cuda":
        check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    check(not (out / "final").exists(), "final already exists")
    state = None
    if args.resume:
        checkpoints = sorted(out.glob("checkpoint-[0-9]*"))
        check(checkpoints, "no checkpoint to resume")
        path = checkpoints[-1]
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
        check(state["meta"] == meta, "resume configuration changed")
        verify_adapter(path, state["sha256"])
    else:
        out.mkdir(parents=True, exist_ok=False)
        path = args.adapter_path
    torch.manual_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model = PeftModel.from_pretrained(base, path, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    check(
        params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad),
        "only the LoRA adapter should be trainable",
    )
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0)
    history = []
    if state:
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    margins = []
    if args.mode == "dpo":
        # Freeze reference scores at the initial SFT adapter, before any updates.
        if state:
            margins = state["margins"]
        else:
            model.eval()
            with torch.no_grad():
                for r in rows:
                    margins.append(
                        float(
                            action_score(model, r["prompt_ids"], r["chosen_ids"])
                            - action_score(model, r["prompt_ids"], r["rejected_ids"])
                        )
                    )
        for r, m in zip(rows, margins, strict=True):
            check(math.isfinite(m), "nonfinite DPO reference")
            r["reference_margin"] = m
    model.train()
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.eval()
    for i, batch in enumerate(batches, 1):
        if i <= len(history):
            continue
        optimizer.zero_grad(set_to_none=True)
        value = weighted_backward(model, batch, args.mode, args.beta)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = {
            "step": i,
            "count": len(batch),
            "loss": value,
            "grad_norm": float(norm),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if device == "cuda"
            else None,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if args.checkpoint_every and i % args.checkpoint_every == 0:
            tmp = out / f".tmp-{i:04d}-{len(list(out.glob('.tmp-*')))}"
            model.save_pretrained(tmp)
            torch.save(
                {
                    "meta": meta,
                    "history": history,
                    "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                    "margins": margins,
                    "sha256": verify_adapter(tmp),
                },
                tmp / "state.pt",
            )
            tmp.rename(out / f"checkpoint-{i:04d}")
    tmp = out / ".final"
    model.save_pretrained(tmp)
    final_sha = verify_adapter(tmp)
    check(final_sha != initial, "unchanged adapter")
    report = {**meta, "final_sha256": final_sha, "steps": len(history), "history": history}
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    tmp.rename(out / "final")
    print(json.dumps({"completed": args.mode, "final": str(out / "final"), "sha256": final_sha}))
