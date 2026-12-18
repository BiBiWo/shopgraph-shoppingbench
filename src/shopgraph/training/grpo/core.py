from __future__ import annotations

from collections import defaultdict
from statistics import fmean, pstdev


def group_advantages(rollouts: list[dict], *, epsilon: float = 1e-6) -> tuple[list[dict], dict]:
    """Normalize valid rewards per task and discard groups with no learning signal."""

    groups = defaultdict(list)
    invalid = 0
    for rollout in rollouts:
        detail = rollout.get("reward_detail") or {}
        if detail.get("reward_valid") is not True:
            invalid += 1
            continue
        groups[str(rollout["task_id"])].append(rollout)

    selected, zero_variance, undersized = [], 0, 0
    group_stds = []
    for group in groups.values():
        if len(group) < 2:
            undersized += 1
            continue
        rewards = [float(item["reward_detail"]["reward"]) for item in group]
        mean, std = fmean(rewards), pstdev(rewards)
        group_stds.append(std)
        if std <= epsilon:
            zero_variance += 1
            continue
        for rollout, reward in zip(group, rewards, strict=True):
            selected.append({**rollout, "advantage": (reward - mean) / (std + epsilon)})
    diagnostics = {
        "input_rollouts": len(rollouts),
        "invalid_rollouts": invalid,
        "groups": len(groups),
        "selected_groups": len({item["task_id"] for item in selected}),
        "selected_rollouts": len(selected),
        "zero_variance_groups": zero_variance,
        "undersized_groups": undersized,
        "mean_group_reward_std": fmean(group_stds) if group_stds else 0.0,
    }
    return selected, diagnostics


def token_log_probs(logits, input_ids, *, repetition_penalty=1.0):
    """Return next-token log probabilities aligned to input_ids[:, 1:]."""

    import torch

    penalty = torch.as_tensor(
        repetition_penalty, device=logits.device, dtype=torch.float32
    ).reshape(-1, 1, 1)
    if (
        penalty.shape[0] not in {1, logits.shape[0]}
        or not torch.isfinite(penalty).all()
        or (penalty <= 0).any()
    ):
        raise ValueError("repetition penalty must be finite and positive, one per sequence")
    penalized = bool((penalty != 1).any())
    first_seen = None
    if penalized:
        first_seen = torch.full(
            (input_ids.shape[0], logits.shape[-1]),
            input_ids.shape[1],
            dtype=torch.long,
            device=input_ids.device,
        )
        positions = torch.arange(input_ids.shape[1] - 1, device=input_ids.device)
        first_seen.scatter_reduce_(
            1,
            input_ids[:, :-1],
            positions.expand(input_ids.shape[0], -1),
            reduce="amin",
            include_self=True,
        )
    # Vocabulary-sized FP32 copies for every context token otherwise dominate memory.
    pieces = []

    def selected_log_probs(block, targets, positions):
        block = block.float()
        if penalized:
            repeated = torch.where(block < 0, block * penalty, block / penalty)
            block = torch.where(first_seen[:, None, :] <= positions[None, :, None], repeated, block)
        return block.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(block, dim=-1)

    for start in range(0, logits.shape[1] - 1, 128):
        stop = min(start + 128, logits.shape[1] - 1)
        block = logits[:, start:stop]
        targets = input_ids[:, start + 1 : stop + 1]
        positions = torch.arange(start, stop, device=input_ids.device)
        if torch.is_grad_enabled() and block.requires_grad:
            from torch.utils.checkpoint import checkpoint

            pieces.append(
                checkpoint(selected_log_probs, block, targets, positions, use_reentrant=False)
            )
        else:
            pieces.append(selected_log_probs(block, targets, positions))
    return torch.cat(pieces, dim=1)


def clipped_grpo_loss(
    *,
    current_log_probs,
    old_log_probs,
    reference_log_probs,
    action_mask,
    advantages,
    clip_ratio: float = 0.2,
    beta: float = 0.01,
):
    """Token-level clipped policy loss with a non-negative reference KL estimator."""

    import torch

    if action_mask.sum() == 0:
        raise ValueError("action_mask contains no trainable tokens")
    log_ratio = current_log_probs - old_log_probs
    ratio = log_ratio.exp()
    advantage = advantages[:, None]
    objective = torch.minimum(
        ratio * advantage,
        ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage,
    )
    ref_delta = reference_log_probs - current_log_probs
    kl = ref_delta.exp() - ref_delta - 1
    mask = action_mask.to(objective.dtype)
    denominator = mask.sum()
    policy_loss = -(objective * mask).sum() / denominator
    mean_kl = (kl * mask).sum() / denominator
    loss = policy_loss + beta * mean_kl
    clipped = ((ratio < 1 - clip_ratio) | (ratio > 1 + clip_ratio)).to(mask.dtype)
    diagnostics = {
        "policy_loss": float(policy_loss.detach()),
        "reference_kl": float(mean_kl.detach()),
        "clip_fraction": float((clipped * mask).sum().detach() / denominator),
        "action_tokens": int(denominator.detach()),
    }
    return loss, diagnostics
