import math

import pytest

from shopgraph.training.grpo.core import clipped_grpo_loss, group_advantages


def _rollout(task_id, reward, valid=True):
    return {
        "task_id": task_id,
        "reward_detail": {"reward": reward, "reward_valid": valid},
    }


def test_group_advantages_filters_invalid_and_zero_variance_groups():
    selected, diagnostics = group_advantages(
        [
            _rollout("useful", 0),
            _rollout("useful", 1),
            _rollout("flat", 1),
            _rollout("flat", 1),
            _rollout("invalid", 0, False),
        ]
    )
    assert len(selected) == 2
    assert math.isclose(sum(item["advantage"] for item in selected), 0, abs_tol=1e-6)
    assert diagnostics["zero_variance_groups"] == 1
    assert diagnostics["invalid_rollouts"] == 1


def test_clipped_loss_uses_only_action_tokens():
    torch = pytest.importorskip("torch")
    current = torch.tensor([[0.0, 0.3]], requires_grad=True)
    old = torch.tensor([[0.0, 0.0]])
    reference = torch.tensor([[0.0, 0.0]])
    mask = torch.tensor([[0, 1]])
    loss, diagnostics = clipped_grpo_loss(
        current_log_probs=current,
        old_log_probs=old,
        reference_log_probs=reference,
        action_mask=mask,
        advantages=torch.tensor([1.0]),
    )
    loss.backward()
    assert current.grad[0, 0] == 0
    assert current.grad[0, 1] != 0
    assert diagnostics["action_tokens"] == 1
    assert diagnostics["clip_fraction"] == 1.0
