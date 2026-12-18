import pytest

from shopgraph.training.replay.failure_pool import FailurePool


def traces(tid, valid=True, success=False):
    return [
        {
            "task_id": tid,
            "reward_detail": {
                "reward_valid": valid,
                "success": success,
                "reward": float(success),
                "reasons": [] if success else ["constraints_not_met"],
            },
        }
        for _ in range(4)
    ]


def test_pool_early_trigger_replay_resolution_and_no_test_leak(tmp_path):
    pool = FailurePool(tmp_path / "pool.json", {"train", "invalid"})
    pool.update(traces("train") + traces("invalid", valid=False), "policy1", "batch1")
    assert pool.select() == ["train"]
    assert pool.teacher_candidates() == ["train"]
    pool.mark("train", "teacher")
    assert pool.teacher_candidates() == []
    pool.update(traces("train", success=True), "policy2", "batch2")
    assert pool.select() == []
    assert FailurePool(pool.path, {"train", "invalid"}).state == pool.state
    with pytest.raises(ValueError, match="already recorded"):
        pool.update([], "policy2", "batch2")
    with pytest.raises(ValueError, match="non-training"):
        pool.update(traces("test"), "policy2", "batch3")


def test_three_valid_failures_trigger_replay_but_infrastructure_cannot_tip_the_balance(tmp_path):
    pool = FailurePool(tmp_path / "pool.json", {"a", "b"})
    one_success = traces("a")[:3] + traces("a", success=True)[:1]
    incomplete = traces("b")[:2] + traces("b", valid=False)[:2]
    pool.update(one_success + incomplete, "policy1", "batch1")
    assert pool.select() == ["a"]
    assert pool.select(exclude=["a"]) == []
    assert pool.state["tasks"]["b"]["invalid"] == 2
