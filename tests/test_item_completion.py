import pytest

from behavior_humanoid.rollout.policy_eval_sync import build_metrics, item_completion


@pytest.mark.parametrize("stages, milestones", [
    (4, (4,)), (8, (4, 8)), (12, (4, 8, 12)),
])
def test_desktop_counts_only_discarded_items(stages, milestones):
    for count, stage in enumerate(milestones, start=1):
        before = item_completion("clean_up_desktop", stages, stage - 1)
        after = item_completion("clean_up_desktop", stages, stage)
        assert before["completed_items"] == count - 1
        assert after["completed_items"] == count
        assert after["required_items"] == len(milestones)


def test_desktop_summary_uses_each_trials_layout():
    trials = [
        dict(total_stages=8, max_stage=7, success=False, termination_reason="max_ticks"),
        dict(total_stages=12, max_stage=12, success=True, termination_reason="success"),
    ]
    metrics = build_metrics(trials, task_name="clean_up_desktop", total_stages=12, config={})
    summary = metrics["aggregate"]
    assert summary["completed_items"] == 4
    assert summary["required_items"] == 5
    assert summary["item_completion_rate"] == 0.8


def test_unknown_desktop_layout_has_no_item_counts():
    counts = item_completion("clean_up_desktop", total_stages=5, max_stage=4)
    assert counts["completed_items"] is None
    assert counts["required_items"] is None
