import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from behavior_humanoid.g1 import hand_command_indices, write_ctrl
from behavior_humanoid.rollout import policy_eval_sync as sync


def test_compiled_hand_order_checks_both_position_and_velocity():
    joints = np.arange(45)
    joints[22:29] = [33, 31, 32, 34, 35, 36, 37]
    joints[36:43] = [45, 46, 47, 50, 51, 48, 49]
    model = SimpleNamespace(actuator_trnid=joints[:, None],
                            jnt_dofadr=np.arange(52), jnt_qposadr=np.arange(52) + 1)
    order = hand_command_indices(model)
    np.testing.assert_array_equal(order["left_hand"], [2, 0, 1, 3, 4, 5, 6])
    np.testing.assert_array_equal(order["right_hand"], [0, 1, 2, 5, 6, 3, 4])
    model.jnt_qposadr[50] = 49
    with pytest.raises(ValueError, match="right_hand"):
        hand_command_indices(model)


def test_ctrl_preserves_hand_order_and_leaves_scene_actuators_untouched():
    ctrl = np.full(47, -1)
    write_ctrl(ctrl, np.arange(29), np.arange(30, 37), np.arange(40, 47), [50, 51])
    np.testing.assert_array_equal(ctrl, np.r_[0:22, 30:37, 22:29, 40:47, 50, 51, -1, -1])


@pytest.mark.parametrize("split", [False, True])
def test_control_cycle_scores_once_after_the_substeps(split):
    from behavior_humanoid.sim.env import BHDDLEnv
    from behavior_humanoid.sim.physics import PhysicsExecutor

    env = BHDDLEnv.__new__(BHDDLEnv)
    env.step_count, env._tick = 7, 0
    env._executor = PhysicsExecutor.__new__(PhysicsExecutor)
    env._executor.decimation = 20
    env._executor.substep = Mock()
    env._evaluator = SimpleNamespace(advance_surface_states=Mock())
    env.get_success_metrics = Mock(side_effect=lambda: {"step": env.step_count})
    env.is_episode_complete = lambda: env.step_count == 8
    left, right = np.arange(7), np.arange(7, 14)
    if split:
        for _ in range(17):
            env.substep(None, left, right, None)
        assert env.step_count == 7
        result = env.complete_cycle(applied_hands=(left, right))
    else:
        result = env.step(None, left, right, None)
    assert result == (True, {"step": 8})
    assert env.tick == (0 if split else 8)
    assert env._evaluator.advance_surface_states.call_count == (17 if split else 20)
    env.get_success_metrics.assert_called_once()
    for target, saved in ((left, env.last_left_hand_action), (right, env.last_right_hand_action)):
        np.testing.assert_array_equal(saved, target)
        assert saved.dtype == (np.float32 if split else np.float64)
        assert not np.shares_memory(target, saved)


def test_direct_trial_skips_sonic_and_scores_every_tick(tmp_path, monkeypatch):
    state = {name: np.zeros(n) for name, n in sync.STATE_LAYOUT}
    state["root_rot"][0] = 1
    env = SimpleNamespace(sim_dt=.001, sim_decimation=20, data=SimpleNamespace(time=0.),
                          get_pos=lambda: state, reset=Mock(), close=Mock())
    targets = tuple(np.arange(n) + i * 100 for i, n in enumerate((29, 7, 7, 2)))
    runtime = SimpleNamespace(torch=None, description="fixture",
                              reset_trial=Mock(), select=Mock(return_value=(targets, True)))
    env.step = Mock(side_effect=[(False, {}), (True, {"success": True})] * 2)
    for package in ("behavior_humanoid.sonic", "onnxruntime", "torch"):
        monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setitem(sys.modules, "behavior_humanoid.sim", SimpleNamespace(BHDDLEnv=lambda **kw: env))
    monkeypatch.setattr(sync, "setup_sim_imports", lambda: None)
    monkeypatch.setattr(sync, "ensure_egl_env", lambda: None)
    monkeypatch.setattr(sync, "sonic_decoder_path", Mock(side_effect=AssertionError))
    monkeypatch.setattr(sync, "OnnxDecoder", Mock(side_effect=AssertionError))
    monkeypatch.setattr(sync, "render_left_policy_image", lambda env: np.zeros((2, 2, 3)))
    args = ["--checkpoint", str(tmp_path), "--out", str(tmp_path), "--bhddl-activity", "make_coffee",
            "--n-tries", "2", "--seed", "11", "--no-video", "--device", "cpu"]
    plan = SimpleNamespace(model_dir=tmp_path / "model", hz=50, direct=True, load=Mock(return_value=runtime))
    assert sync.main(args, runtime=plan) == 0
    plan.load.assert_called_once_with(device="cpu")
    assert [call.args[1] for call in runtime.reset_trial.call_args_list] == [11, 12]
    assert runtime.select.call_count == env.step.call_count == 4
    for call in env.step.call_args_list:
        np.testing.assert_array_equal(np.concatenate(call.args), np.concatenate(targets))
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["aggregate"]["successes"] == 2
    assert metrics["config"]["checkpoint"] == str(plan.model_dir)
    assert "sonic_decoder" not in metrics["config"]
    for trial in metrics["episodes"]:
        assert trial["sonic_updates"] == 0
        assert trial["policy_updates"] == trial["ticks"] == 2
