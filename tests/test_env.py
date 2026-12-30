from importlib.util import find_spec
import os
from pathlib import Path

import numpy as np
import pytest

import behavior_humanoid as bh


def require_scene(scene):
    for package in ("gymnasium", "mujoco"):
        if find_spec(package) is None:
            pytest.skip(f"requires {package}")

    assets = Path(os.environ.get("BHDDL_ASSET_ROOT") or Path(__file__).resolve().parents[1] / "assets")
    wrist = os.getenv("BH_WRIST_CAMERA", "").strip().lower()
    suffix = "" if wrist in ("", "0", "none", "off") else f"_wrist_{'d405' if wrist == '1' else wrist}"
    robot = assets / "g1" / f"g1_29dof_with_twist2_neck{suffix}.xml"
    for path in (robot, assets / "scenes" / scene / "layout.json"):
        if not path.exists():
            pytest.skip(f"missing {path}")
    objects = assets / "objects"
    if not objects.exists() or not any(not p.name.startswith(".") for p in objects.iterdir()):
        pytest.skip(f"requires objects in {objects}")


def test_env():
    require_scene("restaurant")
    with bh.make("tap_beer", seed=0, max_episode_steps=1) as env:
        obs, info = env.reset()
        assert env.observation_space.contains(obs)
        assert len(env.goal_steps) == 4
        assert info["goal_hold_ticks"] == 100
        action = {k: obs[k + "_pos"] for k in env.action_space.spaces}
        assert env.action_space.contains(action)
        with pytest.raises(ValueError):
            env.step({**action, "body": np.full(29, np.nan)})
        state = env.simulation.data.qpos.copy()
        obs2, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs2)
        assert env.simulation.data.time == pytest.approx(.02)
        assert truncated and not terminated and reward == 0
        assert env.render() is None
        env.reset(seed=0)
        np.testing.assert_array_equal(env.simulation.data.qpos, state)


def test_direct_and_public_step_agree():
    require_scene("office")
    from behavior_humanoid.sim import TaskEnv
    direct = TaskEnv("collect_folders_into_box", seed=1)
    with bh.make("collect_folders_into_box", seed=1) as env:
        obs, info = env.reset()
        assert info["goal_steps"] == tuple(direct.goal_steps())
        assert len(info["goal_steps"]) in (2, 4, 6)
        action = {name: obs[name + "_pos"] for name in env.action_space.spaces}
        _, state = direct.step(*(action[k] for k in ("body", "left_hand", "right_hand", "neck")))
        _, _, _, _, output = env.step(action)
        assert output["stage"] == state.result.stage
        np.testing.assert_array_equal(env.simulation.data.qpos, direct.data.qpos)
    direct.close()
