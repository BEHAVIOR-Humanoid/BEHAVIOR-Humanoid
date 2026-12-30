from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from behavior_humanoid.recording import episode_io, episode_video
from behavior_humanoid.nodes.data_recorder import _EpisodeWriter, _VideoSettings, _new_session
from behavior_humanoid.rollout.policy_eval_sync import _stage_reach_rates
from behavior_humanoid.rollout.camera import FollowCamera

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("info", [{}, {"encoder_mode": "smpl"}, {"encoder_mode": "latent"}, {"encoder_mode": "joint"}])
def test_episode_latent_column(info):
    tokens = np.arange(64, dtype=np.float32)
    key = "policy_encoder_tokens"
    for frames in ([], [{}], [{key: tokens}, {}]):
        columns = episode_io.episode_columns(info, "", frames)
        if info.get("encoder_mode") == "joint":
            assert key not in columns
        else:
            expected = np.zeros((len(frames), 64), np.float32)
            if len(frames) == 2:
                expected[0] = tokens
            np.testing.assert_array_equal(columns[key], expected)


def test_recorder_isolation(tmp_path):
    session = _new_session(tmp_path, "tap_beer_20261226_1335")
    writer = _EpisodeWriter(session, 0, {"task_name": "tap_beer"}, _VideoSettings(50), False)
    target = session / "episode_0000"
    for i in range(3):
        writer.add_frame({"t_state": 20 * i, "info": {"success": i == 2, "n_steps": 4}},
                         np.full((32, 64, 3), i, dtype=np.uint8))
    assert not target.exists()
    assert writer.close()
    for thread in threading.enumerate():
        if thread.name == "sidecar-npz-episode_0000":
            thread.join(timeout=5)
    with episode_io.load_episode(target) as ep:
        import imageio.v2 as imageio
        assert len(ep) == 3
        with imageio.get_reader(target / "rgb.mp4", "ffmpeg") as frames:
            assert sum(1 for _ in frames) == len(ep)
        assert episode_video.video_frame_count(target / "rgb.mp4") in (None, len(ep))
    data = (target / "data.npz").read_bytes()
    with pytest.raises(RuntimeError):
        writer.discard()
    with pytest.raises(FileExistsError):
        _EpisodeWriter(session, 0, {}, _VideoSettings(50), False)
    second = _new_session(tmp_path, session.name)
    assert second != session
    failed = _EpisodeWriter(second, 0, {}, _VideoSettings(50), False)
    failed.discard()
    assert not list(second.iterdir())
    assert (target / "data.npz").read_bytes() == data


def test_stage_rates_count_only_trials_with_that_stage():
    rows = [{"total_stages": n, "max_stage": n} for n in (2, 6)]
    rates = _stage_reach_rates(rows, 6)
    assert rates[0]["total_attempts"] == 2
    assert rates[-1]["total_attempts"] == 1
    assert rates[-1]["reach_rate"] == 1.0


def test_rollout_camera_tracks_or_holds_the_first_pose():
    fixed = FollowCamera("fix")
    follow = FollowCamera("follow")
    start = [0, 0, 1, 1, 0, 0, 0]
    moved = [2, 0, 1, 1, 0, 0, 0]
    first = fixed.step(start)
    np.testing.assert_allclose(first, [[-2.1375, 0, 2.2], [0, 0, 1.2]])
    np.testing.assert_allclose(follow.step(start), first)
    np.testing.assert_allclose(fixed.step(moved), first)
    np.testing.assert_allclose(follow.step(moved), np.asarray(first) + [0.3, 0, 0])


def test_teleop_launch(tmp_path, teleop_env):
    # The launcher must never select the workstation's real Dora or pkill.
    tools = tmp_path / "bin"
    for name, cmd in [("pkill", 'touch "$CONDA_PREFIX/kill-called"'),
                      ("dora", 'echo "fake:$CUDA_VISIBLE_DEVICES:$MUJOCO_EGL_DEVICE_ID:$SIM_DEVICE"')]:
        script = tools / name
        script.write_text("#!/bin/sh\n" + cmd + "\n")
        script.chmod(0o755)
    env = dict(teleop_env, CUDA_VISIBLE_DEVICES="2,3", MUJOCO_EGL_DEVICE_ID="2",
               SIM_BHDDL_ACTIVITY="tap_beer", SIM_BHDDL_PROBLEM="0")

    def launch(*args):
        return subprocess.run(["./bh", "teleop", *args], env=env, cwd=ROOT,
                              text=True, capture_output=True, timeout=15)

    for bad in (["--activity", "no_such_task"], ["--solver", "invalid"],
                ["--render", "mujoco"], ["--render", "isaac"], ["--seed"]):
        result = launch(*bad)
        assert result.returncode == 2 and "fake:" not in result.stdout
    result = launch("--device", "cuda:1", "--verbose")
    assert result.returncode == 0, result.stderr
    assert "renderer backend: isaac" in result.stdout
    assert "fake:2,3:2:cuda:1" in result.stdout
    assert not (tmp_path / "kill-called").exists()


def test_config_precedence(tmp_path, monkeypatch):
    from behavior_humanoid.cli import configured_env
    monkeypatch.setenv("SIM_DEVICE", "cuda:3")
    monkeypatch.delenv("BH_BHDDL_SEED", raising=False)
    env = configured_env(ROOT / "examples/session.toml", "teleop")
    assert env["SIM_DEVICE"] == "cuda:3"
    assert env["BH_BHDDL_SEED"] == "42"
    invalid = tmp_path / "bad.toml"
    invalid.write_text("[teleop]\nsead = 2\n")
    with pytest.raises(ValueError, match="sead"):
        configured_env(invalid, "teleop")


def test_private_session_group(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "logs"))
    from behavior_humanoid.teleop.session import run
    script = tmp_path / "leader.py"
    # A short-lived fake Dora leaves a worker behind. Its SIGTERM handler
    # acknowledges cleanup. The parent and pytest must stay in their own group.
    script.write_text("""
import os, signal, sys, time
from pathlib import Path
root = Path(__file__).parent
assert os.getpid() == os.getpgrp()
if os.fork() == 0:
    def stop(sig, frame):
        (root / "stopped").touch()
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    (root / "ready").touch()
    time.sleep(8)
else:
    for _ in range(200):
        if (root / "ready").exists():
            sys.exit(7)
        time.sleep(.01)
    sys.exit(1)
""")
    assert run([sys.executable, str(script)]) == 7
    assert (tmp_path / "stopped").exists()


def test_missing_video_rejected(tmp_path, monkeypatch):
    writer = _EpisodeWriter(tmp_path, 0, {}, _VideoSettings(50), False)
    writer.frames.append({})
    writer.video.abort()
    monkeypatch.setattr(writer.video, "finish", lambda: 1)
    assert not writer.close()
    writer.discard()
    assert not list(tmp_path.iterdir())


def test_core_import_and_catalog():
    for first in ("import bhddl", "from behavior_humanoid.sim import TaskEnv"):
        snippet = (first + "\nfrom behavior_humanoid.sim import TaskEnv\n"
                   "import bhddl\nassert bhddl.load('tap_beer').scene == 'Restaurant'")
        result = subprocess.run([sys.executable, "-c", snippet], cwd=ROOT,
                                text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
