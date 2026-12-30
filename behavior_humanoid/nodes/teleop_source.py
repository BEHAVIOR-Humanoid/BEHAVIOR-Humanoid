#!/usr/bin/env python
"""Live teleop source: wraps XRobotStreamer (PICO) and emits typed dora
messages that drive the simulator.

Behavior:
  - state machine: idle -> teleop <-> pause on right_key_one rising edges
  - hand position: closes on index_trig, opens on grip; interpolates
    between the open/close finger targets in behavior_humanoid.constants
  - neck (yaw, pitch): computed by GMR's human_head_to_robot_neck from the
    processed body-pose dict (Spine3 + Head joints)
  - shared one-second ResumeBlend on idle -> teleop and pause -> teleop
  - right_axis_click emits reset_request; sim_1k's reset_event snaps the
    state machine back to idle

Polls at 100 Hz. SONIC uses the latest pose and targets at 50 Hz.

Declared external dependencies (install separately):
  - xrobotoolkit_sdk            the PICO SDK (private)
  - general_motion_retargeting  provides XRobotStreamer + human_head_to_robot_neck

Outputs:
  xrt_raw_body_poses  pa.float32[168]  24 SMPL joints x (pos3 + quat4)
  hand_left/right     pa.float32[7]
  neck                pa.float32[2]    [yaw, pitch] radians
  teleop_state        pa.string        "idle" | "teleop" | "pause"
  reset_request       pa.int64[1]      emitted on right_axis_click

Env vars:
  TELEOP_HZ      poll rate (default 100.0)
  TELEOP_SMOOTH  "1" to enable EMA smoothing on the body poses
"""
from __future__ import annotations

import os
import signal
import sys
import time

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

import numpy as np
import pyarrow as pa
from dora import Node
from behavior_humanoid.runtime.pause_runtime import PauseNode, send_json, read_json
from behavior_humanoid.teleop.teleop_resume import ResumeBlend, valid_pose

from behavior_humanoid.config import SONIC_VARIANTS, default_xrt_pose_path
from behavior_humanoid.runtime.control_protocol import reset_next_generation
from behavior_humanoid.constants import (
    HAND_OPEN_LEFT, HAND_CLOSE_LEFT, HAND_OPEN_RIGHT, HAND_CLOSE_RIGHT,
    N_SMPL_JOINTS,
)
from behavior_humanoid.runtime.monitor import FreqMonitor, xrt_staleness_monitor

# Declared external dependency — clear error if the SDK/GMR aren't installed.
try:
    from general_motion_retargeting import XRobotStreamer, human_head_to_robot_neck
except Exception as e:  # pragma: no cover
    print(
        f"[teleop_source] could not import general_motion_retargeting: {e}\n"
        "  install the GMR package + xrobotoolkit_sdk in this env (see README).",
        flush=True,
    )
    sys.exit(1)


# Tuning constants (system-level, not per-run).
NECK_RETARGET_SCALE = 1.5    # multiplier on (yaw, pitch) before publishing
HAND_SPEED = 1.5             # 0->1 closure per second when trigger is held
SMOOTH_ALPHA = 0.5           # EMA alpha when TELEOP_SMOOTH=1
STATE_INTERP_DURATION = 1.0  # seconds to interpolate XRT pose on state change

def _smooth(prev: np.ndarray | None, current: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None:
        return current
    return alpha * current + (1.0 - alpha) * prev


def _btn(ctrl: dict | None, side: str, key: str) -> bool:
    if not ctrl:
        return False
    return bool(ctrl.get(side, {}).get(key, False))


def _load_default_pose(variant: str) -> np.ndarray:
    """Checkpoint-specific idle-state body pose (bundled asset).

    Unguarded: the npz is versioned in this repo, so a failure here is a broken checkout.
    The zeros this used to fall back to are not a pose — their quaternions have zero norm,
    and the robot was handed them as its idle command.
    """
    arr = np.load(default_xrt_pose_path(variant))["xrt_raw_body_poses"]
    return np.asarray(arr, dtype=np.float32).reshape(N_SMPL_JOINTS, 7)


def main() -> None:
    hz = float(os.environ.get("TELEOP_HZ", "100.0"))
    smooth = os.environ.get("TELEOP_SMOOTH", "0") == "1"
    variant = os.environ.get("SIM_SONIC_VARIANT", "release")
    if variant not in SONIC_VARIANTS:
        raise ValueError(
            f"SIM_SONIC_VARIANT must be one of {SONIC_VARIANTS}, got {variant!r}"
        )
    period_s = 1.0 / hz

    print(
        f"[teleop_source] starting XRobotStreamer at {hz:.0f} Hz "
        f"(smooth={smooth}, variant={variant})",
        flush=True,
    )
    print("[teleop_source] right_key_one (A) -> toggle idle/teleop/pause · right_axis_click -> reset env · left_key_one -> terminate run", flush=True)
    xr = XRobotStreamer()

    default_xrt = _load_default_pose(variant)
    node = PauseNode(Node(), "teleop_source")
    running = [True]
    pending_reset_to_idle = [False]
    pending_reset_generation = [0]
    requested_paused = False
    local_hold = False
    request_index = 0
    pose_index = 0
    prepared_pause = None
    resume_blend = ResumeBlend(STATE_INTERP_DURATION)
    last_published_pose = default_xrt.copy()
    last_published_neck = np.zeros(2, dtype=np.float32)
    live_xrt = None

    def ready_to_ack():
        nonlocal prepared_pause
        if node.phase != "resuming":
            return True
        key = (node.generation, node.pause_id)
        if prepared_pause != key:
            if not resume_blend.prepare(last_published_pose, last_published_neck, live_xrt):
                return False
            prepared_pause = key
        return True

    node.ready = ready_to_ack

    # State machine
    state = "idle"
    control_generation = 0
    hand_l_pos = 0.0   # 0.0 = fully open, 1.0 = fully closed
    hand_r_pos = 0.0
    prev_right_key_one = False
    prev_right_axis_click = False
    prev_left_key_one = False

    prev_xrt: np.ndarray | None = None
    next_t = time.time()
    prev_t = time.time()

    freq = FreqMonitor("teleop_source", expected_hz=hz, interval_s=5.0)
    xrt_stale = xrt_staleness_monitor("teleop_source")
    last_tracking = None
    next_tracking_report = 0.0

    while running[0]:
        try:
            ctrl = xr.get_controller_data()
            raw_body_poses, _, _, _, _ = xr.get_raw_body_data()
            xrt_stale.update_value(raw_body_poses)
            body_dict = xr.get_processed_body_data(use_hands=False)
        except Exception as e:
            print(f"[teleop_source] poll error: {e}; holding last command", flush=True)
            raw_body_poses, body_dict = None, None
            ctrl = locals().get("ctrl", {})

        now = time.time()
        dt = max(now - prev_t, 1e-3)
        prev_t = now

        try:
            live_xrt = np.asarray(raw_body_poses, dtype=np.float32).reshape(N_SMPL_JOINTS, 7)
        except Exception:
            live_xrt = None

        if not valid_pose(live_xrt):
            live_xrt = None
        age = xrt_stale.check()
        tracking = "invalid" if live_xrt is None or age is None else (
            "stale" if age > xrt_stale.max_stale_s else "ok"
        )
        if tracking != last_tracking and time.monotonic() >= next_tracking_report:
            print(f"[teleop_source] tracking={tracking}", flush=True)
            last_tracking = tracking
            next_tracking_report = time.monotonic() + 0.25
        while True:
            event = node.try_recv()
            if event is None:
                break
            if event["type"] == "STOP":
                running[0] = False
                break
            if event["type"] != "INPUT":
                continue
            if event["id"] == "reset_event":
                pending_reset_generation[0] = reset_next_generation(event, control_generation + 1)
                pending_reset_to_idle[0] = True
                requested_paused = local_hold = False
                resume_blend = ResumeBlend(STATE_INTERP_DURATION)
                prepared_pause = None
                last_published_pose = default_xrt.copy()
                last_published_neck = np.zeros(2, dtype=np.float32)
                prev_xrt = default_xrt.ravel().copy()
            elif event["id"] == "pause_control":
                phase = read_json(event)["phase"]
                if phase == "pausing":
                    local_hold = True
                elif phase == "running":
                    local_hold = requested_paused
                    state = "teleop"
                    resume_blend.release(time.monotonic())
                    next_t = now
                    dt = 0.0
        if not running[0]:
            break

        # ---- Env reset → snap teleop to idle ----
        if pending_reset_to_idle[0]:
            pending_reset_to_idle[0] = False
            control_generation = pending_reset_generation[0]
            # Reset starts a new episode with an exact default command.
            state = "idle"
            hand_l_pos = 0.0
            hand_r_pos = 0.0
            print("[teleop_source] state -> idle (env reset, clean snap)", flush=True)

        if body_dict is not None and "Spine3" in body_dict and "Head" in body_dict:
            try:
                _ny, _np = human_head_to_robot_neck(body_dict)
                live_neck = np.array(
                    [_ny * NECK_RETARGET_SCALE, _np * NECK_RETARGET_SCALE],
                    dtype=np.float32,
                )
            except Exception:
                live_neck = np.zeros(2, dtype=np.float32)
        else:
            live_neck = np.zeros(2, dtype=np.float32)

        # ---- State machine: right_key_one cycles idle -> teleop -> pause -> teleop ----
        right_key_one_now = _btn(ctrl, "RightController", "key_one")
        pressed_a = right_key_one_now and not prev_right_key_one
        if pressed_a and node.enabled and state != "idle":
            requested_paused = not requested_paused
            request_index += 1
            if requested_paused:
                local_hold = True
                state = "pause"
            send_json(node, "pause_request", {
                "generation": control_generation, "request_index": request_index,
                "paused": requested_paused,
            })
        elif pressed_a:
            if state == "teleop":
                # Legacy held-command pause: preserve the actual published blend
                # result as well, including pauses halfway through initial arming.
                state = "pause"
                print("[teleop_source] state -> pause (holding published pose)", flush=True)
            elif resume_blend.prepare(last_published_pose, last_published_neck, live_xrt):
                # Initial arming and legacy resume share the same preparation and
                # sampling as coordinated resume; only the barrier is different.
                resume_blend.release(time.monotonic())
                state = "teleop"
                dt = 0.0
                print(f"[teleop_source] state -> teleop (blend {STATE_INTERP_DURATION:.1f}s)", flush=True)
            else:
                print(f"[teleop_source] staying {state}: valid tracking required; press A again when ready", flush=True)
        prev_right_key_one = right_key_one_now

        # ---- Reset env on right_axis_click rising edge ----
        right_axis_click_now = _btn(ctrl, "RightController", "axis_click")
        if right_axis_click_now and not prev_right_axis_click:
            node.send_output("reset_request", pa.array([int(now * 1000)], type=pa.int64()))
            print("[teleop_source] reset_request sent", flush=True)
        prev_right_axis_click = right_axis_click_now

        # ---- Terminate the whole run on left_key_one rising edge ----
        # Mirrors the redis-era "Left controller key_one -> exit program".
        # Just returning from main() ends THIS node only; dora leaves the other
        # nodes (sim, stream, recorder) running. To stop everything like a
        # terminal Ctrl-C, send SIGINT to our parent process group — under
        # `dora run` the parent is the dora CLI that supervises all node
        # children, so it tears the whole dataflow down gracefully. Fall back
        # to a hard os._exit if signalling fails.
        left_key_one_now = _btn(ctrl, "LeftController", "key_one")
        if left_key_one_now and not prev_left_key_one:
            print("[teleop_source] left_key_one pressed — terminating run", flush=True)
            try:
                os.killpg(os.getpgid(os.getppid()), signal.SIGINT)
            except Exception as e:
                print(f"[teleop_source] could not signal parent group ({e}); hard exit",
                      flush=True)
            os._exit(0)
        prev_left_key_one = left_key_one_now

        if node.enabled and (local_hold or node.frozen):
            freq.reset_window()
            time.sleep(period_s)
            next_t = time.time()
            continue

        # The same blend owns both initial arming and pause/resume, including
        # the persistent tracking-frame offset after the one-second blend ends.
        if state == "teleop" and live_xrt is not None:
            xrt_24x7, nk = resume_blend.sample(live_xrt, live_neck, time.monotonic())
        elif state == "idle":
            xrt_24x7 = default_xrt
            nk = np.zeros(2, dtype=np.float32)
        else:
            xrt_24x7 = last_published_pose.copy()
            nk = last_published_neck.copy()

        if state == "teleop":
            step = HAND_SPEED * dt
            if _btn(ctrl, "RightController", "index_trig"):
                hand_r_pos = min(1.0, hand_r_pos + step)
            elif _btn(ctrl, "RightController", "grip"):
                hand_r_pos = max(0.0, hand_r_pos - step)
            if _btn(ctrl, "LeftController", "index_trig"):
                hand_l_pos = min(1.0, hand_l_pos + step)
            elif _btn(ctrl, "LeftController", "grip"):
                hand_l_pos = max(0.0, hand_l_pos - step)

        hl = (HAND_OPEN_LEFT + (HAND_CLOSE_LEFT - HAND_OPEN_LEFT) * hand_l_pos).astype(np.float32)
        hr = (HAND_OPEN_RIGHT + (HAND_CLOSE_RIGHT - HAND_OPEN_RIGHT) * hand_r_pos).astype(np.float32)

        xrt = xrt_24x7.reshape(-1).astype(np.float32)
        if smooth and state == "teleop" and not resume_blend.last_was_blend:
            xrt = _smooth(prev_xrt, xrt, SMOOTH_ALPHA)

        last_published_pose = xrt.reshape(N_SMPL_JOINTS, 7).copy()
        last_published_neck = nk.copy()
        prev_xrt = xrt.copy()
        md = {"generation": str(control_generation), "pose_idx": str(pose_index)}
        pose_index += 1
        node.send_output("teleop_state", pa.array([state], type=pa.string()), metadata=md)
        node.send_output("xrt_raw_body_poses", pa.array(xrt, type=pa.float32()), metadata=md)
        node.send_output("hand_left", pa.array(hl, type=pa.float32()), metadata=md)
        node.send_output("hand_right", pa.array(hr, type=pa.float32()), metadata=md)
        node.send_output("neck", pa.array(nk, type=pa.float32()), metadata=md)

        freq.tick(extra=lambda: (
            f"state={state} hand_l={hand_l_pos:.2f} hand_r={hand_r_pos:.2f} "
            f"neck=({nk[0]:+.2f},{nk[1]:+.2f})"
        ))

        next_t += period_s
        delta = next_t - time.time()
        if delta > 0:
            time.sleep(delta)
        else:
            next_t = time.time()


if __name__ == "__main__":
    main()
    os._exit(0)
