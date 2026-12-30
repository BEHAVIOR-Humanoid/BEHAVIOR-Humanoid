#!/usr/bin/env python
"""Run the SONIC whole-body controller for live SMPL teleoperation at 50 Hz.

Each tick combines the latest XRT pose with robot feedback from sim_1k.
One control_bundle carries the decoded body targets, hand and neck targets,
encoder tokens and source pose for the same tick.

Env vars:
  SIM_SONIC_VARIANT  'release' | 'low_latency' | 'v1_1'  (default 'release')
                     checkpoint variant: picks the ONNX pair AND the encoder
                     obs layout (must stay consistent — see SonicPolicy.VARIANTS)
  SIM_DEVICE         ONNX device                    (default 'cuda:0')
  SIM_SONIC_DECODER  path to model_decoder.onnx (overrides variant default)
  SIM_SONIC_ENCODER  path to model_encoder.onnx (overrides variant default)
  SIM_REQUIRE_STATE_GENERATION  '1' waits for current-generation robot state

Inputs:
  tick                dora/timer/millis/20
  xrt_raw_body_poses  pa.float32[168]  (24 SMPL joints × 7)  ← teleop_source
  hand_left           pa.float32[7]                          ← teleop_source
  hand_right          pa.float32[7]                          ← teleop_source
  neck                pa.float32[2]                          ← teleop_source
  teleop_state        pa.string  idle/teleop/pause           ← teleop_source
  state               pa.float32[103]  robot state feedback  ← sim_1k
  reset_event         pa.int64[2]      episode boundary       ← sim_1k

Outputs:
  control_bundle      JSON control targets, latent and optional XRT pose → sim_1k
  pause_ack           JSON pause barrier acknowledgement → sim_1k
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from behavior_humanoid.config import (
    default_xrt_pose_path, ensure_egl_env, setup_sim_imports,
    sonic_decoder_path, sonic_encoder_path,
)
from behavior_humanoid.runtime.control_protocol import (
    ControlGenerationGate,
    event_generation,
)
from behavior_humanoid.runtime.monitor import FreqMonitor, xrt_staleness_monitor
ensure_egl_env()
setup_sim_imports()

import numpy as np
from dora import Node
from behavior_humanoid.runtime.pause_runtime import PauseNode, read_json, send_json
from behavior_humanoid.runtime.control_bundle import control_bundle

# Declared external dependency — the SONIC policy. No BHDDLEnv/mujoco here:
# SonicPolicy never reads the env it's given, so this node runs with env=None.
from behavior_humanoid.sonic import SonicPolicy
import onnxruntime as ort
import torch


from behavior_humanoid.g1 import STATE_SPAN  # noqa: E402


def _robot_state_from_flat(flat) -> dict:
    a = np.asarray(flat, dtype=np.float32).ravel()
    return {k: a[slice(*STATE_SPAN[k])]
            for k in ("root_rot", "root_ang_vel", "body_pos", "body_vel")}


class _OnnxDecoder:
    def __init__(self, path: str, device: str):
        providers = ["CPUExecutionProvider"]
        provider_options: list = [{}]
        if device.startswith("cuda"):
            device_id = int(device.split(":")[-1]) if ":" in device else 0
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            provider_options = [{"device_id": device_id}, {}]
        self.session = ort.InferenceSession(
            path, providers=providers, provider_options=provider_options
        )
        self.input_name = self.session.get_inputs()[0].name
        print(
            f"[sonic_wbc] ONNX providers: {self.session.get_providers()}",
            flush=True,
        )

    def __call__(self, obs_tensor):
        if isinstance(obs_tensor, torch.Tensor):
            obs_np = obs_tensor.detach().cpu().numpy()
        else:
            obs_np = np.asarray(obs_tensor, dtype=np.float32)
        outputs = self.session.run(None, {self.input_name: obs_np})
        return torch.from_numpy(outputs[0].astype(np.float32))


def main() -> None:
    device = os.environ.get("SIM_DEVICE", "cuda:0")
    require_state_generation = (
        os.environ.get("SIM_REQUIRE_STATE_GENERATION", "0") == "1"
    )
    variant = os.environ.get("SIM_SONIC_VARIANT", "release")
    if variant not in SonicPolicy.VARIANTS:
        raise ValueError(
            f"SIM_SONIC_VARIANT must be one of {sorted(SonicPolicy.VARIANTS)}, "
            f"got {variant!r}")
    decoder_path = os.environ.get("SIM_SONIC_DECODER") or sonic_decoder_path(variant)

    # Path overrides trump the variant (documented behavior for custom
    # checkpoints) — but a mismatched pair is silent and wrong (both decoders
    # share the [1,994] signature), so shout when both knobs are in play.
    if variant != "release":
        overrides = [v for v in ("SIM_SONIC_DECODER", "SIM_SONIC_ENCODER",
                                 "SONIC_DECODER_PATH", "SONIC_ENCODER_PATH")
                     if os.environ.get(v)]
        if overrides:
            print(f"⚠ [sonic_wbc] SIM_SONIC_VARIANT={variant!r} but explicit "
                  f"checkpoint path override(s) {overrides} take precedence — "
                  f"make sure they point at a {variant} encoder/decoder PAIR "
                  f"(mixed pairs fail silently with wrong motion)", flush=True)

    print(f"[sonic_wbc] loading decoder ONNX on {device} (variant={variant})", flush=True)
    decoder_wrapper = _OnnxDecoder(decoder_path, device)

    encoder_path = os.environ.get("SIM_SONIC_ENCODER") or sonic_encoder_path(variant)
    print(f"[sonic_wbc] loading SMPL encoder ONNX on {device}", flush=True)
    encoder_wrapper = _OnnxDecoder(encoder_path, device)
    policy = SonicPolicy(
        decoder_wrapper, None, device=device, encoder_wrapper=encoder_wrapper,
        encoder_mode="smpl", variant=variant,
    )
    print(f"[sonic_wbc] policy ready · encoder_mode=smpl "
          f"variant={variant} enc_dim={policy.ENCODER_OBS_DIM}", flush=True)

    # Seed the encoder history with the same idle pose as teleop_source.
    default_xrt_pose = np.asarray(
        np.load(default_xrt_pose_path(variant))["xrt_raw_body_poses"],
        dtype=np.float32,
    ).reshape(24, 7)
    policy.reset()
    # Seeding with the identity heading before robot feedback can cause a spin
    # when the operator takes control.
    need_seed = True

    n_hand = 7
    n_neck = 2
    default_hand = np.zeros(n_hand, dtype=np.float32)
    default_neck = np.zeros(n_neck, dtype=np.float32)

    cached_xrt: np.ndarray | None = None
    cached_hand_l: np.ndarray | None = None
    cached_hand_r: np.ndarray | None = None
    cached_neck: np.ndarray | None = None
    cached_rs: dict | None = None

    default_xrt_flat = default_xrt_pose.reshape(-1)
    # After a reset, teleop_source keeps streaming the previous episode's pose
    # for a few ms until our reset_event reaches it and it snaps to idle.
    # Gate those stale frames out until teleop_source confirms the reset (its
    # first teleop_state=="idle").
    awaiting_teleop_idle: bool = False
    post_reset_idle_seen: bool = False
    generation_gate = ControlGenerationGate()
    # No buffer for `state`: sim_1k re-emits it at 50 Hz even while physics is
    # frozen, so a state that arrives BEFORE its reset_event can simply be
    # dropped — a replacement lands within 20 ms.
    stale_state_drops = 0

    node = PauseNode(Node(), "sonic_wbc")
    tick_count = 0
    prev_teleop_state = "idle"  # tracks idle/pause → teleop edge for re-anchor
    iter_times: deque = deque(maxlen=100)

    def _activate_robot_state(robot_state: dict | None) -> None:
        """Install feedback and seed SONIC only from the active generation."""
        nonlocal cached_rs, need_seed
        cached_rs = robot_state
        if cached_rs is None or not need_seed:
            return
        policy.update_smpl_data(default_xrt_pose, cached_rs["root_rot"])
        need_seed = False
        if prev_teleop_state == "teleop" and hasattr(policy, "reset_anchor"):
            policy.reset_anchor()
            print(
                "[sonic_wbc] seed landed after teleop edge — heading anchor re-armed",
                flush=True,
            )

    freq = FreqMonitor(
        "sonic_wbc", expected_hz=50, interval_s=2.0,
        is_active=lambda: not need_seed,
    )
    xrt_stale = xrt_staleness_monitor("sonic_wbc")

    print("[sonic_wbc] entering dora event loop", flush=True)
    for event in node:
        if event["type"] != "INPUT":
            continue
        eid = event["id"]
        if eid == "pause_control":
            freq.reset_window()
            if read_json(event)["phase"] == "running":
                xrt_stale.mark_fresh()
            continue
        if eid == "state":
            # Exact-match only: an older state carries the PREVIOUS episode's
            # heading and would pin the anchor to it; a future one belongs to a
            # reset we have not processed yet. Both are dropped — sim_1k keeps
            # re-emitting at 50 Hz while frozen, so the right one arrives within
            # 20 ms. Deliberately not event_matches_generation(), which accepts
            # unversioned events.
            if require_state_generation and (
                event_generation(event) != generation_gate.current
            ):
                stale_state_drops += 1
                continue
            _activate_robot_state(_robot_state_from_flat(event["value"].to_numpy()))
            continue
        if eid == "xrt_raw_body_poses":
            if not generation_gate.matches(event):
                continue
            # Track the upstream PICO feed regardless of internal gating, so a
            # frozen link is flagged even while we're dropping its frames.
            xrt_stale.mark_fresh()
            # Drop stale frames from the previous episode until teleop_source
            # acknowledges the reset (see awaiting_teleop_idle).
            if awaiting_teleop_idle:
                continue
            cached_xrt = np.asarray(event["value"].to_numpy(), dtype=np.float32)
            continue
        if eid == "hand_left":
            if not generation_gate.matches(event):
                continue
            cached_hand_l = np.asarray(event["value"].to_numpy(), dtype=np.float32)
            continue
        if eid == "hand_right":
            if not generation_gate.matches(event):
                continue
            cached_hand_r = np.asarray(event["value"].to_numpy(), dtype=np.float32)
            continue
        if eid == "neck":
            if not generation_gate.matches(event):
                continue
            cached_neck = np.asarray(event["value"].to_numpy(), dtype=np.float32)
            continue
        if eid == "reset_event":
            policy.reset()
            # Re-seed the anchor on the next tick once the POST-reset state has
            # arrived (robot's real post-reset heading), not the identity default.
            need_seed = True
            source_ready_early = generation_gate.advance(event)
            prev_teleop_state = "teleop" if source_ready_early else "idle"
            post_reset_idle_seen = False
            # Pin xrt to the default pose and ignore teleop's pose stream until
            # it acks the reset (see awaiting_teleop_idle).
            cached_xrt = default_xrt_flat
            awaiting_teleop_idle = not source_ready_early
            cached_hand_l = None
            cached_hand_r = None
            cached_neck = None
            if require_state_generation:
                # Never run a new-generation decoder tick on old proprioception.
                # The tick guards idle until sim_1k's next (50 Hz, frozen)
                # state arrives with the new generation. Flag-gated so
                # unversioned dataflows keep their exact legacy behaviour.
                cached_rs = None
            if source_ready_early:
                if hasattr(policy, "reset_anchor"):
                    policy.reset_anchor()
                print(
                    "[sonic_wbc] source pre-acked reset (teleop) — resuming controls",
                    flush=True,
                )
            continue
        if eid == "teleop_state":
            # Re-arm the SMPL heading anchor on the idle/pause → teleop edge so
            # teleop re-aligns to the operator's current heading.
            new_teleop_state = event["value"][0].as_py()
            if new_teleop_state == "teleop":
                if not generation_gate.observe_ready(event):
                    continue
            elif not generation_gate.matches(event):
                continue
            if awaiting_teleop_idle and new_teleop_state == "idle":
                if not post_reset_idle_seen:
                    print("[sonic_wbc] source acked reset (idle) — holding default pose", flush=True)
                post_reset_idle_seen = True
                prev_teleop_state = new_teleop_state
                continue
            if (new_teleop_state == "teleop" and prev_teleop_state != "teleop"
                    and hasattr(policy, "reset_anchor")
                    and not (node.enabled and node.pause_id > 0 and prev_teleop_state == "pause")):
                # Generation metadata is itself proof that the source processed
                # this reset. Keep the legacy idle-first rule only for
                # unversioned teleop sources.
                if (
                    awaiting_teleop_idle
                    and not post_reset_idle_seen
                    and event_generation(event) is None
                ):
                    continue
                awaiting_teleop_idle = False
                post_reset_idle_seen = False
                policy.reset_anchor()
                print("[sonic_wbc] teleop resumed — heading anchor re-armed", flush=True)
            prev_teleop_state = new_teleop_state
            continue
        if eid != "tick":
            continue

        # Decoder history advances on every call, even if physics is still
        # waiting for Isaac. Start only after seeding from real robot feedback.
        if need_seed or cached_rs is None:
            continue

        t0 = time.time()
        rs = cached_rs
        if cached_xrt is not None:
            policy.update_smpl_data(cached_xrt.reshape(24, 7), rs["root_rot"])

        obs = policy.compute_observation(rs)
        raw_action = policy(torch.from_numpy(obs[None]).float())
        action_body = policy.process_action(raw_action[0].cpu().numpy())
        action_hand_l = cached_hand_l if cached_hand_l is not None else default_hand
        action_hand_r = cached_hand_r if cached_hand_r is not None else default_hand
        action_neck = cached_neck if cached_neck is not None else default_neck

        # Physics rejects commands from a previous reset or pause epoch.
        command = control_bundle(
            generation=generation_gate.current, run_epoch=node.run_epoch,
            control_idx=tick_count, action_body=action_body,
            hand_left=action_hand_l, hand_right=action_hand_r, neck=action_neck,
            latent=np.asarray(policy._tokens, dtype=np.float32),
            xrt=cached_xrt,
        )
        send_json(node, "control_bundle", command)

        iter_times.append(time.time() - t0)
        tick_count += 1

        def _detail() -> str:
            avg_ms = 1000.0 * sum(iter_times) / max(len(iter_times), 1)
            return f"tick={tick_count} avg_iter={avg_ms:.2f} ms"

        freq.tick(extra=_detail)
        xrt_stale.check()

    print(
        f"[sonic_wbc] exiting after {tick_count} ticks "
        f"(stale_robot_states={stale_state_drops})",
        flush=True,
    )


if __name__ == "__main__":
    main()
