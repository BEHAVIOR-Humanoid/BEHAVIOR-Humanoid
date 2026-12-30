#!/usr/bin/env python
"""sim_1k_physics: the 1000 Hz mujoco simulator, PHYSICS ONLY.

A self-paced 1000 Hz loop — one PD substep per sim_dt, inputs drained with try_recv(),
heavy outputs decimated to 50 Hz — with NO rendering in it at all. That lives in a
separate renderer node which mirrors this node's observation snapshots in its own process,
so the control loop never waits on the ~18 ms render that used to cap its rate.

Per substep (1000 Hz):
  - one PD substep on the latest complete control bundle: (target − q)*kp − qd*kd → mj_step.
  - emit `state` (flat-103) so sonic_wbc's feedback is always fresh.
On the first substep after each `cycle_tick` (50 Hz boundary). The tick is the
dataflow's shared dora/timer/millis/20, so the boundary lands with SONIC's tick: each
snapshot holds the state SONIC reads for its next bundle. That is ~20 substeps at full
speed and fewer when physics runs slow; rows carry the real gap in sim_step:
  1. get_success_metrics / is_episode_complete (BHDDL goal + failure checks).
  2. Send record_snapshot with the state, objects, links, task info and last
     applied control from this substep. Send the same state to SONIC last.
  3. On termination / timeout / external reset: send reset_event, env.reset(),
     re-emit the post-reset state. A goal SUCCESS gets a grace period first.
     Parts are a delta (omitted = unchanged), so the post-reset report carries every
     part -- and so do the next RESET_FULL_PART_CYCLES boundaries: the renderer reads
     record_snapshot through a queue of 1, and a single full report is lost whenever
     the renderer is still busy with the reset when the first post-reset delta lands.
     A lost report leaves every part the reset moved (a swing door the previous
     episode left open) drawn where that episode ended, until it moves again.

Env vars:
  SIM_BHDDL_ACTIVITY     BHDDL task. REQUIRED, no default — every node must be told the
                        same one (config.required_bhddl_activity)
  SIM_INIT_MODE         'bhddl' | 'dataset'
  SIM_DATASET_INIT_PATH / SIM_DATASET_FRAME_IDX   dataset seeding
  SIM_RESET_AFTER_SUCCESS_S  seconds to hold a success pose before reset (live default 0)
  SIM_WAIT_RENDER_READY  '1' = hold the first state until the renderer says it is up
  SIM_RENDER_READY_TIMEOUT_S  how long to hold before giving up (default 180)

Physics announces the scene XML via scene_ready. The live graph waits for
render_ready or the configured timeout before releasing the first state.

Inputs (drained non-blockingly via node.try_recv(); substeps self-pace at 1 kHz):
  cycle_tick    dora/timer/millis/20  closes the 50 Hz cycle; ignored while frozen
  control_bundle JSON           complete policy result with targets    ← sonic_wbc
  reset_request pa.int64                                                ← teleop_source
  render_ready  pa.int64         renderer is up (startup handshake)     ← renderer

Outputs:
  scene_ready   pa.string        assembled scene xml TEXT (startup handshake) → renderer
  rest_poses    pa.string         initial articulation poses for the renderer
  state         pa.float32[103]   SONIC feedback at 1 kHz while running and 50 Hz
                                  while waiting for the first action after reset
  record_snapshot pa.string       50 Hz observation and applied control for
                                  the renderer and recorder
  reset_event   pa.int64[2]       episode boundary        → teleop_source, sonic_wbc, renderer, recorder
"""
from __future__ import annotations

import gc
import json
import orjson
import os
import sys
import time
from pathlib import Path

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from behavior_humanoid.config import (bhddl_problem, ensure_egl_env, required_bhddl_activity,
                                      termination_overrides,
                                      setup_sim_imports)
from behavior_humanoid.runtime.control_bundle import control_bundle
from behavior_humanoid.runtime.control_protocol import generation_metadata
from behavior_humanoid.runtime.monitor import FreqMonitor
ensure_egl_env()
setup_sim_imports()

import mujoco
import numpy as np
import pyarrow as pa
from dora import Node
from behavior_humanoid.runtime.control_protocol import PauseCoordinator, ActiveClock, PAUSE_PRODUCERS
from behavior_humanoid.runtime.pause_runtime import send_json, read_json
from behavior_humanoid.recording.recording_sync import snapshot_metadata

# Declared external dependency — the BHDDL simulator. No torch/onnx/policy here.
from behavior_humanoid.sim import BHDDLEnv
from bhddl.mujoco.task import (  # noqa: E402  (needs setup_sim_imports first)
    TerminationMonitor, TerminationPolicy)
# Per-episode texture-set draws (dedicated seed stream; never the layout RNG).
from bhddl.mujoco.scene.textures import assign as assign_texture_sets


from behavior_humanoid.g1 import (  # noqa: E402  (re-exported: this node owns the wire)
    STATE_DIM, STATE_ENV_KEY as _ENV_KEY, STATE_LAYOUT)


def _json_safe(v):
    """Recursively convert numpy scalars/arrays to JSON-serializable types."""
    if isinstance(v, dict):
        return {k: _json_safe(val) for k, val in v.items()}
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _flatten_state(robot_state: dict) -> np.ndarray:
    """Flatten robot state for both SONIC feedback and the recorded snapshot."""
    parts = []
    for key, dim in STATE_LAYOUT:
        v = np.asarray(robot_state[_ENV_KEY.get(key, key)], dtype=np.float32).ravel()
        if v.size != dim:
            raise ValueError(f"{key}: expected {dim} values, got {v.size}")
        parts.append(v)
    return np.concatenate(parts)



# ---- cloth penetration watchdog (BH_CLOTH_WATCH=1) --------------------------------
#
# The towel is reported going through the table only occasionally, and five offline
# reproduction rigs failed to trigger it: dropping the robot on it (chaotic), a sliding
# pad (it left the towel's edge and hit the table, which is not penetration), a
# velocity-forced probe (removes the cloth's dofs from the dynamics), and a pressed robot
# hand (the robot toppled). Left running, the sheet is stable: three seeds, 60 s each,
# 18000 samples, worst -0.04 mm. So the trigger needs a real operator, and the cheapest
# way to see it is to record the state when it actually happens.
#
# Runs at the 50 Hz cycle, never in the 1 kHz substep, and only when asked for.
_WATCH = os.environ.get("BH_CLOTH_WATCH", "") not in ("", "0")
_watch_state = {"armed": True, "surf": None, "hits": 0}


def _cloth_watch(env) -> None:
    if not _WATCH:
        return
    m, d = env.scene.model, env.scene.data
    if not m.nflexvert:
        return
    v = np.asarray(d.flexvert_xpos).reshape(-1, 3)
    r = float(m.flex_radius[0])
    st = _watch_state
    if st["surf"] is None:
        pts = [float(d.contact[c].pos[2]) for c in range(d.ncon)
               if d.contact[c].flex[0] >= 0 or d.contact[c].flex[1] >= 0]
        if not pts:
            return
        st["surf"] = float(np.median(pts))
        print(f"[cloth_watch] armed; support plane z={st['surf']:.4f}", flush=True)
    low = float((v[:, 2] - r - st["surf"]).min())
    if low > -0.005:
        st["armed"] = True
        return
    if not st["armed"]:
        return
    st["armed"] = False
    st["hits"] += 1
    nflex = sum(1 for c in range(d.ncon)
                if d.contact[c].flex[0] >= 0 or d.contact[c].flex[1] >= 0)
    hands = []
    for side in ("left", "right"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
        if b >= 0:
            hands.append(f"{side} z={float(d.xpos[b][2]):.3f} "
                         f"|v|={float(np.linalg.norm(d.cvel[b][3:6])):.2f}")
    print(f"[cloth_watch] HIT #{st['hits']}: towel {low*1000:+.1f} mm below the support "
          f"plane | verts below: {int((v[:,2]-r-st['surf'] < -0.005).sum())}/{len(v)} "
          f"| ncon={d.ncon} flex_contacts={nflex} nefc={d.nefc} | "
          + " | ".join(hands), flush=True)


# ---- debug: force a cut from outside the knife (BH_CUT_DEBUG_SPLIT_AT="tick[,tick]") ----
#
# A headless dataflow has no operator and no knife in a hand, so nothing can trigger the
# cut mechanism. This splits the shallowest unparked cuttable piece at the named
# 50 Hz ticks of the episode, exactly as CutManager.advance would, so the two-node path
# (this node -> dora -> renderer) can be exercised end to end. Off unless the variable is set.
# Boundaries after a reset that re-report every part (see the module docstring, step 3).
# Each costs one full part payload (47 parts in a supermarket, 489 in an office) on top of
# the usual delta; 5 cycles = 100 ms of running physics, covering a renderer blocked for
# that long after the reset (measured: apply_texture_sets 73 ms + one 18 ms frame).
RESET_FULL_PART_CYCLES = 5
_DEBUG_SPLIT_AT = [int(c) for c in os.environ.get("BH_CUT_DEBUG_SPLIT_AT", "").split(",")
                   if c.strip()]


def _debug_force_split(env) -> None:
    cut = env._evaluator._backend.cut
    cands = [p for p in cut._pieces.values() if p.children and not cut._parked(p.body_id)]
    if not cands:
        print("[sim_1k_physics] BH_CUT_DEBUG_SPLIT_AT: nothing left to cut", flush=True)
        return
    piece = sorted(cands, key=lambda p: (0 if p.key == "_" else len(p.key), p.body_id))[0]
    normal = np.zeros(3)
    normal[piece.axis] = 1.0
    half = cut._knives[0].blade_half if cut._knives else 0.0
    cut._split(piece, normal, half)
    names = env._evaluator._backend.id_to_object
    print(f"[sim_1k_physics] BH_CUT_DEBUG_SPLIT_AT: split {names.get(piece.body_id)} -> "
          f"{[names.get(c) for c in piece.children]}", flush=True)


def main() -> None:
    bhddl_activity = required_bhddl_activity("sim_1k_physics")
    problem = bhddl_problem("sim_1k_physics")

    # Dataset mode seeds the robot and objects from the selected frame.
    init_mode = os.environ.get("SIM_INIT_MODE", "bhddl")  # 'bhddl' | 'dataset'
    dataset_init_path = os.environ.get("SIM_DATASET_INIT_PATH", None) or None
    dataset_frame_idx = int(os.environ.get("SIM_DATASET_FRAME_IDX", "0"))

    print(
        f"[sim_1k_physics] loading BHDDLEnv activity={bhddl_activity} "
        f"problem={problem} init_mode={init_mode}"
        f"{' seeded' if dataset_init_path else ''} (PHYSICS ONLY — render is external)",
        flush=True,
    )
    # Read once, then used, forwarded and printed: the line the operator sees has to be the
    # policy the episode actually runs under, not a second reading of the environment.
    overrides = termination_overrides()
    termination = TerminationMonitor(TerminationPolicy.from_mapping(overrides))
    env_kwargs = dict(
        init_mode=init_mode, bhddl_activity=bhddl_activity, bhddl_problem=problem,
        failure_checker_config=overrides,
    )
    print(f"[sim_1k_physics] episode ends at: {termination.policy.describe()}", flush=True)
    if init_mode == "dataset" and dataset_init_path:
        env_kwargs.update(dataset_init_path=dataset_init_path,
                          dataset_frame_idx=dataset_frame_idx)
    # The renderer gets the scene as a message. A FILE is written only when SIM_SCENE_XML
    # asks: consumers in a LATER process cannot be sent one.
    _sx = os.environ.get("SIM_SCENE_XML")
    if _sx:
        scene_xml_path = Path(_sx).resolve()
        scene_xml_path.parent.mkdir(parents=True, exist_ok=True)
        scene_xml_path.unlink(missing_ok=True)
        env_kwargs["save_scene_xml"] = scene_xml_path
    env = BHDDLEnv(**env_kwargs)
    env.reset()

    # Resets reuse the texture pool used for episode 0. The indices can have gaps.
    texture_counts = env.texture_counts

    # 1000 Hz in, 50 Hz out. Derived from the env so it tracks sim_decimation.
    SUBSTEPS_PER_CYCLE = int(round(1.0 / (50.0 * env.sim_dt)))  # = 20
    print(
        f"[sim_1k_physics] env ready · STATE_DIM={STATE_DIM} · "
        f"substeps/cycle={SUBSTEPS_PER_CYCLE} (1000 Hz physics / 50 Hz I/O)",
        flush=True,
    )

    external_reset_pending: bool = False

    def _substep(body_action, left_hand, right_hand, neck) -> None:
        """One 1 kHz physics tick. The control law (PD torque on the body,
        position control for hands/neck) + the integration live behind
        env.substep() so this node just streams joint targets"""
        env.substep(body_action, left_hand, right_hand, neck)


    node = Node()
    coordinated_pause = os.environ.get("SIM_COORDINATED_PAUSE", "0") == "1"
    pause = PauseCoordinator()
    active_clock = ActiveClock()
    frozen_snapshot = None
    snapshot_sent = False
    pause_started = 0.0
    pause_warned = 0.0
    last_control_index = -1
    pending_control = None
    applied_control = None
    cycle_count = 0          # 50 Hz cycles completed (cumulative)
    # Printed once so the per-stage lines below have something to refer to: `stage` is a
    # bare index, useless on its own when the question is "which part is it stuck on".
    # Re-fetched on every reset below: the step COUNT follows this episode's object count
    # (Sequence.live_children), so a value captured once would print episode 0's denominator
    # for the whole run.
    goal_steps = env.goal_steps()
    print(f"[sim_1k_physics] goal has {len(goal_steps)} steps:", flush=True)
    for _i, _s in enumerate(goal_steps, 1):
        print(f"[sim_1k_physics]   {_i}. {_s}", flush=True)
    prev_stage = -1          # -1 so the first cycle always announces
    last_goal_print = 0.0    # monotonic stamp of the last heartbeat line

    tick_in_episode = 0      # eval cycles this episode; fed to termination.decide
    full_part_cycles_left = 0    # boundaries still owed a full part report after a reset
    episode_count = 0        # total episodes started (any outcome)
    success_count = 0        # episodes that ended in BHDDL success
    reset_generation = 0     # monotonic; bumped on every reset
    have_action = False      # freeze physics until sonic_wbc's first action
    substep_count = 0        # 1 kHz substeps; a 50 Hz cycle per cycle_tick
    cycle_tick_pending = False   # a cycle_tick arrived; the next substep closes the cycle
    steps_since_boundary = 0     # substeps in the open cycle (missing-tick alarm)
    tick_warned = 0.0
    info = None
    boundaries_since_print = 0   # 50 Hz cycles this window (for per-cycle ms)
    acc_substep = 0.0            # physics: one PD substep (summed per cycle)
    acc_send = 0.0              # send_robot_state: per-substep state emit
    acc_boundary = 0.0          # bhddl_check: get_success_metrics + snapshot and feedback
    acc_sleep = 0.0             # self-pacing idle
    stale_control_drops = 0
    stale_drop_reported_generation: int | None = None

    def observation_metadata() -> dict:
        md = generation_metadata(reset_generation)
        md.update(run_epoch=str(pause.run_epoch), sim_step=str(substep_count))
        return md

    def advance_pause() -> None:
        nonlocal frozen_snapshot, snapshot_sent, pause_started, pause_warned
        nonlocal have_action, next_t, last_control_index, pending_control
        while True:
            message = pause.advance()
            if message is None:
                break
            phase = message["phase"]
            if phase == "pausing":
                pause_started = pause_warned = time.monotonic()
                active_clock.set_paused(True, pause_started)
                snapshot_sent = False
                # Consumers may drop an in-flight object delta at the barrier.
                # Include every part, even if its last pose was already emitted.
                # This only resets export bookkeeping; simulation stays untouched.
                env.resend_parts()
                # No mj_forward, step, or success evaluation while snapshotting.
                frozen_snapshot = {
                    **message, "sim_step": substep_count, "wall_time": time.time(),
                    "state": _flatten_state(env.get_pos()).tolist(),
                    "obj_states": _json_safe(env.get_obj_states()),
                    "robot_links": _json_safe(env.get_robot_link_poses()),
                    "info": _json_safe(info or {}),
                    "applied_control": applied_control,
                }
            elif phase == "resuming":
                pause_warned = time.monotonic()
            elif phase == "running":
                # Reuse the last COMPLETE policy result, including an inference
                # that finished after physics stopped. No extra policy tick.
                bundle = (frozen_snapshot or {}).get("bundles", {}).get("sonic_wbc", {})
                if "control_bundle" in bundle:
                    # Resume may use a newer inference than the frozen row. It
                    # becomes applied only after a resumed physics substep.
                    command = control_bundle(**json.loads(bundle["control_bundle"]["value"][0]))
                    if command["generation"] == reset_generation:
                        pending_control = {**command, "run_epoch": pause.run_epoch}
                        last_control_index = command["control_idx"]
                        have_action = True
                active_clock.set_paused(False, time.monotonic())
                next_t = time.perf_counter()
            send_json(node, "pause_control", message)
            print(f"[sim_1k_physics] pause {pause.pause_id}: {phase} "
                  f"epoch={pause.run_epoch} step={substep_count}", flush=True)
        if (pause.phase == "pausing" and not snapshot_sent
                and PAUSE_PRODUCERS <= pause.acks.keys()):
            frozen_snapshot["bundles"] = {
                name: pause.acks[name].get("bundle", {}) for name in PAUSE_PRODUCERS
            }
            send_json(node, "pause_snapshot", frozen_snapshot)
            snapshot_sent = True
        if pause.phase in ("pausing", "resuming") and time.monotonic() - pause_warned >= 5:
            missing = sorted(pause.participants - pause.acks.keys())
            print(f"[sim_1k_physics] remaining frozen; waiting for {pause.phase}: {missing}", flush=True)
            pause_warned = time.monotonic()

    def send_robot_state() -> None:
        node.send_output(
            "state",
            pa.array(_flatten_state(env.get_pos()), type=pa.float32()),
            metadata=observation_metadata(),
        )

    def send_boundary_observation() -> None:
        # These reads execute on the physics thread without a substep between
        # them. Serialize immediately: the next substep cannot mutate the bundle.
        state = _flatten_state(env.get_pos())
        # Object updates include every root pose but only the parts that moved.
        snapshot = dict(
            generation=reset_generation, run_epoch=pause.run_epoch,
            sim_step=substep_count, state=state.tolist(),
            obj_states=_json_safe(env.get_obj_states()),
            robot_links=_json_safe(env.get_robot_link_poses()),
            info=_json_safe(info or {}), applied_control=applied_control,
        )
        node.send_output("record_snapshot",
                         pa.array([orjson.dumps(snapshot)], type=pa.string()),
                         metadata=snapshot_metadata(snapshot))
        node.send_output("state", pa.array(state, type=pa.float32()),
                         metadata=observation_metadata())

    # Always announce it: a dataflow with no renderer just has nobody listening.
    node.send_output("scene_ready", pa.array([env.scene_xml_text], type=pa.string()))
    # Rest poses go out once, with the scene: qpos0 does not change across resets, and the
    # renderer needs them before the first obj_states to anchor its articulated parts.
    node.send_output("rest_poses",
                     pa.array([json.dumps(env.get_rest_poses())], type=pa.string()))

    if os.environ.get("SIM_WAIT_RENDER_READY", "0") == "1":
        timeout_s = float(os.environ.get("SIM_RENDER_READY_TIMEOUT_S", "180"))
        print(f"[sim_1k_physics] waiting for the renderer (timeout {timeout_s:.0f} s)",
              flush=True)
        t_wait = time.perf_counter()
        deadline = t_wait + timeout_s
        # Poll, don't block: a dead renderer must not hang physics. STOP is handled here
        # too — swallowing it would mean waiting out the timeout, then spinning at 1 kHz on
        # a dead dataflow. Other inputs are startup noise; sonic_wbc has nothing to act on
        # yet.
        while time.perf_counter() < deadline:
            ev = node.try_recv()
            if ev is None:
                time.sleep(0.02)
                continue
            if ev["type"] == "STOP":
                print("[sim_1k_physics] STOP while waiting for the renderer — exiting",
                      flush=True)
                return
            if coordinated_pause and ev["type"] == "INPUT" and ev["id"] == "pause_request":
                pause.request(read_json(ev))
                continue
            if ev["type"] == "INPUT" and ev["id"] in ("reset_request", "reset_request_kbd"):
                external_reset_pending = True
                continue
            if ev["type"] == "INPUT" and ev["id"] == "render_ready":
                print(f"[sim_1k_physics] renderer ready after {time.perf_counter()-t_wait:.1f} s",
                      flush=True)
                break
        else:
            print(f"[sim_1k_physics] WARNING: no render_ready in {timeout_s:.0f} s — "
                  "starting anyway (early frames may be missed)", flush=True)

    # Seed the feedback cycle: sonic_wbc needs a state to compute its first action from.
    # Physics stays frozen at the reset pose until that action arrives.
    send_boundary_observation()

    def _breakdown() -> str:
        """Per-cycle ms breakdown folded into the FreqMonitor line; computed from
        the acc_* accumulators, then resets them so the window stays aligned with
        the FreqMonitor's interval."""
        nonlocal acc_substep, acc_send, acc_boundary, acc_sleep, boundaries_since_print
        b = max(boundaries_since_print, 1)
        ms = lambda acc: acc / b * 1000.0  # noqa: E731
        s = (
            f"ncon={env.scene.data.ncon} nefc={env.scene.data.nefc} "
            f"solver_iter={int(env.scene.data.solver_niter[0])} "
            f"ms/cycle: physics={ms(acc_substep):.2f} "
            f"bhddl_check={ms(acc_boundary):.2f} "
            f"send_robot_state={ms(acc_send):.2f} "
            f"sleep={ms(acc_sleep):.2f}"
        )
        acc_substep = acc_send = acc_boundary = acc_sleep = 0.0
        boundaries_since_print = 0
        return s

    # One cadence for everything this node prints, so the heartbeat below lands
    # one-for-one with the rate line. 2 s matches the other per-frame nodes.
    LOG_INTERVAL_S = 2.0
    GOAL_LABEL_MAX = 160
    substep_freq = FreqMonitor(
        "sim_1k_physics", expected_hz=1000, interval_s=LOG_INTERVAL_S,
        is_active=lambda: have_action,
    )

    # Self-pace substeps at 1000 Hz with time.sleep; inputs are drained
    # non-blockingly via node.try_recv() so the node never blocks on Dora.
    period = env.sim_dt  # 0.001 s
    next_t = time.perf_counter()
    # While physics is frozen (no action yet, and after every reset) we keep
    # re-emitting `state` at 50 Hz instead of going silent. The post-reset state
    # is otherwise a ONE-SHOT message, which forces every consumer to buffer it
    # in case it arrives before the matching reset_event — drop it and both
    # sides stall (sonic waits for a state, we wait for its action). Repeating
    # makes the stream self-healing: a dropped frame is replaced in 20 ms.
    # Seeded one period out: the pre-loop send_robot_state() above already
    # covers t=0, and each reset re-arms it the same way.
    next_frozen_state_t = time.perf_counter() + 0.02
    frozen_since: float | None = None   # stuck-frozen alarm (see the else branch)
    frozen_alarm_drops = 0
    running = True
    # The env holds ~230k long-lived Python objects (scene, taxonomy, regions), and every
    # gen2 collection walked all of them: 54-60 ms on the workstation, more on a laptop,
    # inside the 1 kHz loop. Frozen here and after each reset, they are skipped by the
    # collector; per-frame garbage is still collected as before.
    gc.collect()
    gc.freeze()
    # Time spent in the collector, for the hitch line below.
    gc_ms = [0.0, 0]
    _gc_t = [0.0]

    def _gc_cb(phase, gc_info):
        if phase == "start":
            _gc_t[0] = time.perf_counter()
        else:
            gc_ms[0] += (time.perf_counter() - _gc_t[0]) * 1e3
            gc_ms[1] += int(gc_info.get("generation", 0) == 2)

    gc.callbacks.append(_gc_cb)
    #: One loop iteration is ~1 ms (a few at the 50 Hz boundary). Anything this long is a
    #: visible freeze for the operator, so it is reported on its own line, as it happens,
    #: rather than averaged into the 2 s rate line where 300 ms disappears.
    HITCH_MS = float(os.environ.get("SIM_HITCH_MS", "40"))
    print("[sim_1k_physics] entering self-paced 1000 Hz loop (try_recv inputs)", flush=True)
    while running:
        _it0 = time.perf_counter()
        _acc0 = (acc_substep, acc_boundary, acc_send, gc_ms[0], gc_ms[1])
        # ---- 1. Drain all pending Dora inputs (non-blocking) ----
        while True:
            event = node.try_recv()
            if event is None:
                break
            etype = event["type"]
            if etype == "STOP":
                running = False
                break
            if etype != "INPUT":
                continue
            eid = event["id"]
            if coordinated_pause and eid == "pause_request":
                pause.request(read_json(event))
                advance_pause()  # stop before considering another substep/control
                continue
            if coordinated_pause and eid.startswith("pause_ack_"):
                ack = read_json(event)
                if ack.get("node") == eid.removeprefix("pause_ack_"):
                    pause.acknowledge(ack)
                continue
            if eid == "control_bundle":
                try:
                    command = control_bundle(**read_json(event))
                except (ValueError, TypeError, KeyError) as exc:
                    print(f"[sim_1k_physics] rejected control bundle: {exc}", flush=True)
                    continue
                if command["generation"] != reset_generation:
                    stale_control_drops += 1
                    if stale_drop_reported_generation != reset_generation:
                        print(f"[sim_1k_physics] dropped stale control bundle "
                              f"generation={command['generation']} current={reset_generation}", flush=True)
                        stale_drop_reported_generation = reset_generation
                    continue
                if (command["run_epoch"] != pause.run_epoch
                        or command["control_idx"] <= last_control_index
                        or (coordinated_pause and (pause.frozen or pause.want_paused))):
                    continue
                pending_control = command
                last_control_index = command["control_idx"]
                have_action = True
                continue
            if eid == "cycle_tick":
                cycle_tick_pending = True
                continue
            if eid == "render_ready":
                env.resend_parts()
                continue
            # Controller axis-click and viewer SPACE. dora binds one input name to one
            # output, hence two edges; nothing downstream tells them apart.
            if eid in ("reset_request", "reset_request_kbd"):
                external_reset_pending = True
                print("[sim_1k_physics] reset_request received from teleop_source", flush=True)
        if not running:
            break

        if coordinated_pause:
            advance_pause()
            if pause.frozen and not external_reset_pending:
                substep_freq.reset_window()
                cycle_tick_pending = False
                time.sleep(0.001)
                continue

        # ---- 2. One physics substep. Frozen at the reset pose (no mj_step) until
        #         the policy sends its first action, and again after each reset. ----
        at_boundary = False
        if have_action and not external_reset_pending:
            frozen_since = None   # unfrozen — disarm the stuck-frozen alarm
            # Ticks queue at most one cycle: a tick burst after a stall closes one.
            at_boundary, cycle_tick_pending = cycle_tick_pending, False
            _t = time.perf_counter()
            command = pending_control if pending_control is not None else applied_control
            _substep(command["action_body"], command["hand_left"],
                     command["hand_right"], command["neck"])
            applied_control = command
            pending_control = None
            acc_substep += time.perf_counter() - _t
            substep_count += 1
            substep_freq.tick(extra=_breakdown)
            steps_since_boundary = 0 if at_boundary else steps_since_boundary + 1
            # 1 kHz is the ceiling, so 5 cycles of substeps is >= 100 ms with no tick.
            if (steps_since_boundary >= 5 * SUBSTEPS_PER_CYCLE
                    and time.monotonic() - tick_warned >= 5):
                print("[sim_1k_physics] WARNING: no cycle_tick for "
                      f"{steps_since_boundary} substeps — is dora/timer/millis/20 "
                      "wired to sim_1k/cycle_tick? No snapshots or task checks run "
                      "without it", flush=True)
                tick_warned = time.monotonic()
        elif not external_reset_pending:
            # Physics frozen (no substep this iteration) — drop the in-progress
            # window so the frozen gap isn't averaged into the next one.
            substep_freq.reset_window()
            # A tick that lands while frozen must not close a cycle with no
            # substeps in it; the first cycle starts at the next tick.
            cycle_tick_pending = False
            steps_since_boundary = 0
            # Refresh SONIC feedback without advancing physics or recording a row.
            # Frozen intervals have no cycle boundaries, so exclude them from acc_send.
            _now = time.perf_counter()
            if _now >= next_frozen_state_t:
                send_robot_state()
                next_frozen_state_t = _now + 0.02
            # Stuck-frozen alarm. Normally we unfreeze within 1-2 sonic ticks.
            # Staying frozen while controls keep arriving and being REJECTED means
            # sonic's generation is stuck behind ours (e.g. a lost reset_event) —
            # it is then ticking open-loop at 50 Hz on an unchanging state, which
            # the recurrent policy INTEGRATES (the historical drift bug). Silent
            # today: "dropped stale control" prints only once per generation.
            if frozen_since is None:
                frozen_since = _now
            elif (_now - frozen_since >= 1.0
                    and stale_control_drops > frozen_alarm_drops):
                print(
                    "[sim_1k_physics] WARNING: frozen "
                    f"{_now - frozen_since:.1f} s while rejecting controls "
                    f"(stale_control_drops={stale_control_drops}, "
                    f"current={reset_generation}) — downstream generation is "
                    "stuck; the policy may be integrating open-loop",
                    flush=True,
                )
                frozen_alarm_drops = stale_control_drops
                frozen_since = _now


        # Boundary steps send their state immediately after the snapshot.
        if have_action and not at_boundary and not external_reset_pending:
            _t = time.perf_counter()
            send_robot_state()
            acc_send += time.perf_counter() - _t

        if at_boundary:
            # ---- 50 Hz boundary (first substep after a cycle_tick) ----
            _tb = time.perf_counter()
            _cloth_watch(env)
            if _DEBUG_SPLIT_AT and tick_in_episode >= _DEBUG_SPLIT_AT[0]:
                _DEBUG_SPLIT_AT.pop(0)
                _debug_force_split(env)
            terminated, info = env.complete_cycle(
                applied_hands=(applied_control["hand_left"], applied_control["hand_right"]))
            tick_in_episode += 1

            # Heartbeat plus an immediate line on change. The heartbeat is there because a
            # silent log cannot distinguish "stuck on step 2" from "the node died"; the
            # change line is there because a `seq` regressing can fall between heartbeats.
            _stage = int(info.get("stage", 0)) if info else 0
            _now = time.monotonic()
            _moved = _stage != prev_stage
            if _moved or _now - last_goal_print >= LOG_INTERVAL_S:
                _label = (goal_steps[_stage] if 0 <= _stage < len(goal_steps)
                          else "(all done)" if goal_steps else "?")
                # A counted multi-object step renders to ~800 characters per heartbeat;
                # the full list is already printed once at reset.
                if len(_label) > GOAL_LABEL_MAX:
                    _label = _label[:GOAL_LABEL_MAX - 1] + "…"
                _mark = ("->" if _stage > prev_stage else "<-") if _moved else " ·"
                _prog = float(info.get("progress", 0.0)) if info else 0.0
                print(f"[sim_1k_physics] sub-goal {_mark} {_stage}/{len(goal_steps)}"
                      f" ({_prog:.0%})  {_label}", flush=True)
                prev_stage = _stage
                last_goal_print = _now

            if full_part_cycles_left:
                env.resend_parts()
                full_part_cycles_left -= 1
            send_boundary_observation()
            acc_boundary += time.perf_counter() - _tb

            ending = termination.decide(tick_in_episode, terminated, info,
                                        active_clock.now(time.monotonic()), external_reset_pending)
            if ending.armed_hold:
                print(
                    f"[sim_1k_physics] goal success — holding "
                    f"{termination.policy.success_hold_s:.1f}s before reset",
                    flush=True,
                )
            boundaries_since_print += 1
            cycle_count += 1

        if external_reset_pending:
            ending = termination.decide(tick_in_episode, False, info,
                                        active_clock.now(time.monotonic()), True)
        if (at_boundary or external_reset_pending) and ending.should_reset:
            reason, detail = ending.reason, ending.detail
            external_reset_pending = False
            if reason == "success":
                success_count += 1
            print(
                f"[sim_1k_physics] episode {episode_count} ended after "
                f"{tick_in_episode} cycles (reason={reason}"
                f"{' — ' + detail if detail else ''}); resetting "
                f"(successes={success_count})",
                flush=True,
            )
            # The NEXT episode's texture-set draw rides the reset_event: the
            # renderer re-skins in place, and the recorder adopts it AFTER
            # stamping the closing episode with the map it opened under. Lives
            # here — the one block both reset paths share — not in a branch.
            next_texture_sets = assign_texture_sets(
                env.seed, episode_count + 1, texture_counts)
            if next_texture_sets:
                print(
                    f"[sim_1k_physics] texture sets for episode "
                    f"{episode_count + 1} (seed {env.seed}): "
                    + ", ".join(f"{c}={i}"
                                for c, i in sorted(next_texture_sets.items())),
                    flush=True,
                )
            node.send_output(
                "reset_event",
                pa.array([reset_generation, tick_in_episode], type=pa.int64()),
                metadata={
                    "episode": str(episode_count),
                    "layout_seed": str(env.seed),
                    "goal_hold_ticks": str(env.evaluator.config.goal_hold_ticks),
                    "control_hz": str(env.evaluator.config.tick_hz),
                    "physics_hz": str(round(1 / env.sim_dt)),
                    "reason": reason,
                    "next_generation": str(reset_generation + 1),
                    "texture_sets": json.dumps(next_texture_sets, sort_keys=True),
                },
            )
            env.reset()
            # env.reset() cleared the part baseline, so the report below is complete;
            # the next few boundaries repeat that in case this one is lost in transit.
            full_part_cycles_left = RESET_FULL_PART_CYCLES
            gc.collect()
            gc.freeze()
            # A fresh episode starts at stage 0 again; without this the announcement
            # would only reappear once the new episode got PAST the last one's stage.
            prev_stage = -1
            # This episode may have a different number of live steps than the last one.
            goal_steps = env.goal_steps()
            termination.reset()      # new episode: drop any leftover success hold
            tick_in_episode = 0
            episode_count += 1
            reset_generation += 1
            if coordinated_pause:
                pause.reset(reset_generation)
                active_clock.set_paused(False, time.monotonic())
                frozen_snapshot = None
            pending_control = applied_control = None
            last_control_index = -1
            stale_drop_reported_generation = None
            substep_count = 0
            # Freeze at the reset pose until sonic_wbc sends a fresh
            # post-reset action (it resets its policy off reset_event first).
            have_action = False
            # Re-emit post-reset objects before robot state so the renderer
            # never pairs a fresh reset pose with stale pre-reset objects.
            info = None
            # Re-emit the post-reset robot state so sonic_wbc re-anchors
            # against the fresh upright pose. Re-arm the frozen-state
            # throttle so the loop doesn't immediately emit a duplicate.
            send_boundary_observation()
            next_frozen_state_t = time.perf_counter() + 0.02


        _it_ms = (time.perf_counter() - _it0) * 1e3
        if _it_ms > HITCH_MS:
            _d = [max(0.0, a - b) for a, b in zip(
                (acc_substep, acc_boundary, acc_send), _acc0[:3])]
            _g = gc_ms[0] - _acc0[3]
            # GC runs inside whichever stage allocated, so it is a share of those, not
            # an extra stage.
            print(f"[sim_1k_physics] HITCH {_it_ms:.0f} ms in one loop iteration: "
                  f"physics {_d[0] * 1e3:.0f}, boundary {_d[1] * 1e3:.0f}, "
                  f"send {_d[2] * 1e3:.0f}, other {_it_ms - sum(_d) * 1e3:.0f} ms "
                  f"(of which gc {_g:.0f} ms, gen2 x{gc_ms[1] - _acc0[4]}); "
                  f"stage {prev_stage}, ncon {env.scene.data.ncon}, "
                  f"solver_iter {int(env.scene.data.solver_niter[0])}", flush=True)

        # ---- 3. Pace to 1 ms. The accumulator (next_t += period) self-corrects
        #         for sleep jitter; resync if we ever fall >10 ms behind. ----
        next_t += period
        dt = next_t - time.perf_counter()
        if dt > 0:
            _ts = time.perf_counter()
            time.sleep(dt)
            acc_sleep += time.perf_counter() - _ts
        elif dt < -0.01:
            next_t = time.perf_counter()  # fell >10 ms behind → resync, no burst

    print(
        f"[sim_1k_physics] exiting after {cycle_count} cycles "
        f"(stale_controls_dropped={stale_control_drops})",
        flush=True,
    )


if __name__ == "__main__":
    main()
