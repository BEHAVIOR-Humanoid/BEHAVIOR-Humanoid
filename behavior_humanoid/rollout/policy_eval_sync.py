#!/usr/bin/env python3
"""Synchronous MuJoCo evaluation of SONIC policies and direct joint controllers.

One loop iteration is one :meth:`BHDDLEnv.step` call.  The environment keeps
its 1 kHz MuJoCo substeps encapsulated behind that call, while the LeRobot
policy is scheduled logically against the environment's control frequency.
SONIC runs on every control tick and holds the latest high-level latent,
hand, and neck action between policy updates. Direct controllers supply all
four targets on every control tick without a decoder.

The evaluator intentionally has no real-time rate limiter.  The current task
environment measures its goal hold interval in simulation ticks, so completion
is independent of how quickly the process advances simulation.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import random
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np


# Make the package importable when this file is executed directly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
DEFAULT_RESULTS_DIR = _REPO_ROOT / "inference_sync_results"

from behavior_humanoid.config import (  # noqa: E402
    ensure_egl_env,
    setup_sim_imports,
    sonic_decoder_path,
)
from behavior_humanoid.rollout.policy_inference import (  # noqa: E402
    FractionalTickScheduler,
    _load_policy,
    _policy_action_queue_empty,
    _policy_description,
    infer_checkpoint_hz,
    resolve_checkpoint_dir,
    split_policy_action,
    state_103_to_policy_48,
)
from behavior_humanoid.recording.episode_video import ReplayVideoWriter  # noqa: E402
from behavior_humanoid.cli_args import positive_int as _positive_int  # noqa: E402


from behavior_humanoid.g1 import (
    STATE_ENV_KEY as _STATE_ENV_KEY, STATE_LAYOUT as _WIRE_LAYOUT)

EXPECTED_CONTROL_HZ = 50.0
#: LeRobot policies whose select_action, while their action queue is not empty, only pops the
#: next action and reads nothing of the observation. Diffusion is not one: it appends every
#: observation to its history, queued action or not.
QUEUE_POPPING_POLICIES = frozenset({"act", "pi05"})
#: The termination_reason of a trial that raised instead of finishing (Behavior-humanoid-policy's
#: rollout recorder returns such a row and the evaluation goes on). A crash says nothing about
#: the policy, so it is not an attempt: the metrics count it apart, and a rerun replaces it.
CRASHED = "exception"
DEFAULT_VIDEO_FPS = 50
#: Same layout as the wire, keyed the way `BHDDLEnv.get_pos()` names its fields.
STATE_LAYOUT = tuple((_STATE_ENV_KEY.get(n, n), d) for n, d in _WIRE_LAYOUT)


def flatten_robot_state(robot_state: dict[str, Any]) -> np.ndarray:
    """Flatten ``BHDDLEnv.get_pos()`` into the live flat-103 state layout."""
    parts: list[np.ndarray] = []
    for name, size in STATE_LAYOUT:
        if name not in robot_state:
            raise KeyError(f"robot state is missing {name!r}")
        value = np.asarray(robot_state[name], dtype=np.float32).reshape(-1)
        if value.shape != (size,):
            raise ValueError(
                f"robot state {name!r} must have shape ({size},), got {value.shape}"
            )
        parts.append(value)
    flat = np.concatenate(parts)
    if flat.shape != (103,):
        raise AssertionError(f"internal simulator state layout error: {flat.shape}")
    if not np.all(np.isfinite(flat)):
        raise ValueError("simulator state contains non-finite values")
    return flat


def _control_hz(sim_dt: float, decimation: int) -> float:
    control_hz = 1.0 / (sim_dt * decimation)
    if not math.isclose(
        control_hz, EXPECTED_CONTROL_HZ, rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ValueError(
            "synchronous policy evaluation requires one env.step() per 20 ms "
            f"control tick; environment reports {control_hz:g} Hz"
        )
    return control_hz


def simulation_timing(env: Any) -> tuple[float, int]:
    """Read timing from either the legacy env or the current PhysicsExecutor."""
    executor = getattr(env, "_executor", None)
    sim_dt_value = getattr(env, "sim_dt", None)
    if sim_dt_value is None and executor is not None:
        sim_dt_value = getattr(executor, "sim_dt", None)
    decimation_value = getattr(env, "sim_decimation", None)
    if decimation_value is None and executor is not None:
        decimation_value = getattr(executor, "decimation", None)

    try:
        sim_dt = float(sim_dt_value)
        decimation = int(decimation_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "environment does not expose valid simulation timing through "
            "sim_dt/sim_decimation or its PhysicsExecutor"
        ) from exc
    if not (math.isfinite(sim_dt) and sim_dt > 0 and decimation > 0):
        raise ValueError(
            f"invalid simulation timing: sim_dt={sim_dt!r}, decimation={decimation!r}"
        )
    return sim_dt, decimation


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


class OnnxDecoder:
    """Small ONNX callable matching the interface expected by SonicPolicy."""

    def __init__(self, path: Path, device: str):
        import onnxruntime as ort

        model_path = path.expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"SONIC decoder does not exist: {model_path}")

        providers: list[str] = ["CPUExecutionProvider"]
        provider_options: list[dict[str, Any]] = [{}]
        if device.startswith("cuda"):
            device_id = int(device.split(":", 1)[1]) if ":" in device else 0
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            provider_options = [{"device_id": device_id}, {}]
        self.session = ort.InferenceSession(
            str(model_path),
            providers=providers,
            provider_options=provider_options,
        )
        self.input_name = self.session.get_inputs()[0].name

    @property
    def providers(self) -> list[str]:
        return list(self.session.get_providers())

    def __call__(self, observation: Any):
        import torch

        if isinstance(observation, torch.Tensor):
            values = observation.detach().cpu().numpy()
        else:
            values = np.asarray(observation, dtype=np.float32)
        output = self.session.run(
            None, {self.input_name: np.asarray(values, dtype=np.float32)}
        )[0]
        return torch.from_numpy(np.asarray(output, dtype=np.float32))


#: The ego camera every policy sees. Wrist cameras (``observation.images.wrist_left`` /
#: ``wrist_right``) exist only on the D405 robot and are rendered by the Isaac evaluator.
LEFT_IMAGE_KEY = "observation.images.left"


def policy_image_keys(policy: Any) -> tuple[str, ...]:
    """The cameras a loaded runtime was trained on (ego only unless it says otherwise)."""
    keys = tuple(getattr(policy, "image_keys", None) or (LEFT_IMAGE_KEY,))
    if LEFT_IMAGE_KEY not in keys:
        raise ValueError(f"policy cameras {list(keys)} do not include {LEFT_IMAGE_KEY}")
    return keys


def _missing_renderer(*args):
    raise RuntimeError("Run bhp-infer to connect the Isaac renderer")


render_left_policy_image = render_policy_images = render_inference_video_frames = _missing_renderer


class LeRobotRuntime:
    """Loaded LeRobot checkpoint and its pre/postprocessors."""

    def __init__(self, model_dir: Path, device: str):
        import torch
        from lerobot.utils.control_utils import predict_action

        self.device_name = device
        self.torch = torch
        self.predict_action = predict_action
        (
            self.policy,
            self.preprocessor,
            self.postprocessor,
            self.config,
        ) = _load_policy(model_dir, device)
        # LeRobot takes every camera in the dataset as an input feature.
        self.image_keys = tuple(
            key for key in self.config.input_features if key.startswith("observation.images.")
        )

    @property
    def description(self) -> str:
        return _policy_description(self.config)

    def reset(self) -> None:
        self.policy.reset()

    def _pops_queued_action(self) -> bool:
        """Whether the next select_action only pops a queued action and nothing else reads the
        observation: QUEUE_POPPING_POLICIES, ACT without temporal ensembling (which predicts on
        every call), and no enabled relative-actions step, which caches each call's state for
        the postprocessor to add back to the action."""
        if self.config.type not in QUEUE_POPPING_POLICIES:
            return False
        if getattr(self.config, "temporal_ensemble_coeff", None) is not None:
            return False
        if any(type(step).__name__ == "RelativeActionsProcessorStep" and getattr(step, "enabled", False)
               for step in getattr(self.preprocessor, "steps", ())):
            return False
        return not _policy_action_queue_empty(self.policy)

    def select(
        self, image: np.ndarray | dict[str, np.ndarray], state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        images = image if isinstance(image, dict) else {LEFT_IMAGE_KEY: image}
        if sorted(images) != sorted(self.image_keys):
            # ACT/Diffusion would KeyError and pi0.5 would silently mask a missing camera.
            raise ValueError(
                f"checkpoint cameras {list(self.image_keys)} != supplied {sorted(images)}"
            )
        observation = {**images, "observation.state": state}
        fresh_chunk = _policy_action_queue_empty(self.policy)
        device = self.torch.device(self.device_name)
        use_amp = bool(getattr(self.config, "use_amp", False))
        with self.torch.inference_mode():
            if self._pops_queued_action():
                # predict_action's own steps minus the observation's preprocessing, which
                # nothing reads here (pi0.5: image tensors and prompt tokens).
                amp = device.type == "cuda" and use_amp
                with self.torch.autocast(device_type=device.type) if amp else nullcontext():
                    action = self.postprocessor(self.policy.select_action({}))
            else:
                action = self.predict_action(
                    observation,
                    self.policy,
                    device,
                    self.preprocessor,
                    self.postprocessor,
                    use_amp=use_amp,
                )
        if hasattr(action, "detach"):
            values = action.detach().cpu().numpy().reshape(-1)
        else:
            values = np.asarray(action, dtype=np.float32).reshape(-1)
        # split_policy_action performs the canonical dimensionality and finite checks.
        split_policy_action(values)
        return values.astype(np.float32, copy=False), fresh_chunk


def _safe_file_component(value: str) -> str:
    """Return a stable filesystem-safe component for evaluator artifacts."""
    sanitized = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in value
    ).strip("._")
    return sanitized or "task"


def inference_video_paths(
    output_dir: Path, task_name: str, trial_index: int
) -> tuple[Path, Path]:
    """Return the two deterministic video paths for one inference trial."""
    stem = f"inference_{_safe_file_component(task_name)}_trial_{trial_index:04d}"
    return (
        output_dir / f"{stem}_robot.mp4",
        output_dir / f"{stem}_third_person.mp4",
    )


def seed_everything(seed: int, torch_module: Any | None = None) -> None:
    """Seed every RNG used by BHDDL sampling and the policy runtime."""
    random.seed(seed)
    np.random.seed(seed)
    if torch_module is None:
        return
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)
    cudnn = getattr(getattr(torch_module, "backends", None), "cudnn", None)
    if cudnn is not None:
        cudnn.benchmark = False
        cudnn.deterministic = True


def reset_trial_state(
    env: Any,
    high_level_policy: LeRobotRuntime,
    sonic_policy: Any,
    scheduler: FractionalTickScheduler,
    *,
    seed: int,
) -> None:
    """Reset simulator, policy histories, scheduler phase, and cached success state."""
    seed_everything(seed, high_level_policy.torch)
    # TaskEnv uses its own deterministic RngPair instead of the process-global
    # random/NumPy generators. Rebuild it for each trial so ``seed + i`` still
    # controls scene variants and predicate sampling after the BHDDL refactor.
    rng = getattr(env, "_rng", None)
    rng_factory = getattr(type(rng), "from_seed", None) if rng is not None else None
    if callable(getattr(env, "seed_layout", None)):
        env.seed_layout(seed)
    elif callable(rng_factory):
        env._rng = rng_factory(seed)
    env.reset()
    reset_trial = getattr(high_level_policy, "reset_trial", None)
    if reset_trial is None:
        high_level_policy.reset()
    else:
        reset_trial(env, seed)
    if sonic_policy is not None:
        sonic_policy.reset()
    scheduler.reset()


def _task_sequence_sizes(env: Any) -> list[int]:
    """Collect Sequence sizes while guarding BHDDL's scalar stage contract."""

    sizes: list[int] = []
    seen: set[int] = set()

    def visit(expression: Any) -> None:
        expression_id = id(expression)
        if expression_id in seen:
            return
        seen.add(expression_id)
        if expression.__class__.__name__ == "Sequence":
            sizes.append(len(getattr(expression, "live_children", getattr(expression, "children", ()))))
        for child in getattr(expression, "children", ()):
            children = child if isinstance(child, list) else (child,)
            for subexpression in children:
                visit(subexpression)

    legacy_task = getattr(env, "bhddl_task", None)
    if legacy_task is not None:
        conditions = getattr(legacy_task, "goal_conditions", ()) or ()
    else:
        evaluator = getattr(env, "_evaluator", None)
        conditions = getattr(evaluator, "_goal_conditions", ()) or ()
    for condition in conditions:
        visit(condition)
    return sizes


def total_stage_count(env: Any) -> int:
    """Return the number of ordered BHDDL substages exposed by this task."""
    sizes = _task_sequence_sizes(env)
    if len(sizes) > 1:
        task_name = getattr(env, "bhddl_activity", "<unknown>")
        raise ValueError(
            f"task {task_name!r} contains {len(sizes)} Sequence expressions, "
            "but BHDDL exposes only one scalar stage/progress value"
        )
    # A non-Sequence goal is one binary stage rather than a zero-stage task.
    return sizes[0] if sizes else 1


def _failure_status(env: Any) -> tuple[bool, str]:
    if hasattr(env, "_last_failed"):
        return bool(env._last_failed), str(getattr(env, "_last_reason", "") or "")
    cached = getattr(env, "_cached_failure", (False, ""))
    try:
        failed, reason = cached
    except (TypeError, ValueError):
        return False, ""
    return bool(failed), str(reason or "")


def _task_evaluator_config(env: Any) -> tuple[Any | None, Any | None]:
    evaluator = getattr(env, "evaluator", None)
    if evaluator is not None and hasattr(evaluator, "config"):
        return evaluator, evaluator.config
    evaluator = getattr(env, "_evaluator", None)
    return evaluator, getattr(evaluator, "_config", None)


def goal_hold_seconds_from_env(env: Any) -> float:
    """Return the effective goal hold for legacy and tick-based task evaluators."""
    _evaluator, config = _task_evaluator_config(env)
    if config is not None and hasattr(config, "goal_hold_ticks"):
        tick_hz = _finite_float(getattr(config, "tick_hz", EXPECTED_CONTROL_HZ))
        ticks = int(getattr(config, "goal_hold_ticks"))
        if tick_hz <= 0 or ticks < 0:
            raise ValueError(
                f"invalid task evaluator goal hold: ticks={ticks}, tick_hz={tick_hz}"
            )
        return ticks / tick_hz
    return float(getattr(env, "goal_success_hold_seconds", 0.0))


def configure_goal_hold(
    env: Any, requested_seconds: float | None, control_hz: float
) -> float:
    """Configure goal hold using the current tick API or the legacy seconds API."""
    if requested_seconds is None:
        return goal_hold_seconds_from_env(env)
    seconds = float(requested_seconds)
    if not (math.isfinite(seconds) and seconds >= 0):
        raise ValueError("goal hold duration must be a finite non-negative number")

    evaluator, config = _task_evaluator_config(env)
    if config is not None and hasattr(config, "goal_hold_ticks"):
        # Tick-based holds cannot represent fractions of a control tick. Round
        # upward so the effective hold is never shorter than the CLI request.
        goal_hold_ticks = int(math.ceil(seconds * control_hz - 1e-12))
        tick_hz = getattr(config, "tick_hz", None)
        if tick_hz is not None and not math.isclose(
            float(tick_hz), control_hz, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError(
                "task evaluator tick rate does not match environment control rate: "
                f"{float(tick_hz):g} Hz != {control_hz:g} Hz"
            )
        if callable(getattr(evaluator, "set_goal_hold_ticks", None)):
            evaluator.set_goal_hold_ticks(goal_hold_ticks)
        else:
            evaluator._config = replace(config, goal_hold_ticks=goal_hold_ticks)
        return goal_hold_seconds_from_env(env)

    env.goal_success_hold_seconds = seconds
    return seconds


ITEM_COMPLETION_MILESTONES = {
    "checkout_grocery_at_checkout_counter": ("groceries", {3: (3,), 6: (3, 6), 9: (3, 6, 9)}),
    "clean_up_desktop": ("trash items", {4: (4,), 8: (4, 8), 12: (4, 8, 12)}),
    "collect_folders_into_box": ("folders", {2: (2,), 4: (2, 4), 6: (2, 4, 6)}),
    "pour_trash_from_trash_bin_into_trash_cart": ("bins", {10: (4, 7, 10)}),
    "load_grocery_from_storage_to_freezer_shelf": ("cartons", {8: (8,), 12: (10, 12)}),
}


def item_completion(task_name: str, total_stages: int, max_stage: int) -> dict[str, Any]:
    """Return completed/required repeated units, or unknown for an unsupported layout.

    The denominator comes from this trial's live stage count. A changed task
    layout must get an explicit milestone mapping; never guess from a maximum.
    """
    definition = ITEM_COMPLETION_MILESTONES.get(task_name)
    if definition is None:
        return {}
    unit, layouts = definition
    milestones = layouts.get(total_stages)
    known = milestones is not None and 0 <= max_stage <= total_stages
    return {
        "item_unit": unit,
        "completed_items": sum(max_stage >= stage for stage in milestones) if known else None,
        "required_items": len(milestones) if known else None,
    }


def _decode_body(sonic_policy, latent, robot_state, tick):
    import torch

    sonic_policy.set_tokens(latent)
    sonic_observation = sonic_policy.compute_observation(robot_state)
    with torch.inference_mode():
        raw_body_action = sonic_policy(
            torch.from_numpy(sonic_observation[None]).float()
        )
    if hasattr(raw_body_action, "detach"):
        raw_values = raw_body_action[0].detach().cpu().numpy()
    else:
        raw_values = np.asarray(raw_body_action)[0]
    body_action = np.asarray(
        sonic_policy.process_action(raw_values), dtype=np.float32
    )
    if body_action.shape != (29,) or not np.all(np.isfinite(body_action)):
        raise ValueError(
            "SONIC produced invalid body action at control tick "
            f"{tick}: expected finite shape (29,), got shape={body_action.shape}"
        )
    return body_action


def run_trial(
    env: Any,
    high_level_policy: LeRobotRuntime,
    sonic_policy: Any,
    scheduler: FractionalTickScheduler,
    *,
    task_name: str,
    trial_index: int,
    seed: int,
    max_ticks: int,
    video_paths: tuple[Path, Path] | None = None,
    video_fps: int = DEFAULT_VIDEO_FPS,
) -> dict[str, Any]:
    """Run one trial. With no SONIC decoder the controller supplies targets at 50 Hz."""

    video_writers: tuple[ReplayVideoWriter, ReplayVideoWriter] | None = None
    if video_paths is not None:
        robot_path, third_person_path = video_paths
        video_writers = (
            ReplayVideoWriter(robot_path, fps=video_fps, camera="robot_stereo"),
            ReplayVideoWriter(
                third_person_path,
                fps=video_fps,
                camera="third_person_follow_camera",
            ),
        )

    def append_video_state() -> None:
        if video_writers is None:
            return
        robot_frame, third_person_frame = render_inference_video_frames(env)
        video_writers[0].append(robot_frame)
        video_writers[1].append(third_person_frame)

    try:
        reset_trial_state(
            env,
            high_level_policy,
            sonic_policy,
            scheduler,
            seed=seed,
        )
        image_keys = policy_image_keys(high_level_policy)
        sim_started = float(env.data.time)
        wall_started = time.perf_counter()
        trial_stage_count = total_stage_count(env)

        held = None

        success = False
        termination_reason = "max_ticks"
        final_stage = 0
        max_stage = 0
        final_progress = 0.0
        max_progress = 0.0
        policy_updates = 0
        fresh_policy_chunks = 0
        ticks = 0
        final_goal_success_raw = False

        # Frame zero is the freshly reset state. Each subsequent frame is
        # captured immediately after env.step(), before terminal checks.
        append_video_state()
        for _tick in range(max_ticks):
            robot_state = env.get_pos()
            if scheduler.due():
                if image_keys == (LEFT_IMAGE_KEY,):
                    image = render_left_policy_image(env)
                else:
                    image = render_policy_images(env, image_keys)
                policy_state = state_103_to_policy_48(flatten_robot_state(robot_state))
                if sonic_policy is None:
                    held, fresh_chunk = high_level_policy.select(image, policy_state, robot_state)
                else:
                    action, fresh_chunk = high_level_policy.select(image, policy_state)
                    held = split_policy_action(action)
                policy_updates += 1
                fresh_policy_chunks += int(fresh_chunk)

            if held is None:
                raise RuntimeError(
                    "policy scheduler did not produce an action on its first tick"
                )

            body, left_hand, right_hand, neck = held
            if sonic_policy is not None:
                body = _decode_body(sonic_policy, body, robot_state, _tick)
            env_terminated, info = env.step(body, left_hand, right_hand, neck)
            ticks += 1
            append_video_state()
            info = info or {}
            final_stage = int(info.get("stage", 0) or 0)
            final_progress = _finite_float(info.get("progress", 0.0))
            final_goal_success_raw = bool(info.get("goal_success_raw", False))
            # BHDDL reports [] for stage/progress on non-Sequence goals. Reaching
            # their raw predicate still counts as reaching their sole substage,
            # even if the continuous success hold has not completed yet.
            if trial_stage_count == 1 and final_goal_success_raw:
                final_stage = max(final_stage, 1)
            max_stage = max(max_stage, final_stage)
            max_progress = max(max_progress, final_progress)

            success = bool(info.get("success", False))
            if success:
                # Non-Sequence BHDDL goals report an empty stage/progress value.
                # Normalize completed tasks to their final stage in all cases.
                final_stage = max(final_stage, trial_stage_count)
                max_stage = max(max_stage, final_stage)
                final_progress = max(final_progress, 1.0)
                max_progress = max(max_progress, final_progress)
                termination_reason = "goal_success"
                break
            if env_terminated:
                failed, failure_reason = _failure_status(env)
                termination_reason = (
                    failure_reason
                    if failed and failure_reason
                    else "environment_terminated"
                )
                break

        videos = None
        if video_writers is not None:
            videos = {
                "robot": video_writers[0].close(),
                "third_person": video_writers[1].close(),
            }
        simulated_seconds = max(0.0, float(env.data.time) - sim_started)
    except BaseException:
        if video_writers is not None:
            for writer in video_writers:
                try:
                    writer.abort()
                except BaseException:
                    # Preserve the trial/encoding exception while still giving
                    # the other writer a chance to remove its temporary file.
                    pass
        raise

    return {
        "episode": f"{task_name}/trial_{trial_index:04d}",
        "task": task_name,
        "trial_index": int(trial_index),
        "seed": int(seed),
        "success": bool(success),
        "success_rate": 1.0 if success else 0.0,
        "termination_reason": termination_reason,
        "ticks": int(ticks),
        "simulated_seconds": float(simulated_seconds),
        "wall_seconds": float(time.perf_counter() - wall_started),
        "policy_updates": int(policy_updates),
        "fresh_policy_chunks": int(fresh_policy_chunks),
        "sonic_updates": ticks if sonic_policy is not None else 0,
        "final_stage": int(final_stage),
        "max_stage": int(max_stage),
        "total_stages": int(trial_stage_count),
        **item_completion(task_name, trial_stage_count, max_stage),
        "final_progress": float(final_progress),
        "max_progress": float(max_progress),
        "final_goal_success_raw": final_goal_success_raw,
        "goal_hold_required_seconds": goal_hold_seconds_from_env(env),
        "videos": videos,
    }


def _stage_reach_rates(
    trials: Sequence[dict[str, Any]], stage_count: int
) -> list[dict[str, Any]]:
    from behavior_humanoid.metrics import stage_rates

    rows = ((int(t.get("total_stages", stage_count)), int(t.get("max_stage", 0))) for t in trials)
    return [
        {"stage": stage, "reached_attempts": reached, "total_attempts": attempts,
         "not_applicable_attempts": len(trials) - attempts, "reach_rate": rate}
        for stage, reached, attempts, rate in stage_rates(rows, stage_count)
    ]


def build_metrics(
    trials: Sequence[dict[str, Any]],
    *,
    task_name: str,
    total_stages: int,
    config: dict[str, Any],
    video: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build machine-readable aggregate, per-task, and per-episode metrics.

    Every trial is listed under ``episodes``; the summary covers the finished ones, and counts
    the CRASHED ones in ``crashed`` / ``crashed_trials``.
    """
    all_episodes = [dict(trial) for trial in trials]
    for episode in all_episodes:
        if "total_stages" in episode:
            episode.update(item_completion(task_name, int(episode["total_stages"]), int(episode["max_stage"])))
    crashed = [e for e in all_episodes if e["termination_reason"] == CRASHED]
    episodes = [e for e in all_episodes if e["termination_reason"] != CRASHED]
    attempts = len(episodes)
    successes = sum(int(episode["success"]) for episode in episodes)
    success_rate = successes / attempts if attempts else 0.0
    # Counts belong to reset layouts, not to the task's unfiltered goal tree.
    stage_counts = [int(episode.get("total_stages", total_stages)) for episode in episodes]
    total_stages = max(stage_counts, default=total_stages)
    stage_rates = _stage_reach_rates(episodes, total_stages)
    reasons = Counter(str(episode["termination_reason"]) for episode in episodes)

    def mean(key: str) -> float:
        if not episodes:
            return 0.0
        return sum(_finite_float(episode.get(key, 0.0)) for episode in episodes) / attempts

    summary = {
        "attempts": attempts,
        "successes": successes,
        "success_rate": success_rate,
        "mean_ticks": mean("ticks"),
        "mean_simulated_seconds": mean("simulated_seconds"),
        "mean_final_stage": mean("final_stage"),
        "mean_final_progress": mean("final_progress"),
        "max_stage_any": max((int(e["max_stage"]) for e in episodes), default=0),
        "total_stages": int(total_stages),
        "stage_count_range": [min(stage_counts, default=total_stages), total_stages],
        "stage_rate_denominator": "trials_where_stage_exists",
        "stage_reach_rates": stage_rates,
        "termination_reasons": dict(sorted(reasons.items())),
        "crashed": len(crashed),
        "crashed_trials": [int(e["trial_index"]) for e in crashed],
    }
    if task_name in ITEM_COMPLETION_MILESTONES:
        known = bool(episodes) and all(
            episode.get("completed_items") is not None and episode.get("required_items") is not None
            for episode in episodes
        )
        completed = sum(episode["completed_items"] for episode in episodes) if known else None
        required = sum(episode["required_items"] for episode in episodes) if known else None
        summary.update(item_unit=ITEM_COMPLETION_MILESTONES[task_name][0],
                       completed_items=completed, required_items=required,
                       item_completion_rate=completed / required if required else None)
    task_summary = {"task": task_name, **summary}
    return {
        "schema_version": 2,
        "evaluator": "policy_eval_sync",
        "config": config,
        "video": dict(video) if video is not None else {
            "enabled": False,
            "fps": None,
            "views": [],
            "videos_per_trial": 0,
        },
        "aggregate": {"tasks": 1, "episodes": attempts, **summary},
        "tasks": [task_summary],
        "episodes": all_episodes,
    }


def write_summary_svg(
    path: Path,
    trials: Sequence[dict[str, Any]],
    *,
    task_name: str,
    total_stages: int,
    checkpoint: str | Path | None = None,
    policy_description: str | None = None,
) -> None:
    """Write a task-grouped SVG table of rollout results."""
    count = len(trials)
    show_items = task_name in ITEM_COMPLETION_MILESTONES
    width = 1320 if show_items else 1180
    row_height = 54
    table_top = 144
    displayed_rows = count + 1
    height = max(220, table_top + 42 + displayed_rows * row_height + 30)
    finished = [t for t in trials if t.get("termination_reason") != CRASHED]
    successes = sum(int(t["success"]) for t in finished)
    crashed_note = f" · {count - len(finished)} crashed, not counted" if len(finished) < count else ""
    if checkpoint:
        checkpoint_path = Path(str(checkpoint))
        if checkpoint_path.name == "pretrained_model":
            checkpoint_path = checkpoint_path.parent
        checkpoint_text = "/".join(checkpoint_path.parts[-2:])
    else:
        checkpoint_text = "not recorded"
    policy_text = policy_description or "not recorded"

    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f1115"/>',
        '<style>text{font-family:system-ui,sans-serif;fill:#e6e8ee}'
        '.muted{fill:#9aa3b2}.header{fill:#171a21}.rowA{fill:#12151b}'
        '.rowB{fill:#171a21}.group{fill:#222733}.track{fill:#303641}</style>',
        '<text x="28" y="38" font-size="22">Per-trial synchronous policy evaluation</text>',
        f'<text x="28" y="64" class="muted" font-size="13">Checkpoint: '
        f'<title>{esc(checkpoint_text)}</title>{esc(checkpoint_text)}</text>',
        f'<text x="28" y="86" class="muted" font-size="13">Policy: '
        f'<title>{esc(policy_text)}</title>{esc(policy_text)}</text>',
        f'<text x="28" y="112" class="muted" font-size="14">'
        f'{successes}/{len(finished)} trials successful{crashed_note}</text>',
        f'<rect x="24" y="{table_top}" width="{width - 48}" height="42" rx="5" class="header"/>',
        f'<text x="42" y="{table_top + 27}" class="muted" font-size="13">TASK / TRIAL</text>',
        f'<text x="570" y="{table_top + 27}" class="muted" font-size="13">TERMINATION</text>',
        f'<text x="870" y="{table_top + 27}" class="muted" font-size="13">SUCCESS</text>',
        f'<text x="980" y="{table_top + 27}" class="muted" font-size="13">SUBSTAGES</text>',
        f'<rect x="24" y="{table_top + 46}" width="{width - 48}" height="48" rx="4" class="group"/>',
        f'<text x="42" y="{table_top + 76}" font-size="13" font-weight="600">'
        f'<title>{esc(task_name)}</title>{esc(task_name)}</text>',
    ]

    if show_items:
        parts.append(f'<text x="1190" y="{table_top + 27}" class="muted" font-size="13">ITEMS</text>')

    for index, trial in enumerate(trials):
        row_y = table_top + 46 + (index + 1) * row_height
        row_class = "rowA" if index % 2 == 0 else "rowB"
        episode_name = Path(str(trial.get("episode", f"trial_{index:04d}"))).name
        termination = str(trial.get("termination_reason", ""))
        display_termination = (
            termination if len(termination) <= 34 else termination[:33] + "…"
        )
        successful = bool(trial["success"])
        success_text = "crashed" if termination == CRASHED else str(successful)
        success_color = "#9aa3b2" if termination == CRASHED else "#5ed3a3" if successful else "#ff7a7a"
        stages = max(0, int(trial.get("total_stages", total_stages)))
        completed_stages = min(stages, max(0, int(trial["max_stage"])))
        stage_fraction = f"{completed_stages}/{stages}"
        stage_ratio = completed_stages / stages if stages else 0.0
        track_x, track_width = 980, 128
        parts.extend(
            [
                f'<rect x="24" y="{row_y}" width="{width - 48}" height="48" rx="4" class="{row_class}"/>',
                f'<text x="62" y="{row_y + 30}" font-size="13">↳ {esc(episode_name)}</text>',
                f'<text x="570" y="{row_y + 30}" font-size="13"><title>{esc(termination)}</title>{esc(display_termination)}</text>',
                f'<rect x="866" y="{row_y + 11}" width="72" height="28" rx="14" fill="{success_color}" opacity="0.18"/>',
                f'<text x="902" y="{row_y + 30}" text-anchor="middle" font-size="13" fill="{success_color}" style="fill:{success_color}">{success_text}</text>',
                f'<rect x="{track_x}" y="{row_y + 16}" width="{track_width}" height="16" rx="8" class="track"/>',
                f'<rect x="{track_x}" y="{row_y + 16}" width="{track_width * stage_ratio:.2f}" height="16" rx="8" fill="#7cc4ff"/>',
                f'<text x="1138" y="{row_y + 30}" text-anchor="end" font-size="13">{stage_fraction}</text>',
            ]
        )
        if show_items:
            completed, required = trial.get("completed_items"), trial.get("required_items")
            fraction = f"{completed}/{required}" if completed is not None and required is not None else "—"
            parts.append(f'<text x="1218" y="{row_y + 30}" text-anchor="middle" font-size="14" '
                         f'class="item-count"><title>{esc(ITEM_COMPLETION_MILESTONES[task_name][0])} completed / required</title>{fraction}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_outputs(
    output_dir: Path,
    trials: Sequence[dict[str, Any]],
    *,
    task_name: str,
    total_stages: int,
    config: dict[str, Any],
    video: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metrics = build_metrics(
        trials,
        task_name=task_name,
        total_stages=total_stages,
        config=config,
        video=video,
    )
    metrics_path = output_dir / "metrics.json"
    temporary_path = output_dir / ".metrics.json.tmp"
    temporary_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(metrics_path)
    write_summary_svg(
        output_dir / "summary.svg",
        metrics["episodes"],
        task_name=task_name,
        total_stages=total_stages,
        checkpoint=config.get("checkpoint"),
        policy_description=config.get("policy_description"),
    )
    return metrics


def _nonnegative_float(value: str) -> float:
    result = float(value)
    if not (math.isfinite(result) and result >= 0):
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a LeRobot checkpoint through SONIC and BHDDL at its training rate.",
        allow_abbrev=False,
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--bhddl-activity", required=True)
    parser.add_argument(
        "--bhddl-problem",
        type=int,
        default=0,
        help="which problem<N>.bhddl of the activity to evaluate (default: 0)",
    )
    parser.add_argument("--n-tries", type=_positive_int, default=1)
    parser.add_argument("--max-ticks", type=_positive_int, default=2000)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"results directory (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--device",
        "--policy-device",
        dest="policy_device",
        default="cuda:0",
        help="device for the LeRobot checkpoint (default: cuda:0)",
    )
    parser.add_argument(
        "--sonic-device",
        default=None,
        help="ONNX device for SONIC; defaults to --device",
    )
    parser.add_argument("--decoder", type=Path, default=None, help="SONIC decoder ONNX")
    parser.add_argument("--seed", type=int, default=0, help="base seed; trial i uses seed+i")
    parser.add_argument(
        "--goal-hold-seconds",
        type=_nonnegative_float,
        default=None,
        help=(
            "continuous simulated-time goal hold, rounded up to a control tick; "
            "defaults to TaskEnv's setting"
        ),
    )
    video_group = parser.add_mutually_exclusive_group()
    video_group.add_argument(
        "--video",
        dest="video",
        action="store_true",
        help="record robot and third-person MP4s for every trial (default)",
    )
    video_group.add_argument(
        "--no-video",
        dest="video",
        action="store_false",
        help="run metrics-only evaluation without video renderers",
    )
    parser.set_defaults(video=True)
    parser.add_argument(
        "--video-fps",
        type=_positive_int,
        default=DEFAULT_VIDEO_FPS,
        help=f"recorded MP4 frame rate (default: {DEFAULT_VIDEO_FPS})",
    )
    return parser.parse_args(argv)


def _environment_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "init_mode": "bhddl",
        "bhddl_activity": args.bhddl_activity,
        "bhddl_problem": args.bhddl_problem,
        "seed": args.seed,
    }


def main(argv: Sequence[str] | None = None, *, runtime=None) -> int:
    args = parse_args(argv)
    if render_left_policy_image is _missing_renderer:
        _missing_renderer()
    if runtime is None:
        model_dir = resolve_checkpoint_dir(args.checkpoint)
        policy_hz = infer_checkpoint_hz(model_dir)
    else:
        model_dir = runtime.model_dir
        policy_hz = runtime.hz
    direct = runtime is not None and runtime.direct
    if direct and (args.decoder is not None or args.sonic_device is not None):
        raise ValueError("A direct controller does not use --decoder or --sonic-device")
    if not direct:
        decoder_path = (
            args.decoder.expanduser().resolve()
            if args.decoder is not None
            else Path(sonic_decoder_path()).expanduser().resolve()
        )
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    # Configure EGL and external imports before importing MuJoCo-backed modules.
    ensure_egl_env()
    setup_sim_imports()
    from behavior_humanoid.sim import BHDDLEnv

    requested_policy_device = args.policy_device
    requested_sonic_device = None if direct else (args.sonic_device or args.policy_device)
    policy_device = requested_policy_device
    sonic_device = requested_sonic_device
    if not direct:
        import torch
        from behavior_humanoid.sonic import SonicPolicy

    if not direct and not torch.cuda.is_available():
        if str(policy_device).startswith("cuda"):
            policy_device = "cpu"
        if str(sonic_device).startswith("cuda"):
            sonic_device = "cpu"
        if (
            policy_device != requested_policy_device
            or sonic_device != requested_sonic_device
        ):
            print(
                "[policy_eval_sync] CUDA is unavailable; using CPU for requested "
                "CUDA devices",
                flush=True,
            )

    env_kwargs = _environment_kwargs(args)

    print(
        f"[policy_eval_sync] loading task={args.bhddl_activity} "
        f"problem={args.bhddl_problem} checkpoint={model_dir}",
        flush=True,
    )
    # Scene composition/object binding can sample before the first explicit
    # env.reset(), so seed construction as well as each individual trial.
    seed_everything(args.seed)
    env = BHDDLEnv(**env_kwargs)
    try:
        sim_dt, sim_decimation = simulation_timing(env)
        control_hz = _control_hz(sim_dt, sim_decimation)
        scheduler = FractionalTickScheduler(policy_hz, control_hz)

        if runtime is None:
            high_level_policy = LeRobotRuntime(model_dir, policy_device)
        else:
            high_level_policy = runtime.load(device=policy_device)
        sonic_policy = None
        if not direct:
            decoder = OnnxDecoder(decoder_path, sonic_device)
            sonic_policy = SonicPolicy(
                decoder,
                env,
                device=sonic_device,
                encoder_wrapper=None,
                encoder_mode="latent",
            )
        stages = total_stage_count(env)
        goal_hold_seconds = configure_goal_hold(
            env, args.goal_hold_seconds, control_hz
        )

        # problem 0 keeps the historical video names.
        video_task = (args.bhddl_activity if args.bhddl_problem == 0
                      else f"{args.bhddl_activity}_problem{args.bhddl_problem}")
        from behavior_humanoid.recording.provenance import runtime_info
        config = {
            "runtime": runtime_info(),
            "checkpoint": str(model_dir),
            "bhddl_activity": args.bhddl_activity,
            "bhddl_problem": args.bhddl_problem,
            "n_tries_requested": args.n_tries,
            "max_ticks": args.max_ticks,
            "base_seed": args.seed,
            "policy_hz": policy_hz,
            "control_hz": control_hz,
            "control_dt_seconds": 1.0 / control_hz,
            "sim_dt_seconds": sim_dt,
            "sim_decimation": sim_decimation,
            "goal_hold_seconds": goal_hold_seconds,
            "policy_device": policy_device,
            "requested_policy_device": requested_policy_device,
            "policy_description": high_level_policy.description,
            "init_mode": "bhddl",
        }
        if not direct:
            config.update(
                sonic_device=sonic_device,
                requested_sonic_device=requested_sonic_device,
                sonic_decoder=str(decoder_path),
                sonic_encoder_mode="latent",
                onnx_providers=decoder.providers,
            )
        video_config = {
            "enabled": bool(args.video),
            "fps": int(args.video_fps) if args.video else None,
            "views": ["robot_stereo", "third_person_follow_camera"]
            if args.video
            else [],
            "videos_per_trial": 2 if args.video else 0,
            "frame_sequence": "initial_state_then_every_post_step_state",
        }
        print(
            f"[policy_eval_sync] ready · {high_level_policy.description} · "
            f"policy={policy_hz:g} Hz control={control_hz:g} Hz · stages={stages} · "
            f"goal_hold={goal_hold_seconds:g}s sim time · "
            f"video={'on' if args.video else 'off'}",
            flush=True,
        )

        trials: list[dict[str, Any]] = []
        for trial_index in range(args.n_tries):
            trial_seed = args.seed + trial_index
            print(
                f"[policy_eval_sync] trial {trial_index + 1}/{args.n_tries} "
                f"seed={trial_seed}",
                flush=True,
            )
            result = run_trial(
                env,
                high_level_policy,
                sonic_policy,
                scheduler,
                task_name=args.bhddl_activity,
                trial_index=trial_index,
                seed=trial_seed,
                max_ticks=args.max_ticks,
                video_paths=(
                    inference_video_paths(args.out, video_task, trial_index)
                    if args.video
                    else None
                ),
                video_fps=args.video_fps,
            )
            trials.append(result)
            # Preserve useful partial results if a later attempt is interrupted.
            write_outputs(
                args.out,
                trials,
                task_name=args.bhddl_activity,
                total_stages=stages,
                config=config,
                video=video_config,
            )
            print(
                f"[policy_eval_sync] trial {trial_index} · success={result['success']} "
                f"reason={result['termination_reason']} ticks={result['ticks']} "
                f"stage={result['max_stage']}/{result['total_stages']}",
                flush=True,
            )

        metrics = write_outputs(
            args.out,
            trials,
            task_name=args.bhddl_activity,
            total_stages=stages,
            config=config,
            video=video_config,
        )
        aggregate = metrics["aggregate"]
        print(
            f"[policy_eval_sync] complete · {aggregate['successes']}/"
            f"{aggregate['attempts']} successful "
            f"({aggregate['success_rate'] * 100:.1f}%) · {args.out}",
            flush=True,
        )
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
