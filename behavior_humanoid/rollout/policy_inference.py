"""Shared helpers for synchronous policy evaluation.

The policy reads body, hand and neck positions plus projected gravity (48 values).
Its 80 outputs encode the SONIC latent (64), each hand (7), and the neck (2).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from behavior_humanoid.g1 import STATE_DIM, STATE_SPAN

SIM_STATE_DIM = STATE_DIM
POLICY_STATE_DIM = 48
POLICY_ACTION_DIM = 80
DEFAULT_SCHEDULER_HZ = 50.0


def resolve_checkpoint_dir(path: str | os.PathLike[str]) -> Path:
    """Resolve either a LeRobot model directory or its checkpoint parent."""
    model_dir = Path(path).expanduser().resolve()
    if not (model_dir / "config.json").is_file():
        nested = model_dir / "pretrained_model"
        if (nested / "config.json").is_file():
            model_dir = nested
    required = (
        "config.json",
        "model.safetensors",
        "policy_preprocessor.json",
        "policy_postprocessor.json",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"invalid LeRobot checkpoint directory {model_dir}: missing {', '.join(missing)}"
        )
    return model_dir


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _recorded_hz(value: Any, source: Path) -> float:
    if type(value) not in (int, float) or not 0 < value <= DEFAULT_SCHEDULER_HZ:
        raise ValueError(
            f"Expected training FPS in (0, {DEFAULT_SCHEDULER_HZ:g}] Hz in {source}, got {value!r}"
        )
    return float(value)


def _normalizer_state_file(model_dir: Path) -> Path | None:
    config = _read_json(model_dir / "policy_preprocessor.json")
    for step in config.get("steps", []):
        if not isinstance(step, dict):
            continue
        if step.get("registry_name") != "normalizer_processor":
            continue
        state_file = step.get("state_file")
        if isinstance(state_file, str) and state_file:
            return model_dir / state_file
    return None


def infer_checkpoint_hz(model_dir: Path) -> float:
    """Read the saved dataset rate, or recover it from a legacy LeRobot checkpoint."""
    model_dir = resolve_checkpoint_dir(model_dir)
    snapshot = model_dir / "dataset_fps.json"
    if snapshot.exists():
        return _recorded_hz(_read_json(snapshot).get("fps"), snapshot)

    train_config = model_dir / "train_config.json"
    dataset = _read_json(train_config).get("dataset")
    if isinstance(dataset, dict):
        if "fps" in dataset:
            return _recorded_hz(dataset["fps"], train_config)
        root = dataset.get("root")
        if isinstance(root, str) and root.strip():
            info_path = Path(root).expanduser() / "meta" / "info.json"
            info = _read_json(info_path)
            if "fps" in info:
                return _recorded_hz(info["fps"], info_path)

    config_path = model_dir / "config.json"
    config = _read_json(config_path)
    for key in ("fps", "dataset_fps", "action_dt_hz"):
        if key in config:
            return _recorded_hz(config[key], config_path)

    state_path = _normalizer_state_file(model_dir)
    if state_path is not None and state_path.is_file():
        from safetensors.torch import load_file

        stats = load_file(str(state_path), device="cpu")
        frame = stats.get("frame_index.max")
        timestamp = stats.get("timestamp.max")
        if frame is not None and timestamp is not None and frame.numel() == timestamp.numel() == 1:
            frame_max, timestamp_max = float(frame.item()), float(timestamp.item())
            if frame_max > 0 and timestamp_max > 0:
                inferred = frame_max / timestamp_max
                if math.isfinite(inferred) and abs(inferred - round(inferred)) <= 0.05:
                    return _recorded_hz(round(inferred), state_path)

    raise ValueError(
        f"Could not determine training FPS from {model_dir}. Restore dataset_fps.json "
        "or make the original training dataset's meta/info.json accessible."
    )


def quat_rotate_inverse_wxyz(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate ``vector`` by the inverse of a wxyz quaternion.

    This is byte-for-byte equivalent in layout and arithmetic to the dataset
    converter used for these checkpoints.
    """
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    if q.shape != (4,) or v.shape != (3,):
        raise ValueError(f"expected quaternion[4] and vector[3], got {q.shape} and {v.shape}")
    if not np.all(np.isfinite(q)) or float(np.linalg.norm(q)) < 1e-8:
        raise ValueError("root quaternion is invalid")
    inverse_xyz = -q[1:4]
    t = 2.0 * np.cross(inverse_xyz, v)
    return (v + q[0] * t + np.cross(inverse_xyz, t)).astype(np.float32)


def state_103_to_policy_48(flat_state: Any) -> np.ndarray:
    """Convert the simulator's flat-103 state to the trained 48-D layout."""
    state = np.asarray(flat_state, dtype=np.float32).reshape(-1)
    if state.shape != (SIM_STATE_DIM,):
        raise ValueError(f"expected simulator state[{SIM_STATE_DIM}], got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError("simulator state contains non-finite values")
    projected_gravity = quat_rotate_inverse_wxyz(
        state[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32)
    )
    observation = np.concatenate(
        (
            state[slice(*STATE_SPAN["body_pos"])],
            state[slice(*STATE_SPAN["hand_left_pos"])],
            state[slice(*STATE_SPAN["hand_right_pos"])],
            state[slice(*STATE_SPAN["neck_pos"])],
            projected_gravity,
        )
    ).astype(np.float32, copy=False)
    if observation.shape != (POLICY_STATE_DIM,):
        raise AssertionError(f"internal state layout error: {observation.shape}")
    return observation


def split_policy_action(action: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(action, dtype=np.float32).reshape(-1)
    if values.shape != (POLICY_ACTION_DIM,):
        raise ValueError(f"expected policy action[{POLICY_ACTION_DIM}], got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("policy action contains non-finite values")
    return (
        values[0:64].copy(),
        values[64:71].copy(),
        values[71:78].copy(),
        values[78:80].copy(),
    )


class FractionalTickScheduler:
    """Select target-rate steps from a fixed source tick without interpolation."""

    def __init__(self, target_hz: float, source_hz: float = DEFAULT_SCHEDULER_HZ):
        self.target_hz = float(target_hz)
        self.source_hz = float(source_hz)
        if not (math.isfinite(self.target_hz) and 0 < self.target_hz <= self.source_hz):
            raise ValueError(
                f"policy frequency must be in (0, {self.source_hz:g}] Hz, got {target_hz}"
            )
        self.reset()

    def reset(self) -> None:
        # Make the first ready tick due immediately.
        self._phase = self.source_hz - self.target_hz

    def due(self) -> bool:
        self._phase += self.target_hz
        if self._phase + 1e-9 < self.source_hz:
            return False
        self._phase -= self.source_hz
        return True


def _load_policy(model_dir: Path, device: str):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"POLICY_DEVICE={device!r}, but CUDA is unavailable")

    # Resolve the concrete class from the checkpoint instead of assuming one
    # policy family. Importing it first also registers its config subclass with
    # LeRobot before the polymorphic config parser runs.
    policy_type = _read_json(model_dir / "config.json").get("type")
    if not isinstance(policy_type, str) or not policy_type.strip():
        raise ValueError(
            f"checkpoint config has no valid policy type: {model_dir / 'config.json'}"
        )
    policy_type = policy_type.strip().lower()
    policy_class = get_policy_class(policy_type)

    config = PreTrainedConfig.from_pretrained(model_dir)
    if config.type != policy_type:
        raise ValueError(
            f"checkpoint policy type changed while loading: {policy_type!r} -> {config.type!r}"
        )
    config.device = device
    # Some training configs (notably ACT with a torchvision backbone) retain
    # pretrained initialization settings. All weights are already present in
    # model.safetensors, so re-downloading initializer weights is both wasteful
    # and incompatible with local-only inference.
    if hasattr(config, "pretrained_backbone_weights"):
        config.pretrained_backbone_weights = None

    def _shape(feature: Any) -> tuple[int, ...]:
        return tuple(int(v) for v in feature.shape)

    image_feature = config.input_features.get("observation.images.left")
    state_feature = config.input_features.get("observation.state")
    action_feature = config.output_features.get("action")
    actual = {
        "observation.images.left": _shape(image_feature) if image_feature else None,
        "observation.state": _shape(state_feature) if state_feature else None,
        "action": _shape(action_feature) if action_feature else None,
    }
    expected = {
        "observation.images.left": (3, 224, 224),
        "observation.state": (POLICY_STATE_DIM,),
        "action": (POLICY_ACTION_DIM,),
    }
    if actual != expected:
        raise ValueError(f"unsupported checkpoint feature shapes: expected {expected}, got {actual}")
    # Extra cameras (the wrist views) share the ego view's training geometry.
    for key, feature in config.input_features.items():
        if key.startswith("observation.images.") and _shape(feature) != (3, 224, 224):
            raise ValueError(f"unsupported checkpoint camera {key}: {_shape(feature)}, expected (3, 224, 224)")

    policy = policy_class.from_pretrained(
        model_dir, config=config, local_files_only=True
    ).to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=str(model_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    policy.reset()
    return policy, preprocessor, postprocessor, config


def _policy_action_queue_empty(policy: Any) -> bool:
    """Report whether the next select_action call will generate a new chunk."""
    action_queue = getattr(policy, "_action_queue", None)
    if action_queue is not None:  # ACT and other single-queue policies
        return len(action_queue) == 0
    queues = getattr(policy, "_queues", None)
    if isinstance(queues, dict):  # Diffusion and other keyed-queue policies
        action_queue = queues.get("action")
        if action_queue is not None:
            return len(action_queue) == 0
    # Queue-less policies compute an action on every call.
    return True


def _policy_description(config: Any) -> str:
    """Build startup diagnostics without assuming policy-specific fields."""
    fields = [("policy", config.type)]
    for name in ("n_obs_steps", "n_action_steps", "horizon", "chunk_size"):
        value = getattr(config, name, None)
        if value is not None:
            fields.append((name, value))
    return " ".join(f"{name}={value}" for name, value in fields)
