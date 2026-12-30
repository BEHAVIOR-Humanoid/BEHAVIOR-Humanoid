"""Produce the episode's initial world state.

Two strategies:
  * ``BHDDLSeeder`` — pick a random variant, place objects by the init predicates, robot at
    its default pose.
  * ``DatasetSeeder`` — activate the recorded variant, set the robot from the frame, then
    write each recorded object's pose AND velocity.

Ordering (fixes H5): robot state is written FIRST (it zeroes only the robot qvel slice), then
objects LAST — nothing afterwards wipes them, so recorded object velocities survive.

``EpisodeSource`` loads the episode ONCE and raises on failure (fixes H4 — the old path
swallowed the error and silently started from defaults). It reads ``data.npz`` or
``data.json`` (the recorded episodes here are json, which the npz-only loader failed on).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from bhddl.mujoco.scene.scene import CompiledScene
from bhddl.mujoco.scene.objects import Binding, VariantSwitch
from bhddl.mujoco.task import TaskEvaluator

from .physics import PhysicsExecutor, DefaultRobotPose


class SeedingError(RuntimeError):
    pass


@dataclass(frozen=True)
class RngPair:
    """The single seed API — one deterministic pair threaded everywhere."""
    py: random.Random
    np: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> "RngPair":
        return cls(py=random.Random(seed), np=np.random.default_rng(seed))


def _as_array(v):
    """Recorded fields may be lists or JSON strings."""
    if isinstance(v, str):
        v = json.loads(v)
    return np.asarray(v, dtype=np.float64)


# EpisodeSource — load once, raise on failure, npz or json

class EpisodeSource:
    def __init__(self, path: str | Path):
        p = Path(path)
        npz = (p / "data.npz") if p.is_dir() else (p if p.suffix == ".npz" else p.with_suffix(".npz"))
        js = (p / "data.json") if p.is_dir() else (p if p.suffix == ".json" else p.with_suffix(".json"))
        if npz.exists():
            try:
                from behavior_humanoid.recording import episode_io
                ep = episode_io.load_episode(str(npz))
                self._frames = list(ep.frames)
                return
            except Exception as e:
                raise SeedingError(f"failed to load {npz}: {e}") from e
        if js.exists():
            try:
                with open(js) as f:
                    d = json.load(f)
            except Exception as e:
                raise SeedingError(f"failed to load {js}: {e}") from e
            self._frames = d["data"] if isinstance(d, dict) and "data" in d else d
            return
        raise SeedingError(f"no data.npz or data.json under {path}")

    @property
    def n_frames(self) -> int:
        return len(self._frames)

    def frame(self, idx: int) -> dict:
        if not self._frames:
            raise SeedingError("episode has no frames")
        if idx >= len(self._frames):
            raise SeedingError(f"frame_idx {idx} out of range ({len(self._frames)} frames)")
        return self._frames[idx]

    def object_names(self, idx: int) -> set[str]:
        return set((self.frame(idx).get("state_objects") or {}).keys())


# Seeders

class BHDDLSeeder:
    """Random variant + predicate-sampled object placement + default robot pose."""

    #: Seeding again draws from the SAME rng, so a retry yields a different layout — which is
    #: what lets TaskEnv.reset() discard a layout whose objects ended up inside each other.
    stochastic = True

    def __init__(self, default_pose: DefaultRobotPose = DefaultRobotPose()):
        self._pose = default_pose

    def seed(self, scene: CompiledScene, executor: PhysicsExecutor, variants: VariantSwitch,
             evaluator: TaskEvaluator, conditions, rng: RngPair) -> Binding:
        choice = variants.choose_random(rng.py)
        variants.activate(choice)
        binding = Binding.build(scene, variants.active, conditions)
        evaluator.rebind(binding)
        # `variants` goes in so the evaluator can switch collision off for whatever stays
        # on the parking grid, before its own `forward` builds contacts for bodies buried
        # in the floor plane. See TaskEvaluator.sample_initial_conditions.
        evaluator.sample_initial_conditions(rng.np, variants)   # qpos<-qpos0 + BHDDL object+AGENT placement
        p = self._pose
        # The BHDDL init conditions place the AGENT (e.g. near the table), so the robot root comes
        # from the sampled qpos — NOT a fixed default. Keep the sampled x,y + heading, pin z to the
        # default standing height, and use the default body/hands/neck pose. (Matches the old
        # BHDDLEnv._extract_root_pose + reset; a hardcoded [0,0,z] ignored the BHDDL layout.)
        q = scene.data.qpos
        # ...and the standing height is measured from the FLOOR THE AGENT IS ON, not from
        # z = 0. The house is the first scene whose interior is not at zero: its ground
        # storey is drawn at 0.400, so pinning the root to a bare default put the robot
        # 400 mm under the kitchen, where the floor slab swallowed its pelvis by 359.5 mm
        # and reset burned all 1000 redraws before keeping the broken layout. `onfloor`
        # has already put the sampled root on the right surface, so read it back off that
        # rather than re-deciding: the floor is the highest standable surface at or below
        # the sampled root. A flat scene has exactly one, the plane at 0, so this is the
        # old expression there.
        from bhddl.mujoco.backend import floor_under
        floor_z = floor_under(scene.model, scene.data,
                              float(q[0]), float(q[1]), float(q[2]))
        root_pos = np.array([float(q[0]), float(q[1]), floor_z + float(p.root_pos[2])])
        root_rot = np.asarray(q[3:7], dtype=float).copy()
        executor.set_robot_state(root_pos, root_rot, p.body_pos,
                                 p.left_hand_pos, p.right_hand_pos, p.neck_pos)
        scene.forward()
        return binding


class DatasetSeeder:
    """Recorded variant + recorded robot + recorded object pose AND velocity."""

    #: The layout comes from the recording, so every retry is byte-identical — never retry
    #: (and never reject: a recorded frame's contacts are ground truth, not a sampling bug).
    stochastic = False

    def __init__(self, episode: EpisodeSource, frame_idx: int = 0, augment: bool = False):
        self._episode = episode
        self._frame_idx = frame_idx
        self._augment = augment

    def seed(self, scene: CompiledScene, executor: PhysicsExecutor, variants: VariantSwitch,
             evaluator: TaskEvaluator, conditions, rng: RngPair) -> Binding:
        frame = self._episode.frame(self._frame_idx)
        dataset_bodies = self._episode.object_names(self._frame_idx)

        # activate the recorded variant (random among a slot's variants if augmenting)
        choice, chosen_to_source = variants.choose_matching(
            dataset_bodies, augment=self._augment, rng=rng.py)
        variants.activate(choice)

        binding = Binding.build(scene, variants.active, conditions)
        evaluator.rebind(binding)

        # robot FIRST (zeroes only the robot qvel slice)
        for key in ("state_root_qpos", "state_body", "state_hand_left",
                    "state_hand_right", "state_neck"):
            if frame.get(key) is None:
                raise SeedingError(f"dataset frame missing '{key}'")
        root = _as_array(frame["state_root_qpos"])
        executor.set_robot_state(
            root[:3], root[3:7], _as_array(frame["state_body"]),
            _as_array(frame["state_hand_left"]), _as_array(frame["state_hand_right"]),
            _as_array(frame["state_neck"]))

        # objects LAST — pose + velocity survive (nothing zeroes them after)
        state_objects = frame.get("state_objects") or {}
        for name, st in state_objects.items():
            self._write_object(scene, name, st)
        # augmentation: copy the recorded pose from the dataset body onto the chosen variant
        if self._augment:
            for chosen, source in chosen_to_source.items():
                if chosen != source and source in state_objects and chosen not in state_objects:
                    self._write_object(scene, chosen, state_objects[source])

        # `activate` switched collision off for every variant while it was still parked;
        # the objects have only now left the parking grid. Without this they stay
        # intangible and fall through the table (every dataset-seeded action replay).
        mujoco.mj_kinematics(scene.model, scene.data)
        variants.sync_parked_collision()
        scene.forward()                                  # ONE forward
        return binding

    @staticmethod
    def _write_object(scene: CompiledScene, name: str, st: dict) -> None:
        pos = _as_array(st.get("position", [0, 0, 0]))
        quat = _as_array(st.get("quaternion", [1, 0, 0, 0]))
        lin = st.get("linear_velocity")
        ang = st.get("angular_velocity")
        lin = _as_array(lin) if lin is not None else None
        ang = _as_array(ang) if ang is not None else None
        try:
            scene.write_free_body_state(name, pos, quat, lin, ang)
        except KeyError:
            pass   # recorded body not a free body in this scene (e.g. inactive variant) — skip
