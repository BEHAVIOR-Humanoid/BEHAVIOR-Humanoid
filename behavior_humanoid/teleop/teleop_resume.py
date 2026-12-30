"""Shared arming/resume interpolation in the SDK's raw Y-up coordinate frame."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def valid_pose(pose) -> bool:
    if pose is None:
        return False
    a = np.asarray(pose)
    return (a.shape == (24, 7) and bool(np.isfinite(a).all())
            and bool((np.linalg.norm(a[:, 3:], axis=1) > 1e-6).all()))


def interpolate_pose(start, target, progress):
    """Shortest-arc, normalized quaternion interpolation for all 24 joints."""
    p = float(np.clip(progress, 0, 1))
    if p == 0:
        return start.copy()
    if p == 1:
        return target.copy()
    result = (1 - p) * start + p * target
    q0 = start[:, 3:].astype(np.float64)
    q1 = target[:, 3:].astype(np.float64)
    q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
    q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
    dot = np.sum(q0 * q1, axis=1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    angle = np.arccos(np.clip(np.abs(dot), 0, 1))
    denominator = np.maximum(np.sin(angle), 1e-12)
    spherical = (np.sin((1 - p) * angle) * q0 + np.sin(p * angle) * q1) / denominator
    q = np.where(angle < 1e-4, (1 - p) * q0 + p * q1, spherical)
    result[:, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return result.astype(np.float32)


class ResumeBlend:
    """Blend from the last published command on initial arming or resume."""

    def __init__(self, duration=1.0):
        self.duration = duration
        self.rotation = Rotation.identity()
        self.translation = np.zeros(3)
        self.start_pose = None
        self.start_neck = None
        self.started_at = None
        self.first = False
        self.last_was_blend = False

    @staticmethod
    def _heading(pose):
        # XRT is Y-up, before SONIC's Y-up -> Z-up transform.
        forward = Rotation.from_quat(pose[0, 3:]).apply([0., 0., 1.])
        if np.hypot(forward[0], forward[2]) < 1e-6:
            right = Rotation.from_quat(pose[0, 3:]).apply([1., 0., 0.])
            return np.arctan2(-right[2], right[0])
        return np.arctan2(forward[0], forward[2])

    def prepare(self, cached_pose, cached_neck, raw_pose):
        if not valid_pose(raw_pose) or not valid_pose(cached_pose):
            return False
        yaw = self._heading(cached_pose) - self._heading(raw_pose)
        self.rotation = Rotation.from_rotvec([0., yaw, 0.])
        self.translation = cached_pose[0, :3] - self.rotation.apply(raw_pose[0, :3])
        self.start_pose = cached_pose.copy()
        self.start_neck = cached_neck.copy()
        self.started_at = None
        return True

    def release(self, now):
        self.started_at = now
        self.first = True

    def map_pose(self, raw_pose):
        result = raw_pose.copy()
        result[:, :3] = self.rotation.apply(raw_pose[:, :3]) + self.translation
        result[:, 3:] = (self.rotation * Rotation.from_quat(raw_pose[:, 3:])).as_quat()
        return result.astype(np.float32)

    def sample(self, raw_pose, neck, now):
        target = self.map_pose(raw_pose)
        self.last_was_blend = self.started_at is not None
        if self.started_at is None:
            return target, neck.copy()
        if self.first:
            self.first = False
            return self.start_pose.copy(), self.start_neck.copy()
        p = np.clip((now - self.started_at) / self.duration, 0., 1.)
        weight = p * p * (3 - 2 * p)
        if p == 1:
            self.started_at = None
        return (interpolate_pose(self.start_pose, target, weight),
                ((1 - weight) * self.start_neck + weight * neck).astype(np.float32))
