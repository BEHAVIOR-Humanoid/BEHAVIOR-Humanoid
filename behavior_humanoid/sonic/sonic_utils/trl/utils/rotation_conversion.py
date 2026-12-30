# This file contains code derived from PyTorch3D (via https://github.com/Mathux/ACTOR),
# originally Copyright (c) Facebook, Inc. and its affiliates, licensed under BSD.
# See https://github.com/facebookresearch/pytorch3d/blob/main/LICENSE for the original license.

"""Swing-twist decomposition of axis-angle rotations for SONIC wrist retargeting."""

import numpy as np


def quaternion_multiply_np(a, b):
    aw, ax, ay, az = np.split(a, 4, axis=1)
    bw, bx, by, bz = np.split(b, 4, axis=1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return np.concatenate([ow, ox, oy, oz], axis=1)


def decompose_rotation_aa(rotation_aa, v2):
    angle = np.linalg.norm(rotation_aa, axis=1)[:, None]
    w = np.cos(angle / 2)
    v = np.sin(angle / 2) * rotation_aa / angle
    q = np.concatenate([w, v], axis=1)

    v_twist = np.dot(v, v2)[:, None] * v2
    q_twist = np.concatenate([w, v_twist], axis=1)
    q_twist = q_twist / np.linalg.norm(q_twist, axis=1)[:, None]

    q_twist_inv = q_twist * np.array([1, -1, -1, -1])
    q_swing = quaternion_multiply_np(q_twist_inv, q)

    return q_twist, q_swing
