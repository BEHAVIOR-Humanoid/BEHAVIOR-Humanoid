"""
Sonic policy implementation: SMPL/human encoder (mode 2), g1/robot encoder
(mode 0), and external-token 'latent' operation, for the released checkpoint
variants (standard, low-latency, and v1.1).

Uses GEAR-SONIC ONNX encoder (model_encoder.onnx) and decoder (model_decoder.onnx)
to produce whole-body joint commands from SMPL motion data or a retargeted /
replayed robot-motion reference.

Pipeline:
  smpl mode: 24 root-local SMPL joints + robot-relative anchor + wrist refs
             --> Encoder (variant-specific obs --> 64-dim tokens)
  g1 mode:   reference robot joint pos/vel + robot-relative anchor
             --> Encoder (same obs vector, different slots + mode scalar)
  tokens + robot proprioception history --> Decoder (994-dim obs --> 29-dim action)

Checkpoint variants (see SonicPolicy.VARIANTS):
  release      assets/SONIC_ckpts/             encoder obs 1762 dims
  low_latency  assets/SONIC_ckpts/low_latency/ encoder obs 1247 dims, shorter
               reference windows (smpl 4 frames instead of 10; g1 step1
               instead of step5) => less stream buffering => lower teleop lag
  v1_1         assets/SONIC_ckpts/v1_1/        encoder obs 1751 dims, release
               reference windows without the 11 reference-root-height slots

Reference: GR00T-WholeBodyControl gear_sonic_deploy — policy/release/
observation_config.yaml, observation_config_low_latency.yaml, and
sonic_v1_1/observation_config.yaml (slot layout), plus
src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp (gather semantics).
"""

import os
import numpy as np
import torch
from collections import deque
from typing import Dict
from scipy.spatial.transform import Rotation

from .base_policy import BasePolicy

# Disable JIT for deployment stability before importing sonic_utils
os.environ.setdefault("USE_JIT_TORCH_TRANSFORM", "0")

from .sonic_utils.trl.utils.torch_transform import (
    compute_human_joints,
    quat_apply as _torch_quat_apply,
    quat_inv as _torch_quat_inv,
    quat_mul as _torch_quat_mul,
    quat_conjugate as _torch_quat_conjugate,
)
from .sonic_utils.trl.utils.kornia_transform import (
    angle_axis_to_quaternion as _torch_aa_to_quat,
    quaternion_to_angle_axis as _torch_quat_to_aa,
)
from .sonic_utils.trl.utils.rotation_conversion import (
    decompose_rotation_aa as _decompose_rotation_aa,
)

# Path to SMPL FK data
_HUMAN_JOINTS_INFO_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'sonic_utils', 'human_data', 'human_joints_info.pkl',
)

_HUMAN_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'sonic_utils', 'human_data',
)

_STANDING_LATENT_FILES = {
    'release': 'default_standing_latent.npz',
    'low_latency': 'default_standing_latent_low_latency.npz',
    'v1_1': 'default_standing_latent_v1_1.npz',
}


def _load_standing_latent(variant: str) -> np.ndarray:
    """Calibrated standing latent used to seed the decoder tokens on reset.

    The latent is checkpoint-specific — each variant's encoder maps the
    standing pose to different tokens, and seeding the decoder with tokens
    from the wrong checkpoint recreates the first-ticks jerk that this seed
    exists to prevent. Falls back to the release latent (with a warning) if a
    variant's file is missing; regenerate with
    python -m behavior_humanoid.sonic.gen_standing_latent --variant <variant>.
    """
    path = os.path.join(_HUMAN_DATA_DIR, _STANDING_LATENT_FILES[variant])
    if variant != 'release' and not os.path.exists(path):
        print(f"[SonicPolicy] WARNING: {path} not found — seeding reset tokens "
              f"with the RELEASE standing latent (slightly out-of-distribution "
              f"for this variant's decoder). Regenerate with "
              f"python -m behavior_humanoid.sonic.gen_standing_latent --variant {variant}", flush=True)
        path = os.path.join(_HUMAN_DATA_DIR, _STANDING_LATENT_FILES['release'])
    latent = np.load(path)["latent"].astype(np.float32)
    assert latent.shape == (64,), f"expected (64,), got {latent.shape} from {path}"
    return latent


# ── Quaternion helpers (all wxyz / scalar-first format) ───────────────────────

def _quat_mul(a, b):
    """Hamilton product of two quaternions [w,x,y,z]."""
    w1, x1, y1, z1 = a[0], a[1], a[2], a[3]
    w2, x2, y2, z2 = b[0], b[1], b[2], b[3]
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


def _quat_conjugate(q):
    """Conjugate of quaternion [w,x,y,z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_apply(q, v):
    """Rotate vector v by quaternion q [w,x,y,z]."""
    xyz = np.array([q[1], q[2], q[3]], dtype=np.float64)
    t = 2.0 * np.cross(xyz, v)
    return v + q[0] * t + np.cross(xyz, t)


def _quat_rotate_inverse(q, v):
    """Rotate vector v by inverse of quaternion q [w,x,y,z]."""
    return _quat_apply(_quat_conjugate(q), v).astype(np.float32)


def _calc_heading_quat(q):
    """Extract yaw-only heading quaternion from q [w,x,y,z] (Z-up).

    Rotates [1,0,0] by q, computes heading = atan2(y,x), returns
    quaternion for rotation about Z by that heading.
    """
    rot_dir = _quat_apply(q, np.array([1.0, 0.0, 0.0]))
    heading = np.arctan2(rot_dir[1], rot_dir[0])
    return np.array([np.cos(heading / 2), 0.0, 0.0, np.sin(heading / 2)], dtype=np.float64)


def _calc_heading_quat_inv(q):
    """Inverse heading quaternion (negative heading angle)."""
    rot_dir = _quat_apply(q, np.array([1.0, 0.0, 0.0]))
    heading = np.arctan2(rot_dir[1], rot_dir[0])
    return np.array([np.cos(-heading / 2), 0.0, 0.0, np.sin(-heading / 2)], dtype=np.float64)


def _quat_to_rot_matrix(q):
    """Quaternion [w,x,y,z] -> 3x3 rotation matrix."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def _rot_matrix_to_6d(R):
    """3x3 rotation matrix -> 6D representation.

    First 2 columns of the rotation matrix, flattened ROW-WISE.
    Matches official: R[:, :2].reshape(-1) = [R00, R01, R10, R11, R20, R21].
    """
    return np.array([
        R[0, 0], R[0, 1],
        R[1, 0], R[1, 1],
        R[2, 0], R[2, 1],
    ], dtype=np.float32)


# ── SonicPolicy ─────────────────────────────────────────────────────────────

class SonicPolicy(BasePolicy):
    """Sonic policy for full-body control using the SONIC encoders + RL decoder.

    Encoder modes (one shared encoder ONNX; obs[0] carries the mode scalar):
      'smpl'   (mode 2): whole-body teleop driven by the SMPL body model from
               PICO VR. Feed frames via update_smpl_data().
      'g1'     (mode 0): robot-motion reference tracking. Feed joint positions,
               velocities and root orientation via update_robot_ref().
      'latent' : encoder bypassed; 64-dim tokens injected via set_tokens().

    Checkpoint variants (ctor arg `variant`, see VARIANTS): 'release' (1762-dim
    encoder obs), 'low_latency' (1247-dim, shorter reference windows — lower
    teleop lag), and 'v1_1' (1751-dim, release windows without reference root
    height). The decoder obs (994 dims) is identical across modes and variants;
    each variant needs its own encoder/decoder ONNX pair.

    Data sources
    ------------
    Encoder, smpl mode:
        - 24 root-local SMPL joint positions x window
        - Robot-relative anchor 6D orientation x window
        - 6 wrist joint angles x window          (from retargeted robot joints)
    Encoder, g1 mode:
        - 29 reference joint positions x window   (IsaacLab order, absolute rad)
        - 29 reference joint velocities x window
        - Robot-relative anchor 6D orientation x window
    Decoder (994 dims):
        - 64-dim encoder tokens
        - Robot proprioception history (ang_vel, joint_pos, joint_vel,
          last_action, gravity_dir) x 10 frames at 50 Hz

    SMPL processing (matching official GEAR-SONIC pipeline):
        body_quat = pelvis_quat_zup × Rot_y(180°) × conj([0.5,0.5,0.5,0.5])
        smpl_joints_local = quat_apply(inv(body_quat), positions - root_pos)
        anchor_6d = rot_to_6d(conj(CURRENT_robot_base_quat) × heading_corrected(body_quat))
    """

    # ── SMPL kinematic tree (24 joints) ──────────────────────────────────
    _SMPL_PARENT_INDICES = [
        -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21
    ]

    # Indices into body_pose reshaped as (21, 3) — joints 1–21
    _SMPL_L_ELBOW_IDX = 17   # SMPL joint 18
    _SMPL_R_ELBOW_IDX = 18   # SMPL joint 19
    _SMPL_L_WRIST_IDX = 19   # SMPL joint 20
    _SMPL_R_WRIST_IDX = 20   # SMPL joint 21

    # ── Dimensions ───────────────────────────────────────────────────────
    DECODER_OBS_DIM = 994
    TOKEN_DIM = 64
    N_JOINTS = 29
    N_SMPL_JOINTS = 24
    N_HISTORY = 10       # decoder proprio history: 10 frames at 50 Hz (step=1)

    # ── Encoder layouts per checkpoint variant ────────────────────────────
    # Slot spec: (offset, n_frames, step). Every other slot in the encoder
    # obs stays zero (the official deploy app zero-fills all slots not
    # required by the active mode). For a LIVE/replayed 50 Hz stream we keep
    # a rolling window of (n_frames-1)*step+1 frames and sample every
    # `step`-th, oldest→newest — the exact equivalent of the official
    # future-frame gather on a streamed motion, whose playback frame trails
    # the newest received frame by that same window.
    # Sources: gear_sonic_deploy/policy/release/observation_config.yaml
    # (release, 1762), observation_config_low_latency.yaml (1247), and
    # sonic_v1_1/observation_config.yaml (1751). v1.1 drops release's 11
    # reference-root-height slots, shifting subsequent offsets. Offsets were
    # re-derived and cross-verified against GetObservationRegistry() in
    # g1_deploy_onnx_ref.cpp.
    VARIANTS = {
        'release': {                        # assets/SONIC_ckpts/
            'enc_dim': 1762,
            'g1_jpos':     (4,    10, 5),   # motion_joint_positions_10frame_step5
            'g1_jvel':     (294,  10, 5),   # motion_joint_velocities_10frame_step5
            'g1_anchor':   (601,  10, 5),   # motion_anchor_orientation_10frame_step5
            'smpl_joints': (922,  10, 1),   # smpl_joints_10frame_step1
            'smpl_anchor': (1642, 10, 1),   # smpl_anchor_orientation_10frame_step1
            'wrists':      (1702, 10, 1),   # motion_joint_positions_wrists_10frame_step1
        },
        'low_latency': {                    # assets/SONIC_ckpts/low_latency/
            'enc_dim': 1247,
            'g1_jpos':     (4,    10, 1),   # motion_joint_positions_10frame_step1
            'g1_jvel':     (294,  10, 1),   # motion_joint_velocities_10frame_step1
            'g1_anchor':   (584,  10, 1),   # motion_anchor_orientation_10frame_step1
            'smpl_joints': (911,   4, 1),   # smpl_joints_4frame_step1
            'smpl_anchor': (1199,  4, 1),   # smpl_anchor_orientation_4frame_step1
            'wrists':      (1223,  4, 1),   # motion_joint_positions_wrists_4frame_step1
        },
        'v1_1': {                           # assets/SONIC_ckpts/v1_1/
            'enc_dim': 1751,
            'g1_jpos':     (4,    10, 5),   # motion_joint_positions_10frame_step5
            'g1_jvel':     (294,  10, 5),   # motion_joint_velocities_10frame_step5
            'g1_anchor':   (584,  10, 5),   # motion_anchor_orientation_heading_10frame_step5
            'smpl_joints': (911,  10, 1),   # smpl_joints_10frame_step1
            'smpl_anchor': (1631, 10, 1),   # smpl_anchor_orientation_heading_10frame_step1
            'wrists':      (1691, 10, 1),   # motion_joint_positions_wrists_10frame_step1
        },
    }

    # Scalar written at obs[0]; the remaining 3 dims of the official 4-dim
    # `encoder_mode_4` field are zeros (it is a scalar mode id + padding,
    # NOT a one-hot).
    MODE_SCALARS = {'g1': 0.0, 'smpl': 2.0}

    # ── Decoder obs offsets (identical across modes and variants) ────────
    DEC_TOKEN_OFFSET = 0                  # 64  dims
    DEC_ANG_VEL_OFFSET = 64              # 30  dims  (10 x 3)
    DEC_JOINT_POS_OFFSET = 94            # 290 dims  (10 x 29)
    DEC_JOINT_VEL_OFFSET = 384           # 290 dims  (10 x 29)
    DEC_LAST_ACT_OFFSET = 674            # 290 dims  (10 x 29)
    DEC_GRAVITY_OFFSET = 964             # 30  dims  (10 x 3)

    # ── Joint ordering (GEAR-SONIC deployment doc) ───────────────────────
    # mujoco_to_isaaclab[mj_idx] = il_idx
    MUJOCO_TO_ISAACLAB = np.array([
        0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15,
        22, 4, 10, 16, 23, 5, 11, 17, 24, 18,
        25, 19, 26, 20, 27, 21, 28,
    ])
    # isaaclab_to_mujoco[il_idx] = mj_idx
    ISAACLAB_TO_MUJOCO = np.array([
        0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18,
        2, 5, 8, 11, 15, 19, 21, 23, 25, 27,
        12, 16, 20, 22, 24, 26, 28,
    ])

    # ── SONIC default standing angles (MuJoCo order, radians) ────────────
    DEFAULT_ANGLES_MUJOCO = np.array([
        -0.312,  0.0,   0.0,   0.669, -0.363,  0.0,       # left leg
        -0.312,  0.0,   0.0,   0.669, -0.363,  0.0,       # right leg
         0.0,    0.0,   0.0,                                # waist
         0.2,    0.2,   0.0,   0.6,    0.0,    0.0,  0.0,  # left arm
         0.2,   -0.2,   0.0,   0.6,    0.0,    0.0,  0.0,  # right arm
    ], dtype=np.float32)

    # ── Action scale (MuJoCo order) = 0.25 * effort / stiffness ─────────
    # stiffness = armature * (10 * 2pi)^2
    _ONE_FREQ_SQ = (10 * 2 * np.pi) ** 2
    ACTION_SCALE = np.array([
        0.25 * 139.0 / (0.025101925 * _ONE_FREQ_SQ),  # left_hip_pitch   7520_22
        0.25 * 139.0 / (0.025101925 * _ONE_FREQ_SQ),  # left_hip_roll    7520_22
        0.25 *  88.0 / (0.010177520 * _ONE_FREQ_SQ),  # left_hip_yaw     7520_14
        0.25 * 139.0 / (0.025101925 * _ONE_FREQ_SQ),  # left_knee        7520_22
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_ankle_pitch 5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_ankle_roll  5020
        0.25 * 139.0 / (0.025101925 * _ONE_FREQ_SQ),  # right_hip_pitch  7520_22
        0.25 * 139.0 / (0.025101925 * _ONE_FREQ_SQ),  # right_hip_roll   7520_22
        0.25 *  88.0 / (0.010177520 * _ONE_FREQ_SQ),  # right_hip_yaw    7520_14
        0.25 * 139.0 / (0.025101925 * _ONE_FREQ_SQ),  # right_knee       7520_22
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_ankle_pitch 5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_ankle_roll  5020
        0.25 *  88.0 / (0.010177520 * _ONE_FREQ_SQ),  # waist_yaw        7520_14
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # waist_roll       5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # waist_pitch      5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_shoulder_pitch  5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_shoulder_roll   5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_shoulder_yaw    5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_elbow       5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # left_wrist_roll  5020
        0.25 *   5.0 / (0.00425     * _ONE_FREQ_SQ),  # left_wrist_pitch 4010
        0.25 *   5.0 / (0.00425     * _ONE_FREQ_SQ),  # left_wrist_yaw   4010
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_shoulder_pitch 5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_shoulder_roll  5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_shoulder_yaw   5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_elbow      5020
        0.25 *  25.0 / (0.003609725 * _ONE_FREQ_SQ),  # right_wrist_roll 5020
        0.25 *   5.0 / (0.00425     * _ONE_FREQ_SQ),  # right_wrist_pitch 4010
        0.25 *   5.0 / (0.00425     * _ONE_FREQ_SQ),  # right_wrist_yaw   4010
    ], dtype=np.float32)

    def __init__(self, policy_wrapper, env, device='cuda', encoder_wrapper=None,
                 encoder_mode='smpl', variant='release'):
        """
        Args:
            policy_wrapper: Decoder ONNX wrapper (model_decoder.onnx)
            env: Environment instance (provides robot_state via get_pos())
            device: 'cuda' or 'cpu'
            encoder_wrapper: Encoder ONNX wrapper (model_encoder.onnx), or None
            encoder_mode: One of 'smpl', 'g1', 'latent'. Controls which input
                path compute_observation() uses to populate self._tokens.
                In 'latent', tokens are externally injected via set_tokens().
            variant: Checkpoint variant, one of VARIANTS ('release',
                'low_latency', 'v1_1'). Must match the encoder/decoder ONNX
                pair actually loaded — the encoder obs dimension is variant-
                specific.
        """
        if encoder_mode not in ('smpl', 'g1', 'latent'):
            raise ValueError(
                f"encoder_mode must be 'smpl', 'g1' or 'latent', got {encoder_mode!r}")
        if variant not in self.VARIANTS:
            raise ValueError(
                f"variant must be one of {sorted(self.VARIANTS)}, got {variant!r}")

        super().__init__(policy_wrapper, env, device)
        self.encoder_wrapper = encoder_wrapper
        self.encoder_mode = encoder_mode
        self.variant = variant
        self._layout = self.VARIANTS[variant]
        self.ENCODER_OBS_DIM = self._layout['enc_dim']

        self.action_dim = self.N_JOINTS  # 29

        self.last_action = np.zeros(self.action_dim, dtype=np.float32)

        # Decoder history buffers (10 frames at 50 Hz — all modes/variants)
        self._dec_ang_vel = deque(maxlen=self.N_HISTORY)
        self._dec_joint_pos = deque(maxlen=self.N_HISTORY)   # IsaacLab order
        self._dec_joint_vel = deque(maxlen=self.N_HISTORY)   # IsaacLab order
        self._dec_last_act = deque(maxlen=self.N_HISTORY)    # IsaacLab order (raw)
        self._dec_gravity = deque(maxlen=self.N_HISTORY)

        # Encoder SMPL history buffers, rolling window per variant
        # (window = (n_frames-1)*step+1; smpl slots are all step 1)
        smpl_win = self._window_len('smpl_joints')
        self._enc_smpl_joints = deque(maxlen=smpl_win)   # 24*3 = 72 per frame
        self._enc_ref_body_quat = deque(maxlen=smpl_win) # heading-corrected body_quat (wxyz)
        self._enc_wrist_joints = deque(maxlen=smpl_win)  # 6 per frame

        # Encoder g1 (robot-motion reference) buffers. step>1 (release: 5)
        # means the window is longer than n_frames and gets subsampled at
        # build time.
        g1_win = self._window_len('g1_jpos')
        self._enc_g1_jpos = deque(maxlen=g1_win)      # 29, IsaacLab order, absolute rad
        self._enc_g1_jvel = deque(maxlen=g1_win)      # 29, IsaacLab order
        self._enc_g1_ref_quat = deque(maxlen=g1_win)  # heading-corrected ref root quat (wxyz)

        # Track whether an encoder reference frame arrived this tick
        self._smpl_updated_this_tick = False
        self._g1_updated_this_tick = False

        # Checkpoint-matched standing latent for reset token seeding
        self._standing_latent = _load_standing_latent(variant)

        # Cached encoder tokens
        self._tokens = np.zeros(self.TOKEN_DIM, dtype=np.float32)

        # Heading alignment state for anchor orientation (initialized on first SMPL frame)
        self._anchor_initialized = False
        self._apply_delta_heading = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self._init_all_buffers()

    # ── Initialisation ───────────────────────────────────────────────────

    def _window_len(self, slot: str) -> int:
        """Rolling-window length for a layout slot: (n_frames-1)*step + 1."""
        _, n_frames, step = self._layout[slot]
        return (n_frames - 1) * step + 1

    def _init_all_buffers(self):
        """Fill all history buffers with default/zero values."""
        # Decoder _dec_joint_pos stores offsets from DEFAULT_ANGLES_MUJOCO
        # (see compute_observation), so the zero-offset init below represents
        # "robot has been sitting at the reference pose"; previously seeded
        # with raw defaults_il, which created a step discontinuity on tick 1.
        for _ in range(self.N_HISTORY):
            self._dec_ang_vel.append(np.zeros(3, dtype=np.float32))
            self._dec_joint_pos.append(np.zeros(self.N_JOINTS, dtype=np.float32))
            self._dec_joint_vel.append(np.zeros(self.N_JOINTS, dtype=np.float32))
            self._dec_last_act.append(np.zeros(self.N_JOINTS, dtype=np.float32))
            self._dec_gravity.append(np.array([0.0, 0.0, -1.0], dtype=np.float32))

        for _ in range(self._enc_smpl_joints.maxlen):
            self._enc_smpl_joints.append(np.zeros(self.N_SMPL_JOINTS * 3, dtype=np.float32))
            self._enc_ref_body_quat.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
            self._enc_wrist_joints.append(np.zeros(6, dtype=np.float32))

        # g1 reference buffers: "reference has been holding the default pose"
        # (absolute angles, IsaacLab order — the g1 slots carry raw radians,
        # unlike the default-relative decoder joint history).
        default_jpos_il = self.DEFAULT_ANGLES_MUJOCO[self.MUJOCO_TO_ISAACLAB].astype(np.float32)
        for _ in range(self._enc_g1_jpos.maxlen):
            self._enc_g1_jpos.append(default_jpos_il.copy())
            self._enc_g1_jvel.append(np.zeros(self.N_JOINTS, dtype=np.float32))
            self._enc_g1_ref_quat.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

        # Seed tokens with the in-distribution standing latent, not zeros:
        # [0]*64 is OOD for the encoder and decodes to a random lean-forward
        # pose, causing a jerk on the first ticks after reset.
        self._tokens[:] = self._standing_latent
        self._anchor_initialized = False
        self._apply_delta_heading = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # ── Public: SMPL data input ──────────────────────────────────────────

    def update_smpl_data(self, raw_body_poses, robot_base_quat_wxyz):
        """Feed one frame of raw XRT body poses through the official SMPL pipeline.

        Runs the full GEAR-SONIC processing chain:
          1. Global-to-local rotation conversion (compute_from_body_poses)
          2. SMPL FK + coordinate transforms  (process_smpl_joints)
          3. Wrist retargeting via swing-twist decomposition
          4. Anchor orientation (robot-relative 6D)

        Call this every tick (50 Hz) BEFORE compute_observation().

        Args:
            raw_body_poses: (24, 7) raw XRT body poses per joint
                [x, y, z, qx, qy, qz, qw].  No coordinate transform applied.
            robot_base_quat_wxyz: (4,) robot base quaternion [w,x,y,z].
        """
        raw = np.asarray(raw_body_poses, dtype=np.float64).reshape(24, 7)
        robot_q = np.asarray(robot_base_quat_wxyz, dtype=np.float64)

        # ── 3a. Global → local SMPL rotations ────────────────────────────
        global_orient, body_pose = self._compute_from_body_poses(raw)

        # ── 3b. SMPL FK + coordinate transforms ──────────────────────────
        smpl_joints_local, body_quat = self._process_smpl_joints(
            global_orient, body_pose
        )

        # ── 3c. Wrist retargeting ────────────────────────────────────────
        wrist_angles = self._compute_wrist_angles(body_pose)

        # ── 3d. Heading correction (robot-relative body_quat) ─────────────
        first_frame = not self._anchor_initialized
        if first_frame:
            init_heading = _calc_heading_quat(robot_q)
            data_heading_inv = _calc_heading_quat_inv(body_quat)
            self._apply_delta_heading = _quat_mul(init_heading, data_heading_inv)
            self._anchor_initialized = True

        # Store heading-corrected body_quat; anchor_6d is computed at
        # encoder-obs build time using the CURRENT robot base quat
        # (matching C++ GatherMotionAnchorOrientationMutiFrame which uses
        #  the same current base_quat for all 10 frames).
        new_ref_root_rot = _quat_mul(self._apply_delta_heading, body_quat)

        joints_flat = smpl_joints_local.flatten().astype(np.float32)
        wrist_flat = wrist_angles.astype(np.float32)

        # ── 3e. Push to encoder history buffers ───────────────────────────
        # On the first frame, fill the WHOLE window with the same data
        # (matches C++ clamping: when fewer frames exist than the window,
        # repeat the last available frame).
        if first_frame:
            for _ in range(self._enc_smpl_joints.maxlen):
                self._enc_smpl_joints.append(joints_flat.copy())
                self._enc_ref_body_quat.append(new_ref_root_rot.copy())
                self._enc_wrist_joints.append(wrist_flat.copy())
        else:
            self._enc_smpl_joints.append(joints_flat)
            self._enc_ref_body_quat.append(new_ref_root_rot)
            self._enc_wrist_joints.append(wrist_flat)

        self._smpl_updated_this_tick = True

    # ── Public: robot-motion reference input (encoder mode 'g1') ──────────

    def update_robot_ref(self, joint_pos_mj, joint_vel_mj, ref_root_quat_wxyz,
                         robot_base_quat_wxyz):
        """Feed one frame of robot-motion reference for the g1 encoder.

        The g1 encoder (mode 0) consumes reference joint positions/velocities
        plus a robot-relative anchor orientation — the official pipeline's
        motion_joint_{positions,velocities}_* and motion_anchor_orientation_*
        terms — fed here from a live retargeted / replayed 50 Hz stream
        instead of a preloaded motion clip.

        Call this every tick (50 Hz) BEFORE compute_observation(), mirroring
        update_smpl_data() in smpl mode.

        Args:
            joint_pos_mj: (29,) reference joint positions, MuJoCo order,
                absolute radians (NOT offsets from the default pose).
            joint_vel_mj: (29,) reference joint velocities, MuJoCo order.
            ref_root_quat_wxyz: (4,) reference root orientation [w,x,y,z].
            robot_base_quat_wxyz: (4,) CURRENT robot base quaternion [w,x,y,z];
                used on the first frame to calibrate the heading anchor
                (delta = heading(robot) ⊗ heading_inv(reference)), exactly like
                the SMPL anchor init / the official UpdateHeadingState.
        """
        jpos_il = np.asarray(joint_pos_mj, dtype=np.float32).reshape(
            self.N_JOINTS)[self.MUJOCO_TO_ISAACLAB]
        jvel_il = np.asarray(joint_vel_mj, dtype=np.float32).reshape(
            self.N_JOINTS)[self.MUJOCO_TO_ISAACLAB]
        ref_q = np.asarray(ref_root_quat_wxyz, dtype=np.float64).reshape(4)
        robot_q = np.asarray(robot_base_quat_wxyz, dtype=np.float64).reshape(4)

        first_frame = not self._anchor_initialized
        if first_frame:
            init_heading = _calc_heading_quat(robot_q)
            ref_heading_inv = _calc_heading_quat_inv(ref_q)
            self._apply_delta_heading = _quat_mul(init_heading, ref_heading_inv)
            self._anchor_initialized = True

        # Heading-corrected ref root quat; the anchor 6D is computed at
        # encoder-obs build time against the CURRENT robot base quat (same
        # convention as the SMPL anchor).
        new_ref_root_rot = _quat_mul(self._apply_delta_heading, ref_q)

        if first_frame:
            for _ in range(self._enc_g1_jpos.maxlen):
                self._enc_g1_jpos.append(jpos_il.copy())
                self._enc_g1_jvel.append(jvel_il.copy())
                self._enc_g1_ref_quat.append(new_ref_root_rot.copy())
        else:
            self._enc_g1_jpos.append(jpos_il)
            self._enc_g1_jvel.append(jvel_il)
            self._enc_g1_ref_quat.append(new_ref_root_rot)

        self._g1_updated_this_tick = True

    # ── SMPL pipeline helpers ─────────────────────────────────────────────

    def _compute_from_body_poses(self, raw):
        """Convert raw XRT body poses to SMPL local axis-angle.

        Applies 180° Y-flip then computes parent-relative local rotations
        using the SMPL kinematic tree.

        Args:
            raw: (24, 7) per joint [x, y, z, qx, qy, qz, qw]

        Returns:
            global_orient: (3,) axis-angle for root (joint 0)
            body_pose:     (63,) axis-angle for joints 1-21
        """
        quats_xyzw = raw[:, 3:]                     # (24, 4) xyzw
        global_rots = Rotation.from_quat(quats_xyzw)  # scipy uses xyzw

        # 180° Y-flip (applied on the right = body-frame post-multiply)
        y_flip = Rotation.from_rotvec([0.0, np.pi, 0.0])
        global_rots_flipped = global_rots * y_flip

        # Parent-relative local rotations
        local_rots = []
        for i in range(24):
            parent = self._SMPL_PARENT_INDICES[i]
            if parent == -1:
                local_rots.append(global_rots_flipped[i])
            else:
                local_rots.append(
                    global_rots_flipped[parent].inv() * global_rots_flipped[i]
                )

        global_orient = local_rots[0].as_rotvec()    # (3,)
        body_pose = np.concatenate(
            [local_rots[i].as_rotvec() for i in range(1, 22)]
        )                                             # (63,) joints 1-21
        return global_orient, body_pose

    def _process_smpl_joints(self, global_orient, body_pose):
        """Run SMPL FK and coordinate transforms to get root-local joints.

        Pipeline (matching official pico_manager_thread_server.py):
          1. axis-angle → quaternion
          2. Y-up → Z-up via Rot_x(90°)
          3. FK via compute_human_joints
          4. Remove SMPL base rotation → body_quat
          5. Root-local joints = inv(body_quat) × FK_joints

        Args:
            global_orient: (3,) axis-angle root orientation
            body_pose:     (63,) axis-angle joints 1-21

        Returns:
            smpl_joints_local: (24, 3) root-local joint positions
            body_quat_np:      (4,)    pelvis quaternion [w,x,y,z]
        """
        go_t = torch.from_numpy(global_orient).float().unsqueeze(0)    # (1, 3)
        bp_t = torch.from_numpy(body_pose[:63]).float().unsqueeze(0)   # (1, 63)

        # 1. Global orient → quaternion (wxyz)
        quat = _torch_aa_to_quat(go_t)                                # (1, 4)

        # 2. Y-up → Z-up: Rot_x(90°) × quat  (w_last=False → wxyz)
        rot_x_90 = _torch_aa_to_quat(
            torch.tensor([[np.pi / 2, 0.0, 0.0]], dtype=torch.float32)
        )
        quat_zup = _torch_quat_mul(rot_x_90, quat)                   # (1, 4)

        # 3. Back to axis-angle for FK input
        orient_new = _torch_quat_to_aa(quat_zup)                      # (1, 3)

        # 4. SMPL forward kinematics → (1, 24, 3) world-frame joints
        joints = compute_human_joints(
            bp_t, orient_new,
            human_joints_info_path=_HUMAN_JOINTS_INFO_PATH,
        )

        # 5. Remove SMPL base rotation → body_quat
        #    body_quat = quat_zup × conj([0.5, 0.5, 0.5, 0.5])
        base_rot_conj = _torch_quat_conjugate(
            torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
        )
        body_quat = _torch_quat_mul(quat_zup, base_rot_conj)         # (1, 4)

        # 6. Root-local joint positions
        bqi = _torch_quat_inv(body_quat)                              # (1, 4)
        bqi = bqi.unsqueeze(1).expand(-1, joints.shape[1], -1)        # (1, 24, 4)
        smpl_joints_local = _torch_quat_apply(bqi, joints)            # (1, 24, 3)

        # Convert to numpy
        smpl_joints_local_np = smpl_joints_local.squeeze(0).detach().numpy()
        body_quat_np = body_quat.squeeze(0).detach().numpy().astype(np.float64)
        return smpl_joints_local_np, body_quat_np

    def _compute_wrist_angles(self, body_pose):
        """Compute G1 wrist angles from SMPL elbow/wrist via swing-twist.

        Decomposes elbow rotations around the Y axis, combines swing
        component with wrist rotation to produce roll / pitch / yaw
        for each hand.

        The official pipeline stores wrist angles into a 29-element joint_pos
        array in IsaacLab order, then extracts indices {23,24,25,26,27,28}
        for the encoder.  This gives the interleaved ordering:
          [L_roll, R_roll, L_pitch, R_pitch, L_yaw, R_yaw]

        L_pitch has a double negation in the official code:
          g1_l_wrist_pitch = -l_wrist_euler[1]
          joint_pos[25]    = -g1_l_wrist_pitch  →  +l_wrist_euler[1]

        Args:
            body_pose: (63,) axis-angle for SMPL joints 1-21

        Returns:
            (6,) [L_roll, R_roll, L_pitch, R_pitch, L_yaw, R_yaw]
                in IsaacLab wrist order matching the encoder expectation.
        """
        bp = body_pose.reshape(21, 3)
        y_axis = np.array([0.0, 1.0, 0.0])

        def _swing_euler(elbow_aa):
            """Swing Euler angles from elbow axis-angle, zeros if identity."""
            if np.linalg.norm(elbow_aa) < 1e-8:
                return np.zeros(3)
            _, q_swing = _decompose_rotation_aa(
                elbow_aa.reshape(1, 3), y_axis
            )
            # wxyz → xyzw for scipy
            return Rotation.from_quat(
                q_swing[0, [1, 2, 3, 0]]
            ).as_euler("XYZ")

        # Left arm
        l_swing_e = _swing_euler(bp[self._SMPL_L_ELBOW_IDX])
        l_wrist_e = Rotation.from_rotvec(bp[self._SMPL_L_WRIST_IDX]).as_euler("XYZ")
        l_roll  = l_swing_e[0] + l_wrist_e[0]
        l_pitch = l_wrist_e[1]   # official: -(-l_wrist_euler[1]) = +l_wrist_euler[1]
        l_yaw   = l_swing_e[2] + l_wrist_e[2]

        # Right arm
        r_swing_e = _swing_euler(bp[self._SMPL_R_ELBOW_IDX])
        r_wrist_e = Rotation.from_rotvec(bp[self._SMPL_R_WRIST_IDX]).as_euler("XYZ")
        r_roll  = -(r_swing_e[0] + r_wrist_e[0])
        r_pitch = -r_wrist_e[1]
        r_yaw   = r_swing_e[2] + r_wrist_e[2]

        # IsaacLab wrist order: indices {23,24,25,26,27,28} in the 29-joint array
        # = [L_roll, R_roll, L_pitch, R_pitch, L_yaw, R_yaw]
        return np.array(
            [l_roll, r_roll, l_pitch, r_pitch, l_yaw, r_yaw],
            dtype=np.float32,
        )

    # ── BasePolicy interface ─────────────────────────────────────────────

    def compute_observation(self, robot_state: Dict) -> np.ndarray:
        """Compute observation for SONIC (smpl mode 2, g1 mode 0, or latent).

        Internally runs the encoder to produce 64-dim tokens, then builds the
        994-dim decoder observation.  The server loop calls
        ``self.policy(obs_tensor)`` afterwards to run the decoder.

        smpl mode consumes frames fed via update_smpl_data(); g1 mode consumes
        frames fed via update_robot_ref(); latent mode skips the encoder and
        uses tokens injected via set_tokens().

        Args:
            robot_state: Dict from env.get_pos():
                root_rot [4] (w,x,y,z), root_ang_vel [3],
                body_pos [29] (MuJoCo order), body_vel [29]

        Returns:
            Decoder observation vector, shape (994,).
        """
        # ── 1. Update decoder proprioception history ─────────────────────
        quat = robot_state['root_rot']
        ang_vel = robot_state['root_ang_vel'].astype(np.float32)
        body_pos_mj = robot_state['body_pos'].astype(np.float32)   # MuJoCo order
        body_vel_mj = robot_state['body_vel'].astype(np.float32)

        # Remap to IsaacLab order for decoder
        body_pos_il = body_pos_mj[self.MUJOCO_TO_ISAACLAB] - self.DEFAULT_ANGLES_MUJOCO[self.MUJOCO_TO_ISAACLAB]
        body_vel_il = body_vel_mj[self.MUJOCO_TO_ISAACLAB]
        gravity = _quat_rotate_inverse(quat, np.array([0., 0., -1.]))

        self._dec_ang_vel.append(ang_vel)
        self._dec_joint_pos.append(body_pos_il)
        self._dec_joint_vel.append(body_vel_il)
        self._dec_last_act.append(self.last_action.copy())   # IsaacLab order
        self._dec_gravity.append(gravity)

        # ── 1b. Latent mode: skip the encoder entirely ───────────────────
        # In encoder_mode='latent', the high-level policy publishes the 64-dim
        # decoder tokens directly via set_tokens(); compute_observation just
        # updates the proprio history (above) and assembles the decoder obs
        # from self._tokens + the 930-dim proprio history.
        if self.encoder_mode == 'latent':
            return self._build_decoder_obs()

        robot_q = np.asarray(quat, dtype=np.float64)

        # ── 2. Build encoder observation for the active mode ─────────────
        # If no fresh reference frame arrived this tick, pin the cached
        # anchor quats to the robot's current heading so the anchor term
        # stays in-distribution while the stream is idle.
        if self.encoder_mode == 'smpl':
            if not self._smpl_updated_this_tick:
                heading_quat = _calc_heading_quat(robot_q)
                for i in range(len(self._enc_ref_body_quat)):
                    self._enc_ref_body_quat[i] = heading_quat.copy()
            self._smpl_updated_this_tick = False
            enc_obs = self._build_encoder_obs_smpl(robot_q)
        else:  # 'g1'
            if not self._g1_updated_this_tick:
                heading_quat = _calc_heading_quat(robot_q)
                for i in range(len(self._enc_g1_ref_quat)):
                    self._enc_g1_ref_quat[i] = heading_quat.copy()
            self._g1_updated_this_tick = False
            enc_obs = self._build_encoder_obs_g1(robot_q)

        # ── 3. Run encoder ───────────────────────────────────────────────
        self._tokens = self._run_encoder(enc_obs)

        # ── 4. Build decoder observation ─────────────────────────────────
        return self._build_decoder_obs()

    def set_tokens(self, latent_64: np.ndarray) -> None:
        """Externally inject the 64-dim decoder input tokens.

        Used in encoder_mode='latent' to bypass the encoder entirely. The next
        compute_observation() call assembles the decoder obs from these tokens
        plus the standard proprioception history.
        """
        arr = np.asarray(latent_64, dtype=np.float32).reshape(self.TOKEN_DIM)
        self._tokens[:] = arr

    def process_action(self, raw_action: np.ndarray) -> np.ndarray:
        """Convert raw decoder output to joint position targets.

        Args:
            raw_action: [29] normalised action in IsaacLab order (decoder output).

        Returns:
            action_body: [29] joint position targets in MuJoCo order (radians).
                q_target[mj] = default[mj] + action[il] * scale[mj]
        """
        self.update_last_action(raw_action)
        action = np.clip(raw_action, -10.0, 10.0)
        # raw_action[MUJOCO_TO_ISAACLAB] reindexes so element mj gets action[il]
        q_target = (
            self.DEFAULT_ANGLES_MUJOCO
            + action[self.ISAACLAB_TO_MUJOCO] * self.ACTION_SCALE
        )
        return q_target.astype(np.float32)

    def reset(self):
        """Reset all policy state."""
        self._init_all_buffers()
        self.last_action[:] = 0.0

    def reset_anchor(self):
        """Reset anchor heading so it re-initializes on the next reference frame.

        Call when resuming teleop to re-calibrate heading alignment between
        the operator (SMPL frame in smpl mode, retargeted robot reference in
        g1 mode) and the robot.
        """
        self._anchor_initialized = False
        self._apply_delta_heading = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # ── Private: build observation vectors ───────────────────────────────

    def _sample_frames(self, dq, slot: str):
        """Sample a layout slot's n_frames from its rolling window, oldest→newest.

        The deque holds the last (n_frames-1)*step+1 frames at 50 Hz; taking
        every `step`-th entry from the oldest reproduces the official deploy
        app's [current, current+step, ...] future-frame gather on a streamed
        motion, whose playback frame trails the newest received frame by the
        window length.
        """
        _, n_frames, step = self._layout[slot]
        seq = list(dq)
        return [seq[i * step] for i in range(n_frames)]

    def _anchor_6d(self, ref_quats, robot_q):
        """Anchor 6D rows for the given heading-corrected ref quats.

        Computed at build time (not cached per-frame) so that ALL frames use
        the CURRENT robot base quat — matching the official C++
        GatherMotionAnchorOrientationMutiFrame behaviour:
        rot_to_6d(conj(base_quat) ⊗ ref_quat), first two rotation-matrix
        columns flattened row-wise.
        """
        robot_q_conj = _quat_conjugate(robot_q)
        anchor = np.zeros((len(ref_quats), 6), dtype=np.float32)
        for i, ref_quat in enumerate(ref_quats):
            base_to_ref = _quat_mul(robot_q_conj, ref_quat)
            anchor[i] = _rot_matrix_to_6d(_quat_to_rot_matrix(base_to_ref))
        return anchor

    def _build_encoder_obs_smpl(self, robot_q):
        """Build the encoder observation for SMPL mode (encoder mode 2).

        Active slots (offsets per self._layout, everything else zero — the
        official app zero-fills all slots not required by the active mode):
            [0:4]        encoder_mode_4 = [2, 0, 0, 0]
            smpl_joints  n_frames x 24 x 3
            smpl_anchor  n_frames x 6
            wrists       n_frames x 6

        Args:
            robot_q: (4,) current robot base quaternion [w,x,y,z] (float64).
        """
        obs = np.zeros(self.ENCODER_OBS_DIM, dtype=np.float32)
        obs[0] = self.MODE_SCALARS['smpl']

        j_off, j_n, _ = self._layout['smpl_joints']
        a_off, a_n, _ = self._layout['smpl_anchor']
        w_off, w_n, _ = self._layout['wrists']

        smpl_joints = np.array(self._sample_frames(self._enc_smpl_joints, 'smpl_joints'),
                               dtype=np.float32)                       # (n, 72)
        smpl_anchor = self._anchor_6d(
            self._sample_frames(self._enc_ref_body_quat, 'smpl_anchor'), robot_q)
        wrist = np.array(self._sample_frames(self._enc_wrist_joints, 'wrists'),
                         dtype=np.float32)                             # (n, 6)

        obs[j_off : j_off + j_n * self.N_SMPL_JOINTS * 3] = smpl_joints.flatten()
        obs[a_off : a_off + a_n * 6] = smpl_anchor.flatten()
        obs[w_off : w_off + w_n * 6] = wrist.flatten()
        return obs

    def _build_encoder_obs_g1(self, robot_q):
        """Build the encoder observation for g1 mode (encoder mode 0).

        Active slots (offsets per self._layout, everything else zero):
            [0:4]      encoder_mode_4 = [0, 0, 0, 0]
            g1_jpos    n_frames x 29   reference joint positions (IsaacLab
                       order, absolute radians)
            g1_jvel    n_frames x 29   reference joint velocities
            g1_anchor  n_frames x 6    robot-relative ref root orientation 6D

        Args:
            robot_q: (4,) current robot base quaternion [w,x,y,z] (float64).
        """
        obs = np.zeros(self.ENCODER_OBS_DIM, dtype=np.float32)
        obs[0] = self.MODE_SCALARS['g1']

        p_off, p_n, _ = self._layout['g1_jpos']
        v_off, v_n, _ = self._layout['g1_jvel']
        a_off, a_n, _ = self._layout['g1_anchor']

        jpos = np.array(self._sample_frames(self._enc_g1_jpos, 'g1_jpos'),
                        dtype=np.float32)                              # (n, 29)
        jvel = np.array(self._sample_frames(self._enc_g1_jvel, 'g1_jvel'),
                        dtype=np.float32)                              # (n, 29)
        anchor = self._anchor_6d(
            self._sample_frames(self._enc_g1_ref_quat, 'g1_anchor'), robot_q)

        obs[p_off : p_off + p_n * self.N_JOINTS] = jpos.flatten()
        obs[v_off : v_off + v_n * self.N_JOINTS] = jvel.flatten()
        obs[a_off : a_off + a_n * 6] = anchor.flatten()
        return obs

    def _run_encoder(self, enc_obs):
        """Run encoder ONNX model.  Returns 64-dim token vector."""
        if self.encoder_wrapper is None:
            return np.zeros(self.TOKEN_DIM, dtype=np.float32)

        enc_tensor = torch.from_numpy(enc_obs[np.newaxis]).float()
        if self.device.startswith('cuda'):
            enc_tensor = enc_tensor.to(self.device)
        
        tokens = self.encoder_wrapper(enc_tensor)
        # print("encoder tokens: ", tokens[0:10])
        return tokens.detach().cpu().numpy().squeeze().astype(np.float32)

    def _build_decoder_obs(self):
        """Build 994-dim decoder observation from encoder tokens + robot state history.

        Layout:
            [0:64]      token_state                         (64)
            [64:94]     his_base_angular_velocity           (10 x 3)
            [94:384]    his_body_joint_positions             (10 x 29, IsaacLab order)
            [384:674]   his_body_joint_velocities            (10 x 29, IsaacLab order)
            [674:964]   his_last_actions                     (10 x 29, IsaacLab order)
            [964:994]   his_gravity_dir                      (10 x 3)
        """
        obs = np.zeros(self.DECODER_OBS_DIM, dtype=np.float32)

        obs[self.DEC_TOKEN_OFFSET     : self.DEC_TOKEN_OFFSET     + 64]  = self._tokens
        obs[self.DEC_ANG_VEL_OFFSET   : self.DEC_ANG_VEL_OFFSET   + 30]  = np.array(self._dec_ang_vel).flatten()
        obs[self.DEC_JOINT_POS_OFFSET : self.DEC_JOINT_POS_OFFSET + 290] = np.array(self._dec_joint_pos).flatten()
        obs[self.DEC_JOINT_VEL_OFFSET : self.DEC_JOINT_VEL_OFFSET + 290] = np.array(self._dec_joint_vel).flatten()
        obs[self.DEC_LAST_ACT_OFFSET  : self.DEC_LAST_ACT_OFFSET  + 290] = np.array(self._dec_last_act).flatten()
        obs[self.DEC_GRAVITY_OFFSET   : self.DEC_GRAVITY_OFFSET   + 30]  = np.array(self._dec_gravity).flatten()
        return obs

    def update_last_action(self, raw_action: np.ndarray):
        self.last_action = raw_action.copy()
