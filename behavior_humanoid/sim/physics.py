"""SONIC PD control, physics substeps and robot state for a compiled scene."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import mujoco

from bhddl.mujoco.scene.scene import CompiledScene

from behavior_humanoid.config import ASSETS_DIR

# The robot occupies the first contiguous dofs (merged first, free joint at qpos[0]).
# Sizes and the qvel segment map are derived from the joint tables in g1;
# _verify_robot_layout asserts the compiled model agrees.
#: Read from the MJCF's own <equality>, not copied — see g1.neck_transmission_ratio.
from behavior_humanoid.g1 import (
    MJ_BODY, MJ_LHAND, MJ_NECK, MJ_RHAND, QVEL_SPAN,
    neck_transmission_ratio, write_ctrl,
    ROBOT_NQ, ROBOT_NV)


# Gains & default pose — THE SONIC body gains, shared with base.py and the replays
#
#     kp = armature * w^2             w = 2*pi*10 rad/s
#     kd = 2 * zeta * armature * w    zeta = 2.4        ankle, waist: 2x both
#
# The armatures are stated by the MJCF, but kept as literals on purpose: the policy was
# TRAINED against these gains, so a new asset must not retune the controller under it.
# Check them by hand when the robot changes. Everything else here is tuning.

OMEGA = 10 * 2 * np.pi
ZETA = 2.4

#: Motor armatures, as the MJCF authors them on the joints these drive:
#: 7520_22, 7520_14, 5020, 4010.
_A22, _A14, _A50, _A40 = 0.025101925, 0.010177520, 0.003609725, 0.00425


def body_gains(dtype=np.float64):
    """(kp, kd, torque_limit) for the 29 body joints, in MuJoCo order.

    torque_limit is deliberately 1000 — no software clamp. MuJoCo clamps in-engine from the
    MJCF's own actuatorfrcrange, and a second limit here would only hide that.
    """
    w, w2, z = OMEGA, OMEGA * OMEGA, ZETA
    a22, a14, a50, a40 = _A22, _A14, _A50, _A40
    kp = np.array([
        a22*w2, a22*w2, a14*w2, a22*w2, a50*w2*2, a50*w2*2,       # left leg (2x ankle)
        a22*w2, a22*w2, a14*w2, a22*w2, a50*w2*2, a50*w2*2,       # right leg (2x ankle)
        a14*w2*2, a50*w2*2, a50*w2*2,                             # waist (2x all)
        a50*w2, a50*w2, a50*w2, a50*w2, a50*w2, a40*w2, a40*w2,   # left arm
        a50*w2, a50*w2, a50*w2, a50*w2, a50*w2, a40*w2, a40*w2,   # right arm
    ], dtype=dtype)
    kd = np.array([
        2*z*a22*w, 2*z*a22*w, 2*z*a14*w, 2*z*a22*w, 2*z*a50*w*2, 2*z*a50*w*2,
        2*z*a22*w, 2*z*a22*w, 2*z*a14*w, 2*z*a22*w, 2*z*a50*w*2, 2*z*a50*w*2,
        2*z*a14*w*2, 2*z*a50*w*2, 2*z*a50*w*2,
        2*z*a50*w, 2*z*a50*w, 2*z*a50*w, 2*z*a50*w, 2*z*a50*w, 2*z*a40*w, 2*z*a40*w,
        2*z*a50*w, 2*z*a50*w, 2*z*a50*w, 2*z*a50*w, 2*z*a50*w, 2*z*a40*w, 2*z*a40*w,
    ], dtype=dtype)
    return kp, kd, np.full(len(MJ_BODY), 1000.0, dtype=dtype)


@dataclass(frozen=True)
class SonicGains:
    stiffness_body: np.ndarray = field(default_factory=lambda: body_gains()[0])
    damping_body: np.ndarray = field(default_factory=lambda: body_gains()[1])
    torque_limits_body: np.ndarray = field(default_factory=lambda: body_gains()[2])
    # hands/neck are MuJoCo position actuators — targets pass straight through.


def _default_body_pos() -> np.ndarray:
    return np.load(ASSETS_DIR / "default_qpos_calibrated.npz")["qpos"].reshape(36)[7:36].astype(np.float64).copy()


@dataclass(frozen=True)
class DefaultRobotPose:
    """Clean BHDDL-init robot pose."""
    root_pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.793]))
    root_rot: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    body_pos: np.ndarray = field(default_factory=_default_body_pos)
    left_hand_pos: np.ndarray = field(default_factory=lambda: np.zeros(7))
    right_hand_pos: np.ndarray = field(default_factory=lambda: np.zeros(7))
    neck_pos: np.ndarray = field(default_factory=lambda: np.zeros(2))


# PhysicsExecutor

class PhysicsExecutor:
    """PD + mj_step on a borrowed scene. Reads/writes only robot dofs + ctrl."""

    def __init__(self, scene: CompiledScene, gains: SonicGains = SonicGains(),
                 sim_dt: float = 0.001, control_hz: int = 50):
        self._scene = scene
        self._gains = gains
        self.sim_dt = sim_dt
        scene.model.opt.timestep = sim_dt
        self.decimation = int(round(1.0 / (control_hz * sim_dt)))   # 20
        if scene.model.nv < ROBOT_NV or scene.model.nq < ROBOT_NQ:
            raise ValueError(
                f"model too small for robot layout (nq={scene.model.nq}, nv={scene.model.nv})")
        self._verify_robot_layout()
        # Preallocated buffers for the 1 kHz substep hot path (avoids per-tick concatenate/dict).
        self._body_pos_buf = np.empty(29)
        self._body_vel_buf = np.empty(29)
        self._torque_buf = np.empty(29)

    def _verify_robot_layout(self) -> None:
        """Assert the compiled model lays the robot out the way g1 says it does.

        The hot path slices qpos/qvel by those numbers. A reordered or swapped robot XML
        would otherwise be read with the wrong slices, silently — this makes it a loud
        startup failure instead. One-time.
        """
        m = self._scene.model
        def _dof(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return int(m.jnt_dofadr[j]) if j >= 0 else None
        segments = {
            "legs_waist": MJ_BODY[:15], "neck": MJ_NECK, "left_arm": MJ_BODY[15:22],
            "left_hand": MJ_LHAND, "right_arm": MJ_BODY[22:29], "right_hand": MJ_RHAND,
        }
        for key, joints in segments.items():
            start, stop = QVEL_SPAN[key]
            got = [_dof(n) for n in joints]
            if got != list(range(start, stop)):
                raise ValueError(
                    f"robot qvel layout mismatch: {key} should occupy qvel[{start}:{stop}], "
                    f"model puts {joints[0]!r}..{joints[-1]!r} at {got} — the slices in "
                    f"PhysicsExecutor and the replay adapters are invalid for this model")

    def _read_body(self, q, v):
        """Fill the preallocated body pos/vel buffers by slice-copy — same 29-dof layout as
        get_state's body_pos/body_vel, but no concatenate/dict. For the 1 kHz substep only."""
        bp = self._body_pos_buf
        bp[0:6] = q[7:13]; bp[6:12] = q[13:19]; bp[12:15] = q[19:22]
        bp[15:22] = q[25:32]; bp[22:29] = q[39:46]
        bv = self._body_vel_buf
        bv[0:6] = v[6:12]; bv[6:12] = v[12:18]; bv[12:15] = v[18:21]
        bv[15:22] = v[24:31]; bv[22:29] = v[38:45]
        return bp, bv

    # ---- stepping -------------------------------------------------------------
    def substep(self, body_target, left_hand_target, right_hand_target, neck_target) -> None:
        """One physics tick: body PD torque + hand/neck position targets, then mj_step.

        Hot path (runs ~1000×/s): reads only body pos/vel into preallocated buffers and computes
        the torque with out= ops. Arithmetic order is preserved verbatim — (target−pos)*kp − vel*kd
        then clip — so results are bit-identical to the old dict-based form."""
        d = self._scene.data
        bp, bv = self._read_body(d.qpos, d.qvel)
        tau = self._torque_buf
        np.subtract(body_target, bp, out=tau)                      # target − pos
        np.multiply(tau, self._gains.stiffness_body, out=tau)      # × kp
        tau -= bv * self._gains.damping_body                       # − vel × kd
        np.clip(tau, -self._gains.torque_limits_body, self._gains.torque_limits_body, out=tau)
        write_ctrl(d.ctrl, tau, left_hand_target, right_hand_target, neck_target)
        mujoco.mj_step(self._scene.model, d)

    def step(
        self, body_action, left_hand_action, right_hand_action, neck_action,
        after_substep=None,
    ) -> None:
        """decimation × substep. No success metrics here (moved to TaskEnv.step)."""
        for _ in range(self.decimation):
            self.substep(body_action, left_hand_action, right_hand_action, neck_action)
            if after_substep is not None:
                after_substep()

    # ---- state I/O ------------------------------------------------------------
    def get_state(self) -> dict:
        """Robot state dict — exact key set of base.get_pos (SonicPolicy consumes this)."""
        q = self._scene.data.qpos
        v = self._scene.data.qvel
        body_pos = np.concatenate([q[7:13], q[13:19], q[19:22], q[25:32], q[39:46]])
        body_vel = np.concatenate([v[6:12], v[12:18], v[18:21], v[24:31], v[38:45]])
        return {
            "root_pos": q[:3], "root_rot": q[3:7], "body_pos": body_pos,
            "left_hand_pos": q[32:39], "right_hand_pos": q[46:53], "neck_pos": q[22:25][[0, 2]],
            "root_vel": v[:3], "root_ang_vel": v[3:6], "body_vel": body_vel,
            "left_hand_vel": v[31:38], "right_hand_vel": v[45:52], "neck_vel": v[21:24][[0, 2]],
        }

    def set_robot_state(self, root_pos, root_rot, body_pos,
                        left_hand_pos, right_hand_pos, neck_pos, forward: bool = True,
                        *, vel: dict | None = None) -> None:
        """Write robot qpos and zero ONLY the robot qvel slice (H5 fix; base.py:491-519's
        ``data.qvel[:] = 0`` wiped object velocities too). Object dofs untouched.
        ``forward=False`` defers mj_forward so a caller can batch several writes then forward once.

        ``vel`` restores the velocity half instead of leaving it zeroed — replay recorded
        both and has to put both back. Keys: root, body, left_hand, right_hand, neck."""
        q = self._scene.data.qpos
        q[:3] = root_pos
        q[3:7] = root_rot
        q[7:13] = body_pos[:6]       # left leg
        q[13:19] = body_pos[6:12]    # right leg
        q[19:22] = body_pos[12:15]   # waist
        q[22] = neck_pos[0]
        q[23] = neck_pos[0] * neck_transmission_ratio()
        q[24] = neck_pos[1]
        q[25:32] = body_pos[15:22]   # left arm
        q[32:39] = left_hand_pos     # left hand
        q[39:46] = body_pos[22:29]   # right arm
        q[46:53] = right_hand_pos    # right hand
        qv = self._scene.data.qvel
        qv[0:ROBOT_NV] = 0.0
        if vel is not None:
            b = vel["body"]
            qv[slice(*QVEL_SPAN["root"])] = vel["root"]
            qv[slice(*QVEL_SPAN["legs_waist"])] = b[:15]
            qv[slice(*QVEL_SPAN["left_arm"])] = b[15:22]
            qv[slice(*QVEL_SPAN["right_arm"])] = b[22:29]
            qv[slice(*QVEL_SPAN["left_hand"])] = vel["left_hand"]
            qv[slice(*QVEL_SPAN["right_hand"])] = vel["right_hand"]
            nk, nv = QVEL_SPAN["neck"][0], vel["neck"]
            qv[nk], qv[nk + 1], qv[nk + 2] = nv[0], nv[0] * neck_transmission_ratio(), nv[1]
        if forward:
            self._scene.forward()
