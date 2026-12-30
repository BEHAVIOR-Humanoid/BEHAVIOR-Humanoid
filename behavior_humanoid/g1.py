"""G1 model paths, joint layout and link names for MuJoCo and the Isaac renderer."""
from __future__ import annotations

import functools
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ─────────────────────────────── actuation ─────────────────────────────────────────
# Isaac orders DOFs its own way; everything here is in MJCF order. Joint NAMES are the only
# shared anchor, and a stale table does not raise — it writes the knee angle into the elbow.

#: The MJCF bhddl assembles from, and the one every backend loads.
G1_XML = str(Path(os.environ.get("BHDDL_ASSET_ROOT") or REPO / "assets") / "g1" / "g1_29dof_with_twist2_neck.xml")


@functools.lru_cache(maxsize=None)
def neck_transmission_ratio(xml: str = G1_XML) -> float:
    """The neck's gear ratio, read from the MJCF that defines it.

    The MJCF equality couples `neck_yaw_driven` to `neck_yaw`. Its linear coefficient
    gives the ratio used to initialize the driven joint's position and velocity.

    Read on first use, not at import: a node that only speaks the state layout (the
    recorder, the SONIC controller) must not need the robot files on disk.
    """
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(xml).getroot()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{xml} not found. Download the assets into {REPO / 'assets'} (README, "
            f"\"Assets and checkpoints\").") from None
    eq = root.find("equality/joint[@joint1='neck_yaw_driven'][@joint2='neck_yaw']")
    if eq is None or not eq.get("polycoef"):
        raise ValueError(f"{xml}: no neck_yaw_driven <-> neck_yaw equality to read the "
                         f"transmission ratio from")
    return float(eq.get("polycoef").split()[1])

#: The 29 actuated body joints, in MJCF order.
MJ_BODY = [
    'left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint',
    'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint',
    'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint',
    'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint',
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
    'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint',
    'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint',
    'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
    'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint',
    'right_wrist_yaw_joint',
]

#: Neck. `neck_yaw_driven` is the transmission-coupled joint, not an independent DOF.
MJ_NECK = ['neck_yaw', 'neck_yaw_driven', 'neck_pitch']

MJ_LHAND = [
    'left_hand_thumb_0_joint', 'left_hand_thumb_1_joint', 'left_hand_thumb_2_joint',
    'left_hand_middle_0_joint', 'left_hand_middle_1_joint',
    'left_hand_index_0_joint', 'left_hand_index_1_joint',
]
MJ_RHAND = [n.replace('left', 'right') for n in MJ_LHAND]

#: qvel segment -> (start, stop). MJCF TREE order, not the table order above: the tree puts
#: each hand under its own arm. PhysicsExecutor asserts this against the compiled model.
_N_LEG, _N_WAIST, _N_ARM = 12, 3, 7


def _qvel_spans():
    out, at = {"root": (0, 6)}, 6
    for key, n in (("legs_waist", _N_LEG + _N_WAIST), ("neck", len(MJ_NECK)),
                   ("left_arm", _N_ARM), ("left_hand", len(MJ_LHAND)),
                   ("right_arm", _N_ARM), ("right_hand", len(MJ_RHAND))):
        out[key] = (at, at + n)
        at += n
    return out


QVEL_SPAN = _qvel_spans()
ROBOT_NV = QVEL_SPAN["right_hand"][1]           # 52
ROBOT_NQ = ROBOT_NV + 1                         # the free joint's quaternion

_LEFT_HAND_CTRL = slice(22, 29)
_RIGHT_HAND_CTRL = slice(36, 43)


def write_ctrl(ctrl, body, left_hand, right_hand, neck) -> None:
    ctrl[:22] = body[:22]
    ctrl[_LEFT_HAND_CTRL] = left_hand
    ctrl[29:36] = body[22:29]
    ctrl[_RIGHT_HAND_CTRL] = right_hand
    ctrl[43:45] = neck


def hand_command_indices(model):
    """Map hand positions and velocities from the state layout to env.step actuator order."""
    import numpy as np

    order = {}
    for hand, actuators in (("left_hand", _LEFT_HAND_CTRL), ("right_hand", _RIGHT_HAND_CTRL)):
        joints = model.actuator_trnid[actuators, 0]
        start, stop = QVEL_SPAN[hand]
        indices = model.jnt_dofadr[joints] - start
        # The floating base quaternion takes one more qpos slot than qvel.
        positions = model.jnt_qposadr[joints] - (start + 1)
        if (np.any(joints < 0) or sorted(indices) != list(range(stop - start))
                or not np.array_equal(positions, indices)):
            raise ValueError(f"{hand} actuators do not match the G1 hand state")
        order[hand] = indices
    return order


#: The flat state vector every node speaks: what the physics node emits at 1 kHz, what the
#: recorder writes, what the policy reads. Sized from the tables above, because that is
#: what it is — 29 body joints, 7 per hand, and the neck's 2 INDEPENDENT dofs
#: (neck_yaw_driven follows neck_yaw by the equality above and is never commanded).
#:
#: The dims are robot facts and move with the asset. The ORDER is wire protocol, frozen
#: into every recorded episode on disk: reordering these entries silently misreads them.
STATE_LAYOUT = (
    ("root_pos", 3), ("root_rot", 4), ("root_vel", 3), ("root_ang_vel", 3),
    ("body_pos", len(MJ_BODY)), ("body_vel", len(MJ_BODY)),
    ("hand_left_pos", len(MJ_LHAND)), ("hand_left_vel", len(MJ_LHAND)),
    ("hand_right_pos", len(MJ_RHAND)), ("hand_right_vel", len(MJ_RHAND)),
    ("neck_pos", len(MJ_NECK) - 1), ("neck_vel", len(MJ_NECK) - 1),
)
STATE_DIM = sum(d for _, d in STATE_LAYOUT)


def _spans():
    out, at = {}, 0
    for name, dim in STATE_LAYOUT:
        out[name] = (at, at + dim)
        at += dim
    return out


#: field -> (start, stop) into the flat state.
STATE_SPAN = _spans()

#: `BHDDLEnv.get_pos()` names four of the fields the other way round.
STATE_ENV_KEY = {
    "hand_left_pos": "left_hand_pos", "hand_left_vel": "left_hand_vel",
    "hand_right_pos": "right_hand_pos", "hand_right_vel": "right_hand_vel",
}


# ────────────────────────────── visual asset ──────────────────────────────────────

#: The DRAW-ONLY asset: no collision meshes, no joints, no ArticulationRootAPI. Its 50
#: links are flat sibling Xforms, which is the shape a node that only draws wants — MuJoCo
#: computes each world pose and the renderer writes it on, the same path the scene objects
#: take. BH_G1_USD overrides.
G1_USD = os.environ.get("BH_G1_USD") or str(REPO / "assets" / "g1" / "g1_nocol_split.usd")

#: BHDDL copies this wrist camera preset from the robot MJCF into the scene.
WRIST_CAMERA_KEY = "bh_wrist_camera"

#: Policy rollouts can request these cameras by name.
#: Live teleop draws their mounts without rendering the wrist views.
WRIST_CAMERAS = ("left_wrist_camera", "right_wrist_camera")

#: Policy records this scene metadata in trial.json.
ROBOT_VARIANT_KEY = "bh_robot_variant"


def scene_wrist_camera(root) -> str | None:
    """The wrist camera preset an assembled scene's robot carries (ElementTree root)."""
    text = root.find(f"custom/text[@name='{WRIST_CAMERA_KEY}']")
    return (text.get("data") or None) if text is not None else None


def g1_usd_for(wrist_camera: str | None) -> str:
    """The visual asset matching the scene's robot. BH_G1_USD still wins."""
    if os.environ.get("BH_G1_USD") or not wrist_camera:
        return G1_USD
    return str(REPO / "assets" / "g1" / f"g1_nocol_split_wrist_{wrist_camera}.usda")

#: The link every other pose is quoted against, and the one the follow camera aims at.
ROOT_LINK = "pelvis"

#: USD prims the MJCF has no body for -> the reported link each is rigidly fixed to.
#: The URDF export kept fixed-joint links as separate prims; the MJCF compiler fused them
#: into their parent, so nothing reports them and without an anchor they stay at the spawn
#: pose. The offset is derived from the USD's own authored rest transforms, and comes out
#: equal to the fixed-joint origins in Unitree's g1_29dof_rev_1_0.urdf — that is the check.
LINK_ANCHOR = {
    "pelvis_contour_link": "pelvis",
    "logo_link": "torso_link",
    "left_hand_palm_link": "left_wrist_yaw_link",
    "right_hand_palm_link": "right_wrist_yaw_link",
}
