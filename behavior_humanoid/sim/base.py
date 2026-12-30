import os
import mujoco
import numpy as np
from behavior_humanoid.g1 import neck_transmission_ratio, write_ctrl
from .physics import _default_body_pos, body_gains


ASSET_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "assets")


class MujocoBackend:
    def __init__(self, *, xml_file=None):
        if xml_file is None:
            xml_file = os.path.join(ASSET_ROOT, "g1/g1_29dof_with_twist2_neck.xml")
        elif not os.path.isabs(xml_file):
            xml_file = os.path.join(ASSET_ROOT, "g1", xml_file)

        self.xml_file = xml_file

        self.model = mujoco.MjModel.from_xml_path(xml_file)
        self.model.opt.timestep = 0.001
        self.data = mujoco.MjData(self.model)
        self.sim_dt = 0.001
        self.sim_decimation = int(1 / (50 * self.sim_dt))

        self.default_body_pos = _default_body_pos()
        self.default_root_pos = np.array([0, 0, 0.793])
        self.default_root_rot = np.array([1, 0, 0, 0])
        self.default_neck_pos = np.array([0.0, 0.0])
        self.default_left_hand_pos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.default_right_hand_pos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.stiffness_body, self.damping_body, _ = body_gains()
        self.torque_limits_body = np.full(29, 1000)

    def substep(self, body_target, left_hand_target, right_hand_target, neck_target):
        """Apply the joint targets for one physics tick of duration ``sim_dt``.

        ``step`` calls this method ``sim_decimation`` times per action.
        """
        robot_state = self.get_pos()
        # body: PD torque control
        body_torque = ((body_target - robot_state['body_pos']) * self.stiffness_body
                       - robot_state['body_vel'] * self.damping_body)
        body_torque = np.clip(body_torque, -self.torque_limits_body, self.torque_limits_body)
        # hands + neck: MuJoCo position control (targets passed straight through)
        self.set_ctrl(body_torque, left_hand_target, right_hand_target, neck_target)  # writes data.ctrl + mj_step

    def step(self, body_action, left_hand_action, right_hand_action, neck_action):
        for _ in range(self.sim_decimation):
            self.substep(body_action, left_hand_action, right_hand_action, neck_action)

        # Compute success metrics first (caches results for is_episode_complete)
        info = self.get_success_metrics()
        terminated = self.is_episode_complete()
        return terminated, info

    def reset(
        self,
        root_pos=None,
        root_rot=None,
        body_pos=None,
        left_hand_pos=None,
        right_hand_pos=None,
        neck_pos=None,
        root_qvel=None,
        body_vel=None,
        left_hand_vel=None,
        right_hand_vel=None,
        neck_vel=None,
    ):
        if root_pos is None:
            root_pos = self.default_root_pos
        if root_rot is None:
            root_rot = self.default_root_rot
        if body_pos is None:
            body_pos = self.default_body_pos
        if left_hand_pos is None:
            left_hand_pos = self.default_left_hand_pos
        if right_hand_pos is None:
            right_hand_pos = self.default_right_hand_pos
        if neck_pos is None:
            neck_pos = self.default_neck_pos
        self.set_pos(
            root_pos,
            root_rot,
            body_pos,
            left_hand_pos,
            right_hand_pos,
            neck_pos,
            root_qvel=root_qvel,
            body_vel=body_vel,
            left_hand_vel=left_hand_vel,
            right_hand_vel=right_hand_vel,
            neck_vel=neck_vel,
        )

    def get_pos(self):
        root_pos = self.data.qpos[:3]
        root_rot = self.data.qpos[3:7]
        left_leg_pos = self.data.qpos[7:7+6]
        right_leg_pos = self.data.qpos[7+6:7+12]
        torso_pos = self.data.qpos[7+12:7+15]
        neck_pos = self.data.qpos[7+15:7+18][[0,2]]
        left_arm_pos = self.data.qpos[7+18:7+25]
        left_hand_pos = self.data.qpos[7+25:7+32]
        right_arm_pos = self.data.qpos[7+32:7+39]
        right_hand_pos = self.data.qpos[7+39:7+46]
        body_pos = np.concatenate([left_leg_pos, right_leg_pos, torso_pos, left_arm_pos, right_arm_pos])

        root_vel = self.data.qvel[:3]
        root_ang_vel = self.data.qvel[3:6]
        left_leg_vel = self.data.qvel[6:6+6]
        right_leg_vel = self.data.qvel[6+6:6+12]
        torso_vel = self.data.qvel[6+12:6+15]
        neck_vel = self.data.qvel[6+15:6+18][[0,2]]
        left_arm_vel = self.data.qvel[6+18:6+25]
        left_hand_vel = self.data.qvel[6+25:6+32]
        right_arm_vel = self.data.qvel[6+32:6+39]
        right_hand_vel = self.data.qvel[6+39:6+46]
        body_vel = np.concatenate([left_leg_vel, right_leg_vel, torso_vel, left_arm_vel, right_arm_vel])

        return {
            # position
            "root_pos": root_pos,
            "root_rot": root_rot,
            "body_pos": body_pos,
            "left_hand_pos": left_hand_pos,
            "right_hand_pos": right_hand_pos,
            "neck_pos": neck_pos,
            # velocity
            "root_vel": root_vel,
            "root_ang_vel": root_ang_vel,
            "body_vel": body_vel,
            "left_hand_vel": left_hand_vel,
            "right_hand_vel": right_hand_vel,
            "neck_vel": neck_vel,
        }

    def set_pos(
        self,
        root_pos,
        root_rot,
        body_pos,
        left_hand_pos,
        right_hand_pos,
        neck_pos,
        *,
        root_qvel=None,
        body_vel=None,
        left_hand_vel=None,
        right_hand_vel=None,
        neck_vel=None,
    ):
        left_leg_pos = body_pos[:6]
        right_leg_pos = body_pos[6:12]
        torso_pos = body_pos[12:15]
        left_arm_pos = body_pos[15:22]
        right_arm_pos = body_pos[22:29]

        self.data.qpos[:3] = root_pos
        self.data.qpos[3:7] = root_rot
        self.data.qpos[7:7+6] = left_leg_pos
        self.data.qpos[7+6:7+12] = right_leg_pos
        self.data.qpos[7+12:7+15] = torso_pos
        self.data.qpos[7+15] = neck_pos[0]
        self.data.qpos[7+16] = neck_pos[0] * neck_transmission_ratio()
        self.data.qpos[7+17] = neck_pos[1]
        self.data.qpos[7+18:7+25] = left_arm_pos
        self.data.qpos[7+25:7+32] = left_hand_pos
        self.data.qpos[7+32:7+39] = right_arm_pos
        self.data.qpos[7+39:7+46] = right_hand_pos

        self.data.qvel[:] = 0
        if root_qvel is not None:
            self.data.qvel[:6] = root_qvel
        if body_vel is not None:
            self.data.qvel[6:21] = body_vel[:15]
            self.data.qvel[24:31] = body_vel[15:22]
            self.data.qvel[38:45] = body_vel[22:29]
        if neck_vel is not None:
            self.data.qvel[21] = neck_vel[0]
            self.data.qvel[22] = neck_vel[0] * neck_transmission_ratio()
            self.data.qvel[23] = neck_vel[1]
        if left_hand_vel is not None:
            self.data.qvel[31:38] = left_hand_vel
        if right_hand_vel is not None:
            self.data.qvel[45:52] = right_hand_vel

        mujoco.mj_forward(self.model, self.data)

    def set_ctrl(self, body_ctrl, left_hand_ctrl, right_hand_ctrl, neck_ctrl):
        write_ctrl(self.data.ctrl, body_ctrl, left_hand_ctrl, right_hand_ctrl, neck_ctrl)
        mujoco.mj_step(self.model, self.data)
