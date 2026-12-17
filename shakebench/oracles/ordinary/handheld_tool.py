"""Measured handle pickup and table-relative motion shared by the two peg tools."""

import numpy as np

from shakebench.oracles.ordinary.control import ControlProfile
from shakebench.oracles.ordinary.kinematics import _ArmKinematics
from shakebench.oracles.ordinary.motion import OSC_LAG_S

CONTROL_PROFILE = ControlProfile(rotation_limit=0.35)
TOOL_SPEED_MPS = 0.10
TOOL_TIMEOUT_STEPS = 180
TOOL_POSITION_TOLERANCE_M = 0.003
TOOL_ROTATION_TOLERANCE_RAD = 0.06
IK_REFRESH_STEPS = 10
TOOL_COMMAND_LIMIT_M = 0.020
GRASP_CLEARANCE_M = 0.003
NORM_EPS = 1e-9


class HandheldToolMotion:
    """Track a free tool through ordinary Panda OSC commands."""

    control_profile = CONTROL_PROFILE

    def _initialize_task(self):
        self.grip = -1.0
        self.hook_yaw = 0.0
        self.previous_support_velocity = None
        super()._initialize_task()
        model = self.env.sim.model._model
        self.handle_id = model.geom(self.handle_geom_name).id
        self.grasp_local = model.geom_pos[self.handle_id].copy()
        self.kinematics = _ArmKinematics(self.env)

    def _tool(self):
        d = self.env.sim.data._data
        return d.xpos[self.env.tool_body_id].copy(), d.xmat[self.env.tool_body_id].reshape(3, 3).copy()

    def _peg_local(self):
        top, table = self._table()
        return table.T @ (self.env.sim.data.xpos[self.env.peg_body_id] - top)

    def _hook_axes(self):
        """Desired tool heading in the table frame; all motion remains contact driven."""
        c, s = np.cos(self.hook_yaw), np.sin(self.hook_yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def _retarget(self, target):
        joints, reached = self.kinematics.solve(
            target, self.orientation, start=self.env.sim.data.qpos[self.env.robots[0]._ref_joint_pos_indexes]
        )
        if reached:
            self.controller.initial_joint = joints
        return reached

    def _move_tool(
        self,
        target_local,
        *,
        speed=TOOL_SPEED_MPS,
        timeout=TOOL_TIMEOUT_STEPS,
        tolerance=TOOL_POSITION_TOLERANCE_M,
        rotation_tolerance=TOOL_ROTATION_TOLERANCE_RAD,
        axes=None,
    ):
        """Track a table-local point or live target, correcting measured tool slip."""
        for index in range(timeout):
            if self.env.get_metrics()["task_rule_violation"]:
                return False
            tool, rotation = self._tool()
            top, table = self._table()
            desired_rotation = table @ (self._hook_axes() if axes is None else axes)
            self.orientation = desired_rotation @ rotation.T @ self.env.sim.data.site_xmat[self.site].reshape(3, 3)
            desired = top + table @ (target_local() if callable(target_local) else target_local)
            error = desired - tool
            angle = np.linalg.norm(rotation - desired_rotation)
            if np.linalg.norm(error) < tolerance and angle < rotation_tolerance:
                return True
            target = self._eef() + error
            if index % IK_REFRESH_STEPS == 0:
                self._retarget(target)
            distance = max(np.linalg.norm(error), NORM_EPS)
            yield self._command(self._eef() + error * min(1, speed * OSC_LAG_S / distance), limit=TOOL_COMMAND_LIMIT_M)
        return False

    def _grasp_pose(self, tool, rotation, table):
        point = tool + rotation @ self.grasp_local + GRASP_CLEARANCE_M * table[:, 2]
        down = -table[:, 2]
        across = rotation[:, 1] - down * (down @ rotation[:, 1])
        across /= np.linalg.norm(across)
        if across @ self.home_closing < 0:
            across = -across
        return point, np.column_stack((across, np.cross(down, across), down))

    def _support_lead(self, point):
        """World-frame OSC lead for a wrist following a point on the isolated worktable."""
        data = self.env.sim.data._data
        body = self.worktable
        twist = np.asarray(data.cvel[body], dtype=float).copy()
        root_com = data.subtree_com[self.env.sim.model._model.body_rootid[body]]
        twist[3:] += np.cross(twist[:3], data.xpos[body] - root_com)
        velocity = twist[3:] + np.cross(twist[:3], point - data.xpos[body])
        acceleration = np.zeros(3)
        now = self.state.time_s
        if self.previous_support_velocity is not None:
            previous_time, previous = self.previous_support_velocity
            if abs(now - previous_time - self.control_dt) < 1e-4:
                acceleration = (velocity - previous) / self.control_dt
        self.previous_support_velocity = now, velocity
        lag = self.controller.kd[:3] / self.controller.kp[:3]
        return (lag + self.control_dt / 2) * velocity + acceleration / self.controller.kp[:3]

    def _table_command(self, target, grip=None, limit=None, rotation_limit=None):
        limit = self.control_profile.position_limit_m if limit is None else limit
        delta = np.clip(target - self._eef(), -limit, limit)
        return self.motion.command(self._eef() + delta + self._support_lead(self._eef()), grip, 0.05, rotation_limit)
