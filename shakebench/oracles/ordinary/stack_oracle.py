"""Privileged, smooth OSC oracle for free three-block stacking."""

import numpy as np

from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import DEADBAND_CONTROL as CONTROL_PROFILE
from shakebench.oracles.ordinary.control import UNCOUPLE_POSITION_ORIENTATION
from shakebench.oracles.ordinary.kinematics import _ArmKinematics

# Oracle parameters (SI units unless the name specifies otherwise).
GRASP_OFFSET_M = 0.004
APPROACH_HEIGHT_M = 0.09
APPROACH_SPEED_MPS = 0.41
APPROACH_ACCEL_MPS2 = 1.02
PATH_RESPONSE_SCALE = 0.2
DESCEND_SPEED_MPS = 0.24
DESCEND_ACCEL_MPS2 = 0.9
GRASP_TOLERANCE_M = 0.004
BLOCKED_DESCENT_XY_TOLERANCE_M = 0.022
BLOCKED_DESCENT_HEIGHT_M = 0.035
REGRASP_OFFSET_M = 0.019
REGRASP_SPEED_MPS = 0.10
REGRASP_ACCEL_MPS2 = 0.3
LIFT_HEIGHT_M = 0.13
TRANSIT_CLEARANCE_M = 0.09
PLACE_APPROACH_CLEARANCE_M = 0.025
CARRY_SPEED_MPS = 0.54
CARRY_ACCEL_MPS2 = 2.0
MIN_LIFT_M = 0.02
PLACE_SPEED_MPS = 0.07
PLACE_ACCEL_MPS2 = 0.25
PLACE_TOLERANCE_M = 0.001
PLACE_HOLD_STEPS = 4
RETREAT_HEIGHT_M = 0.11
RETREAT_SPEED_MPS = 0.45
RETREAT_ACCEL_MPS2 = 1.8
VERIFY_STEPS = 60
CLOSE_STEPS = 6
OPEN_STEPS = 6


class BlockStackOracle(ShakeBenchOracle):
    """Grasp, align, and seat green then yellow on their moving supports."""

    control_profile = CONTROL_PROFILE

    def _initialize_task(self):
        self.controller.uncoupling = UNCOUPLE_POSITION_ORIENTATION
        super()._initialize_task()

    def _phase(self, name, block):
        self.transition(name, block=block)

    def _fail(self, reason):
        self.failure_reason = reason
        self.abort_requested = True

    def _yaw(self, body):
        rotation = self.env.sim.data.xmat[body].reshape(3, 3)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def _set_orientation_yaw(self, yaw):
        x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        z = np.array([0.0, 0.0, -1.0])
        self.orientation = np.column_stack((x, np.cross(z, x), z))

    @staticmethod
    def _quarter_turn(error):
        return (error + np.pi / 4) % (np.pi / 2) - np.pi / 4

    def _align_grasp(self, body):
        current = float(np.arctan2(self.orientation[1, 0], self.orientation[0, 0]))
        self._set_orientation_yaw(current + self._quarter_turn(self._yaw(body) - current))

    def _align_placement(self, body, support):
        current = float(
            np.arctan2(self.env.sim.data.site_xmat[self.site][3], self.env.sim.data.site_xmat[self.site][0])
        )
        delta = self._quarter_turn(self._yaw(support) - self._yaw(body))
        self._set_orientation_yaw(current + delta)

    def _support_target(self, support_body, offset, center_above_support):
        support = self.env.sim.data.xpos[support_body]
        target = support + [0.0, 0.0, center_above_support] - offset
        return target

    def _run(self):
        env = self.env
        context = env.get_policy_task_context()
        half = context["block_half_m"]
        for index, name in enumerate(context["order"][1:], start=1):
            body = env.block_body_ids[name]
            support_body, _, support_half = env._support_ids(index)
            start = env.sim.data.xpos[body].copy()
            grasp = start + [0.0, 0.0, GRASP_OFFSET_M]
            self._align_grasp(body)
            kinematics = _ArmKinematics(env)
            margin = kinematics.path_margin(
                [(grasp + [0, 0, APPROACH_HEIGHT_M], self.orientation), (grasp, self.orientation)]
            )
            if not np.isfinite(margin):
                self._fail("grasp_path_unreachable")
                return
            # Keep OSC on the feasible elbow branch instead of extending joint 4 to its stop.
            env.robots[0].part_controllers["right"].initial_joint = kinematics.end_joints.copy()
            self._phase("approach", name)
            self.trace[-1]["grasp_joint_margin_rad"] = float(margin)
            yield from self._follow(
                [grasp + [0, 0, APPROACH_HEIGHT_M]],
                -1,
                speed=APPROACH_SPEED_MPS,
                acceleration=APPROACH_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                self.failure_reason = "approach_stalled"
                return
            self._phase("descend", name)
            yield from self._follow(
                [grasp],
                -1,
                speed=DESCEND_SPEED_MPS,
                acceleration=DESCEND_ACCEL_MPS2,
                position_tolerance=GRASP_TOLERANCE_M,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                site = env.sim.data.site_xpos[self.site].copy()
                if (
                    np.linalg.norm(site[:2] - start[:2]) <= BLOCKED_DESCENT_XY_TOLERANCE_M
                    and 0 < site[2] - start[2] <= BLOCKED_DESCENT_HEIGHT_M
                ):
                    # At the far corner the wrist stops above the requested centre, but its pads still pinch.
                    self.abort_requested = False
                    grasp = site
                    self._phase("upper_side_grasp", name)
                else:
                    self.abort_requested = False
                    grasp = start + [0.0, 0.0, REGRASP_OFFSET_M]
                    self._phase("grasp_high_retry", name)
                    yield from self._follow(
                        [grasp],
                        -1,
                        speed=REGRASP_SPEED_MPS,
                        acceleration=REGRASP_ACCEL_MPS2,
                        position_tolerance=GRASP_TOLERANCE_M,
                        response_scale=PATH_RESPONSE_SCALE,
                    )
                    if self.abort_requested:
                        self.failure_reason = "grasp_approach_stalled"
                        return
            self._phase("grasp", name)
            yield from self._hold(1, CLOSE_STEPS)
            offset = env.sim.data.xpos[body].copy() - env.sim.data.site_xpos[self.site]
            self._align_placement(body, support_body)
            entry = support_half + half
            place = self._support_target(support_body, offset, entry)
            self._phase("carry", name)
            yield from self._follow(
                [
                    grasp + [0, 0, LIFT_HEIGHT_M],
                    place + [0, 0, TRANSIT_CLEARANCE_M],
                    place + [0, 0, PLACE_APPROACH_CLEARANCE_M],
                ],
                1,
                speed=CARRY_SPEED_MPS,
                acceleration=CARRY_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                self.failure_reason = "carry_stalled"
                return
            if env.sim.data.xpos[body, 2] < start[2] + MIN_LIFT_M:
                self._fail("grasp_lost")
                return
            # The pads can slip around a cube during a long carry; place from the current grip offset.
            offset = env.sim.data.xpos[body].copy() - env.sim.data.site_xpos[self.site]
            place = self._support_target(support_body, offset, entry)
            self._phase("lower", name)
            yield from self._follow(
                [place],
                1,
                speed=PLACE_SPEED_MPS,
                acceleration=PLACE_ACCEL_MPS2,
                position_tolerance=PLACE_TOLERANCE_M,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                self.failure_reason = "lower_stalled"
                return
            yield from self._hold(1, PLACE_HOLD_STEPS)
            self._phase("release", name)
            yield from self._hold(-1, OPEN_STEPS)
            self._phase("retreat", name)
            yield from self._follow(
                [env.sim.data.site_xpos[self.site].copy() + [0, 0, RETREAT_HEIGHT_M]],
                -1,
                speed=RETREAT_SPEED_MPS,
                acceleration=RETREAT_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                self.failure_reason = "retreat_stalled"
                return
            self._phase("settle", name)
            for _ in range(VERIFY_STEPS):
                if env.get_metrics()["success"]["stage"] >= index:
                    break
                yield from self._hold(-1, 1)
            if env.get_metrics()["success"]["stage"] < index:
                self._fail("stage_not_latched")
                return
        self.phase = "done"
