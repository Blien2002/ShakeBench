"""Contact-only inverted-cup grasp, live alignment and released capture check."""

import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.environments.cup_trap import HOLD_DURATION_S
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import ControlProfile
from shakebench.oracles.ordinary.grasp import PAD_CENTRE_BEHIND_SITE_M as PAD_SITE_OFFSET_M
from shakebench.oracles.ordinary.kinematics import _ArmKinematics

# Oracle parameters (SI units unless the name specifies otherwise).
CONTROL_PROFILE = ControlProfile(rotation_limit=0.3)
CAPTURE_LEGS = ((0.09, 0.16, 180), (0.0005, 0.045, 260))
GRASP_CLEARANCE_M = 0.028
FAR_APPROACH_M = 0.16
NEAR_APPROACH_M = 0.06
APPROACH_SPEED_MPS = 0.22
APPROACH_TIMEOUT_STEPS = 200
APPROACH_ROTATION_LIMIT = 0.5
DESCEND_SPEED_MPS = 0.06
DESCEND_TIMEOUT_STEPS = 120
CLOSE_STEPS = 14
LIFT_HEIGHT_M = 0.10
LIFT_SPEED_MPS = 0.14
LIFT_TIMEOUT_STEPS = 180
MIN_LIFT_M = 0.07
MIN_INVERTED_COSINE = 0.98
CAPTURE_PHASE_CLEARANCE_M = 0.01
IK_REFRESH_STEPS = 10
ALIGN_TOLERANCE_M = 0.004
CAPTURE_TOLERANCE_M = 0.002
CAPTURE_ANGLE_TOLERANCE_RAD = 0.025
CAPTURE_RESPONSE_S = 0.1633
CAPTURE_COMMAND_LIMIT_M = 0.025
OPEN_STEPS = 12
WITHDRAW_BACKOFF_M = 0.16
WITHDRAW_HEIGHT_M = 0.20
WITHDRAW_TIMEOUT_STEPS = 180
WITHDRAW_COMMAND_LIMIT_M = 0.025
VERIFY_EXTRA_S = 1.0
NORM_EPS = 1e-9


class CupTrapOracle(ShakeBenchOracle):
    """Privileged feasibility baseline; never writes object state or forces."""

    control_profile = CONTROL_PROFILE
    approach_offsets_m = (FAR_APPROACH_M, NEAR_APPROACH_M)
    withdraw_command_limit_m = WITHDRAW_COMMAND_LIMIT_M
    verify_near_hold_extra_s = 0.0
    finish_active_release_hold = False

    def _initialize_task(self):
        self.grip = -1.0
        super()._initialize_task()
        self.kinematics = _ArmKinematics(self.env)

    def _retarget(self, target):
        joints, reached = self.kinematics.solve(
            target, self.orientation, start=self.env.sim.data.qpos[self.env.robots[0]._ref_joint_pos_indexes]
        )
        if reached:
            self.controller.initial_joint = joints
        return reached

    def _move(self, target, **kwargs):
        self._retarget(target)
        return (yield from super()._move(target, **kwargs))

    def _cup(self):
        data = self.env.sim.data._data
        return data.xpos[self.env.cup_body_id].copy(), data.xmat[self.env.cup_body_id].reshape(3, 3).copy()

    def _grasp_target(self):
        position, rotation = self._cup()
        # Keep the palm above the closed cup base during the top-down pinch.
        return position + rotation @ self.env.grasp_local + GRASP_CLEARANCE_M * self._table()[1][:, 2]

    def _fail(self, reason):
        self.failure_reason = reason
        self.abort_requested = True

    def _run(self):
        env = self.env
        self.orientation = env.sim.data.site_xmat[self.site].reshape(3, 3).copy()
        approach = self.orientation[:, 2].copy()
        self.phase = "approach"
        grasp = self._grasp_target()
        for offset in self.approach_offsets_m:
            target = grasp - offset * approach
            if not (
                yield from self._move(
                    target,
                    speed=APPROACH_SPEED_MPS,
                    timeout=APPROACH_TIMEOUT_STEPS,
                    rotation_limit=APPROACH_ROTATION_LIMIT,
                )
            ) or not (yield from self._orient()):
                self._fail("cup approach unreachable")
                return
        if not (yield from self._pinch_cup(approach)):
            return
        self.phase = "lift"
        start = self._cup()[0]
        if not (
            yield from self._move(self._eef() + [0, 0, LIFT_HEIGHT_M], speed=LIFT_SPEED_MPS, timeout=LIFT_TIMEOUT_STEPS)
        ):
            self._fail("loaded lift unreachable")
            return
        if self._cup()[0][2] - start[2] < MIN_LIFT_M:
            self._fail("cup not grasped")
            return
        if np.dot(self._cup()[1][:, 2], self._table()[1][:, 2]) > -MIN_INVERTED_COSINE:
            self._fail("inverted cup tilted during lift")
            return
        self.phase = "align"
        for clearance, speed, steps in CAPTURE_LEGS:
            self.phase = "align" if clearance > CAPTURE_PHASE_CLEARANCE_M else "capture"
            for index in range(steps):
                top, table = self._table()
                ball = env.sim.data.xpos[env.ball_body_id].copy()
                conditions = env.get_metrics()["success"]["subconditions"]
                if clearance < CAPTURE_PHASE_CLEARANCE_M and all(
                    conditions.get(key, False) for key in ("ball_fully_inside", "cup_sealed", "supported")
                ):
                    break
                local = table.T @ (ball - top)
                desired = top + table @ [local[0], local[1], env.cup_height_m + clearance]
                cup, cup_rotation = self._cup()
                axis_error = np.cross(cup_rotation[:, 2], -table[:, 2])
                sine = np.linalg.norm(axis_error)
                angle = np.arctan2(sine, np.dot(cup_rotation[:, 2], -table[:, 2]))
                correction = Rotation.from_rotvec(axis_error * angle / max(sine, NORM_EPS)).as_matrix()
                self.orientation = correction @ env.sim.data.site_xmat[self.site].reshape(3, 3)
                error = desired - cup
                if index % IK_REFRESH_STEPS == 0:
                    self._retarget(self._eef() + error)
                if self._capture_leg_complete(error, angle, clearance, index, conditions):
                    break
                yield self._capture_action(desired, cup, speed)
            else:
                self._fail("capture target unreachable")
                return
        self.phase = "release"
        yield from self._open_cup()
        self.phase = "withdraw"
        for target, steps in self._withdraw_targets():
            self._retarget(target)
            for _ in range(steps):
                if env.get_metrics()["success"]["subconditions"].get("released", False):
                    yield from self._verify_capture(target)
                    return
                yield self._command(target, limit=self.withdraw_command_limit_m)
        self._fail("withdrawal unreachable")

    def _withdraw_targets(self):
        target = self._eef() - WITHDRAW_BACKOFF_M * self.orientation[:, 2] + [0, 0, WITHDRAW_HEIGHT_M]
        yield target, WITHDRAW_TIMEOUT_STEPS

    def _capture_leg_complete(self, error, angle, clearance, index, conditions):
        tolerance = ALIGN_TOLERANCE_M if clearance > CAPTURE_PHASE_CLEARANCE_M else CAPTURE_TOLERANCE_M
        return np.linalg.norm(error) < tolerance and angle < CAPTURE_ANGLE_TOLERANCE_RAD

    def _capture_action(self, desired, cup_position, speed):
        error = desired - cup_position
        distance = np.linalg.norm(error)
        return self._command(
            self._eef() + error * min(1, speed * CAPTURE_RESPONSE_S / max(distance, NORM_EPS)),
            limit=CAPTURE_COMMAND_LIMIT_M,
        )

    def _open_cup(self):
        yield from self.motion.open_gripper(OPEN_STEPS * self.control_dt, command=self._command)

    def _pinch_cup(self, approach):
        self.phase = "grasp"
        if not (
            yield from self._move(
                self._grasp_target() + PAD_SITE_OFFSET_M * approach,
                speed=DESCEND_SPEED_MPS,
                timeout=DESCEND_TIMEOUT_STEPS,
            )
        ):
            self._fail("cup body grasp unreachable")
            return False
        yield from self.motion.close_gripper(CLOSE_STEPS * self.control_dt, command=self._command)
        return True

    def _verify_action(self, withdrawal_target):
        yield from self.motion.hold(self.control_dt, command=self._command)

    def _verify_capture(self, withdrawal_target):
        """Inspect the last observed physics frame before declaring a timeout."""
        env = self.env
        self.phase = "verify"
        budget = round((HOLD_DURATION_S + VERIFY_EXTRA_S) * env.control_freq)
        extension = round(self.verify_near_hold_extra_s * env.control_freq)
        finish_steps = round(HOLD_DURATION_S * env.control_freq) if self.finish_active_release_hold else 0
        limit = budget + extension + finish_steps
        longest_hold_s = 0.0
        active_hold_s = None
        for index in range(limit + 1):
            success = env.get_metrics()["success"]
            if success["passed"]:
                self.verified = True
                self.phase = "done"
                return
            if index == limit:
                break
            hold_s = success.get("subconditions", {}).get("hold_elapsed_s", 0.0)
            if extension and index <= budget:
                # A short vibration impulse can reset a nearly complete hold at the deadline.
                longest_hold_s = max(longest_hold_s, hold_s)
            if active_hold_s is not None:
                if hold_s <= active_hold_s:
                    break
                active_hold_s = hold_s
            elif index == budget + extension or (
                extension and index == budget and longest_hold_s < 0.75 * HOLD_DURATION_S
            ):
                if not finish_steps or hold_s <= 0.0:
                    break
                active_hold_s = hold_s
            yield from self._verify_action(withdrawal_target)
        self._fail("capture did not remain sealed after withdrawal")
