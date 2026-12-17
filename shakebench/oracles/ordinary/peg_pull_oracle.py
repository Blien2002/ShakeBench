"""Closed-loop contact-only grasp, low hook engagement, towing and disengagement."""

import numpy as np

from shakebench.environments.peg_pull import HOLD_DURATION_S, HOOK_HEIGHT_M
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.handheld_tool import GRASP_CLEARANCE_M, NORM_EPS, HandheldToolMotion
from shakebench.oracles.ordinary.motion import OSC_LAG_S

# Oracle parameters (SI units unless the name specifies otherwise).
PULL_MAX_LEAD_M = 0.012
PULL_MIN_LEAD_M = 0.0015
PULL_POSITION_GAIN = 0.30
PULL_MAX_SPEED_MPS = 0.045
PULL_MIN_SPEED_MPS = 0.008
PULL_SPEED_GAIN = 1.2
PULL_LEAD_STEP_M = 0.001
SIDE_STANDOFF_M = 0.035
SIDE_BACKOFF_M = 0.095
SIDE_APPROACH_HEIGHT_M = 0.15
SIDE_APPROACH_SPEED_MPS = 0.20
SIDE_APPROACH_TIMEOUT_STEPS = 240
SIDE_ENTRY_SPEED_MPS = 0.09
SIDE_DESCEND_TIMEOUT_STEPS = 160
SIDE_INSERT_TIMEOUT_STEPS = 180
GRASP_APPROACH_HEIGHT_M = 0.12
GRASP_APPROACH_SPEED_MPS = 0.18
GRASP_APPROACH_TIMEOUT_STEPS = 220
GRASP_APPROACH_ROTATION_LIMIT = 0.5
DESCEND_SPEED_MPS = 0.10
DESCEND_TIMEOUT_STEPS = 160
CLOSE_STEPS = 14
LIFT_HEIGHT_M = 0.16
LEGACY_LIFT_HEIGHT_M = 0.15
LIFT_SPEED_MPS = 0.16
LIFT_TIMEOUT_STEPS = 180
TRANSIT_SPEED_MPS = 0.14
TRANSIT_TIMEOUT_STEPS = 220
HOOK_APPROACH_HEIGHT_M = 0.16
HOOK_APPROACH_SPEED_MPS = 0.20
HOOK_APPROACH_TIMEOUT_STEPS = 240
HOOK_POSITION_TOLERANCE_M = 0.002
HOOK_DESCEND_SPEED_MPS = 0.10
HOOK_DESCEND_TIMEOUT_STEPS = 180
PULL_TIMEOUT_STEPS = 520
GOAL_TOLERANCE_M = 0.006
GOAL_MAX_SPEED_MPS = 0.025
HOOK_CONTACT_OFFSET_M = 0.008
HOOK_MIN_X_OFFSET_M = 0.002
LEGACY_PULL_MAX_LEAD_M = 0.006
LEGACY_PULL_GAIN = 0.35
PULL_IK_REFRESH_STEPS = 15
LOST_CONTACT_X_M = 0.045
LOST_CONTACT_Y_M = 0.035
LOST_CONTACT_STEPS = 4
PULL_COMMAND_LIMIT_M = 0.009
UNHOOK_DISTANCE_M = 0.050
UNHOOK_SPEED_MPS = 0.05
UNHOOK_TIMEOUT_STEPS = 160
WITHDRAW_SIDE_DISTANCE_M = 0.17
WITHDRAW_SPEED_MPS = 0.10
WITHDRAW_TIMEOUT_STEPS = 200
VERIFY_EXTRA_S = 0.6
RETREAT_HEIGHT_M = 0.15
RETREAT_SPEED_MPS = 0.12
RETREAT_TIMEOUT_STEPS = 160
TRANSIT_POINT_M = [0.10, -0.05, 0.15]
HOOK_SIDE_YAW_RAD = -np.pi / 4
MAX_INSERT_ATTEMPTS = 3


class PegPullOracle(HandheldToolMotion, ShakeBenchOracle):
    """Privileged feasibility baseline; only sends ordinary 7D Panda actions."""

    handle_geom_name = "hook_return_tool_1"

    def _fail(self, reason):
        self.failure_reason = reason
        self.abort_requested = True

    def _move(self, target, **kwargs):
        self._retarget(target)
        return (yield from super()._move(target, **kwargs))

    def _pickup(self):
        tool, rotation = self._tool()
        _, table = self._table()
        closing = rotation[:, 1]
        if np.dot(closing, self.home_closing) < 0:
            closing = -closing
        down = -table[:, 2]
        self.orientation = np.column_stack((closing, np.cross(down, closing), down))
        grasp = tool + rotation @ self.grasp_local + GRASP_CLEARANCE_M * table[:, 2]
        self.phase = "approach"
        if not (
            yield from self._move(
                grasp + GRASP_APPROACH_HEIGHT_M * table[:, 2],
                speed=GRASP_APPROACH_SPEED_MPS,
                timeout=GRASP_APPROACH_TIMEOUT_STEPS,
                rotation_limit=GRASP_APPROACH_ROTATION_LIMIT,
            )
        ) or not (yield from self._orient()):
            self._fail("handle approach unreachable")
            return
        self.phase = "grasp"
        if not (yield from self._move(grasp, speed=DESCEND_SPEED_MPS, timeout=DESCEND_TIMEOUT_STEPS)):
            self._fail("handle grasp unreachable")
            return
        self.grip = 1.0
        yield from self.motion.close_gripper(CLOSE_STEPS * self.control_dt, command=self._command)
        return True

    @staticmethod
    def _pull_lead(distance, speed, step):
        """Ramp into contact, tow faster far away and brake toward the goal."""
        nominal = min(PULL_MAX_LEAD_M, max(PULL_MIN_LEAD_M, distance * PULL_POSITION_GAIN))
        desired_speed = min(PULL_MAX_SPEED_MPS, max(PULL_MIN_SPEED_MPS, distance * PULL_SPEED_GAIN))
        braking = OSC_LAG_S * max(0.0, speed - desired_speed)
        return min(max(PULL_MIN_LEAD_M, nominal - braking), PULL_MIN_LEAD_M + step * PULL_LEAD_STEP_M)

    def _side_entry(self, axes):
        """Keep historical state versions on their original lateral entry path."""
        self.phase = "side_approach"
        # Put the open mouth just beyond the shaft, enter laterally behind its two tips.
        staging = lambda: np.r_[self._peg_local()[:2], 0.0] + axes @ [
            SIDE_STANDOFF_M,
            -SIDE_BACKOFF_M,
            SIDE_APPROACH_HEIGHT_M,
        ]
        if not (
            yield from self._move_tool(staging, speed=SIDE_APPROACH_SPEED_MPS, timeout=SIDE_APPROACH_TIMEOUT_STEPS)
        ):
            self._fail("side approach unreachable")
            return
        self.phase = "lower_hook"
        staging = lambda: np.r_[self._peg_local()[:2], HOOK_HEIGHT_M] + axes @ [SIDE_STANDOFF_M, -SIDE_BACKOFF_M, 0.0]
        if not (yield from self._move_tool(staging, speed=SIDE_ENTRY_SPEED_MPS, timeout=SIDE_DESCEND_TIMEOUT_STEPS)):
            self._fail("low hook approach failed")
            return
        self.phase = "enter_mouth"
        staging = lambda: np.r_[self._peg_local()[:2], HOOK_HEIGHT_M] + axes @ [SIDE_STANDOFF_M, 0.0, 0.0]
        if not (yield from self._move_tool(staging, speed=SIDE_ENTRY_SPEED_MPS, timeout=SIDE_INSERT_TIMEOUT_STEPS)):
            self._fail("lateral entry failed")
            return
        return True

    def _run(self):
        env = self.env
        if not (yield from self._pickup()):
            return
        self.phase = "lift"
        top, table = self._table()
        lifted = table.T @ (self._tool()[0] - top)
        lifted[2] = LIFT_HEIGHT_M if env.task_state["task"]["version"] >= 6 else LEGACY_LIFT_HEIGHT_M
        if not (yield from self._move_tool(lifted, speed=LIFT_SPEED_MPS, timeout=LIFT_TIMEOUT_STEPS)):
            self._fail("tool lift failed")
            return
        if not env._check_grasp(env.robots[0].gripper["right"], env.tool_geom_names):
            self._fail("tool slipped from the fingers")
            return
        top_entry = env.task_state["task"]["version"] >= 6
        if top_entry:
            self.hook_yaw = HOOK_SIDE_YAW_RAD if self._peg_local()[1] < 0 else 0.0
        elif env.task_state["task"]["version"] >= 2 and self._peg_local()[1] < 0:
            # A diagonal heading keeps the handle inside the arm's workspace at
            # the opposite far corner. Rotate while lifted, using normal OSC actions.
            self.hook_yaw = HOOK_SIDE_YAW_RAD
            self.phase = "orient_hook"
            if not (
                yield from self._move_tool(
                    np.array(TRANSIT_POINT_M), speed=TRANSIT_SPEED_MPS, timeout=TRANSIT_TIMEOUT_STEPS
                )
            ):
                self._fail("diagonal hook orientation failed")
                return
        axes = self._hook_axes()
        for attempt in range(MAX_INSERT_ATTEMPTS):
            if top_entry:
                # The body origin is the actual U-arc centre. Align above the cap
                # before descending through the open inner clearance, without side entry.
                self.phase = "align_above"
                staging = lambda: np.r_[self._peg_local()[:2], HOOK_APPROACH_HEIGHT_M]
                if not (
                    yield from self._move_tool(
                        staging,
                        speed=HOOK_APPROACH_SPEED_MPS,
                        timeout=HOOK_APPROACH_TIMEOUT_STEPS,
                        tolerance=HOOK_POSITION_TOLERANCE_M,
                    )
                ):
                    self._fail("high arc-centre alignment failed")
                    return
                self.phase = "lower_hook"
                staging = lambda: np.r_[self._peg_local()[:2], HOOK_HEIGHT_M]
                if not (
                    yield from self._move_tool(
                        staging,
                        speed=HOOK_DESCEND_SPEED_MPS,
                        timeout=HOOK_DESCEND_TIMEOUT_STEPS,
                        tolerance=HOOK_POSITION_TOLERANCE_M,
                    )
                ):
                    self._fail("centred hook descent failed")
                    return
            else:
                if not (yield from self._side_entry(axes)):
                    return
            self.phase = "hook_and_pull"
            lost = 0
            for index in range(PULL_TIMEOUT_STEPS):
                peg = self._peg_local()
                goal = np.asarray(env.task_state["goal_xy_m"])
                error = goal - peg[:2]
                tool, rotation = self._tool()
                top, table = self._table()
                local = table.T @ (tool - top)
                conditions = env.get_metrics()["success"]["subconditions"]
                if env.get_metrics()["task_rule_violation"]:
                    self._fail("pedestal support, tilt, penetration or direct-contact violation")
                    return
                if np.linalg.norm(error) < GOAL_TOLERANCE_M and conditions.get("speed_m_s", 1) < GOAL_MAX_SPEED_MPS:
                    break
                # The closed far arc is the pulling face; all targets follow the live pedestal.
                # Follow the diagonal return with a contact offset along the error.
                # The closed arc can pull toward -x and sideways, but cannot push
                # through its open mouth toward +x. Retain a small far-arc overlap.
                pull_error = axes[:2, :2].T @ error
                pull_error[0] = min(pull_error[0], 0.0)
                distance = np.linalg.norm(pull_error)
                direction = pull_error / max(distance, NORM_EPS)
                lead = self._pull_lead(distance, conditions.get("speed_m_s", 0.0), index)
                contact_offset = direction * (HOOK_CONTACT_OFFSET_M + lead)
                contact_offset[0] = min(contact_offset[0], -HOOK_MIN_X_OFFSET_M)
                target_xy = peg[:2] + axes[:2, :2] @ contact_offset
                if env.task_state["task"]["version"] == 1:
                    lead_x = -min(
                        LEGACY_PULL_MAX_LEAD_M, max(PULL_MIN_LEAD_M, np.linalg.norm(error) * LEGACY_PULL_GAIN)
                    )
                    target_xy = [
                        peg[0] - HOOK_CONTACT_OFFSET_M + lead_x,
                        peg[1] + np.clip(error[1], -HOOK_CONTACT_OFFSET_M, HOOK_CONTACT_OFFSET_M),
                    ]
                target = np.r_[target_xy, HOOK_HEIGHT_M]
                self.orientation = table @ axes @ rotation.T @ env.sim.data.site_xmat[self.site].reshape(3, 3)
                delta = table @ (target - local)
                if index % PULL_IK_REFRESH_STEPS == 0:
                    self._retarget(self._eef() + delta)
                    self.trace.append(
                        dict(
                            attempt=attempt,
                            step=index,
                            peg_local_m=peg.tolist(),
                            tool_local_m=local.tolist(),
                            conditions=conditions.copy(),
                        )
                    )
                relative = axes[:2, :2].T @ (local[:2] - peg[:2])
                lost = lost + 1 if relative[0] < -LOST_CONTACT_X_M or abs(relative[1]) > LOST_CONTACT_Y_M else 0
                if lost >= LOST_CONTACT_STEPS:
                    break
                yield self._command(self._eef() + delta, limit=PULL_COMMAND_LIMIT_M)
            self.phase = "unhook"
            # Move the open mouth past the shaft before the lateral withdrawal; no upward prying.
            peg = self._peg_local()
            clear = np.r_[peg[:2], HOOK_HEIGHT_M] + axes @ [UNHOOK_DISTANCE_M, 0.0, 0.0]
            if not (yield from self._move_tool(clear, speed=UNHOOK_SPEED_MPS, timeout=UNHOOK_TIMEOUT_STEPS)):
                self._fail("forward unhook failed")
                return
            self.phase = "withdraw"
            clear += axes @ [0.0, -WITHDRAW_SIDE_DISTANCE_M, 0.0]
            if not (yield from self._move_tool(clear, speed=WITHDRAW_SPEED_MPS, timeout=WITHDRAW_TIMEOUT_STEPS)):
                self._fail("lateral withdrawal failed")
                return
            self.phase = "verify"
            for _ in range(round((HOLD_DURATION_S + VERIFY_EXTRA_S) * env.control_freq) + 1):
                if env.get_metrics()["task_rule_violation"]:
                    self._fail("task rule violation after disengagement")
                    return
                if env.get_metrics()["success"]["passed"]:
                    self.verified = True
                    self.phase = "done"
                    return
                yield from self.motion.hold(self.control_dt, command=self._command)
            # Lift only to re-approach after an unsuccessful return. A successful
            # low lateral withdrawal already satisfies the full separation test.
            clear[2] = RETREAT_HEIGHT_M
            if not (yield from self._move_tool(clear, speed=RETREAT_SPEED_MPS, timeout=RETREAT_TIMEOUT_STEPS)):
                self._fail("tool recovery lift failed")
                return
        self._fail("pedestal did not remain in the goal after three closed-loop attempts")
