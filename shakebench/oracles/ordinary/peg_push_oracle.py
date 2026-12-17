"""Push the wooden pedestal into its circular goal with a grasped U-shaped tool."""

import numpy as np

from shakebench.environments.peg_push import GOAL_XY_M
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.handheld_tool import HandheldToolMotion


class PegPushOracle(HandheldToolMotion, ShakeBenchOracle):
    """Grasp the rubber grip, enter behind the shaft, and push along the live goal direction."""

    handle_geom_name = "u_pusher_grip"

    _command = HandheldToolMotion._table_command

    def _pickup(self):
        # Follow the measured grip on every servo step, including while the fingers close.
        for phase, height, tolerance in (("approach", 0.075, 0.012), ("grasp", 0.0, 0.006)):
            self.transition(phase)
            for step in range(160):
                table = self._table()[1]
                grasp, self.orientation = self._grasp_pose(*self._tool(), table)
                target = grasp + height * table[:, 2]
                if (
                    np.linalg.norm(target - self._eef()) < tolerance
                    and np.linalg.norm(self.orientation - self._eef_rotation()) < 0.12
                ):
                    break
                if step % 10 == 0:
                    self._retarget(target)
                yield self._command(target, limit=0.025, rotation_limit=0.5)
            else:
                self.abort(f"could not reach the pusher during {phase}")
                return
        self.grip = 1.0
        for step in range(24):
            grasp, self.orientation = self._grasp_pose(*self._tool(), self._table()[1])
            if step >= 8 and self.env._check_grasp(self.env.robots[0].gripper["right"], [self.handle_geom_name]):
                return True
            yield self._command(grasp, limit=0.012)
        self.abort("bilateral handle contact missing")

    def _push_ready(self, goal):
        return np.linalg.norm(goal - self._peg_local()[:2]) < 0.014

    def _run(self):
        if not (yield from self._pickup()):
            return
        self.transition("lift")
        top, table = self._table()
        lifted = table.T @ (self._tool()[0] - top)
        lifted[2] = 0.14
        if not (yield from self._move_tool(lifted, speed=0.14, tolerance=0.020, rotation_tolerance=0.18)):
            self.abort("could not lift the pusher")
            return
        if not self.env._check_grasp(self.env.robots[0].gripper["right"], [self.handle_geom_name]):
            self.abort("lost the pusher grip")
            return

        direction = np.asarray(GOAL_XY_M) - self._peg_local()[:2]
        self.hook_yaw = float(np.arctan2(direction[1], direction[0]))
        forward = self._hook_axes()[:2, 0]
        # Stage clear of the 62 mm base, then lower the mouth above the base and below the cap.
        for phase, offset, height, speed, tolerance in (
            ("align", 0.085, 0.14, 0.18, 0.014),
            ("lower", 0.085, 0.042, 0.10, 0.009),
            ("enter_mouth", 0.018, 0.042, 0.05, 0.007),
        ):
            self.transition(phase)

            def behind_shaft():
                return np.r_[self._peg_local()[:2] - offset * forward, height]

            if not (
                yield from self._move_tool(
                    behind_shaft, speed=speed, timeout=240, tolerance=tolerance, rotation_tolerance=0.16
                )
            ):
                self.abort(f"pusher missed the {phase} pose")
                return
        self.transition("push")
        goal = np.asarray(GOAL_XY_M)

        def push_target():
            # Lead the live shaft along its remaining path. Its center sits 9 mm ahead of the U.
            peg = self._peg_local()[:2]
            remaining = goal - peg
            lead = remaining * min(1.0, 0.030 / max(np.linalg.norm(remaining), 1e-9))
            return np.r_[peg + lead - 0.009 * forward, 0.042]

        for action in self._move_tool(push_target, speed=0.046, timeout=420):
            if self._push_ready(goal):
                break
            yield action
        if self.env.get_metrics()["success"]["subconditions"]["goal_margin_m"] < 0:
            self.abort("pedestal did not reach the circle")
            return
        self.transition("settle")
        # Back the U out in the table frame so residual wrist motion cannot drive the peg out again.
        clearance = np.r_[self._peg_local()[:2] - 0.065 * forward, 0.042]
        for action in self._move_tool(clearance, speed=0.08, timeout=80, tolerance=0.008, rotation_tolerance=0.16):
            if self.env._check_success():
                break
            yield action
        if not self.env._check_success():
            # Pitch the tips down so the handle stays clear of the deck while seating the base.
            self.transition("seat_base")
            pitch = np.deg2rad(10)
            c, s = np.cos(pitch), np.sin(pitch)
            axes = self._hook_axes() @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            seat = np.r_[self._peg_local()[:2] - 0.038 * forward, 0.004]
            for action in self._move_tool(seat, axes=axes, speed=0.12, timeout=100, tolerance=0.001):
                if self.env._check_success():
                    break
                yield action
        if self.env._check_success():
            self.verified = True
            self.transition("done")
        else:
            self.abort("pedestal did not settle inside the circle")
