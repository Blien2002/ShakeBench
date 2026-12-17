"""Intercept the moving pusher grip before driving the peg with live tool feedback."""

import numpy as np

from shakebench.environments.peg_push import BOARD_HEIGHT_M, GOAL_XY_M
from shakebench.models.objects.shakebench_objects import PEG_HEAD_RADIUS_M, PEG_HEIGHT_M, PEG_RADIUS_M
from shakebench.oracles.future.handle_intercept import HandleIntercept, MJWarpHandleIntercept
from shakebench.oracles.ordinary.handheld_tool import IK_REFRESH_STEPS
from shakebench.oracles.ordinary.motion import CLOSE, OPEN, OSC_LAG_S
from shakebench.oracles.ordinary.peg_push_oracle import PegPushOracle
from shakebench.utils.evaluation.metrics import pose_twist_in_frame


class PegPushFutureOracle(HandleIntercept, PegPushOracle):
    """Forecast the free handle on native MuJoCo and hand off at first robot influence."""

    def _move_tool(self, target_local, **kwargs):
        if self.phase == "lift":
            return (yield from self._lift_with_regrasp(target_local, **kwargs))
        if self.phase == "push":
            return (yield from self._push_to_center(**kwargs))
        if self.phase == "settle" and not self.env._conditions["stable"]:
            # Seat the base before a full retreat leaves it free to slide.
            if (yield from self._recover_parking()):
                return True
            self.transition("settle")
        if self.phase == "seat_base":
            return (yield from self._recover_parking())
        motion = super()._move_tool(target_local, **kwargs)
        if self.phase != "enter_mouth":
            return (yield from motion)

        # After crossing the nominal entry time, the shaft pose relative to the
        # gripped U can qualify a push even during periodic height error.
        for index in range(kwargs["timeout"]):
            if index * self.control_dt >= 2.5 and self._shaft_in_mouth(kwargs["rotation_tolerance"]):
                self._log("shaft_in_mouth")
                return True
            try:
                yield next(motion)
            except StopIteration as done:
                return done.value
        return False

    def _lift_with_regrasp(self, target, **kwargs):
        for attempt in range(2):
            motion = super()._move_tool(target, **kwargs)
            lost = 0
            while True:
                try:
                    action = next(motion)
                except StopIteration as done:
                    return done.value
                lost = 0 if self._pinched() else lost + 1
                if lost >= 3:
                    top, table = self._table()
                    if table[:, 2] @ (self._tool()[0] - top) < 0.025:
                        break
                yield action
            if attempt or self.env._violation:
                return False
            # First contact has already invalidated the forecast. Track the grip live.
            self.transition("reseat_handle")
            for step in range(45):
                point, self.orientation = self._grasp_pose(*self._tool(), self._table()[1])
                if step % IK_REFRESH_STEPS == 0:
                    self._retarget(point)
                if step >= 18 and self._pinched():
                    break
                yield self._command(point, OPEN if step < 10 else CLOSE, limit=0.020)
            else:
                return False
            self.transition("lift")
            kwargs["speed"] = 0.065
        return False

    def _push_ready(self, goal):
        if self.env._conditions["goal_margin_m"] < 0.009:
            return False
        pose = pose_twist_in_frame(self.env.sim, "ring_peg", self.env.worktable_body_name)
        # Leave room for motion during the first retreat command.
        projected = pose.position_m[:2] + OSC_LAG_S * pose.linear_velocity_m_s[:2]
        return np.linalg.norm(goal - projected) <= 0.018

    def _hook_axes(self):
        axes = super()._hook_axes()
        if self.phase not in ("lift", "align", "lower", "enter_mouth", "push"):
            return axes
        trajectory = self.env.deck_driver.trajectory
        if trajectory is not None and getattr(trajectory, "gamma_requested", None) != 0.0:
            return axes
        dx, dy = np.asarray(GOAL_XY_M) - self.env.task_state["peg_xy_m"]
        if abs(dy) > dx * np.tan(np.deg2rad(15)):
            return axes
        # Offset nearly straight pushes on a stationary deck to keep the wrist link clear of the cap.
        yaw = np.deg2rad(-12)
        c, s = np.cos(yaw), np.sin(yaw)
        return axes @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def _push_to_center(self, **kwargs):
        goal = np.asarray(GOAL_XY_M)

        def target():
            pose = pose_twist_in_frame(self.env.sim, "ring_peg", self.env.worktable_body_name)
            peg = pose.position_m[:2]
            error = goal - peg
            distance = np.linalg.norm(error)
            forward = self._hook_axes()[:2, 0]
            if distance < 0.100:
                speed = forward @ pose.linear_velocity_m_s[:2]
                lead = np.clip(0.55 * distance - OSC_LAG_S * max(0.0, speed - 0.025), 0, 0.030)
            else:
                lead = 0.030
            return np.r_[peg + lead * error / max(distance, 1e-9) - 0.009 * forward, 0.042]

        for action in super()._move_tool(target, tolerance=0.0, **kwargs):
            error = goal - self._peg_local()[:2]
            distance = np.linalg.norm(error)
            if 0.025 < distance < 0.100:
                yaw = np.arctan2(error[1], error[0])
                delta = (yaw - self.hook_yaw + np.pi) % (2 * np.pi) - np.pi
                self.hook_yaw += float(np.clip(delta, -0.035, 0.035))
            yield action
        return False

    def _shaft_in_mouth(self, rotation_tolerance):
        if self.env._violation or not self._pinched():
            return False
        data = self.env.sim.data._data
        peg = self.env.peg_body_id
        tool, rotation = self._tool()
        if np.linalg.norm(rotation - self._table()[1] @ self._hook_axes()) >= rotation_tolerance:
            return False
        advance = rotation.T @ data.xmat[peg].reshape(3, 3)[:, 2]
        if advance[2] < 0.97:
            return False
        offset = rotation.T @ (data.xpos[peg] - tool)
        height = -offset[2] / advance[2]
        center = offset + height * advance
        tip = self.env.sim.model._model.geom("u_pusher_left")
        radius, half_length = tip.size[:2]
        return (
            2 * radius <= height <= PEG_HEIGHT_M - 2 * PEG_HEAD_RADIUS_M - radius
            and 0 <= center[0] <= tip.pos[0] + half_length
            and abs(center[1]) + PEG_RADIUS_M <= abs(tip.pos[1]) - radius
        )

    def _recover_parking(self):
        goal = np.asarray(GOAL_XY_M)
        direction = self._hook_axes()[:2, 0]
        pitch = np.deg2rad(18)
        c, s = np.cos(pitch), np.sin(pitch)
        axes = self._hook_axes() @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        tip = self.env.sim.model._model.geom("u_pusher_left")
        radius, half_length = tip.size[:2]
        # Seat the capsule ends against the top of the base with light preload.
        height = BOARD_HEIGHT_M + radius + (tip.pos[0] + half_length) * s - 0.0015
        for attempt in range(3):
            if self.env._check_success() or self.env._violation or not self._pinched():
                return self.env._check_success()
            if self.env._conditions["goal_margin_m"] < 0:
                if (goal - self._peg_local()[:2]) @ direction <= 0:
                    break
                self.transition("repark", attempt=attempt)

                def push():
                    peg = self._peg_local()[:2]
                    error = goal - peg
                    lead = error * min(1.0, 0.022 / max(np.linalg.norm(error), 1e-9))
                    return np.r_[peg + lead - 0.009 * direction, 0.042]

                for action in super()._move_tool(push, speed=0.050, timeout=125):
                    if self.env._check_success() or np.linalg.norm(goal - self._peg_local()[:2]) <= 0.012:
                        break
                    yield action
                if self.env._check_success() or self.env._conditions["goal_margin_m"] < 0:
                    return self.env._check_success()
            self.transition("seat_board", attempt=attempt)
            outside = lost = 0
            for index in range(100):
                if self.env._check_success() or self.env._violation:
                    return self.env._check_success()
                peg = self._peg_local()
                tool, rotation = self._tool()
                top, table = self._table()
                eef = self._eef()
                turn = table @ axes @ rotation.T
                self.orientation = turn @ self._eef_rotation()
                desired = top + table @ np.r_[peg[:2] - 0.043 * direction, height]
                target = eef + desired - tool + 0.65 * (turn - np.eye(3)) @ (eef - tool)
                if index % IK_REFRESH_STEPS == 0:
                    self._retarget(target)
                outside = outside + 1 if self.env._conditions["goal_margin_m"] < -0.004 else 0
                lost = 0 if self._pinched() else lost + 1
                if lost >= 10:
                    return False
                if outside >= 5:
                    break
                yield self._command(target, limit=0.021, rotation_limit=0.48)
        return False


class MJWarpPegPushFutureOracle(MJWarpHandleIntercept, PegPushFutureOracle):
    """Use the live MJWarp contact audit and native CUDA passive forecast."""
