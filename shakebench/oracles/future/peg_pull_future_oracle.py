"""Intercept a passive hook handle, then tow and disengage using live tool geometry."""

import numpy as np

from shakebench.oracles.future.handle_intercept import HandleIntercept, MJWarpHandleIntercept
from shakebench.oracles.ordinary import peg_pull_oracle as hook
from shakebench.oracles.ordinary.handheld_tool import IK_REFRESH_STEPS
from shakebench.oracles.ordinary.motion import CLOSE

NOMINAL_WITHDRAWAL_S = 0.9


class PegPullFutureOracle(HandleIntercept, hook.PegPullOracle):
    """Tow the pedestal after the handle intercept hands off to live control."""

    def _initialize_task(self):
        super()._initialize_task()
        self.program = self.env.deck_driver.trajectory
        params = self.program.mode_params
        self.stroke_hz = params.get("latents", {}).get("stroke_hz")
        self.broadband = params.get("scenario") == "S2"
        self.free_peg_samples = []
        self.longest_hold = 0.0
        self.parked_samples = self.unsupported_samples = self.moving_samples = 0

    def _observe_score(self, time_s, policy_step=False):
        c = self.env._conditions
        if c.get("tool_separated") and c["tool_used_before_return"] and c["base_fully_inside"]:
            self.parked_samples += 1
            self.unsupported_samples += int(not c["supported"])
            self.moving_samples += int(c["speed_m_s"] > hook.GOAL_MAX_SPEED_MPS)
            self.longest_hold = max(self.longest_hold, c["hold_elapsed_s"])

    def _prepare_action(self, observation, *, time_s):
        super()._prepare_action(observation, time_s=time_s)
        if (
            self.stroke_hz
            and self.phase in {"approach", "intercept", "seat_handle", "lift", "align_above"}
            and not (self.env._conditions.get("hook_engaged_once"))
        ):
            self.free_peg_samples.append((self.state.time_s, self._peg_local()[:2].copy()))

    def _track_hook(self, local, limit):
        top, table = self._table()
        tool, rotation = self._tool()
        wrist = self._eef()
        turn = table @ self._hook_axes() @ rotation.T
        self.orientation = turn @ self._eef_rotation()
        # A yaw change sweeps the U through a 24 cm lever arm about the grip.
        target = wrist + (top + table @ local - tool) + 0.65 * (turn - np.eye(3)) @ (wrist - tool)
        if self.steps % IK_REFRESH_STEPS == 0:
            self._retarget(target)
        return self._command(target, CLOSE, limit=limit, rotation_limit=0.55)

    def _hook_local(self):
        top, table = self._table()
        return table.T @ (self._tool()[0] - top)

    def _goal_offset(self):
        # Alternating press strokes translate a free pedestal between two resting points.
        # Centre that measured excursion in the circle when choosing the live towing target.
        if not self.stroke_hz or not self.free_peg_samples:
            return np.zeros(2)
        period = 2 / self.stroke_hz
        times = np.array([t for t, _ in self.free_peg_samples])
        if times[-1] - times[0] < period:
            return np.zeros(2)
        positions = np.array([p for _, p in self.free_peg_samples])
        mask = times > times[-1] - period
        phase = times[-1] - (times[-1] - self.state.time_s) % period
        current = np.array([np.interp(phase, times, axis) for axis in positions.T])
        centre = (positions[mask].min(axis=0) + positions[mask].max(axis=0)) / 2
        offset = current - centre
        return offset * (0.016 / max(0.016, np.linalg.norm(offset)))

    def _release_time(self, previous_withdrawal_s):
        """Schedule withdrawal against the prescribed driver input, independent of robot forces."""
        now = self.state.time_s
        if not self.broadband:
            return now
        # Rank near-term intervals by the command's tangential acceleration beyond static friction.
        # Actual peg motion, support and scoring are still read from the live solver.
        dt = self.control_dt
        times = now + np.arange(0.0, 3.5, dt)
        acceleration = self.program.evaluate(times).qdd
        mu = self.env.physics_profile.contact["sliding_mu"]["table_object"]
        excess = np.maximum(0.0, np.linalg.norm(acceleration[:, :2], axis=1) - mu * (9.81 + acceleration[:, 2]))
        # Reuse the measured separation delay on a retry and allow two control ticks of timing error.
        margin = 0.0 if previous_withdrawal_s is None else 2 * dt
        delay = NOMINAL_WITHDRAWAL_S if previous_withdrawal_s is None else min(previous_withdrawal_s, 1.8)
        cost = np.convolve(excess**2, np.ones(round((hook.HOLD_DURATION_S + 2 * margin) / dt)), mode="valid")
        withdraw_steps = round((delay - margin) / dt)
        candidates = cost[withdraw_steps:]
        return now + int(np.argmin(candidates)) * dt

    def _return_pedestal(self):
        self.transition("lift")
        lifted = self._hook_local()
        lifted[2] = hook.LIFT_HEIGHT_M
        for _ in range(70):
            if self._hook_local()[2] >= lifted[2] - 0.013:
                break
            yield self._track_hook(lifted, 0.035)
        else:
            self.abort("handle lift stalled")
            return
        if not self._pinched():
            self.abort("handle lost during lift")
            return
        goal = np.asarray(self.env.task_state["goal_xy_m"])
        pull_steps = base_pull_steps = 180
        previous_withdrawal_s = None
        if self.stroke_hz:
            # Allow both alternating strokes before giving up a continuous tow.
            pull_steps += round(2 / (self.stroke_hz * self.control_dt))
        for attempt in range(7 if self.broadband else 3):
            peg = self._peg_local()[:2]
            heading = peg - goal
            self.hook_yaw = np.clip(np.arctan2(heading[1], heading[0]), -1.0, 0.8)
            axes = self._hook_axes()
            self.transition("align_above", attempt=attempt)
            for _ in range(100):
                target = np.r_[self._peg_local()[:2], hook.HOOK_APPROACH_HEIGHT_M]
                error = target - self._hook_local()
                if np.linalg.norm(error[:2]) < 0.010 and abs(error[2]) < 0.017:
                    break
                yield self._track_hook(target, 0.04)
            else:
                self.abort("could not align U above cap")
                return
            self.transition("lower_hook")
            for _ in range(65):
                target = np.r_[self._peg_local()[:2], hook.HOOK_HEIGHT_M]
                tip = self._hook_local()
                if tip[2] < hook.HOOK_HEIGHT_M + 0.014 and np.linalg.norm(target[:2] - tip[:2]) < 0.017:
                    break
                yield self._track_hook(target, 0.024)
            else:
                self.abort("could not lower U around shaft")
                return
            self.transition("hook_and_pull")
            release_at = None
            for index in range(pull_steps):
                peg = self._peg_local()[:2]
                error = goal + self._goal_offset() - peg
                conditions = self.env._conditions
                if index == base_pull_steps and conditions.get("base_fully_inside"):
                    break
                if conditions.get("tool_used_before_return") and np.max(np.abs(error)) < 0.010:
                    if release_at is None:
                        release_at = self._release_time(previous_withdrawal_s)
                    if self.state.time_s >= release_at:
                        break
                distance = np.linalg.norm(error)
                direction = error / max(distance, 1e-9)
                lead = self._pull_lead(distance, conditions.get("speed_m_s", 0.0), index)
                target = np.r_[peg + direction * (hook.HOOK_CONTACT_OFFSET_M + lead), hook.HOOK_HEIGHT_M]
                yield self._track_hook(target, 0.016)
            self.transition("unhook")
            unhook_started = self.state.time_s
            unhook_started_inside = self.env._conditions.get("base_fully_inside")
            for _ in range(60):
                peg = self._peg_local()[:2]
                relative = axes[:2, :2].T @ (self._hook_local()[:2] - peg)
                if relative[0] > 0.037:
                    break
                yield self._track_hook(np.r_[peg, hook.HOOK_HEIGHT_M] + axes @ [0.055, -0.003, 0], 0.023)
            self.transition("withdraw")
            for _ in range(80):
                peg = self._peg_local()[:2]
                target = np.r_[peg, hook.LIFT_HEIGHT_M + 0.025] + axes @ [0.065, -0.065, 0]
                if self.env._conditions.get("tool_separated"):
                    if self.broadband and unhook_started_inside:
                        delay = self.state.time_s - unhook_started
                        # Use a corrected window only when the nominal one missed the withdrawal by two ticks.
                        previous_withdrawal_s = (
                            delay if delay > NOMINAL_WITHDRAWAL_S + 2 * self.control_dt + 1e-9 else None
                        )
                    break
                yield self._track_hook(target, 0.035)
            self.transition("verify")
            clear = self._hook_local()
            clear[2] = hook.LIFT_HEIGHT_M
            outside_since = None
            for _ in range(200 if self.broadband else 90):
                if self.env._success:
                    self.verified = True
                    self.transition("done")
                    return
                yield self._track_hook(clear, 0.028)
                if self.env._conditions.get("goal_margin_m", 0) < -0.004:
                    if outside_since is None:
                        outside_since = self.state.time_s
                    if self._hook_local()[2] > 0.14 and self.state.time_s - outside_since > (
                        0.95 if self.stroke_hz else 0.35
                    ):
                        break
                else:
                    outside_since = None
            else:
                if self.env._conditions.get("base_fully_inside") and self.env._conditions.get("tool_separated"):
                    self.abort("pedestal parked discontinuously supported or moving during hold")
                    return
            self._log("repark", attempt=attempt, longest_hold_s=self.longest_hold)
        self.abort("pedestal did not settle inside goal")

    def _task_diagnostics(self):
        return dict(
            super()._task_diagnostics(),
            parking=dict(
                samples=self.parked_samples,
                unsupported=self.unsupported_samples,
                above_speed_limit=self.moving_samples,
                longest_hold_s=self.longest_hold,
            ),
        )

    def _run(self):
        if not (yield from self._pickup()):
            return
        yield from self._return_pedestal()


class MJWarpPegPullFutureOracle(MJWarpHandleIntercept, PegPullFutureOracle):
    """Run the hook interception against native CUDA physics."""
