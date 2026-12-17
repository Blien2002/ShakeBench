"""Certified pre-contact forecasts and timed interception of a passive tool handle."""

import numpy as np

from shakebench.oracles.future.arrival import blend
from shakebench.oracles.future.base import ContactPlan, MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, certified_cpu_forecast
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary.grasp import finger_geom_groups
from shakebench.oracles.ordinary.handheld_tool import HandheldToolMotion
from shakebench.oracles.ordinary.kinematics import _slerp
from shakebench.oracles.ordinary.motion import CLOSE, OPEN


class HandleIntercept(ShakeBenchFutureOracle):
    """Bind one passive forecast epoch to the first robot influence on the scene."""

    require_control_step = True
    _command = HandheldToolMotion._table_command

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self.binding = PassiveBinding(env)
        self.binding.body_ids = [env.tool_body_id, env.table_body_id]
        self.gate, self.epoch = "free", 0
        self.last_tick = env._physics_step_index
        self.forecast_calls = 0
        self.bound_data = env.sim.data._data
        model = env.sim.model._model
        limits = model.actuator_ctrlrange[self.binding.finger_actuators]
        stroke = np.sum(limits[:, 1] - limits[:, 0])
        self.jaw_speed = stroke * env.robots[0].gripper["right"].speed / (2 * self.control_dt)
        self.fingers = finger_geom_groups(model)
        self.handle = {self.handle_id}
        self._bind_physics()
        if self.binding.contact(env.sim.data._data):
            self._influence(self.last_tick)

    def _bind_physics(self):
        def observe(time_s, policy_step=False):
            self.last_tick = self.env._physics_step_index
            if self.gate == "free" and self.binding.contact(self.bound_data):
                self._influence(self.last_tick)

        self._observe_physics(observe, after_step=getattr(self, "_observe_score", None))

    def _passive_future(self):
        return certified_cpu_forecast(self.env, self.binding, round(0.8 / self.control_dt), self.epoch)

    def _influence(self, tick):
        if self.gate == "free":
            self.gate = "controlled"
            self._clear_contact_plan()
            self.motion.hold_target = None
            self.orientation = self._eef_rotation()
            self._log("influence", tick=tick)

    def _prepare_action(self, observation, *, time_s):
        if self.env._physics_step_index < self.last_tick or self.env.sim.data._data is not self.bound_data:
            self.reset()
        super()._prepare_action(observation, time_s=time_s)

    def forecast(self):
        self._require_open()
        if self.env._physics_step_index != self.env.timestep * self.env._control_steps:
            raise RuntimeError("handle forecast requires a synchronized control boundary")
        if self.binding.contact(self.env.sim.data._data) or self.gate != "free":
            raise RuntimeError("tool or support is already influenced")
        future = self._passive_future()
        self.forecast_calls += 1
        self._log(
            "forecast",
            start=future.times[0],
            end=future.times[-1],
            source=future.source_hash,
            reason=future.stop_reason,
        )
        return future

    def _matches(self, future, i):
        data, ids = self.env.sim.data._data, self.binding.body_ids
        pos, angle = pose_replay_error(
            future.positions[i], future.rotations[i], data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3)
        )
        return (
            self.gate == "free"
            and future.epoch == self.epoch
            and abs(data.time - future.times[i]) < 1e-5
            and pos <= REPLAY_POSITION_TOLERANCE_M
            and angle <= REPLAY_ROTATION_TOLERANCE_RAD
        )

    def _pinched(self):
        return all(self.state.touching_geoms(group, self.handle) for group in self.fingers)

    def _pinch_plan(self, future):
        start, wrist = self._eef(), self._eef_rotation()
        points, wrists = zip(
            *(
                self._grasp_pose(position[0], rotation[0], rotation[1])
                for position, rotation in zip(future.positions, future.rotations)
            )
        )
        dt = self.control_dt
        grip_width = 2 * self.env.sim.model._model.geom_size[self.handle_id, 1]
        close_delay = dt + max(0.0, self.state.opening() - grip_width) / self.jaw_speed
        # Reach the vertical capture band before the inner jaw spacing drops below the grip width.
        offset = wrists[0].T @ (start - points[0])
        distance = np.linalg.norm(offset)
        for i in range(2, len(future.times)):
            duration = future.times[i] - future.times[0]
            if duration < max(close_delay + dt, 1.875 * distance / 0.30):
                continue
            times = future.times[: i + 1]
            fractions = [blend(t - times[0], duration)[0] for t in times]
            # Decay only the wrist-to-handle offset. The pads must follow the full orbital
            # displacement even at the start of descent, while the jaws are still wide.
            positions = [p + (1 - u) * (r @ offset) for u, p, r in zip(fractions, points, wrists)]
            rotations = [_slerp(wrist, r, u) for u, r in zip(fractions, wrists)]
            plan = ContactPlan(times, positions, rotations, times[-1] - close_delay, future.source_hash)
            lag = self.controller.kd[:3] / self.controller.kp[:3]
            lead = plan.twists[:, :3] * lag + plan.accelerations[:, :3] / self.controller.kp[:3]
            if np.any(np.abs(lead) > self.state.action_scale[:3] * 1.3):
                continue
            self.orientation = wrists[i]
            if self._retarget(points[i]):
                return plan
        return None

    def _intercept(self):
        self.transition("approach")
        for _ in range(70):
            if self.gate != "free":
                return
            table = self._table()[1]
            point, self.orientation = self._grasp_pose(*self._tool(), table)
            hover = point + 0.047 * table[:, 2]
            if (
                np.linalg.norm(hover - self._eef()) < 0.014
                and np.linalg.norm(self._eef_rotation() - self.orientation) < 0.18
            ):
                break
            yield self._command(hover, OPEN, limit=0.035, rotation_limit=0.65)
        self.transition("intercept")
        for _ in range(12):
            if self.gate != "free":
                return
            future = self._contact_prediction = self.forecast()
            plan = self.contact_plan = self._pinch_plan(future)
            if plan is None:
                self._log("no_reachable_arrival", samples=len(future.times))
                yield self._command(self._eef(), OPEN)
                continue
            self._log("arrival", time_s=plan.contact_time_s, close_at=plan.close_at_s)
            for i, now in enumerate(plan.times[:-1]):
                if not self._matches(future, i):
                    break
                point, self.orientation, twist, acceleration = plan.sample(now + self.control_dt / 2)
                lag = self.controller.kd[:3] / self.controller.kp[:3]
                target = point + lag * twist[:3] + acceleration[:3] / self.controller.kp[:3]
                grip = CLOSE if now + self.control_dt / 2 >= plan.close_at_s else OPEN
                yield self.motion.command(target, grip, limit=0.05, rotation_limit=0.5)
            if self.gate == "free" and self._matches(future, len(plan.times) - 1):
                # The planned arrival can precede contact by a few servocycles.
                # Finish the commanded pinch while the handle stays between the pads.
                for _ in range(8):
                    if self.gate != "free":
                        return
                    point, self.orientation = self._grasp_pose(*self._tool(), self._table()[1])
                    error = self.orientation.T @ (point - self._eef())
                    if np.any(np.abs(error) > [0.015, 0.024, 0.014]):
                        break
                    yield self._command(point, CLOSE, limit=0.012)
            self._clear_contact_plan()
        if self.gate == "free":
            self.abort("no reachable handle interception")

    def _pickup(self):
        yield from self._intercept()
        if self.abort_requested:
            return
        self.transition("seat_handle")
        for i in range(36):
            point, self.orientation = self._grasp_pose(*self._tool(), self._table()[1])
            if i >= 8 and self._pinched():
                break
            yield self._command(point, CLOSE, limit=0.02)
        else:
            self.abort("bilateral handle contact missing")
            return
        self.grip = CLOSE
        return True

    def _task_diagnostics(self):
        return dict(super()._task_diagnostics(), gate=self.gate, epoch=self.epoch, forecast_calls=self.forecast_calls)


class MJWarpHandleIntercept(MJWarpHostSync):
    """Bind forecasts and first-contact detection to the native CUDA solver."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        env = self.env
        self.forecaster = MJWarpForecaster(self.batch, self.binding, horizon_s=0.8)
        self.forecaster.permission = lambda: self.gate == "free" and not self._closed
        if hasattr(self, "_observe_score"):
            prior_sample = getattr(self.batch, "sample_observer", None)

            def sample_score(world, sample):
                if prior_sample is not None:
                    prior_sample(world, sample)
                self._observe_score(sample.time)

            self.batch.sample_observer = sample_score
            self._future_resources.callback(setattr, self.batch, "sample_observer", prior_sample)
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            self.last_tick = env._physics_step_index
            hits = np.flatnonzero(self.batch.contact_history & 2)
            if len(hits):
                self._influence(self.last_tick - self.batch.steps + int(hits[0]))

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)
        self._future_resources.callback(setattr, self.forecaster, "permission", lambda: False)

    def _passive_future(self):
        if int(self.batch.tick.numpy()[0]) != self.env._physics_step_index:
            raise RuntimeError("handle forecast requires synchronized device physics")
        return self.forecaster.forecast(epoch=self.epoch)
