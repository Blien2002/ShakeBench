"""Lifecycle for policies that consult a passive future of the bound environment."""

from abc import abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.oracles.policy import OraclePolicy


@dataclass(frozen=True, eq=False)
class ContactPlan:
    """World-frame tool references through first contact, on the simulation clock."""

    times: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    close_at_s: float | None
    source_hash: str
    twists: np.ndarray = field(init=False, repr=False)
    accelerations: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        times = np.asarray(self.times)
        if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
            raise ValueError("contact plan requires increasing sample times")
        if self.close_at_s is not None and not times[0] <= self.close_at_s <= times[-1]:
            raise ValueError("gripper command must lie inside the contact plan")
        for name, shape in (("times", times.shape), ("positions", (len(times), 3)), ("rotations", (len(times), 3, 3))):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid contact plan {name}")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        periods = np.diff(self.times)[:, None]
        velocity = np.diff(self.positions, axis=0) / periods
        turns = self.rotations[1:] @ self.rotations[:-1].transpose(0, 2, 1)
        omega = Rotation.from_matrix(turns).as_rotvec() / periods
        twists = np.column_stack((velocity, omega))
        midpoints = (self.times[1:] + self.times[:-1]) / 2
        rates = np.gradient(twists, midpoints, axis=0) if len(twists) > 1 else np.zeros_like(twists)
        for name, value in (("twists", twists), ("accelerations", rates)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def contact_time_s(self):
        return float(self.times[-1])

    def sample(self, time_s):
        """Return pose, world twist (linear then angular) and acceleration at a control sample."""
        i = int(np.clip(np.searchsorted(self.times, time_s, side="right") - 1, 0, len(self.times) - 2))
        dt = self.times[i + 1] - self.times[i]
        u = np.clip((time_s - self.times[i]) / dt, 0, 1)
        twist = self.twists[i]
        rotation = Rotation.from_rotvec(u * dt * twist[3:]).as_matrix() @ self.rotations[i]
        return self.positions[i] + u * dt * twist[:3], rotation, twist, self.accelerations[i]


class ShakeBenchFutureOracle(OraclePolicy):
    """Own episode hooks and shadow resources. Tasks define forecast access and planning.

    Generator-based tasks also inherit their ordinary task oracle for motion execution.
    PickPlace delegates motion to its ordinary controller. Both share the same public
    action, reset, close and diagnostics contract.
    """

    require_control_step = False

    def __init__(self, env, **kwargs):
        self._future_resources = ExitStack()
        super().__init__(env, **kwargs)

    def reset(self):
        """Rebind predictions, clocks and observers after the caller resets physics."""
        self._require_open()
        self.expected_timestep = self.env.timestep
        self.start_tick = self.env._physics_step_index
        try:
            super().reset()
        except Exception:
            self.close()
            raise

    def _prepare_action(self, observation, *, time_s):
        super()._prepare_action(observation, time_s=time_s)
        if not self.require_control_step:
            return
        if self.env.timestep != self.expected_timestep or self.env._physics_step_index < self.start_tick:
            raise RuntimeError("step once after each action and reset the oracle after resetting the environment")
        self.expected_timestep += 1
        self.start_tick = self.env._physics_step_index

    @abstractmethod
    def forecast(self, *args, **kwargs):
        """Query the bound task's passive future under its contact and horizon rules."""

    def _clear_contact_plan(self):
        self.contact_plan = None
        self._contact_prediction = None
        self._next_contact_query_s = -np.inf

    def _contact_reference(self, now, dt, position, speed, tolerance, candidates):
        """Commit the first qualified candidate and reuse it until influence or a miss.

        candidates(future, now) yields task-qualified plans in the task's priority order.
        A late approach can still use the remaining samples of the original prediction.
        """
        self._require_open()
        if self.gate != "free":
            self._clear_contact_plan()
            return None
        after = now
        plan = self.contact_plan
        if plan is not None:
            remaining = plan.contact_time_s - now
            distance = np.linalg.norm(plan.positions[-1] - position)
            if remaining < -1e-9 or distance > speed * max(0, remaining) + tolerance:
                after = max(now, plan.contact_time_s)
                self.contact_plan = None
        if self.contact_plan is None:
            if self._contact_prediction is None:
                if now + 1e-9 < self._next_contact_query_s:
                    return None
                self._contact_prediction = self.forecast()
                self._next_contact_query_s = now + max(dt, self._contact_prediction.times[-1] - now)
            self.contact_plan = next(
                (p for p in candidates(self._contact_prediction, now) if p.contact_time_s > after), None
            )
            if self.contact_plan is None:
                self._contact_prediction = None
                return None
        plan = self.contact_plan
        closing = plan.close_at_s is not None and now + 1e-9 >= plan.close_at_s
        return (*plan.sample(now + dt / 2), closing)

    def _observe_physics(self, callback, *, after_step=None):
        """Observe both sides of a physics step, with an optional post-step audit."""
        env = self.env
        env.add_pre_physics_step_hook(callback)
        self._future_resources.callback(self._remove_hook, "_pre_physics_step_hooks", callback)
        env.add_post_physics_step_hook(callback)
        self._future_resources.callback(self._remove_hook, "_post_physics_step_hooks", callback)
        if after_step is not None:
            env.add_post_physics_step_hook(after_step)
            self._future_resources.callback(self._remove_hook, "_post_physics_step_hooks", after_step)

    def _remove_hook(self, name, callback):
        hooks = getattr(self.env, name)
        if callback in hooks:
            hooks.remove(callback)

    def _close_task(self):
        self._clear_contact_plan()
        try:
            self._future_resources.close()
        finally:
            super()._close_task()


class MJWarpHostSync:
    """Refresh the host physics view before a policy binds or reads it."""

    def reset(self):
        self._require_open()
        self.sync_host()
        super().reset()

    def _prepare_action(self, observation, *, time_s):
        self.sync_host()
        super()._prepare_action(observation, time_s=time_s)

    def sync_host(self):
        env = self.batch.envs[0]
        self.batch.download_world(0)
        env.timestep = self.batch.policy_step
        env.cur_time = float(env.sim.data.time)
        env._physics_step_index = int(self.batch.tick.numpy()[0])
