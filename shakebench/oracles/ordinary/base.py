"""Shared oracle runtime: one lifecycle, input boundary and motion executor.

Tasks implement _initialize_task and _run. The caller resets and steps physics;
this runtime reads one frame, advances the lazy plan and validates one action.
All motion routes through MotionExecutor and OSCActionMapper. Task geometry,
contact evidence, recovery and scoring decisions stay in each task module.
End a plan with transition("done") or abort(reason); exhaustion alone is not success.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from shakebench.oracles.ordinary.control import ControlProfile, OSCActionMapper
from shakebench.oracles.ordinary.kinematics import _json_value
from shakebench.oracles.ordinary.motion import MotionExecutor
from shakebench.oracles.ordinary.state import EnvironmentState, ObservationState, OracleInputError
from shakebench.oracles.policy import OraclePolicy

ShakeBenchOracleError = OracleInputError


class ShakeBenchOracle(OraclePolicy):
    """Template for a policy returning normalized Panda OSC actions.

    Actions contain translation (3), orientation (3) and gripper (1), each in
    [-1, 1]. The task's floating-point dtype is preserved. Subclasses customize
    hooks rather than overriding ``action``, ``reset`` or ``close``. Diagnostics
    describe controller execution; the environment remains the scoring authority.
    """

    terminal_phases = frozenset({"done", "aborted", "failed"})

    control_profile = ControlProfile()
    move_rotation_tolerance = None
    move_minimum_delta_m = 0.008
    move_stall_distance_m = 2e-5
    move_stall_rotation_rad = None
    move_timeout_steps = 120
    move_rotation_limit = 0.08

    def __init__(self, env: Any = None, *, state_source=None) -> None:
        self._actions: Iterator[np.ndarray] | None = None
        if env is not None and state_source is not None:
            raise ShakeBenchOracleError("provide an environment or a state source, not both")
        self.state = EnvironmentState(env) if env is not None else state_source
        if self.state is None:
            raise ShakeBenchOracleError("an oracle requires an environment or a public state source")
        super().__init__(env)

    def _reset_task(self) -> None:
        """Rebind simulator references and rebuild episode state after env.reset()."""
        self.abort_requested = False
        self.verified = False
        self.failure_reason: str | None = None
        self.phase = "idle"
        self.trace: list[dict[str, Any]] = []
        self._plan_exhausted = False
        self._terminal_pose = None
        self.state.reset()
        self.control_dt = self.state.dt
        if isinstance(self.state, EnvironmentState):
            self.site, self.controller = self.state.site, self.state.controller
        self.motion = MotionExecutor(self.state, OSCActionMapper(self.state, self.control_profile))
        self._initialize_task()
        # _run is a generator: this must not execute the plan during construction.
        self._actions = iter(self._run())

    def _initialize_task(self) -> None:
        """Default tabletop references; tasks may supply other geometry explicitly."""
        self.worktable = self.env.sim.model.body_name2id(self.env.worktable_body_name)
        self.orientation = self._top_down_orientation()
        self.home_closing = self.orientation[:, 0].copy()
        self.base_world = self.env.sim.data.xpos[self.env.sim.model.body_name2id(self.env.robot_base_body_name)].copy()

    @abstractmethod
    def _run(self) -> Iterator[np.ndarray]:
        """Yield one action at a time, retaining task-specific phase transitions."""
        raise NotImplementedError("generator policies must implement _run")

    def _terminal_action(self) -> np.ndarray:
        """Capture a hold pose once; retain the last deliberate gripper command."""
        if self._terminal_pose is None:
            self._terminal_pose = self._eef(), self._eef_rotation()
        target, self.orientation = self._terminal_pose
        return self._command(target)

    def _prepare_action(self, observation: Mapping[str, Any] | None, *, time_s: float | None) -> None:
        previous_time = self.state.time_s if isinstance(self.state, ObservationState) else None
        self.state.prepare(observation, time_s)
        if previous_time is not None and self.state.time_s <= previous_time + 1e-12:
            self.reset()
            self.state.prepare(observation, time_s)

    def _compute_action(self, observation: Mapping[str, Any] | None, *, time_s: float | None) -> np.ndarray:
        # An advisory abort can be cleared by the plan's recovery before it returns.
        self._before_action()
        if not self.finished:
            try:
                return next(self._actions)
            except StopIteration:
                self._plan_exhausted = True
                self._on_plan_exhausted()
        # Compute the fallback lazily: hold controllers can update ramp buffers.
        return self._terminal_action()

    def _before_action(self) -> None:
        """Optional task-specific live guards, evaluated before advancing the plan."""

    def _on_plan_exhausted(self) -> None:
        if self.phase not in self.terminal_phases and not self.abort_requested:
            self.abort(self.failure_reason or "plan_exhausted")
        elif self.abort_requested and self.phase not in self.terminal_phases:
            self.abort(self.failure_reason or "plan_failed")

    @property
    def finished(self) -> bool:
        """Whether the controller will emit only terminal actions; not success."""
        return self._plan_exhausted or self.phase in self.terminal_phases

    def transition(self, phase: str, **details: Any) -> None:
        """Record a task-defined phase without imposing a global task state machine."""
        self.phase = phase
        self.trace.append({"time_s": float(self.state.time_s), "phase": phase, **details})

    def abort(self, reason: str) -> None:
        """End execution with an explicit reason and preserve the task's hold policy."""
        self.failure_reason = reason
        self.abort_requested = True
        self.phase = "aborted"
        self.trace.append({"event": "abort", "reason": reason, "step": self.steps})

    def _close_task(self) -> None:
        actions = self._actions
        self._actions = None
        if actions is not None and hasattr(actions, "close"):
            actions.close()

    def _task_diagnostics(self) -> Mapping[str, Any]:
        return {
            "phase": self.phase,
            "status": self.status,
            "finished": self.finished,
            "abort_requested": self.abort_requested,
            "failure_reason": self.failure_reason,
            "verified": self.verified,
            "motion": (
                None
                if self.motion.last_result is None
                else {
                    "ok": self.motion.last_result.ok,
                    "reason": self.motion.last_result.reason,
                    "steps": self.motion.last_result.steps,
                }
            ),
            "trace": self.trace,
        }

    def _eef(self) -> np.ndarray:
        return self.state.position()

    def _eef_rotation(self) -> np.ndarray:
        return self.state.rotation()

    def _table(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the live worktable surface origin and orientation in world space."""
        data = self.env.sim.data
        rotation = data.xmat[self.worktable].reshape(3, 3).copy()
        return data.xpos[self.worktable] + rotation @ [0, 0, self.env.arena.table_half_size[2]], rotation

    def _world(self, point: np.ndarray) -> np.ndarray:
        top, rotation = self._table()
        return top + rotation @ point

    def _top_down_orientation(self) -> np.ndarray:
        """Preserve the current wrist heading while pointing the tool down."""
        wrist_x = self._eef_rotation()[:, 0].copy()
        wrist_x[2] = 0
        norm = np.linalg.norm(wrist_x)
        if norm < 1e-12:
            raise ShakeBenchOracleError("top-down heading is undefined for a vertical wrist x axis")
        wrist_x /= norm
        down = np.array([0.0, 0.0, -1.0])
        return np.column_stack((wrist_x, np.cross(down, wrist_x), down))

    @property
    def status(self):
        if self.finished:
            return "aborted" if self.abort_requested or self.phase in {"aborted", "failed"} else "completed"
        return "running"

    @property
    def orientation(self):
        return self.motion.orientation

    @orientation.setter
    def orientation(self, value):
        self.motion.orientation = np.asarray(value, dtype=float).copy()

    @property
    def grip(self):
        return self.motion.grip

    @grip.setter
    def grip(self, value):
        self.motion.grip = float(value)

    def _command(self, target, grip=None, limit=None, rotation_limit=None):
        return self.motion.command(target, grip, limit, rotation_limit)

    def _move(self, target, *, speed=0.14, tolerance=0.003, timeout=None, rotation_limit=None, **conditions):
        rotation_limit = self.move_rotation_limit if rotation_limit is None else rotation_limit
        return (
            yield from self.motion.move_to(
                target,
                speed=speed,
                tolerance=tolerance,
                timeout_s=(self.move_timeout_steps if timeout is None else timeout) * self.control_dt,
                rotation_limit=rotation_limit,
                rotation_tolerance=self.move_rotation_tolerance,
                minimum_delta_m=self.move_minimum_delta_m,
                stall_distance_m=self.move_stall_distance_m,
                stall_rotation_rad=self.move_stall_rotation_rad,
                stall_s=25 * self.control_dt,
                command=self._command,
                **conditions,
            )
        )

    def _orient(self):
        target = self._eef()
        for index in range(151):
            if np.linalg.norm(self.motion.mapper.rotation_error(self.orientation)) < 0.03:
                return self.motion.result(True, "reached", index)
            if np.linalg.norm(self._eef() - target) > 0.02:
                return self.motion.result(False, "position_drift", index)
            if index < 150:
                yield self._command(target, rotation_limit=0.5)
        return self.motion.result(False, "timeout", 150)

    def _osc_action(self, velocity_world, grip):
        # Existing path speed calibration maps 1 reference unit/s to 5 cm of OSC delta.
        return self.motion.velocity_command(velocity_world, grip, response_s=0.05)

    def _follow(self, waypoints, grip, **kwargs):
        result = yield from self.motion.follow_path(waypoints, grip, command=self._osc_action, **kwargs)
        self.abort_requested = not result.ok
        return result

    def _hold(self, grip, steps):
        def command(target):
            error = target - self._eef()
            norm = np.linalg.norm(error)
            if norm > 0.04:
                error *= 0.04 / norm
            return self._osc_action(error, grip)

        return (yield from self.motion.hold(steps * self.control_dt, grip=grip, command=command))

    def _travel_step(self, distance, speed):
        return self.motion.travel_step(distance, speed)

    def _orientation_error(self):
        return self.motion.orientation_error()

    def _stop(self, reason):
        self.abort(reason)

    def _log(self, event, **values):
        self.trace.append(
            {"event": event, "step": self.steps, **{key: _json_value(value) for key, value in values.items()}}
        )


__all__ = ["ShakeBenchOracle", "ShakeBenchOracleError"]
