"""Composable motion operations shared by every ordinary task.

Operations yield one normalized command per control tick and return MotionResult.
Targets may be callables evaluated against the current frame. Completion and
contact guards are explicit callables supplied by the task; the executor knows
no object names, simulator contacts, task phases or evaluator metrics.
"""

from dataclasses import dataclass

import numpy as np

from shakebench.oracles.ordinary.control import OSC_RESPONSE_TIME_S as OSC_LAG_S
from shakebench.oracles.ordinary.kinematics import _turn_angle
from shakebench.oracles.ordinary.state import OracleInputError

OPEN, CLOSE = -1.0, 1.0

# Defaults paired with the ramped rotation-vector controller; tasks may override them.
RAMPED_MOVE_ROTATION_TOLERANCE_RAD = 0.05
RAMPED_MOVE_MINIMUM_DELTA_M = 0.004
RAMPED_MOVE_STALL_DISTANCE_M = 5e-5
RAMPED_MOVE_STALL_ROTATION_RAD = 1e-3
RAMPED_MOVE_TIMEOUT_STEPS = 200
RAMPED_MOVE_ROTATION_LIMIT = 0.3


@dataclass(frozen=True)
class MotionResult:
    """A motion outcome, distinct from task completion or evaluator success."""

    ok: bool
    reason: str
    steps: int = 0

    def __bool__(self):
        return self.ok


def rounded_path(points, rounds=2):
    """Round a polyline without changing its endpoints."""
    path = np.asarray(points, dtype=float)
    for _ in range(rounds):
        rounded = [path[0]]
        for start, end in zip(path[:-1], path[1:]):
            rounded.extend((0.75 * start + 0.25 * end, 0.25 * start + 0.75 * end))
        rounded.append(path[-1])
        path = np.asarray(rounded)
    return path


class MotionExecutor:
    """Own motion targets and use a single OSC mapper for all operations."""

    def __init__(self, state, mapper):
        self.state = state
        self.mapper = mapper
        self.orientation = np.eye(3)
        self.grip = CLOSE
        self.hold_target = None
        self.acceleration_scale = 1.0
        self.last_result = None

    def result(self, ok, reason, steps):
        self.last_result = MotionResult(ok, reason, steps)
        return self.last_result

    def _steps(self, seconds):
        if not np.isfinite(seconds) or seconds < 0:
            raise OracleInputError("duration must be finite and non-negative")
        return int(np.ceil(seconds / self.state.dt - 1e-12))

    @staticmethod
    def _target(target):
        point = np.asarray(target() if callable(target) else target, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise OracleInputError("motion target must be a finite three-vector")
        return point

    def command(self, target, grip=None, limit=None, rotation_limit=None, *, compensation=None):
        """Track a position with the current wrist orientation and gripper target.

        Payload compensation is added after the motion clip, before frame
        conversion and saturation, so braking never removes load support.
        """
        profile = self.mapper.profile
        limit = profile.position_limit_m if limit is None else limit
        limit = np.asarray(limit, dtype=float)
        if limit.shape not in ((), (3,)) or not np.isfinite(limit).all() or np.any(limit <= 0):
            raise OracleInputError("position delta limit must be a positive finite scalar or three-vector")
        self.hold_target = self._target(target).copy()
        if grip is not None:
            self.grip = grip
        delta = np.clip(self.hold_target - self.state.position(), -limit, limit)
        rotation = self.mapper.rotation_error(self.orientation)
        if compensation is not None:
            linear, angular = compensation()
            delta = delta + linear
            rotation = rotation + angular
        return self.mapper.action(
            delta,
            rotation,
            self.grip,
            rotation_limit=rotation_limit,
            acceleration_scale=self.acceleration_scale,
        )

    def velocity_command(self, velocity, grip, *, response_s, rotation_limit=None):
        """Convert a calibrated reference velocity to a physical OSC displacement."""
        self.grip = grip
        return self.mapper.action(
            np.asarray(velocity) * response_s,
            self.mapper.rotation_error(self.orientation),
            grip,
            rotation_limit=rotation_limit,
            acceleration_scale=self.acceleration_scale,
        )

    def travel_step(self, distance, speed):
        if not np.isfinite(speed) or speed <= 0:
            raise OracleInputError("speed must be finite and positive")
        profile = self.mapper.profile
        acceleration = profile.linear_acceleration * self.acceleration_scale
        if np.isfinite(acceleration):
            lag_speed = acceleration * profile.response_time_s
            speed = min(speed, np.sqrt(lag_speed**2 + 2 * acceleration * distance) - lag_speed)
        return min(distance, speed * profile.response_time_s)

    def orientation_error(self):
        return _turn_angle(self.state.rotation(), self.orientation)

    def move_to(
        self,
        target,
        *,
        speed=0.14,
        tolerance=0.003,
        timeout_s=6.0,
        rotation_tolerance=None,
        rotation_limit=None,
        minimum_delta_m=0.008,
        stall_distance_m=2e-5,
        stall_rotation_rad=None,
        stall_s=1.25,
        reached=None,
        guard=None,
        before_step=None,
        command=None,
        position_gain=1.0,
    ):
        """Move to a static/live target; task guards never silently stop the whole plan."""
        if not np.isfinite(tolerance) or tolerance < 0:
            raise OracleInputError("position tolerance must be finite and non-negative")
        self.travel_step(0.0, speed)
        command = self.command if command is None else command
        previous, previous_rotation = self.state.position(), self.state.rotation()
        stalled = 0
        count = self._steps(timeout_s)
        for index in range(count + 1):
            current = self.state.position()
            delta = self._target(target) - current
            distance = float(np.linalg.norm(delta))
            if guard is not None and not guard():
                return self.result(False, "guard_failed", index)
            position_ok = distance < tolerance if reached is None else reached(distance)
            if position_ok and (rotation_tolerance is None or self.orientation_error() < rotation_tolerance):
                return self.result(True, "reached", index)
            if index == count:
                break
            if before_step is not None:
                before_step(distance)
            gain = position_gain() if callable(position_gain) else position_gain
            if not np.isfinite(gain) or gain <= 0:
                raise OracleInputError("position gain must be finite and positive")
            step = min(distance * gain, self.travel_step(distance, speed))
            waypoint = current + (delta * step / distance if distance > 1e-9 else 0.0)
            yield command(waypoint, limit=max(minimum_delta_m, step), rotation_limit=rotation_limit)
            rotation = self.state.rotation()
            stationary = np.linalg.norm(self.state.position() - previous) < stall_distance_m
            if stall_rotation_rad is not None:
                stationary = stationary and _turn_angle(previous_rotation, rotation) < stall_rotation_rad
            stalled = stalled + 1 if stationary else 0
            if stall_s is not None and stalled >= self._steps(stall_s):
                return self.result(False, "stalled", index + 1)
            previous, previous_rotation = self.state.position(), rotation
        return self.result(False, "timeout", count)

    def hold(self, duration_s, *, grip=None, target=None, command=None):
        """Hold a captured pose, or an explicitly supplied live target."""
        target = self.state.position() if target is None else target
        command = self.command if command is None else command
        if grip is not None:
            self.grip = grip
        count = self._steps(duration_s)
        for _ in range(count):
            yield command(self._target(target))
        return self.result(True, "held", count)

    def close_gripper(self, duration_s, **kwargs):
        return (yield from self.hold(duration_s, grip=CLOSE, **kwargs))

    def open_gripper(self, duration_s, **kwargs):
        return (yield from self.hold(duration_s, grip=OPEN, **kwargs))

    def wait_until(self, predicate, *, timeout_s, command=None):
        target = self.state.position()
        command = self.command if command is None else command
        count = self._steps(timeout_s)
        for index in range(count + 1):
            if predicate():
                return self.result(True, "condition_met", index)
            if index < count:
                yield command(target)
        return self.result(False, "timeout", count)

    def retreat(self, displacement, *, clear, speed=0.15, timeout_s=None, command=None):
        """Withdraw and require explicit evidence that residual contact has cleared."""
        displacement = self._target(displacement)
        length2 = float(np.dot(displacement, displacement))
        if length2 <= 1e-12:
            raise OracleInputError("retreat displacement must be nonzero")
        command = self.command if command is None else command
        start = self.state.position()
        goal = start + displacement
        previous, slow = start, 0
        count = self._steps(60 * self.state.dt if timeout_s is None else timeout_s)
        for index in range(count):
            current = self.state.position()
            delta = goal - current
            distance = np.linalg.norm(delta)
            travelled = float(np.dot(current - start, displacement)) / length2
            slow = slow + 1 if np.linalg.norm(current - previous) / self.state.dt < 0.01 else 0
            if (distance < 0.005 or (travelled >= 0.7 and slow >= 3)) and clear():
                return self.result(True, "released", index)
            previous = current
            step = self.travel_step(distance, speed)
            waypoint = current + (delta * step / distance if distance > 1e-9 else 0.0)
            yield command(waypoint, limit=max(0.004, step))
        travelled = float(np.dot(self.state.position() - start, displacement)) / length2
        released = travelled >= 0.7 and clear()
        return self.result(bool(released), "released" if released else "contact_retained", count)

    def follow_path(
        self,
        waypoints,
        grip,
        *,
        speed=0.14,
        acceleration=0.5,
        position_tolerance=0.002,
        response_scale=1.0,
        command=None,
    ):
        """Track a rounded path with lookahead and a bounded reference-speed ramp."""
        if any(not np.isfinite(x) or x <= 0 for x in (speed, acceleration, position_tolerance, response_scale)):
            raise OracleInputError("path speed, acceleration, tolerance and response scale must be positive")
        dt = self.state.dt
        start = self.state.position()
        path = rounded_path([start, *[self._target(p) for p in waypoints]])
        vectors = np.diff(path, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        keep = lengths > 1e-9
        vectors, lengths = vectors[keep], lengths[keep]
        if not len(lengths):
            return self.result(True, "reached", 0)
        starts = path[:-1][keep]
        cumulative = np.r_[0.0, np.cumsum(lengths)]
        total = cumulative[-1]
        final = path[-1]
        if command is None:
            command = lambda velocity, grip: self.velocity_command(velocity, grip, response_s=OSC_LAG_S)

        def sample(distance):
            index = min(np.searchsorted(cumulative, distance, side="right") - 1, len(lengths) - 1)
            fraction = (distance - cumulative[index]) / lengths[index]
            return starts[index] + fraction * vectors[index]

        progress = command_speed = 0.0
        final_correction_sent = False
        stalled = 0
        previous = start
        max_steps = int(np.ceil(total / (speed * dt * response_scale))) * 2 + round(2 / dt)
        for index in range(max_steps):
            current = self.state.position()
            fractions = np.clip(np.einsum("ij,ij->i", current - starts, vectors) / lengths**2, 0, 1)
            candidates = cumulative[:-1] + fractions * lengths
            valid = candidates >= progress - 1e-9
            distances = np.linalg.norm(starts + fractions[:, None] * vectors - current, axis=1)
            distances[~valid] = np.inf
            progress = max(progress, candidates[np.argmin(distances)])
            remaining = total - progress
            reference = sample(min(total, progress + max(0.012, 0.15 * speed)))
            direction = reference - current
            distance = np.linalg.norm(direction)
            if distance > 0:
                direction /= distance
            final_error = np.linalg.norm(final - current)
            command_speed = min(
                speed,
                command_speed + acceleration * dt,
                np.sqrt(2 * acceleration * max(remaining, final_error) / response_scale),
            )
            velocity = direction * min(command_speed, distance / dt)
            rotation = self.mapper.rotation_error(self.orientation)
            if remaining < position_tolerance and final_error < position_tolerance and np.linalg.norm(rotation) < 0.02:
                if final_error < 1e-6 or final_correction_sent:
                    return self.result(True, "reached", index)
                velocity = (final - current) / dt
                final_correction_sent = True
            moved = np.linalg.norm(current - previous)
            stalled = (
                stalled + 1
                if moved < 2e-5
                and final_error > position_tolerance
                and distance > 0.002
                and np.linalg.norm(rotation) < 0.02
                else 0
            )
            if stalled >= round(1 / dt):
                return self.result(False, "stalled", index)
            previous = current
            yield command(velocity, grip)
        reached = (
            np.linalg.norm(final - self.state.position()) < position_tolerance
            and np.linalg.norm(self.mapper.rotation_error(self.orientation)) < 0.02
        )
        return self.result(bool(reached), "reached" if reached else "timeout", max_steps)
