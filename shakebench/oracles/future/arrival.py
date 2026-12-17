"""Immutable world-frame arrival paths for passive-future task plans.

Pure robot reference kinematics: no simulation, future object poses or action
branch search. All positions and rotations are in the world frame.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def blend(time_s, duration_s):
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("positive finite segment duration required")
    u = float(np.clip(time_s / duration_s, 0.0, 1.0))
    s = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
    v = 30.0 * u**2 * (1.0 - u) ** 2 / duration_s
    a = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / duration_s**2
    return s, v, a


def segment_duration(displacement_m, angle_rad, kp, kd, action_scale, normal=(0.0, 0.0, 1.0), *, control_freq):
    """Bound PD feedforward within the existing held-motion action contract."""
    kp, kd = np.asarray(kp), np.asarray(kd)
    lag = kd / kp
    position_budget = float(np.min(action_scale[:3]))
    normal_budget = position_budget * 0.35
    angular_budget = float(np.min(action_scale[3:]))
    distance = float(np.linalg.norm(displacement_m))
    normal_distance = abs(float(np.dot(displacement_m, normal)))
    # max s'=1.875/D, max |s''|=10/sqrt(3)/D^2.
    duration = max(
        0.75,
        1.875 * distance * np.max(lag[:3]) / (0.65 * position_budget),
        np.sqrt((10.0 / np.sqrt(3)) * distance / (0.25 * position_budget * np.min(kp[:3]))),
        1.875 * normal_distance * np.max(lag[:3]) / (0.65 * normal_budget),
        np.sqrt((10.0 / np.sqrt(3)) * normal_distance / (0.25 * normal_budget * np.min(kp[:3]))),
        1.875 * abs(angle_rad) * np.max(lag[3:]) / (0.65 * angular_budget),
    )
    return np.ceil(duration * control_freq) / control_freq


@dataclass(frozen=True)
class Segment:
    start_s: float
    duration_s: float
    p0: np.ndarray
    p1: np.ndarray
    r0: np.ndarray
    r1: np.ndarray

    def __post_init__(self):
        for key in ["p0", "p1", "r0", "r1"]:
            value = np.array(getattr(self, key), dtype=float, copy=True)
            expected = (3,) if key.startswith("p") else (3, 3)
            if value.shape != expected or not np.isfinite(value).all():
                raise ValueError("finite reference pose required")
            value.setflags(write=False)
            object.__setattr__(self, key, value)
        blend(0.0, self.duration_s)

    @property
    def end_s(self):
        return self.start_s + self.duration_s

    def sample(self, time_s):
        s, ds, dds = blend(time_s - self.start_s, self.duration_s)
        delta = self.p1 - self.p0
        turn = Rotation.from_matrix(self.r1 @ self.r0.T).as_rotvec()
        return (
            self.p0 + s * delta,
            Rotation.from_rotvec(s * turn).as_matrix() @ self.r0,
            ds * delta,
            dds * delta,
            ds * turn,
            dds * turn,
        )


@dataclass(frozen=True)
class ArrivalPath:
    segments: tuple
    target_time_s: float
    target_position_world_m: np.ndarray
    target_rotation_world: np.ndarray

    def __post_init__(self):
        if not self.segments:
            raise ValueError("a nonempty path is required")
        for left, right in zip(self.segments, self.segments[1:]):
            if abs(left.end_s - right.start_s) > 1e-8:
                raise ValueError("reference segment clocks must join")
            if not np.allclose(left.p1, right.p0, atol=1e-12, rtol=0):
                raise ValueError("reference positions must join")
            if not np.allclose(left.r1, right.r0, atol=1e-12, rtol=0):
                raise ValueError("reference rotations must join")
        for name in ["target_position_world_m", "target_rotation_world"]:
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def end_s(self):
        return self.segments[-1].end_s

    def sample(self, time_s):
        for segment in self.segments:
            if time_s <= segment.end_s:
                return segment.sample(time_s)
        return self.segments[-1].sample(time_s)
