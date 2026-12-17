"""One OSC conversion path, with explicit task calibration and owned ramp state."""

from dataclasses import dataclass

import numpy as np
from robosuite.utils.control_utils import orientation_error
from scipy.linalg import expm

from shakebench.oracles.ordinary.kinematics import _rotvec
from shakebench.oracles.ordinary.state import OracleInputError

PANDA_OSC_STIFFNESS = 150.0
OSC_RESPONSE_TIME_S = 2.0 / np.sqrt(PANDA_OSC_STIFFNESS)
LINEAR_ACCEL_MPS2 = 0.5
ANGULAR_ACCEL_RAD_S2 = 3.0
UNCOUPLE_POSITION_ORIENTATION = True


def wrench_to_pose_delta(mass_matrix, jacobian, wrench, gains):
    """Map a task-space wrench to its OSC pose bias, without frame conversion or clipping.

    Callers select coupled or separate Jacobians and supply their own measured
    or committed wrench. Load support and action-ramp ordering stay with them.
    """
    return jacobian @ np.linalg.solve(mass_matrix, jacobian.T) @ wrench / gains


def held_osc_displacement(controller, dt, desired_velocity):
    """Invert the fixed OSC goal's six-axis velocity response over one control interval."""
    jac = controller.J_full
    mobility = jac @ np.linalg.solve(controller.mass_matrix, jac.T)
    # The OSC weights translation and rotation separately. Their torques still move the same joints.
    zero = np.zeros((3, 3))
    inertia = np.block([[np.linalg.pinv(mobility[:3, :3]), zero], [zero, np.linalg.pinv(mobility[3:, 3:])]])
    response = mobility @ inertia
    dynamics = np.block([[np.zeros((6, 6)), np.eye(6)], [-response * controller.kp, -response * controller.kd]])
    transition = expm(dt * dynamics)
    velocity = np.r_[controller.ref_pos_vel, controller.ref_ori_vel]
    required = desired_velocity - transition[6:, 6:] @ velocity
    return np.linalg.lstsq(-transition[6:, :6], required, rcond=1e-6)[0]


@dataclass(frozen=True)
class ControlProfile:
    """OSC calibration; limits precede frame conversion and actuator saturation.

    Cross-product error retains the contact controllers' calibrated response;
    rotation-vector error supports the large wrist turns used in reorientation.
    These are independent numerical choices, not task or motion categories.
    """

    position_limit_m: float = 0.008
    rotation_limit: float = 0.08
    rotation_error: str = "cross"
    rotation_clip_rad: float = float("inf")
    linear_acceleration: float = float("inf")
    angular_acceleration: float = float("inf")
    response_time_s: float = OSC_RESPONSE_TIME_S
    rotation_deadband: float = 0.0

    def __post_init__(self):
        if self.rotation_error not in {"cross", "rotvec"}:
            raise OracleInputError("rotation_error must be cross or rotvec")
        if self.rotation_limit > 1:
            raise OracleInputError("rotation_limit must not exceed one")
        for name in ("position_limit_m", "rotation_limit", "response_time_s"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise OracleInputError(f"{name} must be finite and positive")
        for name in ("rotation_clip_rad", "linear_acceleration", "angular_acceleration"):
            if np.isnan(getattr(self, name)) or getattr(self, name) <= 0:
                raise OracleInputError(f"{name} must be positive")
        if not np.isfinite(self.rotation_deadband) or self.rotation_deadband < 0:
            raise OracleInputError("rotation_deadband must be finite and non-negative")


# Immutable presets; tasks can use dataclasses.replace for individual calibration.
DEADBAND_CONTROL = ControlProfile(rotation_deadband=0.004)
RAMPED_ROTATION_CONTROL = ControlProfile(
    position_limit_m=0.01,
    rotation_limit=0.3,
    rotation_error="rotvec",
    rotation_clip_rad=0.5,
    linear_acceleration=LINEAR_ACCEL_MPS2,
    angular_acceleration=ANGULAR_ACCEL_RAD_S2,
)


class OSCActionMapper:
    """Frame conversion, actuator clipping, optional acceleration ramp and scaling."""

    def __init__(self, state, profile):
        self.state = state
        self.profile = profile
        self.linear_delta = np.zeros(3)
        self.angular_delta = np.zeros(3)

    def rotation_error(self, desired):
        current = self.state.rotation()
        error = (
            orientation_error(desired, current)
            if self.profile.rotation_error == "cross"
            else _rotvec(desired @ current.T)
        )
        if np.linalg.norm(error) < self.profile.rotation_deadband:
            error[:] = 0
        return np.clip(error, -self.profile.rotation_clip_rad, self.profile.rotation_clip_rad)

    def action(
        self,
        translation,
        rotation,
        grip,
        *,
        translation_limit=1.0,
        rotation_limit=None,
        acceleration_scale=1.0,
        dtype=float,
    ):
        vectors = np.asarray([translation, rotation], dtype=float)
        if vectors.shape != (2, 3) or not np.all(np.isfinite(vectors)):
            raise OracleInputError("OSC translation and rotation must be finite three-vectors")
        if not np.isfinite(grip) or abs(grip) > 1:
            raise OracleInputError("gripper command must lie in [-1, 1]")
        rotation_limit = self.profile.rotation_limit if rotation_limit is None else rotation_limit
        if any(not np.isfinite(x) or not 0 <= x <= 1 for x in (translation_limit, rotation_limit)):
            raise OracleInputError("normalized command limits must lie in [0, 1]")
        if not np.isfinite(acceleration_scale) or acceleration_scale <= 0:
            raise OracleInputError("acceleration_scale must be finite and positive")
        translation, rotation = self.state.controller_vectors(*vectors)
        scale = self.state.action_scale
        if scale.shape != (6,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise OracleInputError("OSC action scales must be six finite positive values")
        # Cast before capability clipping to preserve the public float32 action contract.
        normalized = np.r_[translation / scale[:3], rotation / scale[3:]].astype(dtype)
        normalized = np.clip(normalized, -1, 1)
        normalized[:3] = np.clip(normalized[:3], -translation_limit, translation_limit)
        normalized[3:] = np.clip(normalized[3:], -rotation_limit, rotation_limit)
        for desired, previous, acceleration, axis in (
            (normalized[:3] * scale[:3], self.linear_delta, self.profile.linear_acceleration, slice(0, 3)),
            (normalized[3:] * scale[3:], self.angular_delta, self.profile.angular_acceleration, slice(3, 6)),
        ):
            if np.isfinite(acceleration):
                change = desired - previous
                maximum = acceleration * acceleration_scale * self.profile.response_time_s * self.state.dt
                previous += change * min(1.0, maximum / max(np.linalg.norm(change), 1e-9))
                normalized[axis] = previous / scale[axis]
            else:
                previous[:] = desired
        return np.r_[normalized, np.asarray([grip], dtype=dtype)]
