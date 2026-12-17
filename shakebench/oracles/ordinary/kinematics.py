"""Shared Panda grasp geometry, rotation math and scratch-data inverse kinematics."""

import mujoco
import numpy as np
from robosuite.utils.control_utils import orientation_error

# The minimum joint margin to accept along a planned path.
IK_MARGIN_MIN_RAD = 0.08
BRANCH_JUMP_RAD = 0.5  # largest joint change between consecutive densified poses
# The approach turns the wrist about the table normal onto the top-down grasp. From the start pose (q7 = pi/4) the
# shortest arc onto a camera-up grasp can run joint 7 into its upper limit while the other way around stays inside
# it, so both ways are planned. The other way is split into legs of at most WRIST_LEG_RAD: the OSC and path_margin
# both follow the shortest arc between consecutive rotations, which then always turns the planned way.
WRIST_LEG_RAD = np.radians(75.0)
# Near a half turn the shortest arc's sense is set by numerical noise (a regrasp from the other side is exactly one
# half turn), so a shortest arc this close to pi is also given explicit legs.
WRIST_HALF_TURN_BAND_RAD = np.radians(30.0)
# Joint-space plan cost: weighted joint travel (proximal joints swing the whole arm, joint 7 only spins the hand),
# penalties near the wrist singularity (|a5 . a7| -> 1) and the joint limits, and flip duration.
JOINT_TRAVEL_WEIGHTS = np.array([1.0, 1.0, 0.8, 0.8, 0.5, 0.4, 0.15])
WRIST_ALIGN_SOFT = 0.8
WRIST_ALIGN_WEIGHT = 2.0
MARGIN_SOFT_RAD = 0.3
MARGIN_WEIGHT = 1.0


def _smooth(x):
    """Quintic smoothstep on [0, 1]: zero velocity and acceleration at both ends, maximum slope 1.875."""
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _frame(closing, approach):
    """Grip-site rotation with x along the closing axis and z along the approach."""
    approach = _unit(approach)
    closing = _unit(closing - approach * np.dot(closing, approach))
    return np.column_stack((closing, np.cross(approach, closing), approach))


def _rotation(axis, angle):
    """Rodrigues rotation matrix about a unit axis."""
    x, y, z = _unit(axis)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * skew @ skew


def _rotvec(rotation):
    """World-frame rotation vector (axis * angle, angle in [0, pi]) of a rotation matrix.

    robosuite's ``orientation_error`` is only sin(angle) * axis, which saturates at 90 degrees.
    """
    angle = float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if angle > np.pi - 1e-4:
        axis = _unit(np.sqrt(np.clip((np.diag(rotation) + 1.0) / 2.0, 0.0, None)))
        # Recover the relative signs from the symmetric part.
        pivot = int(np.argmax(np.abs(axis)))
        axis = _unit(rotation[:, pivot] + np.eye(3)[pivot])
        return axis * angle
    return (
        angle
        / (2.0 * np.sin(angle))
        * np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    )


def _turn_angle(start, end):
    return float(np.linalg.norm(_rotvec(end @ start.T)))


def _slerp(start, end, fraction):
    """Rotation matrix a fraction of the way from start to end along the shortest arc."""
    delta = _rotvec(end @ start.T)
    angle = np.linalg.norm(delta)
    if angle < 1e-9:
        return end.copy()
    return _rotation(delta / angle, fraction * angle) @ start


def _twist(rotation, axis):
    """Signed angle in (-pi, pi] of a world-frame rotation about a unit axis (the twist of its swing-twist split)."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(rotation, dtype=float).ravel())
    angle = 2.0 * np.arctan2(float(np.dot(quat[1:], axis)), quat[0])
    return float(np.pi - (np.pi - angle) % (2.0 * np.pi))


def _wrist_turns(current, target, axis):
    """Both ways of turning the wrist from ``current`` onto ``target``: (turned angle, intermediate legs) pairs.

    The shortest arc needs no legs unless it is close to a half turn. The other way turns the opposite sense about
    ``axis`` (2 pi minus the twist). Legs carry the small remaining swing along with the turn about ``axis``.
    """
    twist = _twist(target @ current.T, axis)
    swing = _rotation(axis, -twist) @ target  # the target without its twist: a pure swing away from current
    turns = []
    for angle in (twist, twist - 2.0 * np.pi * np.sign(twist)):
        if angle == twist and abs(twist) <= np.pi - WRIST_HALF_TURN_BAND_RAD:
            turns.append((_turn_angle(current, target), []))
            continue
        if abs(angle) < 1e-6 or abs(angle) > 2.0 * np.pi - 1e-6:
            continue
        count = int(np.ceil(abs(angle) / WRIST_LEG_RAD))
        legs = [_rotation(axis, angle * k / count) @ _slerp(current, swing, k / count) for k in range(1, count)]
        chain = [current, *legs, target]
        turns.append((sum(_turn_angle(a, b) for a, b in zip(chain, chain[1:])), legs))
    return turns


def geom_pairs_clear(model, data, pairs, clearance):
    """Check compiled geometry pairs, using bounding spheres before exact distances."""
    return all(
        np.linalg.norm(data.geom_xpos[first] - data.geom_xpos[second])
        > model.geom_rbound[first] + model.geom_rbound[second] + clearance
        or mujoco.mj_geomDistance(model, data, first, second, clearance, None) >= clearance
        for first, second in pairs
    )


class _ArmKinematics:
    """Damped least-squares inverse kinematics of the grip site on scratch MuJoCo data."""

    def __init__(self, env):
        robot = env.robots[0]
        self.model = env.sim.model._model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = env.sim.data._data.qpos
        self.site = robot.eef_site_id["right"]
        self.qpos = np.array(robot._ref_joint_pos_indexes)
        self.dofs = np.array(robot._ref_joint_vel_indexes)
        joints = [self.model.joint(name).id for name in robot.robot_model.joints]
        self.joint_ids = joints
        self.lower, self.upper = self.model.jnt_range[joints].T
        self.rest = env.sim.data._data.qpos[self.qpos].copy()
        data = env.sim.data._data
        self.start = (data.site_xpos[self.site].copy(), data.site_xmat[self.site].reshape(3, 3).copy())

    def solve(self, position, rotation, start=None, iterations=150):
        """Return (joints, converged) for one site pose, warm-started from ``start``."""
        q = (self.rest if start is None else start).copy()
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iterations):
            self.data.qpos[self.qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            error = np.r_[
                position - self.data.site_xpos[self.site],
                orientation_error(rotation, self.data.site_xmat[self.site].reshape(3, 3)),
            ]
            if np.linalg.norm(error[:3]) < 3e-4 and np.linalg.norm(error[3:]) < 3e-3:
                return q, True
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jacobian = np.r_[jacp[:, self.dofs], jacr[:, self.dofs]]
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), error)
            # The OSC nullspace pulls toward the start joints as well.
            step += (np.eye(7) - np.linalg.pinv(jacobian) @ jacobian) @ (0.05 * (self.rest - q))
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.lower + 1e-3, self.upper - 1e-3)
        return q, False

    def _path_solutions(self, poses, q=None, start=None, *, include_start=False):
        """Yield continuation IK solutions, or None on a convergence/branch failure.

        Consumers inspect the same scratch data after each solution. Collision
        checks can include each segment's start without changing the usual path
        sampling convention used by planning and joint-travel scoring.
        """
        q = (self.rest if q is None else q).copy()
        position, rotation = self.start if start is None else start
        for target_position, target_rotation in poses:
            distance = np.linalg.norm(target_position - position)
            angle = _turn_angle(rotation, target_rotation)
            count = max(1, int(np.ceil(max(distance / 0.03, angle / 0.15))))
            fractions = (
                np.linspace(0.0, 1.0, count + 1) if include_start else (index / count for index in range(1, count + 1))
            )
            for fraction in fractions:
                solution, converged = self.solve(
                    position + fraction * (target_position - position), _slerp(rotation, target_rotation, fraction), q
                )
                if not converged or np.max(np.abs(solution - q)) > BRANCH_JUMP_RAD:
                    yield None
                    return
                q = solution
                yield q
            position, rotation = target_position, target_rotation

    def path_margin(self, poses, *, check=None, include_start=False, minimum_margin=-np.inf):
        """Smallest joint margin, or -inf when continuation or a supplied scratch-data check fails."""
        q, margin = self.rest.copy(), np.inf
        self.end_joints = None
        for solution in self._path_solutions(poses, include_start=include_start):
            if solution is None:
                return -np.inf
            q = solution
            margin = min(margin, float(np.min(np.minimum(q - self.lower, self.upper - q))))
            if margin < minimum_margin or (check is not None and not check(self.data)):
                return -np.inf
        self.end_joints = q
        return margin

    def track(self, poses, q=None, start=None):
        """Return joint margin, per-joint travel, wrist alignment and final joints for one path."""
        q = (self.rest if q is None else q).copy()
        margin, travel, align = np.inf, np.zeros(len(q)), 0.0
        for solution in self._path_solutions(poses, q, start):
            if solution is None:
                return -np.inf, travel, 1.0, None
            travel += np.abs(solution - q)
            q = solution
            margin = min(margin, float(np.min(np.minimum(q - self.lower, self.upper - q))))
            axes = self.data.xaxis[[self.joint_ids[4], self.joint_ids[6]]]
            align = max(align, abs(float(np.dot(axes[0], axes[1]))))
        return margin, travel, align, q


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
