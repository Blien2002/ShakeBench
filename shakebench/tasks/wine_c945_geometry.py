"""Exact compiled collision support for passive objects containing primitives.

Boxes use their real corners; curved shapes use analytic support, never an
inscribed mesh or a box surrogate for the final departure decision. The convex
envelope contract is the same as for mesh objects. No model parameter changes.
"""

from itertools import product

import mujoco
import numpy as np


class CollisionSupport:
    def __init__(self, model, body_id, geom_ids):
        self.parts = []
        witnesses = []
        for geom_id in geom_ids:
            if int(model.geom_bodyid[geom_id]) != body_id:
                raise ValueError("collision geometry is not attached to the rigid subject")
            kind = int(model.geom_type[geom_id])
            position = np.asarray(model.geom_pos[geom_id], dtype=np.float64).copy()
            rotation = np.empty(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom_id])
            rotation = rotation.reshape(3, 3)
            size = np.asarray(model.geom_size[geom_id], dtype=np.float64).copy()
            vertices = None
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[geom_id])
                begin, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                vertices = np.array(model.mesh_vert[begin : begin + count], dtype=np.float64)
                if not len(vertices):
                    raise ValueError("empty collision mesh")
                witness = position + vertices.mean(axis=0) @ rotation.T
            elif kind in (
                mujoco.mjtGeom.mjGEOM_BOX,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                mujoco.mjtGeom.mjGEOM_SPHERE,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            ):
                witness = position
            else:
                raise ValueError(f"unsupported finite collision geom type {kind}")
            if not all(np.isfinite(a).all() for a in (position, rotation, size, witness)):
                raise ValueError("nonfinite compiled collision geometry")
            self.parts.append((kind, position, rotation, size, vertices))
            witnesses.append(witness)
        if not self.parts:
            raise ValueError("at least one real collision geom is required")
        # Each component witness is inside its actual convex collision shape.
        self.interior = np.mean(witnesses, axis=0)
        axes = np.eye(3)
        lower = np.array([self.support(-a) @ a for a in axes])
        upper = np.array([self.support(a) @ a for a in axes])
        self.corners = np.asarray(list(product(*zip(lower, upper))), dtype=np.float64)

    def support(self, direction):
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("support direction must be finite")
        candidates = []
        for kind, position, rotation, size, vertices in self.parts:
            d = direction @ rotation
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                p = vertices[np.argmax(vertices @ d)]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                p = np.where(d >= 0, size, -size)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                p = np.zeros(3)
                radial = np.linalg.norm(d[:2])
                if radial:
                    p[:2] = size[0] * d[:2] / radial
                p[2] = size[1] if d[2] >= 0 else -size[1]
            elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE):
                norm = np.linalg.norm(d)
                p = size[0] * d / norm if norm else np.zeros(3)
                if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    p[2] += size[1] if d[2] >= 0 else -size[1]
            else:  # ellipsoid
                norm = np.linalg.norm(size * d)
                p = size * size * d / norm if norm else np.zeros(3)
            candidates.append(position + p @ rotation.T)
        points = np.asarray(candidates)
        return points[np.argmax(points @ direction)]


def _closest_simplex(points):
    """Closest convex-simplex point to origin, retaining its active vertices."""
    if len(points) == 1:
        return points[0], points
    if len(points) == 3:
        a, b, c = points
        matrix = np.column_stack((b - a, c - a))
        if abs(np.linalg.det(matrix)) > 1e-25:
            uv = np.linalg.solve(matrix, -a)
            if uv.min() >= 0 and uv.sum() <= 1:
                return np.zeros(2), points
    best = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            a, b = points[i], points[j]
            ab = b - a
            length = ab @ ab
            t = np.clip(-(a @ ab) / length, 0, 1) if length else 0.0
            p = a + t * ab
            active = [a] if t == 0 else [b] if t == 1 else [a, b]
            if best is None or p @ p < best[0]:
                best = (p @ p, p, active)
    return best[1], best[2]


def analytic_departure_reason(support, rotation, position, half_size, epsilon=0.0001):
    """Prove XY separation with analytic support, or prove below-table height.

    rotation/position map subject-body coordinates to table-geom coordinates.
    GJK chooses axes; every departure is certified by an actual support interval.
    A failure to converge is a hard error, never a fabricated departure/keepalive.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    half = np.asarray(half_size, dtype=np.float64)
    if not all(np.isfinite(a).all() for a in (rotation, position, half)):
        raise ValueError("nonfinite live collision transform")

    def world_support(d):
        return position + rotation @ support.support(rotation.T @ d)

    def minkowski(d):
        p = world_support(np.r_[d, 0.0])[:2]
        return p + np.where(d >= 0, half[:2], -half[:2])

    v = position[:2].copy()
    if np.linalg.norm(v) == 0:
        v = np.array([1.0, 0.0])
    simplex = [minkowski(-v)]
    v = simplex[0]
    for _ in range(128):
        distance = np.linalg.norm(v)
        if distance <= epsilon:
            break  # actual convex-envelope witness within departure tolerance
        direction = v / distance
        p = minkowski(-direction)
        lower = p @ direction
        if lower > epsilon:
            return "outside_table_support"  # certified positive separating gap
        if distance - lower <= 1e-12:
            break  # exact distance is within epsilon (up to numeric tolerance)
        simplex.append(p)
        v, simplex = _closest_simplex(simplex)
    else:
        raise RuntimeError("analytic departure support did not converge")
    if world_support(np.array([0.0, 0.0, 1.0]))[2] < half[2] - epsilon:
        return "below_table_top"
    return None
