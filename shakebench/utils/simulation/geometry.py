"""Current world-fixed assemblies and their scene configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from robosuite.utils.numba import jit_decorator

from shakebench import models

#: Packaged assemblies: profile id -> (asset filename, schema version, worktable mount).
GEOMETRY_PROFILES = {
    "world_fixed_rigid_table_v1": ("geometry.json", 3, "rigid"),
}
#: Next-version core scene: the worktable is bolted to the driven platen.
DEFAULT_GEOMETRY_PROFILE = "world_fixed_rigid_table_v1"


def _profile_spec(profile):
    try:
        return GEOMETRY_PROFILES[profile]
    except (KeyError, TypeError):
        raise ValueError("geometry_profile must be one of " + ", ".join(GEOMETRY_PROFILES)) from None


def worktable_mount(profile=DEFAULT_GEOMETRY_PROFILE):
    """Return the packaged rigid worktable mount."""

    return _profile_spec(profile)[2]


def load_geometry_profile(profile=DEFAULT_GEOMETRY_PROFILE):
    """Load a packaged world-fixed assembly."""
    filename, schema_version, mount = _profile_spec(profile)
    path = Path(models.assets_root) / filename
    try:
        payload = json.loads(path.read_text(), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid geometry profile JSON: {exc}") from exc
    required = {
        "robot_support_mjcf",
        "schema_id",
        "schema_version",
        "profile_id",
        "geometry_variant",
        "mount_type",
        "initial_joint_qpos_rad",
        "initial_eef_pos_robot_base_m",
        "robot_base_pos_m",
        "table_top_pos_m",
        "scene_config",
        "physics_effect",
        "retained_table_dimensions_m",
        "mass_inertia_policy",
        "reference",
    }
    if schema_version >= 3:
        required.add("worktable_mount")
    if set(payload) != required:
        raise ValueError("world-fixed geometry fields mismatch")
    if payload["schema_id"] != "shakebench.geometry" or payload["schema_version"] != schema_version:
        raise ValueError("invalid geometry profile schema")
    if payload.get("worktable_mount", mount) != mount:
        raise ValueError("geometry profile worktable_mount does not match its registered assembly")
    for key in ("robot_base_pos_m", "table_top_pos_m"):
        vector = np.asarray(payload[key], dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"invalid geometry profile {key}")
    initial_qpos = np.asarray(payload.get("initial_joint_qpos_rad"), dtype=float)
    if initial_qpos.shape != (7,) or not np.all(np.isfinite(initial_qpos)):
        raise ValueError("world-fixed geometry requires seven finite initial_joint_qpos_rad values")
    initial_eef = np.asarray(payload.get("initial_eef_pos_robot_base_m"), dtype=float)
    if initial_eef.shape != (3,) or not np.all(np.isfinite(initial_eef)):
        raise ValueError("world-fixed geometry requires finite initial_eef_pos_robot_base_m")
    if payload["mount_type"] != "NullMount":
        raise ValueError("world-fixed assembly must declare NullMount")
    if Path(payload["scene_config"]).name != payload["scene_config"]:
        raise ValueError("geometry scene_config must be a packaged filename")
    support_path = Path(payload["robot_support_mjcf"])
    if support_path.is_absolute() or ".." in support_path.parts or support_path.suffix != ".xml":
        raise ValueError("robot_support_mjcf must be a package-relative XML asset")
    if not (Path(models.assets_root) / support_path).is_file():
        raise ValueError("robot support MJCF is missing")
    if payload["profile_id"] != profile:
        raise ValueError("geometry profile identity mismatch")
    return payload


def _reject_duplicate_keys(pairs):
    payload = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"duplicate geometry key: {key}")
        payload[key] = value
    return payload


def geometry_scene_path(profile):
    """Resolve the assembly's visual authority without opening reference backups."""
    geometry = load_geometry_profile(profile)
    return Path(models.assets_root) / geometry["scene_config"]


@jit_decorator
def _area(polygon):
    total = 0.0
    for i in range(len(polygon)):
        a, b = polygon[i - 1], polygon[i]
        total += a[0] * b[1] - a[1] * b[0]
    return abs(total) * 0.5


@jit_decorator
def _clip(polygon, axis, boundary, keep_greater):
    output = np.empty((len(polygon) + 2, 2))
    count = 0
    if len(polygon):
        previous = polygon[-1]
        previous_side = previous[axis] - boundary
        for current in polygon:
            side = current[axis] - boundary
            inside = side >= 0 if keep_greater else side <= 0
            previous_inside = previous_side >= 0 if keep_greater else previous_side <= 0
            if inside != previous_inside:
                output[count] = previous + (current - previous) * previous_side / (previous_side - side)
                count += 1
            if inside:
                output[count] = current
                count += 1
            previous, previous_side = current, side
    return output[:count]


@jit_decorator
def _rectangle_intersection(polygon, center, half):
    result = polygon
    for axis in range(2):
        result = _clip(result, axis, center[axis] - half[axis], True)
        result = _clip(result, axis, center[axis] + half[axis], False)
    return _area(result)


@jit_decorator
def _circle_intersection(polygon, radius):
    """Integrate straight chords inside the circle and circular sectors outside it."""
    total = 0.0
    for i in range(len(polygon)):
        a, b = polygon[i - 1], polygon[i]
        delta = b - a
        length2 = np.dot(delta, delta)
        if length2 < 1e-30:
            continue
        times = [0.0, 1.0]
        middle = -np.dot(a, delta) / length2
        closest = a + middle * delta
        height2 = radius**2 - np.dot(closest, closest)
        if height2 > 0:
            step = np.sqrt(height2 / length2)
            for cut in (middle - step, middle + step):
                if 0 < cut < 1:
                    times.append(cut)
        times.sort()
        for j in range(1, len(times)):
            start, end = a + times[j - 1] * delta, a + times[j] * delta
            midpoint = (start + end) * 0.5
            cross = start[0] * end[1] - start[1] * end[0]
            if np.dot(midpoint, midpoint) <= radius**2:
                total += cross * 0.5
            else:
                total += radius**2 * np.arctan2(cross, np.dot(start, end)) * 0.5
    return abs(total)


@jit_decorator
def _convex_hull(projected):
    points = [(point[0], point[1]) for point in projected]
    points.sort()
    n = len(points)
    hull = np.empty((2 * n, 2))
    count = 0
    lower = 0
    for i in range(2 * n):
        point = points[i] if i < n else points[2 * n - 1 - i]
        limit = 0 if i < n else lower
        while count >= limit + 2:
            a, b = hull[count - 2], hull[count - 1]
            cross = (b[0] - a[0]) * (point[1] - b[1]) - (b[1] - a[1]) * (point[0] - b[0])
            if cross > 1e-15:
                break
            count -= 1
        hull[count, 0], hull[count, 1] = point
        count += 1
        if i == n - 1:
            lower = count - 1
    return hull[: count - 1]


@jit_decorator
def _box_projection(size, rotation):
    points = np.empty((8, 2))
    i = 0
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                point = rotation @ (np.array([x, y, z]) * size)
                points[i] = point[:2]
                i += 1
    return _convex_hull(points)


@jit_decorator
def mesh_projected_area_fraction(vertices, position, rotation, safe_center, safe_half):
    """Project the collision envelope, preserving its irregular silhouette under rotation."""
    polygon = _convex_hull((vertices @ rotation.T)[:, :2])
    return min(1.0, max(0.0, _rectangle_intersection(polygon, safe_center - position[:2], safe_half) / _area(polygon)))


@jit_decorator
def projected_area_fraction(kind, size, position, rotation, safe_center, safe_half):
    """Return covered / total projected area; kind is box=0, cylinder=1, sphere=2.

    A cylinder projects to an ellipse swept along its axis: a rectangle and two
    half-ellipses. Transforming the caps to unit circles keeps clipping analytic.
    """
    center = safe_center - position[:2]
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    safe = corners * safe_half + center
    if kind == 0:
        polygon = _box_projection(size, rotation)
        covered = _rectangle_intersection(polygon, center, safe_half)
        total = _area(polygon)
    elif kind == 2:
        covered = _circle_intersection(safe, size[0])
        total = np.pi * size[0] ** 2
    else:
        radius, half_length = size[0], size[1]
        axis = rotation[:2, 2]
        horizontal = np.linalg.norm(axis)
        if horizontal < 1e-12:
            covered = _circle_intersection(safe, radius)
            total = np.pi * radius**2
        else:
            u = axis / horizontal
            basis = np.array([[u[0], -u[1]], [u[1], u[0]]])
            safe = safe @ basis
            length = half_length * horizontal
            minor = radius * min(1.0, abs(rotation[2, 2]))
            covered = _rectangle_intersection(safe, np.zeros(2), np.array([length, radius]))
            if minor > 1e-12:
                for sign in (-1.0, 1.0):
                    cap = _clip(safe, 0, sign * length, sign > 0)
                    cap = (cap - np.array([sign * length, 0.0])) / np.array([minor, radius])
                    covered += _circle_intersection(cap, 1.0) * minor * radius
            total = 4 * length * radius + np.pi * minor * radius
    return min(1.0, max(0.0, covered / total))


DEPARTURE_EPSILON_M = 1.0e-4


@dataclass(frozen=True)
class _GeomPart:
    body_id: int
    geom_position: np.ndarray
    geom_rotation: np.ndarray
    geom_type: int
    geom_size: np.ndarray
    mesh_vertices: np.ndarray | None


def _rotation_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
    output = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(output, np.asarray(quaternion, dtype=np.float64))
    return output.reshape(3, 3)


def _primitive_support(part: _GeomPart, direction_geom: np.ndarray) -> np.ndarray:
    """Exact support point in geom-local coordinates for supported MuJoCo shapes."""
    direction = np.asarray(direction_geom, dtype=np.float64)
    kind, size = part.geom_type, part.geom_size
    if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
        if part.mesh_vertices is None or not len(part.mesh_vertices):
            raise ValueError("collision mesh has no compiled support vertices")
        return part.mesh_vertices[int(np.argmax(part.mesh_vertices @ direction))]
    if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        return np.where(direction >= 0, size, -size)
    if kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        point = np.zeros(3, dtype=np.float64)
        radial = float(np.linalg.norm(direction[:2]))
        if radial:
            point[:2] = size[0] * direction[:2] / radial
        point[2] = size[1] if direction[2] >= 0 else -size[1]
        return point
    if kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE)):
        norm = float(np.linalg.norm(direction))
        point = size[0] * direction / norm if norm else np.zeros(3, dtype=np.float64)
        if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            point[2] += size[1] if direction[2] >= 0 else -size[1]
        return point
    if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        norm = float(np.linalg.norm(size * direction))
        return size * size * direction / norm if norm else np.zeros(3, dtype=np.float64)
    raise ValueError(f"unsupported finite collision geom type {kind}")


class CollisionAssemblySupport:
    """Support of the exact convex envelope of collision geoms across moving bodies."""

    def __init__(self, model: Any, geom_ids: set[int] | list[int] | tuple[int, ...]):
        self.parts: list[_GeomPart] = []
        self.witnesses: list[np.ndarray] = []
        for geom_id in sorted(set(int(value) for value in geom_ids)):
            kind = int(model.geom_type[geom_id])
            geom_position = np.asarray(model.geom_pos[geom_id], dtype=np.float64).copy()
            geom_rotation = _rotation_from_quaternion(model.geom_quat[geom_id])
            geom_size = np.asarray(model.geom_size[geom_id], dtype=np.float64).copy()
            vertices = None
            if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(model.geom_dataid[geom_id])
                begin, count = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
                vertices = np.asarray(model.mesh_vert[begin : begin + count], dtype=np.float64).copy()
                if not len(vertices):
                    raise ValueError("empty compiled collision mesh")
                witness = geom_position + geom_rotation @ vertices.mean(axis=0)
            elif kind in {
                int(mujoco.mjtGeom.mjGEOM_BOX),
                int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                int(mujoco.mjtGeom.mjGEOM_SPHERE),
                int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
            }:
                witness = geom_position.copy()
            else:
                raise ValueError(f"unsupported finite collision geom type {kind}")
            body_id = int(model.geom_bodyid[geom_id])
            arrays = (geom_position, geom_rotation, geom_size, witness)
            if not all(np.isfinite(array).all() for array in arrays):
                raise ValueError("nonfinite compiled collision geometry")
            self.parts.append(_GeomPart(body_id, geom_position, geom_rotation, kind, geom_size, vertices))
            self.witnesses.append(witness)
        if not self.parts:
            raise ValueError("at least one target collision geom is required")

    def _witness_table_points(
        self, xpos: np.ndarray, xmat: np.ndarray, table_body: int, table_geom_position: np.ndarray
    ) -> np.ndarray:
        table_rotation = np.asarray(xmat[table_body], dtype=np.float64).reshape(3, 3)
        table_position = np.asarray(xpos[table_body], dtype=np.float64)
        result = []
        for part, witness in zip(self.parts, self.witnesses):
            body_rotation = np.asarray(xmat[part.body_id], dtype=np.float64).reshape(3, 3)
            body_position = np.asarray(xpos[part.body_id], dtype=np.float64)
            world_point = body_position + body_rotation @ witness
            result.append(table_rotation.T @ (world_point - table_position) - table_geom_position)
        return np.asarray(result)

    def support_table(
        self,
        direction_table: np.ndarray,
        xpos: np.ndarray,
        xmat: np.ndarray,
        table_body: int,
        table_geom_position: np.ndarray,
    ) -> np.ndarray:
        direction_table = np.asarray(direction_table, dtype=np.float64)
        if direction_table.shape != (3,) or not np.isfinite(direction_table).all():
            raise ValueError("support direction must be a finite three-vector")
        table_rotation = np.asarray(xmat[table_body], dtype=np.float64).reshape(3, 3)
        table_position = np.asarray(xpos[table_body], dtype=np.float64)
        direction_world = table_rotation @ direction_table
        candidates = []
        for part in self.parts:
            body_rotation = np.asarray(xmat[part.body_id], dtype=np.float64).reshape(3, 3)
            body_position = np.asarray(xpos[part.body_id], dtype=np.float64)
            direction_geom = part.geom_rotation.T @ (body_rotation.T @ direction_world)
            point_geom = _primitive_support(part, direction_geom)
            point_body = part.geom_position + part.geom_rotation @ point_geom
            point_world = body_position + body_rotation @ point_body
            candidates.append(table_rotation.T @ (point_world - table_position) - table_geom_position)
        points = np.asarray(candidates)
        return points[int(np.argmax(points @ direction_table))]


def _closest_simplex(points: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    if len(points) == 1:
        return points[0], points
    if len(points) == 3:
        a, b, c = points
        matrix = np.column_stack((b - a, c - a))
        if abs(float(np.linalg.det(matrix))) > 1e-25:
            uv = np.linalg.solve(matrix, -a)
            if uv.min() >= 0 and uv.sum() <= 1:
                return np.zeros(2), points
    best = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            a, b = points[i], points[j]
            ab = b - a
            length = float(ab @ ab)
            t = float(np.clip(-(a @ ab) / length, 0, 1)) if length else 0.0
            point = a + t * ab
            active = [a] if t == 0 else [b] if t == 1 else [a, b]
            if best is None or point @ point < best[0]:
                best = (point @ point, point, active)
    return best[1], best[2]


def assembly_departure_reason(
    assembly: CollisionAssemblySupport,
    xpos: np.ndarray,
    xmat: np.ndarray,
    table_body: int,
    table_geom_position: np.ndarray,
    table_half_size: np.ndarray,
    epsilon: float = DEPARTURE_EPSILON_M,
) -> str | None:
    """Return only a certified support-envelope departure; ambiguity keeps recording."""
    half = np.asarray(table_half_size, dtype=np.float64)
    witness_points = assembly._witness_table_points(xpos, xmat, table_body, table_geom_position)
    if not all(np.isfinite(value).all() for value in (half, witness_points)):
        raise ValueError("nonfinite live support transform")
    witness = np.mean(witness_points, axis=0)
    # The witness belongs to the convex support envelope. If it lies over the
    # tabletop at/above its top, that envelope still intersects the table.
    if np.all(np.abs(witness[:2]) <= half[:2]) and witness[2] >= half[2] - epsilon:
        return None

    support = lambda direction: assembly.support_table(direction, xpos, xmat, table_body, table_geom_position)
    lower = np.asarray([support(-axis)[index] for index, axis in enumerate(np.eye(3))])
    upper = np.asarray([support(axis)[index] for index, axis in enumerate(np.eye(3))])
    if (
        upper[0] < -half[0] - epsilon
        or lower[0] > half[0] + epsilon
        or upper[1] < -half[1] - epsilon
        or lower[1] > half[1] + epsilon
    ):
        return "outside_table_support"
    if upper[2] < half[2] - epsilon:
        return "below_table_top"

    def minkowski(direction: np.ndarray) -> np.ndarray:
        return support(np.r_[direction, 0.0])[:2] + np.where(direction >= 0, half[:2], -half[:2])

    vector = witness[:2].copy()
    if np.linalg.norm(vector) == 0:
        vector = np.array([1.0, 0.0])
    simplex = [minkowski(-vector)]
    vector = simplex[0]
    for _ in range(128):
        distance = float(np.linalg.norm(vector))
        if distance <= epsilon:
            return None
        direction = vector / distance
        point = minkowski(-direction)
        certified_gap = float(point @ direction)
        if certified_gap > epsilon:
            return "outside_table_support"
        if distance - certified_gap <= 1e-12:
            return None
        simplex.append(point)
        vector, simplex = _closest_simplex(simplex)
    raise RuntimeError("support-envelope departure test did not converge")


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
            self.parts.append(_GeomPart(body_id, position, rotation, kind, size, vertices))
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
        candidates = [
            part.geom_position + _primitive_support(part, direction @ part.geom_rotation) @ part.geom_rotation.T
            for part in self.parts
        ]
        points = np.asarray(candidates)
        return points[np.argmax(points @ direction)]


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
