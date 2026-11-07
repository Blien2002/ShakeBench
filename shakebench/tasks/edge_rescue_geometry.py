"""Tabletop projection coverage for primitive and native-mesh collision envelopes."""

import numpy as np
from robosuite.utils.numba import jit_decorator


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
