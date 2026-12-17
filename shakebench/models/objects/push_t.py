"""Two-box wooden T, expanded decal, and projected geometry, in metres."""

# Imports
from itertools import product

import numpy as np
from robosuite.utils.numba import jit_decorator

from shakebench.models.objects.mjcf import FixedMJCFObject

# Model parameters
HALF_HEIGHT_M = 0.01

# Non-overlapping crossbar and stem: 150 x 150 x 20 mm, 30 mm stroke.
RECTANGLES = (((0.0, 0.06), (0.075, 0.015)), ((0.0, -0.015), (0.015, 0.06)))
DECAL_MARGIN_M = 0.008
CONTOUR_SAMPLE_SPACING_M = 0.002
DECAL_RECTANGLES = tuple((center, tuple(np.asarray(size) + DECAL_MARGIN_M)) for center, size in RECTANGLES)
TARGET_AREA_M2 = sum(4 * np.prod(size) for _, size in RECTANGLES)
CORNERS = np.array(list(product((-1, 1), repeat=3)))
BOX_CENTERS, BOX_SIZES = (np.array(values) for values in zip(*RECTANGLES))
DECAL_CENTERS, DECAL_SIZES = (np.array(values) for values in zip(*DECAL_RECTANGLES))

# Counterclockwise outline in the T body's xy frame.
OUTLINE = np.array(
    [
        [-0.015, -0.075],
        [0.015, -0.075],
        [0.015, 0.045],
        [0.075, 0.045],
        [0.075, 0.075],
        [-0.075, 0.075],
        [-0.075, 0.045],
        [-0.015, 0.045],
    ]
)

TARGET_POLYGONS = tuple(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size + center for center, size in RECTANGLES)


# Public API
def make_tee():
    """Load the free wooden T with its original collision and placement metadata."""
    return FixedMJCFObject("push_t/model.xml", name="push_t_block")


@jit_decorator
def _side(ax, ay, bx, by, x, y):
    return (bx - ax) * (y - ay) - (by - ay) * (x - ax)


@jit_decorator
def _project_box(position, rotation, center, size):
    points = np.empty((8, 3))
    order = np.arange(8)
    lowest = np.inf
    for i, corner in enumerate(CORNERS):
        x, y, z = corner[0] * size[0] + center[0], corner[1] * size[1] + center[1], corner[2] * HALF_HEIGHT_M
        for axis in range(3):
            points[i, axis] = position[axis] + rotation[axis, 0] * x + rotation[axis, 1] * y + rotation[axis, 2] * z
        lowest = min(lowest, points[i, 2])
        j = i
        while j:
            a, b = order[j - 1], order[j]
            if points[a, 0] < points[b, 0] or (points[a, 0] == points[b, 0] and points[a, 1] <= points[b, 1]):
                break
            order[j - 1], order[j] = b, a
            j -= 1

    # Two monotone chains produce a counterclockwise hull of the projected corners.
    hull = np.empty((16, 2))
    count = 0
    for i in order:
        x, y = points[i, :2]
        while (
            count >= 2
            and _side(hull[count - 2, 0], hull[count - 2, 1], hull[count - 1, 0], hull[count - 1, 1], x, y) <= 0.0
        ):
            count -= 1
        hull[count] = (x, y)
        count += 1
    lower = count
    for i in order[-2::-1]:
        x, y = points[i, :2]
        while (
            count > lower
            and _side(hull[count - 2, 0], hull[count - 2, 1], hull[count - 1, 0], hull[count - 1, 1], x, y) <= 0.0
        ):
            count -= 1
        hull[count] = (x, y)
        count += 1
    return hull[: count - 1].copy(), lowest


@jit_decorator
def projected_geometry(position, rotation):
    """Project all 16 box vertices into the target frame; retain the lowest z."""
    a, za = _project_box(position, rotation, BOX_CENTERS[0], BOX_SIZES[0])
    b, zb = _project_box(position, rotation, BOX_CENTERS[1], BOX_SIZES[1])
    return (a, b), min(za, zb)


@jit_decorator
def inside_decal(polygons):
    """Check the projected block perimeter against the two expanded decal boxes."""
    for polygon in polygons:
        for i, start in enumerate(polygon):
            dx, dy = polygon[(i + 1) % len(polygon)] - start
            count = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / CONTOUR_SAMPLE_SPACING_M)))
            for j in range(count + 1):
                x, y = start[0] + (j / count) * dx, start[1] + (j / count) * dy
                inside = False
                for k in range(2):
                    if (
                        abs(x - DECAL_CENTERS[k, 0]) <= DECAL_SIZES[k, 0] + 1e-12
                        and abs(y - DECAL_CENTERS[k, 1]) <= DECAL_SIZES[k, 1] + 1e-12
                    ):
                        inside = True
                        break
                if not inside:
                    return False
    return True


@jit_decorator
def intersection(subject, clip):
    """Sutherland–Hodgman intersection of two counterclockwise convex polygons."""
    capacity = len(subject) + len(clip)
    source, output = np.empty((capacity, 2)), np.empty((capacity, 2))
    source[: len(subject)] = subject
    count = len(subject)
    for i, a in enumerate(clip):
        if count == 0:
            break
        b = clip[(i + 1) % len(clip)]
        ax, ay = a
        bx, by = b
        px, py = source[count - 1]
        prior_side = _side(ax, ay, bx, by, px, py)
        written = 0
        for x, y in source[:count]:
            side = _side(ax, ay, bx, by, x, y)
            if (side >= 0) != (prior_side >= 0) and side != 0 and prior_side != 0:
                scale = prior_side / (prior_side - side)
                output[written] = (px + (x - px) * scale, py + (y - py) * scale)
                written += 1
            if side >= 0:
                output[written] = (x, y)
                written += 1
            px, py, prior_side = x, y, side
        source, output = output, source
        count = written
    return source[:count].copy()


@jit_decorator
def area(polygon):
    signed = 0.0
    for i, (x, y) in enumerate(polygon):
        nx, ny = polygon[(i + 1) % len(polygon)]
        signed += x * ny - y * nx
    return abs(signed) / 2


@jit_decorator
def coverage(polygons):
    """Intersection of projected solid T and target, divided by target area."""
    a, b = polygons
    shared = intersection(a, b)
    covered = 0.0
    for target in TARGET_POLYGONS:
        covered += area(intersection(a, target)) + area(intersection(b, target)) - area(intersection(shared, target))
    return min(1.0, max(0.0, covered / TARGET_AREA_M2))
