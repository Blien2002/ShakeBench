"""Visual meshes, texture atlases and collision shapes for the stack_blocks task family.

Three free 50 mm rounded blocks stack from bottom to top as blue, green and yellow.

Visual meshes are unions of closed shells drawn in group 1 without contacts or mass. Each part uses a
checked-in 1024 px wood atlas at 5 px/mm, referenced by the fixed MJCF assets.
``collision_shapes`` returns the matching convex decomposition.
"""

# Imports
import xml.etree.ElementTree as ET

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models.objects.mjcf import load_task_mjcf

# Model parameters
PARTS = ("blue", "green", "yellow")
BLOCK_HALF_M = 0.025
BEVEL_RADIUS_M = 0.002
BEVEL_SEGMENTS = 4
FACE_SUBDIVISIONS = 12
MIN_CELL_M = 0.001
JOINT_GEOMETRY_VERSION = 1
JOINT_SPECS = {"plain": {"type": "none"}}
ACTIVE_JOINTS = ("plain",)
ATLAS_PX = 1024
PX_PER_M = 5000.0
PAD_PX = 8
FINISH = {"specular": "0.28", "shininess": "0.42", "emission": "0.10"}
H, R = BLOCK_HALF_M, BEVEL_RADIUS_M
ALL_SIDES = frozenset((axis, sign) for axis in range(3) for sign in (-1, 1))
FACE_RECTS = {(0, 1): "px", (0, -1): "nx", (1, 1): "py", (1, -1): "ny", (2, 1): "pz", (2, -1): "nz"}
SIDES = ((0, 1, "px"), (0, -1, "nx"), (1, 1, "py"), (1, -1, "ny"))


# Internal helpers
def _size(s_range, t_range):
    width = int(round((s_range[1] - s_range[0]) * PX_PER_M)) + 2 * PAD_PX
    height = int(round((t_range[1] - t_range[0]) * PX_PER_M)) + 2 * PAD_PX
    return width, height


def _rect(origin, normal_axis, sign, s_axis, t_axis, s_range, t_range, plane, kind):
    """Axis-aligned rect, sampled on the plane where the normal axis equals ``plane``."""
    return {
        "origin": origin,
        "size": _size(s_range, t_range),
        "normal_axis": normal_axis,
        "sign": sign,
        "s_axis": s_axis,
        "t_axis": t_axis,
        "s_range": s_range,
        "t_range": t_range,
        "plane": plane,
        "kind": kind,
    }


def _layouts():
    full, face = (-H, H), int(round(2 * H * PX_PER_M)) + 2 * PAD_PX
    faces = {
        "px": _rect((0, 0), 0, 1, 1, 2, full, full, H, "side"),
        "nx": _rect((face, 0), 0, -1, 1, 2, full, full, -H, "side"),
        "py": _rect((2 * face, 0), 1, 1, 0, 2, full, full, H, "side"),
        "ny": _rect((0, face), 1, -1, 0, 2, full, full, -H, "side"),
        "pz": _rect((face, face), 2, 1, 0, 1, full, full, H, "end"),
        "nz": _rect((2 * face, face), 2, -1, 0, 1, full, full, -H, "end"),
    }

    return {part: dict(faces) for part in PARTS}


def _check_layout(rects):
    boxes = [(*r["origin"], r["origin"][0] + r["size"][0], r["origin"][1] + r["size"][1]) for r in rects.values()]
    for i, a in enumerate(boxes):
        if min(a[:2]) < 0 or max(a[2:]) > ATLAS_PX:
            raise ValueError("atlas rect outside the texture")
        for b in boxes[i + 1 :]:
            if not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]):
                raise ValueError("atlas rects overlap")


# Public API
def joint_geometry(spec):
    """Validate a plain joint specification; plain blocks have no joint geometry."""
    if spec != "plain" and spec != JOINT_SPECS["plain"]:
        raise ValueError("only plain block geometry is supported")
    return None


def rect_coordinates(rect, points):
    """(s, t) in metres of part-frame points on a rect, for one point (3,) or many (N, 3)."""
    points = np.asarray(points, float)
    return points[..., rect["s_axis"]], points[..., rect["t_axis"]]


def atlas_uv(part, rect_name, point):
    """Atlas texcoord of a part-frame point projected onto a rect, with v measured from the image top."""
    rect = PART_RECTS[part][rect_name]
    s, t = rect_coordinates(rect, point)
    col = rect["origin"][0] + PAD_PX + (s - rect["s_range"][0]) * PX_PER_M
    row = rect["origin"][1] + PAD_PX + (rect["t_range"][1] - t) * PX_PER_M
    return np.array([col / ATLAS_PX, row / ATLAS_PX])


def rect_points(part, rect_name):
    """Part-frame 3D points at every atlas pixel of a rect, for texture baking. Returns (rows, cols, 3)."""
    rect = PART_RECTS[part][rect_name]
    width, height = rect["size"]
    s = rect["s_range"][0] + (np.arange(width) + 0.5 - PAD_PX) / PX_PER_M
    t = rect["t_range"][1] - (np.arange(height) + 0.5 - PAD_PX) / PX_PER_M
    ss, tt = np.meshgrid(s, t)
    points = np.zeros((height, width, 3))
    points[..., rect["normal_axis"]] = rect["plane"]
    points[..., rect["s_axis"]] = ss
    points[..., rect["t_axis"]] = tt
    return points


def add_stack_assets(asset, spec):
    """Load the fixed plain-block meshes and three wood atlases."""
    joint_geometry(spec)
    asset.extend(load_task_mjcf("stack_blocks/assets.xml").asset)
    return {part: f"stack_{part}_mesh" for part in PARTS}


def visual_geom(parent, name, mesh, material, pos):
    """Place a block's authored render geom without constructing a new shape."""
    part = material.removeprefix("stack_wood_")
    source = load_task_mjcf(f"stack_blocks/{part}.xml")
    geom = source.worldbody.find("./body/geom[@group='1']")
    geom.attrib.update(name=name, mesh=mesh, material=material, pos=array_to_string(pos))
    parent.append(geom)
    return geom


def collision_shapes(part, spec):
    """Return the single box collider of a plain block in its body frame."""
    joint_geometry(spec)
    if part not in PARTS:
        raise ValueError(f"unknown part {part!r}")
    return [{"name": "collision", "type": "box", "size": [H] * 3, "pos": [0.0, 0.0, 0.0]}]


def add_collision_geoms(asset, body, part, spec, prefix, **attributes):
    """Write one part's collision pieces into ``body``, with mesh assets for the convex pieces. Returns geom names."""
    names = []
    for shape in collision_shapes(part, spec):
        name = f"{prefix}{shape['name']}"
        size, pos = array_to_string(shape["size"]), array_to_string(shape["pos"])
        ET.SubElement(body, "geom", name=name, type="box", size=size, pos=pos, **attributes)
        names.append(name)
    return names


# Model initialization
PART_RECTS = _layouts()

for _part_rects in PART_RECTS.values():
    _check_layout(_part_rects)
