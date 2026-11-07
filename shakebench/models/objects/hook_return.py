"""Open U hook assembled from convex capsules; the mouth contains no collision hull."""

import xml.etree.ElementTree as ET

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models.objects.hook_return_visuals import add_hook_visuals

HOOK_RADIUS_M = 0.032
WIRE_RADIUS_M = 0.007
GRASP_LOCAL_M = np.array([-0.235, -HOOK_RADIUS_M, 0.0])
TOOL_MASS_KG = 0.110
GRIP_HALF_SIZE_M = np.array([0.029, 0.014, 0.012])
# Keep the rear capsule cap inside the sealed grip; no protruding rear shaft.
HANDLE_LENGTH_M = -GRASP_LOCAL_M[0] + GRIP_HALF_SIZE_M[0] - WIRE_RADIUS_M


def tool_segments():
    """Return steel capsule axes and a conservative grip bound; the mouth faces -x."""
    angles = np.linspace(-np.pi / 2, np.pi / 2, 13)
    points = np.column_stack((HOOK_RADIUS_M * np.cos(angles), HOOK_RADIUS_M * np.sin(angles), angles * 0))
    return [
        (np.array([-HANDLE_LENGTH_M, -HOOK_RADIUS_M, 0]), points[0], WIRE_RADIUS_M),
        (GRASP_LOCAL_M - [0.029, 0, 0], GRASP_LOCAL_M + [0.029, 0, 0], float(np.hypot(0.014, 0.012))),
        *((a, b, WIRE_RADIUS_M) for a, b in zip(points, points[1:])),
    ]


def resting_tool_pose(yaw_rad=0.0):
    """Return tabletop-relative height and wxyz quaternion for passive support.

    The 12 mm grip half-height exceeds the 7 mm steel radius. A level tool
    therefore cannot rest on both: solve the small pitch where the actual box
    and steel capsule support planes coincide, without integrating physics.
    """
    steel = [segment for i, segment in enumerate(tool_segments()) if i != 1]

    def support(pitch):
        row = np.array([-np.sin(pitch), 0.0, np.cos(pitch)])
        grip = row @ GRASP_LOCAL_M - np.abs(row) @ GRIP_HALF_SIZE_M
        arc = min(min(row @ a, row @ b) - radius for a, b, radius in steel)
        return grip, arc

    low, high = 0.0, 0.1
    for _ in range(48):
        pitch = (low + high) / 2
        grip, arc = support(pitch)
        if grip < arc:
            low = pitch
        else:
            high = pitch
    pitch = (low + high) / 2
    grip, arc = support(pitch)
    cy, sy = np.cos(yaw_rad / 2), np.sin(yaw_rad / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    return -min(grip, arc), np.array([cy * cp, -sy * sp, cy * sp, sy * cp])


def add_hook_tool(asset, worldbody):
    """A single passive free body, with a rubber grip and steel shaft/arc."""
    body = ET.SubElement(worldbody, "body", name="hook_return_tool")
    ET.SubElement(body, "freejoint", name="hook_return_tool_joint")
    names = []
    for index, (a, b, radius) in enumerate(tool_segments()):
        name = f"hook_return_tool_{index}"
        names.append(name)
        geom = ET.SubElement(
            body,
            "geom",
            name=name,
            type="capsule",
            fromto=array_to_string(np.r_[a, b]),
            size=str(radius),
            mass=str(0.055 if index == 0 else 0.025 if index == 1 else 0.030 / 12),
            rgba="0.11 0.16 0.20 1" if index == 1 else "0.65 0.72 0.78 1",
            friction="0.7 0.005 0.0001",
            group="0",
        )
        if index == 1:
            geom.attrib.pop("fromto")
            geom.set("type", "box")
            geom.set("pos", array_to_string(GRASP_LOCAL_M))
            geom.set("size", array_to_string(GRIP_HALF_SIZE_M))
    add_hook_visuals(
        asset,
        body,
        length=HANDLE_LENGTH_M,
        bend_radius=HOOK_RADIUS_M,
        wire_radius=WIRE_RADIUS_M,
        grasp=GRASP_LOCAL_M,
        grip_half_size=GRIP_HALF_SIZE_M,
    )
    return names
