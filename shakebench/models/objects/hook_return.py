"""Handheld tools for retrieving and pushing the shared wooden pedestal."""

from functools import lru_cache

import numpy as np

from shakebench.models.objects.mjcf import load_task_mjcf

# Model parameters
HOOK_RADIUS_M = 0.032
WIRE_RADIUS_M = 0.007
GRASP_LOCAL_M = np.array([-0.235, -HOOK_RADIUS_M, 0.0])
TOOL_MASS_KG = 0.110
GRIP_HALF_SIZE_M = np.array([0.029, 0.014, 0.012])

# Keep the rear capsule cap inside the sealed grip; no protruding rear shaft.
HANDLE_LENGTH_M = -GRASP_LOCAL_M[0] + GRIP_HALF_SIZE_M[0] - WIRE_RADIUS_M


# Public API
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
    """Load the passive hook and its fixed rubber/steel render geometry."""
    return _add_tool("hook_return/model.xml", asset, worldbody)


def add_u_pusher(asset, worldbody):
    """Attach the centered pusher with its U opening facing local +x."""
    return _add_tool("peg_push/model.xml", asset, worldbody)


@lru_cache(maxsize=1)
def _u_pusher_footprint():
    """Read the level tool's capsule axes, radii and grip box from the collision asset."""
    body = load_task_mjcf("peg_push/model.xml").worldbody.find("body")
    capsules = body.findall("geom[@type='capsule'][@group='0']")
    axes = np.array([np.fromstring(g.attrib["fromto"], sep=" ").reshape(2, 3)[:, :2] for g in capsules])
    delta = axes[:, 1] - axes[:, 0]
    radii = np.array([float(g.attrib["size"]) for g in capsules])
    grip = body.find("geom[@name='u_pusher_grip']")
    center, half_size = (np.fromstring(grip.attrib[attr], sep=" ")[:2] for attr in ("pos", "size"))
    return axes[:, 0], delta, np.sum(delta**2, axis=1), radii, center, half_size


def u_pusher_clearance_xy(local_xy):
    """Planar distance in metres from a point in tool coordinates to its occupied footprint."""
    starts, delta, lengths_sq, radii, grip, half_size = _u_pusher_footprint()
    offset = np.asarray(local_xy) - starts
    along = np.clip(np.sum(offset * delta, axis=1) / lengths_sq, 0.0, 1.0)
    steel_gap = np.min(np.linalg.norm(offset - along[:, None] * delta, axis=1) - radii)
    grip_gap = np.linalg.norm(np.maximum(np.abs(local_xy - grip) - half_size, 0.0))
    return max(0.0, min(steel_gap, grip_gap))


def _add_tool(filename, asset, worldbody):
    source = load_task_mjcf(filename)
    body = source.worldbody.find("body")
    for item in source.asset:
        if asset.find(f"{item.tag}[@name='{item.get('name')}']") is None:
            asset.append(item)
    worldbody.append(body)
    return [geom.get("name") for geom in body.findall("geom") if geom.get("group") == "0"]
