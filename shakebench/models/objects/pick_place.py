"""PickPlace object assets, measured geometry, and task-specific physics.

Each object records source provenance, collision support, and design values for
mass, friction, and grasping.
"""

# Imports
from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from robosuite.models.objects import CanObject, MujocoXMLObject

from shakebench.models import xml_path_completion
from shakebench.utils.core.rotations import compose_yaw_wxyz

# Model parameters
ROBOCASA_SOURCE_URL = "https://huggingface.co/datasets/robocasa/robocasa-assets"
ROBOCASA_LICENSE = "CC-BY-4.0"
ROBOCASA_ASSET_ROOT = "objects/robocasa"

#: object_id -> task entry.  ``support`` is the measured contact envelope in
#: the object frame as (lower_z, upper_z, support_radius) in metres.
OBJECTS = {
    "mug": {
        "asset": f"{ROBOCASA_ASSET_ROOT}/mug/mug_1/model.xml",
        "source": "RoboCasa Objaverse mug_1",
        "source_instance": "objaverse/mug/mug_1",
        "source_url": ROBOCASA_SOURCE_URL,
        "source_license": ROBOCASA_LICENSE,
        "asset_scale": (0.80, 0.80, 0.80),
        "official_asset_scale": (1.0, 1.0, 1.0),
        "object_class": "receptacle_with_handle",
        "friction_class": "glazed_ceramic",
        "table_mu": 0.25,
        "mass_kg": 0.30,
        "support": (-0.03615559794718225, 0.03615560148446003, 0.04600000287744883),
        "start_pose_support": (-0.03615749614935689, 0.03615771107858959, 0.046000650247714145),
        # Measured collision-only centre of mass, start pose, above the lowest point.
        "com_height_m": 0.028128,
        "start_quat_wxyz": (0.708068, -0.000035, 0.000020, 0.706144),
        "instruction": "mug",
        # The mesh origin is the full mug bbox centre; the cup body is 14.4 mm left of it.
        "grasp": {"hold_width_m": 0.0629, "pad_height_m": 0.035, "offset_xy_m": (-0.0144, 0.0)},
    },
    "apple": {
        "asset": f"{ROBOCASA_ASSET_ROOT}/apple/apple_0/model.xml",
        "source": "RoboCasa Objaverse apple_0",
        "source_instance": "objaverse/apple/apple_0",
        "source_url": ROBOCASA_SOURCE_URL,
        "source_license": ROBOCASA_LICENSE,
        "asset_scale": (0.85, 0.85, 0.85),
        "official_asset_scale": (0.9, 0.9, 0.9),
        "object_class": "fruit",
        "friction_class": "fruit_skin",
        "table_mu": 0.30,
        "mass_kg": 0.16,
        "support": (-0.03211376857691277, 0.03207727074735714, 0.033469874213988324),
        "start_pose_support": (-0.031194843322826345, 0.03227772018364363, 0.033279964464956874),
        # Measured collision-only centre of mass, start pose, above the lowest point.
        "com_height_m": 0.027855,
        "start_quat_wxyz": (0.998657, -0.020171, 0.047723, 0.000156),
        "instruction": "apple",
        "grasp": {
            "hold_width_m": 0.0644,
            "pad_height_m": 0.028,
            "offset_xy_m": (0.0, 0.0),
            "yaw_free": True,
            "vertical_tolerance_m": 0.002,
        },
    },
    # One can with standing and side-lying start poses.
    "can": {
        "asset": "robosuite.models.objects.CanObject",
        "source": "robosuite CanObject (can.stl)",
        "source_instance": "robosuite/models/assets/objects/meshes/can.stl",
        "source_url": "https://github.com/ARISE-Initiative/robosuite",
        "source_license": "MIT",
        "asset_scale": (1.0, 1.0, 1.0),
        "official_asset_scale": (1.0, 1.0, 1.0),
        "object_class": "receptacle",
        "friction_class": "tinplate",
        "table_mu": 0.20,
        "mass_kg": 0.40,
        "support": (-0.040297003330440104, 0.03970300217508332, 0.02509177806572465),
        "start_pose_support": (-0.0402970033304401, 0.03970300217508331, 0.02509177806572464),
        # Measured collision-only centre of mass, start pose, above the lowest point.
        "com_height_m": 0.040659,
        "start_quat_wxyz": (0.707107, 0.0, 0.0, 0.707107),
        "instruction": "food can",
        "grasp": {
            "hold_width_m": 0.0502,
            "pad_height_m": 0.0407,
            "offset_xy_m": (0.0, 0.0),
            "yaw_free": True,
            "vertical_tolerance_m": 0.002,
        },
    },
}

DEFAULT_OBJECT_ID = "mug"
OBJECT_SUPPORT = {object_id: tuple(float(v) for v in entry["support"]) for object_id, entry in OBJECTS.items()}


# Public API
def make_pick_place_object(object_id: str | None, *, name="task_object"):
    """Build the selected task object from its recorded asset."""

    if object_id is None:
        return CanObject(name=name)
    entry = OBJECTS[object_id]
    asset = entry["asset"]
    if asset.startswith("robosuite.models.objects."):
        # robosuite's native Can keeps its own mesh and inertial seam.
        return CanObject(name=name)
    return MujocoXMLObject(
        xml_path_completion(asset),
        name=name,
        joints=[dict(type="free", damping="0.0005")],
        obj_type="all",
        duplicate_collision_geoms=False,
    )


# Public exports


GRASP_OPENING_ALLOWANCE_M = 0.010
#: Compiled Panda jaw travel (both fingers) in metres.
PANDA_JAW_LIMIT_M = 0.080
#: A hold needs this much unused jaw travel beyond the object's widest point.
GRASP_JAW_MARGIN_MIN_M = 0.005
UPRIGHT_AXIS_COSINE_MIN = 0.95


def grasp_plan(object_id, region="body"):
    """Select a grip; side_* modes declare a sideways initial pose as well."""
    if region == "single_wall" and object_id == "mug":
        # Historical train-state compatibility; new state generation excludes it.
        return {
            "hold_width_m": 0.006,
            "pad_height_m": 0.055,
            "offset_xy_m": (-0.0144, 0.029),
            "preopening_m": 0.032,
        }
    if region == "side_double_wall" and object_id == "mug":
        # Close from above on opposite outside walls of the lying cup body.
        return {
            "hold_width_m": 0.0629,
            "pad_height_m": 0.03160590926866156,
            "offset_xy_m": (-5.515479227544686e-05, 0.012679429269108937),
            "point_object_m": (0.0, 0.0144, 0.0),
            "preopening_m": 0.080,
            "start_quat_wxyz": (0.68636894226, 0.17440077662, -0.68494945765, -0.17124991119),
            "start_pose_support": (-0.02478028593, 0.03842944253, 0.05657461336),
            "com_height_m": 0.02966551020,
        }
    if region == "side" and object_id == "can":
        # Cradle the side-lying can about 5 mm below its axis.
        return {
            "hold_width_m": 0.0502,
            "pad_height_m": 0.020,
            "offset_xy_m": (0.0, 0.0),
            "vertical_tolerance_m": 0.002,
            "start_quat_wxyz": (0.707107, 0.0, -0.707107, 0.0),
            "start_pose_support": (-0.024984, 0.025016001, 0.04628817),
            "com_height_m": 0.025043,
            "instruction": "food can lying on its side",
        }
    if region == "body":
        return dict(OBJECTS[object_id]["grasp"])
    if region == "handle" and object_id == "mug":
        # Pinch the upper crossbar; the outer vertical segment slips under the mug torque.
        return {"hold_width_m": 0.013, "pad_height_m": 0.058, "offset_xy_m": (0.033, 0.0)}
    raise ValueError(f"unsupported grasp region {region!r} for {object_id}")


APPLE_STABLE_QUATS_WXYZ = (
    (-0.17702213004496917, 0.45213973885052333, -0.2938405914118793, 0.8233410768723005),
    (0.9820839139298186, -0.02731141201894409, 0.04227366347463376, 0.18159903675475136),
    (0.5442408630278318, 0.41824585870020337, 0.03934576191962827, -0.7261709135663685),
    (0.07861162638718781, -0.9682437528999437, 0.08440907402060521, 0.22180927706022183),
    (0.5989989149935111, 0.07142618520237173, 0.49680896428870724, 0.6239226337507041),
)


def sample_apple_stable_quat_wxyz(pose_uniform: float, yaw_rad: float) -> tuple[float, float, float, float]:
    """Choose a qualified rest pose uniformly, then rotate about the table normal."""
    if not math.isfinite(pose_uniform) or not 0.0 <= pose_uniform < 1.0:
        raise ValueError("stable pose sample must lie in [0, 1)")
    pose = APPLE_STABLE_QUATS_WXYZ[int(pose_uniform * len(APPLE_STABLE_QUATS_WXYZ))]
    return compose_yaw_wxyz(pose, yaw_rad)


@lru_cache(maxsize=1)
def _apple_collision_points():
    """Compile the apple once to place arbitrary orientations above the table."""
    import xml.etree.ElementTree as ET
    from copy import deepcopy

    import mujoco

    from shakebench.models.objects.shakebench_objects import make_pick_place_object
    from shakebench.utils.evaluation.metrics import collision_support_points_in_frame

    obj = make_pick_place_object("apple")
    root = ET.Element("mujoco")
    root.append(deepcopy(obj.asset))
    ET.SubElement(root, "worldbody").append(deepcopy(obj.get_obj()))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return collision_support_points_in_frame(model, obj.root_body, obj.contact_geoms, obj.root_body, data=data)


def apple_pose_support(quat_wxyz) -> tuple[float, float, float]:
    """Return the actual apple mesh envelope for an arbitrary unit quaternion."""
    import mujoco
    import numpy as np

    quat = np.asarray(quat_wxyz, dtype=float)
    if quat.shape != (4,) or not np.all(np.isfinite(quat)) or not np.isclose(np.linalg.norm(quat), 1.0):
        raise ValueError("apple orientation must be a finite unit quaternion")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat)
    points = _apple_collision_points().dot(rotation.reshape(3, 3).T)
    return (float(points[:, 2].min()), float(points[:, 2].max()), float(np.linalg.norm(points[:, :2], axis=1).max()))


def registered_rest_pose(object_id: str, region: str = "body") -> tuple[tuple[float, ...], float]:
    """Return one grasp region's measured table rest pose and origin height.

    A region may declare its own pose, as the mug and can side regions do; other
    regions reuse the registry pose of the task variant.
    """

    entry = OBJECTS[object_id]
    plan = grasp_plan(object_id, region)
    quat = tuple(float(value) for value in plan.get("start_quat_wxyz", entry["start_quat_wxyz"]))
    norm = math.sqrt(sum(value * value for value in quat))
    if norm <= 0.0:
        raise ValueError(f"{object_id}/{region}: start quaternion must be non-zero")
    lower_support = float(plan.get("start_pose_support", entry["start_pose_support"])[0])
    return tuple(value / norm for value in quat), lower_support


def object_frame_grasp_offset(plan: Mapping[str, Any], registered_quat_wxyz) -> tuple[float, ...]:
    """Return one grasp plan's grip offset in the object frame.

    ``point_object_m`` is already an object-frame material point.  A
    two-dimensional ``offset_xy_m`` is declared in the worktable frame at the
    registered rest pose, so the registered pose converts it into the object
    frame.  The executive rotates the returned offset by the object's current
    pose, so converting with the posed quaternion instead would cancel that
    rotation and pin the grip to one world-frame direction as soon as a state
    samples a yaw.
    """

    import numpy as np

    if "point_object_m" in plan:
        return tuple(float(value) for value in plan["point_object_m"])
    values = np.asarray(registered_quat_wxyz, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("registered start quaternion must be four finite components")
    norm = float(np.linalg.norm(values))
    if norm <= 0.0:
        raise ValueError("registered start quaternion must be non-zero")
    w, x, y, z = values / norm
    # Columns of the horizontal rotation block; the offset is read in the
    # object frame, so R^T maps the worktable-frame offset into it.
    r00, r01 = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w)
    r10, r11 = 2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z)
    dx, dy = (float(value) for value in plan["offset_xy_m"])
    return (r00 * dx + r10 * dy, r01 * dx + r11 * dy)


def grasp_opening_gate_m(object_id: str, region="body") -> float:
    """Return the jaw opening the oracle expects after a bilateral capture."""

    hold_width = float(grasp_plan(object_id, region)["hold_width_m"])
    return min(hold_width + GRASP_OPENING_ALLOWANCE_M, PANDA_JAW_LIMIT_M - 0.002)


def validate_task_registry() -> None:
    """Fail closed on a registry that cannot be grasped or is mis-recorded."""

    for object_id, entry in OBJECTS.items():
        lower, upper, radius = (float(value) for value in entry["support"])
        if not lower < upper:
            raise ValueError(f"{object_id}: support bounds must be increasing")
        if radius <= 0.0:
            raise ValueError(f"{object_id}: support radius must be positive")
        if float(entry["mass_kg"]) <= 0.0:
            raise ValueError(f"{object_id}: design mass must be positive")
        if not 0.0 < float(entry["table_mu"]) <= 1.5:
            raise ValueError(f"{object_id}: table friction must be a plausible coefficient")
        quat = entry["start_quat_wxyz"]
        if len(quat) != 4 or not math.isclose(sum(value * value for value in quat), 1.0, abs_tol=1e-5):
            raise ValueError(f"{object_id}: start quaternion must be a unit quaternion")
        grasp = entry["grasp"]
        pad_height = float(grasp["pad_height_m"])
        if pad_height <= 0.0:
            raise ValueError(f"{object_id}: grasp pad height must be positive")
        if pad_height > (upper - lower):
            raise ValueError(f"{object_id}: grasp pad height must lie inside the object")
        hold_width = float(grasp["hold_width_m"])
        if hold_width + GRASP_JAW_MARGIN_MIN_M > PANDA_JAW_LIMIT_M:
            raise ValueError(
                f"{object_id}: hold width {hold_width:.4f} m leaves less than "
                f"{GRASP_JAW_MARGIN_MIN_M:.3f} m of Panda jaw margin"
            )
        if pad_height < float(entry["com_height_m"]):
            raise ValueError(
                f"{object_id}: grasp pads at {grasp['pad_height_m']:.4f} m sit below the "
                f"{entry['com_height_m']:.4f} m centre of mass and would spin the object in the jaws"
            )
        if entry["asset"] is None:
            raise ValueError(f"{object_id}: asset is required")


validate_task_registry()

__all__ = [
    "DEFAULT_OBJECT_ID",
    "OBJECTS",
    "OBJECT_SUPPORT",
    "make_pick_place_object",
    "GRASP_OPENING_ALLOWANCE_M",
    "PANDA_JAW_LIMIT_M",
    "GRASP_JAW_MARGIN_MIN_M",
    "UPRIGHT_AXIS_COSINE_MIN",
    "APPLE_STABLE_QUATS_WXYZ",
    "sample_apple_stable_quat_wxyz",
    "apple_pose_support",
    "grasp_plan",
    "registered_rest_pose",
    "object_frame_grasp_offset",
    "grasp_opening_gate_m",
    "validate_task_registry",
]
