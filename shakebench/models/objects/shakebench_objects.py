"""ShakeBench interactive object library: a unified entry point organized by 13 task families.

Reading order
    01 PickPlace: pick and place       02 Upright: stand objects upright
    03 CupTrap: inverted cup capture   04 EdgeRescue: tabletop edge rescue
    05 RingOnPeg: ring stacking        06 PegPull: hook retrieval
    07 PushT: push a T-shaped block    08 StackBlocks: stack three colored blocks
    09 StackBridge: build a bridge     10 PanelOperation: operate panel controls
    11 RailReturn: tow a train         12 WineRack: place bottles in a rack
    13 PegPush: push a wooden pedestal into the far goal
    At the end: OBJECT_CATALOG asset inventory, TASK_OBJECTS task index, and __all__ public exports.

Usage conventions
    Each section groups task asset parameters, specialized module exports, and construction functions.
    make_* returns objects or geometry collections; add_* attaches parts to the supplied arena / XML elements.
    Environments own state validation, placement, contact-pair configuration, and scoring; this file owns construction.
    Prefabs retain their original MJCF names, normally one set per model, except factories supporting a custom name.
    Robots, tables, and visual-only goal markers are excluded. Only supported asset variants are included.

Shared assets
    Mug: PickPlace / Upright; low can: CupTrap / EdgeRescue; wine bottle: Upright / WineRack;
    Tennis ball: CupTrap / EdgeRescue;
    Wooden pedestal: RingOnPeg / PegPull / PegPush; block meshes and textures: StackBlocks / StackBridge.
    Shared sources are registered once; each task retains its own physical configuration and geometry version.

Import example::

    from shakebench.models.objects.shakebench_objects import make_pick_place_object
    apple = make_pick_place_object("apple", name="task_object")

For new assets, define or export a factory in its task section and update OBJECT_CATALOG and TASK_OBJECTS.
Specialized modules retain their implementations and compatible import paths; new environments import from this file.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from robosuite.models.base import MujocoXML
from robosuite.models.objects import MujocoXMLObject
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models import xml_path_completion
from shakebench.models.objects.components import SwitchComponent, advance_switch
from shakebench.models.objects.mjcf import FixedMJCFObject, load_task_mjcf
from shakebench.models.objects.pick_place import (
    APPLE_STABLE_QUATS_WXYZ,
    DEFAULT_OBJECT_ID,
    GRASP_JAW_MARGIN_MIN_M,
    GRASP_OPENING_ALLOWANCE_M,
    OBJECT_SUPPORT,
    OBJECTS,
    PANDA_JAW_LIMIT_M,
    UPRIGHT_AXIS_COSINE_MIN,
    apple_pose_support,
    grasp_opening_gate_m,
    grasp_plan,
)
from shakebench.models.objects.pick_place import make_pick_place_object as _make_pick_place_object
from shakebench.models.objects.pick_place import (
    object_frame_grasp_offset,
    registered_rest_pose,
    sample_apple_stable_quat_wxyz,
    validate_task_registry,
)

# ============================================================================
# 01 - PickPlace (pick_place): pick and place
# ============================================================================
# Graspable objects: mug, apple, and can; interactive fixture: a fixed wooden target bin.
# OBJECTS / OBJECT_SUPPORT describe only the three PickPlace objects, not the full library.
# make_pick_place_object returns a robosuite object; the arena validates and attaches target-bin geometry.
# Upright also uses the mug; placement poses and contact rules remain owned by each environment.


def make_pick_place_object(object_id, *, name="task_object"):
    """Build a PickPlace object with the inertial setup shared by other tasks."""
    object_id = "can" if object_id is None else object_id
    obj = _make_pick_place_object(object_id, name=name)
    _set_object_inertial(obj, OBJECTS[object_id]["mass_kg"])
    for geom_name in obj.contact_geoms:
        geom = obj.get_obj().find(f".//geom[@name='{geom_name}']")
        geom.set("contype", "2")
        geom.set("conaffinity", "0")
    return obj


#: One bin is shared by the mug/apple/can task variants.  Its dimensions retain
#: clearance around the largest registered object footprint: the
#: widest in-plane footprint is the mug at 92.0 x 62.9 mm, so the 164 x 144 mm
#: inner rectangle keeps at least 72 mm on the tighter axis.  The 35 mm wall
#: still blocks the rolling escape of a mug or an apple lying on its side
#: (rolling radius ~32 mm) while staying shallow enough that a
#: vibration-induced escape stays possible.  Objects taller than the wall
#: (mug 72 mm, can 80 mm) rest on the bin floor and protrude: "inside" means
#: the inner footprint plus floor support.
TARGET_CONTAINER_CENTER_XY_M = (-0.10, 0.17)
TARGET_CONTAINER_INNER_XY_M = (0.164, 0.144)
TARGET_CONTAINER_WALL_THICKNESS_M = 0.008
TARGET_CONTAINER_OUTER_XY_M = (0.18, 0.16)
TARGET_CONTAINER_WALL_HEIGHT_M = 0.035
TARGET_CONTAINER_BOTTOM_THICKNESS_M = 0.012

CANONICAL_TARGET_CONTAINER = {
    "center_xy_m": TARGET_CONTAINER_CENTER_XY_M,
    "outer_xy_m": TARGET_CONTAINER_OUTER_XY_M,
    "wall_thickness_m": TARGET_CONTAINER_WALL_THICKNESS_M,
    "inner_xy_m": TARGET_CONTAINER_INNER_XY_M,
    "wall_height_m": TARGET_CONTAINER_WALL_HEIGHT_M,
    "bottom_thickness_m": TARGET_CONTAINER_BOTTOM_THICKNESS_M,
}


def make_target_container_geoms(center, *, table_top_z, friction):
    """Place the authored five target-container collision surfaces."""
    source = load_task_mjcf("target_bin/collision.xml")
    elements = {}
    for geom in source.worldbody.findall("geom"):
        position = np.fromstring(geom.get("pos"), sep=" ") + [*center, table_top_z]
        geom.set("pos", array_to_string(position))
        geom.set("friction", array_to_string(friction))
        elements[geom.get("name").removeprefix("target_container_")] = geom
    return elements


def make_target_bin():
    """Load the wooden bin panels used to dress the target collision surfaces."""
    return FixedMJCFObject("target_bin/model.xml", name="target_bin")


def make_target_tray_geoms(elements):
    """Fit the authored tray panels to the target collision surfaces."""
    source = load_task_mjcf("target_bin/tray.xml")
    visuals = {}
    for geom in source.worldbody.findall("geom"):
        role = geom.get("name").removeprefix("target_container_").removesuffix("_visual")
        for key in ("size", "pos"):
            geom.set(key, elements[role].get(key))
        visuals[role] = geom
    return visuals


TARGET_SURFACE_SLIDING_MU = 0.60
BRIDGE_TARGET_SURFACE_NAME = "bridge_target_surface"


def add_tabletop_pad(table, name, xy, rectangles, *, yaw=0.0):
    """Tile the worktop with flush boxes. Return a geom name to on-pad flag mapping.

    Rectangles are (local center, half sizes) in a quarter-turn-aligned goal frame.
    Cut each rectangle from the remaining panels so overlapping decal parts never
    produce duplicate support, including the junction of the Push-T crossbar and stem.
    """
    surface = table.find("./geom[@name='table_collision']")
    x, y, z = np.fromstring(surface.get("pos"), sep=" ")
    dx, dy, dz = np.fromstring(surface.get("size"), sep=" ")
    panels = [(x - dx, x + dx, y - dy, y + dy)]
    pads = []
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    if not np.allclose(rotation, rotation.round()):
        raise ValueError("tabletop pad requires an axis-aligned goal")
    rotation = rotation.round()
    for offset, half in rectangles:
        cx, cy = xy + rotation @ offset
        hx, hy = abs(rotation) @ half
        if hx <= 0 or hy <= 0 or abs(cx - x) + hx > dx or abs(cy - y) + hy > dy:
            raise ValueError("tabletop pad must lie within the worktop")
        remaining = []
        for left, right, back, front in panels:
            x0, x1 = max(left, cx - hx), min(right, cx + hx)
            y0, y1 = max(back, cy - hy), min(front, cy + hy)
            if x0 >= x1 or y0 >= y1:
                remaining.append((left, right, back, front))
                continue
            pads.append((x0, x1, y0, y1))
            if left < x0:
                remaining.append((left, x0, back, front))
            if x1 < right:
                remaining.append((x1, right, back, front))
            if back < y0:
                remaining.append((x0, x1, back, y0))
            if y1 < front:
                remaining.append((x0, x1, y1, front))
        panels = remaining

    surfaces = {}
    for i, (left, right, back, front) in enumerate(pads + panels):
        geom_name = name if i == 0 else f"{name}_{i}"
        panel = ET.SubElement(table, "geom", surface.attrib.copy())
        panel.set("name", geom_name)
        panel.set("pos", array_to_string(((left + right) / 2, (back + front) / 2, z)))
        panel.set("size", array_to_string(((right - left) / 2, (front - back) / 2, dz)))
        surfaces[geom_name] = i < len(pads)
    # Keep the full-table bounds for workspace checks, without a second contact layer.
    surface.attrib.update(contype="0", conaffinity="0", rgba="0 0 0 0")
    return surfaces


def add_task_target(arena, task, xy, yaw=None):
    """Place an authored task target on the moving tabletop."""
    source = load_task_mjcf(f"{task}/target.xml")
    arena.asset.extend(source.asset)
    for element in source.worldbody:
        position = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
        element.set("pos", array_to_string(position + [*xy, arena.table_half_size[2]]))
        if yaw is not None:
            element.set("quat", array_to_string([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        arena.worktable_body.append(element)


# ============================================================================
# 02 - Upright (upright): stand objects upright
# ============================================================================
# Objects: mug, wine bottle, serum box, and tomato soup can; all are rigid bodies with free joints.
# UPRIGHT_ASSETS stores asset paths, masses, and tabletop friction coefficients.
# make_upright_object derives collision inertia and scales it to the specified mass; start poses stay in the environment.
# The serum box retains the serialized boxed_drink ID for existing states and datasets.

UPRIGHT_ASSETS = {
    "mug": {key: OBJECTS["mug"][key] for key in ("asset", "mass_kg", "table_mu")},
    "wine_bottle": {"asset": "objects/robocasa/wine/wine_3/model.xml", "mass_kg": 1.1, "table_mu": 0.25},
    "boxed_drink": {"asset": "objects/gso/serum_box/model.xml", "mass_kg": 0.097, "table_mu": 0.35},
    "tomato_soup_can": {"asset": "objects/ycb_sim/tomato_soup_can/model.xml", "mass_kg": 0.349, "table_mu": 0.35},
}


def make_upright_object(object_id):
    """Build a free upright object with collision-derived, mass-scaled inertia."""
    spec = UPRIGHT_ASSETS[object_id]
    obj = MujocoXMLObject(
        xml_path_completion(spec["asset"]),
        name=f"upright_{object_id}",
        joints=[dict(type="free", damping="0.0005")],
        obj_type="all",
        duplicate_collision_geoms=False,
        scale=spec.get("scale"),
    )
    _set_object_inertial(obj, spec["mass_kg"])
    for name in obj.contact_geoms:
        geom = obj.get_obj().find(f".//geom[@name='{name}']")
        geom.set("contype", "2")
        geom.set("conaffinity", "0")
    return obj


def _set_object_inertial(obj, mass_kg):
    """Scale collision-only inertia; visual and region geoms carry no task mass."""
    body = deepcopy(obj.get_obj())
    names = set(obj.contact_geoms)
    for parent in body.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("name") not in names:
                parent.remove(geom)
    probe = ET.Element("mujoco", model="upright_object_probe")
    probe.append(deepcopy(obj.asset))
    ET.SubElement(probe, "worldbody").append(body)
    model = mujoco.MjModel.from_xml_string(ET.tostring(probe, encoding="unicode"))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.root_body)
    if model.body_mass[body_id] <= 0:
        raise ValueError("upright object has no collision-derived mass")
    obj.get_obj().insert(
        0,
        ET.Element(
            "inertial",
            {
                "pos": array_to_string(model.body_ipos[body_id]),
                "quat": array_to_string(model.body_iquat[body_id]),
                "mass": str(mass_kg),
                "diaginertia": array_to_string(model.body_inertia[body_id] * (mass_kg / model.body_mass[body_id])),
            },
        ),
    )
    return model


# ============================================================================
# 03 - CupTrap (cup_trap): free objects and an inverted paper cup
# ============================================================================
# Variants: ping-pong ball, egg, tennis ball, low can, and walnut; v1 adds a cup, while v2 omits it.
# add_cup_trap_object attaches a free object and returns collision geom names; make_cup_trap_cup returns a cup object.
# Dimensions, mass, inertia, and friction come from the physics records below; low-can loading retains its hash check.
# EdgeRescue also uses the tennis ball; its free_object.xml remains separate from the model.xml used here.

CUP_TRAP_OBJECT_PHYSICS_ASSETS = {
    "ping_pong": "objects/shakebench/ping_pong/physics.json",
    "egg": "objects/shakebench/egg/physics.json",
    "tennis_ball": "objects/dm_control/tennis_ball/physics.json",
    "low_can": "objects/robocasa/canned_food/canned_food_19/physics.json",
    "walnut_7": "objects/robocasa/walnut/walnut_7/physics.json",
}
CUP_TRAP_OBJECT_PHYSICS = {
    variant: json.loads(Path(xml_path_completion(asset)).read_text(encoding="utf-8"))
    for variant, asset in CUP_TRAP_OBJECT_PHYSICS_ASSETS.items()
}
BALL_RADIUS_M = CUP_TRAP_OBJECT_PHYSICS["ping_pong"]["axes_m"][0]
TENNIS_BALL_PHYSICS_ASSET = CUP_TRAP_OBJECT_PHYSICS_ASSETS["tennis_ball"]
TENNIS_BALL_PHYSICS = CUP_TRAP_OBJECT_PHYSICS["tennis_ball"]
LOW_CAN_PHYSICS_ASSET = CUP_TRAP_OBJECT_PHYSICS_ASSETS["low_can"]
LOW_CAN_PHYSICS = CUP_TRAP_OBJECT_PHYSICS["low_can"]
WALNUT_PHYSICS = CUP_TRAP_OBJECT_PHYSICS["walnut_7"]
CUP_TRAP_VARIANTS = {
    "ping_pong": {
        "axes_m": (BALL_RADIUS_M,) * 3,
        "mass_kg": CUP_TRAP_OBJECT_PHYSICS["ping_pong"]["mass_kg"],
        "friction": CUP_TRAP_OBJECT_PHYSICS["ping_pong"]["contact"]["sliding_friction"],
        "rgba": "1.0 0.63 0.085 1",
        "name": "ball",
        "body_model": CUP_TRAP_OBJECT_PHYSICS["ping_pong"]["body_model"],
    },
    "egg": {
        "axes_m": tuple(CUP_TRAP_OBJECT_PHYSICS["egg"]["axes_m"]),
        "mass_kg": CUP_TRAP_OBJECT_PHYSICS["egg"]["mass_kg"],
        "friction": CUP_TRAP_OBJECT_PHYSICS["egg"]["contact"]["sliding_friction"],
        "rgba": "0.96 0.94 0.87 1",
        "name": "egg",
        "body_model": CUP_TRAP_OBJECT_PHYSICS["egg"]["body_model"],
    },
    "tennis_ball": {
        "axes_m": (TENNIS_BALL_PHYSICS["radius_m"],) * 3,
        "mass_kg": TENNIS_BALL_PHYSICS["mass_kg"],
        "friction": TENNIS_BALL_PHYSICS["contact"]["sliding_friction"],
        "rgba": "1 1 1 1",
        "name": "tennis ball",
        "body_model": (
            "rigid sphere with literature inertia and reference-surface normal fit; felt and deformation unresolved"
        ),
    },
    "low_can": {
        "axes_m": tuple(LOW_CAN_PHYSICS["axes_m"]),
        "mass_kg": LOW_CAN_PHYSICS["mass_kg"],
        "friction": LOW_CAN_PHYSICS["contact"]["sliding_friction"],
        "rgba": "1 1 1 1",
        "name": "low can",
        "body_model": LOW_CAN_PHYSICS["body_model"],
        "support_vertices_m": LOW_CAN_PHYSICS["support_vertices_m"],
    },
    "walnut_7": {
        "axes_m": tuple(WALNUT_PHYSICS["axes_m"]),
        "mass_kg": WALNUT_PHYSICS["mass_kg"],
        "friction": WALNUT_PHYSICS["contact"]["sliding_friction"],
        "name": "walnut",
        "body_model": WALNUT_PHYSICS["body_model"],
        "asset": WALNUT_PHYSICS["asset"],
        "support_vertices_m": np.load(xml_path_completion(WALNUT_PHYSICS["collision_envelope_asset"])),
    },
}
CUP_ASSET = "objects/robocasa/paper_cup/coffee_cup_4/model.xml"
TENNIS_BALL_ASSET = "objects/dm_control/tennis_ball/model.xml"
CUP_INNER_RADIUS_M = 0.033174
CUP_HEIGHT_M = 0.09841466
CUP_FLOOR_M = 0.0043473
CUP_FLOOR_RADIUS_M = 0.0207553
CUP_BASE_Z_M = -0.0575


def add_cup_trap_object(arena, *, variant, axes_m, mass):
    """Load the selected object MJCF and apply its requested physical dimensions."""
    if variant not in CUP_TRAP_VARIANTS:
        raise ValueError(f"unsupported CupTrap object {variant!r}")
    source = (
        MujocoXML(xml_path_completion(WALNUT_PHYSICS["asset"]))
        if variant == "walnut_7"
        else load_task_mjcf(f"cup_trap/{variant}.xml")
    )
    ball = source.worldbody.find("body")
    inertial = ball.find("inertial")
    if variant == "low_can":
        path = Path(xml_path_completion(LOW_CAN_PHYSICS["asset"]))
        if hashlib.sha256(path.read_bytes()).hexdigest() != LOW_CAN_PHYSICS["model_sha256"]:
            raise ValueError("low-can mesh scale changed; regenerate its physics.json before running")
        inertia = np.asarray(LOW_CAN_PHYSICS["principal_inertia_kg_m2"]) * mass / LOW_CAN_PHYSICS["mass_kg"]
    elif variant == "egg":
        inertia = mass / 5 * (np.sum(axes_m**2) - axes_m**2)
    elif variant == "walnut_7":
        inertia = np.fromstring(inertial.get("diaginertia"), sep=" ") * mass / WALNUT_PHYSICS["mass_kg"]
    else:
        factor = TENNIS_BALL_PHYSICS["inertia_factor"] if variant == "tennis_ball" else 2 / 3
        inertia = np.full(3, factor * mass * axes_m[0] ** 2)
    inertial.set("mass", str(mass))
    inertial.set("diaginertia", array_to_string(inertia))
    if "support_vertices_m" not in CUP_TRAP_VARIANTS[variant]:
        for geom in ball.findall("geom"):
            geom.set("size", array_to_string(axes_m) if variant == "egg" else str(axes_m[0]))
    arena.asset.extend(source.asset)
    arena.worldbody.append(ball)
    return [geom.get("name") for geom in ball.findall("geom") if geom.get("group") == "0"]


def make_cup_trap_cup(*, inner_radius_m, height_m, contact_tolerance_m):
    """Build the supported v1 paper cup, retaining its origin and inertia."""
    scale = inner_radius_m / CUP_INNER_RADIUS_M
    obj = MujocoXMLObject(
        xml_path_completion(CUP_ASSET),
        name="cup_trap_cup",
        joints=[dict(type="free", damping="0")],
        obj_type="all",
        duplicate_collision_geoms=False,
        scale=scale,
    )
    cup = obj.get_obj()
    for child in cup:
        if child.tag in {"geom", "site"}:
            position = np.fromstring(child.get("pos", "0 0 0"), sep=" ")
            child.set("pos", array_to_string(position - [0, 0, CUP_BASE_Z_M * scale]))
    for site in cup.iter("site"):
        site.set("rgba", "0 0 0 0")
    geom_names = list(obj.contact_geoms)
    for geom in cup.iter("geom"):
        geom.set("mass", "0")
        if geom.get("name") in geom_names:
            geom.set("contype", "2")
            geom.set("conaffinity", "3")
            geom.set("gap", str(contact_tolerance_m))
    ET.SubElement(
        cup,
        "inertial",
        pos=array_to_string([0, 0, height_m / 2]),
        mass="0.012",
        diaginertia=array_to_string(np.array([0.000012, 0.000012, 0.000008]) * scale**2),
    )
    return obj


# ============================================================================
# 04 - EdgeRescue (edge_rescue): tabletop edge rescue
# ============================================================================
# Current rescue objects: tennis ball, YCB tomato soup can and RoboCasa apple.
# edge_rescue_variant_spec reads and caches the packaged collision geometry and physics.
# add_edge_rescue_object attaches a free object and returns (body, spec) for environment-owned contact-pair setup.

EDGE_RESCUE_VARIANTS = {
    "apple": {
        "source_id": "robocasa/" + OBJECTS["apple"]["source_instance"],
        "asset": OBJECTS["apple"]["asset"].removeprefix("objects/"),
        "mechanism": "irregular rigid-body rolling",
    },
    "tomato_soup_can": {
        "source_id": "ycb_sim/tomato_soup_can",
        "asset": UPRIGHT_ASSETS["tomato_soup_can"]["asset"].removeprefix("objects/"),
        "mechanism": "side-lying cylindrical rolling and sliding",
    },
    "tennis_ball": {
        "source_id": "dm_control/tennis_ball",
        "asset": "dm_control/tennis_ball/free_object.xml",
        "mechanism": "spherical rolling",
    },
}


@lru_cache(maxsize=1)
def _rescue_apple():
    """Reuse the PickPlace apple's collision meshes and mass."""
    from scipy.spatial import ConvexHull

    from shakebench.utils.evaluation.metrics import collision_support_points_in_frame

    apple = OBJECTS["apple"]
    obj = _make_pick_place_object("apple", name="rescue_apple")
    model = _set_object_inertial(obj, apple["mass_kg"])
    physics = _rescue_physics(obj, apple)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = collision_support_points_in_frame(model, obj.root_body, obj.contact_geoms, obj.root_body, data=data)
    hull = ConvexHull(points)
    faces, opposite = np.nonzero(hull.neighbors > np.arange(len(hull.simplices))[:, None])
    edges = hull.simplices[faces[:, None], (opposite[:, None] + [1, 2]) % 3]
    path = Path(xml_path_completion(apple["asset"]))
    vertices = points[hull.vertices]
    spec = dict(
        kind="mesh",
        size=np.ptp(points, axis=0) / 2,
        vertices=vertices,
        planes=hull.equations,
        bounding_radius=float(np.max(np.linalg.norm(vertices, axis=1))),
        projection_edge_faces=np.column_stack((faces, hull.neighbors[faces, opposite])),
        projection_edge_vertices=points[edges],
        mass_kg=apple["mass_kg"],
        physics=physics,
        model_path=path,
        root=path.parent,
        source_id=EDGE_RESCUE_VARIANTS["apple"]["source_id"],
    )
    return spec, obj.asset, _rescue_object_body(obj)


@lru_cache(maxsize=1)
def _rescue_soup_can():
    """Reuse Upright's YCB visual mesh, cylinder and inertial calibration."""
    variant = "tomato_soup_can"
    upright = UPRIGHT_ASSETS[variant]
    obj = make_upright_object(variant)
    physics = _rescue_physics(obj, upright)
    body = _rescue_object_body(obj)
    collision = body.find("geom[@name='edge_rescue_collision_0']")
    path = Path(xml_path_completion(upright["asset"]))
    spec = dict(
        kind=collision.get("type"),
        size=np.fromstring(collision.get("size"), sep=" "),
        mass_kg=physics["mass_kg"],
        physics=physics,
        model_path=path,
        root=path.parent,
        source_id=EDGE_RESCUE_VARIANTS[variant]["source_id"],
    )
    return spec, obj.asset, body


def _rescue_physics(obj, source):
    inertia = np.fromstring(obj.get_obj().find("inertial").get("diaginertia"), sep=" ")
    return dict(
        mass_kg=source["mass_kg"],
        principal_inertia_kg_m2=inertia,
        contact={"sliding_friction": source["table_mu"], "rolling_friction_m": 0.0001},
    )


def _rescue_object_body(obj):
    body = obj.get_obj()
    body.set("name", "edge_rescue_object")
    body.find("joint").set("name", "edge_rescue_free")
    for i, name in enumerate(obj.contact_geoms):
        geom = body.find(f"geom[@name='{name}']")
        geom.set("name", f"edge_rescue_collision_{i}")
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
    return body


@lru_cache(maxsize=None)
def edge_rescue_variant_spec(variant):
    """Read the packaged collision approximation and physics of a current object."""
    if variant not in EDGE_RESCUE_VARIANTS:
        raise ValueError(f"unsupported EdgeRescue object: {variant!r}")
    if variant == "apple":
        return _rescue_apple()[0]
    if variant == "tomato_soup_can":
        return _rescue_soup_can()[0]
    entry = EDGE_RESCUE_VARIANTS["tennis_ball"]
    model_path = Path(xml_path_completion("objects/" + entry["asset"]))
    collision = ET.parse(model_path).find("./worldbody/body/geom[@name='collision_0']")
    return dict(
        kind=collision.get("type"),
        size=np.fromstring(collision.get("size"), sep=" "),
        mass_kg=TENNIS_BALL_PHYSICS["mass_kg"],
        physics=TENNIS_BALL_PHYSICS,
        root=model_path.parent,
        model_path=model_path,
        source_id=entry["source_id"],
    )


def add_edge_rescue_object(arena, *, variant, mass_kg):
    """Load one task-ready source-object MJCF and apply its requested rigid mass."""
    spec = edge_rescue_variant_spec(variant)
    if variant == "apple":
        _, template_asset, template_body = _rescue_apple()
        asset, body = deepcopy(template_asset), deepcopy(template_body)
    elif variant == "tomato_soup_can":
        _, template_asset, template_body = _rescue_soup_can()
        asset, body = deepcopy(template_asset), deepcopy(template_body)
    else:
        source = load_task_mjcf(f"edge_rescue/{variant}.xml")
        asset, body = source.asset, source.worldbody.find("body")
    inertial = body.find("inertial")
    inertial.set("mass", str(mass_kg))
    inertial.set(
        "diaginertia",
        array_to_string(np.array(spec["physics"]["principal_inertia_kg_m2"]) * (mass_kg / spec["mass_kg"])),
    )
    arena.asset.extend(asset)
    arena.worldbody.append(body)
    return body, spec


# ============================================================================
# 05 - RingOnPeg (ring_on_peg): two rings and a wooden pedestal
# ============================================================================
# Objects: large ring, small ring, and a pedestal comprising a base board, tapered shaft, and cap.
# make_ring returns a ring; RINGS defines both sizes and colors, with shared height and segment count below.
# add_ring_pedestal creates a free or fixed pedestal according to free, returning base and shaft collision names.
# PegPull reuses the pedestal; it is not registered as a separate asset.

from shakebench.models.objects.ring_board import BOARD_HEIGHT_M, BOARD_RADIUS_M
from shakebench.models.objects.ring_peg import (
    PEG_HEAD_RADIUS_M,
    PEG_HEIGHT_M,
    PEG_MASS_KG,
    PEG_RADIUS_M,
    PEG_TOP_RADIUS_M,
    add_ring_peg,
)
from shakebench.models.objects.rings import make_ring

RINGS = {
    "large": {"outer_radius": 0.055, "inner_radius": 0.030, "rgba": [0.08, 0.28, 0.90, 1]},
    "small": {"outer_radius": 0.045, "inner_radius": 0.024, "rgba": [1.0, 0.85, 0.035, 1]},
}
RING_HALF_HEIGHT_M = 0.0135
RING_SEGMENTS = 16


def add_ring_pedestal(asset, parent, contact, *, free=True, position=None):
    """Attach the shared wooden pedestal, free or table-mounted; return its contact names."""
    attributes = {} if position is None else {"pos": array_to_string(position)}
    peg = ET.SubElement(parent, "body", name="ring_peg", **attributes)
    if free:
        ET.SubElement(peg, "freejoint", name="ring_peg_free_joint")
    return add_ring_peg(asset, peg, contact, free=free)


# ============================================================================
# 06 - PegPull (peg_pull): hook retrieval
# ============================================================================
# Objects: the retrieval hook, the forward-facing U pusher, and the shared free wooden pedestal (section 05).
# add_hook_tool attaches the tool and returns collision names; its module provides grip location, wire radius, and mass.
# resting_tool_pose / tool_segments retain their interfaces for environments and planning code.

from shakebench.models.objects import stack_parts
from shakebench.models.objects.hook_return import (
    GRASP_LOCAL_M,
    GRIP_HALF_SIZE_M,
    HOOK_RADIUS_M,
    TOOL_MASS_KG,
    WIRE_RADIUS_M,
    add_hook_tool,
    add_u_pusher,
    resting_tool_pose,
    tool_segments,
    u_pusher_clearance_xy,
)
from shakebench.models.objects.push_t import (
    CONTOUR_SAMPLE_SPACING_M,
    DECAL_MARGIN_M,
    DECAL_RECTANGLES,
    HALF_HEIGHT_M,
    OUTLINE,
    coverage,
    inside_decal,
    make_tee,
    projected_geometry,
)

# ============================================================================
# 07 - PushT (push_t): push a T-shaped block
# ============================================================================
# The interactive object is a T-shaped rigid body built from two boxes; make_tee returns the complete object.
# Contours such as OUTLINE and geometry functions such as coverage are exported with the model to keep shapes aligned.
# DECAL_* describes non-colliding target decals, which are excluded from OBJECT_CATALOG object counts.


# ============================================================================
# 08 - StackBlocks (stack_blocks): stack three colored blocks
# ============================================================================
# Objects: blue, green, and yellow 50 mm wooden blocks; make_stack_blocks returns objects keyed by color.
# Only plain blocks are supported; all three colors share the same outer dimensions.
# stack_parts implements meshes and collision decomposition; this section assembles objects and segmentation metadata.


BLOCK_DENSITY_KG_M3 = 650.0


def make_stack_blocks(arena, *, joint):
    """Load the three authored plain blocks and their shared wood assets."""
    stack_parts.add_stack_assets(arena.asset, joint)
    return {name: FixedMJCFObject(f"stack_blocks/{name}.xml", name=f"{name}_block") for name in stack_parts.PARTS}


# ============================================================================
# 09 - StackBridge (stack_bridge): build a block bridge
# ============================================================================
# Objects: fixed support cube, movable cube, and arch; construction returns collision names keyed by part.
# Wood textures and block assets reuse stack_parts from section 08.
# Only v3 geometry is supported: a half-annular arch and the current socket mount.


def add_stack_bridge(arena, *, table, fixed_position, fixed_yaw_rad, target_position, target_yaw_rad):
    """Place the fixed support, target, free cube and arch from the v3 MJCF."""
    source = load_task_mjcf("stack_bridge/model.xml")
    arena.asset.extend(source.asset)
    fixed = source.worldbody.find("body[@name='bridge_fixed']")
    fixed.set("pos", " ".join(f"{float(v):.10g}" for v in fixed_position))
    yaw = fixed_yaw_rad
    fixed.set("quat", " ".join(f"{float(v):.10g}" for v in [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    sticker = source.worldbody.find("body[@name='bridge_target_sticker']")
    sticker.set("pos", " ".join(f"{float(v):.10g}" for v in target_position))
    yaw = target_yaw_rad
    sticker.set("quat", " ".join(f"{float(v):.10g}" for v in [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    table.extend([fixed, sticker])
    names = {"fixed": ["bridge_fixed_cube"]}
    for name in ("movable", "arch"):
        body = source.worldbody.find(f"body[@name='bridge_{name}']")
        arena.worldbody.append(body)
        names[name] = [geom.get("name") for geom in body.findall("geom") if geom.get("group", "0") == "0"]
    return names


# ============================================================================
# 10 - PanelOperation (panel_operation): operate panel controls
# ============================================================================
# Objects: a free panel case with a knob, lever, and button; the latter three are passive articulated components.
# add_control_panel loads the assembly, adds case inertia and a free joint, attaches it, and returns the panel body.
# Components are cataloged separately but created together; these entries do not represent four independent panels.

PANEL_ASSET = "objects/shakebench/control_panel/panel.xml"


def add_control_panel(arena, *, xy_m, yaw_rad):
    """Attach the free case with its passive knob, lever and button joints."""
    fixture = load_task_mjcf("control_panel/panel.xml")
    arena.asset.extend(fixture.asset)
    panel = fixture.worldbody.find("body[@name='panel']")
    panel.set("pos", array_to_string(arena.table_top_abs + [*xy_m, 0.0001]))
    panel.set("quat", array_to_string([np.cos(yaw_rad / 2), 0, 0, np.sin(yaw_rad / 2)]))
    ET.SubElement(panel, "freejoint", name="panel_free")
    # Inertia of a 152 x 224 x 55 mm, 2 kg solid box about its centre.
    ET.SubElement(panel, "inertial", pos="0 0 0.02", mass="2", diaginertia="0.008867 0.004351 0.012203")
    arena.worldbody.append(panel)
    return panel


# ============================================================================
# 11 - RailReturn (rail_return): train towing and return
# ============================================================================
# Components: track, locomotive, wagon, hook-and-eye coupler, passive wheels, rear buffer and station detent.
# add_rail_return_assembly attaches the full assembly and returns collision / visual geom names grouped by component.
# MODEL_SCALE scales geometry and inertia while preserving mass; travel and normal slide joints add no active drive.
# The blue sleeper marks the station. The spring poles retain the wagon.

from shakebench.models.objects.rail_return_train import MODEL_SCALE
from shakebench.models.objects.rail_return_train import TRAIN_HALF_LENGTH_M as DESIGN_TRAIN_HALF_LENGTH_M
from shakebench.models.objects.rail_return_wagon import (
    COUPLER_PULL_SEPARATION_M,
    INITIAL_SEPARATION_M,
    MAX_COUPLER_SEPARATION_M,
    MIN_COUPLER_SEPARATION_M,
    WAGON_HALF_LENGTH_M,
    WAGON_MASS_RATIO,
    WAGON_WHEEL_NAMES,
)

RAIL_X_M = -0.12
RAIL_HALF_LENGTH_M = 0.27
TRAIN_CENTER_HEIGHT_M = 0.044 * MODEL_SCALE
TARGET_HALF_WIDTH_M = 0.015
REAR_STOP_DEPTH_M = 0.008
# The seat lies between the two spring poles, inside their 10 mm breakaway crests.
DETENT_SEAT_HALF_WIDTH_M = 0.006


def _add_station_detent(arena, track, state, direction, ratio):
    """Model the finite station detent with two short-range, compression-only spatial springs."""
    wagon = track.find("body[@name='rail_return_wagon']")
    pin = "rail_return_wagon_detent_pin"
    pin_position = array_to_string([direction * 0.029, 0, 0.0176 - TRAIN_CENTER_HEIGHT_M])
    ET.SubElement(wagon, "site", name=pin, pos=pin_position, size="0.001", rgba="0 0 0 0")
    ET.SubElement(
        wagon,
        "geom",
        name=pin + "_visual",
        type="capsule",
        fromto=array_to_string([direction * 0.018, 0, -0.008, direction * 0.029, 0, 0.0176 - TRAIN_CENTER_HEIGHT_M]),
        size="0.0026",
        material="rail_return_natural_wood_mat",
        rgba="0.86 0.66 0.43 1",
        group="1",
        mass="0",
        contype="0",
        conaffinity="0",
    )
    fixture = load_task_mjcf("rail_return/detent.xml")
    bracket = fixture.worldbody.find("body")
    bracket.set("pos", array_to_string([0.034, state["station_position_m"], 0]))
    track.append(bracket)
    # The upper free length exceeds the entire rail. Outside 16 mm each pole exerts zero force.
    for spring in fixture.tendon:
        spring.set("stiffness", str(float(spring.get("stiffness")) * ratio))
    arena.tendon.extend(fixture.tendon)
    return (pin + "_visual", *(geom.get("name") for geom in bracket.iter("geom")))


def add_rail_return_assembly(arena, *, state):
    """Place the fixed railway MJCF and apply heading, station and vehicle mass."""
    source = load_task_mjcf("rail_return/model.xml")
    track = source.worldbody.find("body")
    direction = 1.0 if state["train_heading_rad"] == 0.0 else -1.0
    yaw = state["track_yaw_rad"]
    track.set("pos", array_to_string([RAIL_X_M, 0, arena.table_half_size[2]]))
    track.set("quat", array_to_string([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    half_span = min(0.085, float(arena.table_half_size[0]) - abs(RAIL_X_M) - 0.005)
    if half_span < 0.038:
        raise ValueError("RailReturn visuals: the worktable is too small for the station marker")
    station = track.find("geom[@name='rail_return_station']")
    position = np.fromstring(station.get("pos"), sep=" ")
    position[1] = state["station_position_m"]
    station.set("pos", array_to_string(position))
    sleeper = source.asset.find("mesh[@name='rail_return_station_sleeper']")
    sleeper.set("scale", array_to_string([half_span * MODEL_SCALE, TARGET_HALF_WIDTH_M, 0.0028]))
    ratio = state["train_mass_kg"] / 0.20
    for name in ("train", "wagon"):
        vehicle = track.find(f"body[@name='rail_return_{name}']")
        vehicle.set("quat", "1 0 0 0" if direction > 0 else "0 0 0 1")
        travel = vehicle.find(f"joint[@name='rail_return_{'wagon_' if name == 'wagon' else ''}travel']")
        travel.set("axis", "0 1 0" if direction > 0 else "0 -1 0")
        # Effective viscous wheel/rail drag acts on relative rolling speed in either direction.
        travel.set("damping", str(float(travel.get("damping")) * ratio))
        for inertial in vehicle.iter("inertial"):
            inertial.set("mass", str(float(inertial.get("mass")) * ratio))
            inertial.set("diaginertia", array_to_string(np.fromstring(inertial.get("diaginertia"), sep=" ") * ratio))
        for joint in vehicle.iter("joint"):
            if joint.get("name", "").endswith("_axle"):
                for key in ("damping", "frictionloss"):
                    joint.set(key, str(float(joint.get(key)) * ratio))
    station_visuals = _add_station_detent(arena, track, state, direction, ratio)
    terminal_index = 0 if direction > 0 else 22
    terminal_tie = f"rail_return_tie_{terminal_index}_visual"
    terminal_pins = f"rail_return_pin_{terminal_index}_"
    buffer_sleeper = source.asset.find("mesh[@name='rail_return_buffer_sleeper']")
    buffer_sleeper.set("scale", array_to_string([min(0.041, half_span), 0.010, 0.0012]))
    tie_half = min(0.046, half_span)
    clipped_tie = load_task_mjcf("rail_return/clipped_tie.xml").worldbody.find("geom") if tie_half < 0.046 else None
    for geom in track.findall("geom"):
        name = geom.get("name", "")
        if direction < 0 and name.startswith("rail_return_rear_stop_"):
            position = np.fromstring(geom.get("pos"), sep=" ")
            position[1] *= -1
            geom.set("pos", array_to_string(position))
        if name == terminal_tie:
            geom.set("mesh", buffer_sleeper.get("name"))
            continue
        if name.startswith(terminal_pins):
            position = np.fromstring(geom.get("pos"), sep=" ")
            position[1] += direction * 0.006
            geom.set("pos", array_to_string(position))
        if name.startswith("rail_return_tie_") and tie_half < 0.046:
            geom.attrib.pop("mesh", None)
            geom.set("type", clipped_tie.get("type"))
            size = np.fromstring(clipped_tie.get("size"), sep=" ")
            size[0] = tie_half * MODEL_SCALE
            geom.set("size", array_to_string(size))
            geom.set("material", clipped_tie.get("material"))
    arena.asset.extend(source.asset)
    arena.worktable_body.append(track)
    parts = json.loads(source.root.find("./custom/text[@name='parts']").get("data"))
    for name in ("rail_return_visual_geom_names", "hook_geom_names", "eye_geom_names"):
        parts[name] = tuple(parts[name])
    parts["rail_return_visual_geom_names"] += station_visuals
    return parts


# ============================================================================
# 12 - WineRack (wine_rack): bottles and rack
# ============================================================================
# The task loads the fixed rack MJCF and bottle meshes on the common arena.

WINE_RACK_ROOT = Path(xml_path_completion("objects/shakebench/wine_rack"))


@lru_cache(maxsize=1)
def wine_rack_config():
    """Read the frozen scene manifest only when WineRack is requested."""
    return json.loads((WINE_RACK_ROOT / "COMMON_CONFIG.json").read_text(encoding="utf-8"))


def make_wine_rack_bottle(variant):
    """Build the WineRack glass bottle with its collision-derived filled inertia."""
    if variant != "wine_3":
        raise ValueError(f"unsupported wine_rack bottle variant {variant!r}")
    spec = UPRIGHT_ASSETS["wine_bottle"]
    obj = MujocoXMLObject(
        xml_path_completion(spec["asset"]),
        name="wine_bottle",
        joints=[dict(type="free", damping="0.0005")],
        obj_type="all",
        duplicate_collision_geoms=False,
    )
    _set_object_inertial(obj, spec["mass_kg"])
    return obj


def add_wine_rack_scene(arena):
    """Load the fixed two-slot rack and return collision/support geometry names."""
    source = MujocoXML(str(WINE_RACK_ROOT / "model.xml"))
    body = source.worldbody.find("./body[@name='wine_rack']")
    arena.asset.extend(source.asset)
    arena.worldbody.append(body)
    names = [
        geom.get("name")
        for geom in body.iter("geom")
        if int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1"))
    ]
    supports = {
        location: {
            rail: [name for name in names if name.startswith(f"wine_rack_{location}_{rail}_")]
            for rail in ("body", "neck")
        }
        for location in wine_rack_config()["physics"]["rack"]["slots"]
    }
    return names, supports


# ============================================================================
# Asset catalog: entries grouped by their first owning task; shared assets are registered only once.
# ============================================================================
# source: authored MJCF path or the object's physical-parameter record.
# builders: available factories; see task sections for signatures and return values, not interchangeable zero-arg calls.
# variants: supported task-specific versions. Counts include articulated parts, not scene instances.
# Use TASK_OBJECTS below for the complete asset set of any task, including references to shared entries.
OBJECT_CATALOG = {
    BRIDGE_TARGET_SURFACE_NAME: {"source": "arenas/shakebench_arena.xml", "builders": (add_tabletop_pad,)},
    "push_t_target_surface": {"source": "objects/shakebench/push_t/target.xml", "builders": (add_tabletop_pad,)},
    "edge_rescue_safe_surface": {
        "source": "objects/shakebench/edge_rescue/target.xml",
        "builders": (add_tabletop_pad,),
    },
    "pedestal_goal_surface": {
        "source": "objects/shakebench/ring_pedestal/goal_support_mesh.xml",
        "builders": (add_task_target,),
    },
    # 01 PickPlace: three graspable objects and a fixed bin; Upright also uses mug.
    "mug": {"source": OBJECTS["mug"]["asset"], "builders": (make_pick_place_object, make_upright_object)},
    "apple": {"source": OBJECTS["apple"]["asset"], "builders": (make_pick_place_object, add_edge_rescue_object)},
    "can": {"source": OBJECTS["can"]["asset"], "builders": (make_pick_place_object,)},
    "target_bin": {
        "source": "objects/shakebench/target_bin/model.xml",
        "builders": (make_target_container_geoms, make_target_bin),
    },
    # 02 Upright: bottle, serum box, and soup can; the shared mug is in group 01.
    "wine_bottle": {
        "source": UPRIGHT_ASSETS["wine_bottle"]["asset"],
        "builders": (make_upright_object, make_wine_rack_bottle),
        "variants": ("upright:wine_bottle", "wine_rack:wine_3"),
    },
    "boxed_drink": {
        "source": UPRIGHT_ASSETS["boxed_drink"]["asset"],
        "builders": (make_upright_object,),
    },
    "tomato_soup_can": {
        "source": UPRIGHT_ASSETS["tomato_soup_can"]["asset"],
        "builders": (make_upright_object, add_edge_rescue_object),
    },
    # 03 CupTrap: five free-object variants and a paper cup; EdgeRescue also uses tennis_ball.
    "ping_pong": {"source": CUP_TRAP_OBJECT_PHYSICS_ASSETS["ping_pong"], "builders": (add_cup_trap_object,)},
    "egg": {"source": CUP_TRAP_OBJECT_PHYSICS_ASSETS["egg"], "builders": (add_cup_trap_object,)},
    "walnut_7": {"source": WALNUT_PHYSICS["asset"], "builders": (add_cup_trap_object,)},
    "tennis_ball": {
        "source": TENNIS_BALL_ASSET,
        "builders": (add_cup_trap_object, add_edge_rescue_object),
        "variants": ("cup_trap:model.xml", "edge_rescue:free_object.xml"),
    },
    "low_can": {"source": LOW_CAN_PHYSICS["asset"], "builders": (add_cup_trap_object,)},
    "paper_cup": {"source": CUP_ASSET, "builders": (make_cup_trap_cup,), "variants": ("cup_trap v1 only",)},
    # 05 RingOnPeg: two rings and a complete pedestal; PegPull also uses ring_pedestal.
    "large_ring": {"source": "objects/shakebench/rings/large.xml", "builders": (make_ring,)},
    "small_ring": {"source": "objects/shakebench/rings/small.xml", "builders": (make_ring,)},
    "ring_pedestal": {
        "source": "objects/shakebench/ring_pedestal/model.xml",
        "builders": (add_ring_pedestal,),
        "variants": ("free", "fixed"),
    },
    # 06 PegPull and 13 PegPush share the pedestal in group 05.
    "hook_tool": {"source": "objects/shakebench/hook_return/model.xml", "builders": (add_hook_tool,)},
    "u_pusher": {"source": "objects/shakebench/peg_push/model.xml", "builders": (add_u_pusher,)},
    # 07 PushT: a pushable T-shaped block.
    "tee": {"source": "objects/shakebench/push_t/model.xml", "builders": (make_tee,)},
    # 08 StackBlocks: three colored blocks using plain geometry.
    "blue_block": {
        "source": "objects/shakebench/stack_blocks/blue.xml",
        "builders": (make_stack_blocks,),
        "variants": ("plain",),
    },
    "green_block": {
        "source": "objects/shakebench/stack_blocks/green.xml",
        "builders": (make_stack_blocks,),
        "variants": ("plain",),
    },
    "yellow_block": {
        "source": "objects/shakebench/stack_blocks/yellow.xml",
        "builders": (make_stack_blocks,),
        "variants": ("plain",),
    },
    # 09 StackBridge: fixed support, movable cube, and arch.
    "bridge_fixed_cube": {"source": "objects/shakebench/stack_bridge/model.xml", "builders": (add_stack_bridge,)},
    "bridge_movable_cube": {"source": "objects/shakebench/stack_bridge/model.xml", "builders": (add_stack_bridge,)},
    "bridge_arch": {
        "source": "objects/shakebench/stack_bridge/arch.xml",
        "builders": (add_stack_bridge,),
        "variants": ("half-annular v3",),
    },
    # 10 PanelOperation: panel and three articulated components, all created by the panel factory.
    "control_panel": {"source": PANEL_ASSET, "builders": (add_control_panel,)},
    "panel_knob": {
        "source": PANEL_ASSET + "#panel_knob",
        "builders": (add_control_panel,),
        "dynamics": SwitchComponent,
    },
    "panel_lever": {"source": PANEL_ASSET + "#panel_lever", "builders": (add_control_panel,)},
    "panel_button": {
        "source": PANEL_ASSET + "#panel_button",
        "builders": (add_control_panel,),
        "dynamics": SwitchComponent,
    },
    # 11 RailReturn: track and train components, all created by the assembly factory.
    "rail_station_detent": {
        "source": "objects/shakebench/rail_return/detent.xml",
        "builders": (add_rail_return_assembly,),
    },
    "rail_track": {"source": "objects/shakebench/rail_return/model.xml", "builders": (add_rail_return_assembly,)},
    "locomotive": {"source": "objects/shakebench/rail_return/model.xml", "builders": (add_rail_return_assembly,)},
    "wagon": {"source": "objects/shakebench/rail_return/model.xml", "builders": (add_rail_return_assembly,)},
    "rail_coupler": {"source": "objects/shakebench/rail_return/model.xml", "builders": (add_rail_return_assembly,)},
    "rail_wheels": {"source": "objects/shakebench/rail_return/model.xml", "builders": (add_rail_return_assembly,)},
    "rail_rear_buffer": {"source": "objects/shakebench/rail_return/model.xml", "builders": (add_rail_return_assembly,)},
    # 12 WineRack: the glass bottle is shared with Upright.
    "wine_rack": {
        "source": "objects/shakebench/wine_rack/model.xml",
        "builders": (add_wine_rack_scene,),
        "variants": ("two-slot rack",),
    },
}

# ============================================================================
# Task index: complete supported asset sets, including shared entries.
# ============================================================================
# Example: [OBJECT_CATALOG[object_id] for object_id in TASK_OBJECTS["upright"]]
# CupTrap v2 omits the cup; panel and rail components are built together, not by calling the factory for every entry.
TASK_OBJECTS = {
    # 01 Pick and place: one of three objects plus a fixed target bin.
    "pick_place": ("mug", "apple", "can", "target_bin"),
    # 02 Upright: one of four free objects.
    "upright": ("mug", "wine_bottle", "boxed_drink", "tomato_soup_can"),
    # 03 Capture: one of five objects; the paper cup is present only in v1.
    "cup_trap": ("ping_pong", "egg", "tennis_ball", "low_can", "walnut_7", "paper_cup"),
    # 04 Edge rescue: three current object variants.
    "edge_rescue": ("tennis_ball", "tomato_soup_can", "apple", "edge_rescue_safe_surface"),
    # 05 Ring stacking: two rings and a fixed or free pedestal.
    "ring_on_peg": ("large_ring", "small_ring", "ring_pedestal"),
    # 06 Hook retrieval and 13 forward pushing use different tools with the same free pedestal.
    "peg_pull": ("hook_tool", "ring_pedestal", "pedestal_goal_surface"),
    "peg_push": ("u_pusher", "ring_pedestal", "pedestal_goal_surface"),
    # 07 Pushing: one T-shaped block and a flush target pad.
    "push_t": ("tee", "push_t_target_surface"),
    # 08 Block stacking: three free blocks in different colors.
    "stack_blocks": ("blue_block", "green_block", "yellow_block"),
    # 09 Bridge building: one fixed support and two free parts.
    "stack_bridge": ("bridge_fixed_cube", "bridge_movable_cube", "bridge_arch", BRIDGE_TARGET_SURFACE_NAME),
    # 10 Panel operation: one panel with a knob, lever, and button.
    "panel_operation": ("control_panel", "panel_knob", "panel_lever", "panel_button"),
    # 11 Towing: one track assembly with locomotive, wagon, and passive coupler components.
    "rail_return": (
        "rail_track",
        "locomotive",
        "wagon",
        "rail_coupler",
        "rail_wheels",
        "rail_rear_buffer",
        "rail_station_detent",
    ),
    # 12 Rack placement: glass wine bottle and two-slot rack, loaded with the frozen scene.
    "wine_rack": ("wine_bottle", "wine_rack"),
}


# ============================================================================
# Public exports follow the task order above; existing constant names and function interfaces are preserved.
# ============================================================================
__all__ = [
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
    # Catalog and task index
    "OBJECT_CATALOG",
    "TASK_OBJECTS",
    # 01 PickPlace
    "DEFAULT_OBJECT_ID",
    "OBJECTS",
    "OBJECT_SUPPORT",
    "make_pick_place_object",
    "make_target_container_geoms",
    "make_target_bin",
    "make_target_tray_geoms",
    "TARGET_SURFACE_SLIDING_MU",
    "BRIDGE_TARGET_SURFACE_NAME",
    "add_tabletop_pad",
    "add_task_target",
    "TARGET_CONTAINER_CENTER_XY_M",
    "TARGET_CONTAINER_INNER_XY_M",
    "TARGET_CONTAINER_WALL_THICKNESS_M",
    "TARGET_CONTAINER_OUTER_XY_M",
    "TARGET_CONTAINER_WALL_HEIGHT_M",
    "TARGET_CONTAINER_BOTTOM_THICKNESS_M",
    "CANONICAL_TARGET_CONTAINER",
    # 02 Upright
    "UPRIGHT_ASSETS",
    "make_upright_object",
    # 03 CupTrap
    "add_cup_trap_object",
    "make_cup_trap_cup",
    "CUP_TRAP_OBJECT_PHYSICS_ASSETS",
    "CUP_TRAP_OBJECT_PHYSICS",
    "CUP_TRAP_VARIANTS",
    "BALL_RADIUS_M",
    "TENNIS_BALL_PHYSICS_ASSET",
    "TENNIS_BALL_PHYSICS",
    "LOW_CAN_PHYSICS_ASSET",
    "LOW_CAN_PHYSICS",
    "CUP_ASSET",
    "TENNIS_BALL_ASSET",
    "CUP_INNER_RADIUS_M",
    "CUP_HEIGHT_M",
    "CUP_FLOOR_M",
    "CUP_FLOOR_RADIUS_M",
    "CUP_BASE_Z_M",
    # 04 EdgeRescue
    "EDGE_RESCUE_VARIANTS",
    "add_edge_rescue_object",
    "edge_rescue_variant_spec",
    # 05 RingOnPeg / PegPull shared pedestal
    "RINGS",
    "RING_HALF_HEIGHT_M",
    "RING_SEGMENTS",
    "BOARD_HEIGHT_M",
    "BOARD_RADIUS_M",
    "PEG_HEAD_RADIUS_M",
    "PEG_HEIGHT_M",
    "PEG_MASS_KG",
    "PEG_RADIUS_M",
    "PEG_TOP_RADIUS_M",
    "add_ring_pedestal",
    "add_ring_peg",
    "make_ring",
    # 06 PegPull
    "GRASP_LOCAL_M",
    "GRIP_HALF_SIZE_M",
    "HOOK_RADIUS_M",
    "TOOL_MASS_KG",
    "WIRE_RADIUS_M",
    "add_hook_tool",
    "add_u_pusher",
    "resting_tool_pose",
    "tool_segments",
    "u_pusher_clearance_xy",
    # 07 PushT
    "CONTOUR_SAMPLE_SPACING_M",
    "DECAL_MARGIN_M",
    "DECAL_RECTANGLES",
    "HALF_HEIGHT_M",
    "OUTLINE",
    "coverage",
    "inside_decal",
    "make_tee",
    "projected_geometry",
    # 08 StackBlocks
    "BLOCK_DENSITY_KG_M3",
    "stack_parts",
    "make_stack_blocks",
    # 09 StackBridge
    "add_stack_bridge",
    # 10 PanelOperation
    "SwitchComponent",
    "advance_switch",
    "PANEL_ASSET",
    "add_control_panel",
    # 11 RailReturn
    "MODEL_SCALE",
    "DESIGN_TRAIN_HALF_LENGTH_M",
    "COUPLER_PULL_SEPARATION_M",
    "INITIAL_SEPARATION_M",
    "MAX_COUPLER_SEPARATION_M",
    "MIN_COUPLER_SEPARATION_M",
    "WAGON_HALF_LENGTH_M",
    "WAGON_MASS_RATIO",
    "WAGON_WHEEL_NAMES",
    "RAIL_X_M",
    "RAIL_HALF_LENGTH_M",
    "TRAIN_CENTER_HEIGHT_M",
    "TARGET_HALF_WIDTH_M",
    "REAR_STOP_DEPTH_M",
    "DETENT_SEAT_HALF_WIDTH_M",
    "add_rail_return_assembly",
    # 12 WineRack
    "WINE_RACK_ROOT",
    "make_wine_rack_bottle",
    "add_wine_rack_scene",
    "wine_rack_config",
]
