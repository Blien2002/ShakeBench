"""Rescue a free object before vibration carries it off a finite tabletop.

The object has six unconstrained degrees of freedom. Only reset writes its pose;
there are no object actuators, guide joints, walls, or scripted external forces.
"""

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.environments.base import ShakeBenchTask
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.scene.config import configure_scene_rendering
from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.sensors.providers import POLICY_FIELD_CONTRACT
from shakebench.tasks.edge_rescue_criteria import HOLD_DURATION_S as HOLD_DURATION_S
from shakebench.tasks.edge_rescue_criteria import MIN_SAFE_PROJECTION_FRACTION as MIN_SAFE_PROJECTION_FRACTION
from shakebench.tasks.edge_rescue_criteria import edge_rescue_success_criteria
from shakebench.tasks.edge_rescue_geometry import mesh_projected_area_fraction, projected_area_fraction
from shakebench.tasks.privilege import assert_policy_observation_is_clean
from shakebench.tasks.registry import TaskDefinition, register_state_loader, register_task

STATE_SCHEMA = "shakebench.edge_rescue.states"
TASK_VERSION = 6
TABLE_HALF_XY_M = np.array([0.325, 0.30])
# Half of the sampled workspace-centroid shift, as selected by the user.
SAFE_CENTER_XY_M = np.array([-0.095, 0.0])
LEGACY_SAFE_CENTER_XY_M = np.array([-0.06, 0.0])
SAFE_HALF_XY_M = np.array([0.10, 0.10])
SPEED_LIMIT_M_S = 0.035
ANGULAR_SPEED_LIMIT_RAD_S = 1.0
RELEASE_DISTANCE_M = 0.10
FALL_CLEARANCE_M = 0.005
EDGES = ("near", "left", "right", "far")
DEFAULT_EDGES = EDGES[:3]
V3_VARIANTS = ("tennis_ball", "thermos_side", "boxed_drink")
CURRENT_VARIANTS = ("tennis_ball", "thermos_side", "tomato")
# Fixed Panda/table IK passed at x=-0.02; keep 2 cm inside that limit, including edge-gap extremes.
OPERABLE_SIDE_X_RANGE_M = (-0.20, -0.04)
REMOTE_SIDE_X_RANGE_M = (-0.06, OPERABLE_SIDE_X_RANGE_M[1])
# The outer contact, lowered approach and tilted wrist must all fit the fixed Panda workspace.
LEGACY_FAR_REACHABLE_X_RANGES_M = {"tennis_ball": (0.07, 0.10), "thermos_side": (0.06, 0.08), "tomato": (0.07, 0.10)}
FAR_REACHABLE_X_RANGES_M = {
    variant: tuple(round(SAFE_CENTER_XY_M[0] + offset, 6) for offset in offsets)
    for variant, offsets in {"tennis_ball": (0.13, 0.16), "thermos_side": (0.12, 0.14), "tomato": (0.13, 0.16)}.items()
}
FAR_REACHABLE_Y_RANGE_M = (-0.05, 0.05)
VARIANTS = {
    "potted_meat_can": {"source_id": "010_potted_meat_can", "table_mu": 0.12, "mechanism": "sliding"},
    "tomato_soup_can": {"source_id": "005_tomato_soup_can", "table_mu": 0.25, "mechanism": "sideways rolling"},
    "sugar_box": {"source_id": "004_sugar_box", "table_mu": 0.35, "mechanism": "upright toppling"},
    "tennis_ball": {"source_id": "dm_control/tennis_ball", "asset": "tennis_ball", "mechanism": "spherical rolling"},
    "thermos_side": {"source_id": "robocasa/thermos/thermos_4", "asset": "thermos", "mechanism": "sideways rolling"},
    "tomato": {
        "source_id": "robocasa/objaverse/tomato/tomato_0",
        "asset": "tomato",
        "mechanism": "irregular rigid-body rolling",
    },
    "boxed_drink": {
        "source_id": "robocasa/objaverse/boxed_drink/boxed_drink_0",
        "asset": "boxed_drink",
        "mechanism": "upright toppling candidate",
    },
}


def safe_center_xy_m(state):
    """Saved v1-v5 records keep their original target and geometry."""
    return SAFE_CENTER_XY_M if state.get("task", {}).get("version", TASK_VERSION) >= 6 else LEGACY_SAFE_CENTER_XY_M


@lru_cache(maxsize=None)
def variant_spec(variant):
    """Read source YCB primitives or the explicitly documented packaged collision approximation."""
    source_id = VARIANTS[variant]["source_id"]
    if "asset" in VARIANTS[variant]:
        root = Path(xml_path_completion("objects/edge_rescue/" + VARIANTS[variant]["asset"]))
        physics = json.loads((root / "physics.json").read_text())
        body = ET.parse(root / "model.xml").getroot().find("./worldbody/body")
        collision = body.find("geom[@name='collision_0']")
        geometry = {}
        if physics.get("bounds_kind") == "mesh":
            with np.load(root / physics["collision_envelope_asset"]) as envelope:
                geometry = {key: envelope[key] for key in ("vertices", "planes")}
        return {
            "kind": physics.get("bounds_kind", collision.get("type")),
            "size": (
                np.array(physics["collision_size_m"]) / 2
                if "bounds_kind" in physics
                else np.fromstring(collision.get("size"), sep=" ")
            ),
            "mass_kg": physics["mass_kg"],
            "physics": physics,
            "root": root,
            "source_id": source_id,
            **geometry,
        }
    root = Path(xml_path_completion("objects/edge_rescue_ycb"))
    body = ET.parse(root / "source" / f"body_{source_id}.xml").getroot()
    collision = body.find("geom[@class='ycb_col']")
    visual = body.find("geom[@class='ycb_viz']")
    if collision is None or visual is None or collision.get("type") not in {"box", "cylinder"}:
        raise ValueError(f"unsupported source geometry for {variant}")
    return {
        "kind": collision.get("type"),
        "size": np.fromstring(collision.get("size"), sep=" "),
        "mass_kg": float(collision.get("mass")),
        "collision": dict(collision.attrib),
        "visual": dict(visual.attrib),
        "root": root,
        "source_id": source_id,
    }


def default_state(variant="tennis_ball"):
    """Explicit development state; gap is footprint clearance from the edge."""
    spec = variant_spec(variant)
    contact = spec.get("physics", {}).get("contact", {})
    state = {
        "state_id": "edge-rescue-000",
        "task": {
            "task_type": "edge_rescue",
            "version": TASK_VERSION if variant in CURRENT_VARIANTS else 3 if variant in V3_VARIANTS else 2,
        },
        "edge": "left",
        "edge_gap_m": 0.015,
        "edge_offset_m": -0.13,
        "variant": variant,
        "mass_kg": spec["mass_kg"],
        "sliding_friction": contact.get("sliding_friction", VARIANTS[variant].get("table_mu")),
        "rolling_friction_m": contact.get("rolling_friction_m", 0.0001),
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }
    if variant == "thermos_side":
        state.update(yaw_rad=0.0, roll_rad=0.0)
    elif variant == "tomato":
        state["yaw_rad"] = 0.0
    return state


def validate_state(state):
    if not isinstance(state, Mapping):
        raise ValueError("edge_rescue state fields must match task version")
    required = set(default_state())
    far_start = state.get("start_region") == "far_reachable"
    if far_start:
        required -= {"edge", "edge_gap_m", "edge_offset_m"}
        required |= {"start_region", "start_xy_m"}
    angles = {"yaw_rad", "roll_rad"}
    if not required <= set(state) or set(state) - required - {"split"} - angles:
        raise ValueError("edge_rescue state fields must match task version")
    if (
        state["task"]
        not in tuple({"task_type": "edge_rescue", "version": version} for version in (1, 2, 3, 4, 5, TASK_VERSION))
        or type(state["task"]["version"]) is not int
    ):
        raise ValueError("expected edge_rescue task version 1, 2, 3, 4, 5 or 6")
    if not isinstance(state["state_id"], str) or not state["state_id"].strip():
        raise ValueError("state_id must be nonempty")
    if Path(state["state_id"]).name != state["state_id"] or state["state_id"] in {".", ".."}:
        raise ValueError("state_id must be a filename")
    if "split" in state and state["split"] not in ("train", "eval"):
        raise ValueError("split must be train or eval")
    edge = state.get("edge")
    if (
        (not far_start and edge not in EDGES)
        or not isinstance(state["variant"], str)
        or state["variant"] not in VARIANTS
    ):
        raise ValueError("unsupported edge or variant")
    if far_start and state["task"]["version"] < 5:
        raise ValueError("far_reachable starts require task version 5")
    if edge == "far" and state["task"]["version"] == 1:
        raise ValueError("far-edge starts require task version 2")
    if state["task"]["version"] >= 3:
        allowed = V3_VARIANTS if state["task"]["version"] == 3 else CURRENT_VARIANTS
        if state["variant"] not in allowed:
            raise ValueError(f"version {state['task']['version']} supports only {allowed}")
        if edge == "far":
            raise ValueError("the far edge has no operable starts for the fixed Panda/table layout")
    orientation_fields = set()
    if state["variant"] == "thermos_side" and state["task"]["version"] >= 2:
        orientation_fields = angles
    elif state["variant"] == "tomato":
        if state["task"]["version"] < 4:
            raise ValueError("tomato requires task version 4 or newer")
        orientation_fields = {"yaw_rad"}
    if angles & set(state) != orientation_fields:
        raise ValueError(f"{state['variant']} orientation fields must be {sorted(orientation_fields)}")
    result = deepcopy(dict(state))
    if far_start:
        xy = state["start_xy_m"]
        ranges = FAR_REACHABLE_X_RANGES_M if state["task"]["version"] >= 6 else LEGACY_FAR_REACHABLE_X_RANGES_M
        bounds = (ranges[state["variant"]], FAR_REACHABLE_Y_RANGE_M)
        if (
            not isinstance(xy, (list, tuple))
            or len(xy) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or not low <= value <= high
                for value, (low, high) in zip(xy, bounds)
            )
        ):
            raise ValueError(f"far_reachable start_xy_m must be finite inside {bounds}")
        result["start_xy_m"] = [float(value) for value in xy]
    for key, low, high in (
        ("edge_gap_m", 0.001, 0.065),
        ("edge_offset_m", -0.20, 0.16),
        ("mass_kg", 0.04, 1.0),
        ("sliding_friction", 0.015, 0.4),
        ("rolling_friction_m", 0.0, 0.002),
        ("t0_s", 0.0, float("inf")),
    ):
        if far_start and key in {"edge_gap_m", "edge_offset_m"}:
            continue
        value = state[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be finite in [{low}, {high}]")
        result[key] = float(value)
    for key in orientation_fields:
        value = state[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 0 <= value < 2 * np.pi
        ):
            raise ValueError(f"{key} must be finite in [0, 2*pi)")
        result[key] = float(value)
    if state["task"]["version"] == 1 and edge in ("left", "right") and result["edge_offset_m"] > -0.06:
        raise ValueError("side-edge starts require x <= -0.06 m for Panda reach")
    if (
        state["task"]["version"] >= 3
        and edge in ("left", "right")
        and not OPERABLE_SIDE_X_RANGE_M[0] <= result["edge_offset_m"] <= OPERABLE_SIDE_X_RANGE_M[1]
    ):
        raise ValueError(f"side-edge x must be inside the calibrated operable range {OPERABLE_SIDE_X_RANGE_M}")
    for key in ("excitation_seed", "imu_seed"):
        if type(state[key]) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"{key} must be an integer in [0, 2**32)")
    return result


def sample_state(
    rng,
    *,
    split="train",
    state_id="edge-rescue-sampled",
    edge=None,
    variant="tennis_ball",
    gap=None,
    remote_side=False,
    far_reachable=False,
):
    """Sample edge starts, or a reachable region beyond the safe zone for inward return strokes."""
    if far_reachable and (edge is not None or remote_side or gap is not None or variant not in CURRENT_VARIANTS):
        raise ValueError("far_reachable requires a selected variant without edge-gap or remote-side overrides")
    edge = str(rng.choice(("left", "right") if remote_side else DEFAULT_EDGES)) if edge is None else edge
    if remote_side and (edge not in ("left", "right") or variant not in CURRENT_VARIANTS):
        raise ValueError("remote_side requires a selected variant on the left or right edge")
    side_range = (
        REMOTE_SIDE_X_RANGE_M
        if remote_side
        else OPERABLE_SIDE_X_RANGE_M if variant in CURRENT_VARIANTS else (-0.20, -0.06)
    )
    state = {
        **default_state(variant),
        "state_id": state_id,
        "split": split,
        "edge": edge,
        "variant": variant,
        "edge_gap_m": float(rng.uniform(0.008, 0.045) if gap is None else gap),
        "edge_offset_m": float(rng.uniform(-0.16, 0.16) if edge in ("near", "far") else rng.uniform(*side_range)),
        "excitation_seed": int(rng.integers(2**32)),
        "imu_seed": int(rng.integers(2**32)),
    }
    if variant == "thermos_side":
        state.update(yaw_rad=float(rng.uniform(0, 2 * np.pi)), roll_rad=float(rng.uniform(0, 2 * np.pi)))
    elif variant == "tomato":
        state["yaw_rad"] = float(rng.uniform(0, 2 * np.pi))
    if far_reachable:
        for key in ("edge", "edge_gap_m", "edge_offset_m"):
            state.pop(key)
        state.update(
            start_region="far_reachable",
            start_xy_m=[
                float(rng.uniform(*FAR_REACHABLE_X_RANGES_M[variant])),
                float(rng.uniform(*FAR_REACHABLE_Y_RANGE_M)),
            ],
        )
    return validate_state(state)


def start_pose(state):
    """Place the complete native footprint inside the edge, at rest and without overhang."""
    edge, variant = state.get("edge", "far"), state["variant"]
    near = edge in ("near", "far")
    if variant in {"tomato_soup_can", "thermos_side"}:
        quat = [np.sqrt(0.5), np.sqrt(0.5), 0, 0] if near else [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    elif variant == "potted_meat_can":
        # Lay the largest face down, with its long side parallel to the selected edge.
        quat = [0.5, 0.5, 0.5, 0.5] if near else [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    elif variant == "boxed_drink":
        quat = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)] if near else [1, 0, 0, 0]
    else:
        quat = [1, 0, 0, 0] if near else [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    if variant == "tomato":
        yaw = state["yaw_rad"] / 2
        quat = [np.cos(yaw), 0, 0, np.sin(yaw)]
    if variant == "thermos_side" and state["task"]["version"] >= 2:
        yaw, roll = state["yaw_rad"] / 2, state["roll_rad"] / 2
        rotated, quat = np.empty(4), np.asarray(quat, dtype=float)
        mujoco.mju_mulQuat(rotated, np.array([np.cos(yaw), 0, 0, np.sin(yaw)]), quat)
        mujoco.mju_mulQuat(quat, rotated, np.array([np.cos(roll), 0, 0, np.sin(roll)]))
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=float))
    extent = object_extents(variant, matrix.reshape(3, 3))
    if state.get("start_region") == "far_reachable":
        return np.r_[state["start_xy_m"], extent[2] + 0.0003], quat
    gap, offset = state["edge_gap_m"], state["edge_offset_m"]
    if near:
        xy = [(-1 if edge == "near" else 1) * (TABLE_HALF_XY_M[0] - extent[0] - gap), offset]
    else:
        xy = [offset, (-1 if edge == "left" else 1) * (TABLE_HALF_XY_M[1] - extent[1] - gap)]
    return np.r_[xy, extent[2] + 0.0003], quat


def load_states(payload):
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
    ):
        raise ValueError("unsupported edge_rescue schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("states must be nonempty")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class EdgeRescue(ShakeBenchTask):
    """Contact-only rescue with irreversible falls and released stability verification."""

    def __init__(
        self,
        robots="Panda",
        *,
        task_state=None,
        success_purpose="evaluation",
        physics_profile="official",
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        use_object_obs=True,
        controller_configs=None,
        **kwargs,
    ):
        self.task_state = validate_state(default_state() if task_state is None else task_state)
        edge_rescue_success_criteria(self.task_state, purpose=success_purpose)
        self._success_purpose = success_purpose
        self._init_worktable(self.task_state, physics_profile, geometry_profile, vibration, imu_mode, imu_seed)
        self.use_object_obs = use_object_obs
        self.reset_task_metrics()
        self._init_robosuite(robots, controller_configs, self.task_state, kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos = np.asarray(self.geometry_profile["initial_joint_qpos_rad"])
        robot.robot_model.set_base_xpos(self.geometry_profile["robot_base_pos_m"])
        self.robot_base_body_name = robot.robot_model.root_body
        self.gripper_body_name = robot.robot_model.eef_name["right"]
        if type(robot.gripper["right"]).__name__ != "PandaGripper":
            raise ValueError("EdgeRescue requires PandaGripper")
        self.arena = ShakeBenchArena(
            table_offset=self.geometry_profile["table_top_pos_m"],
            isolator_config=self.physics_profile.isolator_config(),
            worktable_mount=self.worktable_mount,
            scene_config=self.scene_path,
        )
        self.worktable_body_name = self.arena.worktable_body_name
        self.arena.worldbody.append(
            ET.parse(xml_path_completion(self.geometry_profile["robot_support_mjcf"]))
            .getroot()
            .find("./worldbody/body[@name='robot_support']")
        )
        # Match Push-T's matte micro-speckled decal while retaining the green safe-zone colour.
        ET.SubElement(
            self.arena.asset,
            "texture",
            name="edge_rescue_safe_zone_grain",
            type="2d",
            builtin="flat",
            width="128",
            height="128",
            rgb1="0.15 0.6 0.34",
            mark="random",
            markrgb="0.22 0.67 0.41",
            random="0.2",
        )
        ET.SubElement(
            self.arena.asset,
            "material",
            name="edge_rescue_safe_zone_matte",
            texture="edge_rescue_safe_zone_grain",
            texrepeat="8 8",
            texuniform="true",
            rgba="1 1 1 1",
            emission="0",
            specular="0.04",
            shininess="0.08",
        )
        # Non-colliding decal: no lip, containment wall, or hidden stabilizing force.
        ET.SubElement(
            self.arena.worktable_body,
            "geom",
            name="edge_rescue_safe_zone",
            type="box",
            pos=array_to_string([*safe_center_xy_m(self.task_state), self.arena.table_half_size[2] + 0.0001]),
            size=array_to_string([*SAFE_HALF_XY_M, 0.0001]),
            material="edge_rescue_safe_zone_matte",
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )
        body = ET.SubElement(self.arena.worldbody, "body", name="edge_rescue_object", pos="0 0 0.4")
        ET.SubElement(body, "freejoint", name="edge_rescue_free")
        spec = variant_spec(self.task_state["variant"])
        if "physics" in spec:
            source = ET.parse(spec["root"] / "model.xml").getroot()
            for asset in source.find("asset"):
                if asset.get("file"):
                    asset.set("file", str((spec["root"] / asset.get("file")).resolve()))
                self.arena.asset.append(asset)
            for child in source.find("./worldbody/body"):
                if child.tag == "freejoint":
                    continue
                if child.tag == "inertial":
                    ratio = self.task_state["mass_kg"] / spec["mass_kg"]
                    child.set("mass", str(self.task_state["mass_kg"]))
                    child.set(
                        "diaginertia", array_to_string(np.array(spec["physics"]["principal_inertia_kg_m2"]) * ratio)
                    )
                elif child.tag == "geom":
                    name = child.get("name", "")
                    if name.startswith("collision_"):
                        suffix = "" if name == "collision_0" else name.removeprefix("collision")
                        child.set("name", "edge_rescue_collision" + suffix)
                    else:
                        child.set("name", "edge_rescue_visual")
                body.append(child)
            if body.find("geom[@name='edge_rescue_visual']") is None:
                visual = deepcopy(body.find("geom[@name='edge_rescue_collision']"))
                visual.attrib.update(name="edge_rescue_visual", mass="0", group="1", contype="0", conaffinity="0")
                body.append(visual)
        else:
            name = spec["source_id"]
            ET.SubElement(
                self.arena.asset, "mesh", name="edge_rescue_mesh", file=str(spec["root"] / "meshes" / f"{name}.msh")
            )
            ET.SubElement(
                self.arena.asset,
                "texture",
                name="edge_rescue_texture",
                type="2d",
                file=str(spec["root"] / "textures" / f"{name}.png"),
            )
            ET.SubElement(self.arena.asset, "material", name="edge_rescue_material", texture="edge_rescue_texture")
            collision = {key: value for key, value in spec["collision"].items() if key not in {"class", "pos", "mass"}}
            ET.SubElement(
                body,
                "geom",
                name="edge_rescue_collision",
                pos="0 0 0",
                mass=str(self.task_state["mass_kg"]),
                group="0",
                **collision,
            )
            visual = {
                key: value
                for key, value in spec["visual"].items()
                if key not in {"class", "mesh", "material", "pos", "euler", "size"}
            }
            visual_offset = np.fromstring(spec["visual"].get("pos", "0 0 0"), sep=" ") - np.fromstring(
                spec["collision"].get("pos", "0 0 0"), sep=" "
            )
            quat = np.zeros(4)
            mujoco.mju_euler2Quat(quat, np.fromstring(spec["visual"].get("euler", "0 0 0"), sep=" "), "xyz")
            ET.SubElement(
                body,
                "geom",
                name="edge_rescue_visual",
                type="mesh",
                mesh="edge_rescue_mesh",
                material="edge_rescue_material",
                pos=array_to_string(visual_offset),
                quat=array_to_string(quat),
                mass="0",
                group="1",
                contype="0",
                conaffinity="0",
                **visual,
            )
        self.model = ManipulationTask(self.arena, [robot.robot_model])
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        attrs = self.physics_profile.pair_attributes(self.task_state["sliding_friction"])
        mu = self.task_state["sliding_friction"]
        rolling = self.task_state["rolling_friction_m"]
        contact = spec.get("physics", {}).get("contact", {})
        torsion = contact.get("torsional_friction_m", 0.001)
        attrs.update(condim="6", friction=f"{mu} {mu} {torsion} {rolling} {rolling}")
        for key in ("solref", "solimp"):
            if key in contact:
                attrs[key] = array_to_string(contact[key])
        for collision in body.findall("geom"):
            if not collision.get("name", "").startswith("edge_rescue_collision"):
                continue
            name = collision.get("name")
            ET.SubElement(self.model.contact, "pair", geom1=name, geom2="table_collision", **attrs)
            for partner in robot.gripper["right"].contact_geoms:
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=name,
                    geom2=partner,
                    **self.physics_profile.pair_attributes(0.5, finger_contact=True),
                )

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.object_body_id = model.body_name2id("edge_rescue_object")
        self.table_body_id = model.body_name2id(self.worktable_body_name)
        joint = model.joint_name2id("edge_rescue_free")
        self.object_qpos_id = int(model._model.jnt_qposadr[joint])
        self.object_dof_id = int(model._model.jnt_dofadr[joint])
        self.object_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith("edge_rescue_collision")
        }
        self.table_geom_id = model.geom_name2id("table_collision")
        self.robot_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            data = self.sim.data._data
            self.sim.forward()
            rotation = data.xmat[self.table_body_id].reshape(3, 3)
            local, quat = start_pose(self.task_state)
            top = data.xpos[self.table_body_id] + rotation @ [0, 0, self.arena.table_half_size[2]]
            world_quat = np.empty(4)
            mujoco.mju_mulQuat(world_quat, data.xquat[self.table_body_id], np.asarray(quat, dtype=float))
            data.qpos[self.object_qpos_id : self.object_qpos_id + 7] = np.r_[top + rotation @ local, world_quat]
            data.qvel[self.object_dof_id : self.object_dof_id + 6] = 0
        self.sim.forward()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        self.reset_task_metrics()

    def reset_task_metrics(self):
        self._success = self._violation = False
        self._candidate_since = self._fall_time_s = None
        self._first_robot_contact_s = self._first_safe_s = None
        self._max_displacement_m = 0.0
        self._start_xy = start_pose(self.task_state)[0][:2]
        self._invalid = False
        self._conditions = {}

    def record_conditions(
        self,
        time_s,
        x,
        y,
        z,
        ex,
        ey,
        ez,
        speed,
        spin,
        supported,
        released,
        contact_robot=False,
        *,
        projection_fraction=None,
    ):
        """Shared CPU/device scorer; all dimensions and velocities are table-relative.

        A fall starts once the entire body is below the top plane by 5 mm.
        Overhang alone is still rescuable. Non-finite physics is invalid, not a fall.
        """
        finite = bool(np.isfinite([x, y, z, ex, ey, ez, speed, spin]).all())
        if self.safe_zone_rule == "projected_area_fraction":
            if projection_fraction is None:
                raise ValueError("projected-area scoring requires the projected area fraction")
            finite &= bool(np.isfinite(projection_fraction) and 0 <= projection_fraction <= 1)
        self._invalid |= not finite
        if not finite:
            self._success = False
            self._candidate_since = None
            return
        if contact_robot and self._first_robot_contact_s is None:
            self._first_robot_contact_s = float(time_s)
        fallen = z + ez < -FALL_CLEARANCE_M
        if fallen and self._fall_time_s is None:
            self._fall_time_s = float(time_s)
        self._violation |= fallen
        self._max_displacement_m = max(
            self._max_displacement_m, float(np.hypot(x - self._start_xy[0], y - self._start_xy[1]))
        )
        if self.safe_zone_rule == "projected_area_fraction":
            inside = bool(projection_fraction >= self.success_criteria["safe_projection_min_fraction"] - 1e-9)
        else:
            goal_extent = [0, 0] if self.safe_zone_rule == "object_center" else [ex, ey]
            inside = bool(
                np.all(np.abs(np.array([x, y]) - safe_center_xy_m(self.task_state)) + goal_extent <= SAFE_HALF_XY_M)
            )
        if inside and self._first_safe_s is None:
            self._first_safe_s = float(time_s)
        slow = speed <= SPEED_LIMIT_M_S and spin <= ANGULAR_SPEED_LIMIT_RAD_S
        ready = finite and inside and slow and supported and released and not self._violation
        if ready:
            if self._candidate_since is None:
                self._candidate_since = float(time_s)
            if time_s - self._candidate_since >= self.success_criteria["hold_duration_s"] - 1e-7:
                self._success = True
        else:
            self._candidate_since = None
        if self._violation or self._invalid:
            self._success = False
        self._conditions = dict(
            inside_safe_zone=inside,
            safe_projection_fraction=None if projection_fraction is None else float(projection_fraction),
            slow=bool(slow),
            supported=bool(supported),
            released=bool(released),
            position_m=[float(x), float(y), float(z)],
            speed_m_s=float(speed),
            spin_rad_s=float(spin),
            edge_clearance_m=float(np.min(TABLE_HALF_XY_M - np.abs([x, y]) - [ex, ey])),
            hold_elapsed_s=0.0 if self._candidate_since is None else float(time_s - self._candidate_since),
        )

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        model, data = self.sim.model._model, self.sim.data._data
        rotation = data.xmat[self.table_body_id].reshape(3, 3)
        top = data.xpos[self.table_body_id] + rotation @ [0, 0, self.arena.table_half_size[2]]
        position = data.xpos[self.object_body_id]
        local = rotation.T @ (position - top)
        relative_rotation = rotation.T @ data.xmat[self.object_body_id].reshape(3, 3)
        extent = object_extents(self.task_state["variant"], relative_rotation)
        v_obj, v_table = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, self.object_body_id, v_obj, 0)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, self.table_body_id, v_table, 0)
        speed = np.linalg.norm(
            v_obj[3:] - v_table[3:] - np.cross(v_table[:3], position - data.xpos[self.table_body_id])
        )
        spin = np.linalg.norm(v_obj[:3] - v_table[:3])
        supported, contact_robot = False, False
        for c in data.contact[: data.ncon]:
            if c.dist <= 0.001 and (c.geom1 in self.object_geom_ids or c.geom2 in self.object_geom_ids):
                supported |= c.geom1 == self.table_geom_id or c.geom2 == self.table_geom_id
                contact_robot |= c.geom1 in self.robot_geom_ids or c.geom2 in self.robot_geom_ids
        released = (
            not contact_robot
            and np.linalg.norm(data.site_xpos[self.robots[0].eef_site_id["right"]] - position) >= RELEASE_DISTANCE_M
        )
        fraction = (
            safe_projection_fraction(
                self.task_state["variant"], local, relative_rotation, center_xy_m=safe_center_xy_m(self.task_state)
            )
            if self.safe_zone_rule == "projected_area_fraction"
            else None
        )
        self.record_conditions(
            sample_time_s,
            *local,
            *extent,
            speed,
            spin,
            supported,
            released,
            contact_robot,
            projection_fraction=fraction,
        )

    def _get_observations(self, force_update=False):
        obs = super()._get_observations(force_update=force_update)
        obs.update(self.table_imu_provider.observation(self.sim))
        assert_policy_observation_is_clean(obs)
        return obs

    @property
    def success_criteria(self):
        """Collection opts into its stricter target; direct use/evaluation keeps the historical goal."""
        return edge_rescue_success_criteria(self.task_state, purpose=getattr(self, "_success_purpose", "evaluation"))

    @property
    def safe_zone_rule(self):
        """Keep the saved v1/v2 footprint and center criteria."""
        return self.success_criteria["safe_zone_rule"]

    def observation_contract(self):
        contract = {key: dict(POLICY_FIELD_CONTRACT[key]) for key in self.table_imu_provider.policy_keys}
        for key, shape, units, frame in (
            ("robot0_joint_pos", (7,), "rad", "robot_base"),
            ("robot0_joint_vel", (7,), "rad/s", "robot_base"),
            ("robot0_gripper_qpos", (2,), "m", "gripper"),
            ("robot0_gripper_qvel", (2,), "m/s", "gripper"),
        ):
            contract[key] = {"shape": shape, "dtype": "float64", "units": units, "frame": frame}
        return {
            key: {
                **value,
                "time": "delayed acquisition window" if key.startswith("table_imu") else "current control step",
            }
            for key, value in contract.items()
        }

    def get_policy_task_context(self):
        return dict(
            task_type="edge_rescue",
            version=self.task_state["task"]["version"],
            scoreable=False,
            safe_center_xy_m=safe_center_xy_m(self.task_state).tolist(),
            safe_half_xy_m=SAFE_HALF_XY_M.tolist(),
            safe_zone_rule=self.safe_zone_rule,
            safe_projection_min_fraction=(self.success_criteria["safe_projection_min_fraction"]),
            safe_projection_geometry="table-normal task collision envelope",
            hold_duration_s=self.success_criteria["hold_duration_s"],
            success_criteria=self.success_criteria,
            speed_limit_m_s=SPEED_LIMIT_M_S,
            angular_speed_limit_rad_s=ANGULAR_SPEED_LIMIT_RAD_S,
            release_distance_m=RELEASE_DISTANCE_M,
            fall_clearance_m=FALL_CLEARANCE_M,
            motion_model="unactuated free rigid body",
            object_variant=self.task_state["variant"],
            start_region=self.task_state.get("start_region", "edge"),
        )

    def get_metrics(self):
        return {
            "success": {"passed": bool(self._success), "subconditions": deepcopy(self._conditions)},
            "task_rule_violation": bool(self._violation),
            "invalid_execution": bool(self._invalid),
            "first_robot_contact_s": self._first_robot_contact_s,
            "first_safe_s": self._first_safe_s,
            "fall_time_s": self._fall_time_s,
            "max_displacement_m": self._max_displacement_m,
        }

    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        return reward, bool(done or self._violation), info


def object_extents(variant, rotation):
    """Centred rotated collision bounds; mesh geometry retains its irregular shape."""
    spec = variant_spec(variant)
    rotation = np.asarray(rotation)
    if spec["kind"] == "mesh":
        return np.max(np.abs(spec["vertices"] @ rotation.T), axis=0)
    if spec["kind"] == "box":
        return np.abs(rotation) @ spec["size"]
    if spec["kind"] == "sphere":
        return np.full(3, spec["size"][0])
    radius, half = spec["size"]
    axis = np.clip(rotation[:, 2], -1, 1)
    return radius * np.sqrt(np.maximum(0, 1 - axis**2)) + half * np.abs(axis)


def object_support(variant, direction_body):
    """Support distance along a unit body-frame direction, for live rear-face contact."""
    spec = variant_spec(variant)
    direction = np.asarray(direction_body)
    if spec["kind"] == "mesh":
        return float(np.max(spec["vertices"] @ direction))
    if spec["kind"] == "box":
        return float(np.abs(direction) @ spec["size"])
    if spec["kind"] == "sphere":
        return float(spec["size"][0] * np.linalg.norm(direction))
    return float(spec["size"][0] * np.linalg.norm(direction[:2]) + spec["size"][1] * abs(direction[2]))


def safe_projection_fraction(variant, position, rotation, *, center_xy_m=SAFE_CENTER_XY_M):
    """Covered / whole projected area using the task's existing collision envelope."""
    position, rotation = np.asarray(position, dtype=float), np.asarray(rotation, dtype=float)
    if not np.isfinite(position).all() or not np.isfinite(rotation).all():
        return float("nan")
    spec = variant_spec(variant)
    if spec["kind"] == "mesh":
        return float(mesh_projected_area_fraction(spec["vertices"], position, rotation, center_xy_m, SAFE_HALF_XY_M))
    return float(
        projected_area_fraction(
            {"box": 0, "cylinder": 1, "sphere": 2}[spec["kind"]],
            spec["size"],
            position,
            rotation,
            center_xy_m,
            SAFE_HALF_XY_M,
        )
    )


register_task(
    "edge_rescue",
    TaskDefinition(
        env_factory=EdgeRescue,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": "edge_rescue." + state["variant"],
            "instruction": (
                f"Rescue the {state['variant'].replace('_', ' ')} "
                + (
                    "from the far side of the safe zone by pushing it back "
                    if state.get("start_region") == "far_reachable"
                    else "from the table edge by pushing it "
                )
                + (
                    "until at least two thirds of its tabletop projection is inside the green safe zone"
                    if state["task"]["version"] >= 3
                    else "into the green safe zone"
                )
                + ", then withdraw and keep it stable."
            ),
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
