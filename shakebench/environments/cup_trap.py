"""Catch a free ball, egg or low can with an inverted hollow cup.

Only reset writes object poses. Vibration, rolling, grasping and capture all use
ordinary contacts; neither object has an actuator, weld or trajectory driver.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.environments.base import ShakeBenchTask
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.scene.config import configure_scene_rendering
from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.sensors.providers import POLICY_FIELD_CONTRACT
from shakebench.tasks.privilege import assert_policy_observation_is_clean
from shakebench.tasks.registry import TaskDefinition, register_state_loader, register_task

STATE_SCHEMA = "shakebench.cup_trap.states"
OBJECT_PHYSICS_ASSET = "shakebench_cup_trap_object_physics.json"
OBJECT_PHYSICS = json.loads(Path(xml_path_completion(OBJECT_PHYSICS_ASSET)).read_text())
BALL_RADIUS_M = OBJECT_PHYSICS["variants"]["ping_pong"]["axes_m"][0]
TENNIS_BALL_PHYSICS_ASSET = "objects/edge_rescue/tennis_ball/physics.json"
TENNIS_BALL_PHYSICS = json.loads(Path(xml_path_completion(TENNIS_BALL_PHYSICS_ASSET)).read_text())
LOW_CAN_PHYSICS_ASSET = "objects/robocasa/canned_food/canned_food_19/physics.json"
LOW_CAN_PHYSICS = json.loads(Path(xml_path_completion(LOW_CAN_PHYSICS_ASSET)).read_text())
OBJECT_PHYSICS["variants"]["low_can"] = LOW_CAN_PHYSICS
OBJECT_VARIANTS = {
    "ping_pong": {
        "axes_m": (BALL_RADIUS_M,) * 3,
        "mass_kg": OBJECT_PHYSICS["variants"]["ping_pong"]["mass_kg"],
        "friction": OBJECT_PHYSICS["variants"]["ping_pong"]["contact"]["sliding_friction"],
        "rgba": "1.0 0.63 0.085 1",
        "name": "ball",
        "body_model": OBJECT_PHYSICS["variants"]["ping_pong"]["body_model"],
    },
    "egg": {
        "axes_m": tuple(OBJECT_PHYSICS["variants"]["egg"]["axes_m"]),
        "mass_kg": OBJECT_PHYSICS["variants"]["egg"]["mass_kg"],
        "friction": OBJECT_PHYSICS["variants"]["egg"]["contact"]["sliding_friction"],
        "rgba": "0.96 0.94 0.87 1",
        "name": "egg",
        "body_model": OBJECT_PHYSICS["variants"]["egg"]["body_model"],
    },
    "tennis_ball": {
        "axes_m": (TENNIS_BALL_PHYSICS["radius_m"],) * 3,
        "mass_kg": TENNIS_BALL_PHYSICS["mass_kg"],
        "friction": TENNIS_BALL_PHYSICS["contact"]["sliding_friction"],
        "rgba": "1 1 1 1",
        "name": "tennis ball",
        "body_model": "rigid sphere with literature inertia and reference-surface normal fit; felt and deformation unresolved",
    },
    "low_can": {
        "axes_m": tuple(LOW_CAN_PHYSICS["axes_m"]),
        "mass_kg": LOW_CAN_PHYSICS["mass_kg"],
        "friction": LOW_CAN_PHYSICS["contact"]["sliding_friction"],
        "rgba": "1 1 1 1",
        "name": "low can",
        "body_model": LOW_CAN_PHYSICS["body_model"],
    },
}
CUP_ASSET = "objects/robocasa/paper_cup/coffee_cup_4/model.xml"
TENNIS_BALL_ASSET = "objects/dm_control/tennis_ball/model.xml"
ASSET_INNER_RADIUS_M = 0.033174
ASSET_HEIGHT_M = 0.09841466
ASSET_FLOOR_M = 0.0043473
ASSET_FLOOR_RADIUS_M = 0.0207553
ASSET_BASE_Z_M = -0.0575
CAVITY_SLOPE = (ASSET_INNER_RADIUS_M - ASSET_FLOOR_RADIUS_M) / (ASSET_HEIGHT_M - ASSET_FLOOR_M)
CUP_SEGMENTS = 24
WALL_NORMALS = np.column_stack(
    (
        np.cos(np.arange(CUP_SEGMENTS) * 2 * np.pi / CUP_SEGMENTS),
        np.sin(np.arange(CUP_SEGMENTS) * 2 * np.pi / CUP_SEGMENTS),
    )
)
WALL_PLANES = np.column_stack((WALL_NORMALS, np.full(CUP_SEGMENTS, -CAVITY_SLOPE)))
HOLD_DURATION_S = 1.0
RELEASE_DISTANCE_M = 0.18
GEOMETRY_TOLERANCE_M = 0.001
CONTACT_TOLERANCE_M = 0.001
MAX_PENETRATION_M = 0.003
CUP_SPAWN_LOW_M = (-0.20, 0.10)
CUP_SPAWN_HIGH_M = (-0.08, 0.19)


def default_state(variant="ping_pong", *, cup_present=True):
    """Return a reproducible state; version 2 is the passive no-cup scene."""
    if not isinstance(variant, str) or variant not in OBJECT_VARIANTS:
        raise ValueError(f"unknown CupTrap variant: {variant!r}")
    if not isinstance(cup_present, bool):
        raise ValueError("cup_present must be boolean")
    spec = OBJECT_VARIANTS[variant]
    state = {
        "state_id": "cup-trap-000" if variant == "ping_pong" else f"cup-trap-{variant}-000",
        "task": {"task_type": "cup_trap", "version": 1},
        "ball_xy_m": [-0.10, -0.09],
        "cup_xy_m": [-0.14, 0.15],
        "ball_mass_kg": spec["mass_kg"],
        "ball_sliding_friction": spec["friction"],
        "ball_rolling_friction_m": (
            TENNIS_BALL_PHYSICS["contact"]["rolling_friction_m"]
            if variant == "tennis_ball"
            else OBJECT_PHYSICS["variants"][variant]["contact"]["rolling_friction_m"]
        ),
        "cup_inner_radius_m": 0.040,
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }
    if variant != "ping_pong":
        state["variant"] = variant
    if not cup_present:
        state["task"] = {"task_type": "cup_trap", "version": 2}
        state.pop("cup_xy_m")
        state.pop("cup_inner_radius_m")
        state["cup_present"] = False
    return state


def validate_state(state):
    """Validate legacy with-cup v1 states and explicit passive no-cup v2 states."""
    if not isinstance(state, Mapping):
        raise ValueError("cup_trap state must be a mapping")
    legacy_required = set(default_state())
    version = state.get("task", {}).get("version") if isinstance(state.get("task"), Mapping) else None
    if version == 1:
        required = legacy_required
        cup_present = True
        if "cup_present" in state:
            raise ValueError("cup presence is implicit in version 1; use version 2 for a no-cup scene")
    elif version == 2:
        required = (legacy_required - {"cup_xy_m", "cup_inner_radius_m"}) | {"cup_present"}
        cup_present = state.get("cup_present")
        if cup_present is not False:
            raise ValueError("cup_trap version 2 currently represents only the explicit no-cup scene")
    else:
        raise ValueError("expected cup_trap task version 1 (with cup) or version 2 (without cup)")
    if not required <= set(state) or set(state) - required - {"split", "variant"}:
        raise ValueError(f"cup_trap state fields do not match version {version}")
    variant = state.get("variant", "ping_pong")
    if not isinstance(variant, str) or variant not in OBJECT_VARIANTS:
        raise ValueError("variant must be ping_pong, egg, tennis_ball or low_can")
    if state["task"] != {"task_type": "cup_trap", "version": version} or type(state["task"]["version"]) is not int:
        raise ValueError("task identity disagrees with cup_trap state version")
    if not isinstance(state["state_id"], str) or not state["state_id"].strip():
        raise ValueError("state_id must be nonempty")
    if "split" in state and state["split"] not in {"train", "eval"}:
        raise ValueError("split must be train or eval")
    result = deepcopy(dict(state))
    # Preserve legacy ping-pong execution fingerprints and state assets.
    if variant == "ping_pong":
        result.pop("variant", None)
    numeric_fields = [
        ("ball_mass_kg", 0.001, 0.020 if variant == "ping_pong" else 0.100),
        ("ball_sliding_friction", 0.02, 1.0 if variant == "low_can" else 0.8),
        ("ball_rolling_friction_m", 0.0, 0.002 if variant == "tennis_ball" else 0.001),
        ("t0_s", 0, float("inf")),
    ]
    if cup_present:
        numeric_fields.append(("cup_inner_radius_m", 0.035, 0.042))
    for key, low, high in numeric_fields:
        value = state[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be finite in [{low}, {high}]")
        result[key] = float(value)
    bounding_radius = max(OBJECT_VARIANTS[variant]["axes_m"])
    if variant == "low_can":
        bounding_radius = np.linalg.norm(LOW_CAN_PHYSICS["support_vertices_m"], axis=1).max()
    if cup_present:
        minimum_mouth = bounding_radius * (np.sqrt(1 + CAVITY_SLOPE**2) + CAVITY_SLOPE) + GEOMETRY_TOLERANCE_M
        if result["cup_inner_radius_m"] < minimum_mouth:
            raise ValueError(f"cup mouth is too small to contain {variant}")
    positions = [("ball_xy_m", [-0.20, -0.18], [0.02, 0.03])]
    if cup_present:
        positions.append(("cup_xy_m", CUP_SPAWN_LOW_M, CUP_SPAWN_HIGH_M))
    for key, low, high in positions:
        value = np.asarray(state[key], dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all() or np.any(value < low) or np.any(value > high):
            raise ValueError(f"{key} outside the reachable spawn region")
        result[key] = value.tolist()
    if (
        cup_present
        and np.linalg.norm(np.subtract(result["ball_xy_m"], result["cup_xy_m"])) < result["cup_inner_radius_m"] + 0.08
    ):
        raise ValueError("initial cup and ball must be separated")
    for key in ("excitation_seed", "imu_seed"):
        if type(state[key]) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"{key} must be an integer in [0, 2**32)")
    return result


def sample_state(rng, *, split="train", state_id="cup-trap-sampled", variant="ping_pong", cup_present=True):
    """Sample a ball and, for legacy v1, a separated cup; preserve the chosen scene."""
    state = {
        **default_state(variant, cup_present=cup_present),
        "split": split,
        "state_id": state_id,
        "ball_xy_m": rng.uniform([-0.16, -0.14], [-0.06, -0.04]).tolist(),
        "excitation_seed": int(rng.integers(2**32)),
        "imu_seed": int(rng.integers(2**32)),
    }
    if cup_present:
        state["cup_xy_m"] = rng.uniform(CUP_SPAWN_LOW_M, CUP_SPAWN_HIGH_M).tolist()
    return validate_state(state)


def load_states(payload):
    """Load explicit state assets through the existing extension seam."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
    ):
        raise ValueError("unsupported cup_trap schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class CupTrap(ShakeBenchTask):
    """Panda releases an inverted cup over a freely moving target."""

    def __init__(
        self,
        robots="Panda",
        *,
        task_state=None,
        physics_profile="official",
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        use_object_obs=True,
        controller_configs=None,
        **kwargs,
    ):
        self._randomize_cup_position = task_state is None
        self._placement_rng = np.random.default_rng(kwargs.get("seed"))
        self.task_state = validate_state(default_state() if task_state is None else task_state)
        self.cup_present = bool(self.task_state.get("cup_present", True))
        self.object_variant = self.task_state.get("variant", "ping_pong")
        self.object_axes_m = np.asarray(OBJECT_VARIANTS[self.object_variant]["axes_m"])
        self.object_support_vertices_m = np.asarray(
            (LOW_CAN_PHYSICS["support_vertices_m"] if self.object_variant == "low_can" else []),
            dtype=float,
        ).reshape(-1, 3)
        self._init_worktable(self.task_state, physics_profile, geometry_profile, vibration, imu_mode, imu_seed)
        self.use_object_obs = use_object_obs
        self.reset_task_metrics()
        self._init_robosuite(robots, controller_configs, self.task_state, kwargs)

    @property
    def grasp_local(self):
        if not self.cup_present:
            raise RuntimeError("a no-cup passive scene has no grasp target")
        scale = self.task_state["cup_inner_radius_m"] / ASSET_INNER_RADIUS_M
        return np.array([0, 0, 0.4 * ASSET_HEIGHT_M]) * scale

    @property
    def cup_height_m(self):
        if not self.cup_present:
            raise RuntimeError("a no-cup passive scene has no cup height")
        return ASSET_HEIGHT_M * self.task_state["cup_inner_radius_m"] / ASSET_INNER_RADIUS_M

    @property
    def cup_bottom_m(self):
        if not self.cup_present:
            raise RuntimeError("a no-cup passive scene has no cup floor")
        return ASSET_FLOOR_M * self.task_state["cup_inner_radius_m"] / ASSET_INNER_RADIUS_M

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos = np.asarray(self.geometry_profile["initial_joint_qpos_rad"])
        robot.robot_model.set_base_xpos(self.geometry_profile["robot_base_pos_m"])
        self.robot_base_body_name = robot.robot_model.root_body
        self.gripper_body_name = robot.robot_model.eef_name["right"]
        if type(robot.gripper["right"]).__name__ != "PandaGripper":
            raise ValueError("CupTrap requires PandaGripper")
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
        ball = ET.SubElement(self.arena.worldbody, "body", name="cup_trap_ball")
        ET.SubElement(ball, "freejoint", name="cup_trap_ball_joint")
        mass = self.task_state["ball_mass_kg"]
        if self.object_variant == "low_can":
            inertia = np.asarray(LOW_CAN_PHYSICS["principal_inertia_kg_m2"]) * mass / LOW_CAN_PHYSICS["mass_kg"]
        elif self.object_variant == "egg":
            inertia = mass / 5 * (np.sum(self.object_axes_m**2) - self.object_axes_m**2)
        else:
            factor = TENNIS_BALL_PHYSICS["inertia_factor"] if self.object_variant == "tennis_ball" else 2 / 3
            inertia = np.full(3, factor * mass * self.object_axes_m[0] ** 2)
        ET.SubElement(
            ball,
            "inertial",
            pos=(array_to_string(LOW_CAN_PHYSICS["inertial_pos_m"]) if self.object_variant == "low_can" else "0 0 0"),
            quat=(
                array_to_string(LOW_CAN_PHYSICS["inertial_quat_wxyz"])
                if self.object_variant == "low_can"
                else "1 0 0 0"
            ),
            mass=str(mass),
            diaginertia=array_to_string(inertia),
        )
        self.ball_geom_names = ["cup_trap_ball_collision"]
        self.cup_geom_names = []

        def shape(body, name, rgba, **attributes):
            for visual in (False, True):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{name}_{'visual' if visual else 'collision'}",
                    **attributes,
                    group=str(int(visual)),
                    contype="0" if visual else "2",
                    conaffinity="0" if visual else "3",
                    mass="0" if visual else "0.001",
                    rgba=rgba,
                )

        if self.object_variant == "low_can":
            self._add_low_can(ball)
        elif self.object_variant == "tennis_ball":
            source = ET.parse(xml_path_completion(TENNIS_BALL_ASSET)).getroot()
            for asset in source.find("asset"):
                if asset.get("file"):
                    asset.set(
                        "file",
                        xml_path_completion("objects/dm_control/tennis_ball/" + asset.get("file")),
                    )
                self.arena.asset.append(asset)
            attributes = dict(source.find("./worldbody/body/geom").attrib)
            attributes.pop("mass")
            attributes["size"] = str(self.object_axes_m[0])
            # The visual asset must not override shared physical dimensions or inertia.
        else:
            ball_material = dict(specular="0.02", shininess="0.05")
            if self.object_variant == "ping_pong":
                # shortcut: emission approximates shell scattering; use SSS for calibrated light transmission.
                ball_material.update(specular="0", shininess="0.025", emission="0.19")
            ET.SubElement(
                self.arena.asset,
                "material",
                name="cup_trap_ball_matte",
                **ball_material,
            )
            attributes = dict(
                type="ellipsoid" if self.object_variant == "egg" else "sphere",
                size=(
                    array_to_string(self.object_axes_m) if self.object_variant == "egg" else str(self.object_axes_m[0])
                ),
                material="cup_trap_ball_matte",
            )
        if self.object_variant != "low_can":
            shape(
                ball,
                "cup_trap_ball",
                OBJECT_VARIANTS[self.object_variant]["rgba"],
                **attributes,
            )
        if self.cup_present:
            # Legacy v1 cup geometry and contact model remain byte-for-byte on their old path.
            scale = self.task_state["cup_inner_radius_m"] / ASSET_INNER_RADIUS_M
            self.cup = MujocoXMLObject(
                xml_path_completion(CUP_ASSET),
                name="cup_trap_cup",
                joints=[dict(type="free", damping="0")],
                obj_type="all",
                duplicate_collision_geoms=False,
                scale=scale,
            )
            cup = self.cup.get_obj()
            for child in cup:
                if child.tag in {"geom", "site"}:
                    position = np.fromstring(child.get("pos", "0 0 0"), sep=" ")
                    child.set("pos", array_to_string(position - [0, 0, ASSET_BASE_Z_M * scale]))
            for site in cup.iter("site"):
                site.set("rgba", "0 0 0 0")
            self.cup_geom_names = list(self.cup.contact_geoms)
            for geom in cup.iter("geom"):
                geom.set("mass", "0")
                if geom.get("name") in self.cup_geom_names:
                    geom.set("contype", "2")
                    geom.set("conaffinity", "3")
                    geom.set("gap", str(CONTACT_TOLERANCE_M))
            ET.SubElement(
                cup,
                "inertial",
                pos=array_to_string([0, 0, self.cup_height_m / 2]),
                mass="0.012",
                diaginertia=array_to_string(np.array([0.000012, 0.000012, 0.000008]) * scale**2),
            )
            self.model = ManipulationTask(self.arena, [robot.robot_model], [self.cup])
        else:
            # Version 2 has no cup body, geom, collision pair, or cup asset in the compiled scene.
            self.cup = SimpleNamespace(root_body="cup_trap_ball", joints=())
            self.cup_geom_names = []
            self.model = ManipulationTask(self.arena, [robot.robot_model], [])
        self.model.root.find("option").set("jacobian", "dense")
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        fingers = set(robot.gripper["right"].contact_geoms)
        for object_geom in self.ball_geom_names + self.cup_geom_names:
            partners = ["table_collision", *sorted(fingers)]
            if object_geom in self.ball_geom_names:
                partners += self.cup_geom_names
            for partner in partners:
                ball_pair = object_geom in self.ball_geom_names
                finger = partner in fingers
                sliding_mu = 1.0 if finger else self.task_state["ball_sliding_friction"] if ball_pair else 0.5
                if ball_pair and finger and self.object_variant == "tennis_ball":
                    sliding_mu = TENNIS_BALL_PHYSICS["contact"]["finger_sliding_friction"]
                attributes = self.physics_profile.pair_attributes(sliding_mu, finger_contact=finger)
                if not ball_pair and partner == "table_collision":
                    # Report near contacts within the scorer's tolerance; forces still start at zero gap.
                    attributes.update(margin="0", gap=str(CONTACT_TOLERANCE_M))
                if ball_pair and not finger:
                    mu = self.task_state["ball_sliding_friction"]
                    roll = self.task_state["ball_rolling_friction_m"]
                    torsion = (
                        TENNIS_BALL_PHYSICS["contact"]["torsional_friction_m"]
                        if self.object_variant == "tennis_ball"
                        else OBJECT_PHYSICS["variants"][self.object_variant]["contact"]["torsional_friction_m"]
                    )
                    attributes.update(
                        condim="3" if self.object_variant == "low_can" else "6",
                        friction=f"{mu} {mu} {torsion} {roll} {roll}",
                    )
                    if self.object_variant == "tennis_ball" and partner == "table_collision":
                        # The rebound fit is for a rigid table, not the paper cup or gripper.
                        contact = TENNIS_BALL_PHYSICS["contact"]
                        attributes.update(
                            solref=array_to_string(contact["solref"]),
                            solimp=array_to_string(contact["solimp"]),
                        )
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=object_geom,
                    geom2=partner,
                    **attributes,
                )

    def _add_low_can(self, body):
        """Keep the original visual and seven collision meshes at their baked scale."""
        path = Path(xml_path_completion(LOW_CAN_PHYSICS["asset"]))
        if hashlib.sha256(path.read_bytes()).hexdigest() != LOW_CAN_PHYSICS["model_sha256"]:
            raise ValueError("low-can mesh scale changed; regenerate its physics.json before running")
        source = ET.parse(path).getroot()
        assets = source.find("asset")
        names = {a.get("name"): "cup_trap_low_can_" + a.get("name") for a in assets if a.get("name")}
        for element in source.iter():
            for attribute in ("mesh", "material", "texture"):
                if element.get(attribute) in names:
                    element.set(attribute, names[element.get(attribute)])
        for asset in assets:
            if asset.get("name"):
                asset.set("name", names[asset.get("name")])
            if asset.get("file"):
                asset.set("file", str(path.parent / asset.get("file")))
            self.arena.asset.append(asset)
        collision_defaults = source.find("./default/default[@class='collision']/geom")
        self.ball_geom_names = []
        for index, geom in enumerate(source.findall("./worldbody/body/body/geom")):
            if geom.get("name") == "reg_bbox":
                continue
            collision = geom.get("class") == "collision"
            attributes = dict(collision_defaults.attrib) if collision else {}
            attributes.update(geom.attrib)
            attributes.pop("class", None)
            name = f"cup_trap_low_can_{'collision' if collision else 'visual'}_{index}"
            attributes.update(
                name=name,
                mass="0",
                group="0" if collision else "1",
                contype="2" if collision else "0",
                conaffinity="3" if collision else "0",
            )
            ET.SubElement(body, "geom", **attributes)
            if collision:
                self.ball_geom_names.append(name)

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.ball_body_id = model.body_name2id("cup_trap_ball")
        self.cup_body_id = model.body_name2id(self.cup.root_body)
        self.table_body_id = model.body_name2id(self.worktable_body_name)
        self.table_geom_id = model.geom_name2id("table_collision")
        self.ball_geom_ids = {model.geom_name2id(name) for name in self.ball_geom_names}
        self.cup_geom_ids = {model.geom_name2id(name) for name in self.cup_geom_names}
        self.robot_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            if self.cup_present and self._randomize_cup_position:
                self.task_state["cup_xy_m"] = self._placement_rng.uniform(CUP_SPAWN_LOW_M, CUP_SPAWN_HIGH_M).tolist()
            self.sim.data.set_joint_qpos(
                "cup_trap_ball_joint",
                [
                    *(
                        self.arena.table_top_abs
                        + [
                            *self.task_state["ball_xy_m"],
                            (
                                -self.object_support_vertices_m[:, 2].min()
                                if self.object_variant == "low_can"
                                else self.object_axes_m[0]
                            )
                            + 0.0001,
                        ]
                    ),
                    *([np.sqrt(0.5), 0, np.sqrt(0.5), 0] if self.object_variant == "egg" else [1, 0, 0, 0]),
                ],
            )
            self.sim.data.set_joint_qvel("cup_trap_ball_joint", np.zeros(6))
            if self.cup_present:
                self.sim.data.set_joint_qpos(
                    self.cup.joints[0],
                    [
                        *(self.arena.table_top_abs + [*self.task_state["cup_xy_m"], self.cup_height_m + 0.0001]),
                        0,
                        1,
                        0,
                        0,
                    ],
                )
                self.sim.data.set_joint_qvel(self.cup.joints[0], np.zeros(6))
        self.sim.forward()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        self.reset_task_metrics()

    def reset_task_metrics(self):
        self._success = self._violation = False
        self._candidate_since = None
        self._conditions = {}
        self._max_penetration = 0.0

    def record_conditions(
        self, time_s, radial, bottom, mouth, inverted, gap_min, gap_max, supported, released, penetration, on_table
    ):
        """One scorer for CPU and every 0.2 ms GPU sample; no boundary-only hold."""
        finite = np.isfinite([radial, bottom, mouth, inverted, gap_min, gap_max, penetration]).all()
        self._max_penetration = max(self._max_penetration, float(penetration))
        self._violation |= not finite or not on_table or penetration > MAX_PENETRATION_M
        inside = min(radial, bottom, mouth) >= -GEOMETRY_TOLERANCE_M
        sealed = inverted >= np.cos(np.radians(8)) and gap_min >= -0.002 and gap_max <= 0.003
        ready = inside and sealed and supported and released and not self._violation
        if ready:
            if self._candidate_since is None:
                self._candidate_since = time_s
            if time_s - self._candidate_since >= HOLD_DURATION_S - 1e-9:
                self._success = True
        else:
            self._candidate_since = None
        if self._violation:
            self._success = False
        self._conditions = dict(
            ball_fully_inside=bool(inside),
            cup_sealed=bool(sealed),
            supported=bool(supported),
            released=bool(released),
            radial_margin_m=float(radial),
            bottom_margin_m=float(bottom),
            mouth_margin_m=float(mouth),
            inverted_cosine=float(inverted),
            mouth_gap_min_m=float(gap_min),
            mouth_gap_max_m=float(gap_max),
            max_penetration_m=self._max_penetration,
            on_table=bool(on_table),
            hold_elapsed_s=0.0 if self._candidate_since is None else float(time_s - self._candidate_since),
        )

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        if not self.cup_present:
            self._success = False
            self._conditions = {"cup_present": False, "scoreable": False}
            return
        d = self.sim.data._data
        ball, cup = d.xpos[self.ball_body_id], d.xpos[self.cup_body_id]
        rotation = d.xmat[self.cup_body_id].reshape(3, 3)
        table = d.xmat[self.table_body_id].reshape(3, 3)
        top = d.xpos[self.table_body_id] + table @ [0, 0, self.arena.table_half_size[2]]
        relative = rotation.T @ (ball - cup)
        scale = self.task_state["cup_inner_radius_m"] / ASSET_INNER_RADIUS_M
        radius = ASSET_FLOOR_RADIUS_M * scale + CAVITY_SLOPE * (relative[2] - self.cup_bottom_m)
        wall_extent = self.object_support(WALL_PLANES @ rotation.T)
        radial = np.min(radius - WALL_NORMALS @ relative[:2] - wall_extent) / np.sqrt(1 + CAVITY_SLOPE**2)
        cup_axis_extent = self.object_support(rotation[:, 2])
        cup_axis_lower = self.object_support(-rotation[:, 2])
        rim = cup + rotation[:, 2] * self.cup_height_m
        gap = np.dot(rim - top, table[:, 2])
        tilt_radius = (self.task_state["cup_inner_radius_m"] + 0.008) * np.linalg.norm(table[:, 2] @ rotation[:, :2])
        supported, contact_robot, penetration = False, False, 0.0
        objects = self.ball_geom_ids | self.cup_geom_ids
        for c in d.contact[: d.ncon]:
            a, b = c.geom1, c.geom2
            if a in objects or b in objects:
                penetration = max(penetration, -float(c.dist))
                if c.dist <= CONTACT_TOLERANCE_M:
                    supported |= (a in self.cup_geom_ids and b == self.table_geom_id) or (
                        b in self.cup_geom_ids and a == self.table_geom_id
                    )
                    contact_robot |= a in self.robot_geom_ids or b in self.robot_geom_ids
        eef = d.site_xpos[self.robots[0].eef_site_id["right"]]
        released = not contact_robot and np.linalg.norm(eef - cup) >= RELEASE_DISTANCE_M
        ball_t, cup_t = table.T @ (ball - top), table.T @ (cup - top)
        table_extents = np.maximum(self.object_support(table.T), self.object_support(-table.T))
        on_table = (
            np.all(np.abs(ball_t[:2]) + table_extents[:2] < [0.325, 0.30])
            and ball_t[2] >= self.object_support(-table[:, 2]) - 0.003
            and np.all(np.abs(cup_t[:2]) < [0.325, 0.30])
            and cup_t[2] >= -0.003
        )
        self.record_conditions(
            sample_time_s,
            radial,
            relative[2] - self.cup_bottom_m - cup_axis_lower,
            self.cup_height_m - relative[2] - cup_axis_extent,
            -np.dot(rotation[:, 2], table[:, 2]),
            gap - tilt_radius,
            gap + tilt_radius,
            supported,
            released,
            penetration,
            on_table,
        )

    def object_support(self, directions_world):
        """Exact support of the target along world directions, including rotation."""
        rotation = self.sim.data.xmat[self.ball_body_id].reshape(3, 3)
        local = np.asarray(directions_world) @ rotation
        if len(self.object_support_vertices_m):
            return np.max(local @ self.object_support_vertices_m.T, axis=-1)
        return np.linalg.norm(local * self.object_axes_m, axis=-1)

    def _get_observations(self, force_update=False):
        obs = super()._get_observations(force_update=force_update)
        obs.update(self.table_imu_provider.observation(self.sim))
        assert_policy_observation_is_clean(obs)
        return obs

    def observation_contract(self):
        contract = {key: dict(POLICY_FIELD_CONTRACT[key]) for key in self.table_imu_provider.policy_keys}
        for key, shape, units, frame in (
            ("robot0_joint_pos", (7,), "rad", "robot_base"),
            ("robot0_joint_vel", (7,), "rad/s", "robot_base"),
            ("robot0_gripper_qpos", (2,), "m", "gripper"),
            ("robot0_gripper_qvel", (2,), "m/s", "gripper"),
        ):
            contract[key] = dict(shape=shape, dtype="float64", units=units, frame=frame)
        return {
            key: {
                **value,
                "time": "delayed acquisition window" if key.startswith("table_imu") else "current control step",
            }
            for key, value in contract.items()
        }

    def get_policy_task_context(self):
        context = {
            "task_type": "cup_trap",
            "version": self.task_state["task"]["version"],
            "scoreable": False,
            "variant": self.object_variant,
            "cup_present": self.cup_present,
            "object_axes_m": self.object_axes_m.tolist(),
            "ball_radius_m": (None if self.object_variant in {"egg", "low_can"} else float(self.object_axes_m[0])),
            "object_body_model": OBJECT_VARIANTS[self.object_variant]["body_model"],
            "object_physics_evidence_asset": (
                LOW_CAN_PHYSICS_ASSET
                if self.object_variant == "low_can"
                else (TENNIS_BALL_PHYSICS_ASSET if self.object_variant == "tennis_ball" else OBJECT_PHYSICS_ASSET)
            ),
            "object_physics_fully_calibrated": False,
            "object_physics_evidence": deepcopy(
                TENNIS_BALL_PHYSICS
                if self.object_variant == "tennis_ball"
                else OBJECT_PHYSICS["variants"][self.object_variant]
            ),
            **(
                {
                    "object_asset": LOW_CAN_PHYSICS["asset"],
                    "object_asset_license": "CC-BY-4.0",
                }
                if self.object_variant == "low_can"
                else {}
            ),
            **(
                {
                    "object_asset": TENNIS_BALL_ASSET,
                    "object_asset_license": "Apache-2.0",
                    "object_physics_asset": TENNIS_BALL_PHYSICS_ASSET,
                    "ball_inertia_factor": TENNIS_BALL_PHYSICS["inertia_factor"],
                    "ball_table_contact": {
                        **deepcopy(TENNIS_BALL_PHYSICS["contact"]),
                        "sliding_friction": self.task_state["ball_sliding_friction"],
                        "rolling_friction_m": self.task_state["ball_rolling_friction_m"],
                    },
                }
                if self.object_variant == "tennis_ball"
                else {}
            ),
            "ball_mass_kg": self.task_state["ball_mass_kg"],
            "ball_sliding_friction": self.task_state["ball_sliding_friction"],
            "ball_rolling_friction_m": self.task_state["ball_rolling_friction_m"],
        }
        if self.cup_present:
            context.update(
                cup_height_m=self.cup_height_m,
                cup_asset=CUP_ASSET,
                cup_asset_license="CC-BY-4.0",
                cup_mass_kg=0.012,
                cup_body_model="rigid paper cup; no deformation or aerodynamic forces",
                cup_initial_pose="inverted with its open rim on the table",
                cup_inner_radius_m=self.task_state["cup_inner_radius_m"],
                hold_duration_s=HOLD_DURATION_S,
                release_distance_m=RELEASE_DISTANCE_M,
                max_penetration_m=MAX_PENETRATION_M,
                geometry_tolerance_m=GEOMETRY_TOLERANCE_M,
                support_contact_tolerance_m=CONTACT_TOLERANCE_M,
            )
        return context

    def get_metrics(self):
        return {
            "success": {"passed": bool(self._success), "subconditions": deepcopy(self._conditions)},
            "task_rule_violation": bool(self._violation),
        }


register_task(
    "cup_trap",
    TaskDefinition(
        env_factory=CupTrap,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": "cup_trap",
            "instruction": (
                (
                    f"Observe the passive response of {OBJECT_VARIANTS[state.get('variant', 'ping_pong')]['name']} without a cup."
                    if not state.get("cup_present", True)
                    else "Grasp the inverted cup, place it over the "
                    f"{OBJECT_VARIANTS[state.get('variant', 'ping_pong')]['name']}, release it and withdraw the arm."
                )
            ),
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
