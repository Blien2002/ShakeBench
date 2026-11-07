"""Grasp a locomotive and tow its passive wagon through an interlocking hook-and-eye coupler.

Only longitudinal travel is task-actuated. A passive vertical slide lets wheel
contacts carry gravity; eight passive axles let tangential contact forces turn
the wheels. Axle friction and damping model bearing resistance.
A fixed rear buffer prevents backward run-off. There are no station springs,
drive motors, or runtime pose writes.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy

import mujoco
import numpy as np
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import (
    array_to_string,
    scale_body_element,
    scale_geom_element,
    scale_joint_element,
    scale_mesh_element,
    scale_site_element,
)

from shakebench.environments.base import ShakeBenchTask
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.models.arenas.rail_return_visuals import build_rail_return_visuals
from shakebench.models.objects.rail_return_train import (
    METAL_MATERIAL,
    MODEL_SCALE,
    NATURAL_WOOD_MATERIAL,
    RAIL_STEEL_MATERIAL,
)
from shakebench.models.objects.rail_return_train import TRAIN_HALF_LENGTH_M as DESIGN_TRAIN_HALF_LENGTH_M
from shakebench.models.objects.rail_return_train import (
    WHEEL_GEOM_NAMES,
    _rounded_box,
    add_passive_wheels,
    add_rail_return_train,
)
from shakebench.models.objects.rail_return_wagon import (
    COUPLER_PULL_SEPARATION_M,
    INITIAL_SEPARATION_M,
    MAX_COUPLER_SEPARATION_M,
    MIN_COUPLER_SEPARATION_M,
    WAGON_HALF_LENGTH_M,
    WAGON_MASS_RATIO,
    WAGON_WHEEL_NAMES,
    add_hook_coupler,
    add_rail_return_wagon,
)
from shakebench.scene.config import configure_scene_rendering
from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.sensors.providers import POLICY_FIELD_CONTRACT
from shakebench.tasks.privilege import assert_policy_observation_is_clean
from shakebench.tasks.registry import TaskDefinition, register_state_loader, register_task

STATE_SCHEMA = "shakebench.rail_return.states"
TASK_VERSION = 9
RAIL_X_M = -0.12
RAIL_HALF_LENGTH_M = 0.27
TRACK_MAX_YAW_RAD = np.pi / 6
TRAIN_CENTER_HEIGHT_M = 0.044 * MODEL_SCALE
TRAIN_HALF_LENGTH_M = DESIGN_TRAIN_HALF_LENGTH_M * MODEL_SCALE
TRAVEL_LIMIT_M = RAIL_HALF_LENGTH_M - TRAIN_HALF_LENGTH_M - 0.005
TARGET_HALF_WIDTH_M = 0.015
SPEED_LIMIT_M_S = 0.025
HOLD_DURATION_S = 1.0
RELEASE_DISTANCE_M = 0.10
CONTACT_HEIGHT_TOLERANCE_M = 0.0005
MAX_LIFT_M = 0.003
MIN_TENSION_N = 0.005  # Rolling bearings need less traction than the former fixed-axle sliding model.
COUPLER_FORCE_FILTER_S = 0.05
MIN_TOW_FRACTION = 0.80
WAGON_TRAVEL_LIMIT_M = RAIL_HALF_LENGTH_M - WAGON_HALF_LENGTH_M - 0.005
MIN_INITIAL_CLEARANCE_M = 0.06
MAX_INITIAL_CLEARANCE_M = 0.10
DOCKING_END_CLEARANCE_M = 0.025
REAR_STOP_DEPTH_M = 0.008
REAR_STOP_WAGON_LIMIT_M = RAIL_HALF_LENGTH_M - REAR_STOP_DEPTH_M - WAGON_HALF_LENGTH_M
REAR_STOP_INITIAL_GAP_M = 0.002


def travel_direction(state):
    return 1.0 if state["train_heading_rad"] == 0.0 else -1.0


def initial_wagon_position(state):
    return state["train_position_m"] - travel_direction(state) * INITIAL_SEPARATION_M


def initial_rear_stop_clearance(state):
    return REAR_STOP_WAGON_LIMIT_M + travel_direction(state) * initial_wagon_position(state)


def default_state():
    """Non-scoreable state: track yaw is table-local; train heading and signed travel are rail-local."""
    return {
        "state_id": "rail-return-000",
        "task": {"task_type": "rail_return", "version": TASK_VERSION},
        "train_position_m": (
            0.04 - TRAIN_HALF_LENGTH_M - TARGET_HALF_WIDTH_M - (MIN_INITIAL_CLEARANCE_M + MAX_INITIAL_CLEARANCE_M) / 2
        ),
        "station_position_m": 0.04,
        "track_yaw_rad": 0.0,
        "train_heading_rad": 0.0,
        "train_mass_kg": 0.20,
        "wheel_rail_friction": 0.12,
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }


def validate_state(state):
    """Validate the scaled consist facing its station from either side."""
    fields = set(default_state())
    if not isinstance(state, Mapping) or not fields <= set(state) or set(state) - fields - {"split"}:
        raise ValueError(f"rail_return state fields must match version {TASK_VERSION}")
    if (
        state["task"] != {"task_type": "rail_return", "version": TASK_VERSION}
        or type(state["task"]["version"]) is not int
    ):
        raise ValueError(
            f"expected rail_return task version {TASK_VERSION}; regenerate states for the rear contact buffer"
        )
    if not isinstance(state["state_id"], str) or not state["state_id"].strip():
        raise ValueError("state_id must be nonempty")
    if "split" in state and state["split"] not in {"train", "eval"}:
        raise ValueError("split must be train or eval")
    result = deepcopy(dict(state))
    for key, minimum, maximum in (
        ("train_position_m", -TRAVEL_LIMIT_M, TRAVEL_LIMIT_M),
        ("station_position_m", -RAIL_HALF_LENGTH_M + TARGET_HALF_WIDTH_M, RAIL_HALF_LENGTH_M - TARGET_HALF_WIDTH_M),
        ("track_yaw_rad", -TRACK_MAX_YAW_RAD, TRACK_MAX_YAW_RAD),
        ("train_heading_rad", 0.0, np.pi),
        ("train_mass_kg", 0.08, 0.50),
        ("wheel_rail_friction", 0.03, 0.40),
        ("t0_s", 0.0, float("inf")),
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if not minimum <= value <= maximum:
            raise ValueError(f"{key} outside [{minimum}, {maximum}]")
        result[key] = float(value)
    if result["train_heading_rad"] not in (0.0, np.pi):
        raise ValueError("train_heading_rad must be 0 or pi relative to the track")
    direction = travel_direction(result)
    start = initial_wagon_position(result)
    clearance = (
        direction * (result["station_position_m"] - result["train_position_m"])
        - TRAIN_HALF_LENGTH_M
        - TARGET_HALF_WIDTH_M
    )
    if not MIN_INITIAL_CLEARANCE_M - 1e-12 <= clearance <= MAX_INITIAL_CLEARANCE_M + 1e-12:
        raise ValueError("station must start 60–100 mm ahead of the locomotive front, excluding the blue band")
    if abs(start) > WAGON_TRAVEL_LIMIT_M:
        raise ValueError("wagon must start within the usable rail")
    if initial_rear_stop_clearance(result) < REAR_STOP_INITIAL_GAP_M - 1e-12:
        raise ValueError("wagon must leave at least 2 mm initial clearance from the rear stop")
    # Reserve the entire target band and the longest legal coupling ahead of the wagon.
    final_locomotive = result["station_position_m"] + direction * MAX_COUPLER_SEPARATION_M
    if (
        abs(final_locomotive) + TARGET_HALF_WIDTH_M
        > RAIL_HALF_LENGTH_M - TRAIN_HALF_LENGTH_M - DOCKING_END_CLEARANCE_M + 1e-12
    ):
        raise ValueError("station leaves insufficient rail for the locomotive after towing")
    for key in ("excitation_seed", "imu_seed"):
        if type(state[key]) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"{key} must be an integer in [0, 2**32)")
    return result


def sample_state(rng, *, split="train", state_id="rail-return-sampled", side=None):
    """Randomize the station within the consist's usable travel, balancing both approaches."""
    if side is None:
        side = int(rng.choice([-1, 1]))
    if side not in (-1, 1):
        raise ValueError("side must be -1 or +1")
    distance = (
        INITIAL_SEPARATION_M
        + TRAIN_HALF_LENGTH_M
        + TARGET_HALF_WIDTH_M
        + float(rng.uniform(MIN_INITIAL_CLEARANCE_M, MAX_INITIAL_CLEARANCE_M))
    )
    direction = -side
    station = direction * float(
        rng.uniform(
            distance - REAR_STOP_WAGON_LIMIT_M + REAR_STOP_INITIAL_GAP_M,
            RAIL_HALF_LENGTH_M
            - TRAIN_HALF_LENGTH_M
            - DOCKING_END_CLEARANCE_M
            - MAX_COUPLER_SEPARATION_M
            - TARGET_HALF_WIDTH_M,
        )
    )
    return validate_state(
        {
            **default_state(),
            "state_id": state_id,
            "split": split,
            "train_position_m": station - direction * (distance - INITIAL_SEPARATION_M),
            "station_position_m": station,
            "excitation_seed": int(rng.integers(2**32)),
            "imu_seed": int(rng.integers(2**32)),
            "track_yaw_rad": float(rng.uniform(-TRACK_MAX_YAW_RAD, TRACK_MAX_YAW_RAD)),
            "train_heading_rad": float(0.0 if side < 0 else np.pi),
        }
    )


def load_states(payload):
    """Load the explicit state schema through the shared collection interface."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != TASK_VERSION
    ):
        raise ValueError("unsupported rail_return schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class RailReturn(ShakeBenchTask):
    """Tow a wagon with a grasped locomotive, release, and verify stable parking."""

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
        self.task_state = validate_state(default_state() if task_state is None else task_state)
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
            raise ValueError("RailReturn requires PandaGripper")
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
        yaw = self.task_state["track_yaw_rad"]
        rail = ET.SubElement(
            self.arena.worktable_body,
            "body",
            name="rail_return_track",
            pos=array_to_string([RAIL_X_M, 0, self.arena.table_half_size[2]]),
            quat=array_to_string([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
        )
        self.rail_geom_names = []
        for side in (-1, 1):
            name = f"rail_return_rail_{side}"
            self.rail_geom_names.append(name)
            ET.SubElement(
                rail,
                "geom",
                name=name,
                type="box",
                pos=f"{side * 0.026} 0 0.007",
                size=f"0.007 {RAIL_HALF_LENGTH_M / MODEL_SCALE} 0.007",
                group="1",
                rgba="0.35 0.35 0.35 1",
            )
        # Marker only: it cannot exert force, add a detent, or stop a passing train.
        ET.SubElement(
            rail,
            "geom",
            name="rail_return_station",
            type="box",
            pos=f"0 {self.task_state['station_position_m'] / MODEL_SCALE} 0.0001",
            size=f"0.045 {TARGET_HALF_WIDTH_M / MODEL_SCALE} 0.0001",
            group="1",
            rgba="0.2 0.6 0.3 1",
            contype="0",
            conaffinity="0",
            mass="0",
        )
        forward = self.task_state["train_heading_rad"] == 0.0
        train = ET.SubElement(
            rail,
            "body",
            name="rail_return_train",
            pos=f"0 0 {TRAIN_CENTER_HEIGHT_M / MODEL_SCALE}",
            quat="1 0 0 0" if forward else "0 0 0 1",
        )
        # Positive travel always follows track +Y, including when the locomotive faces backwards.
        for name, axis in (("rail_return_travel", f"0 {1 if forward else -1} 0"), ("rail_return_normal", "0 0 1")):
            ET.SubElement(
                train,
                "joint",
                name=name,
                type="slide",
                axis=axis,
                limited="false",
                stiffness="0",
                damping="0",
                frictionloss="0",
                armature="0",
            )
        self.train_geom_names = add_rail_return_train(self.arena.asset, train, self.task_state["train_mass_kg"])
        self.wheel_geom_names = list(WHEEL_GEOM_NAMES)
        for geom in list(train.findall("geom")):
            geom.set("group", "0")
            visual = deepcopy(geom)
            visual.set("name", geom.get("name") + "_visual")
            visual.attrib.update(group="1", contype="0", conaffinity="0", mass="0")
            train.append(visual)
        self.rail_return_visual_geom_names = build_rail_return_visuals(
            rail,
            train,
            rail_half_length_m=RAIL_HALF_LENGTH_M / MODEL_SCALE,
            station_half_width_m=TARGET_HALF_WIDTH_M / MODEL_SCALE,
            rail_center_x_m=RAIL_X_M,
            table_half_size_m=self.arena.table_half_size,
        )
        wagon = ET.SubElement(
            rail,
            "body",
            name="rail_return_wagon",
            pos=f"0 0 {TRAIN_CENTER_HEIGHT_M / MODEL_SCALE}",
            quat="1 0 0 0" if forward else "0 0 0 1",
        )
        for name, axis in (
            ("rail_return_wagon_travel", f"0 {1 if forward else -1} 0"),
            ("rail_return_wagon_normal", "0 0 1"),
        ):
            ET.SubElement(
                wagon,
                "joint",
                name=name,
                type="slide",
                axis=axis,
                limited="false",
                stiffness="0",
                damping="0",
                frictionloss="0",
                armature="0",
            )
        self.wagon_geom_names = add_rail_return_wagon(
            self.arena.asset, wagon, self.task_state["train_mass_kg"] * WAGON_MASS_RATIO
        )
        self.hook_geom_names, self.eye_geom_names = add_hook_coupler(train, wagon)
        self.train_geom_names.extend(self.hook_geom_names)
        self.wagon_geom_names.extend(self.eye_geom_names)
        add_passive_wheels(train, self.wheel_geom_names, self.task_state["train_mass_kg"])
        add_passive_wheels(wagon, WAGON_WHEEL_NAMES, self.task_state["train_mass_kg"] * WAGON_MASS_RATIO)
        self.rear_stop_geom_names = []
        stop_y = -travel_direction(self.task_state) * (RAIL_HALF_LENGTH_M - REAR_STOP_DEPTH_M / 2)
        for suffix, x, z, size, material, rgba in (
            ("beam", 0.0, 0.032, (0.0335, REAR_STOP_DEPTH_M / 2, 0.014), NATURAL_WOOD_MATERIAL, (0.72, 0.48, 0.27, 1)),
            (
                "post_left",
                -0.027,
                0.020,
                (0.004, REAR_STOP_DEPTH_M / 2, 0.020),
                RAIL_STEEL_MATERIAL,
                (0.40, 0.43, 0.46, 1),
            ),
            (
                "post_right",
                0.027,
                0.020,
                (0.004, REAR_STOP_DEPTH_M / 2, 0.020),
                RAIL_STEEL_MATERIAL,
                (0.40, 0.43, 0.46, 1),
            ),
        ):
            name = "rail_return_rear_stop_" + suffix
            self.rear_stop_geom_names.append(name)
            geom = ET.SubElement(
                rail,
                "geom",
                name=name,
                type="box",
                pos=array_to_string(np.array([x, stop_y, z]) / MODEL_SCALE),
                size=array_to_string(np.array(size) / MODEL_SCALE),
                group="0",
                mass="0",
                contype="1",
                conaffinity="1",
            )
            visual_size = np.array(size) / MODEL_SCALE
            if suffix != "beam":
                # Recess steel faces under the timber to avoid coplanar surface flicker.
                visual_size[1] -= 0.0002 / MODEL_SCALE
            mesh = _rounded_box(
                self.arena.asset,
                name + "_render_mesh",
                visual_size,
                (0.0012 if suffix == "beam" else 0.0006) / MODEL_SCALE,
                edge_steps=6,
                pillow=0.02,
                grain=(0, 1100) if suffix == "beam" else None,
            )
            visual = ET.SubElement(
                rail,
                "geom",
                **{
                    **geom.attrib,
                    "name": name + "_visual",
                    "type": "mesh",
                    "mesh": mesh,
                    "group": "1",
                    "contype": "0",
                    "conaffinity": "0",
                    "material": material,
                    "rgba": array_to_string(rgba),
                },
            )
            visual.attrib.pop("size")
        for side in (-1, 1):
            ET.SubElement(
                rail,
                "geom",
                name=f"rail_return_rear_stop_bolt_{side}_visual",
                type="cylinder",
                pos=array_to_string(
                    np.array(
                        [
                            side * 0.027,
                            stop_y + travel_direction(self.task_state) * (REAR_STOP_DEPTH_M / 2 + 0.0002),
                            0.032,
                        ]
                    )
                    / MODEL_SCALE
                ),
                size=array_to_string(np.array([0.0016, 0.0002]) / MODEL_SCALE),
                quat="0.7071067811865476 0.7071067811865476 0 0",
                group="1",
                mass="0",
                contype="0",
                conaffinity="0",
                material=METAL_MATERIAL,
                rgba="0.78 0.80 0.82 1",
            )
        # Extend the authored rails before uniform scaling to retain their 540 mm span.
        self._scale_task_geometry(rail)
        self.model = ManipulationTask(self.arena, [robot.robot_model])
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        pads = robot.gripper["right"].important_geoms
        pusher_names = list(dict.fromkeys(pads["left_finger"] + pads["right_finger"]))
        for wheel in self.wheel_geom_names + list(WAGON_WHEEL_NAMES):
            for partner in self.rail_geom_names:
                attributes = self.physics_profile.pair_attributes(self.task_state["wheel_rail_friction"])
                ET.SubElement(self.model.contact, "pair", geom1=wheel, geom2=partner, **attributes)
        for geom in self.train_geom_names + self.wagon_geom_names:
            for partner in pusher_names:
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=geom,
                    geom2=partner,
                    **self.physics_profile.pair_attributes(0.5, finger_contact=True),
                )
        # Explicit pairs also cover vehicle hulls, whose direct-parent contacts are otherwise filtered.
        for geom in self.train_geom_names + self.wagon_geom_names:
            if geom in self.hook_geom_names or geom in self.eye_geom_names:
                continue
            for stop in self.rear_stop_geom_names:
                ET.SubElement(
                    self.model.contact, "pair", geom1=geom, geom2=stop, **self.physics_profile.pair_attributes(0.3)
                )

    def _scale_task_geometry(self, track):
        """Scale this task's visible and contact geometry, retaining prescribed masses."""
        scale = np.full(3, MODEL_SCALE)
        for geom in track.iter("geom"):
            scale_geom_element(geom, scale)
        for mesh in self.arena.asset.findall("mesh"):
            if mesh.get("name", "").startswith("rail_return_"):
                scale_mesh_element(mesh, scale)
        for body in track.iter("body"):
            if body is not track:
                scale_body_element(body, scale)
            inertial = body.find("inertial")
            if inertial is not None:
                for key, factor in (("pos", MODEL_SCALE), ("diaginertia", MODEL_SCALE**2)):
                    inertial.set(key, array_to_string(np.fromstring(inertial.get(key), sep=" ") * factor))
        for site in track.iter("site"):
            scale_site_element(site, scale)
        for joint in track.iter("joint"):
            scale_joint_element(joint, scale)

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.train_body_id = model.body_name2id("rail_return_train")
        self.track_body_id = model.body_name2id("rail_return_track")
        self.wagon_body_id = model.body_name2id("rail_return_wagon")
        self.hook_geom_ids = {model.geom_name2id(name) for name in self.hook_geom_names}
        self.eye_geom_ids = {model.geom_name2id(name) for name in self.eye_geom_names}
        for part in ("travel", "normal"):
            joint = model.joint_name2id(f"rail_return_wagon_{part}")
            setattr(self, f"wagon_{part}_qpos_id", int(model._model.jnt_qposadr[joint]))
            setattr(self, f"wagon_{part}_dof_id", int(model._model.jnt_dofadr[joint]))
        self.wagon_geom_ids = {model.geom_name2id(name) for name in self.wagon_geom_names}
        self.wagon_wheel_geom_ids = {model.geom_name2id(name) for name in WAGON_WHEEL_NAMES}
        pads = self.robots[0].gripper["right"].important_geoms
        self.left_pad_ids = {model.geom_name2id(name) for name in pads["left_fingerpad"]}
        self.right_pad_ids = {model.geom_name2id(name) for name in pads["right_fingerpad"]}
        self.travel_qpos_id = int(model._model.jnt_qposadr[model.joint_name2id("rail_return_travel")])
        self.travel_dof_id = int(model._model.jnt_dofadr[model.joint_name2id("rail_return_travel")])
        self.normal_qpos_id = int(model._model.jnt_qposadr[model.joint_name2id("rail_return_normal")])
        self.normal_dof_id = int(model._model.jnt_dofadr[model.joint_name2id("rail_return_normal")])
        self.train_geom_ids = {model.geom_name2id(name) for name in self.train_geom_names}
        self.wheel_geom_ids = {model.geom_name2id(name) for name in self.wheel_geom_names}
        self.rail_geom_ids = {model.geom_name2id(name) for name in self.rail_geom_names}
        self.rear_stop_geom_ids = {model.geom_name2id(name) for name in self.rear_stop_geom_names}
        self.robot_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            self.sim.data.qpos[self.travel_qpos_id] = self.task_state["train_position_m"]
            self.sim.data.qpos[self.normal_qpos_id] = 0.001
            self.sim.data.qpos[self.wagon_travel_qpos_id] = initial_wagon_position(self.task_state)
            self.sim.data.qpos[self.wagon_normal_qpos_id] = 0.001
            model, data = self.sim.model._model, self.sim.data._data
            robot = self.robots[0]
            qpos = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
            qvel = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
            fixed = data.qpos[qpos].copy()
            for _ in range(round(0.4 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                data.qpos[qpos], data.qvel[qvel] = fixed, 0
            if (
                not np.isfinite(data.qpos).all()
                or max(abs(data.qpos[self.normal_qpos_id]), abs(data.qpos[self.wagon_normal_qpos_id])) > 0.002
            ):
                raise RuntimeError("train did not settle onto the rails")
            data.qvel[:], data.qacc_warmstart[:], data.time = 0, 0, 0
        self.sim.forward()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        self.reset_task_metrics()

    def reset_task_metrics(self):
        self._success = self._violation = False
        self._candidate_since = None
        self._conditions = {}
        self._tow_distance = 0.0
        self._furthest_progress = 0.0
        self._previous_wagon_position = initial_wagon_position(self.task_state)
        self._previous_train_position = self.task_state["train_position_m"]
        self._filtered_coupler_force = 0.0
        self._force_sample_time_s = 0.0
        self._violation_reasons = set()

    def record_conditions(
        self,
        time_s,
        position,
        speed,
        normal,
        supported,
        released,
        wagon_position,
        wagon_speed,
        wagon_normal,
        wagon_supported,
        grasped,
        wagon_robot_contact,
        consist_contact,
        coupler_force_n,
    ):
        """Score transported load, contact provenance and retention at every physics tick.

        Only first-time progress earns credit. Reversing and towing the same interval
        again cannot turn an earlier push or passive drift into a valid tow.
        """
        direction = travel_direction(self.task_state)
        start = initial_wagon_position(self.task_state)
        station = self.task_state["station_position_m"]
        distance = direction * (station - start)
        values = [position, speed, normal, wagon_position, wagon_speed, wagon_normal, coupler_force_n]
        finite = bool(np.isfinite(values).all())
        reasons = []
        if not finite:
            reasons.append("nonfinite_state")
        if abs(position) > TRAVEL_LIMIT_M or abs(wagon_position) > WAGON_TRAVEL_LIMIT_M:
            reasons.append("left_usable_rail")
        if abs(normal) > MAX_LIFT_M or abs(wagon_normal) > MAX_LIFT_M:
            reasons.append("lifted_off_rail")
        if wagon_robot_contact:
            reasons.append("robot_touched_wagon")
        if consist_contact:
            reasons.append("locomotive_pushed_wagon")
        separation = direction * (position - wagon_position)
        if not MIN_COUPLER_SEPARATION_M <= separation <= MAX_COUPLER_SEPARATION_M:
            reasons.append("invalid_coupling")
        self._violation_reasons.update(reasons)
        self._violation = bool(self._violation_reasons)
        wheel_contact, wagon_wheel_contact = bool(supported), bool(wagon_supported)
        supported = bool(supported or abs(normal) <= CONTACT_HEIGHT_TOLERANCE_M)
        wagon_supported = bool(wagon_supported or abs(wagon_normal) <= CONTACT_HEIGHT_TOLERANCE_M)
        tension = max(0.0, coupler_force_n)
        # Hard couplers transfer impulse-like forces; average one control period, preserving their sign.
        if finite:
            alpha = -np.expm1(-max(0.0, time_s - self._force_sample_time_s) / COUPLER_FORCE_FILTER_S)
            self._filtered_coupler_force += alpha * (coupler_force_n - self._filtered_coupler_force)
            self._force_sample_time_s = time_s
        progress = direction * (wagon_position - start) if finite else self._furthest_progress
        new_distance = max(0.0, min(progress, distance) - self._furthest_progress)
        moving_forward = direction * (wagon_position - self._previous_wagon_position) > 0
        locomotive_forward = direction * (position - self._previous_train_position) > 0
        towing = bool(
            grasped
            and self._filtered_coupler_force >= MIN_TENSION_N
            and coupler_force_n >= -MIN_TENSION_N
            and moving_forward
            and locomotive_forward
            and supported
            and wagon_supported
            and not self._violation
        )
        if towing:
            self._tow_distance += new_distance
        self._furthest_progress = max(self._furthest_progress, min(progress, distance))
        if finite:
            self._previous_wagon_position = wagon_position
            self._previous_train_position = position
        required = MIN_TOW_FRACTION * (distance - TARGET_HALF_WIDTH_M)
        transported = self._tow_distance >= required
        inside = abs(wagon_position - station) <= TARGET_HALF_WIDTH_M
        slow = max(abs(speed), abs(wagon_speed)) <= SPEED_LIMIT_M_S
        ready = inside and slow and supported and wagon_supported and released and transported and not self._violation
        if ready:
            if self._candidate_since is None:
                self._candidate_since = time_s
        else:
            self._candidate_since = None
        elapsed = 0.0 if self._candidate_since is None else time_s - self._candidate_since
        self._success = bool(ready and elapsed >= HOLD_DURATION_S - 1e-9)
        self._conditions = {
            "inside_target": bool(inside),
            "slow": bool(slow),
            "supported": supported,
            "wagon_supported": wagon_supported,
            "wheel_contact": wheel_contact,
            "wagon_wheel_contact": wagon_wheel_contact,
            "released": bool(released),
            "position_m": float(position),
            "speed_m_s": float(speed),
            "normal_displacement_m": float(normal),
            "wagon_position_m": float(wagon_position),
            "station_position_m": station,
            "wagon_target_error_m": float(wagon_position - station),
            "wagon_speed_m_s": float(wagon_speed),
            "wagon_normal_displacement_m": float(wagon_normal),
            "bilateral_grasp": bool(grasped),
            "coupler_force_n": float(coupler_force_n),
            "coupler_filtered_force_n": float(self._filtered_coupler_force),
            "coupler_tension_n": float(tension),
            "coupler_compression_n": float(max(0.0, -coupler_force_n)),
            "coupler_separation_m": float(separation),
            "towing": towing,
            "tow_distance_m": float(self._tow_distance),
            "required_tow_distance_m": float(required),
            "transported": bool(transported),
            "hold_elapsed_s": float(elapsed),
        }

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        data = self.sim.data._data
        supported = wagon_supported = contact_robot = wagon_robot = consist = left = right = False
        coupling_force = 0.0
        axis = data.xmat[self.track_body_id].reshape(3, 3)[:, 1] * travel_direction(self.task_state)
        force = np.empty(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            if contact.dist > 0.001:
                continue
            a, b = contact.geom1, contact.geom2
            coupled = (a in self.hook_geom_ids and b in self.eye_geom_ids) or (
                b in self.hook_geom_ids and a in self.eye_geom_ids
            )
            if coupled:
                mujoco.mj_contactForce(self.sim.model._model, data, index, force)
                world_force = contact.frame.reshape(3, 3).T @ force[:3]
                coupling_force += float(np.dot(world_force, axis)) * (1 if b in self.eye_geom_ids else -1)
            for a, b in ((a, b), (b, a)):
                supported |= a in self.wheel_geom_ids and b in self.rail_geom_ids
                wagon_supported |= a in self.wagon_wheel_geom_ids and b in self.rail_geom_ids
                contact_robot |= a in self.train_geom_ids and b in self.robot_geom_ids
                wagon_robot |= a in self.wagon_geom_ids and b in self.robot_geom_ids
                consist |= a in self.train_geom_ids and b in self.wagon_geom_ids and not coupled
                left |= a in self.train_geom_ids and b in self.left_pad_ids
                right |= a in self.train_geom_ids and b in self.right_pad_ids
        eef = data.site_xpos[self.robots[0].eef_site_id["right"]]
        released = not (contact_robot or wagon_robot) and all(
            np.linalg.norm(eef - data.xpos[body]) >= RELEASE_DISTANCE_M
            for body in (self.train_body_id, self.wagon_body_id)
        )
        self.record_conditions(
            sample_time_s,
            data.qpos[self.travel_qpos_id],
            float(np.hypot(data.qvel[self.travel_dof_id], data.qvel[self.normal_dof_id])),
            data.qpos[self.normal_qpos_id],
            supported,
            released,
            data.qpos[self.wagon_travel_qpos_id],
            float(np.hypot(data.qvel[self.wagon_travel_dof_id], data.qvel[self.wagon_normal_dof_id])),
            data.qpos[self.wagon_normal_qpos_id],
            wagon_supported,
            left and right,
            wagon_robot,
            consist,
            coupling_force,
        )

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
            contract[key] = {"shape": shape, "dtype": "float64", "units": units, "frame": frame}
        return {
            key: {
                **value,
                "time": "delayed acquisition window" if key.startswith("table_imu") else "current control step",
            }
            for key, value in contract.items()
        }

    def get_policy_task_context(self):
        return {
            "task_type": "rail_return",
            "version": TASK_VERSION,
            "scoreable": False,
            "target_half_width_m": TARGET_HALF_WIDTH_M,
            "station_position_m": self.task_state["station_position_m"],
            "initial_station_clearance_m": (
                travel_direction(self.task_state)
                * (self.task_state["station_position_m"] - self.task_state["train_position_m"])
                - TRAIN_HALF_LENGTH_M
                - TARGET_HALF_WIDTH_M
            ),
            "speed_limit_m_s": SPEED_LIMIT_M_S,
            "hold_duration_s": HOLD_DURATION_S,
            "release_distance_m": RELEASE_DISTANCE_M,
            "contact_height_tolerance_m": CONTACT_HEIGHT_TOLERANCE_M,
            "travel_limit_m": TRAVEL_LIMIT_M,
            "train_mass_kg": self.task_state["train_mass_kg"],
            "wheel_rail_friction": self.task_state["wheel_rail_friction"],
            "track_yaw_rad": self.task_state["track_yaw_rad"],
            "train_heading_rad": self.task_state["train_heading_rad"],
            "geometry_scale": MODEL_SCALE,
            "rail_length_m": 2 * RAIL_HALF_LENGTH_M,
            "locomotive_length_m": 2 * TRAIN_HALF_LENGTH_M,
            "wagon_length_m": 2 * WAGON_HALF_LENGTH_M,
            "interaction_mode": "grasp_locomotive_tow_wagon_release",
            "goal_body": "rail_return_wagon",
            "wagon_mass_kg": self.task_state["train_mass_kg"] * WAGON_MASS_RATIO,
            "minimum_tow_fraction": MIN_TOW_FRACTION,
            "minimum_tension_n": MIN_TENSION_N,
            "coupler_force_filter_s": COUPLER_FORCE_FILTER_S,
            "maximum_lift_m": MAX_LIFT_M,
            "coupler_type": "hook_and_eye_contact",
            "coupler_pull_separation_m": COUPLER_PULL_SEPARATION_M,
            "maximum_coupler_separation_m": MAX_COUPLER_SEPARATION_M,
            "minimum_docked_end_clearance_m": DOCKING_END_CLEARANCE_M,
            "rear_stop_type": "fixed_contact_buffer",
            "rear_stop_front_position_m": -travel_direction(self.task_state) * (RAIL_HALF_LENGTH_M - REAR_STOP_DEPTH_M),
            "rear_stop_wagon_position_m": -travel_direction(self.task_state) * REAR_STOP_WAGON_LIMIT_M,
            "initial_rear_stop_clearance_m": initial_rear_stop_clearance(self.task_state),
            "motion_model": "rail-guided travel with passive rolling wheels and axle resistance",
        }

    def get_metrics(self):
        return {
            "success": {"passed": bool(self._success), "subconditions": deepcopy(self._conditions)},
            "task_rule_violation": bool(self._violation),
            "violation_reasons": sorted(self._violation_reasons),
        }


register_task(
    "rail_return",
    TaskDefinition(
        env_factory=RailReturn,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": "rail_return",
            "instruction": (
                "Grasp the red locomotive and pull it forward to tow the blue wagon to the blue marked station. "
                "Do not touch the wagon or lift the train. Release the locomotive, withdraw the arm, "
                "and keep both vehicles stable."
            ),
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
