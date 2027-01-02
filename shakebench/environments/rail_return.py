"""Grasp a locomotive and tow its passive wagon through an interlocking hook-and-eye coupler.

The arm pulls along the rail. Passive vertical slides let the wheels carry the load with limited lift.
Eight passive axles turn against bearing resistance, with viscous drag along the track.
A passive trackside detent retains the wagon at the station.
The rear buffer prevents backward run-off.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy

import mujoco
import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.registry import (
    TaskDefinition,
    register_state_loader,
    register_task,
    validate_common_state_fields,
)
from shakebench.models.objects.shakebench_objects import (
    COUPLER_PULL_SEPARATION_M,
    DESIGN_TRAIN_HALF_LENGTH_M,
    DETENT_SEAT_HALF_WIDTH_M,
    INITIAL_SEPARATION_M,
    MAX_COUPLER_SEPARATION_M,
    MIN_COUPLER_SEPARATION_M,
    MODEL_SCALE,
    RAIL_HALF_LENGTH_M,
    RAIL_X_M,
    REAR_STOP_DEPTH_M,
    TARGET_HALF_WIDTH_M,
    WAGON_HALF_LENGTH_M,
    WAGON_MASS_RATIO,
    WAGON_WHEEL_NAMES,
    add_rail_return_assembly,
)
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.utils.simulation.sampling import ContactCalibration, contact_force

STATE_SCHEMA = "shakebench.rail_return.states"
TASK_VERSION = 13
COMPATIBLE_STATE_VERSIONS = (9, 10, 11, 12, TASK_VERSION)
TRACK_MAX_YAW_RAD = np.pi / 6
TRAIN_HALF_LENGTH_M = DESIGN_TRAIN_HALF_LENGTH_M * MODEL_SCALE
TRAVEL_LIMIT_M = RAIL_HALF_LENGTH_M - TRAIN_HALF_LENGTH_M - 0.005
SPEED_LIMIT_M_S = 0.025
HOLD_DURATION_S = 2.0
PARKING_RULE = "towed_into_station_hold"
RELEASE_DISTANCE_M = 0.10
CONTACT_HEIGHT_TOLERANCE_M = 0.0005
MIN_TENSION_N = 0.005  # Rolling bearings need less traction than the former fixed-axle sliding model.
COUPLER_FORCE_FILTER_S = 0.05
PAD_CONTACT_GRACE_S = 0.002
TOW_CONTINUITY_S = 0.25
MIN_APPROACH_TOW_M = TARGET_HALF_WIDTH_M
MAX_COAST_TO_STATION_M = TARGET_HALF_WIDTH_M
WAGON_TRAVEL_LIMIT_M = RAIL_HALF_LENGTH_M - WAGON_HALF_LENGTH_M - 0.005
MIN_INITIAL_CLEARANCE_M = 0.06
MAX_INITIAL_CLEARANCE_M = 0.10
DOCKING_END_CLEARANCE_M = 0.025
REAR_STOP_WAGON_LIMIT_M = RAIL_HALF_LENGTH_M - REAR_STOP_DEPTH_M - WAGON_HALF_LENGTH_M
REAR_STOP_INITIAL_GAP_M = 0.002


def travel_direction(state):
    return 1.0 if state["train_heading_rad"] == 0.0 else -1.0


def initial_wagon_position(state):
    return state["train_position_m"] - travel_direction(state) * INITIAL_SEPARATION_M


def initial_rear_stop_clearance(state):
    return REAR_STOP_WAGON_LIMIT_M + travel_direction(state) * initial_wagon_position(state)


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    return {"default": {"strata": [{"side": -1}, {"side": 1}]}}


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
    validate_common_state_fields(state)
    fields = set(default_state())
    if not fields <= set(state) or set(state) - fields - {"split"}:
        raise ValueError("rail_return state fields must match the task schema")
    task = state["task"]
    version = task.get("version") if isinstance(task, Mapping) else None
    if (
        type(version) is not int
        or version not in COMPATIBLE_STATE_VERSIONS
        or task != {"task_type": "rail_return", "version": version}
    ):
        raise ValueError(f"unsupported rail_return task version {version!r}")
    # Preserve legacy launch coordinates and label the current dynamics on replay.
    result = deepcopy(dict(state))
    result["task"]["version"] = TASK_VERSION
    for key, minimum, maximum in (
        ("train_position_m", -TRAVEL_LIMIT_M, TRAVEL_LIMIT_M),
        ("station_position_m", -RAIL_HALF_LENGTH_M + TARGET_HALF_WIDTH_M, RAIL_HALF_LENGTH_M - TARGET_HALF_WIDTH_M),
        ("track_yaw_rad", -TRACK_MAX_YAW_RAD, TRACK_MAX_YAW_RAD),
        ("train_heading_rad", 0.0, np.pi),
        ("train_mass_kg", 0.08, 0.50),
        ("wheel_rail_friction", 0.03, 0.40),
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
    result["t0_s"] = float(state["t0_s"])
    return result


def sample_state(rng, *, split="train", state_id=None, side=None):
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
            "state_id": "rail-return-sampled" if state_id is None else state_id,
            "split": split,
            "train_position_m": station - direction * (distance - INITIAL_SEPARATION_M),
            "station_position_m": station,
            "excitation_seed": int(rng.integers(2**32)),
            "imu_seed": int(rng.integers(2**32)),
            "track_yaw_rad": float(rng.uniform(-TRACK_MAX_YAW_RAD, TRACK_MAX_YAW_RAD)),
            "train_heading_rad": float(0.0 if side < 0 else np.pi),
        }
    )


def sample_state_group(rng, *, split, side, state_ids):
    """Preserve conditional launch draws for five worlds sharing a rail model."""
    anchor = sample_state(rng, split=split, side=side)
    direction = -side
    y = direction * anchor["station_position_m"]
    base = INITIAL_SEPARATION_M + TRAIN_HALF_LENGTH_M + TARGET_HALF_WIDTH_M
    lower = base + MIN_INITIAL_CLEARANCE_M
    upper = min(base + MAX_INITIAL_CLEARANCE_M, y + REAR_STOP_WAGON_LIMIT_M - REAR_STOP_INITIAL_GAP_M)
    station_upper = (
        RAIL_HALF_LENGTH_M
        - TRAIN_HALF_LENGTH_M
        - DOCKING_END_CLEARANCE_M
        - MAX_COUPLER_SEPARATION_M
        - TARGET_HALF_WIDTH_M
    )
    c = station_upper + REAR_STOP_WAGON_LIMIT_M - REAR_STOP_INITIAL_GAP_M
    if not lower < upper < c:
        raise ValueError("sampled model has no nondegenerate conditional launch interval")
    rows = []
    for state_id in state_ids:
        while True:
            distance = float(rng.uniform(lower, upper))
            if rng.random() <= (c - upper) / (c - distance):
                break
        rows.append(
            validate_state(
                {
                    **anchor,
                    "state_id": state_id,
                    "train_position_m": anchor["station_position_m"] - direction * (distance - INITIAL_SEPARATION_M),
                    "excitation_seed": int(rng.integers(2**32)),
                    "imu_seed": int(rng.integers(2**32)),
                }
            )
        )
    return rows


def load_states(payload):
    """Load the explicit state schema through the shared collection interface."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] not in COMPATIBLE_STATE_VERSIONS
    ):
        raise ValueError("unsupported rail_return schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class RailReturn(ShakeBenchEnv):
    """Tow a wagon with a grasped locomotive, release, and verify stable parking."""

    _refresh_robot_state_on_reset = False

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        pads = self.robots[0].gripper["right"].important_geoms
        fingers = {model.geom(n).id for n in pads["left_fingerpad"] + pads["right_fingerpad"]}
        objects = self.train_geom_ids | self.wagon_geom_ids
        supports = self.rail_geom_ids | self.rear_stop_geom_ids
        fingers = {
            i
            for i in range(model.ngeom)
            if (model.geom(i).name or "").startswith("gripper0_right_") and model.geom(i).name.endswith("_collision")
        }
        return self._runtime_spec_for(
            self.train_body_id,
            objects,
            bodies=(self.wagon_body_id, self.track_body_id),
            contact_rules=(
                ContactCalibration(tuple(objects), tuple(supports), support),
                ContactCalibration(tuple(objects), tuple(fingers), finger),
            ),
            geom_solref=((tuple(objects | supports), support),),
        )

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
        self.reset_task_metrics()
        super().__init__(
            robots=robots,
            task_state=self.task_state,
            physics_profile=physics_profile,
            geometry_profile=geometry_profile,
            vibration=vibration,
            imu_mode=imu_mode,
            imu_seed=imu_seed,
            use_object_obs=use_object_obs,
            controller_configs=controller_configs,
            **kwargs,
        )

    def layout_batch_xml(self):
        """Exclude only transforms and heading-specific meshes supplied per world."""
        root = ET.fromstring(super().device_batch_xml())
        # mj_saveLastXML exports the compiler's per-layout visualization scale.
        # Keep it in each original renderer. It is not an MJWarp physics field.
        statistic = root.find("statistic")
        if statistic is not None:
            statistic.attrib.pop("meansize", None)
            # The solver uses this one. MJWarpBatch uploads a separate value for each world.
            statistic.attrib.pop("meaninertia", None)
            if not statistic.attrib and not len(statistic):
                root.remove(statistic)
        for mesh in root.iter("mesh"):
            if mesh.get("file", "").endswith(".obj") and mesh.get("content_type") == "model/obj":
                mesh.attrib.pop("content_type")
        track = root.find(".//body[@name='rail_return_track']")
        for part in track.iter():
            name = part.get("name", "")
            if name in {"rail_return_track", "rail_return_train", "rail_return_wagon"}:
                part.attrib.pop("quat", None)
            elif name in {"rail_return_travel", "rail_return_wagon_travel"}:
                part.attrib.pop("axis", None)
            elif name in {
                "rail_return_station",
                "rail_return_station_detent",
                "rail_return_wagon_detent_pin",
            } or name.startswith(("rail_return_rear_stop_", "rail_return_pin_0_", "rail_return_pin_22_")):
                part.attrib.pop("pos", None)
            elif name in {"rail_return_tie_0_visual", "rail_return_tie_22_visual"}:
                part.attrib.pop("mesh", None)
            elif name == "rail_return_wagon_detent_pin_visual":
                part.attrib.pop("quat", None)
                part.attrib.pop("pos", None)
        return ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)

    def _build_task_scene(self):
        assembly = add_rail_return_assembly(self.arena, state=self.task_state)
        self.rail_geom_names = assembly["rail_geom_names"]
        self.train_geom_names = assembly["train_geom_names"]
        self.wheel_geom_names = assembly["wheel_geom_names"]
        self.rail_return_visual_geom_names = assembly["rail_return_visual_geom_names"]
        self.wagon_geom_names = assembly["wagon_geom_names"]
        self.hook_geom_names = assembly["hook_geom_names"]
        self.eye_geom_names = assembly["eye_geom_names"]
        self.rear_stop_geom_names = assembly["rear_stop_geom_names"]
        return []

    def _configure_task_model(self):
        robot = self.robots[0]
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

    def _setup_task_references(self):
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

    def _reset_task_state(self):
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

    def _reset_task_metrics(self):
        self.reset_task_metrics()

    def reset_task_metrics(self):
        self._success = self._violation = False
        self._candidate_since = None
        self._longest_hold = 0.0
        self._conditions = {}
        self._tow_distance = 0.0
        self._pad_contact_times = [-np.inf, -np.inf]
        self._tow_start = self._last_traction_time = None
        self._peak_tow_position = 0.0
        self._net_traction = 0.0
        self._active_tow_seen = self._towed_into_station = False
        self._previous_wagon_position = initial_wagon_position(self.task_state)
        self._previous_train_position = self.task_state["train_position_m"]
        self._filtered_coupler_force = 0.0
        self._force_sample_time_s = 0.0
        self._violation_reasons = set()

    def _record_station_arrival(self, time_s, previous, wagon, entry, inside, traction):
        """Associate this visit to the station with a recent net advance under traction."""
        if self._towed_into_station and not inside:
            self._towed_into_station = False
            self._tow_start = None
        if self._towed_into_station:
            return
        if self._tow_start is not None and (
            time_s - self._last_traction_time > TOW_CONTINUITY_S
            or self._peak_tow_position - wagon > DETENT_SEAT_HALF_WIDTH_M
        ):
            self._tow_start = None
        if traction:
            if self._tow_start is None:
                self._tow_start = previous
                self._peak_tow_position = previous
                self._net_traction = 0.0
            self._last_traction_time = time_s
            self._peak_tow_position = max(self._peak_tow_position, wagon)
        if self._tow_start is None:
            return
        advance = wagon - previous
        self._net_traction = max(0.0, self._net_traction + (advance if traction else min(0.0, advance)))
        self._active_tow_seen = self._active_tow_seen or bool(self._net_traction >= MIN_APPROACH_TOW_M)
        self._towed_into_station = bool(
            inside
            and self._tow_start < entry
            and min(wagon - self._tow_start, self._net_traction) >= MIN_APPROACH_TOW_M
            and advance > 0
            and self._peak_tow_position >= entry - MAX_COAST_TO_STATION_M
        )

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
        pad_contacts,
        wagon_robot_contact,
        consist_contact,
        coupler_force_n,
    ):
        """Accumulate qualifying forward towing and check retention at every physics tick."""
        direction = travel_direction(self.task_state)
        station = self.task_state["station_position_m"]
        values = [position, speed, normal, wagon_position, wagon_speed, wagon_normal, coupler_force_n]
        finite = bool(np.isfinite(values).all())
        reasons = []
        if not finite:
            reasons.append("nonfinite_state")
        if abs(position) > TRAVEL_LIMIT_M or abs(wagon_position) > WAGON_TRAVEL_LIMIT_M:
            reasons.append("left_usable_rail")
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
        wagon_advance = direction * (wagon_position - self._previous_wagon_position)
        locomotive_forward = direction * (position - self._previous_train_position) > 0
        for index, contact in enumerate(pad_contacts):
            if released:
                self._pad_contact_times[index] = -np.inf
            elif contact:
                self._pad_contact_times[index] = time_s
        grasped = all(pad_contacts)
        recent_grasp = all(time_s - last <= PAD_CONTACT_GRACE_S + 1e-9 for last in self._pad_contact_times)
        forward_pull = bool(
            self._filtered_coupler_force >= MIN_TENSION_N
            and wagon_advance > 0
            and locomotive_forward
            and supported
            and wagon_supported
            and not self._violation
        )
        towing = grasped and forward_pull and coupler_force_n >= -MIN_TENSION_N
        inside = abs(wagon_position - station) <= TARGET_HALF_WIDTH_M
        if finite and not self._violation:
            self._record_station_arrival(
                time_s,
                direction * self._previous_wagon_position,
                direction * wagon_position,
                direction * station - TARGET_HALF_WIDTH_M,
                inside,
                recent_grasp and forward_pull,
            )
        if towing:
            remaining = max(0.0, direction * (station - self._previous_wagon_position))
            self._tow_distance += min(wagon_advance, remaining)
        if finite:
            self._previous_wagon_position = wagon_position
            self._previous_train_position = position
        slow = max(abs(speed), abs(wagon_speed)) <= SPEED_LIMIT_M_S
        safe_release = supported and wagon_supported and released and not self._violation
        seated = abs(wagon_position - station) <= DETENT_SEAT_HALF_WIDTH_M
        if not (safe_release and seated):
            self._candidate_since = None
        elif self._candidate_since is None and slow:
            self._candidate_since = time_s
        elapsed = 0.0 if self._candidate_since is None else time_s - self._candidate_since
        self._longest_hold = max(self._longest_hold, elapsed)
        parked = elapsed >= HOLD_DURATION_S - 1e-9
        self._success = parked and self._towed_into_station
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
            "active_tow_seen": self._active_tow_seen,
            "towed_into_station": self._towed_into_station,
            "hold_elapsed_s": float(elapsed),
            "longest_hold_s": float(self._longest_hold),
            "wagon_seated": bool(seated),
            "rail_parked": bool(parked),
        }

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        data = sample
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
                contact_force(sample.model, data, index, force)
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
            (left, right),
            wagon_robot,
            consist,
            coupling_force,
        )

    def get_policy_task_context(self):
        model = self.sim.model._model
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
            "success_rule": PARKING_RULE,
            "detent_seat_half_width_m": DETENT_SEAT_HALF_WIDTH_M,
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
            "minimum_approach_tow_m": MIN_APPROACH_TOW_M,
            "maximum_coast_to_station_m": MAX_COAST_TO_STATION_M,
            "tow_continuity_s": TOW_CONTINUITY_S,
            "pad_contact_grace_s": PAD_CONTACT_GRACE_S,
            "minimum_tension_n": MIN_TENSION_N,
            "coupler_force_filter_s": COUPLER_FORCE_FILTER_S,
            "wheel_lift_clearance_m": float(model.jnt_range[model.dof_jntid[self.normal_dof_id], 1]),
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

    def _get_task_metrics(self):
        return {
            "success_rule": PARKING_RULE,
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
                "Pull the red locomotive to tow the blue wagon to the blue station. "
                "Release the locomotive and withdraw. Do not touch the wagon or lift the train."
            ),
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
