"""Pick-and-place task using the shared ShakeBench environment lifecycle."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any

import mujoco
import numpy as np

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.registry import (
    TaskDefinition,
    register_state_loader,
    register_task,
    validate_common_state_fields,
)
from shakebench.models.objects.shakebench_objects import DEFAULT_OBJECT_ID as TASK_DEFAULT_OBJECT_ID
from shakebench.models.objects.shakebench_objects import (
    GRASP_OPENING_ALLOWANCE_M,
    OBJECTS,
    PANDA_JAW_LIMIT_M,
    apple_pose_support,
    grasp_opening_gate_m,
)
from shakebench.models.objects.shakebench_objects import grasp_plan as object_grasp_plan
from shakebench.models.objects.shakebench_objects import (
    make_pick_place_object,
    object_frame_grasp_offset,
    registered_rest_pose,
    sample_apple_stable_quat_wxyz,
)
from shakebench.utils.core.rotations import compose_yaw_wxyz, relative_yaw_rad_wxyz
from shakebench.utils.evaluation.metrics import PICK_PLACE_SUCCESS_RULE, ShakeBenchMetrics, VibrationSuccessEvaluator
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.utils.simulation.isolator import CANONICAL_WORKTABLE_DIMENSIONS_M
from shakebench.utils.simulation.sampling import ContactCalibration

SURFACES = ("phenolic",)
TASK_SCHEMA_ID = "shakebench.task.v3"
TASK_VISUAL_REVISION = "three_objects_light_phenolic_crate.v2"


@dataclass(frozen=True)
class TaskSpec:
    """Serializable task selector; invalid combinations fail before compilation."""

    task_type: str = "pick_place"
    object_id: str = TASK_DEFAULT_OBJECT_ID

    def __post_init__(self):
        if not isinstance(self.task_type, str) or self.task_type != "pick_place":
            raise ValueError(f"unsupported task_type: {self.task_type!r}")
        if not isinstance(self.object_id, str) or self.object_id not in OBJECTS:
            raise ValueError(f"unsupported object_id: {self.object_id!r}")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | TaskSpec | None) -> TaskSpec:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping) or set(value) != {"task_type", "object_id"}:
            raise ValueError(
                "task must contain exactly task_type and object_id; "
                "surface_id belongs to the retired two-surface schema "
                f"({TASK_SCHEMA_ID})"
            )
        return cls(**dict(value))

    def to_dict(self):
        return asdict(self)

    @property
    def variant_id(self):
        return f"{self.task_type}.{self.object_id}"

    def pose_id(self, region="body"):
        """Name a distinct pose without changing the object's public ID."""

        return self.variant_id if region == "body" else f"{self.variant_id}.{region}"

    @property
    def surface_id(self):
        """Every variant uses the light-gray phenolic worktable."""

        return SURFACES[0]

    @property
    def table_sliding_mu(self):
        return float(OBJECTS[self.object_id]["table_mu"])

    @property
    def target_sliding_mu(self):
        # Experimental target coefficients are independent of the container's
        # visual material and match the tabletop pair for this object.
        return self.table_sliding_mu

    @property
    def object_mass_kg(self):
        return float(OBJECTS[self.object_id]["mass_kg"])

    @property
    def start_quat_wxyz(self):
        quat = tuple(float(value) for value in OBJECTS[self.object_id]["start_quat_wxyz"])
        norm = math.sqrt(sum(value * value for value in quat))
        if norm <= 0.0:
            raise ValueError(f"{self.object_id}: start quaternion must be non-zero")
        return tuple(value / norm for value in quat)

    @property
    def grasp(self):
        return self.grasp_plan()

    def grasp_plan(self, region="body"):
        return object_grasp_plan(self.object_id, region)

    def contract(self, region="body"):
        entry = OBJECTS[self.object_id]
        grasp = self.grasp_plan(region)
        return {
            "schema_id": TASK_SCHEMA_ID,
            **self.to_dict(),
            "object_asset": entry["asset"],
            "object_source": entry["source"],
            "object_source_instance": entry["source_instance"],
            "object_source_url": entry["source_url"],
            "object_source_license": entry["source_license"],
            "object_asset_scale": list(entry["asset_scale"]),
            "object_official_registry_scale": list(entry["official_asset_scale"]),
            "object_class": entry["object_class"],
            "object_support_lower_upper_radius_m": [float(value) for value in entry["support"]],
            "object_friction_class": entry["friction_class"],
            "table_object_sliding_mu": self.table_sliding_mu,
            "target_object_sliding_mu": self.target_sliding_mu,
            "finger_object_sliding_mu": 1.0,
            "object_mass_kg": self.object_mass_kg,
            "object_start_quat_wxyz": list(registered_rest_pose(self.object_id, region)[0]),
            "object_com_height_m": float(grasp.get("com_height_m", entry["com_height_m"])),
            "object_grasp": {
                "hold_width_m": float(grasp["hold_width_m"]),
                "pad_height_m": float(grasp["pad_height_m"]),
                "offset_xy_m": [float(value) for value in grasp["offset_xy_m"]],
                "yaw_free": bool(grasp.get("yaw_free", False)),
                **({"point_object_m": list(grasp["point_object_m"])} if "point_object_m" in grasp else {}),
                "jaw_limit_m": PANDA_JAW_LIMIT_M,
                "opening_allowance_m": GRASP_OPENING_ALLOWANCE_M,
                "pads_above_com": float(grasp["pad_height_m"])
                >= float(grasp.get("com_height_m", entry["com_height_m"])),
            },
            "task_visual_revision": TASK_VISUAL_REVISION,
            "table_surface": "light-gray phenolic worktable; the felt mat task was retired",
            "target_container": "single fixed crate shared by every variant",
            "surface_model": "flush rigid layer; fixed total worktable mass and top height",
            "inertia_model": "collision-geometry compile scaled to the design mass; visual and region geoms excluded",
            "mass_values_are": "per-object design masses, not density-derived compile values",
            "friction_values_are": "experimental contact coefficients for the phenolic tabletop, not measured material data",
            "stability_constraint": (
                "start pose is the measured free-settled rest pose; upright grasps close at or above "
                "the centre of mass, while the lying can is cradled below its axis"
            ),
            "success_rule": (
                "majority of collision vertices project inside the crate footprint and the lowest XY-inside "
                "collision point is below the rim without floor penetration, after actual jaw opening and "
                "loss of all gripper contact; no force, velocity, orientation or dwell gate"
            ),
            "success_semantics": PICK_PLACE_SUCCESS_RULE,
            "qualification": "pending_task_variant_requalification",
        }


def task_variants() -> tuple[TaskSpec, ...]:
    """Return one task selector per object; poses are selected by grasp region."""

    return tuple(TaskSpec(object_id=object_id) for object_id in OBJECTS)


def task_pose_variants() -> tuple[tuple[TaskSpec, str], ...]:
    """Return the same object-pose variants used by state sampling."""
    return tuple((spec, region) for spec in task_variants() for region in POSE_REGIONS.get(spec.object_id, ("body",)))


@dataclass(frozen=True)
class PickPlaceTaskContext:
    """Public immutable task geometry of the current world-fixed assembly."""

    object_collision_radius_m: float
    object_collision_lower_support_m: float
    object_collision_upper_support_m: float
    object_start_pose_lower_support_m: float
    object_grasp_pad_height_m: float
    object_grasp_opening_m: float
    worktable_size_xy_m: tuple[float, float] = (0.65, 0.60)
    target_frame_origin_in_worktable_m: tuple[float, float, float] = (-0.10, 0.17, 0.042)
    table_surface_z_in_worktable_m: float = 0.03
    # Grasp options accompany the required object geometry published by the environment.
    object_grasp_preopening_m: float = 0.080
    # Circular XY grasps keep the current wrist yaw instead of following object yaw.
    object_grasp_yaw_free: bool = False
    object_grasp_vertical_tolerance_m: float = 0.020
    # World-y wrist tilt; 0 keeps the historical top-down orientation.
    object_grasp_pitch_rad: float = 0.0
    object_grasp_offset_object_m: tuple[float, ...] = (0.0, 0.0)
    # Standoff from the contact point, in the object frame.
    object_grasp_insertion_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: World-frame yaw this episode's state applied to the registered start
    #: pose.  The oracle rotates its qualified grasp orientation with it so a
    #: randomized facing direction keeps the qualified pad geometry.
    object_pose_yaw_offset_rad: float = 0.0
    finger_pad_tool_support_offsets_m: tuple[float, ...] = (0.0, 0.0, 0.0934)
    support_topology_id: str = "deck_robot_base_plus_isolated_worktable"

    def __post_init__(self) -> None:
        size = np.asarray(self.worktable_size_xy_m, dtype=float)
        origin = np.asarray(self.target_frame_origin_in_worktable_m, dtype=float)
        offsets = np.asarray(self.finger_pad_tool_support_offsets_m, dtype=float)
        if size.shape != (2,) or not np.all(np.isfinite(size)) or np.any(size <= 0.0):
            raise ValueError("worktable_size_xy_m must be finite positive length two")
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("target_frame_origin_in_worktable_m must be finite length three")
        if offsets.shape != (3,) or not np.all(np.isfinite(offsets)):
            raise ValueError("finger_pad_tool_support_offsets_m must be finite length three")
        for name in (
            "table_surface_z_in_worktable_m",
            "object_collision_radius_m",
            "object_collision_lower_support_m",
            "object_collision_upper_support_m",
            "object_start_pose_lower_support_m",
            "object_grasp_pad_height_m",
            "object_grasp_opening_m",
            "object_grasp_vertical_tolerance_m",
            "object_pose_yaw_offset_rad",
        ):
            if not np.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if (
            self.object_collision_radius_m <= 0.0
            or self.object_collision_lower_support_m >= self.object_collision_upper_support_m
        ):
            raise ValueError("object collision support bounds are invalid")
        if not isinstance(self.support_topology_id, str) or not self.support_topology_id:
            raise ValueError("support_topology_id must be nonempty")
        if not isinstance(self.object_grasp_yaw_free, bool):
            raise ValueError("object_grasp_yaw_free must be a boolean")
        if not np.isfinite(self.object_grasp_pitch_rad) or abs(self.object_grasp_pitch_rad) > np.pi / 2:
            raise ValueError("grasp pitch must be finite and within a quarter turn")
        insertion = np.asarray(self.object_grasp_insertion_offset_m, dtype=float)
        if insertion.shape != (3,) or not np.all(np.isfinite(insertion)):
            raise ValueError("object_grasp_insertion_offset_m must be finite length three")
        offset = np.asarray(self.object_grasp_offset_object_m, dtype=float)
        if offset.shape not in {(2,), (3,)} or not np.all(np.isfinite(offset)):
            raise ValueError("object_grasp_offset_object_m must be finite length two or three")
        if self.object_grasp_pitch_rad and offset.shape != (3,):
            raise ValueError("a tilted grasp requires a full three-dimensional material point")
        if not 0.0 < float(self.object_grasp_opening_m) < 0.080:
            raise ValueError("object_grasp_opening_m must fit the compiled Panda jaw")
        if not self.object_grasp_opening_m < self.object_grasp_preopening_m <= 0.080:
            raise ValueError("pregrasp opening must exceed the hold gate and fit the Panda jaw")
        if float(self.object_grasp_pad_height_m) <= 0.0:
            raise ValueError("object_grasp_pad_height_m must be positive")
        if self.object_grasp_vertical_tolerance_m <= 0.0:
            raise ValueError("object_grasp_vertical_tolerance_m must be positive")

    @property
    def worktable_half_extents_xy_m(self) -> tuple[float, float]:
        return tuple(float(value) for value in np.asarray(self.worktable_size_xy_m, dtype=float) / 2.0)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | PickPlaceTaskContext) -> PickPlaceTaskContext:
        """Read published geometry; absent object dimensions never fall back to another object."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("PickPlace requires the environment task_context mapping")
        value = value.get("task_context", value)
        if not isinstance(value, Mapping):
            raise ValueError("task_context must be a mapping")
        worktable = value.get("worktable", {})
        obj = value.get("object", {})
        target = value.get("target_container", {})
        if not all(isinstance(item, Mapping) for item in (worktable, obj, target)):
            raise ValueError("worktable, object and target_container context must be mappings")
        envelope = obj.get("collision_envelope", {})
        if not isinstance(envelope, Mapping):
            raise ValueError("object collision_envelope must be a mapping")
        aliases = {
            "worktable_size_xy_m": worktable.get("dimensions_m"),
            "target_frame_origin_in_worktable_m": target.get("frame_origin_m"),
            "object_collision_radius_m": envelope.get("support_radius_m"),
            "object_collision_lower_support_m": envelope.get("lower_support_z_m"),
            "object_collision_upper_support_m": envelope.get("upper_support_z_m"),
            "object_start_pose_lower_support_m": obj.get("start_pose_lower_support_m"),
            "object_grasp_pad_height_m": obj.get("grasp_pad_height_m"),
            "object_grasp_opening_m": obj.get("grasp_opening_m"),
            "object_grasp_offset_object_m": obj.get("grasp_offset_object_m"),
        }
        values = {field.name: value[field.name] for field in fields(cls) if field.name in value}
        for name, item in aliases.items():
            if name not in values and item is not None:
                values[name] = item
        missing = [field.name for field in fields(cls) if field.default is MISSING and field.name not in values]
        if missing:
            raise ValueError("missing PickPlace task geometry: " + ", ".join(missing))
        vectors = {
            "worktable_size_xy_m",
            "target_frame_origin_in_worktable_m",
            "object_grasp_offset_object_m",
            "object_grasp_insertion_offset_m",
            "finger_pad_tool_support_offsets_m",
        }
        for name, item in values.items():
            if name in vectors:
                values[name] = tuple(float(v) for v in item)
            elif name == "support_topology_id":
                values[name] = str(item)
            elif name != "object_grasp_yaw_free":
                values[name] = float(item)
        if "worktable_size_xy_m" in values:
            values["worktable_size_xy_m"] = values["worktable_size_xy_m"][:2]
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["worktable_half_extents_xy_m"] = list(self.worktable_half_extents_xy_m)
        return result


TASK_TYPE = "pick_place"
TASK_VERSION = 2
STATE_SCHEMA = "shakebench.pick_place.states"
SCHEMA_VERSION = 1
DEFAULT_OBJECT_ID = "can"
DEFAULT_GRASP_REGION = "body"
OBJECT_START_XY_M = (-0.10, -0.13)
START_XY_HALF_RANGE_M = 0.08
TABLE_EDGE_MARGIN_M = 0.008
POSE_REGIONS = {"mug": ("body", "side_double_wall"), "can": ("body", "side")}
OBJECT_START_CLEARANCE_M = 0.001
FINGER_OBJECT_SLIDING_MU = 1.0
OBJECT_CONTACT_BIT = 2
RESET_SETTLE_DURATION_S = 0.5
DEFAULT_GRASP_PREOPENING_M = 0.080
DEFAULT_GRASP_YAW_FREE = False
DEFAULT_GRASP_VERTICAL_TOLERANCE_M = 0.020
DEFAULT_GRASP_PITCH_RAD = 0.0
DEFAULT_GRASP_INSERTION_OFFSET_M = (0.0, 0.0, 0.0)


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    variants = {}
    for spec, region in task_pose_variants():
        variants.setdefault(spec.object_id, {"strata": []})["strata"].append(
            {"object_id": spec.object_id, "grasp_region": region}
        )
    return variants


def default_state(object_id=DEFAULT_OBJECT_ID, *, grasp_region=DEFAULT_GRASP_REGION):
    """Return a deterministic development start in the existing PickPlace format."""
    task = TaskSpec(object_id=object_id)
    quat, lower_z = registered_rest_pose(task.object_id, grasp_region)
    if object_id == "apple":
        lower_z = apple_pose_support(quat)[0]
    return {
        "state_id": f"pick-place-{object_id}-{grasp_region}-000",
        "task": task.to_dict(),
        "grasp_region": grasp_region,
        "object_xy_m": list(OBJECT_START_XY_M),
        "object_yaw_rad": 0.0,
        "object_start_quat_wxyz": list(quat),
        "object_pose_worktable": [*OBJECT_START_XY_M, CANONICAL_WORKTABLE_DIMENSIONS_M[2] / 2 - lower_z, *quat],
        "object_initial_velocity": [0.0] * 6,
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }


def validate_state(state):
    """Validate explicit starts, table support and execution seeds."""
    validate_common_state_fields(state)
    required = set(default_state())
    if not required <= set(state) or set(state) - required - {"split"}:
        raise ValueError("pick_place state fields must match the explicit version 1 schema")
    if not isinstance(state["task"], Mapping):
        raise ValueError("task must be a pick_place mapping")
    spec = TaskSpec.from_mapping(state["task"])
    region = state["grasp_region"]
    if not isinstance(region, str) or not region:
        raise ValueError("grasp_region must be a nonempty string")
    registered, lower_z = registered_rest_pose(spec.object_id, region)
    try:
        xy = np.asarray(state["object_xy_m"], dtype=float)
        quat = np.asarray(state["object_start_quat_wxyz"], dtype=float)
        pose = np.asarray(state["object_pose_worktable"], dtype=float)
        velocity = np.asarray(state["object_initial_velocity"], dtype=float)
        yaw, t0 = float(state["object_yaw_rad"]), float(state["t0_s"])
    except (TypeError, ValueError):
        raise ValueError("object pose, velocity and t0_s must be finite numbers") from None
    if (
        xy.shape != (2,)
        or not np.isfinite(xy).all()
        or quat.shape != (4,)
        or not np.isfinite(quat).all()
        or not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-6, rtol=0)
        or pose.shape != (7,)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[:2], xy, atol=1e-12, rtol=0)
        or not np.allclose(pose[3:], quat, atol=1e-6, rtol=0)
        or velocity.shape != (6,)
        or np.any(velocity != 0)
        or not np.isfinite(yaw)
        or isinstance(state["object_yaw_rad"], bool)
    ):
        raise ValueError(
            "task states require a unit start pose, consistent position, zero velocity and nonnegative time"
        )
    # Apples allow full SO(3); other objects retain their registered rest pose plus yaw.
    if spec.object_id == "apple":
        lower_z, _, radius = apple_pose_support(quat)
    else:
        expected = compose_yaw_wxyz(registered, yaw)
        if not (np.allclose(quat, expected, atol=1e-6, rtol=0) or np.allclose(-quat, expected, atol=1e-6, rtol=0)):
            raise ValueError("object orientation must match its registered rest pose and yaw")
        radius = spec.grasp_plan(region).get("start_pose_support", OBJECTS[spec.object_id]["start_pose_support"])[2]
    if not np.isclose(pose[2], CANONICAL_WORKTABLE_DIMENSIONS_M[2] / 2 - lower_z, atol=1e-6, rtol=0):
        raise ValueError("object pose height must match its oriented collision support")
    if np.any(np.abs(xy) + radius + TABLE_EDGE_MARGIN_M > np.asarray(CANONICAL_WORKTABLE_DIMENSIONS_M[:2]) / 2):
        raise ValueError("object start pose must fit on the worktable with its edge margin")
    result = deepcopy(dict(state))
    result.update(
        object_xy_m=xy.tolist(),
        object_yaw_rad=yaw,
        object_start_quat_wxyz=quat.tolist(),
        object_pose_worktable=pose.tolist(),
        object_initial_velocity=velocity.tolist(),
        t0_s=t0,
    )
    return result


def load_states(payload):
    """Load explicit development states without official score authority."""
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported pick_place state schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("pick_place states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate pick_place state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


def sample_state(rng, *, object_id=DEFAULT_OBJECT_ID, grasp_region=DEFAULT_GRASP_REGION, split="train", state_id=None):
    """Sample XY, rest-pose yaw, vibration and IMU seeds from the supplied RNG."""
    if split not in ("train", "eval"):
        raise ValueError("split must be train or eval")
    state = default_state(object_id, grasp_region=grasp_region)
    yaw = float(rng.uniform(0, 2 * np.pi))
    registered, lower_z = registered_rest_pose(object_id, grasp_region)
    quat = compose_yaw_wxyz(registered, yaw)
    if object_id == "apple":
        quat = sample_apple_stable_quat_wxyz(float(rng.random()), yaw)
        lower_z = apple_pose_support(quat)[0]
    xy = (np.asarray(OBJECT_START_XY_M) + rng.uniform(-START_XY_HALF_RANGE_M, START_XY_HALF_RANGE_M, size=2)).tolist()
    state.update(
        state_id=state["state_id"] if state_id is None else state_id,
        split=split,
        object_xy_m=xy,
        object_yaw_rad=yaw,
        object_start_quat_wxyz=list(quat),
        object_pose_worktable=[*xy, CANONICAL_WORKTABLE_DIMENSIONS_M[2] / 2 - lower_z, *quat],
        excitation_seed=int(rng.integers(2**32)),
        imu_seed=int(rng.integers(2**32)),
        t0_s=float(rng.random()),
    )
    return validate_state(state)


class PickPlace(ShakeBenchEnv):
    """Place the selected object in the fixed target crate and release it."""

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        objects = {model.geom(n).id for n in self.task_object.contact_geoms}
        supports = {
            model.geom(n).id
            for n in self.table_contact_geom_names + self.target_bottom_geom_names + self.target_wall_geom_names
        }
        fingers = {model.geom(n).id for n in self.finger_pad_geom_names}
        return self._runtime_spec_for(
            self.object_body_id,
            objects,
            support_geoms=tuple(model.geom(n).id for n in self.target_bottom_geom_names),
            contact_rules=(
                ContactCalibration(tuple(objects), tuple(supports), support, True),
                ContactCalibration(tuple(objects), tuple(fingers), finger, True),
            ),
        )

    def device_observation(self):
        from shakebench.utils.sensing.expert import oracle_observation

        return {**oracle_observation(self), **self.table_imu_provider.observation()}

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
        self.task_spec = TaskSpec.from_mapping(self.task_state["task"])
        self.grasp_region = self.task_state["grasp_region"]
        registered_quat, self._start_lower_support = registered_rest_pose(self.task_spec.object_id, self.grasp_region)
        self.object_start_xy = np.asarray(self.task_state["object_xy_m"], dtype=float)
        quat = np.asarray(self.task_state["object_start_quat_wxyz"], dtype=float)
        self.object_start_quat_wxyz = quat / np.linalg.norm(quat)
        self._pose_yaw_offset = (
            0.0
            if self.task_spec.object_id == "apple"
            else relative_yaw_rad_wxyz(registered_quat, self.object_start_quat_wxyz)
        )
        if self.task_spec.object_id == "apple":
            self._start_lower_support = apple_pose_support(self.object_start_quat_wxyz)[0]
        self.success_evaluator = VibrationSuccessEvaluator()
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

    def _build_task_scene(self):
        friction = self.physics_profile.contact
        self.arena.add_target_container(
            friction=(self.task_spec.target_sliding_mu, friction["torsional_mu"], friction["rolling_mu"])
        )
        self.task_object = make_pick_place_object(self.task_spec.object_id)
        return [self.task_object]

    def _configure_task_model(self):
        gripper = self.robots[0].gripper["right"]
        pads = gripper.important_geoms
        self.finger_pad_geom_names = tuple(pads["left_fingerpad"] + pads["right_fingerpad"])
        names = self.arena.target_container_geom_names
        self.table_contact_geom_names = ("table_collision",)
        self.target_bottom_geom_names = (names["bottom"],)
        self.target_wall_geom_names = tuple(
            value for key, value in names.items() if key.startswith("wall_") and not key.endswith("_visual")
        )
        self.target_collision_geom_names = self.target_bottom_geom_names + self.target_wall_geom_names
        for partners, mu, finger in (
            (self.table_contact_geom_names, self.task_spec.table_sliding_mu, False),
            (self.target_collision_geom_names, self.task_spec.target_sliding_mu, False),
            (self.finger_pad_geom_names, FINGER_OBJECT_SLIDING_MU, True),
        ):
            attributes = self.physics_profile.pair_attributes(mu, finger_contact=finger)
            for partner in partners:
                self.model.worldbody.find(f".//geom[@name='{partner}']").set("conaffinity", str(OBJECT_CONTACT_BIT))
                for geom in self.task_object.contact_geoms:
                    ET.SubElement(self.model.contact, "pair", geom1=geom, geom2=partner, **attributes)
        target = self.arena.target_container_spec
        self.target_frame_local_origin_m = np.array(
            [*target["center_xy_m"], self.arena.table_half_size[2] + target["bottom_thickness_m"]]
        )
        self.target_inner_xy_m = tuple(target["inner_xy_m"])
        self.object_body_name = self.task_object.root_body
        self.deck_body_name = self.deck_driver.config.deck_body_name
        self.metrics = ShakeBenchMetrics(
            object_body_name=self.object_body_name,
            object_geom_names=self.task_object.contact_geoms,
            robot_base_body_name=self.robot_base_body_name,
            worktable_body_name=self.worktable_body_name,
            target_frame_local_origin_m=self.target_frame_local_origin_m,
            target_inner_xy_m=self.target_inner_xy_m,
            target_rim_height_m=target["wall_height_m"],
            table_geom_names=self.table_contact_geom_names,
            target_bottom_geom_names=self.target_bottom_geom_names,
            target_wall_geom_names=self.target_wall_geom_names,
            finger_pad_geom_names=self.finger_pad_geom_names,
            gripper_body_name=self.gripper_body_name,
            gripper_joint_names=gripper.joints,
            gripper_actuator_names=gripper.actuators,
            release_opening_m=grasp_opening_gate_m(self.task_spec.object_id, self.grasp_region),
            deck_body_name=self.deck_body_name,
            deck_driver=self.deck_driver,
        )

    def _setup_task_references(self):
        self.object_body_id = self.sim.model.body_name2id(self.object_body_name)
        self.worktable_body_id = self.sim.model.body_name2id(self.worktable_body_name)
        self.robot_base_body_id = self.sim.model.body_name2id(self.robot_base_body_name)
        self.object_geom_ids = [self.sim.model.geom_name2id(name) for name in self.task_object.contact_geoms]

    def _reset_task_state(self):
        self.reset_settle_duration_s = 0.0
        if not self.deterministic_reset:
            self.sim.data.set_joint_qpos(
                self.task_object.joints[0],
                [
                    *(
                        self.arena.table_top_abs
                        + [*self.object_start_xy, -self._start_lower_support + OBJECT_START_CLEARANCE_M]
                    ),
                    *self.object_start_quat_wxyz,
                ],
            )
            self._settle()

    def _settle(self):
        model, data = self.sim.model._model, self.sim.data._data
        robot = self.robots[0]
        qpos = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
        qvel = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
        pose = data.qpos[qpos].copy()
        for _ in range(round(RESET_SETTLE_DURATION_S / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[qpos], data.qvel[qvel] = pose, 0.0
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError("non-finite pick-place reset")
        data.qvel[:], data.qacc_warmstart[:], data.time = 0.0, 0.0, 0.0
        self.reset_settle_duration_s = RESET_SETTLE_DURATION_S

    def _reset_task_metrics(self):
        self.metrics.reset()
        self.success_evaluator.reset()
        self._sample_metrics()

    def can_skip_intermediate_scores(self, bodies, body_ids, qpos, ctrl):
        """PickPlace has no violation or dwell rule. Always evaluate the last sample."""
        evaluator = self.success_evaluator
        if evaluator.latched or evaluator.candidate_since_s is not None or len(bodies) != self._control_steps:
            return False
        return self.metrics.entry_impossible(
            self.sim.model._model,
            bodies[:, body_ids.index(self.object_body_id)],
            bodies[:, body_ids.index(self.worktable_body_id)],
            qpos,
            ctrl,
            evaluator.thresholds.containment_epsilon_m,
        )

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        evaluation = self.success_evaluator.evaluate(self.metrics.success_snapshot(sample.view), time_s=sample_time_s)
        self._success = bool(evaluation.passed)
        if policy_step or round(sample_time_s / self.sim.model.opt.timestep) % self._control_steps == 0:
            self.metrics.update(sample.view, time_s=sample_time_s)
            self.metrics.attach_success(evaluation)

    def _sample_metrics(self):
        snapshot = self.metrics.update(self.sim, time_s=float(self.sim.data.time))
        evaluation = self.success_evaluator.evaluate(snapshot.success_snapshot, time_s=float(self.sim.data.time))
        self._success = bool(evaluation.passed)
        return self.metrics.attach_success(evaluation)

    def _get_task_metrics(self, *, update=False):
        if update:
            self._sample_metrics()
        return self.metrics.to_dict()

    def get_policy_task_context(self):
        entry = OBJECTS[self.task_spec.object_id]
        grasp = self.task_spec.grasp_plan(self.grasp_region)
        registered_quat, _ = registered_rest_pose(self.task_spec.object_id, self.grasp_region)
        offset = object_frame_grasp_offset(grasp, registered_quat)
        pad_height = grasp["pad_height_m"]
        if self.task_spec.object_id == "apple":
            offset = self.sim.model._model.body_ipos[self.object_body_id].copy()
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, self.object_start_quat_wxyz)
            pad_height = float((rotation.reshape(3, 3) @ offset)[2] - self._start_lower_support)
        return {
            "task_type": TASK_TYPE,
            "version": TASK_VERSION,
            "scoreable": False,
            "task": self.task_spec.contract(self.grasp_region),
            "geometry_profile": self.geometry_profile["profile_id"],
            "physics_profile": self.physics_profile.profile_id,
            "target_container": dict(self.arena.target_container_spec),
            "task_context": {
                "worktable_size_xy_m": tuple(2 * self.arena.table_half_size[:2]),
                "target_frame_origin_in_worktable_m": tuple(self.target_frame_local_origin_m),
                "table_surface_z_in_worktable_m": float(self.arena.table_half_size[2]),
                "object_collision_radius_m": entry["support"][2],
                "object_collision_lower_support_m": entry["support"][0],
                "object_collision_upper_support_m": entry["support"][1],
                "object_start_pose_lower_support_m": self._start_lower_support,
                "object_grasp_pad_height_m": pad_height,
                "object_grasp_opening_m": grasp_opening_gate_m(self.task_spec.object_id, self.grasp_region),
                "object_grasp_preopening_m": grasp.get("preopening_m", DEFAULT_GRASP_PREOPENING_M),
                "object_grasp_yaw_free": bool(grasp.get("yaw_free", DEFAULT_GRASP_YAW_FREE)),
                "object_grasp_vertical_tolerance_m": grasp.get(
                    "vertical_tolerance_m", DEFAULT_GRASP_VERTICAL_TOLERANCE_M
                ),
                "object_grasp_pitch_rad": grasp.get("pitch_rad", DEFAULT_GRASP_PITCH_RAD),
                "object_grasp_offset_object_m": tuple(offset),
                "object_grasp_insertion_offset_m": tuple(
                    grasp.get("insertion_offset_object_m", DEFAULT_GRASP_INSERTION_OFFSET_M)
                ),
                "object_pose_yaw_offset_rad": self._pose_yaw_offset,
                "support_topology_id": self.geometry_profile["profile_id"],
            },
        }


def _state_fingerprint(state):
    result = {
        key: value
        for key, value in state.items()
        if key not in {"state_id", "split", "object_yaw_rad", "object_pose_worktable"}
    }
    # The quaternion determines execution; q and -q describe the same rotation.
    quat = state["object_start_quat_wxyz"]
    sign = -1 if next(value for value in quat if value != 0) < 0 else 1
    result["object_start_quat_wxyz"] = [sign * value if value else 0.0 for value in quat]
    return result


def _pick_place_description(state):
    spec = TaskSpec.from_mapping(state["task"])
    object_name = OBJECTS[spec.object_id]["instruction"]
    return {
        "task_id": spec.variant_id,
        "instruction": f"Pick up the {object_name} and place it in the crate.",
    }


register_task(
    "pick_place",
    TaskDefinition(
        env_factory=PickPlace,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=_pick_place_description,
        fingerprint=_state_fingerprint,
    ),
)
register_state_loader(STATE_SCHEMA, load_states)

__all__ = [
    "PickPlace",
    "TaskSpec",
    "PickPlaceTaskContext",
    "task_variants",
    "task_pose_variants",
    "default_state",
    "validate_state",
    "load_states",
    "state_variants",
    "sample_state",
]
