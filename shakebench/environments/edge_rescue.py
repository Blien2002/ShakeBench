"""Rescue a free object before vibration carries it off a finite tabletop.

The object has six unconstrained degrees of freedom. Only reset writes its pose;
there are no object actuators, guide joints, walls, or scripted external forces.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from math import hypot
from pathlib import Path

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
from shakebench.models.objects.shakebench_objects import EDGE_RESCUE_VARIANTS as VARIANTS
from shakebench.models.objects.shakebench_objects import (
    TARGET_SURFACE_SLIDING_MU,
    add_edge_rescue_object,
    add_tabletop_pad,
    add_task_target,
)
from shakebench.models.objects.shakebench_objects import edge_rescue_variant_spec as variant_spec
from shakebench.utils.simulation.geometry import (
    DEFAULT_GEOMETRY_PROFILE,
    mesh_projected_area_fraction,
    projected_area_fraction,
)
from shakebench.utils.simulation.sampling import ContactCalibration, body_velocity
from shakebench.utils.vibration.vibration_scenarios import SCENARIO_MODE

MIN_SAFE_PROJECTION_FRACTION = 0.90
COLLECTION_SAFE_PROJECTION_FRACTION = 0.75
HOLD_DURATION_S = 0.4
LEGACY_HOLD_DURATION_S = 0.75
SUCCESS_PROTOCOL_VERSION = "shakebench.edge_rescue.success.12"
IN_ZONE_HOLD_RULE = "in_zone"


def edge_rescue_success_criteria(state, *, purpose="evaluation", program=None):
    """Resolve the hold and projected-area criteria for the episode's actual excitation."""
    if purpose not in ("evaluation", "collection"):
        raise ValueError("EdgeRescue success purpose must be evaluation or collection")
    version = state["task"]["version"]
    rule = "projected_area_fraction" if version >= 3 else "whole_footprint"
    criteria = {
        "protocol_version": "shakebench.edge_rescue.success.1" if purpose == "collection" else SUCCESS_PROTOCOL_VERSION,
        "purpose": purpose,
        "safe_zone_rule": rule,
        "safe_projection_min_fraction": (
            (COLLECTION_SAFE_PROJECTION_FRACTION if purpose == "collection" else MIN_SAFE_PROJECTION_FRACTION)
            if rule == "projected_area_fraction"
            else None
        ),
        "hold_rule": "continuous",
        "hold_duration_s": LEGACY_HOLD_DURATION_S if purpose == "collection" else HOLD_DURATION_S,
    }
    if (
        getattr(program, "mode", None) == SCENARIO_MODE
        and program.mode_params["scenario"] == "S3"
        and np.any(program.line_accel_amplitude)
    ):
        criteria["orbit_period_s"] = 1.0 / program.mode_params["latents"]["f0_hz"]
    if purpose == "evaluation":
        criteria.update(
            hold_rule=IN_ZONE_HOLD_RULE,
            instantaneous_speed_limits_apply=False,
            requires_support_at_completion=True,
        )
    elif "orbit_period_s" in criteria:
        criteria.update(
            protocol_version="shakebench.edge_rescue.success.2",
            hold_rule="released_in_zone_across_orbits",
            hold_duration_s=2 * criteria["orbit_period_s"],
            required_orbits=2,
            # Preserve the displacement budget implied by the original static hold.
            max_same_phase_drift_m=SPEED_LIMIT_M_S * LEGACY_HOLD_DURATION_S,
            requires_robot_contact=True,
            instantaneous_speed_limits_apply=False,
        )
    return criteria


STATE_SCHEMA = "shakebench.edge_rescue.states"
TASK_VERSION = 7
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
CURRENT_VARIANTS = ("tennis_ball", "tomato_soup_can", "apple")
YAW_VARIANTS = ("apple", "tomato_soup_can")
# Fixed Panda/table IK passed at x=-0.02; keep 2 cm inside that limit, including edge-gap extremes.
OPERABLE_SIDE_X_RANGE_M = (-0.20, -0.04)
REMOTE_SIDE_X_RANGE_M = (-0.06, OPERABLE_SIDE_X_RANGE_M[1])
# The outer contact, lowered approach and tilted wrist must all fit the fixed Panda workspace.
LEGACY_FAR_REACHABLE_X_RANGE_M = (0.07, 0.10)
FAR_REACHABLE_X_RANGES_M = {
    variant: tuple(round(SAFE_CENTER_XY_M[0] + offset, 6) for offset in (0.13, 0.16)) for variant in VARIANTS
}
FAR_REACHABLE_Y_RANGE_M = (-0.05, 0.05)


def safe_center_xy_m(state):
    """Saved v1-v5 records keep their original target and geometry."""
    return SAFE_CENTER_XY_M if state.get("task", {}).get("version", TASK_VERSION) >= 6 else LEGACY_SAFE_CENTER_XY_M


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    return {
        variant: {"strata": [{"variant": variant, "edge": edge} for edge in DEFAULT_EDGES]}
        for variant in CURRENT_VARIANTS
    }


def default_state(variant="tennis_ball"):
    """Explicit development state; gap is footprint clearance from the edge."""
    spec = variant_spec(variant)
    contact = spec.get("physics", {}).get("contact", {})
    state = {
        "state_id": "edge-rescue-000",
        "task": {
            "task_type": "edge_rescue",
            "version": TASK_VERSION,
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
    if variant in YAW_VARIANTS:
        state["yaw_rad"] = 0.0
    return state


def validate_state(state):
    validate_common_state_fields(state)
    if not isinstance(state, Mapping):
        raise ValueError("edge_rescue state fields must match task version")
    required = set(default_state())
    far_start = state.get("start_region") == "far_reachable"
    if far_start:
        required -= {"edge", "edge_gap_m", "edge_offset_m"}
        required |= {"start_region", "start_xy_m"}
    if not required <= set(state) or set(state) - required - {"split", "yaw_rad"}:
        raise ValueError("edge_rescue state fields must match task version")
    if (
        state["task"]
        not in tuple({"task_type": "edge_rescue", "version": version} for version in (4, 5, 6, TASK_VERSION))
        or type(state["task"]["version"]) is not int
    ):
        raise ValueError("expected edge_rescue task version 4 through 7; older object variants were removed")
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
    allowed = CURRENT_VARIANTS if state["task"]["version"] == TASK_VERSION else ("tennis_ball",)
    if state["variant"] not in allowed:
        raise ValueError(f"version {state['task']['version']} supports only {allowed}")
    if edge == "far":
        raise ValueError("the far edge has no operable starts for the fixed Panda/table layout")
    needs_yaw = state["variant"] in YAW_VARIANTS
    if ("yaw_rad" in state) != needs_yaw:
        raise ValueError(f"{state['variant']} yaw_rad is {'required' if needs_yaw else 'unsupported'}")
    result = deepcopy(dict(state))
    if far_start:
        xy = state["start_xy_m"]
        x_range = (
            FAR_REACHABLE_X_RANGES_M[state["variant"]]
            if state["task"]["version"] >= 6
            else LEGACY_FAR_REACHABLE_X_RANGE_M
        )
        bounds = (x_range, FAR_REACHABLE_Y_RANGE_M)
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
    if needs_yaw:
        value = state["yaw_rad"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 0 <= value < 2 * np.pi
        ):
            raise ValueError("yaw_rad must be finite in [0, 2*pi)")
        result["yaw_rad"] = float(value)
    if state["task"]["version"] == 1 and edge in ("left", "right") and result["edge_offset_m"] > -0.06:
        raise ValueError("side-edge starts require x <= -0.06 m for Panda reach")
    if (
        state["task"]["version"] >= 3
        and edge in ("left", "right")
        and not OPERABLE_SIDE_X_RANGE_M[0] <= result["edge_offset_m"] <= OPERABLE_SIDE_X_RANGE_M[1]
    ):
        raise ValueError(f"side-edge x must be inside the calibrated operable range {OPERABLE_SIDE_X_RANGE_M}")
    result["t0_s"] = float(state["t0_s"])
    return result


def sample_state(
    rng,
    *,
    split="train",
    state_id=None,
    edge=None,
    variant="tennis_ball",
    gap=None,
    remote_side=False,
    far_reachable=False,
):
    """Sample edge starts, or a reachable region beyond the safe zone for inward return strokes."""
    if far_reachable and (edge is not None or remote_side or gap is not None or variant not in VARIANTS):
        raise ValueError("far_reachable requires a selected variant without edge-gap or remote-side overrides")
    edge = str(rng.choice(("left", "right") if remote_side else DEFAULT_EDGES)) if edge is None else edge
    if remote_side and (edge not in ("left", "right") or variant not in VARIANTS):
        raise ValueError("remote_side requires a selected variant on the left or right edge")
    side_range = REMOTE_SIDE_X_RANGE_M if remote_side else OPERABLE_SIDE_X_RANGE_M
    state = {
        **default_state(variant),
        "state_id": "edge-rescue-sampled" if state_id is None else state_id,
        "split": split,
        "edge": edge,
        "variant": variant,
        "edge_gap_m": float(rng.uniform(0.008, 0.045) if gap is None else gap),
        "edge_offset_m": float(rng.uniform(-0.16, 0.16) if edge in ("near", "far") else rng.uniform(*side_range)),
        "excitation_seed": int(rng.integers(2**32)),
        "imu_seed": int(rng.integers(2**32)),
    }
    if variant in YAW_VARIANTS:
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
    quat = [1, 0, 0, 0] if near else [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    if variant in YAW_VARIANTS:
        yaw = state["yaw_rad"] / 2
        quat = np.array([np.cos(yaw), 0, 0, np.sin(yaw)])
        if variant == "tomato_soup_can":
            mujoco.mju_mulQuat(quat, quat.copy(), np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0]))
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quat, dtype=float))
    extent = object_extents(variant, matrix.reshape(3, 3))
    z = extent[2]
    if variant == "apple":
        rotation = matrix.reshape(3, 3)
        axis = 0 if near else 1
        outward = -1 if edge in ("near", "left") else 1
        extent[axis] = object_support(variant, outward * rotation[axis])
        z = object_support(variant, -rotation[2])
    if state.get("start_region") == "far_reachable":
        return np.r_[state["start_xy_m"], z + 0.0003], quat
    gap, offset = state["edge_gap_m"], state["edge_offset_m"]
    if near:
        xy = [(-1 if edge == "near" else 1) * (TABLE_HALF_XY_M[0] - extent[0] - gap), offset]
    else:
        xy = [offset, (-1 if edge == "left" else 1) * (TABLE_HALF_XY_M[1] - extent[1] - gap)]
    return np.r_[xy, z + 0.0003], quat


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


class EdgeRescue(ShakeBenchEnv):
    """Contact-only rescue with irreversible falls and released stability verification."""

    _refresh_robot_state_on_reset = False

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        pads = self.robots[0].gripper["right"].important_geoms
        fingers = {model.geom(n).id for n in pads["left_fingerpad"] + pads["right_fingerpad"]}
        objects = set(self.object_geom_ids)
        supports = self.table_geom_ids
        fingers = {
            i
            for i in range(model.ngeom)
            if (model.geom(i).name or "").startswith("gripper0_right_") and model.geom(i).name.endswith("_collision")
        }
        return self._runtime_spec_for(
            self.object_body_id,
            objects,
            support_geoms=sorted(supports),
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

    def _build_task_scene(self):
        center = safe_center_xy_m(self.task_state)
        add_task_target(self.arena, "edge_rescue", center)
        self.table_surfaces = add_tabletop_pad(
            self.arena.worktable_body, "edge_rescue_safe_surface", center, [((0, 0), SAFE_HALF_XY_M)]
        )
        body, spec = add_edge_rescue_object(
            self.arena,
            variant=self.task_state["variant"],
            mass_kg=self.task_state["mass_kg"],
        )
        self._object_contact_spec = spec
        self._object_collision_names = [
            geom.get("name")
            for geom in body.findall("geom")
            if geom.get("name", "").startswith("edge_rescue_collision")
        ]
        return []

    def _configure_task_model(self):
        robot = self.robots[0]
        attrs = self.physics_profile.pair_attributes(self.task_state["sliding_friction"])
        mu = self.task_state["sliding_friction"]
        rolling = self.task_state["rolling_friction_m"]
        contact = self._object_contact_spec.get("physics", {}).get("contact", {})
        torsion = contact.get("torsional_friction_m", 0.001)
        attrs.update(condim=str(contact.get("condim", 6)), friction=f"{mu} {mu} {torsion} {rolling} {rolling}")
        for key in ("solref", "solimp"):
            if key in contact:
                attrs[key] = array_to_string(contact[key])
        pad_mu = TARGET_SURFACE_SLIDING_MU
        pad_attrs = dict(attrs, friction=f"{pad_mu} {pad_mu} {torsion} {rolling} {rolling}")
        for name in self._object_collision_names:
            for surface, on_pad in self.table_surfaces.items():
                ET.SubElement(self.model.contact, "pair", geom1=name, geom2=surface, **(pad_attrs if on_pad else attrs))
            for partner in robot.gripper["right"].contact_geoms:
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=name,
                    geom2=partner,
                    **self.physics_profile.pair_attributes(0.5, finger_contact=True),
                )

    def _setup_task_references(self):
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
        self.table_geom_ids = {model.geom_name2id(name) for name in self.table_surfaces}
        self.robot_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_task_state(self):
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

    def _reset_task_metrics(self):
        self.reset_task_metrics()

    def reset_task_metrics(self):
        self._criteria = edge_rescue_success_criteria(
            self.task_state,
            purpose=getattr(self, "_success_purpose", "evaluation"),
            program=getattr(getattr(self, "deck_driver", None), "trajectory", None),
        )
        self._collection_orbit_anchor = None
        self._completed_orbits = 0
        self._same_phase_drift = None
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
            inside = bool(projection_fraction >= self._criteria["safe_projection_min_fraction"] - 1e-9)
        else:
            inside = bool(
                np.all(np.abs(np.array([x, y]) - safe_center_xy_m(self.task_state)) + [ex, ey] <= SAFE_HALF_XY_M)
            )
        if inside and self._first_safe_s is None:
            self._first_safe_s = float(time_s)
        slow = speed <= SPEED_LIMIT_M_S and spin <= ANGULAR_SPEED_LIMIT_RAD_S
        hold_rule = self._criteria["hold_rule"]
        orbital = hold_rule == "released_in_zone_across_orbits"
        hold_eligible = self._first_robot_contact_s is not None if orbital else slow
        ready = inside and (hold_rule == IN_ZONE_HOLD_RULE or (released and hold_eligible and supported))
        ready = ready and not (self._violation or self._invalid)
        if ready:
            if self._candidate_since is None:
                self._candidate_since = float(time_s)
                self._collection_orbit_anchor = (x, y)
            if orbital:
                self._check_collection_orbit_return(time_s, x, y)
            elif supported and time_s - self._candidate_since >= self._criteria["hold_duration_s"] - 1e-7:
                self._success = True
        else:
            self._candidate_since = None
            self._completed_orbits = 0
            self._same_phase_drift = None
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
        if orbital:
            self._conditions.update(completed_orbits=self._completed_orbits, same_phase_drift_m=self._same_phase_drift)

    def _check_collection_orbit_return(self, time_s, x, y):
        period = self._criteria["orbit_period_s"]
        elapsed = time_s - self._candidate_since
        due = (self._completed_orbits + 1) * period
        if elapsed + 1e-10 < due:
            return
        anchor_x, anchor_y = self._collection_orbit_anchor
        self._same_phase_drift = hypot(x - anchor_x, y - anchor_y)
        if elapsed >= due + period or self._same_phase_drift > self._criteria["max_same_phase_drift_m"]:
            self._candidate_since = float(time_s)
            self._collection_orbit_anchor = (x, y)
            self._completed_orbits = 0
        else:
            self._completed_orbits += 1
            self._success |= self._completed_orbits >= self._criteria["required_orbits"]

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        model, data = sample.model, sample
        rotation = data.xmat[self.table_body_id].reshape(3, 3)
        top = data.xpos[self.table_body_id] + rotation @ [0, 0, self.arena.table_half_size[2]]
        position = data.xpos[self.object_body_id]
        local = rotation.T @ (position - top)
        relative_rotation = rotation.T @ data.xmat[self.object_body_id].reshape(3, 3)
        extent = object_extents(self.task_state["variant"], relative_rotation)
        v_obj, v_table = np.zeros(6), np.zeros(6)
        body_velocity(model, data, self.object_body_id, v_obj)
        body_velocity(model, data, self.table_body_id, v_table)
        speed = np.linalg.norm(
            v_obj[3:] - v_table[3:] - np.cross(v_table[:3], position - data.xpos[self.table_body_id])
        )
        spin = np.linalg.norm(v_obj[:3] - v_table[:3])
        supported, contact_robot = False, False
        for c in data.contact[: data.ncon]:
            if c.dist <= 0.001 and (c.geom1 in self.object_geom_ids or c.geom2 in self.object_geom_ids):
                supported |= c.geom1 in self.table_geom_ids or c.geom2 in self.table_geom_ids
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

    @property
    def success_criteria(self):
        """Return a detached description of the active scoring protocol."""
        return self._criteria.copy()

    @property
    def safe_zone_rule(self):
        """Keep the saved v1/v2 footprint and center criteria."""
        return self._criteria["safe_zone_rule"]

    def get_policy_task_context(self):
        return dict(
            task_type="edge_rescue",
            version=self.task_state["task"]["version"],
            scoreable=False,
            safe_center_xy_m=safe_center_xy_m(self.task_state).tolist(),
            safe_half_xy_m=SAFE_HALF_XY_M.tolist(),
            target_surface_sliding_mu=TARGET_SURFACE_SLIDING_MU,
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

    def _get_task_metrics(self):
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
        vertices = spec["vertices"]
        return np.array([np.max(np.abs(vertices @ axis)) for axis in rotation])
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
    if spec["kind"] != "mesh":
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
    vertices = spec["vertices"]
    if "bounding_radius" in spec:
        offset = np.abs(position[:2] - center_xy_m)
        radius = spec["bounding_radius"]
        if np.any(offset > SAFE_HALF_XY_M + radius):
            return 0.0
        if np.all(offset + radius < SAFE_HALF_XY_M):
            return 1.0
        # Only edges between front and back faces can bound the convex mesh's projection.
        forward, backward = (spec["planes"][:, :3] @ rotation[2])[spec["projection_edge_faces"]].T
        silhouette = ((forward >= -1e-12) & (backward <= 1e-12)) | ((backward >= -1e-12) & (forward <= 1e-12))
        vertices = spec["projection_edge_vertices"][silhouette].reshape(-1, 3)
    return float(mesh_projected_area_fraction(vertices, position, rotation, center_xy_m, SAFE_HALF_XY_M))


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
                    f"until at least {MIN_SAFE_PROJECTION_FRACTION:.0%} of its tabletop projection is inside "
                    "the green safe zone"
                    if state.get("split") == "eval" and state["task"]["version"] >= 3
                    else (
                        "until at least two thirds of its tabletop projection is inside the green safe zone"
                        if state["task"]["version"] >= 3
                        else "into the green safe zone"
                    )
                )
                + (
                    f" and keep it there for {HOLD_DURATION_S:g} seconds."
                    if state.get("split") == "eval"
                    else ", then withdraw and keep it stable."
                )
            ),
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
