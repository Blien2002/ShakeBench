"""Two deck-mounted/free supports and a physically hollow arch, additive Stack task."""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from math import floor

import mujoco
import numpy as np
from robosuite.controllers import load_composite_controller_config

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.registry import (
    TaskDefinition,
    register_state_loader,
    register_task,
    validate_common_state_fields,
)
from shakebench.models.objects.shakebench_objects import (
    BRIDGE_TARGET_SURFACE_NAME,
    TARGET_SURFACE_SLIDING_MU,
    add_stack_bridge,
    add_tabletop_pad,
)
from shakebench.utils.evaluation.metrics import pose_twist_in_frame
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE, worktable_mount
from shakebench.utils.simulation.sampling import ContactCalibration, contact_force

SCHEMA = "shakebench.stack_bridge.states"
SCHEMA_VERSION = 3
TASK = {"task_type": "stack_bridge", "version": 3}
HALF = 0.025
SPAN = 0.110
FIXED_XY_M = (-0.150, -0.090)
FIXED_GOALS = (((-0.040, -0.090), 0.0), ((-0.150, 0.020), np.pi / 2))
ARCH_INNER_RADIUS = 0.030
ARCH_OUTER_RADIUS = 0.080
ARCH_DEPTH = 0.050
ARCH_SECTORS = 64
ARCH_HEIGHT = ARCH_OUTER_RADIUS
REFERENCE_HALF_M = 0.0315  # Inclusive outer boundary of the 63 mm target sticker.
REFERENCE_EPS_M = 1e-7  # Explicit 0.1 micrometre float32 boundary tolerance.
ASSEMBLY_KEYS = ("movable_com_in_reference", "arch_above_bases", "arch_bottom_on_both_bases")
EVAL_KEYS = (
    "movable_com_in_reference",
    "arch_above_bases",
    "base_adjusted_before_arch_grasp",
    "base_upright",
    "arch_upright",
    "base_height",
    "no_arch_table_support",
    "foot_centres_on_distinct_tops",
)
EVALUATION_VERSION = 5
SUCCESS_RULE = "ordered_released_paired_foot_support"
FOOT_CONTACT_N = 1e-4
MAX_ARCH_TABLE_LOAD_N = 0.005
FOOT_WINDOW_S = 0.100
SEAT_TOLERANCE_M = 0.004
MAX_TILT_RAD = np.deg2rad(7)
METRIC_PERIOD_S = 0.01
DENSITY = 650.0
PUSH_DISTANCE = 0.050
ROUTE_CALIBRATION_ID = "bridge-response-canonical-v2-level1-20261030"
RESPONSE_WINDOW_S = 1.0
SAMPLING_PROFILE_ID = "bridge-connected-workspace-v2"
MOVABLE_XY_BOUNDS_M = ((-0.240, -0.244), (0.020, 0.220))
ARCH_XY_BOUNDS_M = ((-0.200, 0.060), (0.025, 0.180))
ARCH_BASE_CLEARANCE_M = 0.084 + 0.036 + 0.012
EDGE_MARGIN = 0.020
SWEEP_RADIUS = 0.060
HOLD_S = 0.5


def dual_load(loads):
    """Simultaneous load on distinct bases, independent of the arch's heading."""
    return float(max(min(loads[0, 0], loads[1, 1]), min(loads[0, 1], loads[1, 0])))


def fixed_foot_index(fixed, base, base_rotation, arch, arch_rotation):
    """Identify the foot on the fixed top if the other lands on the movable top."""

    def on_top(local):
        return np.max(np.abs(local[:2])) <= HALF + 1e-10 and abs(local[2] - HALF) <= SEAT_TOLERANCE_M + 1e-10

    offset = arch_rotation[:, 0] * (SPAN / 2)
    feet = (arch - offset, arch + offset)
    for index in (0, 1):
        if on_top(feet[index] - fixed) and on_top(base_rotation.T @ (feet[1 - index] - base)):
            return index
    return None


def square_yaw(error):
    """Smallest equivalent rotation for an unmarked square (90 degree symmetry)."""
    return (np.asarray(error) + np.pi / 4) % (np.pi / 2) - np.pi / 4


def yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    return {
        "default": {"strata": [{"route": route, "goal_id": goal} for route in ("push", "grasp") for goal in (0, 1)]}
    }


def default_state(route="push", goal_id=0):
    """Return one current v3 start with a fixed support and one visible goal."""
    if route not in {"push", "grasp"}:
        raise ValueError("route must be push or grasp")
    if type(goal_id) is not int or goal_id not in range(len(FIXED_GOALS)):
        raise ValueError("goal_id must be 0 or 1")
    state = {
        "state_id": f"bridge-v3-dev-g{goal_id}-{route}",
        "task": dict(TASK),
        "goal_id": goal_id,
        "movable_xy_m": [-0.220, 0.185] if goal_id == 0 else [0.012, -0.242],
        "movable_yaw_rad": 0.0,
        "arch_xy_m": [0.025, 0.170],
        "arch_yaw_rad": 0.0,
        "requested_route": route,
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }
    if route == "push":
        state["movable_xy_m"] = (target_xy(state) + [0.0, 0.040]).tolist()
    return state


def geometry_version(state):
    if state["task"] != TASK:
        raise ValueError("only stack_bridge v3 geometry is supported")
    return 3


def push_channel(position, target, fixed, arch, *, approach_m=0.075):
    """Straight approach/sweep; arch=None checks the base before sampling its arch."""
    p, q = np.asarray(position, float), np.asarray(target, float)
    direction = (q - p) / max(np.linalg.norm(q - p), 1e-9)
    behind = p - direction * approach_m
    samples = np.linspace(behind, q, 40)
    clear = bool(
        np.min(np.linalg.norm(samples - fixed, axis=1)) > 0.070
        and np.all(np.abs(samples) + SWEEP_RADIUS < [0.325, 0.300])
    )
    if arch is not None:
        clear &= bool(np.min(np.linalg.norm(samples - arch, axis=1)) > 0.084 + SWEEP_RADIUS)
    return behind, clear


def fixed_xy(state):
    return np.asarray(FIXED_XY_M, float)


def fixed_yaw(state):
    return 0.0


def target_yaw(state):
    return FIXED_GOALS[state["goal_id"]][1]


def target_xy(state):
    return np.asarray(FIXED_GOALS[state["goal_id"]][0], float)


def select_route(position, yaw, target, target_yaw, *, reachable=True, channel_clear=True, policy_version=3):
    """Use the current v3 route policy: push feasible near cubes and grasp distant ones."""
    if policy_version != 3:
        raise ValueError("only stack_bridge v3 is supported")
    p, q = np.asarray(position, float), np.asarray(target, float)
    if p.shape != (2,) or q.shape != (2,) or not np.isfinite([*p, *q, yaw, target_yaw]).all():
        raise ValueError("finite 2D positions and yaw required")
    distance = float(np.linalg.norm(p - q))
    edge_clear = bool(np.all(np.maximum(np.abs(p), np.abs(q)) + HALF * np.sqrt(2) + EDGE_MARGIN < [0.325, 0.300]))
    if distance <= PUSH_DISTANCE:
        return "push" if reachable and channel_clear and edge_clear else "reject"
    return "grasp"


def validate_state(state):
    validate_common_state_fields(state)
    if not isinstance(state, Mapping) or not isinstance(state.get("task"), Mapping):
        raise ValueError("expected an explicit stack_bridge task")
    version = state["task"].get("version")
    if type(version) is not int or version != 3 or state["task"] != {"task_type": "stack_bridge", "version": version}:
        raise ValueError("expected stack_bridge v3; older geometry was removed")
    required = set(default_state())
    if not required <= set(state) or set(state) - required - {"split"}:
        raise ValueError(f"bridge state fields must match explicit version {version} schema")
    result = deepcopy(dict(state))
    if result["requested_route"] not in {"push", "grasp"}:
        raise ValueError("expected push/grasp route")
    if type(result["goal_id"]) is not int or result["goal_id"] not in range(len(FIXED_GOALS)):
        raise ValueError("goal_id must be 0 or 1")
    for key in ("movable_yaw_rad", "arch_yaw_rad"):
        if isinstance(result[key], bool) or not np.isfinite(float(result[key])):
            raise ValueError(f"{key} must be finite")
        result[key] = float(result[key])
    points = []
    for key, radius in (("fixed_xy_m", 0.045), ("movable_xy_m", 0.036), ("arch_xy_m", 0.084)):
        p = fixed_xy(result) if key == "fixed_xy_m" else np.asarray(result[key], float)
        if p.shape != (2,) or not np.isfinite(p).all() or np.any(np.abs(p) + radius + EDGE_MARGIN > [0.325, 0.300]):
            raise ValueError(f"{key} violates tabletop edge clearance")
        if any(np.linalg.norm(p - q) < radius + r + 0.012 for q, r in points):
            raise ValueError("initial objects overlap or lack clearance")
        points.append((p, radius))
        if key != "fixed_xy_m":
            result[key] = p.tolist()
    target = target_xy(result)
    if np.any(np.abs(target) + 0.036 + EDGE_MARGIN > [0.325, 0.300]):
        raise ValueError("target is outside the safe tabletop")
    route = select_route(
        result["movable_xy_m"], result["movable_yaw_rad"], target, target_yaw(result), policy_version=version
    )
    distance = float(np.linalg.norm(np.asarray(result["movable_xy_m"]) - target))
    if route == "push":
        if (
            distance <= 1e-6
            or not push_channel(result["movable_xy_m"], target, fixed_xy(result), np.asarray(result["arch_xy_m"]))[1]
        ):
            raise ValueError("near push start needs adjustment and a clear approach; reject rather than grasp")
    if route != result["requested_route"]:
        raise ValueError("requested route does not match geometric distance/yaw stratum")
    result["t0_s"] = float(state["t0_s"])
    return result


def load_states(payload):
    if (
        payload.get("schema_id") != SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported bridge schema")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("nonempty bridge states required")
    states = [validate_state(s) for s in payload["states"]]
    if any(s["task"]["version"] != payload["schema_version"] for s in states):
        raise ValueError("bridge payload and task versions must match")
    if len({s["state_id"] for s in states}) != len(states):
        raise ValueError("duplicate bridge state_id")
    return {"states": states, "authority": {"kind": SCHEMA, "scoreable": False}}


def sample_state(rng, *, state_id=None, split="train", route="push", goal_id=None):
    """Sample a base first, then its non-obstructing arch; runtime IK can still reject.

    The grasp domain starts immediately outside the unchanged 50 mm push
    boundary. Arch rejection retries only the arch, preserving the base draw.
    """
    if route not in {"push", "grasp"}:
        raise ValueError("route must be push or grasp")
    if split not in ("train", "eval"):
        raise ValueError("split must be train or eval")
    if goal_id is None:
        goal_id = int(rng.integers(len(FIXED_GOALS)))
    for _ in range(2000):
        s = default_state(route, goal_id)
        s.update(state_id=s["state_id"] if state_id is None else state_id, split=split)
        target = target_xy(s)
        if route == "push":
            angle = float(rng.uniform(-np.pi, np.pi))
            s["movable_xy_m"] = (
                target + rng.uniform(0.002, PUSH_DISTANCE) * np.array([np.cos(angle), np.sin(angle)])
            ).tolist()
            s["movable_yaw_rad"] = float(target_yaw(s) + rng.uniform(-0.12, 0.12))
        else:
            s["movable_xy_m"] = rng.uniform(*MOVABLE_XY_BOUNDS_M).tolist()
            s["movable_yaw_rad"] = float(rng.uniform(-np.pi / 4, np.pi / 4))
        position = np.asarray(s["movable_xy_m"])
        if select_route(position, s["movable_yaw_rad"], target, target_yaw(s)) != route:
            continue
        if np.linalg.norm(position - fixed_xy(s)) < 0.045 + 0.036 + 0.012:
            continue
        if route == "push" and not push_channel(position, target, fixed_xy(s), None)[1]:
            continue
        for _ in range(2000):
            s["arch_xy_m"] = rng.uniform(*ARCH_XY_BOUNDS_M).tolist()
            s["arch_yaw_rad"] = float(rng.uniform(-0.25, 0.25))
            # Reserve the destination too: the free base moves there before
            # the arch is picked. Initial separation alone is insufficient.
            if np.linalg.norm(np.asarray(s["arch_xy_m"]) - target) < ARCH_BASE_CLEARANCE_M:
                continue
            try:
                s = validate_state(s)
            except ValueError:
                continue
            s.update(excitation_seed=int(rng.integers(2**32)), imu_seed=int(rng.integers(2**32)))
            return s
    raise RuntimeError("no collision-clear bridge start in 2000 proposals")


def _fmt(values):
    return " ".join(f"{float(v):.10g}" for v in values)


class StackBridge(ShakeBenchEnv):
    """Align a free cube with a marked target, then grasp and seat the arch on both cubes."""

    _refresh_robot_state_on_reset = False

    def _make_runtime_spec(self):
        model = self.sim.model._model
        objects = set().union(*self.geom_ids.values())
        pads = set().union(*self.pad_ids)
        return self._runtime_spec_for(
            self.body_ids["arch"],
            objects,
            sites=(model.site("table_top").id,),
            support_geoms=sorted(self.table_geom_ids),
            contact_capacity=1024,
            constraint_capacity=4096,
            contact_rules=(
                ContactCalibration(tuple(objects), tuple(range(model.ngeom)), (0.002, 1.0)),
                ContactCalibration(tuple(objects), tuple(pads), (0.004, 1.0)),
            ),
            geom_solref=((tuple(objects | self.table_geom_ids), (0.002, 1.0)),),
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
        if worktable_mount(geometry_profile) != "rigid":
            raise ValueError("bridge v1 requires a rigid table-to-deck mount")
        self.vibration_config = deepcopy(
            vibration
            if vibration is not None
            else {
                "mode": "multisine_v1",
                "gamma": 0.0,
                "seed": self.task_state["excitation_seed"],
                "t0_s": self.task_state["t0_s"],
            }
        )
        self.forecaster = None
        self._reset_metrics()
        controller_configs = controller_configs or load_composite_controller_config(robot="Panda")
        self.bridge_controller_configs = deepcopy(controller_configs)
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

    def _reset_metrics(self):
        self._success, self._stage, self._candidate_since = False, 0, None
        self._conditions = {}
        self._fixed_foot = None
        self._last_touch = [-np.inf, -np.inf]
        self._last_sample_time = -np.inf
        self._first_assembly_s = None
        self._first_success = None
        self._last_metric_time = -np.inf
        self._task_rule_violation = False
        self.base_adjusted = False
        self.arch_grasped = False
        self._base_interacted = False
        self._base_lifted = False
        self.requested_route = self.task_state["requested_route"]
        self.actual_route, self.failure_reason = None, None
        self.last_grip = -1.0
        self.robot_contact = False
        self._separated_since = None

    def _install_task_hooks(self):
        self.add_post_physics_step_hook(self._record_post_physics_metrics)
        self.add_post_physics_step_hook(self._update_imu_provider)

    def _build_task_scene(self):
        camera_pos = self.arena.table_top_abs + [-0.42, -0.48, 0.38]
        forward = self.arena.table_top_abs + [-0.07, 0.02, 0.04] - camera_pos
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(-forward, right)
        ET.SubElement(
            self.arena.worldbody,
            "camera",
            name="bridge_view",
            pos=_fmt(camera_pos),
            xyaxes=_fmt([*right, *up]),
            fovy="48",
        )
        table = self.arena.worldbody.find(f".//body[@name='{self.worktable_body_name}']")
        table_pos = np.fromstring(table.get("pos"), sep=" ")
        local_top = self.arena.table_top_abs - table_pos
        target = local_top + [*target_xy(self.task_state), 0.00025]
        self.table_surfaces = add_tabletop_pad(
            table, BRIDGE_TARGET_SURFACE_NAME, target[:2], [((0, 0), (REFERENCE_HALF_M, REFERENCE_HALF_M))]
        )
        self.geom_names_by_part = add_stack_bridge(
            self.arena,
            table=table,
            fixed_position=local_top + [*fixed_xy(self.task_state), HALF],
            fixed_yaw_rad=fixed_yaw(self.task_state),
            target_position=target,
            target_yaw_rad=target_yaw(self.task_state),
        )
        return []

    def _configure_task_model(self):
        robot = self.robots[0]
        pads = robot.gripper["right"].important_geoms
        fingers = pads["left_fingerpad"] + pads["right_fingerpad"]
        table_mu = float(self.physics_profile.contact["sliding_mu"]["table_object"])
        finger_mu = float(self.physics_profile.contact["sliding_mu"]["finger_object"])
        partners = [
            (name, TARGET_SURFACE_SLIDING_MU if on_pad else table_mu, False)
            for name, on_pad in self.table_surfaces.items()
        ] + [(f, finger_mu, True) for f in fingers]
        for part in ("movable", "arch"):
            for geom in self.geom_names_by_part[part]:
                for partner, mu, finger in partners:
                    ET.SubElement(
                        self.model.contact,
                        "pair",
                        geom1=geom,
                        geom2=partner,
                        **self.physics_profile.pair_attributes(mu, finger_contact=finger),
                    )
        for first, second in (("movable", "fixed"), ("arch", "fixed"), ("arch", "movable")):
            for a in self.geom_names_by_part[first]:
                for c in self.geom_names_by_part[second]:
                    ET.SubElement(
                        self.model.contact, "pair", geom1=a, geom2=c, **self.physics_profile.pair_attributes(0.45)
                    )

    def _setup_task_references(self):
        m = self.sim.model
        self.body_ids = {name: m.body_name2id(f"bridge_{name}") for name in ("fixed", "movable", "arch")}
        self.geom_ids = {name: {m.geom_name2id(g) for g in geoms} for name, geoms in self.geom_names_by_part.items()}
        self.foot_ids = {side: m.geom_name2id(f"bridge_arch_{side}_foot") for side in ("left", "right")}
        self._load_pairs = {}
        for row, side in enumerate(("left", "right")):
            foot = self.foot_ids[side]
            for col, part in enumerate(("fixed", "movable")):
                for base in self.geom_ids[part]:
                    self._load_pairs[foot, base] = (row, col, -1.0)
                    self._load_pairs[base, foot] = (row, col, 1.0)
        self.table_geom_id = m.geom_name2id("table_collision")
        self.table_body_id = int(m._model.geom_bodyid[self.table_geom_id])
        self.table_geom_ids = {m.geom_name2id(name) for name in self.table_surfaces}
        self.robot_geom_ids = {
            m.geom_name2id(name) for name in m.geom_names if name.startswith(("robot0_", "gripper0_"))
        }
        pads = self.robots[0].gripper["right"].important_geoms
        self.pad_ids = [{m.geom_name2id(n) for n in pads[key]} for key in ("left_fingerpad", "right_fingerpad")]
        self._robot_mask = np.zeros(m._model.ngeom, dtype=bool)
        self._robot_mask[list(self.robot_geom_ids)] = True
        self._scene_mask = np.zeros(m._model.ngeom, dtype=bool)
        table_geoms = self.table_geom_ids | {self.table_geom_id}
        self._scene_mask[list(table_geoms.union(*self.geom_ids.values()))] = True

    def _reset_task_state(self):
        self._reset_metrics()
        if not self.deterministic_reset:
            for name, height in (("movable", HALF), ("arch", 0.0)):
                yaw = self.task_state[f"{name}_yaw_rad"]
                self.sim.data.set_joint_qpos(
                    f"bridge_{name}_joint",
                    [
                        *(self.arena.table_top_abs + [*self.task_state[f"{name}_xy_m"], height + 0.0005]),
                        np.cos(yaw / 2),
                        0,
                        0,
                        np.sin(yaw / 2),
                    ],
                )
            model, data = self.sim.model._model, self.sim.data._data
            robot = self.robots[0]
            qi = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
            vi = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
            pose = data.qpos[qi].copy()
            for _ in range(round(0.3 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                data.qpos[qi], data.qvel[vi] = pose, 0.0
            data.qvel[:], data.qacc_warmstart[:], data.time = 0.0, 0.0, 0.0

    def _reset_task_metrics(self):
        self._reset_metrics()
        if self.forecaster is not None:
            self.forecaster.invalidate("reset")

    def table_pose(self, name, sample=None):
        sample = self.capture_physics_sample() if sample is None else sample
        d = sample
        r = d.xmat[self.table_body_id].reshape(3, 3)
        # The top-site supplies the true moving tabletop origin, including deck dynamics.
        origin = d.site_xpos[self.sim.model.site_name2id("table_top")]
        body = self.body_ids[name]
        return r.T @ (d.xpos[body] - origin), r.T @ d.xmat[body].reshape(3, 3)

    def table_to_world(self, point):
        d = self.sim.data._data
        return d.site_xpos[self.sim.model.site_name2id("table_top")] + d.xmat[self.table_body_id].reshape(
            3, 3
        ) @ np.asarray(point)

    def robot_touching_scene(self, sample=None):
        sample = self.capture_physics_sample() if sample is None else sample
        d = sample
        pairs = d.contact.geom[: d.ncon]
        return bool(
            np.any(
                np.any(self._robot_mask[pairs], axis=1)
                & np.any(self._scene_mask[pairs], axis=1)
                & (d.contact.dist[: d.ncon] <= 0.001)
            )
        )

    def _contact_gate(self, sample_time_s, policy_step=False, sample=None):
        sample = self.capture_physics_sample() if sample is None else sample
        self.robot_contact = self.robot_touching_scene(sample=sample)
        d = sample
        contacts = (
            [c for c in d.contact[: d.ncon] if c.geom[0] in self.robot_geom_ids or c.geom[1] in self.robot_geom_ids]
            if self.robot_contact
            else []
        )
        touching = {
            part: any(
                c.dist <= 0.001
                and (
                    (c.geom[0] in ids and c.geom[1] in self.robot_geom_ids)
                    or (c.geom[1] in ids and c.geom[0] in self.robot_geom_ids)
                )
                for c in contacts
            )
            for part, ids in self.geom_ids.items()
        }
        pads = [
            any(
                c.dist <= 0.001
                and (
                    (c.geom[0] in ids and c.geom[1] in self.geom_ids["arch"])
                    or (c.geom[1] in ids and c.geom[0] in self.geom_ids["arch"])
                )
                for c in contacts
            )
            for ids in self.pad_ids
        ]
        self.record_contact_sample(
            sample_time_s,
            self.robot_contact,
            touching["movable"],
            all(pads),
            self.table_pose("movable", sample=sample)[0][2],
            self.table_pose("arch", sample=sample)[0][2],
            sample=sample,
        )

    def record_contact_sample(
        self, sample_time_s, robot_contact, base_contact, arch_pads, base_z, arch_z, *, sample=None
    ):
        """Shared contact-event state machine; inputs come from actual solver substeps."""
        self.robot_contact = bool(robot_contact)
        self._base_interacted |= bool(base_contact)
        if self._base_interacted and not self.base_adjusted and base_z > HALF + 0.015 and base_contact:
            self._base_lifted = True
        if self._base_interacted and not self.base_adjusted:
            self.actual_route = "grasp" if self._base_lifted else "push"
        if arch_pads and self.last_grip > 0:
            grasped = bool(arch_z > 0.015)
            if grasped and not self.base_adjusted:
                self._task_rule_violation = True
                self.failure_reason = "arch_grasp_before_base_adjustment"
            self.arch_grasped |= bool(grasped and self.base_adjusted)
        if self.robot_contact:
            self._separated_since = None
            if self.forecaster is not None:
                self.forecaster.invalidate("robot_scene_contact", sample=sample)
        elif self._separated_since is None:
            self._separated_since = sample_time_s

    def separated(self):
        return (
            self.last_grip < 0
            and not self.robot_contact
            and self._separated_since is not None
            and self.sim.data.time - self._separated_since >= 0.1 - 1e-9
        )

    def _support_force(self, object_geoms, support_geoms, support_body=None, sample=None):
        sample = self.capture_physics_sample() if sample is None else sample
        # MJWarp 3.9 downloads contact.geom, but does not refresh the legacy
        # geom1/geom2 fields. Read the actual pair array on both backends.
        m, d = sample.model, sample
        force, total = np.zeros(6), 0.0
        up = d.xmat[self.table_body_id].reshape(3, 3)[:, 2]
        for i, c in enumerate(d.contact[: d.ncon]):
            if c.geom[0] in object_geoms and c.geom[1] in support_geoms:
                sign = -1.0
            elif c.geom[1] in object_geoms and c.geom[0] in support_geoms:
                sign = 1.0
            else:
                continue
            if support_body is not None:
                r = d.xmat[support_body].reshape(3, 3)
                p = r.T @ (c.pos - d.xpos[support_body])
                if abs(p[2] - HALF) > 0.004 or np.any(np.abs(p[:2]) > HALF + 0.001):
                    continue
            contact_force(m, d, i, force)
            total += max(0.0, force[0]) * max(0.0, sign * float(c.frame[:3] @ up))
        return float(total)

    def _bottom_loads(self, sample):
        """Normal loads by foot and base. Exclude side and top contacts."""
        arch = self.body_ids["arch"]
        axis = sample.xmat[arch].reshape(3, 3)[:, 2]
        up = sample.xmat[self.table_body_id].reshape(3, 3)[:, 2]
        loads = np.zeros((2, 2))
        force = np.empty(6)
        for i, c in enumerate(sample.contact[: sample.ncon]):
            pair = self._load_pairs.get((c.geom[0], c.geom[1]))
            if pair is None:
                continue
            row, col, sign = pair
            height = (c.pos - sample.xpos[arch]) @ axis
            normal = sign * c.frame[:3]
            if abs(height) > 0.002 or normal @ axis <= 0.5 or normal @ up <= 0.5:
                continue
            contact_force(sample.model, sample, i, force)
            loads[row, col] += max(0.0, force[0])
        return loads

    def conditions(self, sample=None, *, bottom_loads=None):
        sample = self.capture_physics_sample() if sample is None else sample
        if bottom_loads is None:
            bottom_loads = self._bottom_loads(sample)
        pose = lambda name: self.table_pose(name, sample=sample)
        pos, rot = pose("movable")
        arch, arot = pose("arch")
        fixed, _ = pose("fixed")
        target = target_xy(self.task_state)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        gap = np.linalg.norm(pos[:2] - fixed[:2]) - 2 * HALF
        feet_ok = [
            [
                self._support_force({self.foot_ids[side]}, self.geom_ids[part], self.body_ids[part], sample=sample)
                > 0.02
                for part in ("fixed", "movable")
            ]
            for side in ("left", "right")
        ]
        # Project the true inertial COM into the hull of the two top support squares.
        com = arch + arot @ sample.model.body_ipos[self.body_ids["arch"]]
        axis = pos[:2] - fixed[:2]
        length = np.linalg.norm(axis)
        axis = axis / max(length, 1e-12)
        tangent = np.array([-axis[1], axis[0]])
        relative = com[:2] - fixed[:2]
        com_ok = -0.020 <= relative @ axis <= length + 0.020 and abs(relative @ tangent) <= 0.020
        base_com = pos + rot @ sample.model.body_ipos[self.body_ids["movable"]]
        reference = base_com[:2] - target  # Both axis-aligned target squares have the same half-width.
        fixed_foot = fixed_foot_index(fixed, pos, rot, arch, arot)
        return {
            "movable_com_in_reference": bool(np.all(np.abs(reference) <= REFERENCE_HALF_M + REFERENCE_EPS_M)),
            "arch_above_bases": bool(com[2] > max(base_com[2], fixed[2])),
            "arch_bottom_on_both_bases": dual_load(bottom_loads) > FOOT_CONTACT_N,
            "base_target": bool(
                np.linalg.norm(pos[:2] - target) <= 0.006
                and abs(square_yaw(yaw - target_yaw(self.task_state))) <= np.deg2rad(5)
            ),
            "base_upright": bool(rot[2, 2] >= np.cos(MAX_TILT_RAD)),
            "base_height": bool(abs(pos[2] - HALF) <= SEAT_TOLERANCE_M + 1e-10),
            "foot_centres_on_distinct_tops": fixed_foot is not None,
            "left_foot_on_fixed_top": fixed_foot == 0,
            "base_on_table": bool(
                (self._support_force(self.geom_ids["movable"], self.table_geom_ids, sample=sample)) > 0.02
            ),
            "positive_gap": bool(gap >= 0.040),
            "left_foot_on_base_top": bool(any(feet_ok[0])),
            "right_foot_on_base_top": bool(any(feet_ok[1])),
            "feet_on_distinct_bases": bool((feet_ok[0][0] and feet_ok[1][1]) or (feet_ok[0][1] and feet_ok[1][0])),
            "arch_height": bool(abs(arch[2] - 0.050) <= 0.004),
            "arch_upright": bool(arot[2, 2] >= np.cos(MAX_TILT_RAD)),
            "com_supported": bool(com_ok),
            "no_arch_table_support": bool(
                self._support_force(self.geom_ids["arch"], self.table_geom_ids, sample=sample) <= MAX_ARCH_TABLE_LOAD_N
            ),
            "robot_released": not self.robot_touching_scene(sample=sample),
        }

    def _track_support(self, time_s, loads):
        """Each foot must touch its own support in every complete (t - 100 ms, t] interval."""
        for foot in (0, 1):
            base = 0 if foot == self._fixed_foot else 1
            if loads[foot, base] > FOOT_CONTACT_N:
                self._last_touch[foot] = time_s
        if time_s - min(self._last_touch) >= FOOT_WINDOW_S - 1e-9:
            # A missed window excludes starts up to its left edge, not the whole last 100 ms.
            self._candidate_since = max(self._candidate_since, time_s - FOOT_WINDOW_S + self.model_timestep)

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        self._contact_gate(sample_time_s, policy_step, sample=sample)
        continuous = abs(sample_time_s - self._last_sample_time - self.model_timestep) <= 1e-9
        self._last_sample_time = sample_time_s
        if not continuous or self.robot_contact or self.last_grip >= 0 or self._task_rule_violation:
            self._candidate_since = None
        loads = None
        if self._candidate_since is not None:
            loads = self._bottom_loads(sample)
            self._track_support(sample_time_s, loads)
        # CPU and device mark opposite ends of a control interval as policy_step.
        elapsed = sample_time_s - self._last_metric_time
        if elapsed < METRIC_PERIOD_S - 1e-9:
            return
        if elapsed > METRIC_PERIOD_S + 1e-9:
            self._candidate_since = None
        self._last_metric_time = sample_time_s
        if loads is None:
            loads = self._bottom_loads(sample)
        self._conditions = self.conditions(sample, bottom_loads=loads)
        poses = [self.table_pose(n, sample=sample) for n in ("movable", "arch")]
        self._conditions["base_adjusted_before_arch_grasp"] = bool(self.base_adjusted and self.arch_grasped)
        for p, _ in poses:
            if p[2] < -0.03 or np.any(np.abs(p[:2]) > [0.35, 0.33]):
                self._task_rule_violation = True
        if not np.isfinite(sample.qpos).all():
            self._task_rule_violation = True
            self.failure_reason = "physics_nonfinite"
        base_ok = self._conditions["movable_com_in_reference"]
        if self._base_interacted and base_ok and not self.robot_contact:
            self.base_adjusted = True
        assembled = all(self._conditions[k] for k in ASSEMBLY_KEYS)
        if assembled and self._first_assembly_s is None:
            self._first_assembly_s = float(sample_time_s)
        ready = (
            all(self._conditions[k] for k in EVAL_KEYS)
            and self._conditions["robot_released"]
            and self.last_grip < 0
            and not self._task_rule_violation
        )
        fixed_foot = 0 if self._conditions["left_foot_on_fixed_top"] else 1
        if not ready:
            self._candidate_since = None
        elif self._candidate_since is None or fixed_foot != self._fixed_foot:
            self._fixed_foot = fixed_foot
            self._candidate_since = sample_time_s
            self._last_touch = [-np.inf, -np.inf]

        if not self._success and self._held_s() >= HOLD_S:
            self._first_success = {
                "time_s": float(sample_time_s),
                "hold_start_s": float(sample_time_s - HOLD_S),
                "conditions": self._success_conditions(),
                "fixed_foot": ("left", "right")[self._fixed_foot],
                "last_foot_contact_s": list(self._last_touch),
                "bottom_forces_N_rows_left_right_cols_fixed_movable": loads.tolist(),
                "poses_table_xyz": {
                    n: self.table_pose(n, sample=sample)[0].tolist() for n in ("fixed", "movable", "arch")
                },
            }
            self._success = True
        self._stage = 2 if self._success else int(base_ok)

    def _held_s(self):
        if self._candidate_since is None:
            return 0.0
        # Only geometry samples can start a hold, even after a substep contact dropout.
        elapsed = self._last_metric_time - self._candidate_since
        return max(0, floor((elapsed + 1e-9) / METRIC_PERIOD_S)) * METRIC_PERIOD_S

    def _success_conditions(self):
        return {
            **{k: self._conditions.get(k, False) for k in EVAL_KEYS},
            "robot_released": self._conditions.get("robot_released", False) and not self.robot_contact,
            "open_command": self.last_grip < 0,
            "held": self._held_s() >= HOLD_S,
        }

    def _before_task_action(self, action):
        self.last_grip = float(action[-1])

    def _get_task_metrics(self):
        conditions = self._success_conditions()
        return {
            "success_rule": SUCCESS_RULE,
            "success": {
                "passed": bool(self._success),
                "stage": self._stage,
                "subconditions": conditions,
                "currently_passed": all(conditions.values()) and not self._task_rule_violation,
                "hold_elapsed_s": self._held_s(),
                "first_pass": deepcopy(self._first_success),
            },
            "diagnostics": {
                **{k: v for k, v in self._conditions.items() if k not in EVAL_KEYS},
                "first_assembly_s": self._first_assembly_s,
                "fixed_foot": None if self._candidate_since is None else ("left", "right")[self._fixed_foot],
            },
            "task_rule_violation": bool(self._task_rule_violation),
            "failure_category": self.failure_reason,
            "requested_route": self.requested_route,
            "actual_route": self.actual_route,
        }

    def _get_task_observations(self):
        obs = {}
        for name in ("fixed", "movable", "arch"):
            pose = pose_twist_in_frame(self.sim, f"bridge_{name}", self.robot_base_body_name)
            obs[f"bridge_{name}_pos_robot_base"] = pose.position_m
            obs[f"bridge_{name}_quat_wxyz_robot_base"] = pose.quaternion_wxyz
        return obs

    def _task_observation_contract(self):
        contract = {}
        for name in ("fixed", "movable", "arch"):
            for suffix, shape, units in (("pos", (3,), "m"), ("quat_wxyz", (4,), "unit quaternion wxyz")):
                contract[f"bridge_{name}_{suffix}_robot_base"] = {
                    "shape": shape,
                    "dtype": "float64",
                    "units": units,
                    "frame": "robot_base",
                }
        return contract

    def get_policy_task_context(self):
        return {
            "task_type": "stack_bridge",
            "version": self.task_state["task"]["version"],
            "layout_version": 2,
            "route_policy_version": 3,
            "route_calibration_id": ROUTE_CALIBRATION_ID,
            "push_max_centre_distance_m": PUSH_DISTANCE,
            "lifecycle": "active",
            "goal_id": self.task_state.get("goal_id"),
            "goal_selection": "one_visible_active_goal",
            "fixed_xy_m": fixed_xy(self.task_state).tolist(),
            "scoreable": False,
            "geometry_version": geometry_version(self.task_state),
            "fixed_mount_geometry_version": 2,
            "fixed_mount_visual_profile": "socket_only_satin_v1",
            "success_rule": SUCCESS_RULE,
            "evaluation_version": EVALUATION_VERSION,
            "hold_duration_s": HOLD_S,
            "metric_period_s": METRIC_PERIOD_S,
            "foot_contact_window_s": FOOT_WINDOW_S,
            "foot_contact_threshold_N": FOOT_CONTACT_N,
            "seat_tolerance_m": SEAT_TOLERANCE_M,
            "max_tilt_rad": MAX_TILT_RAD,
            "max_arch_table_support_N": MAX_ARCH_TABLE_LOAD_N,
            "reference_half_xy_m": [REFERENCE_HALF_M, REFERENCE_HALF_M],
            "reference_numerical_tolerance_m": REFERENCE_EPS_M,
            "reference_boundary": "inclusive_outer_sticker_edge",
            "support_span_m": SPAN,
            "base_half_m": HALF,
            "target_xy_m": target_xy(self.task_state).tolist(),
            "target_yaw_symmetry_rad": np.pi / 2,
            "sticker": "flush_friction_insert_63mm",
            "target_surface_sliding_mu": TARGET_SURFACE_SLIDING_MU,
            "geometry_profile": self.geometry_profile["profile_id"],
        }

    def close(self):
        if self.forecaster is not None:
            self.forecaster.close()
        super().close()


register_task(
    "stack_bridge",
    TaskDefinition(
        env_factory=StackBridge,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": f"stack_bridge.v{state['task']['version']}",
            "instruction": (
                "Move the green block onto the marked square. "
                "Then place the yellow arch across the green and blue blocks and release it."
            ),
        },
        fingerprint=lambda state: {
            **{k: v for k, v in state.items() if k not in {"state_id", "split", "requested_route"}},
            "geometry_version": geometry_version(state),
            "fixed_mount_geometry_version": 2,
            "evaluation_version": EVALUATION_VERSION,
            "layout_version": 2,
        },
    ),
)
register_state_loader(SCHEMA, load_states)
