"""Ordered two-ring stacking on the shaken worktable; import to register the task.

The ring uses robosuite's box-built hollow cylinder. Poses in state assets are
relative to the tabletop; policy evaluation can place the peg freely on it.
Only explicit CPU development states are supported, never certified scores.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy
from itertools import combinations

import mujoco
import numpy as np
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.environments.base import ShakeBenchTask
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.models.objects.ring_board import (
    BOARD_HEIGHT_M,
    BOARD_RADIUS_M,
)
from shakebench.models.objects.ring_peg import (
    PEG_HEAD_RADIUS_M,
    PEG_HEIGHT_M,
    PEG_RADIUS_M,
    PEG_TOP_RADIUS_M,
    add_ring_peg,
)
from shakebench.models.objects.rings import make_ring
from shakebench.scene.config import configure_scene_rendering
from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.sensors.providers import POLICY_FIELD_CONTRACT
from shakebench.tasks.metrics import pose_twist_in_frame
from shakebench.tasks.privilege import assert_policy_observation_is_clean
from shakebench.tasks.registry import TaskDefinition, register_state_loader, register_task

RINGS = {
    "large": {"outer_radius": 0.055, "inner_radius": 0.030, "rgba": [0.08, 0.28, 0.90, 1]},
    "small": {"outer_radius": 0.045, "inner_radius": 0.024, "rgba": [1.0, 0.85, 0.035, 1]},
}
# A 27 mm ring gives the Panda fingers more clearance above the tabletop.
RING_HALF_HEIGHT_M = 0.0135
RING_WM_TASK_VERSION = 6
RING_WM_MIDDLE_OFFSET_MIN_M = 0.003
RING_WM_MIDDLE_OFFSET_MAX_M = 0.006
RING_SEGMENTS = 16
RING_WALL_NORMALS = np.array(
    [
        [np.cos(np.pi - i * 2 * np.pi / RING_SEGMENTS), np.sin(np.pi - i * 2 * np.pi / RING_SEGMENTS)]
        for i in range(RING_SEGMENTS)
    ]
)
HOLD_DURATION_S = 0.5
HOLE_PENETRATION_TOLERANCE_M = 0.0005
STATE_SCHEMA = "shakebench.ring_on_peg.states"
DEFAULT_PEG_XY_M = (-0.060, -0.150)
PEG_SPAWN_HALF_RANGE_M = 0.010
RING_SPAWN_LOW_M = (-0.200, 0.040)
RING_SPAWN_HIGH_M = (0.060, 0.190)


def default_state():
    """Return a complete deterministic development episode."""
    return {
        "state_id": "ring-stack-000",
        "task": {"task_type": "ring_on_peg", "version": 5},
        "large_ring_xy_m": [-0.110, 0.115],
        "small_ring_xy_m": [0.050, 0.115],
        "large_ring_yaw_rad": 0.0,
        "small_ring_yaw_rad": 0.0,
        "peg_xy_m": list(DEFAULT_PEG_XY_M),
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }


def validate_state(state):
    """Validate the historical state schema or explicit two-phase WM v6 starts."""
    if not isinstance(state, Mapping):
        raise ValueError("ring state must be a mapping")
    task = state.get("task")
    version = task.get("version") if isinstance(task, Mapping) else None
    if type(version) is not int or task != {"task_type": "ring_on_peg", "version": version}:
        raise ValueError("ring state must declare an exact task type and version")
    base_fields = set(default_state())
    if version == 5:
        required = base_fields
    elif version == RING_WM_TASK_VERSION:
        required = base_fields | {"initial_phase"}
    else:
        raise ValueError(f"unsupported ring_on_peg task version {version}")
    if not required <= set(state) or set(state) - required - {"split"}:
        raise ValueError(f"ring state fields must match the explicit version {version} schema")
    if version == RING_WM_TASK_VERSION and state["initial_phase"] not in {"raw", "middle"}:
        raise ValueError("Ring WM v6 initial_phase must be raw or middle")
    if not isinstance(state["state_id"], str) or not state["state_id"].strip():
        raise ValueError("state_id must be a nonempty string")
    result = deepcopy(dict(state))
    peg_xy = np.asarray(state["peg_xy_m"], dtype=float)
    if peg_xy.shape != (2,) or not np.isfinite(peg_xy).all() or np.any(np.abs(peg_xy) + BOARD_RADIUS_M > [0.325, 0.30]):
        raise ValueError("wooden board must lie entirely on the tabletop")
    result["peg_xy_m"] = peg_xy.tolist()
    placed = []
    for name, spec in RINGS.items():
        key = f"{name}_ring_xy_m"
        xy = np.asarray(state[key], dtype=float)
        radius = spec["outer_radius"]
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"{key} must be a finite 2D position")
        distance = np.linalg.norm(xy - peg_xy)
        if np.any(np.abs(xy) + radius > [0.325, 0.30]):
            raise ValueError("rings must lie entirely on the tabletop")
        if version == 5:
            if distance < radius + PEG_RADIUS_M:
                raise ValueError("initial rings must not intersect the wooden peg")
        elif state["initial_phase"] == "raw":
            if distance < radius + BOARD_RADIUS_M:
                raise ValueError("raw WM rings must start clear of the peg board")
        elif name == "large":
            if not RING_WM_MIDDLE_OFFSET_MIN_M <= distance <= RING_WM_MIDDLE_OFFSET_MAX_M:
                raise ValueError("middle WM large ring must have a 3–6 mm eccentric offset from the peg")
            if distance + radius > BOARD_RADIUS_M:
                raise ValueError("middle WM large ring must remain fully supported by the board")
            if distance > spec["inner_radius"] - PEG_RADIUS_M:
                raise ValueError("middle WM large ring hole must clear the peg shaft")
        elif distance < radius + BOARD_RADIUS_M:
            raise ValueError("middle WM small ring must remain on the tabletop, clear of the board")
        if any(np.linalg.norm(xy - other) < radius + other_radius for other, other_radius in placed):
            raise ValueError("initial rings must not overlap")
        placed.append((xy, radius))
        result[key] = xy.tolist()
    for key in (*[f"{name}_ring_yaw_rad" for name in RINGS], "t0_s"):
        if isinstance(state[key], bool) or not isinstance(state[key], (int, float)) or not np.isfinite(state[key]):
            raise ValueError(f"{key} must be finite")
        result[key] = float(state[key])
    if result["t0_s"] < 0:
        raise ValueError("t0_s must be nonnegative")
    for key in ("excitation_seed", "imu_seed"):
        if type(state[key]) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"{key} must be an integer in [0, 2**32)")
    return result


def sample_wm_state(rng, *, initial_phase, state_id):
    """Generate one reproducible v6 raw or eccentric-on-peg WM state."""
    if initial_phase not in {"raw", "middle"}:
        raise ValueError("initial_phase must be raw or middle")
    state = sample_state(rng, state_id=state_id)
    state["task"] = {"task_type": "ring_on_peg", "version": RING_WM_TASK_VERSION}
    state["initial_phase"] = initial_phase
    state["large_ring_yaw_rad"] = float(rng.uniform(-np.pi, np.pi))
    state["small_ring_yaw_rad"] = float(rng.uniform(-np.pi, np.pi))
    state["excitation_seed"] = int(rng.integers(0, 2**32, dtype=np.uint64))
    state["imu_seed"] = int(rng.integers(0, 2**32, dtype=np.uint64))
    if initial_phase == "middle":
        angle = float(rng.uniform(-np.pi, np.pi))
        offset = float(rng.uniform(RING_WM_MIDDLE_OFFSET_MIN_M, RING_WM_MIDDLE_OFFSET_MAX_M))
        state["large_ring_xy_m"] = (
            np.asarray(state["peg_xy_m"]) + offset * np.array([np.cos(angle), np.sin(angle)])
        ).tolist()
    return validate_state(state)


def sample_state(rng, *, base_state=None, state_id=None):
    """Sample a peg within ±1 cm of its nominal position and separated rings.

    The split keeps the placement target clear while explicit sampled states make
    collection retries and evaluation reproducible.
    """
    state = deepcopy(default_state() if base_state is None else base_state)
    peg_xy = np.asarray(DEFAULT_PEG_XY_M) + rng.uniform(-PEG_SPAWN_HALF_RANGE_M, PEG_SPAWN_HALF_RANGE_M, 2)
    state["peg_xy_m"] = peg_xy.tolist()
    placed = []
    for name, spec in RINGS.items():
        radius = spec["outer_radius"]
        for _ in range(1000):
            xy = rng.uniform(RING_SPAWN_LOW_M, RING_SPAWN_HIGH_M)
            if np.linalg.norm(xy - peg_xy) < radius + BOARD_RADIUS_M:
                continue
            if any(np.linalg.norm(xy - other) < radius + other_radius for other, other_radius in placed):
                continue
            state[f"{name}_ring_xy_m"] = xy.tolist()
            placed.append((xy, radius))
            break
        else:
            raise ValueError("could not sample two non-overlapping ring positions")
    if state_id is not None:
        state["state_id"] = state_id
    return validate_state(state)


def load_states(payload):
    """Load explicit non-scoreable development or Ring WM records."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] not in {5, RING_WM_TASK_VERSION}
    ):
        raise ValueError("unsupported ring state schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("ring states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    expected_version = payload["schema_version"]
    if any(state["task"]["version"] != expected_version for state in states):
        raise ValueError("ring asset schema version must match every task state version")
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate ring state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class RingOnPeg(ShakeBenchTask):
    """Stack the blue ring, then the yellow ring, on the moving-table wooden peg."""

    def __init__(
        self,
        robots="Panda",
        *,
        ring_state=None,
        free_peg=True,
        physics_profile="official",
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        use_object_obs=True,
        controller_configs=None,
        **kwargs,
    ):
        self.free_peg = bool(free_peg)
        self._randomize_placement = ring_state is None
        self._placement_rng = np.random.default_rng(kwargs.get("seed"))
        self.ring_state = validate_state(default_state() if ring_state is None else ring_state)
        self.task_state = self.ring_state
        self._init_worktable(self.task_state, physics_profile, geometry_profile, vibration, imu_mode, imu_seed)
        self._success = False
        self._stage = 0
        self._candidate_since = None
        self._conditions = {}
        self.use_object_obs = use_object_obs
        self._init_robosuite(robots, controller_configs, self.task_state, kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos = np.asarray(self.geometry_profile["initial_joint_qpos_rad"])
        robot.robot_model.set_base_xpos(self.geometry_profile["robot_base_pos_m"])
        self.robot_base_body_name = robot.robot_model.root_body
        self.gripper_body_name = robot.robot_model.eef_name["right"]
        if type(robot.gripper["right"]).__name__ != "PandaGripper":
            raise ValueError("RingOnPeg requires PandaGripper")
        self.arena = ShakeBenchArena(
            table_offset=self.geometry_profile["table_top_pos_m"],
            isolator_config=self.physics_profile.isolator_config(),
            worktable_mount=self.worktable_mount,
            scene_config=self.scene_path,
        )
        self.worktable_body_name = self.arena.worktable_body_name
        support = (
            ET.parse(xml_path_completion(self.geometry_profile["robot_support_mjcf"]))
            .getroot()
            .find("./worldbody/body[@name='robot_support']")
        )
        self.arena.worldbody.append(support)
        self.peg_origin = np.array([*self.ring_state["peg_xy_m"], self.arena.table_half_size[2] + BOARD_HEIGHT_M])
        if self.free_peg:
            # Free-body poses are reset through qpos so GPU worlds can share one model.
            peg_position = self.arena.table_top_abs + [*DEFAULT_PEG_XY_M, BOARD_HEIGHT_M]
            peg = ET.SubElement(self.arena.worldbody, "body", name="ring_peg", pos=array_to_string(peg_position))
            ET.SubElement(peg, "freejoint", name="ring_peg_free_joint")
        else:
            peg = ET.SubElement(
                self.arena.worktable_body, "body", name="ring_peg", pos=array_to_string(self.peg_origin)
            )
        contact = self.physics_profile.pair_attributes(
            float(self.physics_profile.contact["sliding_mu"]["table_object"])
        )
        # Geom friction uses three coefficients, unlike an explicit five-coefficient pair.
        contact["friction"] = array_to_string(
            [
                float(self.physics_profile.contact["sliding_mu"]["table_object"]),
                self.physics_profile.contact_torsional_mu,
                self.physics_profile.contact_rolling_mu,
            ]
        )
        contact["priority"] = "1"
        self.board_contact_names, self.peg_contact_names = add_ring_peg(
            self.arena.asset, peg, contact, free=self.free_peg
        )
        self.rings = {
            name: make_ring(f"{name}_ring", **spec, half_height=RING_HALF_HEIGHT_M, segments=RING_SEGMENTS)
            for name, spec in RINGS.items()
        }
        self.model = ManipulationTask(self.arena, [robot.robot_model], list(self.rings.values()))
        if self.free_peg:
            # The free joint crosses MuJoCo's sparse-auto threshold; MJWarp needs dense inertia.
            self.model.root.find("option").set("jacobian", "dense")
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        pads = robot.gripper["right"].important_geoms
        finger_names = pads["left_fingerpad"] + pads["right_fingerpad"]
        for ring in self.rings.values():
            for ring_geom in ring.contact_geoms:
                for partner in ["table_collision", *self.peg_contact_names, *finger_names]:
                    finger = partner in finger_names
                    attributes = self.physics_profile.pair_attributes(
                        float(
                            self.physics_profile.contact["sliding_mu"]["finger_object" if finger else "table_object"]
                        ),
                        finger_contact=finger,
                    )
                    ET.SubElement(self.model.contact, "pair", geom1=ring_geom, geom2=partner, **attributes)
        for first, second in combinations(self.rings.values(), 2):
            for large, small in ((a, b) for a in first.contact_geoms for b in second.contact_geoms):
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=large,
                    geom2=small,
                    **self.physics_profile.pair_attributes(
                        float(self.physics_profile.contact["sliding_mu"]["table_object"])
                    ),
                )

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.ring_body_ids = {name: model.body_name2id(ring.root_body) for name, ring in self.rings.items()}
        self.peg_body_id = model.body_name2id("ring_peg")
        self.ring_geom_ids = {
            name: {model.geom_name2id(geom) for geom in ring.contact_geoms} for name, ring in self.rings.items()
        }
        self.peg_geom_ids = {model.geom_name2id(name) for name in self.peg_contact_names}
        self.board_geom_ids = {model.geom_name2id(name) for name in self.board_contact_names}
        self.table_geom_id = model.geom_name2id("table_collision")
        self.robot_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_internal(self):
        super()._reset_internal()
        self.reset_settle_duration_s = 0.0
        if not self.deterministic_reset:
            if self._randomize_placement:
                self.ring_state = sample_state(self._placement_rng, base_state=self.ring_state)
                self.task_state = self.ring_state
            if self.free_peg:
                self.sim.data.set_joint_qpos(
                    "ring_peg_free_joint",
                    [*(self.arena.table_top_abs + [*self.ring_state["peg_xy_m"], BOARD_HEIGHT_M]), 1, 0, 0, 0],
                )
            else:
                self.peg_origin[:2] = self.ring_state["peg_xy_m"]
                self.sim.model.body_pos[self.peg_body_id] = self.peg_origin
            for name, ring in self.rings.items():
                yaw = self.ring_state[f"{name}_ring_yaw_rad"]
                self.sim.data.set_joint_qpos(
                    ring.joints[0],
                    [
                        *(
                            self.arena.table_top_abs
                            + [
                                *self.ring_state[f"{name}_ring_xy_m"],
                                BOARD_HEIGHT_M + RING_HALF_HEIGHT_M + 0.001,
                            ]
                        ),
                        np.cos(yaw / 2),
                        0,
                        0,
                        np.sin(yaw / 2),
                    ],
                )
            self._settle()
        self.sim.forward()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        self._success, self._stage, self._candidate_since, self._conditions = False, 0, None, {}

    def _settle(self):
        """Settle the support and ring with robot joints fixed, before the clock starts."""
        model, data = self.sim.model._model, self.sim.data._data
        robot = self.robots[0]
        qpos_ids = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
        qvel_ids = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
        fixed_pose = data.qpos[qpos_ids].copy()
        # Rim-supported rings can rock slightly: distinguish m/s from rad/s.
        velocity_limits = np.full(model.nv, 0.001)
        for name, ring in self.rings.items():
            adr = model.jnt_dofadr[self.sim.model.joint_name2id(ring.joints[0])]
            velocity_limits[adr + 3 : adr + 6] = 0.001 / RINGS[name]["outer_radius"]
        quiet = 0
        self.reset_settle_duration_s = 0.0
        stride = max(1, round(0.1 / model.opt.timestep))
        previous_pose = data.qpos.copy()
        mean_velocity = np.zeros(model.nv)
        for step in range(round(5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[qpos_ids], data.qvel[qvel_ids] = fixed_pose, 0
            if (step + 1) % stride:
                continue
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError("non-finite ring reset")
            # Use pose drift over 100 ms, not instantaneous soft-contact jitter.
            mujoco.mj_differentiatePos(model, mean_velocity, stride * model.opt.timestep, previous_pose, data.qpos)
            previous_pose[:] = data.qpos
            quiet = quiet + stride if np.all(np.abs(mean_velocity) < velocity_limits) else 0
            if quiet * model.opt.timestep >= 0.2:
                self.reset_settle_duration_s = (step + 1) * model.opt.timestep
                break
        else:
            raise RuntimeError("ring reset did not settle within 5 simulation seconds")
        data.qvel[:], data.qacc_warmstart[:], data.time = 0, 0, 0

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        self._conditions = {name: self._success_conditions(name) for name in RINGS}
        if self._success:
            return
        ordered = list(self._conditions.values())
        # Every completed ring must remain seated. Later rings must stay off the
        # peg until their turn; removing an early ring permits order correction.
        ready = all(all(c.values()) for c in ordered[: self._stage + 1]) and not any(
            c["on_peg"] for c in ordered[self._stage + 1 :]
        )
        if ready:
            if self._candidate_since is None:
                self._candidate_since = sample_time_s
            if sample_time_s - self._candidate_since >= HOLD_DURATION_S - 1e-12:
                self._stage += 1
                self._candidate_since = None
                self._success = self._stage == len(RINGS)
        else:
            self._candidate_since = None

    def _success_conditions(self, name):
        model, data = self.sim.model._model, self.sim.data._data
        ring = self.rings[name]
        body_id = self.ring_body_ids[name]
        geom_ids = self.ring_geom_ids[name]
        pose = pose_twist_in_frame(self.sim, ring.root_body, "ring_peg")
        rotation = data.xmat[body_id].reshape(3, 3).T @ data.xmat[self.peg_body_id].reshape(3, 3)
        axis = rotation[:, 2]
        peg_in_ring = -rotation @ pose.position_m
        cosine = abs(axis[2])
        # Bound the taper by its widest radius across the ring slab, then check
        # every polygon wall including tilt. This is conservative for tilted rings.
        clearance = -np.inf
        if cosine > 0.5:
            intersection = peg_in_ring[:2] - peg_in_ring[2] * axis[:2] / axis[2]
            slope = RING_WALL_NORMALS @ axis[:2] / axis[2]
            lowest_z = (
                pose.position_m[2]
                - (RING_HALF_HEIGHT_M + RINGS[name]["inner_radius"] * np.sqrt(max(0.0, 1 - cosine**2))) / cosine
            )
            shaft_height = PEG_HEIGHT_M - PEG_HEAD_RADIUS_M
            radius = PEG_RADIUS_M + (PEG_TOP_RADIUS_M - PEG_RADIUS_M) * np.clip(lowest_z / shaft_height, 0, 1)
            extent = (
                RING_WALL_NORMALS @ intersection + radius * np.sqrt(1 + slope**2) + RING_HALF_HEIGHT_M * np.abs(slope)
            )
            clearance = RINGS[name]["inner_radius"] * np.cos(np.pi / RING_SEGMENTS) - np.max(extent)
        support_force, any_support_force, released = 0.0, 0.0, True
        ring_index = list(RINGS).index(name)
        support_ids = self.board_geom_ids if ring_index == 0 else self.ring_geom_ids[list(RINGS)[ring_index - 1]]
        all_support_ids = {self.table_geom_id} | self.board_geom_ids | self.peg_geom_ids
        for ids in self.ring_geom_ids.values():
            all_support_ids |= ids
        force = np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.geom1 in geom_ids:
                other = contact.geom2
            elif contact.geom2 in geom_ids:
                other = contact.geom1
            else:
                continue
            if other in self.robot_geom_ids and contact.dist <= 0.001:
                released = False
            if other in all_support_ids:
                mujoco.mj_contactForce(model, data, index, force)
                any_support_force += max(0.0, force[0])
                if other in support_ids:
                    support_force += max(0.0, force[0])
        return {
            "on_peg": bool(
                clearance >= -HOLE_PENETRATION_TOLERANCE_M
                and released
                and 0 < pose.position_m[2] < PEG_HEIGHT_M
                and any_support_force > 0.01
            ),
            "threaded": bool(clearance >= -HOLE_PENETRATION_TOLERANCE_M),
            "upright": bool(cosine >= np.cos(np.deg2rad(10))),
            "seated": bool(abs(pose.position_m[2] - RING_HALF_HEIGHT_M * (2 * ring_index + 1)) <= 0.003),
            "supported": bool(support_force > 0.01),
            "released": released,
            "stable": bool(
                np.linalg.norm(pose.linear_velocity_m_s) <= 0.02 and np.linalg.norm(pose.angular_velocity_rad_s) <= 0.3
            ),
        }

    def _get_observations(self, force_update=False):
        obs = super()._get_observations(force_update=force_update)
        obs.update(self.table_imu_provider.observation(self.sim))
        for prefix, body in [(f"{name}_ring", ring.root_body) for name, ring in self.rings.items()] + [
            ("peg", "ring_peg")
        ]:
            pose = pose_twist_in_frame(self.sim, body, self.robot_base_body_name)
            obs[f"{prefix}_pos_robot_base"] = pose.position_m
            obs[f"{prefix}_quat_wxyz_robot_base"] = pose.quaternion_wxyz
        assert_policy_observation_is_clean(obs)
        return obs

    def observation_contract(self):
        contract = {key: dict(POLICY_FIELD_CONTRACT[key]) for key in self.table_imu_provider.policy_keys}
        for key, shape, units, frame in (
            ("robot0_joint_pos", (7,), "rad", "robot_base"),
            ("robot0_joint_vel", (7,), "rad/s", "robot_base"),
            ("robot0_gripper_qpos", (2,), "m", "gripper"),
            ("robot0_gripper_qvel", (2,), "m/s", "gripper"),
            *((f"{prefix}_pos_robot_base", (3,), "m", "robot_base") for prefix in ("large_ring", "small_ring", "peg")),
            *(
                (f"{prefix}_quat_wxyz_robot_base", (4,), "unit quaternion wxyz", "robot_base")
                for prefix in ("large_ring", "small_ring", "peg")
            ),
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
            "task_type": "ring_on_peg",
            "version": self.ring_state["task"]["version"],
            "scoreable": False,
            "initial_phase": self.ring_state.get("initial_phase", "raw"),
            "large_ring_peg_offset_xy_m": (
                (
                    np.asarray(self.ring_state["large_ring_xy_m"], dtype=float)
                    - np.asarray(self.ring_state["peg_xy_m"], dtype=float)
                ).tolist()
                if self.ring_state.get("initial_phase") == "middle"
                else None
            ),
            "rings": deepcopy(RINGS),
            "placement_order": list(RINGS),
            "board_radius_m": BOARD_RADIUS_M,
            "board_height_m": BOARD_HEIGHT_M,
            "peg_head_radius_m": PEG_HEAD_RADIUS_M,
            "ring_half_height_m": RING_HALF_HEIGHT_M,
            "ring_segments": RING_SEGMENTS,
            "peg_base_radius_m": PEG_RADIUS_M,
            "peg_top_radius_m": PEG_TOP_RADIUS_M,
            "peg_height_m": PEG_HEIGHT_M,
            "peg_free_on_table": self.free_peg,
            "hold_duration_s": HOLD_DURATION_S,
            "hole_penetration_tolerance_m": HOLE_PENETRATION_TOLERANCE_M,
            "geometry_profile": self.geometry_profile["profile_id"],
        }

    def get_metrics(self):
        return {
            "success": {
                "passed": bool(self._success),
                "stage": self._stage,
                "subconditions": deepcopy(self._conditions),
            }
        }


register_task(
    "ring_on_peg",
    TaskDefinition(
        env_factory=RingOnPeg,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"ring_state": state},
        describe=lambda state: {
            "task_id": "ring_on_peg",
            "instruction": "Stack the blue large ring, then the yellow small ring on the wooden peg.",
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
