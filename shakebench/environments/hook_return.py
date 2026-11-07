"""Return a free Ring pedestal with an open U hook, then actively disengage."""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy

import mujoco
import numpy as np
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.environments.base import ShakeBenchTask
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.models.objects.hook_return import (
    GRASP_LOCAL_M,
    GRIP_HALF_SIZE_M,
    HOOK_RADIUS_M,
    TOOL_MASS_KG,
    WIRE_RADIUS_M,
    add_hook_tool,
    resting_tool_pose,
    tool_segments,
)
from shakebench.models.objects.ring_board import BOARD_HEIGHT_M, BOARD_RADIUS_M
from shakebench.models.objects.ring_peg import PEG_HEAD_RADIUS_M, PEG_HEIGHT_M, PEG_MASS_KG, PEG_RADIUS_M, add_ring_peg
from shakebench.scene.config import configure_scene_rendering
from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.sensors.providers import POLICY_FIELD_CONTRACT
from shakebench.tasks.metrics import pose_twist_in_frame
from shakebench.tasks.privilege import assert_policy_observation_is_clean
from shakebench.tasks.registry import TaskDefinition, register_state_loader, register_task

STATE_SCHEMA = "shakebench.hook_return.states"
TASK_VERSION = 11
FIXED_GOAL_XY_M = np.array([-0.10, 0.0])
# Historical v5-v7 band; saved states retain their original validation contract.
FAR_X_RANGE_M = (0.060, 0.080)
FAR_ABS_Y_RANGE_M = (0.0, 0.080)
# v8 required the whole pedestal in view; retain its saved-state contract.
LEGACY_V8_X_RANGE_M = (-0.261, 0.10970829063346381)
LEGACY_V8_VIEW_LIMITS_M = np.array([0.2306894794139106, 0.23068923824344034, 0.10414226574226654, 0.2973654270625822])
# v9 allowed a visible cap centre; retain this rule only for saved v9 states.
LEGACY_V9_X_RANGE_M = (-0.077, 0.237)
LEGACY_V9_VIEW_LIMITS_M = np.array([0.2679392677626143, 0.26793906395244205, 0.22499072689358685, 0.31088760482146943])
LEGACY_V10_X_RANGE_M = (-0.077, 0.160)
LEGACY_V10_VIEW_LIMITS_M = np.array([0.25441709000372703, 0.25441688619355474, 0.15213527580336694, 0.2973654270625822])
# Keep the upper half of the shaft and the whole cap in view, allowing partial
# lower-shaft cropping but excluding cap-only cases (1 px margin at 512 px).
MIN_VISIBLE_SHAFT_FRACTION = 0.5
SPAWN_X_RANGE_M = (-0.077, 0.194)
SPAWN_Y_RANGE_M = (-0.236, 0.236)
SPAWN_VISIBLE_Z_M = BOARD_HEIGHT_M + PEG_HEIGHT_M - PEG_HEAD_RADIUS_M
SPAWN_VIEW_NORMALS_XY = np.array(
    [
        [0.3209987314112324, -1.0000001014931925],
        [0.32099858604751846, 1.0000002270173738],
        [0.9492652123362104, -9.919766234496754e-09],
        [-0.3072678948774596, 1.3544394772029688e-07],
    ]
)
SPAWN_VIEW_LIMITS_M = np.array([0.25441709000372703, 0.25441688619355474, 0.18429130789296397, 0.2973654270625822])
FIXED_TOOL_XY_M = np.array([0.02, 0.20])
HOLD_DURATION_S = 0.75
TARGET_HALF_SIZE_M = np.array([0.085, 0.085])
SPEED_LIMIT_M_S = 0.025
SPIN_LIMIT_RAD_S = 0.35
MAX_TILT_RAD = np.deg2rad(10)
MAX_LIFT_M = 0.004
MAX_PENETRATION_M = 0.003
SEPARATION_M = 0.010
# A conservative sphere enclosing the complete original Ring board + tapered peg.
TARGET_BOUND_CENTER_Z_M = 0.040
TARGET_BOUND_RADIUS_M = 0.085
HOOK_HEIGHT_M = 0.045


def default_state():
    """Reproducible development pose; implicit environments sample on reset."""
    return dict(
        state_id="hook-return-000",
        task=dict(task_type="hook_return", version=TASK_VERSION),
        peg_xy_m=[0.070, 0.050],
        goal_xy_m=FIXED_GOAL_XY_M.tolist(),
        tool_xy_m=FIXED_TOOL_XY_M.tolist(),
        tool_yaw_rad=0.0,
        excitation_seed=0,
        imu_seed=0,
        t0_s=0.0,
    )


def validate_state(state):
    """Reject unsupported states before compiling or collecting."""
    required = set(default_state())
    if not isinstance(state, Mapping) or not required <= set(state) or set(state) - required - {"split"}:
        raise ValueError("hook_return state fields must match the task schema")
    task = state["task"]
    if not isinstance(task, Mapping) or set(task) != {"task_type", "version"}:
        raise ValueError("expected hook_return task identity")
    version = task["version"]
    if task["task_type"] != "hook_return" or type(version) is not int or version not in range(1, TASK_VERSION + 1):
        raise ValueError("expected hook_return task version 1 through 11")
    if not isinstance(state["state_id"], str) or not state["state_id"].strip():
        raise ValueError("state_id must be nonempty")
    if "split" in state and state["split"] not in {"train", "eval"}:
        raise ValueError("split must be train or eval")
    result = deepcopy(dict(state))
    if version == 1:
        peg_low, peg_high = [0.2615, 0.2365], [0.262, 0.237]
        goal_low, goal_high = [0.035, 0.18], [0.05, 0.205]
    elif version == 2:
        peg_low, peg_high = [0.255, -0.237], [0.262, 0.237]
        goal_low = goal_high = [0.0, 0.0]
    elif version in (3, 4):
        peg_low, peg_high = [0.220, -0.180], [0.240, 0.180]
        goal_low = goal_high = [0.08, 0.0] if version == 3 else [0.0, 0.0]
    elif version <= 7:
        peg_low, peg_high = [FAR_X_RANGE_M[0], -FAR_ABS_Y_RANGE_M[1]], [FAR_X_RANGE_M[1], FAR_ABS_Y_RANGE_M[1]]
        if version == 5:
            goal_low = goal_high = [0.0, 0.0]
        elif version == 6:
            goal_low = goal_high = [-0.05, 0.0]
        else:
            goal_low = goal_high = FIXED_GOAL_XY_M
    elif version == 8:
        peg_low = [LEGACY_V8_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]]
        peg_high = [LEGACY_V8_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]]
        goal_low = goal_high = FIXED_GOAL_XY_M
    elif version == 9:
        peg_low = [LEGACY_V9_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]]
        peg_high = [LEGACY_V9_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]]
        goal_low = goal_high = FIXED_GOAL_XY_M
    elif version == 10:
        peg_low = [LEGACY_V10_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]]
        peg_high = [LEGACY_V10_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]]
        goal_low = goal_high = FIXED_GOAL_XY_M
    else:
        peg_low = [SPAWN_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]]
        peg_high = [SPAWN_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]]
        goal_low = goal_high = FIXED_GOAL_XY_M
    for key, low, high in (
        ("peg_xy_m", peg_low, peg_high),
        ("goal_xy_m", goal_low, goal_high),
        (
            "tool_xy_m",
            [0.00, 0.13] if version <= 4 else FIXED_TOOL_XY_M,
            [0.04, 0.19] if version <= 4 else FIXED_TOOL_XY_M,
        ),
    ):
        value = np.asarray(state[key], dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all() or np.any(value < low) or np.any(value > high):
            raise ValueError(f"{key} outside the HookReturn spawn region")
        result[key] = value.tolist()
    if version == 2 and abs(result["peg_xy_m"][1]) < 0.230:
        raise ValueError("peg_xy_m must be in a far corner patch")
    for key, low, high in (("tool_yaw_rad", -0.08, 0.08), ("t0_s", 0, float("inf"))):
        value = state[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be finite in [{low}, {high}]")
        result[key] = float(value)
    for key in ("excitation_seed", "imu_seed"):
        if type(state[key]) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"{key} must be an integer in [0, 2**32)")
    if version >= 8 and not valid_spawn_xy(result["peg_xy_m"], result["tool_yaw_rad"], version=version):
        raise ValueError("peg_xy_m must be in view, clear of the tool and outside the completed goal")
    return result


def valid_spawn_xy(xy, tool_yaw=0.0, *, version=TASK_VERSION):
    """Keep at least half the shaft and the cap visible, with collision-free support."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        return False
    if version == 8:
        x_range, limits = LEGACY_V8_X_RANGE_M, LEGACY_V8_VIEW_LIMITS_M
    elif version == 9:
        x_range, limits = LEGACY_V9_X_RANGE_M, LEGACY_V9_VIEW_LIMITS_M
    elif version == 10:
        x_range, limits = LEGACY_V10_X_RANGE_M, LEGACY_V10_VIEW_LIMITS_M
    else:
        x_range, limits = SPAWN_X_RANGE_M, SPAWN_VIEW_LIMITS_M
    low = [x_range[0], SPAWN_Y_RANGE_M[0]]
    high = [x_range[1], SPAWN_Y_RANGE_M[1]]
    if np.any(xy < low) or np.any(xy > high) or np.any(SPAWN_VIEW_NORMALS_XY @ xy > limits):
        return False
    if np.all(np.abs(xy - FIXED_GOAL_XY_M) + BOARD_RADIUS_M <= TARGET_HALF_SIZE_M):
        return False
    _, quat = resting_tool_pose(tool_yaw)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    rotation = matrix.reshape(3, 3)
    for a, b, radius in tool_segments():
        a, b = (rotation @ a)[:2] + FIXED_TOOL_XY_M, (rotation @ b)[:2] + FIXED_TOOL_XY_M
        ab = b - a
        closest = a + ab * np.clip(np.dot(xy - a, ab) / np.dot(ab, ab), 0, 1)
        if np.linalg.norm(xy - closest) < BOARD_RADIUS_M + radius + 0.002:
            return False
    return True


def sample_state(rng, *, split="train", state_id="hook-return-sampled"):
    """Uniformly sample the visible, supported region with fixed goal and tool."""
    for _ in range(10000):
        xy = rng.uniform([SPAWN_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]], [SPAWN_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]])
        if valid_spawn_xy(xy):
            break
    else:
        raise RuntimeError("could not sample a valid visible HookReturn start")
    return validate_state(
        {
            **default_state(),
            "split": split,
            "state_id": state_id,
            "peg_xy_m": xy.tolist(),
            "excitation_seed": int(rng.integers(2**32)),
            "imu_seed": int(rng.integers(2**32)),
        }
    )


def load_states(payload):
    """Load explicit, non-scoreable train/eval assets through the task registry."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] not in range(1, TASK_VERSION + 1)
    ):
        raise ValueError("unsupported hook_return schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if any(state["task"]["version"] != payload["schema_version"] for state in states):
        raise ValueError("state versions must match the asset schema version")
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class HookReturn(ShakeBenchTask):
    """Panda grasps a passive hook, tows the pedestal and withdraws the hook."""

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
        self._sample_on_reset = task_state is None
        self.task_state = validate_state(default_state() if task_state is None else task_state)
        self._init_worktable(self.task_state, physics_profile, geometry_profile, vibration, imu_mode, imu_seed)
        self.use_object_obs = use_object_obs
        self.reset_task_metrics()
        kwargs.setdefault("seed", None if self._sample_on_reset else self.task_state["excitation_seed"])
        self._init_robosuite(robots, controller_configs, self.task_state, kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos = np.asarray(self.geometry_profile["initial_joint_qpos_rad"])
        robot.robot_model.set_base_xpos(self.geometry_profile["robot_base_pos_m"])
        self.robot_base_body_name = robot.robot_model.root_body
        self.gripper_body_name = robot.robot_model.eef_name["right"]
        if type(robot.gripper["right"]).__name__ != "PandaGripper":
            raise ValueError("HookReturn requires PandaGripper")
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
        peg = ET.SubElement(self.arena.worldbody, "body", name="ring_peg")
        ET.SubElement(peg, "freejoint", name="ring_peg_free_joint")
        contact = self.physics_profile.pair_attributes(
            float(self.physics_profile.contact["sliding_mu"]["table_object"])
        )
        contact["friction"] = array_to_string(
            [
                float(self.physics_profile.contact["sliding_mu"]["table_object"]),
                self.physics_profile.contact_torsional_mu,
                self.physics_profile.contact_rolling_mu,
            ]
        )
        contact["priority"] = "1"
        self.board_geom_names, self.peg_geom_names = add_ring_peg(self.arena.asset, peg, contact)
        self.tool_geom_names = add_hook_tool(self.arena.asset, self.arena.worldbody)
        goal = self.task_state["goal_xy_m"]
        # Reuse EdgeRescue's opaque, matte micro-speckled safe-zone finish.
        ET.SubElement(
            self.arena.asset,
            "texture",
            name="hook_return_goal_grain",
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
            name="hook_return_goal_matte",
            texture="hook_return_goal_grain",
            texrepeat="8 8",
            texuniform="true",
            rgba="1 1 1 1",
            emission="0",
            specular="0.04",
            shininess="0.08",
        )
        ET.SubElement(
            self.arena.worktable_body,
            "geom",
            name="hook_return_goal_decal",
            type="box",
            pos=array_to_string([*goal, self.arena.table_half_size[2] + 0.0001]),
            size=array_to_string([*TARGET_HALF_SIZE_M, 0.0001]),
            material="hook_return_goal_matte",
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )
        # Keep the named goal reference for integrations; only the decal is drawn.
        ET.SubElement(
            self.arena.worktable_body,
            "site",
            name="hook_return_goal",
            type="box",
            pos=array_to_string([*goal, self.arena.table_half_size[2] + 0.0003]),
            size=array_to_string([*TARGET_HALF_SIZE_M, 0.0002]),
            rgba="0 0 0 0",
            group="5",
        )
        self.model = ManipulationTask(self.arena, [robot.robot_model], [])
        option = self.model.root.find("option")
        option.set("jacobian", "dense")
        flag = option.find("flag")
        if flag is None:
            flag = ET.SubElement(option, "flag")
        flag.set("multiccd", "enable")
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        fingers = robot.gripper["right"].important_geoms
        finger_names = fingers["left_fingerpad"] + fingers["right_fingerpad"]
        for name in self.board_geom_names + self.peg_geom_names + self.tool_geom_names:
            for partner in ["table_collision", *finger_names]:
                finger = partner in finger_names
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=name,
                    geom2=partner,
                    **self.physics_profile.pair_attributes(
                        float(
                            self.physics_profile.contact["sliding_mu"]["finger_object" if finger else "table_object"]
                        ),
                        finger_contact=finger,
                    ),
                )
        for name in self.tool_geom_names:
            for partner in self.board_geom_names + self.peg_geom_names:
                ET.SubElement(
                    self.model.contact, "pair", geom1=name, geom2=partner, **self.physics_profile.pair_attributes(0.25)
                )

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.peg_body_id = model.body_name2id("ring_peg")
        self.tool_body_id = model.body_name2id("hook_return_tool")
        self.table_body_id = model.body_name2id(self.worktable_body_name)
        self.table_geom_id = model.geom_name2id("table_collision")
        for attr, names in (
            ("board_geom_ids", self.board_geom_names),
            ("peg_geom_ids", self.peg_geom_names),
            ("tool_geom_ids", self.tool_geom_names),
        ):
            setattr(self, attr, {model.geom_name2id(n) for n in names})
        self.target_geom_ids = self.board_geom_ids | self.peg_geom_ids
        self.robot_geom_ids = {
            model.geom_name2id(n) for n in model.geom_names if n.startswith(("robot0_", "gripper0_"))
        }

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            if self._sample_on_reset:
                self.task_state["peg_xy_m"] = sample_state(self.rng)["peg_xy_m"]
            yaw = self.task_state["tool_yaw_rad"]
            tool_height, tool_quat = resting_tool_pose(yaw)
            for joint, xy, z, quat in (
                ("ring_peg_free_joint", self.task_state["peg_xy_m"], BOARD_HEIGHT_M + 0.0001, [1, 0, 0, 0]),
                (
                    "hook_return_tool_joint",
                    self.task_state["tool_xy_m"],
                    tool_height,
                    tool_quat,
                ),
            ):
                self.sim.data.set_joint_qpos(joint, [*(self.arena.table_top_abs + [*xy, z]), *quat])
                self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        self.reset_task_metrics()

    def reset_task_metrics(self):
        self._success = self._violation = False
        self._candidate_since = None
        self._conditions = {}
        self._max_penetration = 0.0
        self._engaged = False
        self._used_tool_before_return = False
        self._returned_without_tool = False

    def record_conditions(
        self,
        time_s,
        margin,
        cosine,
        gap,
        speed,
        spin,
        supported,
        separated,
        direct_contact,
        hook_contact,
        penetration,
        on_table,
    ):
        """Identical CPU/device scorer, consuming every physics sample."""
        finite = np.isfinite([margin, cosine, gap, speed, spin, penetration]).all()
        self._max_penetration = max(self._max_penetration, float(penetration))
        self._engaged |= bool(hook_contact)
        self._used_tool_before_return |= bool(hook_contact and margin < 0)
        if self.task_state["task"]["version"] >= 3:
            # Contact after arrival cannot legitimize a return made without the tool.
            self._returned_without_tool |= bool(margin >= 0 and not self._used_tool_before_return)
        self._violation |= (
            not finite
            or not on_table
            or cosine < np.cos(np.deg2rad(25))
            or gap > MAX_LIFT_M
            or direct_contact
            or penetration > MAX_PENETRATION_M
            or self._returned_without_tool
        )
        ready = (
            margin >= 0
            and cosine >= np.cos(MAX_TILT_RAD)
            and abs(gap) <= 0.002
            and supported
            and separated
            and speed <= SPEED_LIMIT_M_S
            and spin <= SPIN_LIMIT_RAD_S
            and self._engaged
            and not self._violation
        )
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
            base_fully_inside=bool(margin >= 0),
            tool_used_before_return=bool(self._used_tool_before_return),
            returned_without_tool=bool(self._returned_without_tool),
            goal_margin_m=float(margin),
            upright=bool(cosine >= np.cos(MAX_TILT_RAD)),
            upright_cosine=float(cosine),
            support_gap_m=float(gap),
            supported=bool(supported),
            tool_separated=bool(separated),
            direct_robot_contact=bool(direct_contact),
            hook_contact=bool(hook_contact),
            hook_engaged_once=self._engaged,
            speed_m_s=float(speed),
            spin_rad_s=float(spin),
            max_penetration_m=self._max_penetration,
            on_table=bool(on_table),
            hold_elapsed_s=0.0 if self._candidate_since is None else float(time_s - self._candidate_since),
        )

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        d = self.sim.data._data
        table = d.xmat[self.table_body_id].reshape(3, 3)
        top = d.xpos[self.table_body_id] + table @ [0, 0, self.arena.table_half_size[2]]
        position = d.xpos[self.peg_body_id]
        rotation = d.xmat[self.peg_body_id].reshape(3, 3)
        axis = table.T @ rotation[:, 2]
        center = table.T @ (position - top) - axis * BOARD_HEIGHT_M / 2
        extents = BOARD_RADIUS_M * np.sqrt(np.maximum(0, 1 - axis**2)) + BOARD_HEIGHT_M / 2 * np.abs(axis)
        margin = np.min(TARGET_HALF_SIZE_M - np.abs(center[:2] - self.task_state["goal_xy_m"]) - extents[:2])
        supported = direct = hooked = contact_tool = False
        penetration = 0.0
        for c in d.contact[: d.ncon]:
            a, b = c.geom1, c.geom2
            if (
                a in self.target_geom_ids
                or b in self.target_geom_ids
                or a in self.tool_geom_ids
                or b in self.tool_geom_ids
            ):
                penetration = max(penetration, -float(c.dist))
            if c.dist > 0.001:
                continue
            target = a in self.target_geom_ids or b in self.target_geom_ids
            if target:
                supported |= (a in self.board_geom_ids and b == self.table_geom_id) or (
                    b in self.board_geom_ids and a == self.table_geom_id
                )
                direct |= a in self.robot_geom_ids or b in self.robot_geom_ids
                contact_tool |= a in self.tool_geom_ids or b in self.tool_geom_ids
                hooked |= (a in self.peg_geom_ids and b in self.tool_geom_ids) or (
                    b in self.peg_geom_ids and a in self.tool_geom_ids
                )
        bound = position + rotation[:, 2] * TARGET_BOUND_CENTER_Z_M
        tool, tool_rotation = d.xpos[self.tool_body_id], d.xmat[self.tool_body_id].reshape(3, 3)
        separation = float("inf")
        for a, b, radius in tool_segments():
            a, b = tool + tool_rotation @ a, tool + tool_rotation @ b
            ab = b - a
            closest = a + ab * np.clip(np.dot(bound - a, ab) / np.dot(ab, ab), 0, 1)
            separation = min(separation, np.linalg.norm(closest - bound) - radius - TARGET_BOUND_RADIUS_M)
        pose = pose_twist_in_frame(self.sim, "ring_peg", self.worktable_body_name)
        self.record_conditions(
            sample_time_s,
            margin,
            axis[2],
            center[2] - extents[2],
            np.linalg.norm(pose.linear_velocity_m_s),
            np.linalg.norm(pose.angular_velocity_rad_s),
            supported,
            not contact_tool and separation >= SEPARATION_M,
            direct,
            hooked,
            penetration,
            np.all(np.abs(center[:2]) <= [0.325, 0.30]) and center[2] >= extents[2] - 0.003,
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
            contract[key] = dict(shape=shape, dtype="float64", units=units, frame=frame)
        return {
            key: {
                **value,
                "time": "delayed acquisition window" if key.startswith("table_imu") else "current control step",
            }
            for key, value in contract.items()
        }

    def get_policy_task_context(self):
        return dict(
            task_type="hook_return",
            version=self.task_state["task"]["version"],
            scoreable=False,
            target_asset="shared Ring ring_peg / ring_board",
            target_mass_kg=PEG_MASS_KG,
            target_free_6dof=True,
            multiccd_enabled=True,
            board_radius_m=BOARD_RADIUS_M,
            board_height_m=BOARD_HEIGHT_M,
            peg_height_m=PEG_HEIGHT_M,
            peg_base_radius_m=PEG_RADIUS_M,
            tool_mass_kg=TOOL_MASS_KG,
            hook_centerline_radius_m=HOOK_RADIUS_M,
            wire_radius_m=WIRE_RADIUS_M,
            tool_grasp_local_m=GRASP_LOCAL_M.tolist(),
            tool_grip_half_size_m=GRIP_HALF_SIZE_M.tolist(),
            tool_grip_shape="rectangular rubber grip; contact patches resist tool roll",
            goal_xy_m=self.task_state["goal_xy_m"],
            target_half_size_m=TARGET_HALF_SIZE_M.tolist(),
            hold_duration_s=HOLD_DURATION_S,
            separation_m=SEPARATION_M,
            table_containment_rule="base COM over table; actual support required throughout the success hold",
            separation_rule="all tool capsules outside complete target bounding sphere + 10 mm",
            target_bound_center_z_m=TARGET_BOUND_CENTER_Z_M,
            target_bound_radius_m=TARGET_BOUND_RADIUS_M,
            max_lift_m=MAX_LIFT_M,
            max_penetration_m=MAX_PENETRATION_M,
            speed_limit_m_s=SPEED_LIMIT_M_S,
            spin_limit_rad_s=SPIN_LIMIT_RAD_S,
            max_success_tilt_rad=MAX_TILT_RAD,
            max_failure_tilt_rad=float(np.deg2rad(25)),
            hook_height_m=HOOK_HEIGHT_M,
            direct_target_robot_contact_allowed=False,
            tool_use_rule=(
                "real tool-shaft contact before first full goal entry; entry without it is a latched failure"
                if self.task_state["task"]["version"] >= 3
                else "real tool-shaft contact required before success"
            ),
            parameters_status="v1 design choices; Plain feasibility only, not calibrated material measurements",
        )

    def get_metrics(self):
        return {
            "success": {"passed": bool(self._success), "subconditions": deepcopy(self._conditions)},
            "task_rule_violation": bool(self._violation),
        }


register_task(
    "hook_return",
    TaskDefinition(
        env_factory=HookReturn,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": "hook_return",
            "instruction": "Grasp the U hook, pull the far wooden pedestal fully into the green goal, then disengage the hook and leave the pedestal upright and stable.",
        },
        fingerprint=lambda state: {k: v for k, v in state.items() if k not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
