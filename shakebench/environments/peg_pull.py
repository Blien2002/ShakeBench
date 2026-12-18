"""Return a free Ring pedestal with an open U hook, then actively disengage."""

from collections.abc import Mapping
from copy import deepcopy

import mujoco
import numpy as np

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.pedestal_tool import TARGET_RADIUS_M, PedestalToolScene
from shakebench.environments.registry import (
    TaskDefinition,
    register_state_loader,
    register_task,
    validate_common_state_fields,
)
from shakebench.models.objects.shakebench_objects import (
    BOARD_HEIGHT_M,
    BOARD_RADIUS_M,
    GRASP_LOCAL_M,
    GRIP_HALF_SIZE_M,
    HOOK_RADIUS_M,
    PEG_HEAD_RADIUS_M,
    PEG_HEIGHT_M,
    PEG_MASS_KG,
    PEG_RADIUS_M,
    TARGET_SURFACE_SLIDING_MU,
    TOOL_MASS_KG,
    WIRE_RADIUS_M,
    add_hook_tool,
    add_task_target,
    resting_tool_pose,
    tool_segments,
)
from shakebench.utils.evaluation.metrics import pose_twist_in_frame
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE

STATE_SCHEMA = "shakebench.peg_pull.states"
TASK_VERSION = 12
FIXED_GOAL_XY_M = np.array([-0.10, 0.0])
GOAL_SUPPORT_GEOM_NAME = "hook_return_goal_surface"
GOAL_SLIDING_MU = TARGET_SURFACE_SLIDING_MU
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
HOLD_DURATION_S = 0.25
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


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    return {"default": {}}


def default_state():
    """Reproducible development pose; implicit environments sample on reset."""
    return dict(
        state_id="peg-pull-000",
        task=dict(task_type="peg_pull", version=TASK_VERSION),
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
    validate_common_state_fields(state)
    required = set(default_state())
    if not isinstance(state, Mapping) or not required <= set(state) or set(state) - required - {"split", "wm_no_tool"}:
        raise ValueError("peg_pull state fields must match the task schema")
    task = state["task"]
    if not isinstance(task, Mapping) or set(task) != {"task_type", "version"}:
        raise ValueError("expected peg_pull task identity")
    version = task["version"]
    if task["task_type"] not in ("hook_return", "peg_pull") or type(version) is not int or version != TASK_VERSION:
        raise ValueError(f"expected peg_pull task version {TASK_VERSION}; regenerate older states")
    if "wm_no_tool" in state and (state["wm_no_tool"] is not True or state.get("split") != "train"):
        raise ValueError("wooden-pedestal-only mode is reserved for passive WM train states")
    result = deepcopy(dict(state))
    result["task"]["task_type"] = "peg_pull"
    for key, low, high in (
        ("peg_xy_m", [SPAWN_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]], [SPAWN_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]]),
        ("goal_xy_m", FIXED_GOAL_XY_M, FIXED_GOAL_XY_M),
        ("tool_xy_m", FIXED_TOOL_XY_M, FIXED_TOOL_XY_M),
    ):
        value = np.asarray(state[key], dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all() or np.any(value < low) or np.any(value > high):
            raise ValueError(f"{key} outside the PegPull spawn region")
        result[key] = value.tolist()
    for key, low, high in (("tool_yaw_rad", -0.08, 0.08),):
        value = state[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{key} must be finite in [{low}, {high}]")
        result[key] = float(value)
    if not valid_spawn_xy(result["peg_xy_m"], result["tool_yaw_rad"]):
        raise ValueError("peg_xy_m must be in view, clear of the tool and outside the completed goal")
    result["t0_s"] = float(state["t0_s"])
    return result


def valid_spawn_xy(xy, tool_yaw=0.0):
    """Keep at least half the shaft and the cap visible, with collision-free support."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        return False
    low = [SPAWN_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]]
    high = [SPAWN_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]]
    if np.any(xy < low) or np.any(xy > high) or np.any(SPAWN_VIEW_NORMALS_XY @ xy > SPAWN_VIEW_LIMITS_M):
        return False
    if np.linalg.norm(xy - FIXED_GOAL_XY_M) + BOARD_RADIUS_M <= TARGET_RADIUS_M:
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


def sample_state(rng, *, split="train", state_id=None):
    """Uniformly sample the visible, supported region with fixed goal and tool."""
    for _ in range(10000):
        xy = rng.uniform([SPAWN_X_RANGE_M[0], SPAWN_Y_RANGE_M[0]], [SPAWN_X_RANGE_M[1], SPAWN_Y_RANGE_M[1]])
        if valid_spawn_xy(xy):
            break
    else:
        raise RuntimeError("could not sample a valid visible PegPull start")
    return validate_state(
        {
            **default_state(),
            "split": split,
            "state_id": "peg-pull-sampled" if state_id is None else state_id,
            "peg_xy_m": xy.tolist(),
            "excitation_seed": int(rng.integers(2**32)),
            "imu_seed": int(rng.integers(2**32)),
        }
    )


def load_states(payload):
    """Load explicit, non-scoreable train/eval assets through the task registry."""
    if (
        payload.get("schema_id") not in (STATE_SCHEMA, "shakebench.hook_return.states")
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != TASK_VERSION
    ):
        raise ValueError("unsupported peg_pull schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if any(state["task"]["version"] != payload["schema_version"] for state in states):
        raise ValueError("state versions must match the asset schema version")
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class PegPull(PedestalToolScene, ShakeBenchEnv):
    """Panda grasps a passive hook, tows the pedestal and withdraws the hook."""

    _tool_body_name = "hook_return_tool"
    _refresh_robot_state_on_reset = False
    goal_support_geom_name = GOAL_SUPPORT_GEOM_NAME
    goal_sliding_mu = GOAL_SLIDING_MU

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
        self._add_free_pedestal()
        self.tool_geom_names = (
            [] if self.task_state.get("wm_no_tool") else add_hook_tool(self.arena.asset, self.arena.worldbody)
        )
        add_task_target(self.arena, "hook_return", self.task_state["goal_xy_m"])
        return []

    def _reset_task_state(self):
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
                if joint == "hook_return_tool_joint" and self.tool_body_id is None:
                    continue
                self.sim.data.set_joint_qpos(joint, [*(self.arena.table_top_abs + [*xy, z]), *quat])
                self.sim.data.set_joint_qvel(joint, np.zeros(6))

    def _reset_task_metrics(self):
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

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        d = sample
        table = d.xmat[self.table_body_id].reshape(3, 3)
        top = d.xpos[self.table_body_id] + table @ [0, 0, self.arena.table_half_size[2]]
        position = d.xpos[self.peg_body_id]
        rotation = d.xmat[self.peg_body_id].reshape(3, 3)
        axis = table.T @ rotation[:, 2]
        center = table.T @ (position - top) - axis * BOARD_HEIGHT_M / 2
        extents = BOARD_RADIUS_M * np.sqrt(np.maximum(0, 1 - axis**2)) + BOARD_HEIGHT_M / 2 * np.abs(axis)
        margin = self._goal_margin(sample, table, top, self.task_state["goal_xy_m"])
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
                supported |= (a in self.board_geom_ids and b in self.peg_support_geom_ids) or (
                    b in self.board_geom_ids and a in self.peg_support_geom_ids
                )
                direct |= a in self.robot_geom_ids or b in self.robot_geom_ids
                contact_tool |= a in self.tool_geom_ids or b in self.tool_geom_ids
                hooked |= (a in self.peg_geom_ids and b in self.tool_geom_ids) or (
                    b in self.peg_geom_ids and a in self.tool_geom_ids
                )
        bound = position + rotation[:, 2] * TARGET_BOUND_CENTER_Z_M
        if self.tool_body_id is None:
            return  # no active success scoring in the pedestal-only WM scene
        tool, tool_rotation = d.xpos[self.tool_body_id], d.xmat[self.tool_body_id].reshape(3, 3)
        separation = float("inf")
        for a, b, radius in tool_segments():
            a, b = tool + tool_rotation @ a, tool + tool_rotation @ b
            ab = b - a
            closest = a + ab * np.clip(np.dot(bound - a, ab) / np.dot(ab, ab), 0, 1)
            separation = min(separation, np.linalg.norm(closest - bound) - radius - TARGET_BOUND_RADIUS_M)
        pose = pose_twist_in_frame(sample.view, "ring_peg", self.worktable_body_name)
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

    def get_policy_task_context(self):
        return dict(
            task_type="peg_pull",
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
            target_radius_m=TARGET_RADIUS_M,
            target_surface_sliding_mu=self.goal_sliding_mu,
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
            tool_use_rule="real tool-shaft contact before first full goal entry; entry without it is a latched failure",
            parameters_status="v1 design choices; Plain feasibility only, not calibrated material measurements",
        )

    def _get_task_metrics(self):
        return {
            "hold_duration_s": HOLD_DURATION_S,
            "success": {"passed": bool(self._success), "subconditions": deepcopy(self._conditions)},
            "task_rule_violation": bool(self._violation),
        }


register_task(
    "peg_pull",
    TaskDefinition(
        env_factory=PegPull,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": "peg_pull",
            "instruction": (
                "Use the hook to pull the upright peg fully into the green circle. "
                "Disengage the hook and leave the peg upright."
            ),
        },
        fingerprint=lambda state: {k: v for k, v in state.items() if k not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
register_state_loader("shakebench.hook_return.states", load_states)
