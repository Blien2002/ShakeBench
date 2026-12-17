"""Use a handheld U pusher to park a free wooden pedestal in a partially visible target."""

from copy import deepcopy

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
    TARGET_SURFACE_SLIDING_MU,
    add_task_target,
    add_u_pusher,
    u_pusher_clearance_xy,
)
from shakebench.utils.evaluation.metrics import pose_twist_in_frame

TASK = {"task_type": "peg_push", "version": 1}
STATE_SCHEMA = "shakebench.peg_push.states"
# The standard task_close image contains one third of the projected disc at rest.
GOAL_XY_M = (0.18604, 0.0)
GOAL_SUPPORT_GEOM_NAME = "peg_push_goal_surface"
GOAL_SLIDING_MU = TARGET_SURFACE_SLIDING_MU
TOOL_XY_M = (0.02, 0.20)
# Even the forwardmost base starts clear of the goal disc.
SPAWN_LOW_M = (-0.125, -0.150)
SPAWN_HIGH_M = (0.035, 0.125)
SPAWN_TOOL_GAP_M = 0.010
HOLD_S = 0.25
MIN_PUSH_M = 0.04
PUSH_CONTACT_GAP_S = 0.05
INSTRUCTION = (
    "Grasp the U pusher by its black handle. Push the upright wooden peg away from the robot and park its entire "
    "base in the green circle at the far end of the table. Only part of the circle is visible in the main camera."
)


def state_variants():
    return {"default": {}}


def default_state():
    return dict(
        state_id="peg-push-dev",
        task=TASK.copy(),
        peg_xy_m=[-0.020, 0.0],
        excitation_seed=0,
        imu_seed=0,
        t0_s=0.0,
    )


def valid_spawn_xy(xy):
    """Check the center bounds and the gap from the outside of the base to the parked tool."""
    xy = np.asarray(xy)
    return (
        xy.shape == (2,)
        and xy.dtype.kind in "fiu"
        and np.all(xy >= SPAWN_LOW_M)
        and np.all(xy <= SPAWN_HIGH_M)
        and u_pusher_clearance_xy(xy - TOOL_XY_M) >= BOARD_RADIUS_M + SPAWN_TOOL_GAP_M
    )


def _sample_spawn_xy(rng):
    for _ in range(1000):
        xy = rng.uniform(SPAWN_LOW_M, SPAWN_HIGH_M)
        if valid_spawn_xy(xy):
            return xy.tolist()
    raise RuntimeError("could not sample a PegPush start clear of the parked tool")


def validate_state(state):
    validate_common_state_fields(state)
    if (
        set(state) - {"split"} != set(default_state())
        or state["task"] != TASK
        or type(state["task"]["version"]) is not int
    ):
        raise ValueError("expected a peg_push v1 state")
    xy = np.asarray(state["peg_xy_m"])
    if not valid_spawn_xy(xy):
        raise ValueError("peg_xy_m must be in the PegPush start region and clear of the parked tool")
    return {**deepcopy(state), "peg_xy_m": xy.astype(float).tolist()}


def sample_state(rng, *, split="train", state_id=None):
    return validate_state(
        dict(
            default_state(),
            state_id="peg-push-sampled" if state_id is None else state_id,
            split=split,
            peg_xy_m=_sample_spawn_xy(rng),
            excitation_seed=int(rng.integers(2**32)),
            imu_seed=int(rng.integers(2**32)),
        )
    )


def load_states(payload):
    version = payload.get("schema_version")
    if payload.get("schema_id") != STATE_SCHEMA or type(version) is not int or version != TASK["version"]:
        raise ValueError("unsupported PegPush schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("nonempty PegPush states required")
    states = [validate_state(s) for s in payload["states"]]
    if len({s["state_id"] for s in states}) != len(states):
        raise ValueError("duplicate PegPush state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class PegPush(PedestalToolScene, ShakeBenchEnv):
    """Panda pushes the wooden peg along the tabletop with the open end of its tool."""

    _tool_body_name = "u_pusher_tool"
    goal_support_geom_name = GOAL_SUPPORT_GEOM_NAME
    goal_sliding_mu = GOAL_SLIDING_MU

    def __init__(self, robots="Panda", *, task_state=None, **kwargs):
        self._sample_on_reset = task_state is None
        super().__init__(
            robots, task_state=validate_state(default_state() if task_state is None else task_state), **kwargs
        )

    def _build_task_scene(self):
        self._add_free_pedestal()
        self.tool_geom_names = add_u_pusher(self.arena.asset, self.arena.worldbody)
        add_task_target(self.arena, "peg_push", GOAL_XY_M)
        return []

    def _setup_task_references(self):
        super()._setup_task_references()
        model = self.sim.model._model
        self.grip_id = model.geom("u_pusher_grip").id
        self.head_ids = self.tool_geom_ids - {self.grip_id, model.geom("u_pusher_shaft").id}
        self.shaft_id = model.geom("ring_peg_shaft_collision").id
        pads = self.robots[0].gripper["right"].important_geoms
        self.pad_ids = [{model.geom(n).id for n in pads[side]} for side in ("left_fingerpad", "right_fingerpad")]

    def _reset_task_state(self):
        if self.deterministic_reset:
            return
        if self._sample_on_reset:
            self.task_state["peg_xy_m"] = _sample_spawn_xy(self.rng)
        top = self.arena.table_top_abs
        model = self.sim.model._model
        grip = model.geom(self.grip_id)
        tip = model.geom("u_pusher_left")
        tip_x = tip.pos[0] + tip.size[1]
        span = tip_x - (grip.pos[0] + grip.size[0])
        # Match the support heights of the grip's front edge and the two symmetric capsule tips.
        pitch = np.arctan2(grip.size[2], span) - np.arcsin(tip.size[0] / np.hypot(span, grip.size[2]))
        tool_z = tip.size[0] + tip_x * np.sin(pitch)
        tool_quat = (np.cos(pitch / 2), 0, np.sin(pitch / 2), 0)
        for joint, xy, z, quat in (
            ("ring_peg_free_joint", self.task_state["peg_xy_m"], BOARD_HEIGHT_M + 0.0001, (1, 0, 0, 0)),
            ("u_pusher_joint", TOOL_XY_M, tool_z, tool_quat),
        ):
            self.sim.data.set_joint_qpos(joint, [*(top + [*xy, z]), *quat])
            self.sim.data.set_joint_qvel(joint, np.zeros(6))

    def _reset_task_metrics(self):
        self._success = self._violation = False
        self._push_m = 0.0
        self._last_push_time = -np.inf
        self._last_push_x = 0.0
        self._hold_since = None
        self._conditions = {}

    def _score_sample(self, sample, policy_step=False):
        if sample.invalid:
            self._violation, self._success = True, False
            self._hold_since = None
            return
        table = sample.xmat[self.table_body_id].reshape(3, 3)
        axis = table.T @ sample.xmat[self.peg_body_id].reshape(3, 3)[:, 2]
        pose = pose_twist_in_frame(
            sample.view,
            "ring_peg",
            self.worktable_body_name,
            frame_local_origin_m=(0, 0, self.arena.table_half_size[2]),
        )
        center = pose.position_m - axis * BOARD_HEIGHT_M / 2
        extents = BOARD_RADIUS_M * np.sqrt(np.maximum(0, 1 - axis**2)) + BOARD_HEIGHT_M / 2 * np.abs(axis)
        top = sample.xpos[self.table_body_id] + table[:, 2] * self.arena.table_half_size[2]
        goal_margin = self._goal_margin(sample, table, top, GOAL_XY_M)
        gap = center[2] - extents[2]
        supported = head_push = direct = False
        grip_partners = set()
        for i, c in enumerate(sample.contact):
            a, b = c.geom1, c.geom2
            pair = {a, b}
            if c.dist > 0.001:
                continue
            direct |= bool(pair & self.robot_geom_ids and pair & self.target_geom_ids)
            if sample.contact.force[i, 0] <= 0:
                continue
            if self.grip_id in pair:
                grip_partners.update(pair)
            supported |= not pair.isdisjoint(self.peg_support_geom_ids) and bool(pair & self.board_geom_ids)
            if self.shaft_id in pair and pair & self.head_ids:
                normal_on_peg = c.frame[:3] if b == self.shaft_id else -c.frame[:3]
                head_push |= normal_on_peg @ table[:, 0] > 0
        pushing = head_push and all(grip_partners & pads for pads in self.pad_ids)
        # Loaded contacts pulse during sliding. Credit only travel bracketed by two driven samples.
        if pushing:
            if sample.time - self._last_push_time <= PUSH_CONTACT_GAP_S:
                self._push_m += float(center[0] - self._last_push_x)
            self._last_push_time, self._last_push_x = sample.time, float(center[0])
        on_table = np.all(np.abs(center[:2]) + extents[:2] <= self.arena.table_half_size[:2] + 0.001)
        self._violation |= bool(
            direct
            or not on_table
            or abs(gap) > 0.006
            or axis[2] < np.cos(np.deg2rad(25))
            or (goal_margin >= 0 and self._push_m < MIN_PUSH_M)
        )
        stable = (
            np.linalg.norm(pose.linear_velocity_m_s) <= 0.025 and np.linalg.norm(pose.angular_velocity_rad_s) <= 0.35
        )
        ready = goal_margin >= 0 and supported and stable and axis[2] >= np.cos(np.deg2rad(10)) and not self._violation
        if ready:
            if self._hold_since is None:
                self._hold_since = sample.time
        else:
            self._hold_since = None
        elapsed = 0.0 if self._hold_since is None else sample.time - self._hold_since
        self._success = (self._success or elapsed >= HOLD_S - 1e-9) and not self._violation
        self._conditions = dict(
            goal_margin_m=float(goal_margin),
            held_head_push=bool(pushing),
            held_push_distance_m=self._push_m,
            supported=bool(supported),
            stable=bool(stable),
            upright_cosine=float(axis[2]),
            support_gap_m=float(gap),
            direct_robot_contact=bool(direct),
            hold_elapsed_s=float(elapsed),
        )

    def _get_task_metrics(self):
        return dict(
            success=dict(passed=bool(self._success), subconditions=self._conditions.copy()),
            task_rule_violation=bool(self._violation),
        )

    def get_policy_task_context(self):
        return dict(
            **TASK,
            goal_xy_m=list(GOAL_XY_M),
            target_radius_m=TARGET_RADIUS_M,
            target_surface_sliding_mu=self.goal_sliding_mu,
            goal_frame="worktable_top",
            main_camera="task_close",
            nominal_visible_goal_fraction=1 / 3,
            min_held_push_m=MIN_PUSH_M,
            hold_duration_s=HOLD_S,
        )


register_task(
    "peg_push",
    TaskDefinition(
        env_factory=PegPush,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {"task_id": "peg_push", "instruction": INSTRUCTION},
        fingerprint=lambda state: {k: v for k, v in state.items() if k not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
