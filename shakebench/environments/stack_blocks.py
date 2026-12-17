"""Ordered three-block stacking on the shaken worktable.

Blue, green and yellow 50 mm blocks start apart on the worktable and nothing
is fixed to it, so the blue block is the free base of the tower. The policy
stacks the green block on the blue block, then the yellow block on the green
block. Stage conditions follow RingOnPeg, except that stability is judged by
pose drift relative to the support over a window instead of instantaneous
twist, which misreads standing towers as unstable under vibration. Only plain
blocks are supported by the explicit state schema.
"""

import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

import mujoco
import numpy as np

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.registry import (
    TaskDefinition,
    register_state_loader,
    register_task,
    validate_common_state_fields,
)
from shakebench.models.objects.shakebench_objects import BLOCK_DENSITY_KG_M3, make_stack_blocks
from shakebench.models.objects.shakebench_objects import stack_parts as parts
from shakebench.utils.evaluation.metrics import pose_twist_in_frame
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.utils.simulation.sampling import ContactCalibration, contact_force

BLOCK_HALF_M = parts.BLOCK_HALF_M
BLOCK_NAMES = parts.PARTS
WOOD_WOOD_MU = 0.45
HOLD_DURATION_S = 0.5
TILT_MAX_RAD = np.deg2rad(10.0)
DRIFT_WINDOW_S = 0.5
DRIFT_POSITION_M = 0.003
DRIFT_ANGLE_RAD = np.deg2rad(2.0)
BASE_BLOCK_XY_M = (-0.060, -0.150)
BLUE_BLOCK_SPAWN_LOW_M = (-0.140, -0.210)
BLUE_BLOCK_SPAWN_HIGH_M = (0.020, -0.090)
BLOCK_SPAWN_LOW_M = (-0.240, 0.040)
BLOCK_SPAWN_HIGH_M = (0.020, 0.220)
MIN_BLOCK_SPACING_M = 0.12
MAX_START_YAW_RAD = np.pi / 4
METRIC_PERIOD_S = 0.01  # Integrate support at the physics rate and evaluate the completed window at 100 Hz.
PLAIN_TABLE_SEPARATION_TOLERANCE_M = 50e-6
PLAIN_SUCCESS_RULE = "ordered_released_supported_stable"
STATE_SCHEMA = "shakebench.stack_blocks.states"
SCHEMA_VERSION = 1


def plain_footprints_overlap(relative, rotation):
    """Positive area overlap of projected cube footprints, without centre/yaw alignment.

    Separating axes are the support square axes and the normals of the projected
    cube edges. Touching only an edge is not an overlapping support footprint.
    """
    projected = np.asarray(rotation)[:2, :]
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    axes += [np.array([-edge[1], edge[0]]) for edge in projected.T]
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-12:
            continue
        axis = axis / length
        support_extent = BLOCK_HALF_M * np.sum(np.abs(axis))
        block_extent = BLOCK_HALF_M * np.sum(np.abs(axis @ projected))
        if abs(float(axis @ relative[:2])) >= support_extent + block_extent - 1e-9:
            return False
    return True


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    return {"plain": {}}


def default_state():
    """Return a complete deterministic development episode."""
    return {
        "state_id": "stack-blocks-000",
        "task": {"task_type": "stack_blocks", "version": 1},
        "joint": "plain",
        "blue_block_xy_m": list(BASE_BLOCK_XY_M),
        "blue_block_yaw_rad": 0.0,
        "green_block_xy_m": [-0.110, 0.115],
        "green_block_yaw_rad": 0.0,
        "yellow_block_xy_m": [0.040, 0.120],
        "yellow_block_yaw_rad": 0.0,
        "order": list(BLOCK_NAMES),
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }


def validate_state(state):
    """Validate explicit stationary starts without hidden randomness."""
    validate_common_state_fields(state)
    required = set(default_state())
    if not isinstance(state, Mapping) or not required <= set(state) or set(state) - required - {"split"}:
        raise ValueError("stack state fields must match the explicit version 1 schema")
    if state["task"] != {"task_type": "stack_blocks", "version": 1}:
        raise ValueError("expected stack_blocks task version 1")
    result = deepcopy(dict(state))
    if result["joint"] not in parts.JOINT_SPECS:
        raise ValueError(f"joint must name one of {sorted(parts.JOINT_SPECS)}")
    if list(result["order"]) != list(BLOCK_NAMES):
        raise ValueError("order must list blue, green, yellow from bottom to top in version 1")
    points = []
    for name in BLOCK_NAMES:
        xy = np.asarray(result[f"{name}_block_xy_m"], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(np.abs(xy) + 0.04 > [0.325, 0.30]):
            raise ValueError("blocks must start on the tabletop with an edge margin")
        if any(np.linalg.norm(xy - other) < MIN_BLOCK_SPACING_M for other in points):
            raise ValueError("blocks must start clear of each other")
        points.append(xy)
        yaw = float(result[f"{name}_block_yaw_rad"])
        if not np.isfinite(yaw) or abs(yaw) > MAX_START_YAW_RAD + 1e-9:
            raise ValueError("block yaw must lie within 45 degrees of the table axes")
        result[f"{name}_block_yaw_rad"] = yaw
    result["t0_s"] = float(result["t0_s"])
    return result


def sample_state(rng, *, state_id=None, split="train"):
    """Preserve the former stack generator's separated placements and random draws."""
    state = default_state()
    if state_id is not None:
        state["state_id"] = state_id
    state["split"] = split
    blue = rng.uniform(BLUE_BLOCK_SPAWN_LOW_M, BLUE_BLOCK_SPAWN_HIGH_M)
    state["blue_block_xy_m"] = blue.tolist()
    positions = [blue]
    for name in BLOCK_NAMES[1:]:
        for _ in range(1000):
            xy = rng.uniform(BLOCK_SPAWN_LOW_M, BLOCK_SPAWN_HIGH_M)
            if all(np.linalg.norm(xy - previous) >= MIN_BLOCK_SPACING_M for previous in positions):
                positions.append(xy)
                state[f"{name}_block_xy_m"] = xy.tolist()
                break
        else:
            raise ValueError("could not sample separated block positions")
    for name in BLOCK_NAMES:
        state[f"{name}_block_yaw_rad"] = float(rng.uniform(-MAX_START_YAW_RAD, MAX_START_YAW_RAD))
    state["excitation_seed"] = int(rng.integers(2**32))
    state["imu_seed"] = int(rng.integers(2**32))
    state["t0_s"] = float(rng.uniform(0, 1))
    return validate_state(state)


def load_states(payload):
    """Load one geometry variant per explicit state file."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported stack_blocks state schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("stack states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate stack state_id")
    if len({state["joint"] for state in states}) != 1:
        raise ValueError("one state file must contain one joint specification")
    authority = {"kind": STATE_SCHEMA, "scoreable": False}
    return {"states": states, "authority": authority}


def _yaw_quat(yaw):
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


class StackBlocks(ShakeBenchEnv):
    """Stack the green block on the free blue block, then the yellow block on the green block."""

    _refresh_robot_state_on_reset = False

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        pads = self.robots[0].gripper["right"].important_geoms
        fingers = {model.geom(n).id for n in pads["left_fingerpad"] + pads["right_fingerpad"]}
        objects = set().union(*self.block_geom_ids.values())
        supports = objects | {self.table_geom_id}
        spec = self._runtime_spec_for(
            self.block_body_ids["blue"],
            objects,
            geoms=(self.table_geom_id,),
            period_steps=round(METRIC_PERIOD_S / model.opt.timestep),
            contact_rules=(
                ContactCalibration(tuple(objects), tuple(supports), support),
                ContactCalibration(tuple(objects), tuple(fingers), finger),
            ),
            geom_solref=((tuple(supports), support),),
        )
        return replace(spec, normal_force_chain=self._force_chain, normal_force_up_body=self.table_body_id)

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
        self.joint = self.task_state["joint"]
        self._reset_task_metrics()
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

    def _install_task_hooks(self):
        self.request_post_integration_refresh(stride=1)
        self.add_post_physics_step_hook(self._record_post_physics_metrics)
        self.add_post_physics_step_hook(self._update_imu_provider)

    def _build_task_scene(self):
        self.blocks = make_stack_blocks(self.arena, joint=self.joint)
        return list(self.blocks.values())

    def _configure_task_model(self):
        robot = self.robots[0]
        pads = robot.gripper["right"].important_geoms
        finger_names = pads["left_fingerpad"] + pads["right_fingerpad"]
        table_mu = float(self.physics_profile.contact["sliding_mu"]["table_object"])
        finger_mu = float(self.physics_profile.contact["sliding_mu"]["finger_object"])
        partners = [("table_collision", table_mu, False)] + [(finger, finger_mu, True) for finger in finger_names]
        for block in self.blocks.values():
            for geom in block.contact_geoms:
                for partner, mu, finger in partners:
                    attributes = self.physics_profile.pair_attributes(mu, finger_contact=finger)
                    ET.SubElement(self.model.contact, "pair", geom1=geom, geom2=partner, **attributes)
        names = list(self.blocks)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                for a in self.blocks[first].contact_geoms:
                    for b in self.blocks[second].contact_geoms:
                        attributes = self.physics_profile.pair_attributes(WOOD_WOOD_MU)
                        ET.SubElement(self.model.contact, "pair", geom1=a, geom2=b, **attributes)

    def _setup_task_references(self):
        model = self.sim.model
        self.block_body_ids = {name: model.body_name2id(block.root_body) for name, block in self.blocks.items()}
        self.block_geom_ids = {
            name: {model.geom_name2id(geom) for geom in block.contact_geoms} for name, block in self.blocks.items()
        }
        self.table_geom_id = model.geom_name2id("table_collision")
        blocks = tuple(tuple(sorted(self.block_geom_ids[n])) for n in self.task_state["order"])
        self._force_chain = ((self.table_geom_id,), *blocks)
        self._force_pairs = {}
        for pair, (lower, upper) in enumerate(zip(self._force_chain, self._force_chain[1:])):
            for a in lower:
                for b in upper:
                    self._force_pairs[a, b] = (pair, 1)
                    self._force_pairs[b, a] = (pair, -1)
        self.table_body_id = int(model._model.geom_bodyid[self.table_geom_id])
        self.robot_geom_ids = {
            model.geom_name2id(name) for name in model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_task_state(self):
        if not self.deterministic_reset:
            for name, block in self.blocks.items():
                xy = self.task_state[f"{name}_block_xy_m"]
                self.sim.data.set_joint_qpos(
                    block.joints[0],
                    [
                        *(self.arena.table_top_abs + [*xy, BLOCK_HALF_M + 0.001]),
                        *_yaw_quat(self.task_state[f"{name}_block_yaw_rad"]),
                    ],
                )
            self._settle()

    def _reset_task_metrics(self):
        self._force_sum = np.zeros(len(self.task_state["order"]))
        self._force_ticks = 0
        self._last_diagnostic_time = -np.inf
        self._seat_gaps = {name: deque() for name in BLOCK_NAMES[1:]}
        self._success, self._stage, self._candidate_since, self._conditions = False, 0, None, {}
        self._history = {name: deque() for name in BLOCK_NAMES}
        self._last_metric_time = -np.inf
        self._task_rule_violation = False
        self._diagnostics = self._new_diagnostics()
        self._wrong_contact_active = set()
        self._previous_base_xy = None
        self._grasp_time = {name: None for name in BLOCK_NAMES[1:]}
        self._seat_relative_xy = {name: None for name in BLOCK_NAMES[1:]}
        self._previous_placed_xy = {name: None for name in BLOCK_NAMES[1:]}
        self._was_seated = {name: False for name in BLOCK_NAMES[1:]}
        self._ever_seated = {name: False for name in BLOCK_NAMES[1:]}

    def _settle(self):
        """Settle the cubes with the robot fixed, before the clock starts."""
        model, data = self.sim.model._model, self.sim.data._data
        robot = self.robots[0]
        qpos_ids = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
        qvel_ids = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
        fixed_pose = data.qpos[qpos_ids].copy()
        stride = max(1, round(0.1 / model.opt.timestep))
        previous_pose = data.qpos.copy()
        mean_velocity = np.zeros(model.nv)
        quiet = 0
        velocity_limits = np.full(model.nv, 0.001)
        for block in self.blocks.values():
            adr = model.jnt_dofadr[self.sim.model.joint_name2id(block.joints[0])]
            velocity_limits[adr + 3 : adr + 6] = 0.001 / BLOCK_HALF_M
        for step in range(round(5.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[qpos_ids], data.qvel[qvel_ids] = fixed_pose, 0
            if (step + 1) % stride:
                continue
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError("non-finite stack reset")
            mujoco.mj_differentiatePos(model, mean_velocity, stride * model.opt.timestep, previous_pose, data.qpos)
            previous_pose[:] = data.qpos
            quiet = quiet + stride if np.all(np.abs(mean_velocity) < velocity_limits) else 0
            if quiet * model.opt.timestep >= 0.2:
                break
        else:
            raise RuntimeError("stack reset did not settle within 5 simulation seconds")
        data.qvel[:], data.qacc_warmstart[:], data.time = 0, 0, 0

    def _support_ids(self, index):
        """Body, geoms and half height of the support of the block at ``index`` in the order (index >= 1)."""
        below = self.task_state["order"][index - 1]
        return self.block_body_ids[below], self.block_geom_ids[below], BLOCK_HALF_M

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        data, model = self.sim.data._data, self.sim.model._model
        period = self.runtime_spec.sampling.period_steps
        tick = round(sample_time_s / model.opt.timestep)
        if (tick - 1) % period == 0:
            self._force_sum.fill(0.0)
            self._force_ticks = 0
        up = data.xmat[self.table_body_id].reshape(3, 3)[:, 2]
        wrench = np.empty(6)
        for i, c in enumerate(data.contact[: data.ncon]):
            pair = self._force_pairs.get((c.geom1, c.geom2))
            if pair is not None:
                index, sign = pair
                mujoco.mj_contactForce(model, data, i, wrench)
                self._force_sum[index] += max(0.0, wrench[0]) * max(0.0, sign * (c.frame[:3] @ up))
        self._force_ticks += 1
        if tick % period and not policy_step:
            return
        sample = self.capture_physics_sample(sample_time_s)
        if tick % period == 0 and self._force_ticks == period:
            # Equal-duration physics steps: impulse / elapsed time equals the arithmetic mean.
            sample = replace(sample, mean_support_forces=self._force_sum / period)
        self.consume_physics_sample(sample, policy_step=policy_step)

    def _score_sample(self, sample, policy_step=False):
        time_s = sample.time
        order = self.task_state["order"]
        # Detect falls and placement events even on the first substep of an action.
        if time_s > self._last_diagnostic_time and (
            policy_step or time_s - self._last_diagnostic_time >= METRIC_PERIOD_S - 1e-9
        ):
            self._last_diagnostic_time = time_s
            self._sample_diagnostics(time_s, sample=sample)
        if sample.mean_support_forces is None or time_s <= self._last_metric_time:
            return
        if time_s - self._last_metric_time > METRIC_PERIOD_S + 1e-9:
            self._candidate_since = None
            for history in self._history.values():
                history.clear()
        self._last_metric_time = time_s
        self._conditions = {order[0]: self._base_conditions(order[0], sample)}
        for i, name in enumerate(order[1:], 1):
            self._conditions[name] = self._block_conditions(i, name, time_s, sample)
        self._stage, self._candidate_since = self._advance_stage(
            self._conditions, self._stage, self._candidate_since, time_s
        )
        self._success = self._stage == len(order) - 1

    def _advance_stage(self, conditions, stage, since, time_s):
        order = self.task_state["order"]
        if stage == len(order) - 1:
            return stage, since
        if not all(all(conditions[name].values()) for name in order[: stage + 2]):
            return stage, None
        if since is None:
            since = time_s
        if time_s - since >= HOLD_DURATION_S - 1e-12:
            return stage + 1, None
        return stage, since

    def _contacts(self, name, support_geoms, support_up_world=None, sample=None):
        """Normal force from ``support_geoms`` on a block, and whether no robot geom is within 1 mm."""
        sample = self.capture_physics_sample() if sample is None else sample
        model, data = sample.model, sample
        support_force, released = 0.0, True
        force = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.geom1 in self.block_geom_ids[name]:
                other = contact.geom2
            elif contact.geom2 in self.block_geom_ids[name]:
                other = contact.geom1
            else:
                continue
            if other in self.robot_geom_ids and contact.dist <= 0.001:
                released = False
            if other in support_geoms:
                contact_force(model, data, i, force)
                normal_component = 1.0
                if support_up_world is not None:
                    sign = -1.0 if contact.geom1 in self.block_geom_ids[name] else 1.0
                    normal_component = max(0.0, float(sign * np.dot(contact.frame[:3], support_up_world)))
                support_force += max(0.0, force[0]) * normal_component
        return support_force, released

    def _plain_base_near_table(self, name, sample=None):
        """Allow microscopic floor separation while the cube remains fully over the tabletop."""
        sample = self.capture_physics_sample() if sample is None else sample
        model, data = sample.model, sample
        table = self.table_geom_id
        table_rot = data.geom_xmat[table].reshape(3, 3)
        relative = table_rot.T @ (data.xpos[self.block_body_ids[name]] - data.geom_xpos[table])
        rotation = table_rot.T @ data.xmat[self.block_body_ids[name]].reshape(3, 3)
        extent = BLOCK_HALF_M * np.sum(np.abs(rotation), axis=1)
        gap = relative[2] - extent[2] - model.geom_size[table, 2]
        inside = np.all(np.abs(relative[:2]) + extent[:2] <= model.geom_size[table, :2] + 1e-12)
        return bool(inside and abs(gap) <= PLAIN_TABLE_SEPARATION_TOLERANCE_M + 1e-12)

    def _base_conditions(self, name, sample):
        data = sample
        table_rot = data.xmat[self.table_body_id].reshape(3, 3)
        rotation = table_rot.T @ data.xmat[self.block_body_ids[name]].reshape(3, 3)
        tilt = float(np.arccos(np.clip(np.max(np.abs(rotation[2, :])), -1.0, 1.0)))
        _, released = self._contacts(name, {self.table_geom_id}, table_rot[:, 2], sample=sample)
        on_table = sample.mean_support_forces[0] > 0.01 or self._plain_base_near_table(name, sample)
        return {"on_table": bool(on_table), "upright": bool(tilt <= TILT_MAX_RAD), "released": released}

    def _block_conditions(self, index, name, sample_time_s, sample):
        data = sample
        body = self.block_body_ids[name]
        support_body, support_geoms, support_half = self._support_ids(index)
        support_rot = data.xmat[support_body].reshape(3, 3)
        relative = support_rot.T @ (data.xpos[body] - data.xpos[support_body])
        rotation = support_rot.T @ data.xmat[body].reshape(3, 3)
        # A cube counts as upright when any face points up.
        history = self._history[name]
        history.append((sample_time_s, relative.copy(), rotation.copy()))
        while history and sample_time_s - history[0][0] > DRIFT_WINDOW_S + 1e-9:
            history.popleft()
        covered = sample_time_s - history[0][0] >= DRIFT_WINDOW_S - 0.02
        drift = max(np.linalg.norm(relative - p) for _, p, _ in history)
        turn = max(np.arccos(np.clip((np.trace(r.T @ rotation) - 1) / 2, -1.0, 1.0)) for _, _, r in history)
        recent = [(p, r) for t, p, r in history if sample_time_s - t <= 0.1 + 1e-9]
        heights = [abs(p[2] - (support_half + BLOCK_HALF_M)) for p, _ in recent]
        tilts = [np.arccos(np.clip(np.max(np.abs(r[2, :])), -1.0, 1.0)) for _, r in recent]
        table_up = data.xmat[self.table_body_id].reshape(3, 3)[:, 2]
        _, released = self._contacts(name, support_geoms, table_up, sample=sample)
        support_force = sample.mean_support_forces[index]
        seated = float(np.median(heights)) <= 0.003
        overlap = plain_footprints_overlap(relative, rotation)
        upright = float(np.median(tilts)) <= TILT_MAX_RAD
        return {
            "on_support": bool(support_force > 0.01 and seated and overlap and released),
            "supported": bool(support_force > 0.01),
            "aligned": True,
            "seated": bool(seated),
            "upright": bool(upright),
            "released": released,
            "stable": bool(covered and drift <= DRIFT_POSITION_M and turn <= DRIFT_ANGLE_RAD),
        }

    def _new_diagnostics(self):
        """Create bounded per-episode placement diagnostics."""
        placed = BLOCK_NAMES[1:]
        return {
            "first_contact_offset_m": {name: None for name in placed},
            "first_contact_deck_phase": {name: None for name in placed},
            "time_to_seat_s": {name: None for name in placed},
            "seat_time_s": {name: None for name in placed},
            "seated_relative_yaw_deg": {name: None for name in placed},
            "max_joint_force_n": {name: 0.0 for name in placed},
            "post_seat_rattle_m": {name: 0.0 for name in placed},
            "drift_since_placement_m": {name: 0.0 for name in placed},
            "bottom_block_drift_m": {"cumulative_m": 0.0, "max_tilt_deg": 0.0},
            "wrong_order_events": {"count": 0, "events": [], "blocked_by_taper": 0},
            "physics_fault": None,
            "realized_peak_normal_accel_g": 0.0,
        }

    def _sample_diagnostics(self, sample_time_s, sample=None):
        """Update diagnostic latches from the same 100 Hz contact sample as stage logic."""
        sample = self.capture_physics_sample() if sample is None else sample
        model, data = sample.model, sample
        diagnostics = self._diagnostics
        geoms = {geom: name for name, ids in self.block_geom_ids.items() for geom in ids}
        forces = {name: {} for name in BLOCK_NAMES}
        robot_touch = set()
        joint_forces = {name: 0.0 for name in BLOCK_NAMES}
        force = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            if contact.dist < -0.003 and diagnostics["physics_fault"] is None:
                diagnostics["physics_fault"] = float(sample_time_s)
            for geom, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                name = geoms.get(geom)
                if name is None:
                    continue
                if other in self.robot_geom_ids and contact.dist <= 0.001:
                    robot_touch.add(name)
                support = geoms.get(other)
                if other == self.table_geom_id:
                    support = "table"
                if support is None or support == name:
                    continue
                if (
                    support != "table"
                    and data.xpos[self.block_body_ids[support], 2] >= data.xpos[self.block_body_ids[name], 2]
                ):
                    continue
                contact_force(model, data, i, force)
                forces[name][support] = forces[name].get(support, 0.0) + max(0.0, float(force[0]))
        for name in BLOCK_NAMES:
            body = self.block_body_ids[name]
            adr = model.jnt_dofadr[model.body_jntadr[body]]
            if (
                name not in robot_touch
                and np.linalg.norm(data.qvel[adr : adr + 3]) > 0.5
                and diagnostics["physics_fault"] is None
            ):
                diagnostics["physics_fault"] = float(sample_time_s)
            table_top = data.geom_xpos[self.table_geom_id, 2] + model.geom_size[self.table_geom_id, 2]
            if data.xpos[body, 2] < table_top - 0.05:
                self._task_rule_violation = True
        base = self.task_state["order"][0]
        base_body = self.block_body_ids[base]
        base_xy = data.xpos[base_body, :2].copy()
        if self._previous_base_xy is not None:
            diagnostics["bottom_block_drift_m"]["cumulative_m"] += float(
                np.linalg.norm(base_xy - self._previous_base_xy)
            )
        self._previous_base_xy = base_xy
        base_rotation = data.xmat[self.table_body_id].reshape(3, 3).T @ data.xmat[base_body].reshape(3, 3)
        base_tilt = np.degrees(np.arccos(np.clip(np.max(np.abs(base_rotation[2, :])), -1.0, 1.0)))
        diagnostics["bottom_block_drift_m"]["max_tilt_deg"] = max(
            diagnostics["bottom_block_drift_m"]["max_tilt_deg"], float(base_tilt)
        )
        active_wrong = set()
        base_support = max(forces[base], key=forces[base].get) if forces[base] else None
        if base_support not in {None, "table"}:
            active_wrong.add((base, base_support))
        for index, name in enumerate(self.task_state["order"][1:], start=1):
            expected = self.task_state["order"][index - 1]
            actual = max(forces[name], key=forces[name].get) if forces[name] else None
            if actual not in {None, "table", expected}:
                active_wrong.add((name, actual))
            body, support_body = self.block_body_ids[name], self.block_body_ids[expected]
            support_rotation = data.xmat[support_body].reshape(3, 3)
            relative = support_rotation.T @ (data.xpos[body] - data.xpos[support_body])
            offset = float(np.linalg.norm(relative[:2]))
            if name in robot_touch and self._grasp_time[name] is None:
                self._grasp_time[name] = float(sample_time_s)
            first = diagnostics["first_contact_offset_m"][name]
            if first is None and forces[name].get(expected, 0) > 0.01:
                diagnostics["first_contact_offset_m"][name] = offset
                motion = self.deck_driver.trajectory.evaluate(sample_time_s)
                diagnostics["first_contact_deck_phase"][name] = {
                    "displacement_m": np.asarray(motion.q[:3], float).tolist(),
                    "acceleration_m_s2": np.asarray(motion.qdd[:3], float).tolist(),
                }
            gaps = self._seat_gaps[name]
            gaps.append((sample_time_s, abs(relative[2] - 2 * BLOCK_HALF_M)))
            while sample_time_s - gaps[0][0] > 0.1 + 1e-9:
                gaps.popleft()
            seated = forces[name].get(expected, 0) > 0.01 and float(np.median([gap for _, gap in gaps])) <= 0.003
            if seated:
                if not self._was_seated[name]:
                    diagnostics["seat_time_s"][name] = float(sample_time_s)
                    diagnostics["time_to_seat_s"][name] = (
                        None if self._grasp_time[name] is None else float(sample_time_s - self._grasp_time[name])
                    )
                    self._seat_relative_xy[name] = relative[:2].copy()
                self._ever_seated[name] = True
                rotation = support_rotation.T @ data.xmat[body].reshape(3, 3)
                diagnostics["seated_relative_yaw_deg"][name] = float(
                    np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
                )
            self._was_seated[name] = bool(seated)
            if self._seat_relative_xy[name] is not None:
                previous = self._previous_placed_xy[name]
                if previous is not None:
                    diagnostics["drift_since_placement_m"][name] += float(np.linalg.norm(relative[:2] - previous))
                self._previous_placed_xy[name] = relative[:2].copy()
            diagnostics["max_joint_force_n"][name] = max(diagnostics["max_joint_force_n"][name], joint_forces[name])
        for name, support in active_wrong - self._wrong_contact_active:
            events = diagnostics["wrong_order_events"]
            events["count"] += 1
            events["events"].append({"time_s": float(sample_time_s), "block": name, "support": support})
        self._wrong_contact_active = active_wrong
        motion = self.deck_driver.trajectory.evaluate(sample_time_s)
        point = np.asarray(self.deck_driver.trajectory.config.workpiece_point_offset_m, float)
        normal_accel = motion.qdd[2] + np.cross(motion.qdd[3:], point)[2]
        diagnostics["realized_peak_normal_accel_g"] = max(
            diagnostics["realized_peak_normal_accel_g"], float(abs(normal_accel) / 9.81)
        )

    def _failure_category(self):
        """Return the highest-priority terminal failure seen so far."""
        if self._diagnostics["physics_fault"] is not None:
            return "physics_fault"
        if self._success:
            return None
        if self._task_rule_violation:
            return "fell_off_table"
        if self._conditions.get("blue", {}).get("upright") is False:
            return "base_toppled"
        if self._diagnostics["wrong_order_events"]["count"]:
            return "wrong_order"
        if any(self._ever_seated.values()):
            for name in BLOCK_NAMES[1:]:
                conditions = self._conditions.get(name)
                if self._ever_seated[name] and conditions and not conditions["supported"]:
                    return "toppled" if not conditions["upright"] else "slid_off"
        return "incomplete"

    def _get_task_observations(self):
        obs = {}
        for prefix, body in [(f"{name}_block", block.root_body) for name, block in self.blocks.items()]:
            pose = pose_twist_in_frame(self.sim, body, self.robot_base_body_name)
            obs[f"{prefix}_pos_robot_base"] = pose.position_m
            obs[f"{prefix}_quat_wxyz_robot_base"] = pose.quaternion_wxyz
        return obs

    def _task_observation_contract(self):
        contract = {}
        for name in BLOCK_NAMES:
            for suffix, shape, units in (("pos", (3,), "m"), ("quat_wxyz", (4,), "unit quaternion wxyz")):
                contract[f"{name}_block_{suffix}_robot_base"] = {
                    "shape": shape,
                    "dtype": "float64",
                    "units": units,
                    "frame": "robot_base",
                }
        return contract

    def get_policy_task_context(self):
        return {
            "task_type": "stack_blocks",
            "version": 1,
            "scoreable": self.physics_profile.scoreable and self.joint in parts.ACTIVE_JOINTS,
            "order": list(self.task_state["order"]),
            "block_half_m": BLOCK_HALF_M,
            "joint": self.joint,
            "joint_geometry_version": parts.JOINT_GEOMETRY_VERSION,
            "joint_geometry": parts.joint_geometry(self.joint),
            "hold_duration_s": HOLD_DURATION_S,
            "align_tolerance_m": None,
            "success_rule": PLAIN_SUCCESS_RULE,
            "table_separation_tolerance_m": PLAIN_TABLE_SEPARATION_TOLERANCE_M,
            "plain_requires_centre_alignment": False,
            "geometry_profile": self.geometry_profile["profile_id"],
        }

    def _get_task_metrics(self):
        return {
            "success": {
                "rule": PLAIN_SUCCESS_RULE,
                "passed": bool(self._success),
                "stage": self._stage,
                "subconditions": deepcopy(self._conditions),
                "diagnostics": deepcopy(self._diagnostics),
            },
            "task_rule_violation": bool(self._task_rule_violation),
            "failure_category": self._failure_category(),
        }


register_task(
    "stack_blocks",
    TaskDefinition(
        env_factory=StackBlocks,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": f"stack_blocks.{state['joint']}",
            "instruction": "Stack the green block on the blue block, then the yellow block on the green block.",
        },
        fingerprint=lambda state: {
            **{key: value for key, value in state.items() if key not in {"state_id", "split"}},
            "joint_geometry_version": parts.JOINT_GEOMETRY_VERSION,
        },
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
