"""PickPlace CPU and MJWarp policies with contact-gated object predictions and basket arrival planning.

The learner observation and task scorer are unchanged. Only precontact goals
can use the shadow simulation; held-object control uses live state exclusively.
"""

from __future__ import annotations

import copy
import hashlib
import pickle
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.oracles.future.arrival import ArrivalPath, Segment, segment_duration
from shakebench.oracles.future.base import ContactPlan, MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import CONTACT_TOLERANCE_M, PassiveBinding, PassiveForecast
from shakebench.oracles.future.passive import PassiveWorld as PassivePickPlaceWorld
from shakebench.oracles.future.passive import body_descends_from
from shakebench.oracles.future.passive import body_descends_from as _descends
from shakebench.oracles.future.passive import body_origin_twist, integration_state
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    REPLAY_TIME_TOLERANCE_S,
    common_replay_prefix,
    pose_replay_error,
)
from shakebench.oracles.ordinary.kinematics import BRANCH_JUMP_RAD, IK_MARGIN_MIN_RAD, _ArmKinematics
from shakebench.oracles.ordinary.pick_place_oracle import (
    FINGER_RESPONSE_S,
    FULL_PREOPENING_M,
    PLACE_POSITION_TOLERANCE_M,
    PickPlaceOracle,
)
from shakebench.utils.evaluation.metrics import DEFAULT_SUCCESS_THRESHOLDS

PRECONTACT_PHASES = frozenset({"approach", "descend", "insert"})
RELEASE_PHASES = frozenset({"release", "withdraw", "verify", "done", "recover"})


# Oracle parameters (SI units unless the name specifies otherwise).
DEFAULT_FORECAST_HORIZON_S = 0.5
MAX_FORECAST_HORIZON_S = 2.0
APPROACH_SPEED_MPS = 0.15
MAX_APPROACH_SPEED_MPS = 0.5
RELEASE_DISTANCE_QUERY_M = 0.002
RELEASE_CLEAR_DURATION_S = 0.005
APPROACH_CLEARANCE_M = 0.12
TIME_EPS_S = 1e-12
TIME_REWIND_EPS_S = 1e-9
COMMAND_LIMIT_M = 0.05
ROTATION_LIMIT = 0.5
CARRY_CLEARANCE_M = 0.04
PLACE_CLEARANCE_M = 0.001
ARRIVAL_HORIZON_S = 12.0
NORM_EPS = 1e-9
GEOMETRY_EPS = 1e-8
RETRY_APPROACH_SPEED_MPS = 0.23
RETRY_HOVER_M = (0.075, 0.085, 0.065)
REPOSITION_DRIFT_M = 0.035


def _external(env):
    robot = env.robots[0]
    metrics = {k: v for k, v in vars(env.metrics).items() if k not in {"deck_driver", "latest"}}
    metrics["latest"] = None if env.metrics.latest is None else env.metrics.latest.to_dict()
    success = {k: v for k, v in vars(env.success_evaluator).items() if k != "_last_evaluation"}
    last = env.success_evaluator._last_evaluation
    success["_last_evaluation"] = None if last is None else last.to_dict()
    return {
        "controller": {k: v for k, v in vars(robot.part_controllers["right"]).items() if k != "sim"},
        "gripper": robot.gripper["right"].current_action,
        "imu": env.table_imu_provider,
        "metrics": metrics,
        "success": success,
        "rng": env.rng,
        "clock": (env.timestep, env.cur_time, env._physics_step_index),
    }


def source_fingerprint(env):
    """Audit that forecasting did not change physical, controller or sensor state."""
    model, data = env.sim.model._model, env.sim.data._data
    digest = hashlib.sha256(integration_state(model, data).tobytes())
    digest.update(pickle.dumps(_external(env), protocol=5))
    for name in ("qpos_spring", "geom_matid", "body_mass", "body_inertia", "pair_solref", "pair_friction"):
        digest.update(np.asarray(getattr(model, name)).tobytes())
    return digest.hexdigest()


class PickPlaceBinding(PassiveBinding):
    """Resolve compiled bodies and all robot/dynamic-support influence contacts."""

    def __init__(self, env):
        from shakebench.environments.pick_place import PickPlace

        if type(env) is not PickPlace:
            raise ValueError("CPU future oracle supports PickPlace only")
        model = env.sim.model._model
        arm = env.robots[0].part_controllers["right"]
        if model.nplugin or not env.lite_physics or env._post_integration_refresh_stride != 1:
            raise ValueError("future oracle requires plugin-free native Euler split stepping and per-substep refresh")
        if int(model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_EULER):
            raise ValueError("future oracle requires Euler integration")
        if arm.name != "OSC_POSE" or arm.impedance_mode != "fixed" or arm.interpolator_pos or arm.interpolator_ori:
            raise ValueError("future oracle requires fixed OSC_POSE without interpolation")
        for callback in (mujoco.get_mjcb_control(), mujoco.get_mjcb_passive()):
            if callback is not None:
                raise ValueError("unregistered global physics callback")
        body = env.robot_base_body_id
        while body:
            if model.body_dofnum[body]:
                raise ValueError("robot base must be world-fixed, without a dynamic support force path")
            body = int(model.body_parentid[body])
        super().__init__(env)
        self.passive_dofs = ~self.robot_bodies[model.dof_bodyid]
        self.object_id = env.object_body_id
        self.table_id = env.worktable_body_id
        self.deck_id = model.body(env.deck_driver.config.deck_body_name).id
        self.body_ids = np.array([self.object_id, self.table_id, self.deck_id])
        self.control_site_id = model.site(arm.ref_name).id
        allowed = {
            "pre_physics_step",
            "post_integration_refresh",
            "post_physics_step",
            "_record_post_physics_metrics",
            "_update_phase05_provider",
            "_record_phase05_privileged",
        }
        for name in ("_pre_physics_step_hooks", "_post_integration_refresh_hooks", "_post_physics_step_hooks"):
            for hook in getattr(env, name):
                if getattr(hook, "__name__", "") not in allowed:
                    raise ValueError(f"unregistered physics hook: {hook}")


@dataclass
class PickPlaceSnapshot:
    """Complete physical copy plus detached Python state for replay audits."""

    model: object
    data: object
    arm: object
    program: object
    driver_config: object
    role_handles: dict
    external: dict
    source_hash: str
    tick: int
    components: tuple
    component_state: tuple

    @classmethod
    def capture(cls, env):
        if env._physics_step_index % env._control_steps:
            raise ValueError("capture is supported only at complete control boundaries")
        model = copy.copy(env.sim.model._model)
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, env.sim.data._data)
        return cls(
            model,
            data,
            env.robots[0].part_controllers["right"],
            copy.deepcopy(env.deck_driver.trajectory),
            copy.deepcopy(env.deck_driver.config),
            dict(env.deck_driver.role_handles),
            copy.deepcopy(_external(env)),
            source_fingerprint(env),
            env._physics_step_index,
            env.runtime_spec.components,
            env._component_state(),
        )


class PickPlaceForecaster:
    def __init__(self, env, binding, horizon_s=DEFAULT_FORECAST_HORIZON_S):
        if not np.isfinite(horizon_s) or not 1 / env.control_freq <= horizon_s <= MAX_FORECAST_HORIZON_S:
            raise ValueError("horizon must be between one control period and two seconds")
        self.env, self.binding, self.horizon_s = env, binding, float(horizon_s)
        self.calls = 0
        self.permission = lambda: True
        self.arrival_ready = None

    def forecast(self, *, epoch=0):
        if not self.permission():
            raise RuntimeError("prediction forbidden during continuous contact or release")
        if self.binding.contact(self.env.sim.data._data):
            raise RuntimeError("prediction forbidden during robot contact")
        before = source_fingerprint(self.env)
        try:
            snapshot = PickPlaceSnapshot.capture(self.env)
            world = PassivePickPlaceWorld(snapshot, self.binding)
            times, positions, rotations, qpos, qvel = [], [], [], [], []

            def sample():
                d = world.data
                times.append(float(d.time))
                positions.append(d.xpos[self.binding.body_ids].copy())
                rotations.append(d.xmat[self.binding.body_ids].reshape(3, 3, 3).copy())
                qpos.append(d.qpos.copy())
                qvel.append(d.qvel.copy())

            sample()
            reason = "horizon"
            for step in range(round(self.horizon_s / world.model.opt.timestep)):
                if not world.step():
                    reason = "robot_influence"
                    break
                if (step + 1) % self.env._control_steps == 0:
                    sample()
                    if self.arrival_ready is not None and self.arrival_ready(times[-1], positions[-1], rotations[-1]):
                        reason = "first_reachable_arrival"
                        break
            arrays = [np.asarray(x) for x in (times, positions, rotations, qpos, qvel)]
            for array in arrays:
                array.setflags(write=False)
            self.calls += 1
            return PassiveForecast(*arrays, before, epoch, reason)
        finally:
            if source_fingerprint(self.env) != before:
                raise RuntimeError("passive forecasting mutated the source environment")


class _FuturePickPlaceOracle(PickPlaceOracle):
    """Execute a timed or rolling grasp and carry the object using live state."""

    contact_approach = None

    def _approach_grasp(self):
        if self.contact_approach is None:
            return (yield from super()._approach_grasp())
        return (yield from self.contact_approach())

    def _initialize_task(self):
        super()._initialize_task()
        self.future = None
        self.grasp_rotation_table = self._table()[1].T @ (self._object()[1] @ self.grasp_rotation_object)

    def _grasp_target(self, *, insertion=False):
        if self.future is not None and self.phase in PRECONTACT_PHASES:
            position, rotation, table = self.future
            return self._grasp_target_for_pose(position, rotation, table, insertion=insertion)
        return super()._grasp_target(insertion=insertion)

    def _grasp_orientation_for(self, rotation, table_rotation):
        if self.contact_approach is None:
            return super()._grasp_orientation_for(rotation, table_rotation)
        if self.context.object_grasp_yaw_free:
            # Keep the top-down wrist while a symmetric grasp point rolls beneath it.
            return table_rotation @ self.grasp_rotation_table
        if self.env.grasp_region in {"side", "side_double_wall"}:
            # Close across the lying cylinder while keeping the wrist above the rolling can or mug.
            down = -table_rotation[:, 2]
            closing = np.cross(rotation[:, 2], down)
            length = np.linalg.norm(closing)
            if length < NORM_EPS:
                return table_rotation @ self.grasp_rotation_table
            closing /= length
            if self.grasp_rotation_object[2, 1] < 0:
                closing = -closing
            return np.column_stack((closing, np.cross(down, closing), down))
        return super()._grasp_orientation_for(rotation, table_rotation)

    def _basket_waypoint_reached(self, distance):
        reached = super()._basket_waypoint_reached(distance)
        if reached or self.contact_approach is None:
            return reached
        centre, rotation = self._object()
        table = self._table()[1]
        origin = self.env.sim.data.xpos[self.worktable] + table @ self.env.target_frame_local_origin_m
        vertices = (self.points @ rotation.T + (centre - origin)) @ table
        half_widths = np.asarray(self.env.target_inner_xy_m) / 2
        if np.any(np.max(np.abs(vertices[:, :2]), axis=0) >= half_widths - PLACE_POSITION_TOLERANCE_M):
            return False
        bottom = np.min(vertices[:, 2])
        rim = self.env.arena.target_container_spec["wall_height_m"]
        if self.phase == "transport":
            return bottom >= rim
        # Open in the lower half of the crate before the moving floor can break the pinch.
        return 0 <= bottom <= rim / 2


class _TrackingPickPlaceOracle(_FuturePickPlaceOracle):
    """Recover from a failed intercept while keeping post-contact control live."""

    def _initialize_task(self):
        super()._initialize_task()
        self.attempt = 0
        self.repositioned = False

    def _grasp_orientation_for(self, rotation, table_rotation):
        wrist = super()._grasp_orientation_for(rotation, table_rotation)
        if not self.attempt:
            return wrist
        down = -table_rotation[:, 2]
        closing = wrist[:, 0] - np.dot(wrist[:, 0], down) * down
        length = np.linalg.norm(closing)
        closing = closing / length if length > NORM_EPS else table_rotation[:, 0]
        wrist = np.column_stack((closing, np.cross(down, closing), down))
        if self.attempt == 2:
            return wrist @ np.diag([-1.0, -1.0, 1.0])
        if self.attempt == 3 and self.context.object_grasp_yaw_free:
            return np.column_stack((wrist[:, 1], -wrist[:, 0], down))
        return wrist

    def _close_grasp(self):
        if not self.attempt and not self.repositioned:
            return (yield from super()._close_grasp())
        consecutive = 0
        for _ in range(round(0.85 / self.control_dt)):
            point, self.orientation = self._grasp_pose_for(*self._object(), self._table()[1])
            consecutive = consecutive + 1 if self.grasp.is_pinched() else 0
            if consecutive == 2:
                return True
            aligned = np.linalg.norm(self._eef() - point) < 0.024
            yield self._command(point, grip=1.0 if aligned or consecutive else -1.0, limit=0.025)
        return False

    def _run(self):
        for attempt in range(len(RETRY_HOVER_M) + 1):
            self.attempt = attempt
            yield from super()._run()
            if not self.abort_requested or attempt == len(RETRY_HOVER_M):
                return
            centre, _ = self._object()
            top, table = self._table()
            if (centre - top) @ table[:, 2] < -self.context.object_collision_radius_m:
                return
            reason = self.failure_reason
            self.abort_requested = False
            self.failure_reason = None
            self.carry_rotation_table = None
            self.transition("recover", previous_failure=reason, next_attempt=attempt + 1)
            self.orientation = self._eef_rotation()
            success = self.env.get_metrics()["success"]["subconditions"]
            if success["containment"] and success["vertical_entry"]:
                yield from self.motion.open_gripper(0.35, command=self._command)
                if self.env.get_metrics()["success"]["passed"]:
                    self.verified = True
                    self.transition("done")
                    return
            if reason != "no_contact_in_grasp_window":
                self.grip = -1.0
                yield from self._move(self._eef() + 0.085 * table[:, 2], speed=0.18, timeout=32)


class PickPlaceFutureOracle(ShakeBenchFutureOracle):
    """Run the ordinary task plan with passive prediction before physical influence."""

    controller_class = _FuturePickPlaceOracle

    def __init__(self, env, *, horizon_s=None, approach_speed_m_s=APPROACH_SPEED_MPS, strategy="tracking"):
        """Use a moving-frame or fixed timed grasp, or the original rolling target."""
        if strategy not in {"tracking", "fixed", "rolling"}:
            raise ValueError("strategy must be tracking, fixed, or rolling")
        if not np.isfinite(approach_speed_m_s) or not 0 < approach_speed_m_s <= MAX_APPROACH_SPEED_MPS:
            raise ValueError("approach speed must be in (0, 0.5] m/s")
        self.strategy = strategy
        if horizon_s is None:
            horizon_s = DEFAULT_FORECAST_HORIZON_S if strategy == "rolling" else MAX_FORECAST_HORIZON_S
        self.speed = approach_speed_m_s
        self.horizon_s = horizon_s
        self.epoch = -1
        self.contact_events = 0
        self.controller = self.forecaster = None
        super().__init__(env)

    def _reset_task(self):
        self.binding = PickPlaceBinding(self.env)
        if self.controller is None:
            cls = self.controller_class
            if cls is _FuturePickPlaceOracle and self.strategy == "tracking":
                cls = _TrackingPickPlaceOracle
            self.controller = cls(self.env)
            if self.strategy != "rolling":
                self.controller.contact_approach = self._approach_contact
            self.forecaster = self._make_forecaster()
        else:
            self.controller.reset()
            self.forecaster.binding = self.binding
        self.epoch += 1
        self.gate = "free"
        self.cache = None
        self.clear_since = None
        self.last_time = float(self.env.sim.data.time)
        self.last_trace = {}
        self._forecast_info = (0, None, None)
        self.first_contact = None
        self.last_commitment = None
        self._observe_physics(self._on_physics)

    def _make_forecaster(self):
        forecaster = PickPlaceForecaster(self.env, self.binding, self.horizon_s)
        forecaster.permission = lambda: not self._closed and self.gate == "free"
        return forecaster

    @property
    def abort_requested(self):
        return self.controller.abort_requested

    def _task_diagnostics(self):
        return {
            **self.controller._task_diagnostics(),
            "epoch": self.epoch,
            "gate": self.gate,
            "last_trace": self.last_trace,
            "strategy": self.strategy,
            "last_commitment": self.last_commitment,
            "first_contact": self.first_contact,
        }

    def _on_physics(self, time_s, policy_step=False):
        if self.binding.contact(self.env.sim.data._data):
            if self.gate == "free":
                self.contact_events += 1
                if self.first_contact is None:
                    self._record_first_contact(time_s)
                self._clear_contact_plan()
            self.gate = "controlled"
            self.clear_since = None
            self.cache = None
            self.controller.future = None
        elif self.gate != "free":
            if self.controller.phase not in RELEASE_PHASES:
                self.clear_since = None
                return
            self.gate = "release_pending"
            if self.binding.contact(self.env.sim.data._data, tolerance=RELEASE_DISTANCE_QUERY_M):
                self.clear_since = None
                return
            if self.clear_since is None:
                self.clear_since = float(time_s)
            if time_s - self.clear_since >= RELEASE_CLEAR_DURATION_S - TIME_EPS_S:
                self.epoch += 1
                self.gate = "free"
                self.clear_since = None
                self.cache = None

    def forecast(self):
        """Query the passive object trajectory for the current release epoch."""
        self._require_open()
        future = self.forecaster.forecast(epoch=self.epoch)
        self._forecast_info = len(future.times), float(future.times[-1]), future.stop_reason
        return future

    def _matches_passive_frame(self, now, future):
        index = round((now - future.times[0]) * self.env.control_freq)
        if not 0 <= index < len(future.times) or abs(now - future.times[index]) > REPLAY_TIME_TOLERANCE_S:
            return False
        data, bodies = self.env.sim.data, self.binding.body_ids
        distance, angle = pose_replay_error(
            data.xpos[bodies], data.xmat[bodies].reshape(-1, 3, 3), future.positions[index], future.rotations[index]
        )
        return distance <= REPLAY_POSITION_TOLERANCE_M and angle <= REPLAY_ROTATION_TOLERANCE_RAD

    def _contact_candidates(self, future, now):
        """Prefer tracking, then try a qualified intercept on the same passive forecast."""
        if self.strategy == "tracking":
            yield from self._timed_grasps(future, now, fixed=False)
        yield from self._timed_grasps(future, now, fixed=True)

    def _timed_grasps(self, future, now, *, fixed):
        """Rank reachable grasps by clearance while the fingers close."""
        task = self.controller
        start = np.searchsorted(future.times, now - TIME_EPS_S)
        times = future.times[start:]
        if len(times) < 2:
            return
        samples = zip(future.positions[start:], future.rotations[start:])
        poses = (task._grasp_pose_for(x[0], r[0], r[1]) for x, r in samples)
        targets, frames = zip(*poses)
        targets, frames = np.asarray(targets), np.asarray(frames)
        origin, wrist = task._eef(), task._eef_rotation()
        dt = task.control_dt
        jaw = self.env.robots[0].gripper["right"]
        opening = task.state.opening()
        closing_speed = FULL_PREOPENING_M * jaw.speed / (2 * dt)
        width = self.env.task_spec.grasp_plan(self.env.grasp_region)["hold_width_m"]
        delay = FINGER_RESPONSE_S + max(0, opening - width) / closing_speed
        close_steps = max(1, int(np.ceil(delay / dt)))
        settle_steps = max(1, int(np.ceil(FINGER_RESPONSE_S / dt)))
        capture_margin = (min(opening, task.context.object_grasp_preopening_m) - width) / 2
        insert = task.grasp_rotation_object.T @ task.context.object_grasp_insertion_offset_m
        ik = _ArmKinematics(self.env)
        limits = task.state.action_scale.copy()
        limits[3:] *= task.control_profile.rotation_limit
        adapt = getattr(task, "attempt", 0) or getattr(task, "repositioned", False)
        speed = max(self.speed, RETRY_APPROACH_SPEED_MPS) if adapt else self.speed
        fallback = []
        for end in range(close_steps, len(times)):
            duration = times[end] - times[0]
            first = end if fixed else 0
            offset = frames[first].T @ (origin - targets[first])
            # For a side insertion, descend outside the object before moving in along the handle.
            insert_length = np.linalg.norm(insert)
            descent_length = np.linalg.norm(offset - insert)
            if descent_length + insert_length > speed * duration:
                continue
            first_fraction = descent_length / max(descent_length + insert_length, NORM_EPS)
            split = min(end, max(1, round(first_fraction * end)))
            descent = Segment(times[0], times[split] - times[0], offset, insert, frames[first].T @ wrist, np.eye(3))
            if split < end:
                insertion = Segment(times[split], times[end] - times[split], insert, np.zeros(3), np.eye(3), np.eye(3))
            elif insert_length > GEOMETRY_EPS:
                continue
            local_positions, positions, rotations = [], [], []
            for i in range(end + 1):
                ref = descent if i <= split else insertion
                local, local_r, *_ = ref.sample(times[i])
                j = end if fixed else i
                local_positions.append(local)
                positions.append(targets[j] + frames[j] @ local)
                rotations.append(frames[j] @ local_r)
            sample_times = times[: end + 1]
            periods = np.diff(sample_times)[:, None]
            if np.max(np.linalg.norm(np.diff(local_positions, axis=0) / periods, axis=1)) > speed:
                continue
            # Approach speed is relative to the grasp. The OSC budget limits motion in the world frame.
            plan = ContactPlan(sample_times, positions, rotations, times[end - close_steps], future.source_hash)
            lead, _ = self._osc_feedforward(plan.twists, plan.accelerations)
            if np.any(np.abs(lead) > limits):
                continue
            if not self._clear_grasp_path(plan, future, start, ik, closing_speed):
                continue
            # Passive drift estimates handoff margin. Contact itself changes the object's motion.
            margin = -np.inf
            if end + settle_steps < len(times):
                # The first pad can touch before nominal arrival, while the jaws are already closing.
                drift = (targets[end - close_steps : end + settle_steps + 1] - targets[end]) @ frames[end]
                margin = min(
                    capture_margin - np.max(np.linalg.norm(drift[:, :2], axis=1)),
                    task.context.object_grasp_vertical_tolerance_m - np.max(np.abs(drift[:, 2])),
                )
            if margin >= 0:
                yield plan
            else:
                fallback.append((margin, plan))
        for _, plan in sorted(fallback, key=lambda item: item[0], reverse=True):
            yield plan

    def _clear_grasp_path(self, plan, future, start, ik, closing_speed):
        """Check nominal timed geometry on scratch data and continuation IK through placement."""
        task = self.controller
        q = ik.rest
        opening = task.state.opening()
        retry = getattr(task, "attempt", 0)
        contact_time = plan.contact_time_s - task.control_dt
        if retry:
            contact_time = max(plan.close_at_s, plan.contact_time_s - 2 * task.control_dt)
        for i, (position, rotation) in enumerate(zip(plan.positions, plan.rotations)):
            data = ik.data
            data.qpos[:] = future.qpos[start + i]
            width = max(0, opening - closing_speed * max(0, plan.times[i] - plan.close_at_s - FINGER_RESPONSE_S))
            data.qpos[self.binding.finger_qpos] = [width / 2, -width / 2]
            previous = q
            q, ok = ik.solve(position, rotation, start=previous)
            if not ok or np.max(np.abs(q - previous)) > BRANCH_JUMP_RAD:
                return False
            if np.min(np.minimum(q - ik.lower, ik.upper - q)) < IK_MARGIN_MIN_RAD:
                return False
            mujoco.mj_fwdPosition(ik.model, data)
            pairs = self._influence_pairs(data)
            if pairs and (
                plan.times[i] + TIME_EPS_S < contact_time
                or any(a not in task.pads or b not in task.object_geoms for a, b in pairs)
            ):
                return False
        if not pairs:
            return False
        end = start + len(plan.times) - 1
        table = future.rotations[end, 1]
        top = future.positions[end, 1]
        lift = (self.env.arena.target_container_spec["wall_height_m"] + CARRY_CLEARANCE_M) * table[:, 2]
        # Preserve the planned grasp offset when screening the basket and its approach.
        object_at_contact = future.positions[end, 0]
        bottom = np.min((task.points @ future.rotations[end, 0].T) @ table[:, 2])
        drop = top + table @ self.env.target_frame_local_origin_m + position - object_at_contact - bottom * table[:, 2]
        poses = [(position + lift, rotation), (drop + lift, rotation), (drop, rotation)]
        margin, *_ = ik.track(poses, q=q, start=(position, rotation))
        return margin >= IK_MARGIN_MIN_RAD

    def _influence_pairs(self, data):
        pairs = set()
        for contact in data.contact[: data.ncon]:
            if contact.dist > CONTACT_TOLERANCE_M:
                continue
            a, b = map(int, contact.geom)
            if self.binding.robot_geoms[b]:
                a, b = b, a
            if self.binding.robot_geoms[a] and self.binding.dynamic_geoms[b]:
                pairs.add((a, b))
        return pairs

    def _record_first_contact(self, time_s):
        task, env = self.controller, self.env
        model, data = env.sim.model._model, env.sim.data._data
        target, rotation = task._grasp_pose_for(*task._object(), task._table()[1])
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, task.site, velocity, 0)
        twist = body_origin_twist(model, data, self.binding.object_id)
        relative = velocity[3:] - twist[3:] - np.cross(twist[:3], target - data.xpos[self.binding.object_id])
        plan = self.contact_plan
        pairs = self._influence_pairs(data)
        self.first_contact = dict(
            time_s=float(time_s),
            timing_error_s=None if plan is None else float(time_s - plan.contact_time_s),
            grasp_error_m=float(np.linalg.norm(task._eef() - target)),
            tangential_speed_m_s=float(np.linalg.norm((rotation.T @ relative)[:2])),
            normal_speed_m_s=float(rotation[:, 2] @ relative),
            geom_pairs=sorted(pairs),
            pad_on_object=bool(pairs) and all(a in task.pads and b in task.object_geoms for a, b in pairs),
        )

    def _osc_feedforward(self, twist, acceleration):
        """Compute position and rotation offsets in the controller's input frame."""
        arm = self.controller.controller
        frame = arm.origin_ori if arm.input_ref_frame == "base" else np.eye(3)
        velocity = (twist.reshape(-1, 2, 3) @ frame).reshape(twist.shape)
        rate = (acceleration.reshape(-1, 2, 3) @ frame).reshape(acceleration.shape)
        return (arm.kd * velocity + rate) / arm.kp, frame

    def _grasp_reference_action(self, reference):
        task = self.controller
        point, rotation, twist, acceleration, closing = reference
        lead, frame = self._osc_feedforward(twist, acceleration)
        task.orientation = Rotation.from_rotvec(frame @ lead[3:]).as_matrix() @ rotation
        action = task._command(point + frame @ lead[:3], limit=COMMAND_LIMIT_M)
        if closing:
            action[6] = 1.0
        plan = self.contact_plan
        self.last_commitment = dict(
            contact_time_s=plan.contact_time_s, close_at_s=plan.close_at_s, source_hash=plan.source_hash
        )
        return action

    def _approach_contact(self):
        task = self.controller
        retry = getattr(task, "attempt", 0)
        tracking = isinstance(task, _TrackingPickPlaceOracle)
        if tracking:
            task.repositioned = False
        if retry:
            self.first_contact = None
            self._clear_contact_plan()
        task.transition("approach")
        target = task._grasp_target()
        clearance = RETRY_HOVER_M[retry - 1] if retry else APPROACH_CLEARANCE_M
        hover = target - clearance * task.orientation[:, 2]
        speed = max(self.speed, RETRY_APPROACH_SPEED_MPS) if retry else self.speed
        top, table = task._table()
        start_xy = ((task._object()[0] - top) @ table)[:2]

        def object_moved():
            top, table = task._table()
            xy = ((task._object()[0] - top) @ table)[:2]
            return tracking and np.linalg.norm(xy - start_xy) > REPOSITION_DRIFT_M

        def live_hover():
            return task._grasp_target() - RETRY_HOVER_M[0] * task.orientation[:, 2]

        def free():
            return self.gate == "free"

        reached = yield from task._move(hover, speed=speed, guard=lambda: free() and not object_moved())
        if not reached and free() and object_moved():
            task.repositioned = True
            reached = yield from task._move(live_hover, speed=RETRY_APPROACH_SPEED_MPS, tolerance=0.022, guard=free)
        if not reached:
            task.abort("pregrasp_unreachable")
            return False
        task.transition("descend")
        hold = None
        deadline = task.state.time_s + task.move_timeout_steps * task.control_dt
        lag = task.controller.kd[:3] / task.controller.kp[:3]
        world_speed = np.linalg.norm(task.state.action_scale[:3] / np.maximum(lag, NORM_EPS))
        while self.gate == "free":
            now = task.state.time_s
            if now >= deadline:
                self._clear_contact_plan()
                task.abort("no_contact_in_grasp_window")
                return False
            reference = self._contact_reference(
                now,
                task.control_dt,
                task._eef(),
                world_speed,
                task.context.object_grasp_vertical_tolerance_m,
                self._contact_candidates,
            )
            if reference is None:
                if tracking and not task.repositioned and now + 0.35 < deadline:
                    task.repositioned = True
                    yield from task._move(
                        live_hover, speed=RETRY_APPROACH_SPEED_MPS, tolerance=0.018, timeout=24, guard=free
                    )
                    self._clear_contact_plan()
                    continue
                if hold is None:
                    hold, task.orientation = task._eef(), task._eef_rotation()
                yield task._command(hold, grip=-1.0)
                continue
            hold = None
            action = self._grasp_reference_action(reference)
            del reference
            yield action
        task.orientation = task._eef_rotation()
        if self.first_contact is None or not self.first_contact["pad_on_object"]:
            task.abort("unintended_first_contact")
            return False
        return True

    def _prepare_action(self, observation, *, time_s):
        self.controller.state.prepare(observation, time_s)
        if float(self.env.sim.data.time) < self.last_time - TIME_REWIND_EPS_S:
            self.reset()

    def _compute_action(self, observation, *, time_s):
        now = float(self.env.sim.data.time)
        self._on_physics(now)
        if self._contact_prediction is not None and not self._matches_passive_frame(now, self._contact_prediction):
            self._clear_contact_plan()
        self.controller.future = None
        self.cache = None
        calls_before = self.forecaster.calls
        selected = None
        if self.strategy == "rolling" and self.gate == "free" and self.controller.phase in PRECONTACT_PHASES:
            # A fresh complete source boundary is required after every live robot action.
            self.cache = self.forecast()
            if len(self.cache.times) > 1:

                def arrival_error(index):
                    target = self.controller._grasp_target_for_pose(
                        self.cache.positions[index, 0],
                        self.cache.rotations[index, 0],
                        self.cache.rotations[index, 1],
                        insertion=self.controller.phase == "descend",
                    )
                    if self.controller.phase == "approach":
                        target -= APPROACH_CLEARANCE_M * self.controller.orientation[:, 2]
                    return abs(
                        self.cache.times[index] - now - np.linalg.norm(target - self.controller._eef()) / self.speed
                    )

                selected = min(range(1, len(self.cache.times)), key=arrival_error)
                self.controller.future = (
                    self.cache.positions[selected, 0],
                    self.cache.rotations[selected, 0],
                    self.cache.rotations[selected, 1],
                )
        action = self.controller.action()
        self.last_time = now
        packet = self.cache if self.strategy == "rolling" else self._contact_prediction
        queried = self.forecaster.calls - calls_before
        samples, valid_until, stop_reason = self._forecast_info if queried else (0, None, None)
        if packet is not None:
            samples, valid_until, stop_reason = len(packet.times), float(packet.times[-1]), packet.stop_reason
        sample_time = None if selected is None else float(self.cache.times[selected])
        if self.contact_plan is not None:
            sample_time = self.contact_plan.contact_time_s
        self.last_trace = {
            "time_s": now,
            "gate": self.gate,
            "epoch": self.epoch,
            "future_used": self.contact_plan is not None or selected is not None,
            "prediction_calls": self.forecaster.calls,
            "new_predictions": queried,
            "forecast_samples": samples,
            "forecast_valid_until_s": valid_until,
            "forecast_stop_reason": stop_reason,
            "sample_time_s": sample_time,
            "phase": self.controller.phase,
        }
        return action

    def _close_task(self):
        self.cache = None
        super()._close_task()

    def close(self):
        try:
            super().close()
        finally:
            if self.controller is not None:
                self.controller.close()


# Native device policy and basket-only forecasts.


class MJWarpPickPlaceFutureOracle(MJWarpHostSync, PickPlaceFutureOracle):
    """Future expert using native GPU truth; EGL uses the separate host view."""

    def __init__(self, batch, *, horizon_s=DEFAULT_FORECAST_HORIZON_S, approach_speed_m_s=APPROACH_SPEED_MPS):
        self.batch = batch
        super().__init__(batch.envs[0], horizon_s=horizon_s, approach_speed_m_s=approach_speed_m_s, strategy="rolling")

    def _reset_task(self):
        self.consumed_tick = int(self.batch.tick.numpy()[0])
        super()._reset_task()

    def _make_forecaster(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        if self.horizon_s < 1 / self.env.control_freq:
            raise ValueError("horizon must cover at least one control period")
        forecaster = MJWarpForecaster(self.batch, self.binding, self.horizon_s)
        forecaster.permission = self._future_permission
        return forecaster

    def _future_permission(self):
        # A direct forecast request must also consume transient device contacts,
        # even when action() has not yet observed the end of the last GPU step.
        self._require_open()
        self.sync_host()
        self._on_physics(float(self.env.sim.data.time))
        return self.gate == "free"

    def _on_physics(self, time_s, policy_step=False):
        tick = int(self.batch.tick.numpy()[0])
        if tick < self.consumed_tick:
            self.consumed_tick = 0
        last = int(self.batch.last_contact_tick.numpy()[0])
        near = int(self.batch.last_near_tick.numpy()[0])
        if last >= self.consumed_tick or self.binding.contact(self.env.sim.data._data):
            if self.gate == "free":
                self.contact_events += 1
            self.gate, self.cache, self.clear_since = "controlled", None, None
            self.controller.future = None
        if self.gate != "free" and self.controller.phase in RELEASE_PHASES:
            self.gate = "release_pending"
            if tick - near >= round(RELEASE_CLEAR_DURATION_S / self.batch.dt) and not self.binding.contact(
                self.env.sim.data._data, tolerance=RELEASE_DISTANCE_QUERY_M
            ):
                self.epoch += 1
                self.gate, self.cache, self.clear_since = "free", None, None
        self.consumed_tick = tick

    def _compute_action(self, observation, *, time_s):
        from shakebench.oracles.future.mjwarp import passive_inputs_fingerprint

        if self.cache is not None and self.forecaster.inputs_hash != passive_inputs_fingerprint(self.batch):
            self.cache = None
        return super()._compute_action(observation, time_s=time_s)


@dataclass(frozen=True)
class BasketForecast:
    times: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    source_hash: str
    position_replay_error_m: float
    rotation_replay_error_rad: float


class NativeBasketForecaster:
    def __init__(self, oracle):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.oracle = oracle
        batch, binding = oracle.batch, oracle.binding
        model = batch.raw_model
        self.actors = binding.robot_geoms.copy()
        self.actors[np.asarray(model.geom_bodyid) == binding.object_id] = True
        # Include all object descendants, including asymmetric handle collision geoms.
        self.actors |= np.array([body_descends_from(model, int(b), binding.object_id) for b in model.geom_bodyid])
        self.bench = np.array([body_descends_from(model, int(b), binding.deck_id) for b in model.geom_bodyid])
        self.bench |= np.array([body_descends_from(model, int(b), binding.table_id) for b in model.geom_bodyid])
        target_binding = copy.copy(binding)
        target_binding.body_ids = np.array([binding.table_id])
        self.native = MJWarpForecaster(batch, target_binding, horizon_s=0.5)
        self.native.permission = self.current_clear
        self.calls = 0

    def current_clear(self):
        self.oracle.sync_host()
        data = self.oracle.env.sim.data._data
        for contact in data.contact[: data.ncon]:
            a, b = map(int, contact.geom)
            if a < 0 or b < 0:
                continue
            coupled = (self.actors[a] and self.bench[b]) or (self.actors[b] and self.bench[a])
            if coupled and contact.dist <= 0.002:
                return False
        return True

    def forecast(self, duration_s):
        import warp as wp

        from shakebench.oracles.future.mjwarp import device_fingerprint

        if not np.isfinite(duration_s) or not 0.05 <= duration_s <= 12.0:
            raise ValueError("basket prediction requires a bounded [0.05,12] second interval")
        if not self.current_clear():
            raise RuntimeError("basket prediction requires actor/bench separation")
        batch = self.oracle.batch
        before = device_fingerprint(batch)
        original = batch.robot_mask.numpy().copy(), batch.dynamic_mask.numpy().copy()
        with wp.ScopedDevice(batch.device):
            # Existing per-substep influence kernel and captured graph read these
            # original arrays. Only their temporary classification changes.
            try:
                wp.copy(batch.robot_mask, batch._array(self.actors.astype(np.int32), int))
                wp.copy(batch.dynamic_mask, batch._array(self.bench.astype(np.int32), int))
                self.native.max_steps = int(np.ceil(duration_s * 20.0 - 1e-9))
                self.native.horizon_s = duration_s
                result = self.native.forecast(epoch=self.oracle.epoch)
                self.calls += 1
                if len(result.times) < self.native.max_steps + 1:
                    raise RuntimeError("full basket arrival interval failed contact/replay qualification")
                # qpos/qvel and every future object field stay private to native replay.
                values = [result.times.copy(), result.positions[:, 0].copy(), result.rotations[:, 0].copy()]
                for value in values:
                    value.setflags(write=False)
                return BasketForecast(
                    *values, result.source_hash, result.replay_position_error_m, result.replay_rotation_error_rad
                )
            finally:
                wp.copy(batch.robot_mask, batch._array(original[0], int))
                wp.copy(batch.dynamic_mask, batch._array(original[1], int))
                if device_fingerprint(batch) != before:
                    raise RuntimeError("basket prediction did not restore native source state")
                if not (
                    np.array_equal(batch.robot_mask.numpy(), original[0])
                    and np.array_equal(batch.dynamic_mask.numpy(), original[1])
                ):
                    raise RuntimeError("basket prediction did not restore object-future permission masks")


class ArrivalController(_FuturePickPlaceOracle):
    """Replace only the two carry moves with a committed basket arrival path."""

    def _initialize_task(self):
        super()._initialize_task()
        self.arrival_path = None
        self.path_diagnostic = None

    def _move(self, target, **kwargs):
        if self.phase == "transport":
            self.arrival_path = self.build_basket_path()
            if self.abort_requested:
                return self.motion.result(False, self.failure_reason, 0)
        if self.arrival_path is not None and self.phase in {"transport", "place"}:
            segment = self.arrival_path.segments[0 if self.phase == "transport" else 1]
            while self.state.time_s < segment.end_s - NORM_EPS:
                if not self.grasp.holding():
                    return self.motion.result(False, "grasp_lost", 0)
                position, rotation, velocity, acceleration, omega, alpha = segment.sample(self.state.time_s)
                self.orientation = rotation
                self.carry_rotation_table = self._table()[1].T @ rotation
                # Feedforward is a robot reference calculation, never a held-object prediction.
                controller = self.controller
                frame = controller.origin_ori if controller.input_ref_frame == "base" else np.eye(3)
                inv_kp = frame @ np.diag(1 / controller.kp[:3]) @ frame.T
                lag = frame @ np.diag(controller.kd[:3] / controller.kp[:3]) @ frame.T
                angular_inv_kp = frame @ np.diag(1 / controller.kp[3:]) @ frame.T
                angular_lag = frame @ np.diag(controller.kd[3:] / controller.kp[3:]) @ frame.T
                self.path_diagnostic = {"phase": self.phase, "end_s": segment.end_s}
                yield self.motion.command(
                    position,
                    limit=COMMAND_LIMIT_M,
                    rotation_limit=ROTATION_LIMIT,
                    compensation=lambda: (
                        lag @ velocity + inv_kp @ acceleration,
                        angular_lag @ omega + angular_inv_kp @ alpha,
                    ),
                )
            if self.phase == "transport":
                return self.motion.result(True, "arrival_segment_complete", 0)
        # Live contact and placement checks still decide when the jaws may open.
        return (yield from super()._move(target, **kwargs))


class ArrivalPickPlaceOracle(MJWarpPickPlaceFutureOracle):
    controller_class = ArrivalController

    def _reset_task(self):
        super()._reset_task()
        previous_calls = self.basket_forecaster.calls if hasattr(self, "basket_forecaster") else 0
        self.basket_forecaster = NativeBasketForecaster(self)
        self.basket_forecaster.calls = previous_calls
        self.controller.build_basket_path = self._build_basket_path
        self.basket_prediction = None
        self.basket_plan_diagnostic = None

    def _build_basket_path(self):
        if not self.basket_forecaster.current_clear():
            return None
        task = self.controller
        now = task.state.time_s
        start, start_rotation = task._eef(), task._eef_rotation()
        centre, object_rotation = task._object()
        table_rotation = task._table()[1]
        object_in_table = table_rotation.T @ object_rotation
        grip_in_object = object_rotation.T @ start_rotation
        offset = start_rotation.T @ (start - centre)
        bottom = np.min((task.points @ object_in_table.T)[:, 2])
        high = self.env.arena.target_container_spec["wall_height_m"] + CARRY_CLEARANCE_M

        def waypoint(position, rotation, clearance):
            orientation = rotation @ object_in_table @ grip_in_object
            origin = position + rotation @ self.env.target_frame_local_origin_m
            return origin + (clearance - bottom) * rotation[:, 2] + orientation @ offset, orientation

        data = self.env.sim.data
        present = data.xpos[self.binding.table_id]
        top, top_rotation = waypoint(present, table_rotation, high)
        end, end_rotation = waypoint(present, table_rotation, PLACE_CLEARANCE_M)
        arm = task.controller
        scales = task.state.action_scale

        def duration(delta, turn, normal):
            return segment_duration(
                delta,
                Rotation.from_matrix(turn).magnitude(),
                arm.kp,
                arm.kd,
                scales,
                normal,
                control_freq=self.env.control_freq,
            )

        d1 = duration(top - start, top_rotation @ start_rotation.T, table_rotation[:, 2])
        d2 = duration(end - top, end_rotation @ top_rotation.T, table_rotation[:, 2])
        if d1 + d2 > ARRIVAL_HORIZON_S:
            task.abort("basket_arrival_exceeds_prediction_horizon")
            return None
        forecast = self.basket_forecaster.forecast(d1 + d2)
        self.sync_host()
        middle = int(round(d1 * self.env.control_freq))
        p1, r1 = waypoint(forecast.positions[middle], forecast.rotations[middle], high)
        p2, r2 = waypoint(forecast.positions[-1], forecast.rotations[-1], PLACE_CLEARANCE_M)
        for delta, turn, budget in ((p1 - start, r1 @ start_rotation.T, d1), (p2 - p1, r2 @ r1.T, d2)):
            if duration(delta, turn, forecast.rotations[-1][:, 2]) > budget + GEOMETRY_EPS:
                task.abort("basket_arrival_unreachable")
                return None
        first = Segment(now, d1, start, p1, start_rotation, r1)
        second = Segment(first.end_s, d2, p1, p2, r1, r2)
        self.basket_prediction = forecast
        self.basket_plan_diagnostic = {
            "source_hash": forecast.source_hash,
            "committed_at_s": now,
            "top_arrival_s": first.end_s,
            "entry_arrival_s": second.end_s,
            "held_object_future_used": False,
            "action_branch_rollouts": 0,
        }
        return ArrivalPath((first, second), second.end_s, forecast.positions[-1], forecast.rotations[-1])

    def _compute_action(self, observation, *, time_s):
        action = super()._compute_action(observation, time_s=time_s)
        self.last_trace.update(
            basket_prediction_calls=self.basket_forecaster.calls,
            basket_plan=self.basket_plan_diagnostic,
            arrival_path=self.controller.path_diagnostic,
            held_object_future_used=False,
        )
        forecast = self.basket_prediction
        if forecast is not None and self.controller.phase in {"transport", "place"}:
            index = int(round((float(self.env.sim.data.time) - forecast.times[0]) * self.env.control_freq))
            if 0 <= index < len(forecast.times):
                data = self.env.sim.data
                error, angle = pose_replay_error(
                    data.xpos[self.binding.table_id],
                    data.xmat[self.binding.table_id].reshape(3, 3),
                    forecast.positions[index],
                    forecast.rotations[index],
                )
                self.last_trace.update(basket_actual_prediction_error_m=error, basket_actual_prediction_error_rad=angle)
                if error > REPLAY_POSITION_TOLERANCE_M or angle > REPLAY_ROTATION_TOLERANCE_RAD:
                    raise RuntimeError("actual basket pose diverged from committed native prediction")
        return action
