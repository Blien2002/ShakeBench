"""Intercept the free inverted cup, then capture the target using measured poses."""

from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.environments.cup_trap import (
    ASSET_FLOOR_RADIUS_M,
    ASSET_INNER_RADIUS_M,
    CAVITY_SLOPE,
    RELEASE_DISTANCE_M,
    WALL_NORMALS,
    WALL_PLANES,
)
from shakebench.oracles.future.arrival import Segment, blend
from shakebench.oracles.future.base import ContactPlan, MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, body_origin_twist, certified_cpu_forecast
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary import cup_trap_oracle as cup
from shakebench.oracles.ordinary.grasp import finger_geom_groups

FORECAST_S = 1.25
MAX_INTERCEPT_FORECASTS = 12
INTERCEPT_SPEED_MPS = 0.18
DIRECT_FORECAST_S = 1.8
DIRECT_INTERCEPT_SPEED_MPS = 0.27
PRESS_DIRECT_WINDOW_S = 0.85
S1_LIFT_RISK_WINDOW_S = 4.1
S1_SUPPORT_RISK_WINDOW_S = 7.15
S1_EARLY_HOVER_S = 2.75
S1_NOMINAL_HOVER_S = 3.50
S1_EARLY_PINCH_DEADLINE_S = 1.25
S1_LIFT_START_DEADLINE_S = 2.25
S1_HOVER_CLEARANCE_M = 0.015
S1_MAX_LIFT_ADVANCE_M = 0.095
ORBITAL_EDGE_CAPTURE_MARGIN_M = 0.19
PINCH_ALIGNMENT_M = 0.006
PINCH_HOVER_M = 0.03
PINCH_SETTLE_STEPS = 4
MAX_PINCH_ERROR_M = 0.025
PINCH_HEIGHT_OFFSETS_M = (-0.010, 0.0, 0.009)
PINCH_YAW_RAD = np.radians(40)
PINCH_APPROACH_SPEED_MPS = 0.05
PINCH_JAW_SWEEP_M = 0.030
RELEASE_TRACKING_DRIFT_M = 0.012
RELEASE_JAW_MARGIN_M = 0.006
MIN_CAPTURE_ALIGNMENT_WINDOW_M = 0.005
HOVER_RETRY_S = 3.0
HOVER_RETRY_RESERVE_M = 0.005


class CupTrapFutureOracle(ShakeBenchFutureOracle, cup.CupTrapOracle):
    """Use passive forecasts between physically separated interaction stages."""

    require_control_step = True
    approach_offsets_m = (cup.NEAR_APPROACH_M,)
    verify_near_hold_extra_s = 1.5
    finish_active_release_hold = True
    cpu_recovery = True
    _forecast_window_s = FORECAST_S
    _intercept_speed_mps = INTERCEPT_SPEED_MPS
    _first_intercept = None
    _s1_short_reach = False
    _s1_short_hover_until_s = None
    _s1_post_grasp_hover = False
    _orbital_capture_near_edge = False
    _orbital_nominal_pinch = False
    _avoid_nominal_pinch = False
    _edge_release = False

    def _initialize_task(self):
        if not self.env.cup_present:
            raise ValueError("CupTrap capture requires a with-cup state")
        super()._initialize_task()
        env = self.env
        self.scenario = env.deck_driver.trajectory.mode_params.get("scenario")
        self.binding = PassiveBinding(env)
        self.binding.body_ids = [env.cup_body_id, env.table_body_id]
        self.fingers = finger_geom_groups(env.sim.model._model)
        self.gate, self.epoch, self.forecast_calls = "free", 0, 0
        self._checking_separation = False
        self._pinch_height_offset_m = 0.0
        self._missed_pinch_poses = set()
        self._last_touch_tick = self.start_tick
        self._verification_target = None
        self._s1_short_reach = False
        self._s1_short_hover_until_s = None
        self._s1_post_grasp_hover = False
        self._capture_velocity = self._capture_acceleration = None
        self.bound_data = env.sim.data._data
        self._orbital_tracking = self._starts_orbital_tracking()
        self._orbital_capture_near_edge = False
        self._orbital_nominal_pinch = False
        self._avoid_nominal_pinch = False
        self._bind_physics()
        if self.binding.contact(self.bound_data):
            self._influence(self.start_tick)

    def _starts_orbital_tracking(self):
        if not self.cpu_recovery or self.scenario != "S3":
            return False
        if self.env.object_variant != "walnut_7":
            return True
        # Enable compensation before a stall when the initial target requires an extended reach.
        ball = self.bound_data.xpos[self.env.ball_body_id]
        plane = self._table()[1][:, :2]
        return np.linalg.norm(plane.T @ (ball - self.base_world)) > 0.57

    def _influence(self, tick):
        self._last_touch_tick = tick
        if self.gate == "free":
            self.gate = "controlled"
            self._clear_contact_plan()
            self.motion.hold_target = None
            self.trace.append(dict(event="influence", tick=int(tick)))

    def _bind_physics(self):
        def observe(time_s, policy_step=False):
            if (self.gate == "free" or self._checking_separation) and self.binding.contact(self.bound_data):
                self._influence(self.env._physics_step_index)

        self._observe_physics(observe)

    def _check_clock(self):
        if self.env._physics_step_index < self.start_tick or self.bound_data is not self.env.sim.data._data:
            self.reset()

    def _prepare_action(self, observation, *, time_s):
        self._check_clock()
        super()._prepare_action(observation, time_s=time_s)

    def _compute_action(self, observation, *, time_s):
        previous = self.phase
        action = super()._compute_action(observation, time_s=time_s)
        if self.phase != previous:
            self.trace.append(dict(event="phase", phase=self.phase, time_s=self.state.time_s))
        return action

    def forecast(self):
        self._require_open()
        self._check_clock()
        if self.gate != "free" or self.binding.contact(self.bound_data):
            raise RuntimeError("cup forecast requires separation from the cup, target and supports")
        if self.env._physics_step_index % self.env._control_steps:
            raise RuntimeError("cup forecast requires a complete control boundary")
        future = self._passive_future()
        self.forecast_calls += 1
        self.trace.append(
            dict(
                event="forecast",
                start=future.times[0],
                end=future.times[-1],
                source=future.source_hash,
                reason=future.stop_reason,
            )
        )
        return future

    def _passive_future(self):
        return certified_cpu_forecast(
            self.env, self.binding, round(self._forecast_window_s / self.control_dt), self.epoch
        )

    def _table_relative_velocity(self, body):
        env, data = self.env, self.bound_data
        model = env.sim.model._model
        omega, table_velocity = np.split(body_origin_twist(model, data, env.table_body_id), 2)
        table_velocity += np.cross(omega, data.xpos[body] - data.xpos[env.table_body_id])
        return body_origin_twist(model, data, body)[3:] - table_velocity

    def _retreat_above_cup(self, *, keep_position=False):
        self.grip = -1.0
        minimum_height = self.env.cup_height_m + cup.NEAR_APPROACH_M + cup.GRASP_CLEARANCE_M
        top, frame = self._table()
        up = frame[:, 2]
        position = self._eef()
        height = (position - top) @ up
        if not keep_position and self.gate == "free" and height >= minimum_height:
            return True
        target = position if keep_position else position + max(0.065, minimum_height - height) * up
        duration = 0.4 if keep_position else 1.2
        limit = cup.WITHDRAW_COMMAND_LIMIT_M if keep_position else 0.05
        rotation_limit = None if keep_position else 0.5
        self._last_touch_tick = self.env._physics_step_index
        self._checking_separation = True
        try:
            for _ in range(round(duration / self.control_dt)):
                clear_ticks = self.env._physics_step_index - self._last_touch_tick
                at_target = keep_position or np.linalg.norm(self._eef() - target) < 0.016
                if clear_ticks >= 2 * self.env._control_steps and at_target:
                    if self.gate != "free" or keep_position:
                        self.epoch += 1
                        self.gate = "free"
                        self._clear_contact_plan()
                    self.motion.hold_target = None
                    self.trace.append(dict(event="separated_above_cup", time_s=self.state.time_s))
                    return True
                yield self._command(target, limit=limit, rotation_limit=rotation_limit)
        finally:
            self._checking_separation = False
        return False

    def _run(self):
        offsets = self.approach_offsets_m
        try:
            if self.cpu_recovery and self.scenario in ("S1", "S3") and self.env.object_variant == "ping_pong":
                self._prepare_direct_intercept(require_urgency=self.scenario == "S1")
            elif self.cpu_recovery and self.scenario in ("S3", "S4") and self.env.object_variant == "walnut_7":
                if self.scenario == "S3":
                    env = self.env
                    top, table = self._table()
                    offset = table[:, :2].T @ (self._cup()[0] - top)
                    edge = np.min(env.arena.table_half_size[:2] - np.abs(offset))
                    if edge < env.cup_height_m + cup.CAPTURE_TOLERANCE_M:
                        self.approach_offsets_m = (0.045,)
                        self.trace.append(dict(event="near_edge_cup_hover", time_s=self.state.time_s))
                    self._prepare_direct_intercept()
                elif self.scenario == "S4":
                    self._prepare_direct_intercept(max_arrival_s=PRESS_DIRECT_WINDOW_S)
            elif self.cpu_recovery and self.scenario == "S3" and self.env.object_variant == "tennis_ball":
                self._prepare_direct_intercept()
            yield from super()._run()
        finally:
            self.approach_offsets_m = offsets
            self._forecast_window_s, self._intercept_speed_mps = FORECAST_S, INTERCEPT_SPEED_MPS
            self._first_intercept = None
            self._s1_short_reach = False
            self._s1_short_hover_until_s = None
            self._s1_post_grasp_hover = False
        reason = self.failure_reason
        reseat = reason == "capture did not remain sealed after withdrawal" and self.scenario == "S4"
        grasp_missed = reason in (
            "cup intercept missed",
            "influence outside cup pinch region",
            "cup lacks bilateral finger contact",
        )
        if not self.cpu_recovery or not (grasp_missed or reseat):
            return
        metrics = self.env.get_metrics()
        conditions = metrics["success"]["subconditions"]
        if metrics["task_rule_violation"] or conditions["inverted_cosine"] < cup.MIN_INVERTED_COSINE:
            return
        if reseat and not (
            conditions["released"] and conditions["on_table"] and conditions["radial_margin_m"] >= -0.008
        ):
            return
        self.abort_requested = False
        self.failure_reason = None
        self.phase = "retry_reseat" if reseat else "retry_retreat"
        separation = self._retreat_above_cup(keep_position=True) if reseat else self._retreat_above_cup()
        if not (yield from separation):
            self._fail(reason)
            return
        self._verification_target = None
        event = "reseat_released_cup" if reseat else "retry_from_hover"
        self.trace.append(dict(event=event, time_s=self.state.time_s, reason=reason))
        yield from super()._run()

    def _prepare_direct_intercept(self, *, require_urgency=False, max_arrival_s=None):
        if self.gate != "free":
            return
        self._forecast_window_s = S1_SUPPORT_RISK_WINDOW_S if require_urgency else DIRECT_FORECAST_S
        self._intercept_speed_mps = DIRECT_INTERCEPT_SPEED_MPS
        future = self.forecast()
        self._forecast_window_s = DIRECT_FORECAST_S
        plan = None
        urgent = not require_urgency or self._workpiece_needs_earlier_approach(future)
        if urgent or self._s1_short_reach:
            if require_urgency:
                # A late pinch leaves too little time to lift and align over the reachable ball.
                window = DIRECT_FORECAST_S if urgent else S1_EARLY_PINCH_DEADLINE_S
                stop = round(window / self.control_dt) + 1
                if len(future.times) > stop:
                    future = replace(
                        future,
                        times=future.times[:stop],
                        positions=future.positions[:stop],
                        rotations=future.rotations[:stop],
                        qpos=future.qpos[:stop],
                        qvel=future.qvel[:stop],
                        stop_reason="horizon",
                    )
            orbital_variant = self.env.object_variant if self.scenario == "S3" else None
            orbital_walnut = orbital_variant == "walnut_7"
            orbital_tennis = orbital_variant == "tennis_ball"
            if orbital_walnut or orbital_tennis or max_arrival_s is not None:
                height = self._pinch_height_offset_m
                nominal_pinch = self._orbital_nominal_pinch
            plan = self._select_plan(future)
            if plan is not None:
                missed_press = max_arrival_s is not None and plan.contact_time_s - future.times[0] > max_arrival_s
                # Start directly when the cup is receding faster than the nominal approach.
                needs_hover = orbital_walnut and self._closing_speed_toward_arm(future, plan) >= -INTERCEPT_SPEED_MPS
                if orbital_tennis:
                    speed = self._closing_speed_toward_arm(future, plan)
                    closing_travel = -speed * (plan.contact_time_s - plan.close_at_s)
                    needs_hover = closing_travel < PINCH_ALIGNMENT_M / 2
                if missed_press or needs_hover:
                    self._pinch_height_offset_m = height
                    self._orbital_nominal_pinch = nominal_pinch
                    plan = None
        if plan is None:
            self._forecast_window_s, self._intercept_speed_mps = FORECAST_S, INTERCEPT_SPEED_MPS
            self._s1_short_reach = False
            return
        if self._s1_short_reach:
            arrival = plan.contact_time_s - future.times[0]
            self._s1_short_reach = arrival <= S1_EARLY_PINCH_DEADLINE_S + 1e-8
            if self._s1_short_reach:
                self.trace.append(dict(event="s1_short_reach_window", time_s=self.state.time_s))
        # The certified plan starts at the reset pose and already includes the approach.
        self._first_intercept = (future, plan)
        self.approach_offsets_m = ()

    def _workpiece_needs_earlier_approach(self, future):
        env = self.env
        model = env.sim.model._model
        address = model.jnt_qposadr[model.body_jntadr[env.ball_body_id]]
        ball = future.qpos[:, address : address + 3]
        plane = future.rotations[:, 1, :, :2]
        lateral_offset = np.einsum("nij,ni->nj", plane, ball - future.positions[:, 1])
        radius = max(env.object_axes_m)
        self._s1_short_reach = self._s1_has_short_reach_window(future, lateral_offset, radius)
        self._s1_short_hover_until_s = future.times[0] + S1_LIFT_START_DEADLINE_S if self._s1_short_reach else None
        if np.any(abs(lateral_offset) + radius >= env.arena.table_half_size[:2]):
            return True
        elapsed = future.times - future.times[0]
        during_lift = (elapsed >= DIRECT_FORECAST_S) & (elapsed <= S1_LIFT_RISK_WINDOW_S + 1e-8)
        ball_to_cup = np.einsum("nij,ni->nj", plane, ball - future.positions[:, 0])
        # Allow for one wrist response of travel as the later hover approaches the cup.
        margin = env.task_state["cup_inner_radius_m"] + radius + cup.APPROACH_SPEED_MPS * cup.CAPTURE_RESPONSE_S
        return bool(np.any(np.linalg.norm(ball_to_cup[during_lift], axis=1) <= margin))

    def _s1_has_short_reach_window(self, future, lateral_offset, radius):
        early, nominal = (round(t / self.control_dt) for t in (S1_EARLY_HOVER_S, S1_NOMINAL_HOVER_S))
        if nominal >= len(future.times):
            return False
        env, arm = self.env, self.kinematics
        half_size = env.arena.table_half_size
        wrist_height = env.cup_height_m - env.grasp_local[2] + cup.GRASP_CLEARANCE_M - cup.PAD_SITE_OFFSET_M
        axis = arm.start[1][:, 0]
        low_hover = 2 * radius + S1_HOVER_CLEARANCE_M
        # These samples bracket the typical lift completion times for the two approaches.
        for index, clearance, expected in ((early, low_hover, True), (nominal, cup.CAPTURE_LEGS[0][0], False)):
            xy = lateral_offset[index]
            if np.any(abs(xy) + radius >= half_size[:2]):
                return False
            table = future.rotations[index, 1]
            up = table[:, 2]
            x = axis - (axis @ up) * up
            x /= max(np.linalg.norm(x), cup.NORM_EPS)
            frame = np.column_stack((x, np.cross(-up, x), -up))
            top = future.positions[index, 1] + half_size[2] * up
            target = top + table @ [*xy, wrist_height + clearance]
            if arm.solve(target, frame)[1] != expected:
                return False
        return True

    def _grasp_target(self):
        position, rotation = self._cup()
        local = self.env.grasp_local + [0, 0, self._pinch_height_offset_m]
        return position + rotation @ local + cup.GRASP_CLEARANCE_M * self._table()[1][:, 2]

    def _pinch_targets(self, future, height_offset=None):
        cup_frames, table_frames = future.rotations[:, 0], future.rotations[:, 1]
        height_offset = self._pinch_height_offset_m if height_offset is None else height_offset
        return (
            future.positions[:, 0]
            + cup_frames @ self.env.grasp_local
            + cup.GRASP_CLEARANCE_M * table_frames[:, :, 2]
            + (cup.PAD_SITE_OFFSET_M + height_offset) * cup_frames[:, :, 2]
        )

    def _select_plan(self, future):
        if len(future.times) < 2:
            return None
        moving_cup = self.cpu_recovery and self.scenario == "S3"
        first_orbital_walnut = moving_cup and self.env.object_variant == "walnut_7" and self.epoch == 0
        nominal = (0.0, 0.0)
        candidates = [nominal]
        if self.cpu_recovery:
            angles = (-PINCH_YAW_RAD, PINCH_YAW_RAD, 0.0) if self.epoch else (0.0, PINCH_YAW_RAD, -PINCH_YAW_RAD)
            alternatives = [(height, yaw) for height in PINCH_HEIGHT_OFFSETS_M for yaw in angles]
            candidates = (
                alternatives
                if moving_cup or self.epoch
                else candidates + [pose for pose in alternatives if pose != nominal]
            )
        if moving_cup:
            # Keep the first approach unchanged and vary the geometry after a miss.
            candidates.sort(key=self._missed_pinch_poses.__contains__)
        rejected = dict(inversion=0, time=0, action=0, reach=0, closing_motion=0)
        for height, yaw in candidates:
            plan = self._plan_pinch(future, height, yaw, moving_cup, rejected)
            if plan is not None:
                closing_speed = self._closing_speed_toward_arm(future, plan, height) if moving_cup else 0.0
                if closing_speed > PINCH_APPROACH_SPEED_MPS:
                    # A cup sweeping toward the arm can hit an open finger before bilateral closure.
                    rejected["closing_motion"] += 1
                    continue
                self._orbital_nominal_pinch = False
                if (
                    first_orbital_walnut
                    and height < 0.0
                    and plan.contact_time_s - future.times[0] < 4 * cup.CAPTURE_RESPONSE_S
                ):
                    neutral_plan = self._plan_pinch(future, 0.0, 0.0, True, rejected, scan_closing=True)
                    if neutral_plan is not None:
                        neutral_speed = self._closing_speed_toward_arm(future, neutral_plan, 0.0)
                        if abs(neutral_speed) < abs(closing_speed):
                            plan, height, yaw = neutral_plan, 0.0, 0.0
                            self._orbital_nominal_pinch = True
                if first_orbital_walnut and yaw == 0.0 and self._pinch_sweeps_open_jaws(future, plan, height):
                    self._avoid_nominal_pinch = True
                    rejected["closing_motion"] += 1
                    continue
                self._pinch_height_offset_m = height
                self._pinch_pose = (height, yaw)
                self.trace.append(
                    dict(event="pinch_pose", time_s=self.state.time_s, height_offset_m=height, yaw_rad=yaw)
                )
                return plan
        self.trace.append(dict(event="no_reachable_sample", time_s=self.state.time_s, rejected=rejected))
        return None

    def _pinch_sweeps_open_jaws(self, future, plan, height):
        close = np.searchsorted(plan.times, plan.close_at_s)
        end = len(plan.times) - 1
        targets = self._pinch_targets(future, height)
        jaw_axis = plan.rotations[end, :, 0]
        up = future.rotations[close, 1, :, 2]
        sweep = abs((targets[end] - targets[close]) @ jaw_axis)
        height_error = (plan.positions[close] - targets[close]) @ up
        if sweep <= PINCH_JAW_SWEEP_M or height_error <= PINCH_ALIGNMENT_M:
            return False
        self.trace.append(
            dict(event="avoid_pinch_sweep", time_s=self.state.time_s, sweep_m=sweep, height_error_m=height_error)
        )
        return True

    def _plan_pinch(self, future, height, yaw, moving_cup, rejected, *, scan_closing=False):
        if moving_cup and self._avoid_nominal_pinch and self.epoch == 0 and yaw == 0.0:
            return None
        start, wrist = self._eef(), self._eef_rotation()
        env = self.env
        scale = env.task_state["cup_inner_radius_m"] / ASSET_INNER_RADIUS_M
        pinch_z = env.grasp_local[2] - cup.GRASP_CLEARANCE_M + height
        width = 2 * (scale * (ASSET_FLOOR_RADIUS_M + 0.001) + CAVITY_SLOPE * (pinch_z - env.cup_bottom_m))
        stroke = np.ptp(env.sim.model._model.actuator_ctrlrange[self.binding.finger_actuators], axis=1).sum()
        jaw_speed = stroke * env.robots[0].gripper["right"].speed / (2 * self.control_dt)
        opening = self.state.opening()
        if moving_cup and env.object_variant == "ping_pong" and self.phase == "idle":
            # The direct approach opens the jaw before closing, beyond its reset aperture.
            opening = max(opening, stroke)
        delay = self.control_dt + max(0, opening - width) / jaw_speed
        lag = self.controller.kd / self.controller.kp
        targets = self._pinch_targets(future, height)
        tilted_support = np.min(future.rotations[:, 1, 2, 2]) < np.cos(np.radians(1))
        for i, end in enumerate(future.times[1:], 1):
            rotation, table = future.rotations[i, :2]
            up = table[:, 2]
            down = rotation[:, 2]
            if -down @ up < cup.MIN_INVERTED_COSINE:
                rejected["inversion"] += 1
                continue
            y = np.cross(down, wrist[:, 0])
            y /= np.linalg.norm(y)
            frame = np.column_stack((np.cross(y, down), y, down))
            if yaw:
                frame = Rotation.from_rotvec(yaw * down).as_matrix() @ frame
            target = targets[i]
            duration = end - future.times[0]
            if duration < delay or 1.875 * np.linalg.norm(target - start) > self._intercept_speed_mps * duration:
                rejected["time"] += 1
                continue
            segment = Segment(future.times[0], duration, start, target, wrist, frame)
            times = future.times[: i + 1]
            positions, rotations = [], []
            drop = max(0.0, (start - target) @ up)
            lead_time = duration / 3 if tilted_support or moving_cup else 0.0
            for j, t in enumerate(times):
                elapsed = t - times[0]
                follow = blend(elapsed, max(self.control_dt, duration - delay))[0]
                point, turn = segment.sample(t)[:2]
                # Let lateral tracking settle before the open fingers descend alongside the cup.
                straight = blend(elapsed, duration)[0]
                descent = blend(elapsed - lead_time, duration - lead_time)[0]
                point += (straight - descent) * drop * up
                positions.append(point + follow * (targets[j] - target))
                rotations.append(turn)
            plan = ContactPlan(times, positions, rotations, end - delay, future.source_hash)
            if (np.max(np.abs(plan.twists * lag / self.state.action_scale), axis=0) > [1, 1, 1, 0.5, 0.5, 0.5]).any():
                rejected["action"] += 1
                continue
            if scan_closing and self._closing_speed_toward_arm(future, plan, height) > PINCH_APPROACH_SPEED_MPS:
                rejected["closing_motion"] += 1
                continue
            joints = self.bound_data.qpos[self.kinematics.qpos]
            solution, reached = self.kinematics.solve(target, frame, start=joints)
            if reached and self.kinematics.solve(target + cup.LIFT_HEIGHT_M * up, frame, start=solution)[1]:
                return plan
            rejected["reach"] += 1
        return None

    def _matches(self, future, index):
        ids, data = self.binding.body_ids, self.bound_data
        error, angle = pose_replay_error(
            future.positions[index], future.rotations[index], data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3)
        )
        return (
            future.epoch == self.epoch
            and abs(future.times[index] - self.state.time_s) < 1e-5
            and error <= REPLAY_POSITION_TOLERANCE_M
            and angle <= REPLAY_ROTATION_TOLERANCE_RAD
        )

    def _pinched(self):
        return all(self.state.touching_geoms(self.env.cup_geom_ids, finger) for finger in self.fingers)

    def _touching_cup(self):
        return bool(self.state.touching_geoms(self.env.cup_geom_ids, self.env.robot_geom_ids))

    def _follow_short_prefix(self, future):
        """Use certified approach samples when replay ends before jaw closure."""
        if len(future.times) < 2 or future.stop_reason == "horizon":
            return
        targets = self._pinch_targets(future)
        wrist = self._eef_rotation()
        for i in range(min(4, len(targets) - 1)):
            if self.gate != "free" or not self._matches(future, i):
                break
            down, up = future.rotations[i + 1, :2, :, 2]
            if -down @ up < cup.MIN_INVERTED_COSINE or wrist[:, 2] @ down < cup.MIN_INVERTED_COSINE:
                break
            target = targets[i + 1]
            joints = self.bound_data.qpos[self.kinematics.qpos]
            solution, reached = self.kinematics.solve(target, wrist, start=joints)
            if not reached or not self.kinematics.solve(target + cup.LIFT_HEIGHT_M * up, wrist, start=solution)[1]:
                break
            # First approach above the rim. When already centered, track the
            # pinch height and start closing only within one sample's travel.
            error = self._eef() - target
            centered = np.linalg.norm(error - (error @ up) * up) < PINCH_ALIGNMENT_M
            self.grip = 1.0 if centered and abs(error @ up) < 0.006 else -1.0
            if not centered:
                target = target + PINCH_HOVER_M * up
            yield self._command(target, limit=self._intercept_speed_mps * cup.CAPTURE_RESPONSE_S)

    def _closing_speed_toward_arm(self, future, plan, height_offset=None):
        end = len(plan.times) - 1
        start = np.searchsorted(future.times, plan.close_at_s, side="right") - 1
        targets = self._pinch_targets(future) if height_offset is None else self._pinch_targets(future, height_offset)
        up = future.rotations[end, 1, :, 2]
        outward = targets[end] - self.base_world
        outward -= (outward @ up) * up
        outward /= max(np.linalg.norm(outward), cup.NORM_EPS)
        return (targets[start] - targets[end]) @ outward / (future.times[end] - future.times[start])

    def _pinch_cup(self, approach):
        first_tennis_pinch = (
            self.gate == "free"
            and self.cpu_recovery
            and self.scenario in ("S1", "S4")
            and self.env.object_variant == "tennis_ball"
            and self.epoch == 0
        )
        self.phase = "intercept"
        deadline = self.state.time_s + 3 * self._forecast_window_s
        for _ in range(MAX_INTERCEPT_FORECASTS):
            if self.gate != "free" or self.state.time_s >= deadline:
                break
            if self._first_intercept is None:
                future = self.forecast()
                plan = self._select_plan(future)
            else:
                future, plan = self._first_intercept
                self._first_intercept = None
            self._contact_prediction, self.contact_plan = future, plan
            query_time = self.state.time_s
            if first_tennis_pinch:
                first_tennis_pinch = False
                if plan is not None and self._closing_speed_toward_arm(future, plan) > PINCH_APPROACH_SPEED_MPS:
                    # Replan after a short hover when the cup moves into the approaching jaws.
                    self._clear_contact_plan()
                    hold = self._eef()
                    for _ in range(round(0.35 / self.control_dt)):
                        if self.gate != "free":
                            break
                        yield self._command(hold, limit=0.02)
                    deadline += self.state.time_s - query_time
                    continue
            if plan is None:
                down, up = future.rotations[:, :2, :, 2].transpose(1, 0, 2)
                if future.stop_reason == "horizon" and np.all(-np.sum(down * up, axis=1) < 0.5):
                    self.trace.append(dict(event="cup_remained_tipped", time_s=query_time))
                    self._clear_contact_plan()
                    break
                yield from self._follow_short_prefix(future)
            else:
                self.trace.append(dict(event="commit", close_s=plan.close_at_s, contact_s=plan.contact_time_s))
                lag = self.controller.kd / self.controller.kp
                pinch_targets = self._pinch_targets(future)
                for i, now in enumerate(plan.times):
                    if self.gate != "free":
                        break
                    if not self._matches(future, i):
                        self.trace.append(dict(event="live_divergence", time_s=self.state.time_s))
                        break
                    point, frame, twist, acc = plan.sample(min(now + self.control_dt / 2, plan.contact_time_s))
                    self.orientation = Rotation.from_rotvec(lag[3:] * twist[3:]).as_matrix() @ frame
                    error = self._eef() - pinch_targets[i]
                    axis = future.rotations[i, 0, :, 2]
                    lateral_error = np.linalg.norm(error - (error @ axis) * axis)
                    closing_due = now + self.control_dt / 2 >= plan.close_at_s
                    close = closing_due and lateral_error < PINCH_ALIGNMENT_M
                    if (
                        closing_due
                        and not close
                        and self.cpu_recovery
                        and self.scenario == "S3"
                        and i + 1 < len(plan.times)
                        and lateral_error < 0.013
                        and abs(error @ axis) < 0.012
                        and self.state.opening() >= 0.070
                    ):
                        # Begin closing as the moving open jaws enter the next qualified pinch pose.
                        twist_eef = np.empty(6)
                        model = self.env.sim.model._model
                        mujoco.mj_objectVelocity(
                            model, self.bound_data, mujoco.mjtObj.mjOBJ_SITE, self.site, twist_eef, 0
                        )
                        offset = self._eef() + self.control_dt * twist_eef[3:] - pinch_targets[i + 1]
                        next_axis = future.rotations[i + 1, 0, :, 2]
                        height = offset @ next_axis
                        close = abs(height) < 0.012 and np.linalg.norm(offset - height * next_axis) < PINCH_ALIGNMENT_M
                        if close:
                            self.trace.append(dict(event="closing_into_alignment", time_s=float(now)))
                    self.grip = 1.0 if close else -1.0
                    target = point + lag[:3] * twist[:3] + acc[:3] / self.controller.kp[:3]
                    if self.cpu_recovery and self.scenario == "S3" and not close and lateral_error >= 0.013:
                        up = future.rotations[i, 1, :, 2]
                        # Keep the open fingers above the wall while the wrist catches up laterally.
                        clearance = (target - pinch_targets[i]) @ up
                        target += max(0.0, PINCH_HOVER_M - clearance) * up
                    yield self._command(target, limit=0.05, rotation_limit=0.5)
                else:
                    if self.cpu_recovery and self.scenario == "S3" and self.gate == "free":
                        self._missed_pinch_poses.add(self._pinch_pose)
            self._clear_contact_plan()
            if self.gate == "free" and self.state.time_s == query_time:
                self.grip = -1.0
                target = self._eef()
                if future.stop_reason == "robot_influence":
                    up = future.rotations[0, 1, :, 2]
                    error = target - self._pinch_targets(future)[0]
                    if np.linalg.norm(error - (error @ up) * up) >= PINCH_ALIGNMENT_M:
                        # A missed approach can leave the open fingers in the cup's path.
                        target = target + PINCH_HOVER_M * up
                        self.trace.append(dict(event="retreat_before_contact", time_s=query_time))
                yield self._command(target, limit=PINCH_HOVER_M)
        if self.gate == "free":
            self._fail("cup intercept missed")
            return False

        self.phase = "grasp"
        self.orientation = self._eef_rotation()
        target = self._grasp_target() + cup.PAD_SITE_OFFSET_M * self.orientation[:, 2]
        if np.linalg.norm(target - self._eef()) > MAX_PINCH_ERROR_M and not (yield from self._realign_for_pinch()):
            self._fail("influence outside cup pinch region")
            return False
        stable = 0
        for _ in range(cup.CLOSE_STEPS):
            target = self._grasp_target() + cup.PAD_SITE_OFFSET_M * self.orientation[:, 2]
            if np.linalg.norm(target - self._eef()) > MAX_PINCH_ERROR_M:
                self._fail("influence outside cup pinch region")
                return False
            self.grip = 1.0
            yield self._track_pinch_on_table(target)
            stable = stable + 1 if self._pinched() else 0
            if stable >= PINCH_SETTLE_STEPS:
                break
        if not self._pinched():
            self._fail("cup lacks bilateral finger contact")
            return False
        self.trace.append(dict(event="pinched", time_s=self.state.time_s))
        return True

    def _move(self, target, **kwargs):
        if (
            self.phase == "lift"
            and not self._s1_short_reach
            and self._s1_short_hover_until_s is not None
            and self.state.time_s <= self._s1_short_hover_until_s + 1e-8
        ):
            self._s1_short_reach = self._s1_post_grasp_hover = True
            self.trace.append(dict(event="s1_short_reach_after_grasp", time_s=self.state.time_s))
        if self._s1_short_reach and self.phase == "lift":
            env = self.env
            plane = self._table()[1][:, :2]
            position, rotation = self._cup()
            rim = position + env.cup_height_m * rotation[:, 2]
            offset = plane.T @ (self.bound_data.xpos[env.ball_body_id] - rim)
            distance = np.linalg.norm(offset)
            if distance > 0:
                direction = offset / distance
                speed = self._table_relative_velocity(env.ball_body_id)
                closing = max(0.0, -direction @ (plane.T @ speed))
                # Leave room for the rim and any inward ball motion while the cup rises.
                reserve = env.task_state["cup_inner_radius_m"] + 2 * max(env.object_axes_m)
                advance = np.clip(distance - reserve - 0.6 * closing, 0.0, S1_MAX_LIFT_ADVANCE_M)
                if advance > 0:
                    target = target + advance * (plane @ direction)
                    kwargs["speed"] = max(0.20, kwargs.get("speed", cup.LIFT_SPEED_MPS))
                    self.trace.append(dict(event="advance_during_lift", time_s=self.state.time_s, distance_m=advance))
        reached = yield from super()._move(target, **kwargs)
        if self.cpu_recovery and reached and self.phase == "lift":
            hold = self._eef()
            for _ in range(round(0.55 / self.control_dt)):
                down = -self._table()[1][:, 2]
                axis = self._cup()[1][:, 2]
                cosine = axis @ down
                if cosine >= cup.MIN_INVERTED_COSINE or not self._pinched():
                    break
                cross = np.cross(axis, down)
                sine = np.linalg.norm(cross)
                angle = np.arctan2(sine, cosine)
                correction = Rotation.from_rotvec(cross * angle / max(sine, cup.NORM_EPS)).as_matrix()
                self.orientation = correction @ self._eef_rotation()
                yield self._command(hold, limit=0.012, rotation_limit=0.4)
        return reached

    def _lower_s1_hover(self, target, up):
        clearance = 2 * max(self.env.object_axes_m) + S1_HOVER_CLEARANCE_M
        return target + (clearance - cup.CAPTURE_LEGS[0][0]) * up

    def _retarget(self, target):
        if self._s1_short_reach and self.phase == "align":
            target = self._lower_s1_hover(target, self._table()[1][:, 2])
        return super()._retarget(target)

    def _realign_for_pinch(self):
        """Raise the open pads above the cup before completing an off-center grasp."""
        self.grip = -1.0
        self.trace.append(dict(event="realign_grasp", time_s=self.state.time_s))
        above_cup = False
        for _ in range(round(1.5 / self.control_dt)):
            target = self._grasp_target() + cup.PAD_SITE_OFFSET_M * self.orientation[:, 2]
            up = self._table()[1][:, 2]
            error = self._eef() - target
            height = error @ up
            lateral = np.linalg.norm(error - height * up)
            if -self._cup()[1][:, 2] @ up < cup.MIN_INVERTED_COSINE:
                return False
            if lateral < 0.01 and height >= PINCH_HOVER_M:
                above_cup = True
            if above_cup and lateral < 0.015 and abs(height) <= 0.01:
                return True
            if not above_cup or lateral > MAX_PINCH_ERROR_M:
                above_cup = False
                target += cup.NEAR_APPROACH_M * up
            yield self._track_pinch_on_table(target)
        return False

    def _track_pinch_on_table(self, target):
        data = self.bound_data
        body = self.env.table_body_id
        twist = body_origin_twist(self.env.sim.model._model, data, body)
        velocity = twist[3:] + np.cross(twist[:3], target - data.xpos[body])
        lag = self.controller.kd[:3] / self.controller.kp[:3]
        return self._command(target + lag * velocity, limit=0.05)

    def _capture_leg_complete(self, error, angle, clearance, index, conditions):
        if clearance <= cup.CAPTURE_PHASE_CLEARANCE_M:
            if index == 0 and self.cpu_recovery and self.scenario == "S3" and self.env.object_variant == "walnut_7":
                top, table = self._table()
                ball = self.bound_data.xpos[self.env.ball_body_id]
                offset = table[:, :2].T @ (ball - top)
                edge = np.min(self.env.arena.table_half_size[:2] - np.abs(offset))
                # Keep one descent controller for the full phase once the rim is aligned.
                self._orbital_capture_near_edge = edge < ORBITAL_EDGE_CAPTURE_MARGIN_M
            # The capture loop already checks enclosure, seal and support before opening.
            return False
        if angle >= np.radians(5):
            return False
        top, table = self._table()
        up = table[:, 2]
        ball = self.bound_data.xpos[self.env.ball_body_id]
        ball_top = (ball - top) @ up + self.env.object_support(up, sample=self.bound_data)
        if conditions["mouth_gap_min_m"] < ball_top:
            return False
        position, rotation = self._cup()
        rim = position + self.env.cup_height_m * rotation[:, 2]
        normals = WALL_NORMALS @ rotation[:, :2].T
        offset = ball - rim
        extent = self.env.object_support(normals, sample=self.bound_data)
        radius = self.env.task_state["cup_inner_radius_m"]
        widest_extent = np.max(extent)
        radial_clearance = radius - widest_extent
        # Keep space for lateral tracking during descent, including when the target nearly fills the rim.
        alignment_window = max(
            radial_clearance / 2, min(MIN_CAPTURE_ALIGNMENT_WINDOW_M, radial_clearance - cup.CAPTURE_TOLERANCE_M)
        )
        if self._s1_post_grasp_hover or index * self.control_dt >= HOVER_RETRY_S:
            # Descend before the rim loses vertical clearance if the full footprint fits.
            alignment_window = max(alignment_window, radial_clearance - HOVER_RETRY_RESERVE_M)
        return np.max(normals @ offset + extent) < widest_extent + alignment_window

    def _orbital_lead(self, table_velocity, up):
        previous = self._capture_velocity
        self._capture_velocity = table_velocity.copy()
        if previous is None:
            return np.zeros(3)
        acceleration = (table_velocity - previous) / self.control_dt
        previous_acceleration = self._capture_acceleration
        self._capture_acceleration = acceleration
        if previous_acceleration is not None:
            acceleration = acceleration + 0.5 * (acceleration - previous_acceleration)
        tangent = acceleration - (acceleration @ up) * up
        return np.clip(tangent / self.controller.kp[:3], -0.023, 0.023)

    def _capture_action(self, desired, cup_position, speed, *, table_stationary=False):
        env, data = self.env, self.bound_data
        model = env.sim.model._model
        top, table = self._table()
        up = table[:, 2]
        ball = data.xpos[env.ball_body_id]
        low_hover = self._s1_short_reach and self.phase == "align"
        if low_hover:
            desired = self._lower_s1_hover(desired, up)
        s1_ping_pong = self.cpu_recovery and self.scenario == "S1" and env.object_variant == "ping_pong"
        if s1_ping_pong and self.phase == "capture":
            conditions = env.get_metrics()["success"]["subconditions"]
            if not conditions["ball_fully_inside"]:
                rotation = data.xmat[env.cup_body_id].reshape(3, 3)
                rim = cup_position + env.cup_height_m * rotation[:, 2]
                normals = WALL_NORMALS @ rotation[:, :2].T
                extent = env.object_support(normals, sample=data)
                if np.max(normals @ (ball - rim) + extent) > env.task_state["cup_inner_radius_m"] - 0.003:
                    # Keep the rim above the ball until lateral tracking catches up.
                    clearance = (ball - top) @ up + env.object_support(up, sample=data) + 0.006
                    desired = desired + max(0.0, env.cup_height_m + clearance - (desired - top) @ up) * up
                    speed = max(speed, 0.12)
        ball_velocity = body_origin_twist(model, data, env.ball_body_id)[3:]
        table_twist = body_origin_twist(model, data, env.table_body_id)
        if self._orbital_tracking:
            desired = desired + self._orbital_lead(table_twist[3:], up)
        omega = table_twist[:3]
        up_rate = np.cross(omega, up)
        top_velocity = table_twist[3:] + np.cross(omega, top - data.xpos[env.table_body_id])
        if table_stationary:
            velocity = top_velocity + np.cross(omega, cup_position - top)
        else:
            # Differentiate the measured ball projection onto the moving tabletop.
            height_rate = (top_velocity - ball_velocity) @ up - (ball - top) @ up_rate
            velocity = ball_velocity + up * height_rate + up_rate * ((desired - ball) @ up)
        tilt_rate = np.cross(up, up_rate)
        velocity += np.cross(tilt_rate, self._eef() - cup_position)

        # A sealed cup can still let the target roll off the table if its mouth overhangs.
        radius = env.task_state["cup_inner_radius_m"]
        plane = table[:, :2]
        xy = plane.T @ (ball - top)
        # Reserve one control interval for the arm to react to outward motion.
        tracking_margin = cup.APPROACH_SPEED_MPS * self.control_dt
        interior = env.arena.table_half_size[:2] - radius - cup.CAPTURE_TOLERANCE_M - tracking_margin
        shift = np.clip(xy, -interior, interior) - xy
        distance = np.linalg.norm(shift)
        if distance > 0.0:
            height = (ball - top) @ up
            cavity = ASSET_FLOOR_RADIUS_M * radius / ASSET_INNER_RADIUS_M
            cavity += CAVITY_SLOPE * (env.cup_height_m - env.cup_bottom_m - height)
            rotation = data.xmat[env.cup_body_id].reshape(3, 3)
            extent = env.object_support(WALL_PLANES @ rotation.T, sample=data).max()
            fraction = np.clip((cavity - extent - 0.002) / distance, 0.0, 1.0)
            correction = plane @ (fraction * shift)
            desired = desired + correction
            relative = plane.T @ (ball_velocity - top_velocity - np.cross(omega, ball - top))
            velocity += np.cross(omega, correction) - plane @ (fraction * relative * (shift != 0.0))

        error = desired - cup_position
        lag = self.controller.kd / self.controller.kp
        if self.phase == "align":
            speed = cup.APPROACH_SPEED_MPS
        else:
            # Approach quickly from the hover pose and retain the seating speed near the table.
            speed += np.clip((-error @ up - 0.012) / cup.CAPTURE_RESPONSE_S, 0.0, 0.065)
        if self.phase == "capture" and (self._orbital_capture_near_edge or self._orbital_nominal_pinch):
            # Preserve lateral tracking authority while using the vertical speed budget for descent.
            vertical = error @ up
            lateral = error - vertical * up
            lateral_budget = cup.APPROACH_SPEED_MPS * cup.CAPTURE_RESPONSE_S
            vertical_budget = speed * cup.CAPTURE_RESPONSE_S
            delta = lateral * min(1, lateral_budget / max(np.linalg.norm(lateral), cup.NORM_EPS))
            delta += np.clip(vertical, -vertical_budget, vertical_budget) * up
        else:
            delta = error * min(1, speed * cup.CAPTURE_RESPONSE_S / max(np.linalg.norm(error), cup.NORM_EPS))
        self.orientation = Rotation.from_rotvec(lag[3:] * tilt_rate).as_matrix() @ self.orientation
        wrist = self._eef()
        target = wrist + delta + lag[:3] * velocity
        if low_hover:
            target = self._protect_s1_hover(target, wrist, cup_position, ball, top, table)
        return self._command(target, limit=0.05, rotation_limit=0.6)

    def _protect_s1_hover(self, target, wrist, cup_position, ball, top, table):
        env, data = self.env, self.bound_data
        plane, up = table[:, :2], table[:, 2]
        rotation = data.xmat[env.cup_body_id].reshape(3, 3)
        rim = cup_position + env.cup_height_m * rotation[:, 2]
        offset = plane.T @ (ball - rim)
        distance = np.linalg.norm(offset)
        relative = self._table_relative_velocity(env.ball_body_id) - self._table_relative_velocity(env.cup_body_id)
        separation = min(distance, np.linalg.norm(offset + self.control_dt * (plane.T @ relative)))
        reach = env.task_state["cup_inner_radius_m"] + max(env.object_axes_m)
        if separation >= reach + 0.020:
            return target
        conditions = env.get_metrics()["success"]["subconditions"]
        ball_top = (ball - top) @ up + env.object_support(up, sample=data)
        clearance = conditions["mouth_gap_min_m"] - ball_top
        needed = 0.012 + self.control_dt * max(0.0, relative @ up)
        lift = max(0.0, needed - clearance - (target - wrist) @ up)
        if lift == 0:
            return target
        target = target + lift * up
        if clearance < 0.006 and distance > 0:
            toward_ball = plane @ (offset / distance)
            target -= max(0.0, (target - wrist) @ toward_ball) * toward_ball
        self.trace.append(dict(event="protect_tracking_clearance", time_s=self.state.time_s, correction_m=lift))
        return target

    def _withdraw_targets(self):
        target, budget = next(super()._withdraw_targets())
        vertical_steps = round(2.0 / self.control_dt)
        if self._edge_release and not self._touching_cup():
            conditions = self.env.get_metrics()["success"]["subconditions"]
            if conditions["cup_sealed"] and conditions["supported"]:
                diagonal = self._diagonal_withdrawal_target()
                first_steps = round(1.2 / self.control_dt)
                yield diagonal, first_steps
                yield target, vertical_steps
                yield diagonal, budget - vertical_steps - first_steps
                return
        yield target, vertical_steps
        yield self._diagonal_withdrawal_target(), budget - vertical_steps

    def _diagonal_withdrawal_target(self):
        # At full extension the vertical retreat can stall. Once the pads are
        # clear, retract toward the robot with a reachable, elevated waypoint.
        position = self._cup()[0]
        up = self._table()[1][:, 2]
        inward = self.base_world - position
        inward -= (inward @ up) * up
        inward /= max(np.linalg.norm(inward), cup.NORM_EPS)
        return position + RELEASE_DISTANCE_M * (inward + up)

    def _verify_action(self, withdrawal_target):
        if self.cpu_recovery and self.scenario in ("S2", "S3"):
            conditions = self.env.get_metrics()["success"]["subconditions"]
            if conditions["cup_sealed"] and conditions["supported"] and not self._touching_cup():
                position, _ = self._cup()
                eef = self._eef()
                up = self._table()[1][:, 2]
                offset = eef - position
                if np.linalg.norm(offset) < RELEASE_DISTANCE_M + 0.025 and offset @ up >= 0.10:
                    # Retract incrementally at the current safe height when the original waypoint stalls.
                    inward = self.base_world - eef
                    inward -= (inward @ up) * up
                    distance = np.linalg.norm(inward)
                    if distance > 0.06:
                        target = eef + 0.06 * inward / distance
                        if self._retarget(target):
                            self._verification_target = target
                            yield self._command(target, limit=cup.WITHDRAW_COMMAND_LIMIT_M)
                            return
        if self._verification_target is None:
            position = self._cup()[0]
            offset = self._eef() - position
            keep_height = self.cpu_recovery and (
                self.scenario == "S1" or (self.scenario == "S3" and self.env.object_variant == "walnut_7")
            )
            clearance = RELEASE_DISTANCE_M + (0.04 if keep_height else 0.0)
            if np.linalg.norm(offset) < clearance:
                # Maintain clearance when the arm stalls near the top of its workspace.
                up = self._table()[1][:, 2]
                inward = self.base_world - position
                inward -= (inward @ up) * up
                inward /= max(np.linalg.norm(inward), cup.NORM_EPS)
                # Maintain vertical clearance when the moving table can close the release gap.
                height = max(0.13, offset @ up) if keep_height else 0.13
                target = position + (RELEASE_DISTANCE_M + 0.04) * inward + height * up
                if self._retarget(target):
                    self._verification_target = target
                    self.trace.append(dict(event="restore_release_clearance", time_s=self.state.time_s))
        target = withdrawal_target if self._verification_target is None else self._verification_target
        yield self._command(target, limit=cup.WITHDRAW_COMMAND_LIMIT_M)

    def _verify_capture(self, withdrawal_target):
        yield from super()._verify_capture(withdrawal_target)
        if not self.cpu_recovery or self.scenario != "S4" or not self.abort_requested:
            return
        metrics = self.env.get_metrics()
        conditions = metrics["success"]["subconditions"]
        if (
            metrics["task_rule_violation"]
            or not conditions["released"]
            or conditions["radial_margin_m"] < -0.002
            or conditions["mouth_gap_max_m"] > 0.008
            or conditions["inverted_cosine"] < cup.MIN_INVERTED_COSINE
        ):
            return
        # A strike can interrupt the hold while the target remains beneath the released cup.
        self.abort_requested = False
        self.failure_reason = None
        self.trace.append(dict(event="wait_for_press_seal", time_s=self.state.time_s))
        budget = round(2.75 / self.control_dt)
        hold_steps = round(cup.HOLD_DURATION_S / self.control_dt)
        previous_hold_s = 0.0
        for index in range(budget + hold_steps):
            if index >= budget:
                hold_s = conditions["hold_elapsed_s"]
                if hold_s <= previous_hold_s or self.env.object_variant != "walnut_7":
                    break
                previous_hold_s = hold_s
            yield from self._verify_action(withdrawal_target)
            metrics = self.env.get_metrics()
            success = metrics["success"]
            if success["passed"]:
                self.verified = True
                self.phase = "done"
                return
            conditions = success["subconditions"]
            if (
                metrics["task_rule_violation"]
                or conditions["radial_margin_m"] < -0.002
                or conditions["inverted_cosine"] < cup.MIN_INVERTED_COSINE
            ):
                break
        self._fail("capture did not remain sealed after withdrawal")

    @property
    def withdraw_command_limit_m(self):
        # Clear the release distance promptly once the open fingers have separated.
        return cup.WITHDRAW_COMMAND_LIMIT_M if self._touching_cup() else 0.04

    def _settle_for_release(self, *, allow_ball_motion=False, lower_rim=False):
        env, data = self.env, self.bound_data
        model = env.sim.model._model
        seating_offset = -0.0006 if lower_rim else 0.0002
        seating_gap = 0.0007 if lower_rim else 0.0015
        anchor = None
        if self._orbital_tracking or allow_ball_motion:
            top, table = self._table()
            anchor = table.T @ (self._cup()[0] - top)
            anchor[2] = env.cup_height_m + seating_offset
        stable = 0
        for _ in range(round(1.0 / self.control_dt)):
            top, table = self._table()
            up = table[:, 2]
            ball = data.xpos[env.ball_body_id]
            position, rotation = self._cup()
            conditions = env.get_metrics()["success"]["subconditions"]
            omega, table_velocity = np.split(body_origin_twist(model, data, env.table_body_id), 2)
            table_velocity += np.cross(omega, ball - data.xpos[env.table_body_id])
            ball_velocity = body_origin_twist(model, data, env.ball_body_id)[3:] - table_velocity
            cup_omega = body_origin_twist(model, data, env.cup_body_id)[:3] - omega
            seated = all(conditions[key] for key in ("ball_fully_inside", "cup_sealed", "supported"))
            seated &= conditions["mouth_gap_max_m"] < seating_gap and np.linalg.norm(cup_omega) < 0.16
            slow = np.linalg.norm(table[:, :2].T @ ball_velocity) < 0.05
            stable = stable + 1 if seated and (slow or allow_ball_motion) else 0
            if stable >= 3 or not self._pinched():
                return
            correction = Rotation.from_rotvec(np.cross(rotation[:, 2], -up)).as_matrix()
            self.orientation = correction @ self._eef_rotation()
            if anchor is not None and conditions["radial_margin_m"] >= 0.004:
                # Hold the cup in the table frame while the target has room beneath it.
                yield self._capture_action(top + table @ anchor, position, 0.1, table_stationary=True)
            else:
                desired = ball + (env.cup_height_m - (ball - top) @ up + seating_offset) * up
                yield self._capture_action(desired, position, 0.1)

    def _s2_follow_sliding(self):
        if not self.cpu_recovery or self.scenario != "S2":
            return False
        if self.env.object_variant == "tennis_ball":
            slide = self._table()[1][:, :2].T @ self._table_relative_velocity(self.env.cup_body_id)
            travel = np.linalg.norm(slide) * self.control_dt
            # Keep the short withdrawal if a strike exceeds the lateral tracking range.
            if not RELEASE_JAW_MARGIN_M < travel <= RELEASE_TRACKING_DRIFT_M:
                return False
            # Chasing the cup can lift its rim when the ball is already against the wall.
            conditions = self.env.get_metrics()["success"]["subconditions"]
            return conditions["radial_margin_m"] >= 0.0005
        return self.env.object_variant in ("ping_pong", "walnut_7")

    def _open_edge_cup(self, top, table, cup_height):
        env, data = self.env, self.bound_data
        local = table.T @ (self._eef() - top)
        opening_required = self.state.opening() + RELEASE_JAW_MARGIN_M
        frame = table.T @ self._eef_rotation()
        model, body = env.sim.model._model, env.table_body_id
        lag = self.controller.kd / self.controller.kp
        self.grip = -1.0
        for _ in range(cup.OPEN_STEPS + round(0.4 / self.control_dt)):
            top, table = self._table()
            if self.state.opening() >= opening_required and not self._touching_cup():
                if (self._eef() - self._cup()[0]) @ table[:, 2] >= 0.032:
                    return
                local[2] = cup_height + 0.045
            target = top + table @ local
            omega, velocity = np.split(body_origin_twist(model, data, body), 2)
            velocity += np.cross(omega, target - data.xpos[body])
            self.orientation = Rotation.from_rotvec(lag[3:] * omega).as_matrix() @ table @ frame
            yield self._command(target + lag[:3] * velocity, limit=0.05, rotation_limit=0.6)

    def _walnut_ready_to_open(self):
        env = self.env
        conditions = env.get_metrics()["success"]["subconditions"]
        if not all(conditions[key] for key in ("ball_fully_inside", "cup_sealed", "supported")):
            return False
        if conditions["mouth_gap_max_m"] >= 0.001:
            return False
        top, table = self._table()
        plane = table[:, :2]
        offset = plane.T @ (self._cup()[0] - top)
        edge = np.min(env.arena.table_half_size[:2] - np.abs(offset))
        relative = self._table_relative_velocity(env.cup_body_id) - self._table_relative_velocity(env.ball_body_id)
        slip = np.linalg.norm(plane.T @ relative) * self.control_dt
        return edge > env.task_state["cup_inner_radius_m"] + 0.020 and slip <= RELEASE_TRACKING_DRIFT_M / 3

    def _open_cup(self):
        self._edge_release = False
        env = self.env
        use_walnut_bounce_retreat = False
        if self.cpu_recovery and self.scenario == "S2" and env.object_variant == "walnut_7":
            top, table = self._table()
            offset = table.T @ (self._cup()[0] - top)
            edge = np.min(env.arena.table_half_size[:2] - np.abs(offset[:2]))
            slide = np.linalg.norm(table[:, :2].T @ self._table_relative_velocity(env.cup_body_id)) * self.control_dt
            # Maintain cup tracking when a strike can carry it across an opening jaw.
            use_walnut_bounce_retreat = slide <= RELEASE_TRACKING_DRIFT_M
            if (
                edge < env.task_state["cup_inner_radius_m"] + 2 * RELEASE_JAW_MARGIN_M
                and slide > 2 * RELEASE_JAW_MARGIN_M
                and not self._touching_cup()
            ):
                self._edge_release = True
                self.trace.append(dict(event="release_after_jaw_clearance", time_s=self.state.time_s))
                yield from self._open_edge_cup(top, table, offset[2])
                return
        s2_release = self._s2_follow_sliding()
        s2_ping_pong = s2_release and self.env.object_variant == "ping_pong"
        s4_release = self.cpu_recovery and self.scenario == "S4"
        orbiting_walnut = self.cpu_recovery and self.scenario == "S3" and self.env.object_variant == "walnut_7"
        press_walnut = s4_release and self.env.object_variant == "walnut_7"
        rising_walnut = (
            press_walnut and self._table_relative_velocity(self.env.cup_body_id) @ self._table()[1][:, 2] > 0.0
        )
        shallow_walnut_capture = (
            orbiting_walnut
            and not self._orbital_tracking
            and self.env.get_metrics()["success"]["subconditions"]["radial_margin_m"] < 0.004
        )
        lower_rim = False
        if orbiting_walnut:
            top, table = self._table()
            ball_motion = table[:, :2].T @ self._table_relative_velocity(self.env.ball_body_id)
            if np.linalg.norm(ball_motion) > 0.08:
                offset = table[:, :2].T @ (self._cup()[0] - top)
                margins = self.env.arena.table_half_size[:2] - np.abs(offset)
                nearest_edge = np.argmin(margins)
                moving_inboard = ball_motion[nearest_edge] * np.sign(offset[nearest_edge]) < -0.08
                direct_inboard = not self.approach_offsets_m and moving_inboard
                lower_rim = (not self._orbital_capture_near_edge or direct_inboard) and (
                    margins[nearest_edge] > self.env.task_state["cup_inner_radius_m"] + 0.012
                )
        tight_tennis_capture = (
            self.cpu_recovery
            and self.scenario == "S1"
            and self.env.object_variant == "tennis_ball"
            and self.env.get_metrics()["success"]["subconditions"]["radial_margin_m"] < 0.0015
        )
        if self.cpu_recovery and self.scenario == "S3" and self.env.object_variant == "tennis_ball":
            conditions = self.env.get_metrics()["success"]["subconditions"]
            top, table = self._table()
            offset = table[:, :2].T @ (self._cup()[0] - top)
            edge = np.min(self.env.arena.table_half_size[:2] - np.abs(offset))
            lower_rim = (
                conditions["radial_margin_m"] < 0.0015 and edge > self.env.task_state["cup_inner_radius_m"] + 0.012
            )
        settle = lower_rim or s2_ping_pong or self._orbital_tracking or shallow_walnut_capture or tight_tennis_capture
        settle |= (s2_release or rising_walnut) and (
            np.linalg.norm(self._table()[1][:, :2].T @ self._table_relative_velocity(self.env.ball_body_id)) < 0.05
        )
        if settle and orbiting_walnut and self._walnut_ready_to_open():
            # Additional settling can drag an already sealed cup toward the edge.
            settle = False
            self.trace.append(dict(event="open_seated_inboard_cup", time_s=self.state.time_s))
        if settle and self.cpu_recovery and self.scenario == "S3" and env.object_variant == "ping_pong":
            conditions = env.get_metrics()["success"]["subconditions"]
            if conditions["cup_sealed"] and conditions["supported"] and conditions["radial_margin_m"] >= 0.010:
                plane = self._table()[1][:, :2]
                offset = plane.T @ (self._eef() - self._cup()[0])
                if np.linalg.norm(offset) >= RELEASE_TRACKING_DRIFT_M:
                    # An off-center wrist can pull a seated cup off the table as it settles.
                    settle = False
                    self.trace.append(dict(event="release_already_seated", time_s=self.state.time_s))
        if settle:
            yield from self._settle_for_release(allow_ball_motion=s2_ping_pong, lower_rim=lower_rim)
        # Open while following the support. A world-fixed hold can drag the seated cup.
        top, table = self._table()
        local = table.T @ (self._eef() - top)
        frame = table.T @ self._eef_rotation()
        track_sliding = s2_release or s4_release or orbiting_walnut
        adapt_release = s4_release and self.env.object_variant == "ping_pong"
        watch_release_bounce = s2_ping_pong or use_walnut_bounce_retreat or press_walnut
        bounce_gap = 0.010 if press_walnut else 0.008 if watch_release_bounce else 0.004
        opening_margin = 0.010 if orbiting_walnut else RELEASE_JAW_MARGIN_M
        minimum_opening = self.state.opening() + opening_margin if track_sliding else None
        max_clearance = 0.065 if track_sliding else cup.GRASP_CLEARANCE_M
        steps = cup.OPEN_STEPS + (round(0.6 / self.control_dt) if track_sliding else 0)
        self.grip = -1.0
        clearance = 0.0
        for index in range(steps):
            if track_sliding and (watch_release_bounce or (adapt_release and index == 1)):
                gap = self.env.get_metrics()["success"]["subconditions"]["mouth_gap_max_m"]
                if gap > bounce_gap:
                    # Keep the retreat aligned with the tabletop while the cup bounces.
                    track_sliding = False
                    max_clearance = cup.GRASP_CLEARANCE_M
                    self.trace.append(dict(event="release_cup_bounce", time_s=self.state.time_s, gap_m=gap))
            if not track_sliding and index == cup.OPEN_STEPS:
                break
            top, table = self._table()
            up = table[:, 2]
            touching = (track_sliding or clearance == 0.0) and self._touching_cup()
            wide_enough = follow_sliding = False
            if track_sliding:
                opening = self.state.opening()
                wide_enough = opening >= minimum_opening
                if wide_enough and not touching and (self._eef() - self._cup()[0]) @ up >= 0.032:
                    return
                follow_sliding = opening > minimum_opening - 0.004 or not touching
            if clearance > 0.0 or not touching:
                # Lift once the opening fingers can no longer drag the seated cup.
                speed = 0.24 if wide_enough else cup.DESCEND_SPEED_MPS
                clearance = min(max_clearance, clearance + self.control_dt * speed)
            target = top + table @ local + clearance * up
            body = self.env.table_body_id
            twist = body_origin_twist(self.env.sim.model._model, self.bound_data, body)
            velocity = twist[3:] + np.cross(twist[:3], target - self.bound_data.xpos[body])
            if follow_sliding or (not track_sliding and clearance > 0.0):
                plane = table[:, :2]
                if orbiting_walnut:
                    # Recenter where the cup can cross a jaw and retain the transverse path.
                    closing_axis = plane @ frame[:2, 0]
                    plane = (closing_axis / max(np.linalg.norm(closing_axis), cup.NORM_EPS))[:, None]
                slide = plane.T @ (self._cup()[0] - target)
                if follow_sliding or np.linalg.norm(slide) > RELEASE_TRACKING_DRIFT_M:
                    # A sliding cup can cross the opening fingers before they lift clear.
                    target += plane @ slide
                    cup_twist = body_origin_twist(self.env.sim.model._model, self.bound_data, self.env.cup_body_id)
                    velocity += plane @ (plane.T @ (cup_twist[3:] - velocity))
            lag = self.controller.kd / self.controller.kp
            self.orientation = Rotation.from_rotvec(lag[3:] * twist[:3]).as_matrix() @ table @ frame
            target += lag[:3] * velocity
            if self._orbital_tracking or orbiting_walnut:
                lead = self._orbital_lead(twist[3:], up)
                if self._orbital_tracking or touching:
                    target += lead
            yield self._command(target, limit=0.05, rotation_limit=0.6)

    def _task_diagnostics(self):
        return dict(super()._task_diagnostics(), gate=self.gate, epoch=self.epoch, forecast_calls=self.forecast_calls)


class MJWarpCupTrapFutureOracle(MJWarpHostSync, CupTrapFutureOracle):
    """Replay on CUDA and consume cup contact evidence from the executed substeps."""

    cpu_recovery = False
    finish_active_release_hold = False

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.forecaster = MJWarpForecaster(self.batch, self.binding, horizon_s=FORECAST_S)
        self.forecaster.permission = lambda: self.gate == "free"
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            if self.gate == "free":
                touched = np.flatnonzero(self.batch.contact_history & 2)
                if len(touched):
                    self._influence(self.env._physics_step_index - self.batch.steps + touched[0])

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)

    def _close_task(self):
        super()._close_task()
        if getattr(self, "forecaster", None) is not None:
            self.forecaster.permission = lambda: False
            self.forecaster = None

    def _pinched(self):
        return self.batch.contact_history[-1] & 12 == 12

    def _touching_cup(self):
        return bool(self.batch.contact_history[-1] & 16)

    def _passive_future(self):
        tick = int(self.batch.tick.numpy()[0])
        if tick != self.env._physics_step_index or tick != self.batch.policy_step * self.batch.steps:
            raise RuntimeError("cup forecast requires a synchronized CUDA control boundary")
        return self.forecaster.forecast(epoch=self.epoch)
