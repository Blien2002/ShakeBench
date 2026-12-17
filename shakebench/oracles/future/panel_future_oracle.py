"""Intercept an articulated panel control under vibration, then operate it in the live panel frame."""

import mujoco
import numpy as np

from shakebench.oracles.future.arrival import blend
from shakebench.oracles.future.base import ContactPlan, MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, body_origin_twist, certified_cpu_forecast
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary import panel_oracle as panel
from shakebench.oracles.ordinary.control import held_osc_displacement, wrench_to_pose_delta
from shakebench.oracles.ordinary.kinematics import (
    IK_MARGIN_MIN_RAD,
    _ArmKinematics,
    _frame,
    _rotation,
    _slerp,
    _turn_angle,
    _unit,
)
from shakebench.oracles.ordinary.motion import CLOSE, OPEN

FORECAST_HORIZON_S = 0.8
MAX_ARRIVAL_FORECASTS = 5
KNOB_PUSH_HEIGHT_M = 0.004
KNOB_PUSH_STANDOFF_M = 0.003
KNOB_PUSH_TRAVEL_M = 0.008
KNOB_INITIAL_STALL_STEPS = 45
KNOB_PROGRESS_STALL_STEPS = 28
MAX_OPERATION_RECOVERIES = 4
EXTRA_KNOB_RECOVERIES = 2
KNOB_CONTACT_GRACE_STEPS = 6
KNOB_ENDPOINT_SPEED_RAD_S = 0.65
KNOB_ENDPOINT_STEADY_STEPS = 3
KNOB_GRASP_STALL_STEPS = 36
KNOB_PROGRESS_RAD = 0.09
KNOB_TURN_STALL_STEPS = 30
LEVER_TIP_OFFSET_M = 0.004
LEVER_STANDOFF_M = 0.012
LEVER_STROKE_M = 0.012
LEVER_DOWN_PUSH_SPEED_MPS = 0.065
ARRIVAL_RETRY_INTERVAL_S = 0.30
LEVER_SWEEP_ATTEMPTS = 3
LEVER_BUTTON_CLEARANCE_SHIFT_M = 0.006


class PanelFutureOracle(ShakeBenchFutureOracle, panel.PanelOracle):
    """Time the final descent to a control. The environment latches each released step."""

    requires_static = False
    require_control_step = True

    def _run(self):
        # One terminal policy failure can leave several seconds of legal interaction.
        # Recenter through OSC before conceding a clear but displaced control.
        for recovery in range(3):
            yield from self._run_operations()
            if recovery == 2 or not self.abort_requested or self.env.get_metrics()["task_rule_violation"]:
                return
            if self.failure_reason not in {
                "no_reachable_plan",
                "knob_endpoint_not_reached",
                "recovery_retreat_stalled",
                "retreat_stalled",
                "toggle_target_not_reached",
            }:
                return
            reason = self.failure_reason
            self.abort_requested = False
            self.failure_reason = None
            self.orientation = self._eef_rotation()
            self.transition("recenter_for_retry", reason=reason)
            if self.binding.contact(self.env.sim.data._data, tolerance=0.002):
                normal = self.env.sim.data._data.xaxis[self.env.panel_joint_ids["button"]].copy()
                yield from self._retreat_leg(0.05 * normal)
            if reason in {"no_reachable_plan", "retreat_stalled", "recovery_retreat_stalled"}:
                yield from self._bend_elbow(recenter=True)
            self.knob_attempts = 0
            self.last_resort_pinch = reason == "knob_endpoint_not_reached"

    def _run_operations(self):
        steps = self.env.task_state["steps"]
        recovered = {}
        waits = {}
        while True:
            yield from super()._run()
            metrics = self.env.get_metrics()
            completed = metrics["completed_steps"]
            reason = self.failure_reason
            if completed >= len(steps) or metrics["task_rule_violation"]:
                return
            if (
                reason == "no_reachable_plan"
                and waits.get(completed, 0) == 0
                and not self.binding.contact(self.env.sim.data._data, tolerance=0.002)
            ):
                waits[completed] = 1
                self.abort_requested = False
                self.failure_reason = None
                self.transition("bend_elbow", task_step=steps[completed])
                yield from self._bend_elbow()
                continue
            if reason == "no_reachable_plan" and waits.get(completed, 0) < 4 and not self._touched():
                # A displaced panel can move back inside the arm workspace during the next deck cycle.
                waits[completed] = waits.get(completed, 0) + 1
                self.abort_requested = False
                self.failure_reason = None
                self.transition("wait_for_reach", task_step=steps[completed])
                self.orientation = self._eef_rotation()
                for _ in range(4):
                    yield self._command(self._eef())
                continue
            max_recoveries = MAX_OPERATION_RECOVERIES
            if panel.STEP_CONTROL[steps[completed]] == "knob":
                max_recoveries += EXTRA_KNOB_RECOVERIES
            if (
                recovered.get(completed, 0) >= max_recoveries
                or reason not in {"step_not_latched", "toggle_target_not_reached", "knob_endpoint_not_reached"}
                or steps[completed] == "press"
            ):
                return
            recovered[completed] = recovered.get(completed, 0) + 1
            self.abort_requested = False
            self.failure_reason = None
            self.transition("recover_operation", reason=reason)
            if reason != "step_not_latched":
                self.orientation = self._eef_rotation()
                normal = self.env.sim.data._data.xaxis[self.env.panel_joint_ids["button"]].copy()
                if not (yield from self._retreat_leg(panel.RETREAT_DISTANCE_M * normal)):
                    self._stop("recovery_retreat_stalled")
                    return

    def _bend_elbow(self, *, recenter=False):
        """Leave the extended elbow branch using only the normal seven-dimensional action."""
        ctrl = self.controller
        rest = np.asarray(self.env.geometry_profile["initial_joint_qpos_rad"])
        # A Cartesian retreat can straighten an already extended elbow. Weight its acceleration
        # in the map from the six OSC command axes to the seven arm joints during recovery.
        weights = np.array([1, 1, 1, 4, 1, 1, 1])
        scale = self.state.action_scale
        for tick in range(44):
            settled = np.max(np.abs(ctrl.joint_pos - rest)) < 0.20 if recenter else ctrl.joint_pos[3] < -1.2
            if tick > 5 and settled:
                break
            if self.binding.contact(self.env.sim.data._data, tolerance=0.002):
                break
            jacobian = ctrl.J_full
            joint_mobility = np.linalg.solve(ctrl.mass_matrix, jacobian.T)
            mobility = jacobian @ joint_mobility
            zero = np.zeros((3, 3))
            inertia = np.block([[np.linalg.pinv(mobility[:3, :3]), zero], [zero, np.linalg.pinv(mobility[3:, 3:])]])
            response = joint_mobility @ inertia
            desired = np.clip(5 * (rest - ctrl.joint_pos) - 4 * ctrl.joint_vel, -6, 6)
            velocity = np.r_[ctrl.ref_pos_vel, ctrl.ref_ori_vel]
            command_map = response * (ctrl.kp * scale)
            action = np.linalg.lstsq(
                np.vstack((weights[:, None] * command_map, 0.6 * np.eye(6))),
                np.r_[weights * (desired + response @ (ctrl.kd * velocity)), np.zeros(6)],
                rcond=None,
            )[0]
            bias = np.clip(action, -1, 1) * scale
            yield self.motion.mapper.action(bias[:3], bias[3:], CLOSE, rotation_limit=0.9, acceleration_scale=20.0)

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self.binding = PassiveBinding(env)
        self.binding.body_ids = [
            env.panel_body_id,
            *env.sim.model._model.jnt_bodyid[list(env.panel_joint_ids.values())],
        ]
        self.control_index = {kind: i for i, kind in enumerate(env.panel_joint_ids, 1)}
        self.epoch = 0
        self.gate = "controlled" if self.binding.contact(env.sim.data._data) else "free"
        self.prediction = self.arrival = self.operation_frame = None
        self.last_near_tick = -np.inf
        self.bound_data = env.sim.data._data
        self.forecast_calls = 0
        self.previous_twist = None
        self.failed_push_side = None
        self.lever_misses = 0
        self.last_resort_pinch = False
        self.gravity_assisted = False
        self.push_advances = []
        self.last_pinch_sign = None
        self.knob_attempts = 0
        self.finger_collisions = [
            g
            for g in self.gripper_geom_ids
            if "_finger" in env.sim.model.geom_id2name(g) and env.sim.model.geom_id2name(g).endswith("_collision")
        ]
        self.recent_support_velocities = []
        self.rocking_support = False
        self.knob_push_force = None
        self.hinge_velocity = np.zeros(3)
        self.planar_motion = False
        self.multiaxis_motion = False
        self.straddling = False
        self.support_body = env.sim.model.body_name2id(env.worktable_body_name)
        data = env.sim.data._data
        table_normal = data.xmat[self.support_body].reshape(3, 3)[:, 2]
        self.rest_height = table_normal @ (data.xpos[env.panel_body_id] - data.xpos[self.support_body])
        self.rest_up = data.xmat[env.panel_body_id].reshape(3, 3).T @ table_normal
        self._bind_physics()

    def _bind_physics(self):
        def observe(time_s, policy_step=False):
            if self.binding.contact(self.bound_data, tolerance=0.002):
                self.last_near_tick = self.env._physics_step_index
                if self.gate == "free" and self.binding.contact(self.bound_data):
                    self._influence(self.last_near_tick)

        self._observe_physics(observe)

    def _influence(self, tick):
        self.gate = "controlled"
        self.prediction = self.arrival = self.motion.hold_target = None
        self.motion.mapper.linear_delta.fill(0)
        self.motion.mapper.angular_delta.fill(0)
        self.previous_twist = None
        self._log("influence", tick=tick, epoch=self.epoch)

    def _passive_future(self):
        return certified_cpu_forecast(self.env, self.binding, round(FORECAST_HORIZON_S / self.control_dt), self.epoch)

    def _close_task(self):
        self.prediction = self.arrival = self.operation_frame = None
        if getattr(self, "forecaster", None) is not None:
            self.forecaster.permission = lambda: False
            self.forecaster = None
        super()._close_task()

    def _check_clock(self):
        if self.env.timestep < self.expected_timestep - 1 or self.env.sim.data._data is not self.bound_data:
            self.reset()

    def _prepare_action(self, observation, *, time_s):
        self._check_clock()
        super()._prepare_action(observation, time_s=time_s)

    def forecast(self):
        self._require_open()
        self._check_clock()
        env = self.env
        if env._physics_step_index != env.timestep * env._control_steps:
            raise RuntimeError("panel forecast requires a synchronized control boundary")
        if self.gate != "free" or self.binding.contact(env.sim.data._data):
            raise RuntimeError("panel forecast requires separation from the panel and its supports")
        future = self._passive_future()
        self.forecast_calls += 1
        self._log(
            "forecast",
            epoch=self.epoch,
            source=future.source_hash,
            start_s=future.times[0],
            end_s=future.times[-1],
            reason=future.stop_reason,
        )
        return future

    def _frame(self, index):
        data = self.env.sim.data._data
        body = self.binding.body_ids[index]
        return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def _matches(self, future):
        index = int(np.argmin(abs(future.times - self.state.time_s)))
        ids = self.binding.body_ids
        data = self.env.sim.data._data
        distance, angle = pose_replay_error(
            future.positions[index], future.rotations[index], data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3)
        )
        return (
            future.epoch == self.epoch
            and abs(future.times[index] - self.state.time_s) < 1e-5
            and distance <= REPLAY_POSITION_TOLERANCE_M
            and angle <= REPLAY_ROTATION_TOLERANCE_RAD
        )

    def _housing_tipping(self):
        """Unload a dial stroke when the free case starts lifting or tipping off its support."""
        env = self.env
        model, data = env.sim.model._model, env.sim.data._data
        table, case = self.support_body, env.panel_body_id
        table_up = data.xmat[table].reshape(3, 3)[:, 2]
        case_up = data.xmat[case].reshape(3, 3) @ self.rest_up
        offset = data.xpos[case] - data.xpos[table]
        height = table_up @ offset - self.rest_height
        support = body_origin_twist(model, data, table)
        relative = body_origin_twist(model, data, case) - support
        vertical_rate = (relative[3:] - np.cross(support[:3], offset)) @ table_up
        alignment_rate = np.cross(relative[:3], case_up) @ table_up
        alignment = case_up @ table_up
        # A small parallel hop can settle on the table. Unload before a tilted
        # case lands on an edge and its impact can actuate the button.
        return (height > 0.004 and vertical_rate > 0.095 and alignment < 0.997) or (
            alignment < 0.99 and alignment_rate < -0.2
        )

    def _control_clearance(self, controls, limit):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        return min(
            mujoco.mj_geomDistance(model, data, finger, self.env.panel_control_geom_ids[kind], limit, None)
            for finger in self.finger_collisions
            for kind in controls
        )

    def _can_actuate_neighbor(self, limit):
        """Check the direction of force at the closest points on the neighboring controls."""
        env = self.env
        model, data = env.sim.model._model, env.sim.data._data
        points = np.empty(6)
        lever_angle = data.qpos[env.panel_qpos_indexes[1]]
        for kind in ("lever", "button"):
            joint = env.panel_joint_ids[kind]
            for finger in self.finger_collisions:
                gap = mujoco.mj_geomDistance(model, data, finger, env.panel_control_geom_ids[kind], limit, points)
                if gap >= limit:
                    continue
                if gap < 0.001:
                    return True
                force = (points[3:] - points[:3]) / gap
                axis = data.xaxis[joint]
                if kind == "button":
                    if force @ axis < -0.15:
                        return True
                else:
                    lever_arm = np.cross(points[3:] - data.xanchor[joint], force) @ axis
                    if abs(lever_angle) < 0.09 or np.sign(lever_angle) * lever_arm < -0.001:
                        return True
        return False

    def _avoid_button(self, point):
        """Keep the finger body clear of the neighboring button during a lever stroke."""
        # After a knob stroke the housing may be displaced under the subsequent lever approach.
        if (
            not self.knob_attempts
            or self._target_geom != self.env.panel_control_geom_ids["lever"]
            or self.phase not in {"intercept", "toggle"}
        ):
            return point
        gap = self._control_clearance(("button",), 0.016)
        if gap >= 0.016:
            return point
        data = self.env.sim.data._data
        axis = data.xaxis[self.env.panel_joint_ids["lever"]]
        separation = data.geom_xpos[self._target_geom] - data.geom_xpos[self.env.panel_control_geom_ids["button"]]
        normal = data.xaxis[self.env.panel_joint_ids["button"]]
        return point + min(0.012, 0.016 - gap) * np.sign(separation @ axis) * axis + max(0.0, 0.008 - gap) * normal

    def _lever_target(self, geometry, wrist, stroke, *, offset_from_tip=LEVER_TIP_OFFSET_M):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        tip, tangent = geometry["point"], geometry["tangent"]
        shaft = _unit(tip - geometry["pivot"])
        wrist_delta = wrist @ self._eef_rotation().T
        pads = sorted(self.pads)
        offset = wrist_delta @ (data.geom_xpos[pads].mean(axis=0) - self._eef())
        extent = max(np.abs(tangent @ wrist_delta @ data.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g] for g in pads)
        # Aim at the exposed end of the capsule to clear the housing during the sweep.
        target = tip + offset_from_tip * shaft + (stroke - geometry["radius"] - extent) * tangent - offset
        if self.env.task_state["steps"][self.step_index] == "toggle_down":
            button = data.geom_xpos[self.env.panel_control_geom_ids["button"]]
            axis = geometry["closing"]
            target += LEVER_BUTTON_CLEARANCE_SHIFT_M * np.sign((tip - button) @ axis) * axis
        return target

    def _plan_arrival(self, kind, index, contact, orientation):
        """Commit a reachable arrival and return the earliest time to query again."""
        self.arrival = None
        future = self.prediction if self.prediction is not None else self.forecast()
        now = self.state.time_s
        start, wrist = self._eef(), self._eef_rotation()
        kinematics = _ArmKinematics(self.env)
        first = int(np.argmin(abs(future.times - now)))
        frames = future.rotations[:, index]
        targets = future.positions[:, index] + frames @ contact
        kp = self.controller.kp
        lag = self.controller.kd / kp
        budget = self.state.action_scale
        for tracking in (True, False):
            for i in range(first + 1, len(future.times)):
                times = future.times[first : i + 1]
                duration = times[-1] - times[0]
                if 1.875 * np.linalg.norm(targets[i] - start) > panel.CONTROL_APPROACH_SPEED_MPS * duration:
                    continue
                if 1.875 * _turn_angle(wrist, frames[i] @ orientation) > panel.CONTROL_TURN_SPEED_RAD_S * duration:
                    continue
                weights = [blend(t - times[0], duration)[0] for t in times]
                points = targets[first : i + 1] if tracking else targets[i]
                target_frames = frames[first : i + 1] if tracking else [frames[i]] * len(times)
                positions = start + np.asarray(weights)[:, None] * (points - start)
                rotations = [_slerp(wrist, frame @ orientation, u) for frame, u in zip(target_frames, weights)]
                path = ContactPlan(times, positions, rotations, None, future.source_hash)
                # The OSC holds its goal for one interval. Reserve the full normalized budget
                # for the predicted velocity and acceleration before committing the descent.
                lead = path.twists * lag + path.accelerations / kp
                if np.any(np.abs(lead) > budget):
                    continue
                if kinematics.path_margin(list(zip(positions[1:], rotations[1:]))) < IK_MARGIN_MIN_RAD:
                    continue
                self.prediction, self.arrival = future, path
                self._log(
                    "arrival",
                    epoch=self.epoch,
                    time_s=times[-1],
                    target_m=targets[i],
                    tracking=tracking,
                )
                return now
        self.prediction = None
        self._log("no_reachable_arrival", epoch=self.epoch, samples=len(future.times))
        # A short certified prefix cannot support another descent that starts in the same prefix.
        return future.times[-1] + self.control_dt if future.stop_reason == "replay_divergence" else now

    def _stage(self, kind, index, hover, wrist):
        self.transition("approach", control=kind)
        start, start_wrist = self._eef(), self._eef_rotation()
        p, r = self._frame(index)
        duration = max(
            panel.APPROACH_MIN_DURATION_S,
            1.875 * np.linalg.norm(p + r @ hover - start) / panel.CONTROL_APPROACH_SPEED_MPS,
            1.875
            * _turn_angle(start_wrist, r @ wrist)
            / (panel.KNOB_TURN_SPEED_RAD_S if kind == "knob" else panel.CONTROL_TURN_SPEED_RAD_S),
        )
        best_error, stall_ticks = np.inf, 0
        for n in range(1, int(np.ceil(duration / self.control_dt)) + panel.APPROACH_TIMEOUT_STEPS):
            p, r = self._frame(index)
            u = min(1.0, n * self.control_dt / duration)
            u = u**3 * (10 + u * (-15 + 6 * u))
            self.orientation = _slerp(start_wrist, r @ wrist, u)
            target = p + r @ hover
            if (
                u == 1
                and np.linalg.norm(target - self._eef()) < 0.020
                and _turn_angle(self._eef_rotation(), r @ wrist) < 0.12
            ):
                return True
            if u == 1 and self.controller.joint_pos[3] > -0.45:
                error = np.linalg.norm(target - self._eef()) + 0.08 * _turn_angle(
                    self._eef_rotation(), self.orientation
                )
                if error < best_error - 0.003:
                    best_error, stall_ticks = error, 0
                else:
                    stall_ticks += 1
                if stall_ticks >= 24:
                    return False
            yield self._track(
                start + u * (target - start), self.orientation, index, limit=panel.APPROACH_COMMAND_LIMIT_M, follow=u
            )
        return False

    def _intercept(self, kind, index, contact, wrist):
        self.transition("intercept", control=kind)
        lever_qpos = self.env.panel_qpos_indexes[1]
        lever_start = self.env.sim.data.qpos[lever_qpos]
        lever_direction = 1 if self.env.task_state["steps"][self.step_index] == "toggle_up" else -1
        attempts = 0
        retry_at = -np.inf
        self.prediction = self.arrival = None
        for _ in range(panel.CONTACT_TIMEOUT_STEPS):
            if self.env._completed_steps > self.step_index:
                return True
            p, r = self._frame(index)
            target = p + r @ contact
            if self.gate == "free":
                if self.prediction is not None and not self._matches(self.prediction):
                    self._log("forecast_mismatch", epoch=self.epoch, time_s=self.state.time_s)
                    self.prediction = self.arrival = None
                if self.arrival is None or self.state.time_s >= self.arrival.contact_time_s - 1e-6:
                    if self.arrival is not None and np.linalg.norm(target - self._eef()) < panel.CONTACT_TOLERANCE_M:
                        return True
                    if self.state.time_s >= retry_at - 1e-6:
                        if self.prediction is None:
                            if attempts >= MAX_ARRIVAL_FORECASTS:
                                return False
                            attempts += 1
                        retry_at = self._plan_arrival(kind, index, contact, wrist)
                        if self.arrival is None:
                            # Look again after the excitation has moved through a different phase.
                            retry_at = max(retry_at, self.state.time_s + ARRIVAL_RETRY_INTERVAL_S)
                    if self.arrival is None:
                        self.orientation = self._eef_rotation()
                        yield self._command(self._eef())
                        continue
                point, self.orientation, twist, acceleration = self.arrival.sample(
                    self.state.time_s + self.control_dt / 2
                )
                kp = self.controller.kp
                lead = self.controller.kd / kp * twist + acceleration / kp
                yield self.motion.mapper.action(
                    self._avoid_button(point) - self._eef() + lead[:3],
                    self.motion.mapper.rotation_error(self.orientation) + lead[3:],
                    self.grip,
                    acceleration_scale=max(
                        1.0, np.linalg.norm(acceleration[:3]) / self.control_profile.linear_acceleration
                    ),
                )
            else:
                self.orientation = r @ wrist
                distance = np.linalg.norm(target - self._eef())
                if kind == "button" and self.env.panel_button_on != self.button_at_start:
                    return True
                if kind == "knob" and (distance < 0.006 or self._touched()):
                    return True
                if kind == "lever":
                    progress = lever_direction * (self.env.sim.data.qpos[lever_qpos] - lever_start)
                    contact_geoms = self.gripper_geom_ids if lever_direction > 0 else self.pads
                    if progress > np.deg2rad(3) or contact_geoms & self._touched():
                        return True
                if distance < panel.CONTACT_TOLERANCE_M:
                    return True
                yield self._track(target, self.orientation, index, limit=panel.APPROACH_COMMAND_LIMIT_M, support=True)
        return False

    def _approach(self, plan, kind):
        env = self.env
        step = plan["step"]
        self.step_index = env.task_state["steps"].index(step)
        self.button_at_start = env.panel_button_on
        housing = self._frame(0)[1]
        index = self.control_index[kind]
        origin, frame = self._frame(index)
        contact = frame.T @ (plan["contact"] - origin)
        hover = frame.T @ (plan["above"] - origin)
        if step == "toggle_down":
            behind_tip = self._lever_target(plan, plan["orientation"], -LEVER_STANDOFF_M)
            contact = frame.T @ (behind_tip - origin)
            hover = contact + panel.LEVER_APPROACH_HEIGHT_M * (frame.T @ plan["normal"])
        elif step == "toggle_up":
            contact += frame.T @ (0.5 * panel.LEVER_PAD_CLEARANCE_M * plan["tangent"])
        wrist = frame.T @ plan["orientation"]
        self.straddling = plan.get("straddle", False)
        self.grip = OPEN if self.straddling else CLOSE
        self.operation_frame = None
        if not (yield from self._stage(kind, index, hover, wrist)):
            return False
        # A separated hover starts a new forecast epoch after the preceding stroke.
        if self.gate == "controlled":
            clear_ticks = env._physics_step_index - self.last_near_tick
            if clear_ticks >= 2 * env._control_steps and not self.binding.contact(env.sim.data._data):
                self.epoch += 1
                self.gate = "free"
        if not (yield from self._intercept(kind, index, contact, wrist)):
            return False

        # Re-anchor the ordinary stroke/turn at handoff. Its commanded travel stays relative
        # to the live housing, so a moving button or a rotating knob cannot amplify the stroke.
        plan.update(panel.control_geometry(env, kind, step))
        if kind == "knob":
            plan["orientation"] = self._frame(index)[1] @ wrist
        else:
            plan["orientation"] = self._frame(0)[1] @ housing.T @ plan["orientation"]
        self.orientation = plan["orientation"]
        self.prediction = self.arrival = None
        self.operation_frame = self._frame(0)
        return True

    def _toggle(self, plan, step):
        for attempt in range(LEVER_SWEEP_ATTEMPTS):
            if (yield from self._sweep_lever(plan, step)):
                return True
            self.lever_misses += 1
            if attempt + 1 == LEVER_SWEEP_ATTEMPTS:
                break
            self.transition("lever_reapproach", attempt=attempt + 1)
            normal = self.env.sim.data._data.xaxis[self.env.panel_joint_ids["button"]].copy()
            self.orientation = self._eef_rotation()
            if not (yield from self._retreat_leg(panel.RETREAT_DISTANCE_M * normal)):
                break
            plan = self._plan("lever", step)
            if plan is None or not (yield from self._approach(plan, "lever")):
                break
        self._stop("toggle_target_not_reached")
        return False

    def _sweep_lever(self, plan, step):
        """Keep the side of the closed pads on the measured lever tip as the hinge swings."""
        self.transition("toggle", task_step=step)
        env = self.env
        data = env.sim.data._data
        wrist = self.operation_frame[1].T @ plan["orientation"]
        direction = 1 if step == "toggle_up" else -1
        best = direction * data.qpos[env.panel_qpos_indexes[1]]
        last_progress = 0
        for n in range(1, panel.LEVER_STEPS + 1):
            angle = data.qpos[env.panel_qpos_indexes[1]]
            if direction * angle >= np.deg2rad(panel.LEVER_GOAL_DEG) or env._completed_steps > self.step_index:
                return True
            if direction * angle > best + 0.035:
                best, last_progress = direction * angle, n
            if n >= 40 and n - last_progress >= 30 and not self.rocking_support and not self._touched():
                break
            geometry = panel.control_geometry(env, "lever", step)
            orientation = self._frame(0)[1] @ wrist
            if direction > 0:
                stroke = min(n * panel.LEVER_STEP_M, panel.LEVER_TRAVEL_M / 2)
                target = self._lever_target(geometry, self._eef_rotation(), stroke, offset_from_tip=0)
                yield self._track(target, orientation, 0, limit=panel.APPROACH_COMMAND_LIMIT_M)
            else:
                stroke = min(n * self.control_dt * LEVER_DOWN_PUSH_SPEED_MPS - LEVER_STANDOFF_M, LEVER_STROKE_M)
                target = self._lever_target(geometry, orientation, stroke)
                yield self._track(target, orientation, 0, limit=panel.APPROACH_COMMAND_LIMIT_M, support=True, gain=2.0)
        return False

    def _push_point(self, centre, wing_axis, spin, size, side, direction, wrist, stroke):
        outward = side * wing_axis
        tangent = direction * np.cross(spin, outward)
        pads = sorted(self.pads)
        data, model = self.env.sim.data._data, self.env.sim.model._model
        delta = wrist @ self._eef_rotation().T
        pad_offset = delta @ (data.geom_xpos[pads].mean(axis=0) - self._eef())
        # Closed pads span the width of one finger plus the opposing finger.
        extent = max(np.abs(tangent @ delta @ data.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g] for g in pads)
        extent += 0.0035 * abs(tangent @ wrist[:, 0])
        height = KNOB_PUSH_HEIGHT_M
        if -wrist[:, 2] @ spin < 0.99:
            normal_extent = max(
                np.abs(spin @ delta @ data.geom_xmat[g].reshape(3, 3)) @ model.geom_size[g] for g in pads
            )
            height += max(0.0, normal_extent - 0.008)
        return centre + 0.85 * size[0] * outward + height * spin - (size[1] + extent - stroke) * tangent - pad_offset

    def _plan(self, kind, step, excluded=()):
        if kind != "knob":
            plan = super()._plan(kind, step, excluded)
            if kind == "lever" and self.lever_misses >= 2 and plan is not None:
                # Change which finger face sweeps the lever after a missed pass.
                normal = plan["normal"]
                arm = _ArmKinematics(self.env)
                yaw = np.pi / 5
                wrists = [_rotation(normal, sign * yaw) @ plan["orientation"] for sign in (-1, 1)]
                for wrist in sorted(wrists, key=lambda r: _turn_angle(self._eef_rotation(), r)):
                    margin = arm.path_margin([(plan["above"], wrist), (plan["contact"], wrist)])
                    if margin >= IK_MARGIN_MIN_RAD:
                        return {**plan, "orientation": wrist, "margin": margin}
            if kind != "button" or plan is not None:
                return plan
            # Pressing needs axial travel. The jaws can approach an extended button from either azimuth.
            geometry = panel.control_geometry(self.env, kind, step)
            point, normal = geometry["point"], geometry["normal"]
            arm = _ArmKinematics(self.env)
            reach = point - self.env.sim.data._data.xpos[self.env.sim.model.body_name2id(self.env.robot_base_body_name)]
            outward = reach - normal * (reach @ normal)
            for tilt_index, tilt in enumerate((0.0, 0.35, 0.65)):
                approach = -normal + tilt * outward / max(np.linalg.norm(outward), 1e-9)
                for index, jaw in enumerate((self._eef_rotation()[:, 0], np.cross(normal, geometry["closing"]))):
                    sign = 3 + 2 * tilt_index + index
                    if sign in excluded or np.linalg.norm(np.cross(jaw, approach)) < 0.2:
                        continue
                    wrist = _frame(jaw, approach)
                    above = point + 0.035 * normal
                    margin = arm.path_margin([(above, wrist), (point, wrist)])
                    if margin >= IK_MARGIN_MIN_RAD:
                        return {
                            **geometry,
                            "step": step,
                            "contact": point,
                            "above": above,
                            "orientation": wrist,
                            "sign": sign,
                            "margin": margin,
                        }
            return None
        env = self.env
        data = env.sim.data._data
        geometry = panel.control_geometry(env, kind, step)
        centre, rotation, size = env.knob_grasp_frame()
        spin = geometry["spin"]
        direction = 1 if step == "turn_on" else -1
        sweep = (env.KNOB_RANGE_RAD if direction == 1 else 0.0) - data.qpos[env.panel_qpos_indexes[0]]
        # Independent vertical and horizontal kicks can unseat a single pushing pad.
        # A bilateral grasp balances the tangential forces around the free housing.
        slipping = len(self.push_advances) >= 2 and max(self.push_advances[-2:]) < 0.5
        early_pinch = self.knob_attempts == 2 and env._completed_steps == 0 and (self.gravity_assisted or slipping)
        if self.last_resort_pinch or (
            self.multiaxis_motion and not self.rocking_support and (early_pinch or self.knob_attempts == 4)
        ):
            turn = min(abs(sweep) + 0.2, 1.85)
            # Start on the broad faces, then try another reachable jaw orientation after a slip.
            avoid = {-1, 1} if self.last_pinch_sign is None else {self.last_pinch_sign}
            grip_plan = super()._plan(kind, step, {*excluded, *avoid}, knob_turn_rad=turn)
            if grip_plan is None:
                grip_plan = super()._plan(kind, step, excluded, knob_turn_rad=turn)
            if grip_plan is not None:
                return {**grip_plan, "straddle": True, "pinch": True}
        elif self.rocking_support or not self.multiaxis_motion:
            straddle_after = MAX_OPERATION_RECOVERIES if self.rocking_support else MAX_OPERATION_RECOVERIES + 1
            if self.knob_attempts == straddle_after:
                plan = self._straddle_plan(step, excluded, geometry, centre, rotation, sweep)
                if plan is not None:
                    return plan
        arm = _ArmKinematics(env)
        lever = data.geom_xpos[env.panel_control_geom_ids["lever"]]
        base = data.xpos[env.sim.model.body_name2id(env.robot_base_body_name)]
        table = data.xpos[self.support_body]
        reach = table - base
        reach -= spin * (reach @ spin)
        reach = _unit(reach)
        far_side = (centre - table) @ reach > 0.015
        # Both wings turn the dial the same way, but push the free case in opposite directions.
        mean_force = direction * np.cross(spin, _rotation(spin, sweep / 2) @ rotation[:, 0])
        choices = []
        # Near an extended arm, a lower hover and a shorter stroke can reach the detent.
        partial_sweep = np.clip(sweep, -1.35, 1.35)
        for pass_index, (slope, hover_height, planned_sweep) in enumerate(
            (
                (0.0, panel.CONTROL_APPROACH_HEIGHT_M, sweep),
                (0.0, 0.032, partial_sweep),
                (0.5, 0.032, partial_sweep),
                (1.0, 0.025, partial_sweep),
            )
        ):
            for index, closing in enumerate(
                (self._eef_rotation()[:, 0], rotation[:, 0], rotation[:, 1], np.cross(reach, spin))
            ):
                if (pass_index == 0 and index == 3) or np.linalg.norm(np.cross(closing, -spin + slope * reach)) < 0.2:
                    continue
                wrist = _frame(closing, -spin + slope * reach)
                for side in (1, -1):
                    sign = (10 * pass_index + index + 1) * side
                    if sign in excluded:
                        continue
                    contact = self._push_point(
                        centre, rotation[:, 0], spin, size, side, direction, wrist, -KNOB_PUSH_STANDOFF_M
                    )
                    above = contact + hover_height * spin
                    poses = [(above, wrist), (contact, wrist)]
                    pivot = data.xanchor[env.panel_joint_ids["knob"]]
                    for angle in (planned_sweep / 2, planned_sweep):
                        turn = _rotation(spin, angle)
                        target = self._push_point(
                            pivot + turn @ (centre - pivot),
                            turn @ rotation[:, 0],
                            spin,
                            size,
                            side,
                            direction,
                            wrist,
                            0.003,
                        )
                        poses.append((target, wrist))
                    margin = arm.path_margin(poses)
                    if margin >= IK_MARGIN_MIN_RAD:
                        choices.append(
                            (
                                side == self.failed_push_side,
                                side * (mean_force @ reach) > 0 if far_side else False,
                                _turn_angle(self._eef_rotation(), wrist),
                                -np.linalg.norm(lever - contact),
                                {
                                    **geometry,
                                    "step": step,
                                    "above": above,
                                    "contact": contact,
                                    "orientation": wrist,
                                    "margin": margin,
                                    "sign": sign,
                                    "side": side,
                                },
                            )
                        )
            if choices:
                break

        return min(choices, key=lambda choice: choice[:-1])[-1] if choices else None

    def _straddle_plan(self, step, excluded, geometry, centre, rotation, sweep):
        """Use the two tips as opposing stops when tangential pushes repeatedly slip."""
        spin = geometry["spin"]
        contact = centre + 0.006 * spin
        above = contact + 0.05 * spin
        arm = _ArmKinematics(self.env)
        choices = []
        for sign in (1, -1):
            if 10 * sign in excluded:
                continue
            wrist = _frame(sign * rotation[:, 1], -spin)
            turn = _rotation(spin, np.clip(sweep, -np.deg2rad(80), np.deg2rad(80))) @ wrist
            margin = arm.path_margin([(above, wrist), (contact, wrist), (contact, turn)])
            if margin >= IK_MARGIN_MIN_RAD:
                choices.append(
                    (
                        _turn_angle(self._eef_rotation(), wrist),
                        {
                            **geometry,
                            "step": step,
                            "contact": contact,
                            "above": above,
                            "orientation": wrist,
                            "sign": 10 * sign,
                            "margin": margin,
                            "straddle": True,
                        },
                    )
                )
        return min(choices, key=lambda choice: choice[0])[1] if choices else None

    def _turn_straddled(self, plan, step):
        env = self.env
        data = env.sim.data._data
        index = self.control_index["knob"]
        local_wrist = self._frame(index)[1].T @ plan["orientation"]
        direction = 1 if step == "turn_on" else -1
        goal = env.KNOB_RANGE_RAD if direction == 1 else 0.0
        self.transition("turn_between_fingers")
        best = abs(goal - data.qpos[env.panel_qpos_indexes[0]])
        deadline = 60
        for tick in range(125):
            centre, _, size = env.knob_grasp_frame()
            spin = data.xaxis[env.panel_joint_ids["knob"]]
            wrist = self._frame(index)[1] @ local_wrist
            angle = data.qpos[env.panel_qpos_indexes[0]]
            remaining = abs(goal - angle)
            if remaining < env.KNOB_OFF_THRESHOLD_RAD or env._completed_steps > self.step_index:
                self.grip = OPEN
                return True
            if remaining < best - 0.07:
                best, deadline = remaining, tick + 38
            if tick > deadline:
                break
            target = centre + 0.006 * spin
            offset = np.linalg.norm(target - self._eef())
            width = 2 * size[1]
            target_width = width + (0.004 if offset < 0.013 else 0.021)
            fingers = data.ctrl[self.binding.finger_actuators]
            self.grip = np.clip((fingers[0] - fingers[1] - target_width) / 0.008, -1, 1)
            if self.state.opening() < width + 0.018 and offset < 0.022:
                wrist = _rotation(spin, direction * min(0.65, remaining + 0.1)) @ wrist
            yield self._track(target, wrist, 0, limit=0.035, support=True)
        self._stop("knob_endpoint_not_reached")
        return False

    def _knob_width(self, jaw):
        _, rotation, size = self.env.knob_grasp_frame()
        return 2 * (np.abs(jaw @ rotation) @ size)

    def _knob_contacts(self):
        # A loaded finger can lose its solver contact on the last substep of an action.
        # Check each pad surface at the same 1 mm tolerance used for reported contacts.
        model, data = self.env.sim.model._model, self.env.sim.data._data
        touched = self.pads & self._touched()
        for pad in self.pads - touched:
            if any(mujoco.mj_geomDistance(model, data, pad, geom, 0.002, None) <= 0.001 for geom in self._target_geoms):
                touched.add(pad)
        return touched

    def _turn_pinched(self, plan, step):
        """Seat the pads on the live handle and withdraw when tracking stalls."""
        env = self.env
        data = env.sim.data._data
        index = self.control_index["knob"]
        wrist = self._frame(index)[1].T @ plan["orientation"]
        direction = 1 if step == "turn_on" else -1
        goal = env.KNOB_RANGE_RAD if direction == 1 else 0.0
        pads = sorted(self.pads)
        table = self.support_body
        pivot = data.xanchor[env.panel_joint_ids["knob"]]
        pivot_in_table = data.xmat[table].reshape(3, 3).T @ (pivot - data.xpos[table])
        secured = False
        clear_steps = 0
        steady_steps = 0
        best = abs(goal - data.qpos[env.panel_qpos_indexes[0]])
        deadline = KNOB_GRASP_STALL_STEPS
        for tick in range(panel.KNOB_TURN_STEPS):
            angle = data.qpos[env.panel_qpos_indexes[0]]
            in_range = abs(goal - angle) < np.deg2rad(panel.KNOB_ENDPOINT_TOLERANCE_DEG)
            slow = abs(data.qvel[env.panel_qvel_indexes[0]]) < KNOB_ENDPOINT_SPEED_RAD_S
            steady_steps = steady_steps + 1 if in_range and slow else 0
            if steady_steps >= KNOB_ENDPOINT_STEADY_STEPS or env._completed_steps > self.step_index:
                return True

            if best - abs(goal - angle) >= KNOB_PROGRESS_RAD:
                best = abs(goal - angle)
                deadline = tick + KNOB_TURN_STALL_STEPS
            if tick >= deadline:
                self._log("knob_progress_stalled", angle_rad=angle, secured=secured)
                break
            orientation = self._frame(index)[1] @ wrist
            jaw = orientation[:, 0]
            normal = data.xaxis[env.panel_joint_ids["button"]]
            centre, _, _ = env.knob_grasp_frame()
            error = centre - data.geom_xpos[pads].mean(axis=0)
            width = self._knob_width(jaw)
            opening = self.state.opening()
            touched = self._knob_contacts()
            clear_steps = 0 if touched else clear_steps + 1
            if opening < width - 0.004 or np.linalg.norm(error) > 0.020 or clear_steps > KNOB_CONTACT_GRACE_STEPS:
                secured = False
            elif touched == self.pads:
                secured = True
            phase = "turn" if secured else "grasp"
            if phase != self.phase:
                self.transition(phase, angle_rad=angle, pad_contacts=len(touched))

            aligned = (
                abs(error @ jaw) < max(0.002, (opening - width) / 2)
                and abs(error @ normal) < 0.008
                and abs(error @ orientation[:, 1]) < 0.012
            )
            if secured or aligned:
                self.grip = CLOSE
            else:
                fingers = data.ctrl[self.binding.finger_actuators]
                self.grip = OPEN if fingers[0] - fingers[1] < width + 0.026 else 0.0
            if secured:
                spin = data.xaxis[env.panel_joint_ids["knob"]]
                lead = min(abs(goal - angle) + 0.1, 0.85)
                orientation = _rotation(spin, direction * lead) @ orientation

            # Lift the pads clear while re-centering a missed pinch.
            linear = 3 * error - (0.012 if secured else 0.004) * normal
            if not secured and not aligned:
                linear += min(0.025, np.linalg.norm(error - (error @ normal) * normal)) * normal
            # If the free console slides, chasing its hinge adds force in the direction of slip.
            # Keep the captured hinge near its original location on the moving worktable.
            drift = pivot - (data.xpos[table] + data.xmat[table].reshape(3, 3) @ pivot_in_table)
            distance = np.linalg.norm(drift)
            if secured and distance > 0.006:
                correction = drift * (1 - 0.006 / distance)
                linear -= np.clip(2 * correction, -0.035, 0.035)
            yield self._track(
                self._eef() + linear,
                orientation,
                0,
                limit=self.state.action_scale[:3],
                rotation_limit=0.8,
                support=True,
            )
        self._stop("knob_endpoint_not_reached")
        return False

    def _turn(self, plan, step):
        self.knob_push_force = None
        self.hinge_velocity.fill(0)
        self.knob_attempts += 1
        self.last_resort_pinch = False
        if self.straddling:
            if plan.get("pinch"):
                self.last_pinch_sign = plan["sign"]
                return (yield from self._turn_pinched(plan, step))
            return (yield from self._turn_straddled(plan, step))
        env = self.env
        data = env.sim.data._data
        direction = 1 if step == "turn_on" else -1
        goal = env.KNOB_RANGE_RAD if direction == 1 else 0.0
        if self.knob_attempts == 1:
            _, rotation, _ = env.knob_grasp_frame()
            spin = data.xaxis[env.panel_joint_ids["knob"]]
            tangent = direction * np.cross(spin, plan["side"] * rotation[:, 0])
            self.gravity_assisted = tangent @ env.sim.model._model.opt.gravity > 0
        wrist = self.operation_frame[1].T @ plan["orientation"]
        best = abs(goal - data.qpos[env.panel_qpos_indexes[0]])
        start_distance = best
        deadline = KNOB_INITIAL_STALL_STEPS
        self.transition("push_knob", side=plan["side"])
        self.grip = CLOSE
        previous_gap = 0.05
        missed_ticks = 0
        for tick in range(130):
            angle = data.qpos[env.panel_qpos_indexes[0]]
            if (
                abs(goal - angle) <= np.deg2rad(panel.KNOB_ENDPOINT_TOLERANCE_DEG)
                or env._completed_steps > self.step_index
            ):
                return True
            stroke = min(KNOB_PUSH_TRAVEL_M, -KNOB_PUSH_STANDOFF_M + tick * 0.001)
            # During take-up the case can rock under the deck alone. Unload once the
            # pusher is driving the wing through its full contact stroke.
            if stroke >= KNOB_PUSH_TRAVEL_M and not self.multiaxis_motion and self._housing_tipping():
                self._log("release_tipping_housing", side=plan["side"])
                break
            gap = self._control_clearance(("lever", "button"), 0.05)
            # The wrist keeps moving as OSC brakes. Leave three control intervals
            # of measured closing travel before a finger can actuate another switch.
            closing = max(0.0, previous_gap - gap) if tick else 0.0
            if gap < 0.015 and gap - 3.0 * closing < 0.004 and self._can_actuate_neighbor(gap + 0.002):
                self._log("neighbor_clearance", side=plan["side"], clearance_m=float(gap))
                break
            previous_gap = gap
            distance = abs(goal - angle)
            if distance < best - 0.08:
                best, deadline = distance, tick + KNOB_PROGRESS_STALL_STEPS
            if tick >= deadline:
                break
            centre, rotation, size = env.knob_grasp_frame()
            spin = data.xaxis[env.panel_joint_ids["knob"]]
            orientation = self._frame(0)[1] @ wrist
            target = self._push_point(centre, rotation[:, 0], spin, size, plan["side"], direction, orientation, stroke)
            tangent = direction * np.cross(spin, plan["side"] * rotation[:, 0])
            model = env.sim.model._model
            joint = env.panel_joint_ids["knob"]
            dof = env.panel_qvel_indexes[0]
            speed = data.qvel[dof]
            self.hinge_velocity = np.clip(speed * np.cross(spin, target - data.xanchor[joint]), -0.07, 0.07)
            touching = self._touched()
            missed_ticks = 0 if touching or stroke < KNOB_PUSH_TRAVEL_M else missed_ticks + 1
            if self.planar_motion and self.knob_attempts > 1 and missed_ticks >= 14 and abs(speed) < 0.15:
                self._log("missed_wing", side=plan["side"])
                break
            if touching:
                # Convert only the torque opposing this stroke to fingertip force at the handle radius.
                spring_torque = model.jnt_stiffness[joint] * (angle - model.qpos_spring[env.panel_qpos_indexes[0]])
                resisting_torque = (
                    max(0.0, direction * spring_torque) + model.dof_frictionloss[dof] + model.dof_damping[dof] * 1.5
                )
                self.knob_push_force = np.clip(resisting_torque / (0.85 * size[0]), 0, 5.0) * tangent
            else:
                self.knob_push_force = None
            yield self._track(target, orientation, 0, limit=0.025, support=True, gain=2.5)
        self.push_advances.append(start_distance - best)
        self._log("failed_stroke", advance_rad=start_distance - best, side=plan["side"])
        self.failed_push_side = plan["side"]
        self._stop("knob_endpoint_not_reached")
        return False

    def _retreat_leg(self, displacement):
        self.grip = OPEN if self.straddling else CLOSE
        # Move out of reach before another vibration peak can actuate the control again.
        if self._target_geom == self.env.panel_control_geom_ids["lever"]:
            normal = self.env.sim.data._data.xaxis[self.env.panel_joint_ids["button"]]
            displacement = np.linalg.norm(displacement) * normal
        goal = self._eef() + displacement
        mapper = self.motion.mapper
        for _ in range(60):
            error = goal - self._eef()
            if error @ displacement <= 0.2 * (displacement @ displacement) and not self._touched():
                return True
            yield mapper.action(error, mapper.rotation_error(self.orientation), self.grip, acceleration_scale=20.0)
        return False

    def _command(self, target, grip=None, limit=None, rotation_limit=None):
        if self.operation_frame is None or self.phase not in {"press", "toggle"}:
            return super()._command(target, grip, limit, rotation_limit)
        origin, frame = self.operation_frame
        p, r = self._frame(0)
        delta = r @ frame.T
        point = p + delta @ (target - origin)
        # Keep normal stroke force bounded while allowing lateral recovery across the moving face.
        normal = self.env.sim.data._data.xaxis[self.env.panel_joint_ids["button"]]
        error = point - self._eef()
        normal_error = error @ normal
        limit = self.control_profile.position_limit_m if limit is None else limit
        point = point + (np.clip(normal_error, -limit, limit) - normal_error) * normal
        return self._track(
            point, delta @ self.orientation, 0, limit=self.state.action_scale[:3], rotation_limit=rotation_limit
        )

    def _track(self, point, orientation, index, *, limit, rotation_limit=None, follow=1.0, support=False, gain=1.0):
        """Add measured support motion to the deliberate, bounded tool displacement."""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        point = self._avoid_button(point)
        # The table supplies vibration feed-forward during contact. The free
        # panel pose feeds back through the target without amplifying tool impulses.
        body = self.support_body if support else self.binding.body_ids[index]
        twist = body_origin_twist(model, data, body)
        velocity = np.r_[twist[3:] + np.cross(twist[:3], point - data.xpos[body]), twist[:3]] * follow
        acceleration = np.zeros(6)
        if self.previous_twist is not None:
            tick, previous_body, previous = self.previous_twist
            if previous_body == body and tick + self.env._control_steps == self.env._physics_step_index:
                acceleration = (velocity - previous) / self.control_dt
        if self.phase == "approach":
            live_support = body_origin_twist(model, data, self.support_body)
            # At this pitch/roll rate a point 25 cm from the table pivot travels
            # about 1 mm per command. Extra tangential force can then tip the case.
            self.rocking_support |= np.linalg.norm(live_support[:2]) > 0.08
            self.recent_support_velocities.append(live_support[3:])
            if len(self.recent_support_velocities) > 24:
                self.recent_support_velocities.pop(0)
            # Use coupled OSC when even the least-disturbed translation crosses the contact clearance.
            if len(self.recent_support_velocities) >= 8:
                minimum_rate = np.sqrt(
                    max(0.0, np.linalg.eigvalsh(np.cov(np.array(self.recent_support_velocities).T))[0])
                )
                self.multiaxis_motion |= minimum_rate * self.control_dt > 0.0005
                observed = np.asarray(self.recent_support_velocities)
                horizontal = np.sqrt(max(0.0, np.linalg.eigvalsh(np.cov(observed[:, :2].T))[0]))
                self.planar_motion |= (
                    horizontal * self.control_dt > 0.001
                    and np.max(np.abs(observed[:, 2])) * self.control_dt < 0.0002
                    and not self.rocking_support
                )
        planar_retry = self.planar_motion and self.knob_attempts == 2
        coupled_stroke = self.multiaxis_motion or planar_retry or self.knob_attempts >= 3
        if self.rocking_support:
            coupled_stroke = self.failed_push_side is not None
        coupled_push = self.phase == "turn_between_fingers" or (self.phase == "push_knob" and coupled_stroke)
        translating_support = (
            self._target_geom != self.env.panel_control_geom_ids["knob"] and np.linalg.norm(twist[:3]) < 0.05
        )
        if support and (coupled_push or translating_support):
            jacobian = np.zeros((3, model.nv))
            derivative = np.zeros_like(jacobian)
            mujoco.mj_jac(model, data, jacobian, None, point, body)
            mujoco.mj_jacDot(model, data, derivative, None, point, body)
            acceleration[:3] = jacobian @ data.qacc + derivative @ data.qvel
        self.previous_twist = self.env._physics_step_index, body, velocity
        self.motion.hold_target = point.copy()
        error = point - self._eef()
        angular = self.motion.mapper.rotation_error(orientation)
        force_bias = np.zeros(3)
        # A descending wing already receives a gravity-assisted stroke. Let it seat
        # before applying preload to a console moving independently on three axes.
        soft_entry = (
            self.multiaxis_motion and self.gravity_assisted and self.knob_attempts == 1 and self.step_index == 0
        )
        if (
            self.phase == "push_knob"
            and not self.rocking_support
            and not soft_entry
            and not planar_retry
            and self.knob_attempts <= MAX_OPERATION_RECOVERIES
        ):
            velocity[:3] += self.hinge_velocity
            if self.knob_push_force is not None:
                force_bias = np.clip(
                    wrench_to_pose_delta(
                        self.controller.mass_matrix, self.controller.J_pos, self.knob_push_force, self.controller.kp[:3]
                    ),
                    -0.015,
                    0.015,
                )
        if coupled_push:
            desired = velocity.copy()
            desired[:3] += np.clip(0.035 * acceleration[:3], -0.20, 0.20)
            desired[:3] += np.clip(8.0 * error, -0.22, 0.22)
            desired[3:] += 4.0 * angular
            displacement = held_osc_displacement(self.controller, self.control_dt, desired)
            return self.motion.mapper.action(
                displacement[:3] + force_bias, displacement[3:], self.grip, rotation_limit=0.8, acceleration_scale=20.0
            )
        kp = self.controller.kp
        lag = self.controller.kd / kp
        lead = (lag + self.control_dt / 2) * velocity + (1 / kp + lag * self.control_dt / 2) * acceleration
        limit = self.control_profile.position_limit_m if limit is None else limit
        linear = np.clip(gain * error, -limit, limit)
        if self.phase in {"grasp", "turn"}:
            # Keep the grip correction smooth while compensating the moving support on the same tick.
            action = self.motion.mapper.action(linear, angular, self.grip, rotation_limit=rotation_limit)
            support_lead, _ = self.state.controller_vectors(lead[:3], np.zeros(3))
            action[:3] = np.clip(action[:3] + support_lead / self.state.action_scale[:3], -1, 1)
            return action
        return self.motion.mapper.action(
            linear + lead[:3] + force_bias,
            angular + lead[3:],
            self.grip,
            rotation_limit=rotation_limit,
            acceleration_scale=max(1.0, np.linalg.norm(acceleration[:3]) / self.control_profile.linear_acceleration),
        )

    def _task_diagnostics(self):
        return dict(super()._task_diagnostics(), epoch=self.epoch, gate=self.gate, forecast_calls=self.forecast_calls)


class MJWarpPanelFutureOracle(MJWarpHostSync, PanelFutureOracle):
    """Use device switch dynamics, contact history and certified passive replay."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        env = self.env
        self.forecaster = MJWarpForecaster(self.batch, self.binding, horizon_s=FORECAST_HORIZON_S)
        self.forecaster.permission = lambda: self.gate == "free" and not self._closed
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            self.last_near_tick = int(self.batch.last_near_tick.numpy()[0])
            contacts = np.flatnonzero(self.batch.contact_history & 2)
            if self.gate == "free" and len(contacts):
                tick = env._physics_step_index - self.batch.steps + int(contacts[0])
                self._influence(tick)

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)

    def _passive_future(self):
        if int(self.batch.tick.numpy()[0]) != self.env._physics_step_index:
            raise RuntimeError("panel forecast requires synchronized device physics")
        return self.forecaster.forecast(epoch=self.epoch)
