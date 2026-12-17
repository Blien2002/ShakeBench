"""Time a cab pinch on the passive rail consist, then tow from live contact feedback."""

import mujoco
import numpy as np
from robosuite.utils.control_utils import orientation_error
from scipy.spatial.transform import Rotation

from shakebench.environments.rail_return import (
    CONTACT_HEIGHT_TOLERANCE_M,
    DOCKING_END_CLEARANCE_M,
    MAX_COUPLER_SEPARATION_M,
    MIN_APPROACH_TOW_M,
    TARGET_HALF_WIDTH_M,
    TRAVEL_LIMIT_M,
)
from shakebench.oracles.future.arrival import Segment, blend
from shakebench.oracles.future.base import ContactPlan, MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, body_origin_twist, certified_cpu_forecast
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary import rail_return_oracle as rail
from shakebench.oracles.ordinary.control import held_osc_displacement as _held_osc_displacement
from shakebench.oracles.ordinary.kinematics import IK_MARGIN_MIN_RAD, _ArmKinematics
from shakebench.oracles.ordinary.motion import CLOSE, OPEN

RAIL_ROLL_THRESHOLD = 0.02  # Sine of the inclination at which deck roll materially moves the consist.
MAX_PINCH_HEIGHT_DROP_M = 0.004
DOCKING_BRAKE_LOOKAHEAD_S = 0.15
DOCKING_REGRASP_DISTANCE_M = 6 * TARGET_HALF_WIDTH_M
AXIAL_DOCKING_ACCELERATION_M_S2 = 8.0
AXIAL_BRAKE_DISTANCE_M = 0.032
AXIAL_CAB_SLIP_SPEED_M_S = 0.075
STATION_REENTRY_STEPS = 75
INTERCEPT_REPLAN_S = 0.25
RAPID_HEAVE_ACCELERATION_M_S2 = 1.75
RAPID_TRACK_FREQUENCY_HZ = 4.0


class RailReturnFutureOracle(ShakeBenchFutureOracle, rail.RailReturnOracle):
    """Intercept the cab from above. Both pads must then hold the locomotive before towing."""

    require_control_step = True
    close_steps = 50  # Allow the pads to seat on a rolling cab; towing still starts on confirmed contact.
    grasp_recovery_steps = 32
    max_grasp_recoveries = 3
    tow_attempts = 8

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        model, data = env.sim.model._model, env.sim.data._data
        self.binding = PassiveBinding(env)
        self.binding.body_ids = [env.train_body_id, env.track_body_id, env.wagon_body_id]
        # Pinch the upper sides of the roof. Closing below the eaves can hook and lift the locomotive.
        self.roof = model.geom("rail_return_roof").id
        self.roof_offset = model.geom_pos[self.roof].copy()
        mesh = model.geom_dataid[self.roof]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        origin, frame = self._rail()
        roof = (vertices @ data.geom_xmat[self.roof].reshape(3, 3).T + data.geom_xpos[self.roof] - origin) @ frame
        pad = next(iter(env.left_pad_ids))
        down = self._eef_rotation()[:, 2]
        self.grasp_height = float(roof[:, 2].max() + down @ (data.geom_xpos[pad] - self._eef()))
        pad_extent = np.abs(down @ data.geom_xmat[pad].reshape(3, 3)) @ model.geom_size[pad]
        self.pinch_width = float(np.ptp(roof[roof[:, 2] >= roof[:, 2].max() - pad_extent, 0]))
        limits = model.actuator_ctrlrange[self.binding.finger_actuators]
        stroke = np.sum(limits[:, 1] - limits[:, 0])
        self.jaw_speed = stroke * env.robots[0].gripper["right"].speed / (2 * self.control_dt)
        self.gate, self.epoch, self.forecast_calls = "free", 0, 0
        self.seated_height = None
        self.previous_rail_acceleration = None
        self.velocity_tick = None
        self.peak_along_track_acceleration = 0.0
        self.fast_transverse_motion = False
        self.rolling_rail = False
        self.rapid_heave = False
        self.last_tick = self.start_tick
        self.live_data = data
        self.last_grasp_tick = self.last_near_tick = -np.inf
        self._bind_physics()
        if self.binding.contact(data):
            self._influence(self.start_tick)

    def _bind_physics(self):
        env = self.env
        data = env.sim.data._data

        def observe(time_s, policy_step=False):
            if self.binding.contact(data, tolerance=0.002):
                self.last_near_tick = env._physics_step_index
                if self.gate == "free" and self.binding.contact(data):
                    self._influence(self.last_near_tick)

        def record_grasp(time_s, policy_step=False):
            self._record_grasp(env._physics_step_index)

        self._observe_physics(observe, after_step=record_grasp)

    def _record_grasp(self, tick):
        if self.env._conditions.get("bilateral_grasp"):
            self.last_grasp_tick = tick

    def _passive_future(self):
        return certified_cpu_forecast(self.env, self.binding, round(1.0 / self.control_dt), self.epoch)

    def _influence(self, tick):
        if self.gate == "free":
            self.gate = "controlled"
            self._clear_contact_plan()
            self.motion.hold_target = None
            self.orientation = self._eef_rotation()
            self.trace.append(dict(event="influence", tick=tick, epoch=self.epoch))

    def _check_clock(self):
        if self.env._physics_step_index < self.last_tick or self.live_data is not self.env.sim.data._data:
            self.reset()

    def _prepare_action(self, observation, *, time_s):
        self._check_clock()
        super()._prepare_action(observation, time_s=time_s)
        self.last_tick = self.env._physics_step_index
        if self.gate == "free":
            env = self.env
            frame = env.sim.data._data.xmat[env.track_body_id].reshape(3, 3)
            self.rolling_rail |= np.linalg.norm(frame[2, :2]) > RAIL_ROLL_THRESHOLD
            if not self.fast_transverse_motion:
                model, data = env.sim.model._model, env.sim.data._data
                track_velocity = body_origin_twist(model, data, env.track_body_id)[3:]
                response_time = max(self.controller.kd[:3] / self.controller.kp[:3])
                self.fast_transverse_motion = (
                    abs(frame[:, 0] @ track_velocity) * response_time > rail.GRIP_COMMAND_LIMIT_M
                )

    def forecast(self):
        self._require_open()
        self._check_clock()
        if self.env._physics_step_index % self.env._control_steps:
            raise RuntimeError("rail forecast requires a complete control interval")
        if self.gate != "free" or self.binding.contact(self.env.sim.data._data):
            raise RuntimeError("rail forecast requires separation from the consist and its supports")
        future = self._passive_future()
        self.forecast_calls += 1
        self.trace.append(
            dict(
                event="forecast",
                epoch=self.epoch,
                source=future.source_hash,
                start=future.times[0],
                end=future.times[-1],
                reason=future.stop_reason,
            )
        )
        return future

    def _task_diagnostics(self):
        return dict(
            super()._task_diagnostics(),
            gate=self.gate,
            epoch=self.epoch,
            forecast_calls=self.forecast_calls,
            rolling_rail=self.rolling_rail,
        )

    def _frame(self, track):
        across = track[:, 0] if track[:, 0] @ self.home_closing >= 0 else -track[:, 0]
        down = -track[:, 2]
        return np.column_stack((across, np.cross(down, across), down))

    def _roof_target(self):
        origin, frame = self._rail()
        point = self.env.sim.data._data.geom_xpos[self.roof]
        return point + (self.grasp_height - frame[:, 2] @ (point - origin)) * frame[:, 2]

    def _predicted_target(self, future, i):
        train, track, _ = future.positions[i]
        body, frame, _ = future.rotations[i]
        local = frame.T @ (train + body @ self.roof_offset - track)
        local[2] = self.grasp_height
        return track + frame @ local

    def _hover_action(self, future, i, cab, height):
        ahead = self._predicted_target(future, i + 1)
        velocity = (ahead - cab) / (future.times[i + 1] - future.times[i])
        target = ahead + future.rotations[i + 1, 1, :, 2] * height
        return self._command(
            target + self.controller.kd[:3] / self.controller.kp[:3] * velocity,
            OPEN,
            limit=0.05,
            rotation_limit=0.5,
        )

    def _stage(self):
        """Align above the moving cab before allowing the open fingers down beside the consist."""
        for _ in range(8):
            if self.gate != "free":
                return False
            future = self._contact_prediction = self.forecast()
            for i in range(len(future.times) - 1):
                if self.gate != "free" or not self._matches(future, i):
                    break
                frame = future.rotations[i, 1]
                cab = self._predicted_target(future, i)
                offset = frame.T @ (self._eef() - cab)
                self.orientation = self._frame(frame)
                aligned = (
                    np.linalg.norm(offset[:2]) < 0.020
                    and np.linalg.norm(self.motion.mapper.rotation_error(self.orientation)) < 0.12
                )
                if aligned and 0.018 < offset[2] < 0.045:
                    return True
                height = 0.033 if aligned else rail.APPROACH_HEIGHT_M - self.grasp_height
                yield self._hover_action(future, i, cab, height)
            self._clear_contact_plan()
            if len(future.times) == 1 and self.gate == "free":
                yield self._command(self._eef(), OPEN)
        return False

    def _select_plan(self, future):
        start, wrist = self._eef(), self._eef_rotation()
        close_delay = self.control_dt + max(0.0, self._opening() - self.pinch_width) / self.jaw_speed
        lag = self.controller.kd / self.controller.kp
        ik = _ArmKinematics(self.env)
        rejected = dict(arrival=0, action=0, reach=0)
        targets = [self._predicted_target(future, i) for i in range(len(future.times))]
        for i in range(1, len(future.times)):
            _, track, wagon = future.positions[i]
            rail_frame = future.rotations[i, 1]
            target, frame = targets[i], self._frame(rail_frame)
            duration = future.times[i] - future.times[0]
            if duration < close_delay or 1.875 * np.linalg.norm(target - start) > 0.18 * duration:
                rejected["arrival"] += 1
                continue
            path = Segment(future.times[0], duration, start, target, wrist, frame)
            times = future.times[: i + 1]
            # Blend onto the moving cab, reaching its lateral trajectory before the pads close.
            positions, rotations = [], []
            for j, t in enumerate(times):
                follow, _, _ = blend(t - times[0], max(self.control_dt, duration - close_delay))
                point, turn = path.sample(t)[:2]
                positions.append(point + follow * (targets[j] - target))
                rotations.append(turn)
            plan = ContactPlan(times, positions, rotations, times[-1] - close_delay, future.source_hash)
            if (
                np.max(np.abs(plan.twists[:, :3] * lag[:3])) > min(self.state.action_scale[:3])
                or np.max(np.abs(plan.twists[:, 3:] * lag[3:] / self.state.action_scale[3:])) > 0.5
            ):
                rejected["action"] += 1
                continue
            remaining = self.env.task_state["station_position_m"] - (wagon - track) @ rail_frame[:, 1]
            end = target + remaining * rail_frame[:, 1]
            if np.isfinite(ik.path_margin([(target, frame), (end, frame)], minimum_margin=IK_MARGIN_MIN_RAD)):
                return plan
            rejected["reach"] += 1
        self.trace.append(dict(event="no_reachable_sample", time_s=self.state.time_s, rejected=rejected))
        return None

    def _matches(self, future, i):
        ids = self.binding.body_ids
        data = self.env.sim.data._data
        error, angle = pose_replay_error(
            future.positions[i], future.rotations[i], data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3)
        )
        return (
            future.epoch == self.epoch
            and abs(self.state.time_s - future.times[i]) < 1e-5
            and error <= REPLAY_POSITION_TOLERANCE_M
            and angle <= REPLAY_ROTATION_TOLERANCE_RAD
        )

    def _approach(self):
        if self.gate == "controlled":
            # A retry starts only after the ordinary release, withdrawal and parking check.
            conditions = self.env.get_metrics()["success"]["subconditions"]
            clear_ticks = self.last_tick - self.last_near_tick
            if clear_ticks <= 2 * self.env._control_steps or not conditions.get("released", False):
                self.abort("rail_not_released")
                return False
            self.epoch += 1
            self.gate = "free"
        self.seated_height = None
        self.tow_speed = 0.0
        self.pinch_steps = 0
        self.velocity_tick = None
        self.transition("approach")
        if not (yield from self._stage()) and self.gate == "free":
            self.abort("cab_hover_timeout")
            return False
        self._clear_contact_plan()

        self.transition("intercept")
        for _ in range(4):
            if self.gate != "free":
                return True
            future = self._contact_prediction = self.forecast()
            plan = self.contact_plan = self._select_plan(future)
            if plan is not None:
                self.trace.append(dict(event="commit", close_s=plan.close_at_s, contact_s=plan.contact_time_s))
                # Use acceleration feedforward when the passive cab traverses the pinch tolerance in a control period.
                cab_steps = np.diff(future.positions[: len(plan.times), 0], axis=0)
                moving_cab = np.max(np.linalg.norm(cab_steps, axis=1)) > rail.GRIP_COMMAND_LIMIT_M
                for i, clock in enumerate(plan.times[:-1]):
                    if self.gate != "free":
                        return True
                    if not self._matches(future, i):
                        self.trace.append(dict(event="divergence", time_s=self.state.time_s))
                        break
                    point, frame, twist, acceleration = plan.sample(clock + self.control_dt / 2)
                    lag = self.controller.kd / self.controller.kp
                    self.orientation = Rotation.from_rotvec(lag[3:] * twist[3:]).as_matrix() @ frame
                    grip = CLOSE if clock + self.control_dt / 2 >= plan.close_at_s else OPEN
                    target = point + lag[:3] * twist[:3]
                    if moving_cab:
                        target += acceleration[:3] / self.controller.kp[:3]
                    yield self._command(target, grip, limit=0.05, rotation_limit=0.5)
            elif len(future.times) > 1 and future.stop_reason != "robot_influence":
                # Track the hover until a different vibration phase makes the pinch reachable.
                for i in range(min(len(future.times) - 1, round(INTERCEPT_REPLAN_S / self.control_dt))):
                    if self.gate != "free":
                        return True
                    if not self._matches(future, i):
                        break
                    self.orientation = self._frame(future.rotations[i, 1])
                    yield self._hover_action(future, i, self._predicted_target(future, i), 0.033)
            else:
                # A short passive prefix can end while the jaws are still travelling.
                grip = 0.0 if future.stop_reason == "robot_influence" else OPEN
                yield self._command(self._eef(), grip)
            self._clear_contact_plan()
        if self.gate == "free":
            self.abort("cab_intercept_missed")
            return False
        return True

    def _short_docking_runout(self):
        state = self.env.task_state
        parked_head = rail.travel_direction(state) * state["station_position_m"] + MAX_COUPLER_SEPARATION_M
        return TRAVEL_LIMIT_M - parked_head < DOCKING_END_CLEARANCE_M + TARGET_HALF_WIDTH_M

    def _track_command(self, target, grip, limit, *, follow_cab=False, brake=False, wagon_goal=None):
        """Use live rail motion for OSC feedforward and keep a pinched cab seated."""
        env = self.env
        model, data = env.sim.model._model, env.sim.data._data
        track = env.track_body_id
        origin, frame = self._rail()
        up = frame[:, 2]
        jacobian = np.zeros((3, model.nv))
        angular = np.zeros_like(jacobian)
        derivative = np.zeros_like(jacobian)
        mujoco.mj_jac(model, data, jacobian, angular, target, track)
        mujoco.mj_jacDot(model, data, derivative, None, target, track)
        velocity = jacobian @ data.qvel
        acceleration = jacobian @ data.qacc + derivative @ data.qvel
        self.rapid_heave |= not self.rolling_rail and abs(up @ acceleration) > RAPID_HEAVE_ACCELERATION_M_S2
        # The OSC displacement is held over the next control interval.
        mid = self.control_dt / 2
        midpoint_acceleration = acceleration.copy()
        if self.velocity_tick == self.last_tick - self.env._control_steps:
            midpoint_acceleration = acceleration + 0.5 * (acceleration - self.previous_rail_acceleration)
        self.previous_rail_acceleration = acceleration.copy()
        self.velocity_tick = self.last_tick

        along = frame[:, 1]
        self.peak_along_track_acceleration = max(self.peak_along_track_acceleration, abs(along @ acceleration))
        axial_docking = False
        relative_velocity = np.zeros(3)
        if follow_cab:
            if not brake:
                relative_velocity = data.qvel[env.travel_dof_id] * along
        else:
            settling_arrival = self.rapid_heave and wagon_goal is None and env._conditions.get("towed_into_station")
            dock_control = self._short_docking_runout() or wagon_goal is not None or settling_arrival
            goal = env.task_state["station_position_m"] if wagon_goal is None else wagon_goal
            remaining = goal - data.qpos[env.wagon_travel_qpos_id]
            # Use cab-relative tracking on a new approach after the nominal tow could not park.
            axial_docking = (
                self.epoch > 0
                and not dock_control
                and abs(remaining) < DOCKING_REGRASP_DISTANCE_M
                and self.peak_along_track_acceleration >= AXIAL_DOCKING_ACCELERATION_M_S2
            )
            # A free wagon coasts in the world frame. Transfer to the moving station frame over its approach.
            approach_width = TARGET_HALF_WIDTH_M
            if dock_control:
                approach_width *= 2
            follow_station = np.clip(2.0 - abs(remaining) / approach_width, 0.0, 1.0)
            velocity -= (1 - follow_station) * along * (along @ velocity)
            acceleration -= (1 - follow_station) * along * (along @ acceleration)
            midpoint_acceleration -= (1 - follow_station) * along * (along @ midpoint_acceleration)
            travel_error = remaining
            if dock_control or (axial_docking and abs(remaining) < AXIAL_BRAKE_DISTANCE_M):
                # Apply velocity feedback before momentum can carry the wagon through the detent.
                travel_error -= follow_station * DOCKING_BRAKE_LOOKAHEAD_S * data.qvel[env.wagon_travel_dof_id]
                target = target + along * (np.clip(travel_error, -limit, limit) - np.clip(remaining, -limit, limit))
            # Cover the tow while the grip is established when roll repeatedly accelerates the consist.
            ramp, speed_limit = (0.55, 0.22) if self.rolling_rail else (0.35, 0.18)
            self.tow_speed = min(self.tow_speed + ramp * self.control_dt, speed_limit)
            relative_velocity = along * np.clip(4.0 * travel_error, -self.tow_speed, self.tow_speed)
            if settling_arrival:
                # Once the visit qualifies, damp wagon motion before it leaves the target band.
                target += along * (along @ (self._roof_target() - target))
                relative_velocity = along * np.clip(5.0 * remaining - data.qvel[env.wagon_travel_dof_id], -0.12, 0.12)
            target = target + frame[:, 0] * (frame[:, 0] @ (self._roof_target() - target))
        kp = self.controller.kp[:3]
        lag = self.controller.kd[:3] / kp
        position = self._eef()
        error = np.clip(target - position, -limit, limit)
        if grip == CLOSE and self._holding() and self.seated_height is None:
            self.seated_height = min(self.grasp_height, up @ (position - origin) - data.qpos[env.normal_qpos_id])
            if self.rapid_heave:
                self.seated_height = max(self.seated_height, self.grasp_height - MAX_PINCH_HEIGHT_DROP_M)
        if self.seated_height is None and follow_cab and grip == CLOSE and self.gate == "controlled":
            # A single pad can hook the eaves if an overshooting wrist rises before the pinch seats.
            error -= up * max(0.0, up @ error)
        if self.seated_height is not None:
            # Rising back to the planned height after a low pinch lifts the train with the hand.
            lift = data.qpos[env.normal_qpos_id]
            lift_speed = data.qvel[env.normal_dof_id]
            rise = lift + self.control_dt * max(0.0, lift_speed)
            if rise > CONTACT_HEIGHT_TOLERANCE_M:
                # Repeated shocks can otherwise ratchet the wrist below the roof pinch.
                settled_height = max(self.grasp_height - MAX_PINCH_HEIGHT_DROP_M, up @ (position - origin) - rise)
                self.seated_height = min(self.seated_height, settled_height)
            setdown = 0.002 if self.rapid_heave else 0.004
            normal_error = (
                self.seated_height - setdown - up @ (position - origin) - max(0.0, 2 * lift + 0.02 * lift_speed)
            )
            error += up * (normal_error - up @ error)
        if self.fast_transverse_motion or axial_docking or self.rapid_heave:
            if not self.fast_transverse_motion:
                self.controller.update()
            # Leave transverse tracking authority while the wheelset takes up the coupler load.
            if self.rapid_heave:
                # A held action spans much of a rapid vibration cycle. Bound the acceleration lead.
                angle = 2 * np.pi * RAPID_TRACK_FREQUENCY_HZ * self.control_dt
                rail_velocity = np.cos(angle) * velocity + self.control_dt * np.sinc(angle / np.pi) * acceleration
                linear = rail_velocity + relative_velocity + 12.0 * error
            else:
                linear = (velocity + relative_velocity) + self.control_dt * midpoint_acceleration + 7.0 * error
            if not follow_cab:
                # Bound longitudinal wrist motion while towing into the moving detent.
                track_speed = along @ (jacobian @ data.qvel)
                if axial_docking:
                    # Keep the pads on the roof while the locomotive surges relative to the track.
                    reference_speed = track_speed + data.qvel[env.travel_dof_id]
                    limit_relative = AXIAL_CAB_SLIP_SPEED_M_S
                else:
                    if self.rapid_heave:
                        reference_speed = along @ rail_velocity
                    else:
                        reference_speed = follow_station * track_speed
                        reference_speed += self.control_dt * (along @ midpoint_acceleration)
                    limit_relative = 0.16 if self.rolling_rail else 0.12
                relative = along @ linear - reference_speed
                linear += along * (np.clip(relative, -limit_relative, limit_relative) - relative)
            turn = angular @ data.qvel + 6.0 * orientation_error(self._frame(frame), self._eef_rotation())
            displacement = _held_osc_displacement(self.controller, self.control_dt, np.r_[linear, turn])
            turn = np.clip(displacement[3:], -0.25, 0.25)
            self.orientation = Rotation.from_rotvec(turn).as_matrix() @ self._eef_rotation()
            return self._command(position + displacement[:3], grip, limit=0.05, rotation_limit=0.5)
        velocity += relative_velocity
        delta = 2.0 * error + lag * (velocity + mid * acceleration) + mid * velocity + midpoint_acceleration / kp
        wrist_lead = (self.controller.kd[3:] / self.controller.kp[3:] + mid) * (angular @ data.qvel)
        self.orientation = Rotation.from_rotvec(wrist_lead).as_matrix() @ self._frame(frame)
        return self._command(position + delta, grip, limit=0.05, rotation_limit=0.5)

    def _pinch_command(self, hold):
        target = self._roof_target()
        # Side contact with the roof may precede the planned pinch. Center the open pads first.
        miss = self._rail()[1].T @ (target - self._eef())
        centered = np.max(np.abs(miss)) < 0.012
        holding = self._holding()
        grip = CLOSE if centered or self.seated_height is not None or holding else OPEN
        if grip == CLOSE and self.seated_height is None and not holding:
            # The finger housings can straddle the eaves while both pads are still above them.
            self.pinch_steps += 1
            descent = np.clip((self.pinch_steps - 2) * 0.0025, 0.0, self.grasp_height - rail.GRASP_HEIGHT_M)
            lift = max(0.0, self.env.sim.data._data.qpos[self.env.normal_qpos_id])
            target -= self._rail()[1][:, 2] * (descent + 2 * lift)
        brake = self.seated_height is not None and self._near_docking_regrasp()
        return self._track_command(target, grip, 0.025, follow_cab=True, brake=brake)

    def _near_docking_regrasp(self):
        if self.phase == "station_regrasp":
            return True
        if self.phase != "regrasp" or not self._short_docking_runout():
            return False
        env = self.env
        wagon = env.sim.data._data.qpos[env.wagon_travel_qpos_id]
        return abs(env.task_state["station_position_m"] - wagon) <= DOCKING_REGRASP_DISTANCE_M

    def _confirm_grasp(self, steps):
        """Try the live pinch in place, then clear and recenter if contact does not settle."""
        regrasp = self.phase in ("regrasp", "station_regrasp")
        if regrasp:
            # Preserve the seated wrist while trying to catch a slipping locomotive near the detent.
            if not self._near_docking_regrasp():
                self.seated_height = None
            self.pinch_steps = 0
            self.tow_speed = 0.0
        first_attempt = min(steps, 6 if regrasp else 12)
        if (yield from super()._confirm_grasp(first_attempt)):
            return True

        # Clear the eaves with open jaws before descending onto the live cab again.
        self.seated_height = None
        self.pinch_steps = 0
        clearance = 0.025
        remaining = steps - first_attempt
        for _ in range(min(10, remaining)):
            _, frame = self._rail()
            target = self._roof_target() + clearance * frame[:, 2]
            yield self._track_command(target, OPEN, 0.025, follow_cab=True)
            remaining -= 1
            miss = frame.T @ (self._eef() - self._roof_target())
            if miss[2] >= 0.018 and np.linalg.norm(miss[:2]) <= 0.012 and self._opening() >= self.pinch_width + 0.01:
                break
        else:
            return False
        for _ in range(min(8, remaining)):
            yield self._track_command(self._roof_target(), OPEN, 0.025, follow_cab=True)
            remaining -= 1
            miss = self._rail()[1].T @ (self._eef() - self._roof_target())
            if np.max(np.abs(miss)) < 0.012:
                return (yield from super()._confirm_grasp(remaining))
        return False

    def _tow_command(self, target, drag_limit):
        return self._track_command(target, CLOSE, drag_limit)

    def _drive_wagon_to(self, goal, steps, *, recovery=False):
        env = self.env
        regrasped = False
        for _ in range(steps):
            data = env.sim.data._data
            remaining = goal - data.qpos[env.wagon_travel_qpos_id]
            if self._at_station(remaining, abs(data.qvel[env.wagon_travel_dof_id])):
                return True
            if recovery and self.rapid_heave and not self._holding() and self._opening() < self.pinch_width - 0.004:
                if regrasped or not self._has_braking_runout():
                    return False
                phase = self.phase
                self.transition("station_regrasp")
                if not (yield from self._confirm_grasp(self.grasp_recovery_steps)):
                    return False
                self.transition(phase)
                regrasped = True
                continue
            along = self._rail()[1][:, 1]
            lead = np.clip(remaining, -rail.DRAG_LEAD_M, rail.DRAG_LEAD_M)
            target = self._roof_target() + along * lead
            if recovery:
                yield self._track_command(target, CLOSE, rail.DRAG_LEAD_M, wagon_goal=goal)
            else:
                yield self._tow_command(target, rail.DRAG_LEAD_M)
        return False

    def _reenter_station(self, station):
        """Back out of an unqualified docking and approach again through the coupler."""
        env = self.env
        direction = rail.travel_direction(env.task_state)
        for approach_lengths, steps in ((2, STATION_REENTRY_STEPS), (4, STATION_REENTRY_STEPS + 25)):
            self.transition("station_regrasp")
            if not self._holding() and not (yield from self._confirm_grasp(self.grasp_recovery_steps)):
                return False
            backout = station - direction * (TARGET_HALF_WIDTH_M + approach_lengths * MIN_APPROACH_TOW_M)
            self.transition("station_backout")
            yield from self._drive_wagon_to(backout, steps, recovery=True)
            self.transition("station_reentry")
            if not (yield from self._drive_wagon_to(station, steps, recovery=True)):
                return False
            if env.get_metrics()["success"]["subconditions"].get("towed_into_station"):
                break
        return True

    def _station_reentry_has_margin(self):
        # A slip during corrective backing should leave time to brake within the station's approach margin.
        drift = 0.5 * self.peak_along_track_acceleration * DOCKING_BRAKE_LOOKAHEAD_S**2
        return drift <= TARGET_HALF_WIDTH_M

    def _can_reenter_station(self):
        return self._station_reentry_has_margin() or (
            self.rapid_heave and self._holding() and self._has_braking_runout()
        )

    def _retry_unqualified_park(self):
        return self.rapid_heave and self._has_braking_runout()

    def _has_braking_runout(self):
        env = self.env
        data = env.sim.data._data
        position = data.qpos[env.travel_qpos_id]
        speed = abs(data.qvel[env.travel_dof_id])
        # Reserve a control interval of head travel while the brake responds.
        drift = speed * self.control_dt + 0.5 * self.peak_along_track_acceleration * self.control_dt**2
        return TRAVEL_LIMIT_M - abs(position) > TARGET_HALF_WIDTH_M + drift

    def _release(self):
        """Open while following the roof, then clear both vehicles in the moving rail frame."""
        self.transition("release")
        env = self.env
        conditions = env.get_metrics()["success"]["subconditions"]
        brake = conditions.get("inside_target", False)
        if brake:
            station = env.task_state["station_position_m"]
            if not (yield from self._drive_wagon_to(station, rail.OPEN_TIMEOUT_STEPS)):
                self.abort("parking_brake_timeout")
                return False
            conditions = env.get_metrics()["success"]["subconditions"]
            if (
                conditions.get("wagon_seated")
                and not conditions.get("towed_into_station")
                and self._can_reenter_station()
            ):
                if not (yield from self._reenter_station(station)):
                    self.trace.append(dict(event="station_reentry_incomplete", time_s=float(self.state.time_s)))
                    brake = env._conditions.get("inside_target", False)
                self.transition("release")
        offset = self._rail()[1].T @ (self._eef() - self._roof_target())
        # The outer roof is wider than the portion between the closed pads.
        for _ in range(rail.OPEN_TIMEOUT_STEPS):
            frame = self._rail()[1]
            target = self._roof_target() + frame @ offset
            if brake:
                data = env.sim.data._data
                error = env.task_state["station_position_m"] - data.qpos[env.wagon_travel_qpos_id]
                target += frame[:, 1] * np.clip(error, -rail.STATION_TOLERANCE_M, rail.STATION_TOLERANCE_M)
            yield self._track_command(target, OPEN, 0.025, follow_cab=True, brake=brake)
            if self._opening() >= rail.RELEASE_OPENING_M and not self.binding.contact(self.env.sim.data._data):
                break
        else:
            self.abort("rail_release_blocked")
            return False
        self.seated_height = None
        self.transition("withdraw")
        for _ in range(rail.RETREAT_TIMEOUT_STEPS):
            origin, frame = self._rail()
            height = frame[:, 2] @ (self._eef() - origin)
            # Clear vertically before holding still, so the vibrating roof cannot re-enter the release radius.
            clear_height = rail.RETREAT_HEIGHT_M - rail.GRIP_COMMAND_LIMIT_M
            if height >= clear_height and env.get_metrics()["success"]["subconditions"]["released"]:
                return True
            offset[2] = min(
                rail.RETREAT_HEIGHT_M - self.grasp_height, offset[2] + rail.RETREAT_SPEED_MPS * self.control_dt
            )
            target = self._roof_target() + frame @ offset
            yield self._track_command(target, OPEN, 0.025, follow_cab=True)
        self.abort("rail_withdraw_timeout")
        return False

    def _holding(self):
        age = self.env._physics_step_index - self.last_grasp_tick
        return self.gate == "controlled" and age <= self.env._control_steps


class MJWarpRailReturnFutureOracle(MJWarpHostSync, RailReturnFutureOracle):
    """Use the synchronized device world for contact observations and passive replay."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        env = self.env
        self.forecaster = MJWarpForecaster(self.batch, self.binding, horizon_s=1.0)
        self.forecaster.permission = lambda: self.gate == "free"
        previous_sample = getattr(self.batch, "sample_observer", None)

        def record_grasp(world, sample):
            if previous_sample is not None:
                previous_sample(world, sample)
            self._record_grasp(round(sample.time / self.batch.dt) - 1)

        self.batch.sample_observer = record_grasp
        self._future_resources.callback(setattr, self.batch, "sample_observer", previous_sample)
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            self.last_tick = env._physics_step_index
            self.last_near_tick = int(self.batch.last_near_tick.numpy()[0])
            contacts = np.flatnonzero(self.batch.contact_history & 2)
            if len(contacts):
                self._influence(self.last_tick - self.batch.steps + int(contacts[0]))

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)

    def _check_clock(self):
        if self.batch.policy_step * self.batch.steps < self.last_tick:
            self.reset()

    def _prepare_action(self, observation, *, time_s):
        super()._prepare_action(observation, time_s=time_s)
        if self.fast_transverse_motion and self.gate == "controlled":
            self.controller.update()

    def _passive_future(self):
        tick = int(self.batch.tick.numpy()[0])
        if tick != self.env._physics_step_index or tick != self.batch.policy_step * self.batch.steps:
            raise RuntimeError("rail forecast requires a synchronized control boundary")
        return self.forecaster.forecast(epoch=self.epoch)

    def _close_task(self):
        if getattr(self, "forecaster", None) is not None:
            self.forecaster.permission = lambda: False
            self.forecaster = None
        super()._close_task()
