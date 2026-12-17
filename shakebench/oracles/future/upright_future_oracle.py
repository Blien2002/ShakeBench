"""Intercept a fallen Upright object, then stand it using the measured in-hand pose."""

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from shakebench.oracles.future.arrival import Segment, blend
from shakebench.oracles.future.base import ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, body_origin_twist, certified_cpu_forecast
from shakebench.oracles.future.passive import passive_source_hash as _source_hash  # noqa: F401 - replay diagnostics
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary import upright_oracle as ordinary
from shakebench.oracles.ordinary.control import ControlProfile, wrench_to_pose_delta
from shakebench.oracles.ordinary.grasp import CONTACT_GRASP_TOLERANCE_M, finger_geom_groups
from shakebench.oracles.ordinary.kinematics import _ArmKinematics, _frame, _slerp, _turn_angle, geom_pairs_clear
from shakebench.oracles.ordinary.motion import CLOSE, OPEN
from shakebench.oracles.ordinary.pick_place_oracle import FINGER_RESPONSE_S

CARTON_PREGRASP_CLEARANCE_M = 0.018


class _MovingDescent:
    """Match the forecast's planar velocity at the end of a descent."""

    def __init__(self, segment, sites, times, plane, *, path=None):
        self.segment = segment
        self.trajectory = CubicSpline(times, sites)
        self.plane = plane
        self.start_s, self.end_s = segment.start_s, segment.end_s
        self.approach = path[0] if path else segment
        self.end_position = self.trajectory(path[-1].end_s if path else self.end_s)

    def sample(self, time_s):
        pos, rot, vel, acc, omega, alpha = self.segment.sample(time_s)
        weight, rate, accel = blend(time_s - self.approach.start_s, self.approach.duration_s)
        at = np.clip(time_s, self.trajectory.x[0], self.trajectory.x[-1])
        delta = self.trajectory(at) - self.end_position
        velocity = self.trajectory(at, 1)
        acceleration = self.trajectory(at, 2)
        return (
            pos + self.plane @ (weight * delta),
            rot,
            vel + self.plane @ (rate * delta + weight * velocity),
            acc + self.plane @ (accel * delta + 2 * rate * velocity + weight * acceleration),
            omega,
            alpha,
        )


class UprightFutureOracle(ShakeBenchFutureOracle, ordinary.UprightOracle):
    """Use a clocked approach and a contact-gated, object-relative manipulation servo."""

    thick_box = False
    require_control_step = True
    max_forecasts_per_epoch = 12
    # The timed reference supplies velocity and acceleration. A second action
    # ramp delays the wrist into the closing fingers on the final approach.
    control_profile = ControlProfile(position_limit_m=0.02, rotation_limit=0.65, rotation_error="rotvec")

    def __init__(
        self,
        env,
        *,
        horizon_s=2.0,
        verification_timeout_s=50.0,
        prefer_center_placement=True,
        wine_body_pinch=True,
    ):
        if not 1.0 <= horizon_s <= 2.0 or not 3.0 <= verification_timeout_s <= 60.0:
            raise ValueError("expected a 1–2 s forecast and 3–60 s verification budget")
        if not all(isinstance(x, bool) for x in (prefer_center_placement, wine_body_pinch)):
            raise ValueError("placement and pinch selectors must be boolean")
        self.horizon_s = horizon_s
        self.verification_timeout_s = verification_timeout_s
        self.prefer_center_placement = prefer_center_placement
        self.wine_body_pinch = wine_body_pinch
        super().__init__(env)

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        model = env.sim.model._model
        self.binding = PassiveBinding(env)
        self.binding.body_ids = [env.object_body_id, env.table_body_id]
        self.fingers = finger_geom_groups(model)
        collision_mask = (model.geom_contype | model.geom_conaffinity) != 0
        collision_geoms = np.flatnonzero(self.binding.robot_geoms & collision_mask)
        self.table_pairs = [(int(geom), env.table_geom_id) for geom in collision_geoms]
        self.table_robot_geoms = set(collision_geoms)
        jaw_limits = model.actuator_ctrlrange[self.binding.finger_actuators]
        self.jaw_stroke = float(np.sum(jaw_limits[:, 1] - jaw_limits[:, 0]))
        self.epoch, self.forecast_calls = 0, 0
        self.epoch_forecast_calls = 0
        self.gate = "free"
        self.future = self.path = self.pregrasp_width = None
        self.forecast_log, self.contact_events, self.intercept_log = [], [], []
        self.pinch_time = -np.inf
        self.last_near = -np.inf
        self.sign = 1
        self.regrasp_offset_m = 0.0
        self.prefer_regrasp_sign = False
        self.regrasp_tilt = False
        self.carton_recovery = False
        self.neck_recovery = False
        self.standing_joint_reference = None
        self.carton_deck_axis = None
        if self.object_id == "boxed_drink":
            self.carton_first_grasp_width_m = None
            self.carton_regrasp_raised = False
            self.carton_widths_m = np.ptp(self._points[:, :2], axis=0)
            self.thick_box = self.carton_widths_m.min() + 2 * CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke
            self.carton_gripper_pairs = [
                (gripper_geom, object_geom)
                for gripper_geom in env.gripper_geom_ids
                for object_geom in env.object_geom_ids
            ]
        if self.object_id == "wine_bottle" and self.wine_body_pinch:
            self.bottle_pinch_point = model.body_ipos[env.object_body_id].copy()
            # When the camera side faces away from the neck, the wrist swings below the pinch during the turn.
            if self._eef_rotation()[:, 1] @ self._object()[1][:, 2] < 0:
                self.bottle_pinch_point[2] += 0.032
        self._bind_physics()

    def _bind_physics(self):
        self._observe_physics(self._observe)

    def _observe(self, time_s, policy_step=False):
        data = self.env.sim.data._data
        if self.binding.contact(data, 0.002):
            self.last_near = time_s
            if self.binding.contact(data):
                self._influence(time_s, self._pinched())

    def _pinched(self):
        if self.object_id == "boxed_drink" and self.phase == "pinch" and self.grip != CLOSE:
            return False
        touched = self._touched()
        return all(group & touched for group in self.fingers)

    def _influence(self, time_s, pinched):
        if self.gate == "free":
            self.gate = "controlled"
            self.contact_events.append(dict(time_s=float(time_s), epoch=self.epoch, phase=self.phase))
            self.path = self.future = None
            self.close_at = self.pregrasp_width = None
            self.motion.hold_target = None
            self.orientation = self._eef_rotation()
        if pinched:
            self.pinch_time = time_s

    def _prepare_action(self, observation, *, time_s):
        if self.env._physics_step_index < self.start_tick:
            self.reset()
        super()._prepare_action(observation, time_s=time_s)

    def _close_task(self):
        self.path = self.future = self.close_at = self.pregrasp_width = None
        super()._close_task()
        self.device_forecaster = None

    def _native_future(self):
        return certified_cpu_forecast(self.env, self.binding, round(self.horizon_s / self.control_dt), self.epoch)

    def forecast(self):
        self._require_open()
        if self.future is not None:
            raise RuntimeError("only one future per planning window")
        if self.gate != "free" or self.binding.contact(self.env.sim.data._data):
            raise RuntimeError("Upright passive replay requires freedom from robot influence")
        if self.env._physics_step_index % self.env._control_steps:
            raise RuntimeError("Upright forecast requires a complete control boundary")
        self.future = self._native_future()
        self.forecast_calls += 1
        self.epoch_forecast_calls += 1
        self.forecast_log.append(
            dict(
                start_s=float(self.future.times[0]),
                end_s=float(self.future.times[-1]),
                reason=self.future.stop_reason,
                epoch=self.epoch,
                source=self.future.source_hash,
            )
        )
        return self.future

    def _grasp_frame(self, centre, rotation, table):
        up = table[:, 2]
        axis = rotation[:, 2]
        if self.object_id == "wine_bottle":
            if self.wine_body_pinch and not self.neck_recovery:
                point = self.bottle_pinch_point
                rise, width = 0.003, 0.067
            else:
                point, rise, width = (0, 0, ordinary.BOTTLE_GRASP_Z_M), -ordinary.PAD_CENTRE_BEHIND_SITE_M, 0.026
        elif self.object_id == "tomato_soup_can":
            point, rise, width = (0.0, 0.0, 0.010), 0.004, 0.066
        else:
            spec = ordinary.RIGID_GRASPS[self.object_id]
            point, rise = spec["point"], spec["site_rise_m"]
            width = 0.063
            # A failed setdown can leave the carton resting on its other face.
            if self.object_id == "boxed_drink":
                on_y = abs(up @ rotation[:, 1]) > abs(up @ rotation[:, 0])
                width = self.carton_widths_m[0 if on_y else 1]
                if self.regrasp_offset_m:
                    point = (point[0], point[1], point[2] + self.regrasp_offset_m)
        site = centre + rotation @ point + rise * up
        frame = _frame(np.cross(up, axis), -up)
        if self.object_id in {"boxed_drink", "wine_bottle"} and self.regrasp_tilt:
            # A pitched approach brings the wrist toward the Panda's base while keeping the closing axis.
            pitch = -0.26 * np.sign(frame[:, 1] @ (site - self.base))
            tilted = Rotation.from_rotvec(pitch * frame[:, 0]).as_matrix() @ frame
            site += ordinary.PAD_CENTRE_BEHIND_SITE_M * (tilted[:, 2] - frame[:, 2])
            frame = tilted
        return site, frame, width

    def _live_frame(self):
        return self._grasp_frame(*self._object(), self._table()[1])

    @staticmethod
    def _signed(rotation, sign):
        return rotation * [sign, sign, 1]

    def _choose_path(self, future):
        now, dt = self.state.time_s, self.control_dt
        eef, wrist = self._eef(), self._eef_rotation()
        ik = _ArmKinematics(self.env)
        frames = [self._grasp_frame(p[0], *r) for p, r in zip(future.positions, future.rotations)]
        sites = np.array([site for site, _, _ in frames])
        jaw_speed = self.jaw_stroke * self.env.robots[0].gripper["right"].speed / (2 * dt)
        opening_now = self.grasp.finger_opening()
        hover_height = 0.065 if self.thick_box else 0.045
        if self.object_id == "boxed_drink" and self.epoch > 0:
            if self.carton_first_grasp_width_m is None or self.carton_regrasp_raised:
                hover_height = 0.080
        preshape = False
        if self.object_id == "boxed_drink" and len(sites) > 1:
            # Measure sliding in the deck frame so a carton riding a tilted table keeps its full approach clearance.
            relative = np.einsum("ni,nij->nj", future.positions[:, 0] - future.positions[:, 1], future.rotations[:, 1])
            slip_speed = np.median(np.linalg.norm(np.diff(relative[:, :2], axis=0), axis=1)) / dt
            close_time = dt + (self.jaw_stroke - frames[0][2]) / jaw_speed
            preshape = slip_speed * close_time > CONTACT_GRASP_TOLERANCE_M
            if preshape:
                # A rolling carton's projected width includes both transverse edges.
                frames = [
                    (site, frame, np.abs(frame[:, 0] @ rot[0, :, :2]) @ self.carton_widths_m)
                    for (site, frame, _), rot in zip(frames, future.rotations)
                ]
        candidates = []
        for i, event in enumerate(future.times):
            remaining = event - now
            if remaining < 4 * dt or i + 1 >= len(sites):
                continue
            site, frame, width = frames[i]
            up = future.rotations[i, 1, :, 2]
            hover = site + hover_height * up
            # Include jaw travel from the planned approach opening and one servo response period.
            opening = min(self.jaw_stroke, opening_now + jaw_speed * max(0, remaining - 0.40))
            if preshape:
                opening = min(self.jaw_stroke, width + CARTON_PREGRASP_CLEARANCE_M)
            jaw_travel_s = max(0.0, opening - width) / jaw_speed
            delay = dt + jaw_travel_s
            if self.object_id == "tomato_soup_can":
                # A rolling can may leave the jaws on the next tick. Start closing on a control boundary.
                delay = np.ceil((FINGER_RESPONSE_S + jaw_travel_s) / dt) * dt
            descend = max(0.40, delay + 2 * dt)
            transit = remaining - descend
            staged = transit >= max(dt, 1.65 * np.linalg.norm(hover - eef) / 0.36)
            # An aligned wrist can finish a descent inside a short forecast
            # without first climbing back to a separate hover waypoint.
            offset = eef - site
            height = float(offset @ up)
            direct = (
                0 <= height <= 0.070
                and np.linalg.norm(offset - height * up) <= 0.025
                and remaining >= max(delay, 1.875 * np.linalg.norm(offset) / 0.26)
            )
            j = max(0, i - max(1, round(delay / dt)))
            movement = np.linalg.norm(sites[j : i + 2] - site, axis=1).max()
            for sign in (1, -1):
                rotation = self._signed(frame, sign)
                angle = _turn_angle(wrist, rotation)
                cost = remaining + 80 * movement + 0.15 * angle
                if self.object_id == "wine_bottle" and self.prefer_regrasp_sign and sign < 0:
                    cost += 2.0
                if staged and 1.65 * angle <= 3.8 * transit:
                    candidates.append((False, cost, i, sign, rotation, delay, transit, hover))
                if direct and angle < 0.35 and 1.875 * angle <= 2.5 * remaining:
                    candidates.append((True, cost, i, sign, rotation, delay, 0, eef))
        for direct, _, i, sign, rotation, delay, transit, hover in sorted(candidates, key=lambda x: x[:2]):
            site = sites[i]
            waypoints = [(site, rotation)] if direct else [(hover, rotation), (site, rotation)]
            if ik.path_margin(waypoints, minimum_margin=0.025) < 0.025:
                continue
            self.sign = sign
            self.pregrasp_width = min(self.jaw_stroke, frames[i][2] + CARTON_PREGRASP_CLEARANCE_M) if preshape else None
            if direct:
                self.path = (Segment(now, future.times[i] - now, eef, site, wrist, rotation),)
            else:
                self.path = (
                    Segment(now, transit, eef, hover, wrist, rotation),
                    Segment(now + transit, future.times[i] - now - transit, hover, site, rotation, rotation),
                )
            # The wider pinch has little spare jaw travel for positional error during descent.
            if self.thick_box or (
                self.object_id == "boxed_drink" and frames[i][2] + CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke
            ):
                last = self.path[-1]
                axes = future.rotations[0, 1, :, :2]
                plane = axes @ axes.T
                overlap = (future.times >= last.start_s - 1e-8) & (future.times <= last.end_s + 1e-8)
                speed = np.linalg.norm(np.diff(sites[overlap], axis=0) @ plane, axis=1) / dt
                if self.thick_box:
                    # Track the centre before entering the narrow jaw clearance.
                    self.path = tuple(
                        _MovingDescent(seg, sites, future.times, plane, path=self.path) for seg in self.path
                    )
                elif len(speed) >= 3 and np.median(speed) > 0.12:
                    self.path = (*self.path[:-1], _MovingDescent(last, sites, future.times, plane))
            self.close_at = future.times[i] - delay
            # Keep squeezing through measured jaw lag while the same passive
            # window still places the object between the fingers.
            self.dwell_until = future.times[i]
            for j in range(i + 1, min(i + 7, len(sites))):
                if np.linalg.norm(sites[j] - site) > CONTACT_GRASP_TOLERANCE_M:
                    break
                self.dwell_until = future.times[j]
            if isinstance(self.path[-1], _MovingDescent) and not self.carton_recovery:
                self.dwell_until = min(future.times[-1], self.dwell_until + 0.25)
            self.intercept_log.append(
                dict(
                    time_s=now,
                    event_s=float(future.times[i]),
                    close_s=float(self.close_at),
                    target=site.tolist(),
                    epoch=self.epoch,
                    direct=direct,
                )
            )
            return True
        if self.object_id == "boxed_drink" and self.epoch > 0:
            self._log("carton_regrasp_plan_exhausted", epoch=self.epoch, ik_candidates=len(candidates))
        return False

    def _matches(self):
        f, now = self.future, self.state.time_s
        i = int(np.argmin(np.abs(f.times - now)))
        if abs(f.times[i] - now) > self.control_dt * 0.02:
            return False
        data = self.env.sim.data._data
        ids = self.binding.body_ids
        pos, angle = pose_replay_error(f.positions[i], f.rotations[i], data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3))
        if pos <= REPLAY_POSITION_TOLERANCE_M and angle <= REPLAY_ROTATION_TOLERANCE_RAD:
            return True
        if self.object_id != "tomato_soup_can" and not (self.object_id == "wine_bottle" and self.wine_body_pinch):
            return False
        # The cylindrical body can roll without changing which surface the jaws grasp.
        # Bound the resulting pose error at the pinch and on the support separately.
        table_pos, table_angle = pose_replay_error(
            f.positions[i, 1], f.rotations[i, 1], data.xpos[ids[1]], data.xmat[ids[1]].reshape(3, 3)
        )
        site, frame, _ = self._grasp_frame(f.positions[i, 0], *f.rotations[i])
        live_site, live_frame, _ = self._live_frame()
        return (
            table_pos <= 0.001
            and table_angle <= 0.01
            and np.linalg.norm(site - live_site) <= 0.002
            and _turn_angle(frame, live_frame) <= 0.02
        )

    def _advance_pregrasp(self, future, *, steps=None):
        """Lower the open hand through qualified samples until a timed intercept is reachable."""
        count = len(future.times) if steps is None else min(len(future.times), steps + 1)
        for i in range(1, count):
            if self.future is None or not self._matches():
                return
            site, frame, _ = self._grasp_frame(future.positions[i, 0], *future.rotations[i])
            wrist = self._eef_rotation()
            self.sign = min((1, -1), key=lambda sign: _turn_angle(wrist, self._signed(frame, sign)))
            self.orientation = self._signed(frame, self.sign)
            up = future.rotations[i, 1, :, 2]
            offset = self._eef() - site
            height = offset @ up
            clearance = 0.045
            if np.linalg.norm(offset - height * up) < 0.024 and _turn_angle(wrist, self.orientation) < 0.25:
                clearance = np.clip(height - 0.50 * self.control_dt, 0.010, clearance)
            yield self._command(site + clearance * up, OPEN, limit=0.04, rotation_limit=0.8)

    def _gripper_closing_on_carton(self, *, wide_retry=False, confirming=False):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        closest_points = np.empty((2, 3))
        twist = np.empty((2, 6))
        for gripper, carton in self.carton_gripper_pairs:
            distance = mujoco.mj_geomDistance(model, data, gripper, carton, 0.018, closest_points.ravel())
            if distance >= 0.018:
                continue
            if distance == 0.0 and self.epoch == 0 and not self.binding.contact(data, 0.002):
                # A mesh query can return zero without a native contact. Check the other finger pairs.
                self._log("unconfirmed_zero_distance", geom=int(gripper))
                continue
            if distance <= 0.0:
                return True
            for index, geom in enumerate((gripper, carton)):
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, twist[index], 0)
            velocities = twist[:, 3:] + np.cross(twist[:, :3], closest_points - data.geom_xpos[[gripper, carton]])
            closing_speed = (velocities[0] - velocities[1]) @ (closest_points[1] - closest_points[0]) / distance
            if wide_retry:
                # Allow one control period to brake and one to lift clear of an approaching face.
                if distance <= 2 * self.control_dt * closing_speed:
                    return True
                continue
            # A pre-shaped hand can slow before crossing the carton. Recheck its time to contact.
            confirm_open_hand = confirming and self.pregrasp_width is None
            if closing_speed > 0.0 and (
                confirm_open_hand or self.epoch > 0 or distance <= self.control_dt * closing_speed
            ):
                return True
        return False

    def _approach(self):
        dt = self.control_dt
        carton = self.object_id == "boxed_drink"
        first_width = self.carton_first_grasp_width_m if carton else None
        wide_retry = (
            self.epoch > 0 and first_width is not None and first_width + CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke
        )
        last_closing_s = -np.inf
        self.phase = "intercept"
        while self.gate == "free":
            if self.future is None:
                if self.epoch_forecast_calls >= self.max_forecasts_per_epoch:
                    return False
                self.forecast()
            if not self._matches():
                self.future = self.path = None
                continue
            if self.path is None and not self._choose_path(self.future):
                # Keep a short certified prefix long enough to reach pregrasp.
                f = self.future
                if f.stop_reason != "robot_influence" and 1 < len(f.times) < round(self.horizon_s / dt):
                    yield from self._advance_pregrasp(f)
                    self.future = None
                    continue
                if f.stop_reason != "robot_influence" and (self.carton_recovery or self.neck_recovery):
                    yield from self._advance_pregrasp(f, steps=8)
                    self.future = None
                    continue
                i = min(4, len(f.times) - 1)
                site, frame, _ = self._grasp_frame(f.positions[i, 0], *f.rotations[i])
                self.orientation = min(
                    (frame, self._signed(frame, -1)), key=lambda r: _turn_angle(r, self._eef_rotation())
                )
                target = site + 0.045 * f.rotations[i, 1, :, 2]
                for _ in range(5):
                    if self.future is None or not self._matches():
                        break
                    yield self._command(target, OPEN, limit=0.04, rotation_limit=0.8)
                self.future = None
                continue
            now = self.state.time_s
            first, last = self.path[0], self.path[-1]
            segment = first if now + dt / 2 < first.end_s else last
            raise_for_clearance = wide_retry and not self.carton_regrasp_raised
            confirming = now - last_closing_s <= dt + 1e-8
            if (
                carton
                and segment is not last
                and self._gripper_closing_on_carton(wide_retry=raise_for_clearance, confirming=confirming)
            ):
                if raise_for_clearance or confirming:
                    # A wide pinch can need more clearance during transit than a clear descent.
                    self.carton_regrasp_raised |= raise_for_clearance
                    up = self._table()[1][:, 2]
                    self.orientation = self._eef_rotation()
                    yield self._command(self._eef() + 0.035 * up, OPEN, limit=0.040)
                    self.future = self.path = None
                    last_closing_s = -np.inf
                    continue
                last_closing_s = now
            pos, rot, vel, acc, omega, alpha = segment.sample(now + dt / 2)
            lag = self.controller.kd / self.controller.kp
            self.orientation = Rotation.from_rotvec(lag[3:] * omega + alpha / self.controller.kp[3:]).as_matrix() @ rot
            self.phase = "descend" if segment is last else "intercept"
            grip = OPEN
            if now + 1e-6 >= self.close_at:
                grip = CLOSE
            elif self.pregrasp_width is not None:
                delta = self.grasp.finger_opening() - self.pregrasp_width
                # A zero Panda command holds the actuator target between its 8 mm jaw increments.
                grip = np.sign(delta) if abs(delta) > 0.004 else 0.0
            target = pos + lag[:3] * vel + acc / self.controller.kp[:3]
            wine_descent = (
                self.object_id == "wine_bottle"
                and self.wine_body_pinch
                and self.epoch > 0
                and not self.neck_recovery
                and not self.regrasp_tilt
                and segment is last
            )
            if wine_descent or (segment is last and isinstance(segment, _MovingDescent) and not self.carton_recovery):
                future = self.future
                index = int(np.argmin(np.abs(future.times - now)))
                site, frame, width = self._grasp_frame(future.positions[index, 0], *future.rotations[index])
                up = future.rotations[index, 1, :, 2]
                error = site - self._eef()
                side_error = abs(error @ frame[:, 0])
                margin = max(0.004, 0.5 * (self.grasp.finger_opening() - width)) + 0.003
                if self.thick_box:
                    # Delay the squeeze until the fingertips have cleared the upper corners.
                    margin = min(margin, 0.007)
                    if error @ up < -0.025:
                        grip = OPEN
                if side_error > margin or np.linalg.norm(error - up * (error @ up)) > 0.018:
                    # Stay above the object until both fingers can clear its sides.
                    clearance = 0.055 if wine_descent or self.thick_box else 0.030
                    target += max(0.0, clearance + (site - target) @ up) * up
                    grip = OPEN
            yield self._command(target, grip, limit=0.05, rotation_limit=1.0)
            if self.path is not None and self.state.time_s >= self.dwell_until - 1e-8:
                self.future = self.path = None
        initial_bottle_pinch = (
            self.object_id == "wine_bottle" and self.wine_body_pinch and self.epoch == 0 and self.phase == "descend"
        )
        self.phase = "pinch"
        close_steps = 0
        waited_for_alignment = False
        for step in range(24 + ordinary.CLOSE_STEPS):
            if step == 24 and not waited_for_alignment:
                break
            site, frame, expected_width = self._live_frame()
            self.orientation = self._signed(frame, self.sign)
            aperture = self.grasp.finger_opening()
            width_fits = aperture >= 0.45 * expected_width
            grip, limit = CLOSE, 0.02
            closing = True
            settled = close_steps >= ordinary.CLOSE_STEPS
            ready_to_lift = settled
            if carton:
                pads = self.pads & self._touched()
                up = self._table()[1][:, 2]
                velocity, _ = self._table_velocity(site)
                planar_velocity = velocity - up * (up @ velocity)
                if np.linalg.norm(planar_velocity) > 0.06:
                    error = site - self._eef()
                    height_error = error @ up
                    off_center = np.linalg.norm(error - up * height_error) > 0.014
                    # Closing high makes the fingertip shells catch the top edges before the pads reach the sides.
                    if (height_error < -0.010 or off_center) and not pads:
                        grip = OPEN
                        closing = False
                        waited_for_alignment = True
                        if expected_width + 2 * CARTON_PREGRASP_CLEARANCE_M < self.jaw_stroke:
                            offset = abs(error @ frame[:, 0])
                            opening = min(self.jaw_stroke, expected_width + CARTON_PREGRASP_CLEARANCE_M + 2 * offset)
                            opening_error = aperture - opening
                            grip = np.sign(opening_error) if abs(opening_error) > 0.004 else 0.0
                    site = site + self.controller.kd[:3] / self.controller.kp[:3] * planar_velocity
                    limit = 0.045
                # Alignment and pre-shaping do not count toward the closing dwell.
                close_steps = close_steps if closing else 0
                settled = close_steps >= ordinary.CLOSE_STEPS
                early_lift = self.carton_recovery or expected_width + CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke
                ready_to_lift = (
                    close_steps > 0
                    and aperture >= expected_width - 2 * CONTACT_GRASP_TOLERANCE_M
                    and ((settled and bool(pads)) or (early_lift and pads == self.pads))
                )
                if settled and not width_fits:
                    return False
            elif initial_bottle_pinch and close_steps == 0 and not self._pinched():
                # Early shell contact can start live control with the wrist outside the body pinch.
                error = site - self._eef()
                margin = max(0.004, 0.5 * (aperture - expected_width)) + 0.003
                if abs(error @ frame[:, 0]) > margin or error @ frame[:, 2] > 0.010:
                    grip = OPEN
                    closing = False
                    waited_for_alignment = True
            if settled and self.object_id == "wine_bottle" and aperture < 0.010 and not self._pinched():
                # The nearly closed jaws passed the bottle; following it now only pushes it.
                self._log("bottle_pinch_missed", opening_m=aperture)
                return False
            if ready_to_lift and width_fits and self.state.time_s - self.pinch_time <= dt and self._pinched():
                centre, rotation = self._object()
                self.grasp.local_point = rotation.T @ (self.grasp.pad_centre() - centre)
                self.grasp.width = aperture
                if carton and self.carton_first_grasp_width_m is None:
                    self.carton_first_grasp_width_m = aperture
                return True
            yield self._command(site, grip, limit=limit, rotation_limit=0.65)
            close_steps += closing
        return False

    def _rearm(self):
        self.phase = "retract"
        carton = self.object_id == "boxed_drink"
        up = self._table()[1][:, 2]
        target = self._eef() + 0.075 * up
        for step in range(56):
            if step == 32:
                height = (self._eef() - self._object()[0]) @ up
                target += max(0.0, 0.090 - height) * up
            yield self._command(target, OPEN, limit=0.035)
            metrics = self.env.get_metrics()
            supported = metrics["touching_table"]
            if carton and not supported:
                top, table = self._table()
                normal = table[:, 2]
                centre, rotation = self._object()
                heights = (centre - top) @ normal + self._points @ (rotation.T @ normal)
                if not metrics["on_table"] and np.max(heights) < -0.01:
                    self._stop("regrasp_object_fell_off_table")
                    return False
                # A detached box can be within the support tolerance between contact samples.
                supported = metrics["on_table"] and metrics["still"] and abs(np.min(heights)) <= 0.003
            if (
                self.state.time_s - self.last_near >= 2 * self.control_dt
                and self.grasp.finger_opening() > 0.073
                and np.dot(self._eef() - self._object()[0], up) > 0.070
                and supported
            ):
                self.epoch += 1
                self.epoch_forecast_calls = 0
                self.gate = "free"
                if carton:
                    self.carton_regrasp_raised = False
                self.pinch_time = -np.inf
                return True
        self._stop("regrasp_clearance_timeout")
        return False

    def _lower_held(self):
        """Return an abandoned grasp to the table before opening for a retry."""
        self.phase = "setdown_for_retry"
        wrist = self._eef_rotation()
        for _ in range(64):
            top, table = self._table()
            up = table[:, 2]
            gap = self.grasp.bottom_gap(top, up)
            if not self.grasp.holding() or gap <= 0.003 or self.env.get_metrics()["touching_table"]:
                return True
            if gap <= 0.018 and self._table_blocks_arm():
                return True
            yield self._carry(self._eef() - min(0.012, gap) * up, wrist, np.clip(gap / 0.008, 0, 1))
        top, table = self._table()
        close_to_support = self.grasp.bottom_gap(top, table[:, 2]) <= 0.012 and self._moving_with_table(0.14, 0.55)
        if self.object_id == "boxed_drink":
            self.carton_recovery |= close_to_support
        return close_to_support

    def _load_bias(self):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        body = self.env.object_body_id
        force = -model.body_mass[body] * model.opt.gravity
        torque = np.cross(data.xipos[body] - self._eef(), force)
        arm = self.env.robots[0]._ref_joint_vel_indexes
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, mass, data.qM)
        mass = mass[np.ix_(arm, arm)]
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, jr, self.site)
        if not self.controller.uncoupling:
            bias = wrench_to_pose_delta(mass, np.vstack((jp, jr))[:, arm], np.r_[force, torque], self.controller.kp)
            return bias[:3], bias[3:]
        return (
            wrench_to_pose_delta(mass, jp[:, arm], force, self.controller.kp[:3]),
            wrench_to_pose_delta(mass, jr[:, arm], torque, self.controller.kp[3:]),
        )

    def _carry(self, target, rotation, load=1.0, *, grip=CLOSE):
        self.orientation = rotation
        linear, angular = self._load_bias()
        return self.motion.command(
            target, grip, limit=0.035, rotation_limit=0.8, compensation=lambda: (load * linear, load * angular)
        )

    def _table_velocity(self, point):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        table = self.env.table_body_id
        angular, linear = np.split(body_origin_twist(model, data, table), 2)
        return linear + np.cross(angular, point - data.xpos[table]), angular

    def _relative_object_motion(self):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        body = self.env.object_body_id
        angular, linear = np.split(body_origin_twist(model, data, body), 2)
        table_linear, table_angular = self._table_velocity(data.xpos[body])
        return linear - table_linear, angular - table_angular

    def _moving_with_table(self, speed, spin):
        linear, angular = self._relative_object_motion()
        return np.linalg.norm(linear) < speed and np.linalg.norm(angular) < spin

    def _table_blocks_arm(self):
        data = self.env.sim.data._data
        table = self.env.table_geom_id
        for pair, gap in zip(data.contact.geom[: data.ncon], data.contact.dist[: data.ncon]):
            a, b = map(int, pair)
            if gap <= 0.001 and (
                (a == table and b in self.table_robot_geoms) or (b == table and a in self.table_robot_geoms)
            ):
                return True
        return False

    def _standing_wrist(self, hover, wrist, *, first_grasp):
        """Choose a reachable placement and yaw using the measured grasp transform."""
        self.standing_joint_reference = None
        ik = _ArmKinematics(self.env)
        top, table = self._table()
        up = table[:, 2]
        centre, obj = self._object()
        points_in_hand = (self._points @ obj.T + centre - self._eef()) @ wrist
        tilt = Rotation.align_vectors([up], [obj[:, 2]])[0].as_matrix()
        # A shallow mug grasp can leave the wrist against the table before its wide base touches down.
        release_gaps = (0.0, 0.014, 0.022) if self.object_id == "mug" else (0.0, 0.014)
        yaws = np.radians([0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180])
        # Recovery may stand a dropped object, but may not select a new heading.
        if not first_grasp:
            yaws = (0.0,)
        deck_axis = self.carton_deck_axis if first_grasp else None
        if deck_axis is not None:
            deck_axis = deck_axis - up * (deck_axis @ up)
            deck_axis /= np.linalg.norm(deck_axis)
            long_side = tilt @ obj[:, int(np.argmax(self.carton_widths_m))]
            yaw = np.arctan2(up @ np.cross(long_side, deck_axis), long_side @ deck_axis)
            yaws = np.r_[yaw, yaw + np.pi, yaws]
        searches = (
            (0, 0, False),
            (0, 0, True),
            (-0.045, 0, True),
            (0.045, 0, True),
            (0, 0.055, True),
            (0, -0.055, True),
        )
        # Compare nearby placements before settling for a crosswise base on a directional shake.
        best_aligned = None
        if deck_axis is not None:
            searches += tuple((dx, dy, False) for dx, dy, _ in searches if dx or dy)
        elevated_fallback = None
        for dx, dy, staged in searches:
            target = hover + table @ [dx, dy, 0]
            candidates = []
            gaps = release_gaps if elevated_fallback is None else (0.0,)
            for yaw in yaws:
                yaw_turn = Rotation.from_rotvec(up * yaw).as_matrix()
                end = yaw_turn @ tilt @ wrist
                alignment = 1.0 if deck_axis is None else abs(deck_axis @ (yaw_turn @ long_side))
                alignment_cost = max(0.0, np.cos(np.pi / 12) - alignment)
                gap = (target - top) @ up + np.min(points_in_hand @ (end.T @ up))
                prefix = [(target, wrist)] if dx or dy else []
                if staged:
                    prefix.append((target, yaw_turn @ wrist))
                for release_gap in gaps:
                    seated = target - (gap - release_gap) * up
                    margin = ik.path_margin(
                        [*prefix, (target, end), (seated, end)],
                        check=lambda data: geom_pairs_clear(ik.model, data, self.table_pairs, 0.002),
                        minimum_margin=0.035,
                    )
                    if margin >= 0.035:
                        cost = _turn_angle(wrist, end) + 3 * max(0.0, 0.35 - margin)
                        candidates.append((release_gap, alignment_cost, cost, [*prefix, (target, end)], ik.end_joints))
                        break
            if candidates:
                release_gap, alignment_cost, _, waypoints, joints = min(candidates, key=lambda item: item[:3])
                if deck_axis is not None:
                    if best_aligned is None or (release_gap, alignment_cost) < best_aligned[:2]:
                        best_aligned = release_gap, alignment_cost, waypoints
                    if not release_gap and not alignment_cost:
                        break
                    continue
                if self.object_id != "wine_bottle" or release_gap == 0.0:
                    if elevated_fallback is not None:
                        self.standing_joint_reference = joints
                    return waypoints, release_gap
                # A reachable touchdown avoids releasing the bottle above the moving deck.
                elevated_fallback = waypoints, release_gap
        if best_aligned is not None:
            release_gap, alignment_cost, waypoints = best_aligned
            self._log("carton_first_grasp_yaw", deck_axis=deck_axis.tolist(), alignment_cost=alignment_cost)
            return waypoints, release_gap
        return elevated_fallback

    def _lift_clear_of_support(self):
        """Keep a wide partial-pad grasp aligned with the deck until its base clears."""
        top, table = self._table()
        local = table.T @ (self._eef() - top)
        wrist = table.T @ self._eef_rotation()
        lag = self.controller.kd[:3] / self.controller.kp[:3]
        self.phase = "lift_from_support"
        for step in range(12):
            top, table = self._table()
            if self.grasp.bottom_gap(top, table[:, 2]) > 0.018:
                break
            local[2] += 0.12 * self.control_dt
            target = top + table @ local
            velocity, _ = self._table_velocity(target)
            yield self._carry(target + lag * velocity, table @ wrist, min(1.0, (step + 1) / 3))
            if not self.grasp.holding():
                return False
        return True

    def _stand(self, *, first_grasp):
        dt = self.control_dt
        top, table = self._table()
        if (
            self.object_id == "boxed_drink"
            and not self.carton_recovery
            and self.grasp.width + CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke
            and self.pads - self._touched()
            and self.grasp.bottom_gap(top, table[:, 2]) < 0.012
        ):
            if not (yield from self._lift_clear_of_support()):
                return "lift_lost_grasp"
            top, table = self._table()
        centre, obj = self._object()
        start, wrist = self._eef(), self._eef_rotation()
        grip_local = obj.T @ (start - centre)
        rest_height = grip_local[2] - self.spec["upright_lower_z_m"]
        # Clear the support throughout the rotation about the measured grasp point.
        radius = np.max(np.linalg.norm(self._points - grip_local, axis=1))
        height = max(rest_height + 0.04, radius + 0.025)
        xy = (table.T @ (start - top))[:2]
        if self.prefer_center_placement:
            xy = np.clip(xy, [-0.13, -0.05], [-0.07, 0.05])
        # A fixed world hover avoids chasing deck motion while the load is airborne.
        hover = top + table @ np.r_[xy, height]
        self.carton_deck_axis = None
        deck_samples = []
        self.phase = "lift"
        for i in range(100):
            if np.linalg.norm(self._eef() - hover) < 0.018:
                break
            if self.object_id == "boxed_drink" and first_grasp:
                velocity, _ = self._table_velocity(hover)
                deck_samples.append(table[:, :2].T @ velocity)
            # Ramp the load off the table before translating a heavy pinch.
            fraction = ordinary._smooth(min(1.0, (i + 1) * dt / 1.2))
            target = start + fraction * (hover - start)
            yield self._carry(target, wrist, min(1, (i + 1) / 8))
            if not self.grasp.holding():
                return "lift_lost_grasp"
        else:
            live_top, live_table = self._table()
            achieved = self._eef()
            if (self.object_id == "boxed_drink" and not self.carton_recovery) or (achieved - live_top) @ live_table[
                :, 2
            ] < radius + 0.015:
                return "lift_stalled"
            hover = achieved
            xy = (live_table.T @ (hover - live_top))[:2]
            self._log("lift_at_achieved_pose", position=hover.tolist())

        if len(deck_samples) * dt >= 0.4:
            samples = np.asarray(deck_samples)
            power, axes = np.linalg.eigh(samples.T @ samples / len(samples))
            self._log(
                "carton_first_grasp_deck_motion", epoch=self.epoch, sample_count=len(samples), power=power.tolist()
            )
            if power[1] >= 0.05**2 and power[1] >= 6**2 * power[0]:
                # A directional shake loads the carton less along its wider support dimension.
                self.carton_deck_axis = table[:, :2] @ axes[:, 1]
        self.phase = "turn"
        wrist = self._eef_rotation()
        seating = self._standing_wrist(hover, wrist, first_grasp=first_grasp)
        if seating is None:
            return "no_reachable_standing_wrist"
        waypoints, release_gap = seating
        if self.standing_joint_reference is not None:
            # Use the screened arm posture while the wrist turns and seats the bottle.
            self.controller.initial_joint = self.standing_joint_reference
        if len(waypoints) > 1:
            self._log("stand_alternate", target=waypoints[-1][0].tolist(), release_gap_m=release_gap)
        position = hover
        for target, end in waypoints:
            count = max(
                1,
                int(
                    np.ceil(
                        max(
                            _turn_angle(wrist, end) / (0.90 * dt),
                            np.linalg.norm(target - position) / (0.16 * dt),
                        )
                    )
                ),
            )
            for i in range(1, count + 1):
                fraction = ordinary._smooth(i / count)
                yield self._carry(position + fraction * (target - position), _slerp(wrist, end, fraction))
                if not self.grasp.holding():
                    return "object_slipped_in_turn"
            position, wrist = target, end

        self.phase = "place"
        top, table = self._table()
        if len(waypoints) > 1:
            xy = (table.T @ (position - top))[:2]
        desired_gap = max(0.0, self.grasp.bottom_gap(top, table[:, 2]))
        carton = self.object_id == "boxed_drink"
        relieve_jaws = not carton or self.carton_recovery
        jaw_step = self.jaw_stroke * self.env.robots[0].gripper["right"].speed / 2
        follow_table = carton
        follow_sliding_bottle = False
        wine_relief_steps = 0
        blocked = False
        release_was_ready = False
        for step in range(round(12 / dt)):
            top, table = self._table()
            up = table[:, 2]
            centre, obj = self._object()
            gap = self.grasp.bottom_gap(top, up)
            cosine = np.clip(obj[:, 2] @ up, -1.0, 1.0)
            metrics = self.env.get_metrics()
            blocked |= self.object_id == "mug" and self._table_blocks_arm()
            # A low, stationary release gives the arm clearance under shallow grasps.
            settled_above_table = (
                release_gap > 0
                and gap <= release_gap + 0.001
                and (
                    metrics["still"]
                    or (self.carton_recovery and step * dt > 2.0 and self._moving_with_table(0.10, 0.35))
                )
            )
            low_mug_release = blocked and gap < 0.023 and self._moving_with_table(0.12, 0.45)
            supported = metrics["touching_table"] or gap < 0.001
            ready = supported or settled_above_table or low_mug_release
            if not supported or cosine <= 0.997:
                wine_relief_steps = 0
            if self.object_id == "wine_bottle" and ready and cosine > 0.997:
                # Pitch and rapid normal motion both disrupt seating on the deck.
                linear, angular = self._relative_object_motion()
                normal_speed = linear @ up
                in_motion = np.linalg.norm(linear) >= 0.18 or np.linalg.norm(angular) >= 0.8
                follow_table |= in_motion and (
                    abs(normal_speed) > 0.035 or np.linalg.norm(np.cross(angular, up)) > 0.65
                )
                if not follow_table:
                    deck_velocity, _ = self._table_velocity(centre)
                    planar_speed = np.linalg.norm(linear - up * normal_speed)
                    sliding = planar_speed > 0.12
                    fast_deck = np.linalg.norm(deck_velocity - up * (up @ deck_velocity)) > 0.12
                    # The first loaded touch can rock the bottle as it separates from the jaws.
                    rocking_touchdown = (
                        metrics["touching_table"]
                        and not metrics["touching_gripper"]
                        and abs(gap) < 0.001
                        and planar_speed > 0.08
                        and np.linalg.norm(np.cross(angular, up)) > 0.45
                    )
                    follow_sliding_bottle = follow_table = (sliding or rocking_touchdown) and fast_deck
                if not follow_table and supported and not metrics["touching_table"] and normal_speed < -0.035:
                    # Wait for touchdown before releasing with a fixed wrist.
                    supported = ready = False
            grip = CLOSE
            relieved = True
            release_motion_ready = not follow_table or self._moving_with_table(0.12, 0.45)
            if (
                carton
                and not self.carton_recovery
                and not release_motion_ready
                and (self.thick_box or self.grasp.width + CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke)
                and step * dt >= 2.0
                and metrics["on_table"]
                and abs(gap) < 0.0001
            ):
                # A wide pinch can keep a seated carton sliding throughout the placement window.
                linear, angular = self._relative_object_motion()
                release_motion_ready = (
                    np.linalg.norm(linear) < 0.16 and abs(linear @ up) < 0.010 and np.linalg.norm(angular) < 0.05
                )
            if relieve_jaws and follow_table and supported and cosine > 0.997:
                if follow_sliding_bottle and not release_motion_ready:
                    # Keep the achieved jaw target while the seated bottle settles between motion windows.
                    if wine_relief_steps and metrics["on_table"] and abs(gap) < 0.001:
                        grip = 0.0
                    relieved = False
                else:
                    targets = self.env.sim.data.ctrl[self.binding.finger_actuators]
                    preload = self.grasp.finger_opening() - np.ptp(targets)
                    # Take up the jaw travel while the base carries the load.
                    grip = OPEN if preload > jaw_step + 0.006 else 0.0
                    relieved = preload < 2 * jaw_step
                    if self.object_id == "wine_bottle" and grip == OPEN:
                        if (
                            wine_relief_steps >= 2
                            and not metrics["touching_table"]
                            and not release_motion_ready
                            and cosine < ordinary.DEFAULT_RELEASE_UP_COSINE_MIN
                        ):
                            # Keep preload while a tilted base still lacks tabletop support.
                            grip = 0.0
                        else:
                            wine_relief_steps += 1
            if (
                wine_relief_steps >= 2
                and relieved
                and not release_motion_ready
                and metrics["on_table"]
                and cosine > 0.999
                and abs(gap) < 0.0001
            ):
                # Finish unloading a seated bottle before sliding causes another squeeze.
                release_motion_ready = (
                    abs(normal_speed) < 0.010 and np.linalg.norm(linear) < 0.17 and np.linalg.norm(angular) < 0.24
                )
            release_ready = cosine > 0.997 and ready and relieved and release_motion_ready
            if (
                release_ready
                and carton
                and not self.carton_recovery
                and not self.thick_box
                and self.grasp.finger_opening() + CARTON_PREGRASP_CLEARANCE_M < self.jaw_stroke
            ):
                release_ready = metrics["still"]
                if not release_ready and metrics["on_table"] and abs(gap) < 0.001:
                    # A narrow pinch can unload cleanly despite modest in-plane sliding.
                    linear, angular = self._relative_object_motion()
                    release_ready = abs(linear @ up) < 0.010 and np.linalg.norm(angular) < 0.10
            if release_ready and (not (carton and self.carton_recovery) or release_was_ready):
                break
            release_was_ready = release_ready
            # Servo the lowest collision point to a descending table-relative height.
            # Rebasing a small descent on the measured wrist every step can drift
            # upward when a heavy tool pitches in the fingers.
            if cosine > 0.90:
                desired_gap = max(release_gap - 0.001, desired_gap - 0.080 * dt)
            eef = self._eef()
            target = top + table @ np.r_[xy, (eef - top) @ up + desired_gap - gap]
            correction = Rotation.align_vectors([up], [obj[:, 2]])[0].as_rotvec()
            correction *= min(1.0, 0.15 / max(np.linalg.norm(correction), 1e-9))
            if (follow_table and desired_gap < 0.025) or (blocked and step >= 30):
                near_support = follow_table and gap < 0.010 and cosine > 0.997
                if near_support:
                    site = centre + obj @ self.grasp.local_point
                    site += ordinary.PAD_CENTRE_BEHIND_SITE_M * self._eef_rotation()[:, 2]
                    in_plane = table[:, :2]
                    if self.carton_recovery:
                        # Follow the measured pinch when the base is confined by the table.
                        target += in_plane @ (in_plane.T @ (site - target))
                        gap_delta = desired_gap - gap
                        target += up * (np.clip(gap_delta, -0.003, 0.003) - gap_delta)
                        model, data = self.env.sim.model._model, self.env.sim.data._data
                        omega, velocity = np.split(body_origin_twist(model, data, self.env.object_body_id), 2)
                        velocity += np.cross(omega, site - centre)
                    else:
                        target += in_plane @ np.clip(in_plane.T @ (site - target), -0.015, 0.015)
                table_velocity, table_angular = self._table_velocity(target)
                if self.carton_recovery and near_support:
                    table_velocity = in_plane @ (in_plane.T @ velocity) + (table_velocity @ up) * up
                target += 0.10 * table_velocity
                correction += 0.10 * table_angular
            rotation = Rotation.from_rotvec(correction).as_matrix() @ self._eef_rotation()
            yield self._carry(target, rotation, np.clip(gap / 0.008, 0, 1), grip=grip)
            if not self.grasp.holding():
                top, table = self._table()
                centre, obj = self._object()
                metrics = self.env.get_metrics()
                bottle_release = self.object_id == "wine_bottle" and (
                    self._eef_rotation()[:, 2] @ self._toward_robot(self._eef()) <= 0
                    or (
                        obj[:, 2] @ table[:, 2] > 0.999
                        and abs(self.grasp.bottom_gap(top, table[:, 2])) < 0.001
                        and self._moving_with_table(0.12, 0.24)
                    )
                )
                can_recover_seated = self.carton_recovery or bottle_release
                if not can_recover_seated or obj[:, 2] @ table[:, 2] < 0.997 or not metrics["on_table"]:
                    return "object_slipped_in_placement"
                if self.grasp.bottom_gap(top, table[:, 2]) > 0.006:
                    return "object_slipped_in_placement"
                # Open and back away from a seated bottle before a vertical retract can lift it again.
                if bottle_release or not self._pinched():
                    break
                # Once the table carries the object, recompute a shifted bilateral pinch from its measured pads.
                self.grasp.local_point = obj.T @ (self.grasp.pad_centre() - centre)
                self.grasp.width = self.grasp.finger_opening()
        else:
            return "placement_timeout"
        if low_mug_release:
            self._log("release_above_obstruction", gap_m=gap)
        back = -self._eef_rotation()[:, 2]
        return (yield from self._release([0.065 * back, 0.045 * up], follow_table=follow_table or low_mug_release))

    def _release(self, retreat, *, follow_table=False):
        if self.object_id == "wine_bottle" and not follow_table:
            up = self._table()[1][:, 2]
            velocity, _ = self._table_velocity(self._eef())
            # A fast-moving deck can pull the base sideways while the fingers are still opening.
            follow_table = np.linalg.norm(velocity - up * (up @ velocity)) > 0.12
        self.phase = "release"
        if follow_table:
            self.grip = OPEN
            top, table = self._table()
            position = table.T @ (self._eef() - top)
            rotation = table.T @ self._eef_rotation()

            def track(local_target):
                top, table = self._table()
                target = top + table @ local_target
                velocity, angular = self._table_velocity(target)
                self.orientation = Rotation.from_rotvec(0.10 * angular).as_matrix() @ table @ rotation
                return self._command(target + 0.10 * velocity, OPEN, limit=0.04)

            for _ in range(ordinary.OPEN_STEPS):
                if self.grasp.finger_opening() >= self.grasp.width + ordinary.OPEN_CLEARANCE_M:
                    break
                yield track(position)
        else:
            yield from self.grasp.open()
        self.phase = "retreat"
        if follow_table and self.object_id in {"boxed_drink", "wine_bottle"}:
            displacement = table.T @ np.sum(retreat, axis=0)
            for step in range(1, 13):
                yield track(position + ordinary._smooth(step / 12) * displacement)
        else:
            for displacement in retreat:
                yield from self._retreat_leg(displacement)
        self.phase = "verify"
        if self.state.time_s - self.last_near >= 2 * self.control_dt:
            self.gate = "released"
        hold = self._eef()
        for _ in range(round(self.verification_timeout_s / self.control_dt)):
            metrics = self.env.get_metrics()
            if metrics["success"]["passed"]:
                self.verified = True
                self.phase = "done"
                return
            if not metrics["on_table"] and not metrics["touching_table"]:
                top, table = self._table()
                centre, rotation = self._object()
                up = table[:, 2]
                highest = (centre - top) @ up + np.max(self._points @ (rotation.T @ up))
                if highest < -0.01:
                    self._stop("released_object_fell_off_table")
                    return
            if metrics["on_table"] and metrics["still"] and metrics["touching_table"] and metrics["up_cosine"] < 0.7:
                return "object_fell_after_release"
            yield self._command(hold, OPEN)
        # Keep a released upright object free when the remaining episode budget can resolve a near miss.
        if self.verification_timeout_s == 50.0:
            while self.state.time_s < self.env.horizon * self.control_dt:
                metrics = self.env.get_metrics()
                if metrics["success"]["passed"]:
                    self.verified = True
                    self.phase = "done"
                    return
                if not metrics["on_table"] or metrics["up_cosine"] < 0.95:
                    break
                yield self._command(hold, OPEN)
        self._stop("released_success_not_latched")

    def _neck_stand_from_pinch(self, kinematics):
        """Validate the remaining neck lift from the wrist pose already in contact."""
        top, table = self._table()
        up = table[:, 2]
        site, wrist = self._eef(), self._eef_rotation()
        x, y, _ = table.T @ (site - top)
        span_x, span_y = ordinary.BOTTLE_STAND_BOX_T
        y = np.clip(y, *span_y)
        height = abs(ordinary.BOTTLE_BASE_Z_M) + ordinary.BOTTLE_GRASP_Z_M - ordinary.PAD_CENTRE_BEHIND_SITE_M
        for candidate_x in (np.clip(x, *span_x), -0.12, -0.19):
            stand_site = top + table @ [candidate_x, y, height]
            retreat = ordinary.BOTTLE_RISE_M * up + ordinary.BOTTLE_BACK_OFF_M * self._toward_robot(stand_site)
            poses = [
                (0.5 * (site + stand_site), wrist),
                (stand_site + ordinary.LIFT_OVERSHOOT_M * up, wrist),
                (stand_site + retreat, wrist),
            ]
            if kinematics.path_margin(poses, minimum_margin=0.035) >= 0.035:
                axis, _ = self.grasp.horizontal_object_axes()
                self.orientation = wrist
                return {"stand_site": stand_site, "axis": axis}
        return None

    def _run(self):
        carton = self.object_id == "boxed_drink"
        bottle = self.object_id == "wine_bottle"
        attempts = 8 if carton or bottle else 6
        first_grasp = True
        for attempt in range(attempts):
            self.carton_recovery |= carton and attempt >= 6
            reason = "bilateral_grasp_missed"
            pinched = yield from self._approach()
            if pinched:
                if bottle and (not self.wine_body_pinch or self.neck_recovery):
                    kinematics = _ArmKinematics(self.env)
                    plan = (
                        self._neck_stand_from_pinch(kinematics) if self.neck_recovery else self._plan_bottle(kinematics)
                    )
                    if plan is None:
                        self._stop("no_reachable_bottle_plan")
                    else:
                        yield from self._lift_bottle(plan)
                    return
                controller = self.controller
                original_joint_reference = controller.initial_joint
                try:
                    reason = yield from self._stand(first_grasp=first_grasp)
                    first_grasp = False
                finally:
                    controller.initial_joint = original_joint_reference
                if reason is None:
                    return
            elif self.gate == "free" and self.epoch_forecast_calls >= self.max_forecasts_per_epoch:
                reason = "no_reachable_intercept"
            if self.abort_requested:
                return
            self._log("grasp_lost", reason=reason)
            if attempt == attempts - 1 or reason == "no_reachable_standing_wrist":
                self._stop(reason)
                return
            still_closing = self.grip == CLOSE or (self.carton_recovery and reason != "object_fell_after_release")
            if pinched and still_closing and not (yield from self._lower_held()):
                self._stop(reason)
                return
            if carton and (
                reason in {"placement_timeout", "object_slipped_in_placement"}
                or (
                    reason == "object_fell_after_release"
                    and self.grasp.width + CARTON_PREGRASP_CLEARANCE_M >= self.jaw_stroke
                )
            ):
                self.carton_recovery = True
            if attempt >= 2 or reason in {"lift_stalled", "no_reachable_intercept"}:
                if bottle and self.wine_body_pinch:
                    self.bottle_pinch_point = self.env.sim.model._model.body_ipos[self.env.object_body_id].copy()
                    self.prefer_regrasp_sign = True
                    if attempt >= 5:
                        self.neck_recovery = True
                        self.prefer_regrasp_sign = False
                elif self.object_id == "boxed_drink":
                    self.regrasp_offset_m = -0.018
                self.regrasp_tilt |= (not carton or self.carton_recovery or attempt >= 5) and (
                    reason == "no_reachable_intercept"
                )
            if bottle and self.wine_body_pinch and attempt == 0 and reason == "lift_lost_grasp":
                self.regrasp_tilt = True
            if not (yield from self._rearm()):
                return


class MJWarpUprightFutureOracle(UprightFutureOracle):
    """Use device-native passive replay and the real contact bits from every substep."""

    # Double-replay agreement may last just one control step on a sliding object.
    max_forecasts_per_epoch = 40

    def __init__(self, batch, **kwargs):
        self.batch = batch
        super().__init__(batch.envs[0], **kwargs)

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.device_forecaster = MJWarpForecaster(self.batch, self.binding, self.horizon_s)
        self.device_forecaster.permission = lambda: self.gate == "free"
        previous = getattr(self.batch, "sample_observer", None)

        def observe(world, sample):
            if previous is not None:
                previous(world, sample)
            index = (round(sample.time / self.batch.dt) - 1) % self.batch.steps
            flags = self.batch.contact_history[index]
            if flags & 1:
                self.last_near = sample.time
            if flags & 2:
                self._influence(sample.time, flags & 12 == 12)

        self.batch.sample_observer = observe
        self._future_resources.callback(setattr, self.batch, "sample_observer", previous)

    def _native_future(self):
        forecaster = self.device_forecaster
        maximum = forecaster.max_steps
        if self.forecast_log and self.forecast_log[-1]["epoch"] == self.epoch:
            previous = self.forecast_log[-1]
            steps = round((previous["end_s"] - previous["start_s"]) / self.control_dt)
            # Grow the next replay from the last certified interval, up to the requested horizon.
            forecaster.max_steps = min(maximum, max(4, 2 * steps))
        try:
            return forecaster.forecast(epoch=self.epoch)
        finally:
            forecaster.max_steps = maximum
