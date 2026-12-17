"""Single-grasp WineRack interception and loaded transfer on MuJoCo and MJWarp."""

from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from shakebench.oracles.future.base import MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, body_origin_twist, certified_cpu_forecast
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary.grasp import CLOSE_STEPS, GRIPPER_HULL
from shakebench.oracles.ordinary.kinematics import _ArmKinematics, _frame, _slerp, _turn_angle, _unit, geom_pairs_clear
from shakebench.oracles.ordinary.motion import OPEN
from shakebench.oracles.ordinary.wine_rack_oracle import LYING_BODY_SITE_RISE_M, WineRackOracle

UPRIGHT_WINDOW_STEPS = 150
RACK_FORECAST_STEPS = 12


def _body_section(points, height):
    """Intersect the collision hull's edges with a transverse plane through the grip."""
    faces = ConvexHull(points).simplices
    a = points[faces].reshape(-1, 3)
    b = points[np.roll(faces, 1, axis=1)].reshape(-1, 3)
    crosses = (a[:, 2] <= height) != (b[:, 2] <= height)
    a, b = a[crosses], b[crosses]
    fraction = (height - a[:, 2]) / (b[:, 2] - a[:, 2])
    return a + fraction[:, None] * (b - a)


@dataclass
class Transfer:
    azimuth: float
    pitch: float
    sign: int
    shift: float
    stage_joints: np.ndarray
    finish: np.ndarray
    hover_joints: np.ndarray
    goal_x: float
    hover_height: float
    goal_pitch: float
    merit: float


def rack_binding(env):
    """Treat the held bottle and robot as one actor against the rack and its supports."""
    binding = PassiveBinding(env)
    binding.robot_geoms[list(env.bottle_geom_ids)] = True
    binding.dynamic_geoms &= ~binding.robot_geoms
    binding.body_ids = [env.rack_body_id]
    return binding


class WineRackFutureOracle(ShakeBenchFutureOracle, WineRackOracle):
    """Choose grasps using the predicted bottle and the joint travel to the rack."""

    require_control_step = True

    def __init__(self, env):
        super().__init__(env, allow_vibration=True)

    def _initialize_task(self):
        super()._initialize_task()
        self.binding = PassiveBinding(self.env)
        self.binding.body_ids = [self.env.bottle_body_id, self.env.rack_body_id, self.worktable]
        self.rack_binding = rack_binding(self.env)
        self.rack_future = None
        self.next_rack_query_s = -np.inf
        self.rack_contact_time = -np.inf
        self.intercepting_rack = False
        self.offset_grip = self.direct = self.deep_grip = False
        self.influenced = False
        self.tipped_during_pick = False
        self.initial_upright = abs(self._object()[1][:, 2] @ self._table()[1][:, 2])
        self.standing = self.initial_upright > 0.90
        self.starts_on_rack = not self.standing and self.env.get_metrics()["privileged"]["rack_contact"]
        self.com = self.env.m.body_ipos[self.env.bottle_body_id].copy()
        rails = self.env.slot_support_ids[self.location]
        self.rail_x = np.array([self.env.m.geom_pos[sorted(geoms), 0].mean() for geoms in rails.values()])
        self.kin = _ArmKinematics(self.env)
        robot = self.env.robots[0]
        solids = self.hand_collision_geoms | {self.env.m.geom(name).id for name in robot.robot_model.contact_geoms}
        self.obstacles = tuple(product(solids, {*self.env.roles["rack_geoms"], self.env.roles["table_geom"]}))
        self.motion.acceleration_scale = 5.0
        self._bind_physics()
        self._contact(self.state.time_s)

    def _bind_physics(self):
        self._observe_physics(self._contact)

    def _contact(self, time_s, policy_step=False):
        if not self.influenced and self.binding.contact(self.env.d):
            self._first_influence(self.env._physics_step_index, time_s)
        if self._loaded and self.rack_binding.contact(self.env.d):
            self._rack_contact(time_s)

    def _first_influence(self, tick, time_s):
        self.influenced = True
        self._clear_contact_plan()
        self._log("first_influence", tick=tick, time_s=time_s)

    def _rack_contact(self, time_s):
        self.rack_contact_time = time_s
        if self.rack_future is not None:
            self._log("rack_forecast_end", reason="contact", time_s=time_s)
            self.rack_future = None

    def _native_future(self, binding, steps, epoch):
        return certified_cpu_forecast(self.env, binding, steps, epoch)

    def forecast(self, steps=28):
        self._require_open()
        if self.influenced or self.binding.contact(self.env.d):
            raise RuntimeError("passive prediction requires an uninfluenced scene")
        if self.env._physics_step_index != self.env.timestep * self.env._control_steps:
            raise RuntimeError("prediction requires a control boundary")
        future = self._native_future(self.binding, steps, 0)
        self._log("forecast", samples=len(future.times), source=future.source_hash, stop=future.stop_reason)
        return future

    def _pinch(self, centre, bottle, azimuth, pitch, sign, shift, down=None):
        axis = bottle[:, 2]
        # For a pinch with a long moment arm, keep wrist roll referenced to the measured support.
        if down is None or abs(shift) > 0.025:
            down = -self._table()[1][:, 2]
        radial = centre - self.base if self.standing else down
        radial = radial - (radial @ axis) * axis
        radial = _unit(radial) if np.linalg.norm(radial) > 1e-8 else bottle[:, 0]
        radial = Rotation.from_rotvec(azimuth * axis).apply(radial)
        wrist = _frame(sign * np.cross(axis, radial), np.cos(pitch) * radial + np.sin(pitch) * axis)
        return centre + bottle @ self.com + shift * axis - LYING_BODY_SITE_RISE_M * wrist[:, 2], wrist

    def _solve(self, position, rotation, seed):
        joints, ok = self.kin.solve(position, rotation, seed)
        if not ok or _turn_angle(rotation, self.kin.data.site_xmat[self.site].reshape(3, 3)) > 0.08:
            return None
        if np.min(np.minimum(joints - self.kin.lower, self.kin.upper - joints)) < 0.045:
            return None
        if not geom_pairs_clear(self.env.m, self.kin.data, self.obstacles, 0.001):
            return None
        return joints

    def _select(self, future, *, prioritize_early_pick=False):
        best = None
        passed = dict(stage=0, pinch=0, lift=0, hover=0, seat=0)
        slot_local = self.env.m.site_pos[self.slot_site]
        for frame in dict.fromkeys((len(future.times) - 1, len(future.times) // 2)):
            centre, rack, _ = future.positions[frame]
            bottle, rack_frame, table_frame = future.rotations[frame]
            slot = rack + rack_frame @ slot_local
            if prioritize_early_pick:
                hull = centre + self._points @ bottle.T
                start, initial = self._eef(), self._eef_rotation()
                top, _ = self._table()
            for degrees, tilt, sign, shift in product(
                (0, 35, -35), (0, 25, 45, -20), (1, -1), (0.0, -0.030, -0.055, 0.022)
            ):
                self.kin.data.qpos[:] = self.env.d.qpos if abs(shift) > 0.025 else future.qpos[frame]
                azimuth, pitch = np.radians([degrees, tilt])
                pinch, wrist = self._pinch(centre, bottle, azimuth, pitch, sign, shift, -table_frame[:, 2])
                stand = pinch - 0.065 * wrist[:, 2]
                stage = self._solve(stand, wrist, self.kin.rest)
                if stage is None:
                    continue
                passed["stage"] += 1
                risky_sweep = prioritize_early_pick and not self._direct_stage_clear(
                    start, initial, stand, wrist, hull, top, table_frame[:, 2]
                )
                grasp = self._solve(pinch, wrist, stage)
                if grasp is None:
                    continue
                passed["pinch"] += 1
                lifted = self._solve(pinch + 0.065 * rack_frame[:, 2], wrist, grasp)
                if lifted is None:
                    continue
                passed["lift"] += 1
                # The task accepts an interval along the rails. Use the bottle hull to select
                # a reachable landing point and the nose-up pitch of the supported bottle.
                for goal_pitch, goal_x, hover_height in ((0.07, 0.012, 0.085), (0.16, -0.015, 0.062)):
                    goal_frame = rack_frame @ Rotation.from_rotvec([0, -goal_pitch, 0]).as_matrix()
                    axis, down = goal_frame[:, 0], -goal_frame[:, 2]
                    nominal = _frame(sign * np.cross(axis, down), np.cos(pitch) * down + np.sin(pitch) * axis)
                    for roll in (0, 30, -30, 60, -60, 90, -90):
                        finish = Rotation.from_rotvec(np.radians(roll) * axis).as_matrix() @ nominal
                        bottle_at_goal = finish @ wrist.T @ bottle
                        axial = goal_x + self._points @ (bottle_at_goal.T @ rack_frame[:, 0])
                        if axial.max() > 0.15 or axial.min() < -0.15:
                            continue
                        offset = finish @ wrist.T @ (centre - pinch)
                        above = slot + rack_frame @ [goal_x, 0, hover_height] - offset
                        end = self._solve(above, finish, self.kin.rest)
                        if end is None:
                            continue
                        passed["hover"] += 1
                        seat = self._solve(above - (hover_height - 0.048) * rack_frame[:, 2], finish, end)
                        if seat is None:
                            continue
                        passed["seat"] += 1
                        travel = np.linalg.norm(end - lifted) + 0.3 * np.linalg.norm(stage - self.kin.rest)
                        merit = travel + 4 * abs(shift)
                        if abs(bottle[:, 2] @ rack_frame[:, 1]) > np.sqrt(0.5):
                            # During a crosswise turn, a pitched, centred pinch leaves the palm clear of the rail.
                            palm_tilt = 1.0 + finish[:, 2] @ rack_frame[:, 2]
                            merit = travel + 3.5 * abs(pitch - np.radians(25)) + 1.7 * palm_tilt + 12 * abs(shift)
                        if prioritize_early_pick:
                            # Avoid an overhead detour when the certified pose will change before it completes.
                            merit += 12.0 * abs(shift) + (4.0 if risky_sweep else 0)
                        if not self.standing and not self.starts_on_rack:
                            # Approach a loose bottle from above so the closing jaws straddle the barrel.
                            merit += 4.0 * abs(azimuth)
                        candidate = Transfer(
                            azimuth,
                            pitch,
                            sign,
                            shift,
                            stage,
                            rack_frame.T @ finish,
                            end,
                            goal_x,
                            hover_height,
                            goal_pitch,
                            merit,
                        )
                        if best is None or merit < best.merit:
                            best = candidate
                        break
        self._log("candidate_checks", **passed)
        return best

    def _payload_compensation(self):
        if not self._loaded:
            return np.zeros(3), np.zeros(3)
        angular = np.zeros(3) if self.offset_grip else self._payload_offset(rotational=True)
        return self._payload_offset() + self._trim, angular

    def _drive(self, reference, phase, steps, tolerance, *, loaded=False, slow_turn=False):
        self.transition(phase)
        self._trim.fill(0)
        for _ in range(steps):
            point, self.orientation = reference()
            distance = np.linalg.norm(point - self._eef())
            angle = self._orientation_error()
            if distance < tolerance and angle < 0.16:
                return True
            if loaded and not self._holding():
                if phase == "transfer":
                    conditions = self.env.get_metrics()["success"]["subconditions"]
                    if conditions["inside_selected_slot"] and conditions["aligned"] and conditions["released"]:
                        return True
                self._log(
                    "lost_hold", error_m=point - self._eef(), angle_rad=angle, width_m=self.grasp.finger_opening()
                )
                self._stop("lost_grasp_" + phase)
                return False
            if loaded and not self.direct and distance < 0.060 and angle < 0.40:
                self._trim = np.clip(self._trim + 0.10 * (point - self._eef()), -0.030, 0.030)
            if phase in ("clear", "above", "approach") and self.influenced and self.standing:
                if phase == "approach":
                    centre, bottle = self._object()
                    top, table = self._table()
                    if abs(bottle[:, 2] @ table[:, 2]) < 0.5:
                        hull = (centre + self._points @ bottle.T - top) @ table
                        half = self.env.m.geom_size[self.env.roles["table_geom"], :2]
                        if np.all(np.max(np.abs(hull[:, :2]), axis=0) < half - 0.025):
                            self.standing = False
                            self.tipped_during_pick = True
                            self._log("tipped_during_approach")
                            continue
                    if distance < 0.035 and angle < 0.16:
                        self._log("live_standoff", distance_m=distance)
                        return True
                self._stop("premature_approach_contact")
                return False
            if slow_turn:
                yield self._command(point, limit=0.014, rotation_limit=0.075)
            elif loaded and self.deep_grip:
                yield self._command(point, limit=0.020, rotation_limit=0.16)
            else:
                yield self._command(point, limit=0.032)
        if phase == "approach" and not self.influenced:
            point, wrist = reference()
            distance = np.linalg.norm(point - self._eef())
            if distance < 0.035 and _turn_angle(self._eef_rotation(), wrist) < 0.12:
                # The next phase verifies timed reachability from the actual wrist position.
                self._log("moving_standoff", distance_m=distance)
                return True
        if phase == "transfer" and self._holding():
            point, wrist = reference()
            # The seat controller can remove the last 25 mm once the held bottle is aligned.
            if (
                np.linalg.norm(point - self._eef()) < 0.025
                and _turn_angle(self._eef_rotation(), wrist) < 0.16
                and self.env.get_metrics()["success"]["subconditions"]["aligned"]
            ):
                return True
        self._log("tracking_error", error_m=point - self._eef(), distance_m=distance, angle_rad=angle)
        self._stop("timeout_" + phase)
        return False

    def _intercept(self, args):
        self.transition("intercept")
        if not self.influenced:
            future = self.forecast(20)
            start, start_wrist = self._eef(), self._eef_rotation()
            for i in range(3, len(future.times)):
                point, wrist = self._pinch(
                    future.positions[i, 0], future.rotations[i, 0], *args, down=-future.rotations[i, 2, :, 2]
                )
                if np.linalg.norm(point - start) > 0.18 * (future.times[i] - future.times[0]):
                    continue
                self._log("intercept_target", time_s=future.times[i], source=future.source_hash)
                for j in range(1, i + 1):
                    if self.influenced:
                        break
                    live_pos, live_rot = self._object()
                    if (
                        abs(self.state.time_s - future.times[j - 1]) > 1e-6
                        or np.linalg.norm(live_pos - future.positions[j - 1, 0]) > 0.01
                        or live_rot[:, 2] @ future.rotations[j - 1, 0, :, 2] < 0.99
                    ):
                        self._stop("prediction_diverged")
                        return False
                    self.orientation = _slerp(start_wrist, wrist, j / i)
                    yield self._command(start + (point - start) * j / i)
                break
            else:
                # A truncated replay can leave the open jaws staged with no certified arrival.
                # Let the pinch controller centre them using only the measured bottle pose.
                live_point, _ = self._pinch(*self._object(), *args)
                distance = np.linalg.norm(live_point - start)
                if future.stop_reason in ("robot_influence", "replay_divergence") and distance <= 0.085:
                    self._log("live_intercept", distance_m=distance, reason=future.stop_reason)
                    return True
                self._stop("no_intercept_window")
                return False
        return True

    def _pinched(self):
        # The curved body can load the two finger shells before both inset pads touch.
        touched = self._touched()
        # An offset grasp needs both inset pads to resist the moment during a lift.
        if self.offset_grip and not self.pads <= touched:
            # Give both pads time to settle before accepting a wide, opposed shell contact.
            if not (
                self.starts_on_rack
                and self.pads & touched
                and self.steps - self.grasp.closed_at >= 24
                and self.grasp.finger_opening() > 0.060
            ):
                return False
        return all(side & touched for side in self.finger_contacts)

    def _close_once(self, args):
        self.transition("pinch")
        streak = 0
        # Centre the pads on the barrel for a standing or straight carry. Offset grasps
        # need their planned clearance around the narrower section of the bottle.
        self.deep_grip = not self.offset_grip and (self.standing or (self.direct and not self.starts_on_rack))
        oblique = abs(args[0]) > 0.3
        rack_offset_grasp = self.starts_on_rack and self.offset_grip
        deepen = rack_offset_grasp
        # A steep leaning pose has less barrel inside the open hand along the approach.
        tilt = abs(self._object()[1][:, 2] @ self._table()[1][:, 2]) if rack_offset_grasp else 0.0
        tilt_for_deep_entry = 0.20 if abs(args[3]) > 0.045 else 0.10
        shallow_start = rack_offset_grasp and tilt < tilt_for_deep_entry
        rack_depth = 0.006 if shallow_start else 0.012
        shallow_ticks = 14 if abs(args[3]) > 0.045 else 24
        # The central section of a leaning bottle can span long mesh faces. Its nearby
        # vertices alone can substantially underestimate how deeply the pads are seated.
        section = None
        deeper_barrel = not self.standing and not self.offset_grip and args[1] > 0.3
        wait_for_barrel = deeper_barrel and not self.influenced
        if wait_for_barrel and not self.starts_on_rack:
            alignment = self._object()[1][:, 2] @ self._rack()[1][:, 0]
            # A nearly straight carry can use the deep pinch. A large sweep needs more pad engagement.
            wait_for_barrel = -0.5 < alignment < np.cos(0.75)
        barrel_ready = not wait_for_barrel
        barrel_entry_ticks = 15
        if wait_for_barrel and self.starts_on_rack:
            rack_depth = 0.006
            # The pads reach the upper shoulder sooner when the rack supports a steeply leaning bottle.
            if 0.25 < self.initial_upright < 0.50:
                barrel_entry_ticks = 6
            self._log("barrel_depth", initial_upright=self.initial_upright, entry_ticks=barrel_entry_ticks)
        palm_geoms = self.hand_collision_geoms.difference(*self.finger_contacts)
        palm_blocked = False
        for tick in range(65):
            if tick >= 55:
                # Let an already engaged pair of fingers settle without issuing another closure.
                touched = self._touched()
                if (
                    self.grip == OPEN
                    or self.grasp.finger_opening() <= 0.025
                    or not all(side & touched for side in self.finger_contacts)
                ):
                    break
            centre, rotation = self._object()
            point, self.orientation = self._pinch(centre, rotation, *args)
            if wait_for_barrel and tick >= barrel_entry_ticks and self.grip == OPEN:
                # Add depth only if live tracking at the nominal pose could not yet enclose the barrel.
                barrel_ready = True
                rack_depth = 0.012
            if self.deep_grip:
                point += 0.010 * self.orientation[:, 2]
            elif deeper_barrel and barrel_ready:
                # Recessed pads need a deeper approach unless the palm can already push the bottle.
                if np.linalg.norm(point - self._eef()) < 0.014 and palm_geoms & self._touched():
                    deeper_barrel = False
                    palm_blocked = True
                    self._log("pinch_palm_contact")
                else:
                    point += 0.008 * self.orientation[:, 2]
            elif not self.standing and self.offset_grip and not self.starts_on_rack and not oblique:
                point += 0.010 * self.orientation[:, 2]
            if shallow_start and tick >= shallow_ticks and self.grip == OPEN and (not self.influenced or tilt >= 0.08):
                # Keep the shallow depth if a nearly level barrel is already in the contact phase.
                rack_depth = 0.012
            if oblique or deepen:
                # Seat the pads beyond the upper shoulder before the jaws push a resting bottle off the rack.
                point += (0.009 if oblique else rack_depth) * self.orientation[:, 2]
            local_error = self.orientation.T @ (point - self._eef())
            centred = np.linalg.norm(local_error) < 0.018
            if oblique:
                centred = abs(local_error[0]) < 0.010 and abs(local_error[2]) < 0.009 and abs(local_error[1]) < 0.016
                twist = body_origin_twist(self.env.m, self.env.d, self.env.bottle_body_id)
                velocity = twist[3:] + np.cross(twist[:3], point - centre)
                point += np.clip(0.06 * velocity, -0.012, 0.012)
            if self.grip == OPEN and centred:
                # Keep the opposing pad faces around the bottle before committing the one closure.
                height = self.com[2] + args[3]
                nearby = self._points[np.abs(self._points[:, 2] - self.com[2] - args[3]) < 0.025]
                if self.starts_on_rack and self.offset_grip:
                    pad_height = (self.grasp.pad_centre() - centre) @ rotation[:, 2]
                    if (pad_height - height) * args[3] < 0:
                        # The pad has moved inboard of the chosen station; use the body it actually encloses.
                        actual_section = _body_section(self._points, pad_height)
                        if len(actual_section):
                            nearby = actual_section
                if len(nearby):
                    half_width = np.ptp(nearby @ (rotation.T @ self.orientation[:, 0])) / 2
                    clearance = max(0.003, self.grasp.finger_opening() / 2 - half_width + 0.002)
                    centred = abs(local_error[0]) < clearance
                    if self.starts_on_rack and centred and local_error[2] > 0.009:
                        deepen = True
                    if deepen:
                        pad_offset = rotation.T @ (self.grasp.pad_centre() - centre)
                        depth_ok = np.linalg.norm(pad_offset[:2]) < 0.68 * half_width
                        if centred and not depth_ok and not self.offset_grip and tick >= 12:
                            if section is None:
                                section = _body_section(self._points, height)
                            if len(section):
                                body_radius = np.ptp(section @ (rotation.T @ self.orientation[:, 0])) / 2
                                jaw_clearance = max(0.003, self.grasp.finger_opening() / 2 - body_radius + 0.002)
                                depth_ok = np.linalg.norm(pad_offset[:2]) < 0.68 * body_radius
                                depth_ok = depth_ok and abs(local_error[0]) < jaw_clearance
                                if depth_ok:
                                    self._log("body_section_pinch", radius_m=body_radius)
                        centred = centred and depth_ok
            check_offset_depth = not rack_offset_grasp or rack_depth > 0.006
            if (
                self.grip == OPEN
                and centred
                and not self.standing
                and self.offset_grip
                and not oblique
                and check_offset_depth
            ):
                pad_offset = rotation.T @ (self.grasp.pad_centre() - centre)
                section = _body_section(self._points, pad_offset[2])
                if len(section):
                    jaw_axis = rotation.T @ self._eef_rotation()[:, 0]
                    half_width = np.ptp(section @ jaw_axis) / 2
                    lateral = pad_offset[:2] @ jaw_axis[:2]
                    clearance = self.grasp.finger_opening() / 2 - half_width
                    centred = (
                        abs(lateral) < max(0.003, clearance) and np.linalg.norm(pad_offset[:2]) < 0.56 * half_width
                    )
            if (
                self.grip == OPEN
                and centred
                and not self.standing
                and not self.offset_grip
                and args[1] > 0.3
                and barrel_ready
            ):
                # A pitched hand can reach the commanded site while its pads still enclose only the rim.
                pad_offset = rotation.T @ (self.grasp.pad_centre() - centre)
                jaw_axis = (rotation.T @ self._eef_rotation()[:, 0])[:2]
                section = _body_section(self._points, pad_offset[2])
                if len(section):
                    radius = np.ptp(section[:, :2] @ jaw_axis) / 2
                    lateral_gap = self.grasp.finger_opening() / 2 - radius
                    centred = np.linalg.norm(pad_offset[:2]) < 0.60 * radius and abs(pad_offset[:2] @ jaw_axis) < max(
                        0.003, lateral_gap
                    )
            if palm_blocked and not self.starts_on_rack:
                # Without the deeper target, a loose barrel needs more margin at the jaw midplane.
                centred = centred and abs(local_error[0]) < 0.0055
            if self.grip == OPEN and centred and (not rack_offset_grasp or abs(local_error[0]) < 0.004):
                self._log("close", error_m=local_error, width_m=self.grasp.finger_opening())
                self.grasp.close()
            streak = streak + 1 if self.grip > 0 and self._pinched() and self.grasp.finger_opening() > 0.025 else 0
            if streak >= 3 and self.steps - self.grasp.closed_at >= CLOSE_STEPS:
                self.grasp.local_point = rotation.T @ (self.grasp.pad_centre() - centre)
                self.grasp.width = self.grasp.finger_opening()
                self._loaded = True
                return True
            yield self._command(point, limit=0.022)
        self._log(
            "pinch_miss",
            error_m=local_error,
            opening_m=self.grasp.finger_opening(),
            touched=[self.env.m.geom(geom).name for geom in sorted(self._touched())],
        )
        self._stop("pinch_failed")
        return False

    def _placement_frame(self, slot, origin, rack, distance):
        """Lead the slot during the final approach, while its motion is independent of the payload."""
        now = self.state.time_s
        if self.phase not in ("transfer", "seat") or not self._loaded or distance > 0.08:
            return slot, rack
        # Once descending on a live-aligned slot, do not switch to a different lateral intercept.
        if self.phase == "seat" and not self.intercepting_rack:
            return slot, rack
        if now - self.rack_contact_time < self.control_dt or self.rack_binding.contact(self.env.d):
            return slot, rack
        if self.rack_future is not None and now >= self.rack_future[0][-1] - 1e-8:
            self.rack_future = None
        if self.rack_future is None:
            if now + 1e-8 < self.next_rack_query_s:
                return slot, rack
            # One opening interval is sufficient for this near-slot interception.
            future = self._native_future(self.rack_binding, RACK_FORECAST_STEPS, self.env.timestep)
            self.rack_future = (future.times, future.positions[:, 0], future.rotations[:, 0])
            # A detached hold can itself make contact. Space retries while the live arm keeps moving.
            self.next_rack_query_s = max(now + 4 * self.control_dt, float(future.times[-1]))
            self._log(
                "rack_forecast",
                phase=self.phase,
                source=future.source_hash,
                stop=future.stop_reason,
                time_s=now,
                until_s=float(future.times[-1]),
            )
        times, origins, frames = self.rack_future
        i = round((now - times[0]) / self.control_dt)
        if not 0 <= i < len(times) - 1 or abs(times[i] - now) > 1e-8:
            self.rack_future = None
            return slot, rack
        linear, angular = pose_replay_error(origin, rack, origins[i], frames[i])
        if linear > REPLAY_POSITION_TOLERANCE_M or angular > REPLAY_ROTATION_TOLERANCE_RAD:
            self._log("rack_forecast_end", reason="diverged", error_m=linear, angle_rad=angular)
            self.rack_future = None
            return slot, rack
        # Use the same 0.18 m/s approach speed as the pickup intercept. Recede each control tick.
        lead = min(3, max(1, int(np.ceil(distance / (0.18 * self.control_dt)))))
        end = min(i + lead, len(times) - 1)
        offset = self.env.m.site_pos[self.slot_site]
        future_slot = origins[end] + frames[end] @ offset
        travel = np.linalg.norm(future_slot - slot)
        if travel <= 0.012:  # Within the existing lateral capture tolerance.
            return slot, rack
        self.intercepting_rack = True
        self._log("rack_intercept", phase=self.phase, time_s=now, arrival_s=float(times[end]), slot_motion_m=travel)
        return future_slot, frames[end]

    def _slot_target(self, proposal, height):
        origin, rack = self._rack()
        centre, bottle = self._object()
        slot = self.env.d.site_xpos[self.slot_site]
        local_goal = [proposal.goal_x, 0, height]
        distance = np.linalg.norm(slot + rack @ local_goal - centre)
        slot, rack = self._placement_frame(slot, origin, rack, distance)
        current = self._eef_rotation()
        desired = rack @ proposal.finish
        axis = desired @ current.T @ bottle[:, 2]
        target_axis = rack @ [np.cos(proposal.goal_pitch), 0, np.sin(proposal.goal_pitch)]
        cross = np.cross(axis, target_axis)
        sine = np.linalg.norm(cross)
        if sine > 1e-7:
            delta = cross * (np.arctan2(sine, axis @ target_axis) / sine)
            desired = Rotation.from_rotvec(delta).as_matrix() @ desired
        elif axis @ target_axis < 0:
            desired = Rotation.from_rotvec(np.pi * rack[:, 1]).as_matrix() @ desired
        return slot + rack @ local_goal - desired @ current.T @ (centre - self._eef()), desired

    def _above_both_rails(self, local, axis, goal_x, velocity):
        """Check the bottle centreline at both support rails before unloading the gripper."""
        if axis[0] <= 0 or not 0.0 <= local[2] <= 0.090:
            return False
        # Project relative drift over the fall into the open cradle before the pads touch a rail.
        fall_time = (velocity[2] + np.sqrt(velocity[2] ** 2 + 2 * 9.81 * local[2])) / 9.81
        landing = local[:2] + fall_time * velocity[:2]
        if abs(landing[0] - goal_x) >= 0.018:
            return False
        across = landing[1] + (self.rail_x - landing[0]) * axis[1] / axis[0]
        return np.max(np.abs(across)) < 0.012 and np.linalg.norm(velocity) < 0.12

    def _loaded_path(self, proposal, *, detour_only=False):
        """Carry on a continuous Panda joint branch, using the measured in-hand transform."""
        self.transition("turn")
        kin = self.kin
        kin.data.qpos[:] = self.env.d.qpos
        start = self.env.d.qpos[kin.qpos].copy()
        destination, wrist = self._slot_target(proposal, proposal.hover_height)
        _, rack = self._rack()
        centre, bottle = self._object()
        held_offset = self._eef_rotation().T @ (centre - self._eef())
        held_rotation = self._eef_rotation().T @ bottle
        bottle_q = self.env.m.joint(self.env.bottle.joints[0]).qposadr[0]
        obstacles = {*self.env.roles["rack_geoms"], self.env.roles["table_geom"]}
        carried = self.env.bottle_geom_ids | self.env.robot_geom_ids

        def forward(joints):
            kin.data.qpos[kin.qpos] = joints
            mujoco.mj_kinematics(self.env.m, kin.data)
            point = kin.data.site_xpos[self.site].copy()
            rotation = kin.data.site_xmat[self.site].reshape(3, 3).copy()
            kin.data.qpos[bottle_q : bottle_q + 3] = point + rotation @ held_offset
            mujoco.mju_mat2Quat(kin.data.qpos[bottle_q + 3 : bottle_q + 7], (rotation @ held_rotation).ravel())
            mujoco.mj_fwdPosition(self.env.m, kin.data)
            clear = all(
                not ((a in obstacles and b in carried) or (b in obstacles and a in carried))
                for a, b in kin.data.contact.geom[: kin.data.ncon]
            )
            return point, rotation, clear

        end = self._solve(destination, wrist, proposal.hover_joints)
        if end is None:
            end = proposal.hover_joints
        staging = self._solve(destination + rack @ [-0.12, 0, 0.045], wrist, end)
        routes = [(start, end)]
        if staging is not None:
            routes.append((start, staging, end))
        # Turn the bottle about the table normal while the arm is still well inside its reach.
        _, table = self._table()
        up = table[:, 2]
        axis = bottle[:, 2]
        heading = np.arctan2(up @ np.cross(axis, rack[:, 0]), axis @ rack[:, 0])
        midpoint = self._eef() * 0.5 + destination * 0.5 + 0.075 * up - 0.065 * rack[:, 0]
        for turn in (heading, heading - np.copysign(2 * np.pi, heading)):
            halfway = Rotation.from_rotvec(up * (turn / 2)).as_matrix() @ self._eef_rotation()
            mid_joints = self._solve(midpoint, halfway, start)
            if mid_joints is not None:
                routes.append((start, mid_joints, end))
                if staging is not None:
                    routes.append((start, mid_joints, staging, end))
        if not detour_only and _turn_angle(self._eef_rotation(), wrist) >= 2.4:
            # Finish a large turn above the approach when the final hover is blocked during the sweep.
            for height in (0.085, 0.120):
                high = self._solve(destination + rack @ [-0.12, 0, height], wrist, start)
                if high is not None:
                    routes.append((start, high))
        for route in routes:
            poses = []
            for a, b in zip(route, route[1:]):
                count = max(1, int(np.ceil(np.max(np.abs(b - a)) / (1.35 * self.control_dt))))
                for i in range(1, count + 1):
                    joints = a + (b - a) * (i / count)
                    point, rotation, clear = forward(joints)
                    if not clear:
                        break
                    poses.append((joints, point, rotation))
                else:
                    continue
                break
            else:
                if detour_only and len(route) == 2:
                    return True
                self._log("loaded_waypoints", count=len(poses), legs=len(route) - 1)
                for joints, point, rotation in poses:
                    self.controller.initial_joint = joints
                    self.orientation = rotation
                    for _ in range(5):
                        if not self._holding():
                            self._stop("lost_grasp_turn")
                            return False
                        yield self._command(point, limit=0.025)
                        if np.linalg.norm(point - self._eef()) < 0.028 and self._orientation_error() < 0.22:
                            break
                break
        else:
            self._log("no_clear_joint_route")
            if detour_only:
                return True
        self.controller.initial_joint = end
        return True

    def _forecast_grasp_window(self, future):
        """Replan from the measured resting pose when the initial forecast predicts a fall."""
        bottle, _, table = future.rotations[-1]
        if abs(bottle[:, 2] @ table[:, 2]) < 0.94:
            landing = self.forecast(48)
            vertical = np.abs(np.sum(landing.rotations[:, 0, :, 2] * landing.rotations[:, 2, :, 2], axis=1))
            # Wait for the bottle to stay down for three successive control frames.
            flat = vertical < 0.15
            frames = np.flatnonzero(flat[2:] & flat[1:-1] & flat[:-2]) + 2
            if len(frames):
                self.transition("wait_for_tip")
                for action in self._hold(OPEN, int(frames[0])):
                    if self.influenced:
                        break
                    yield action
                if self.influenced:
                    self._stop("contact_while_waiting")
                    return
                _, bottle = self._object()
                if abs(bottle[:, 2] @ self._table()[1][:, 2]) < 0.5:
                    self.standing = False
                    self.tipped_during_pick = True
                    self.starts_on_rack = self.env.get_metrics()["privileged"]["rack_contact"]
                return self.forecast()
        return future

    def _short_upright_window(self):
        """Choose a fast staging route if detached replay predicts a loss of upright support."""
        window = self.forecast(UPRIGHT_WINDOW_STEPS)
        table_frames = window.rotations[:, 2]
        upright = np.abs(np.sum(window.rotations[:, 0, :, 2] * table_frames[:, :, 2], axis=1))
        local = np.einsum("ni,nij->nj", window.positions[:, 0] - window.positions[:, 2], table_frames)
        excursion = np.linalg.norm(local[:, :2] - local[0, :2], axis=1)
        rack_local = np.einsum("ni,nij->nj", window.positions[:, 1] - window.positions[:, 2], table_frames)
        rack_excursion = np.linalg.norm(rack_local[:, :2] - rack_local[0, :2], axis=1)
        # An object moving by more than the moving standoff tolerance can escape the long route.
        changed = np.flatnonzero((upright < 0.88) | (excursion > 0.032) | (rack_excursion > 0.060))
        valid_for = float(window.times[-1] - window.times[0])
        short = bool(len(changed) or (valid_for < 6.0 and window.stop_reason == "robot_influence"))
        self._log(
            "pickup_window",
            valid_for_s=valid_for,
            minimum_upright=float(upright.min()),
            horizontal_excursion_m=float(excursion.max()),
            rack_excursion_m=float(rack_excursion.max()),
            poses_change_at_s=float(window.times[changed[0]] - window.times[0]) if len(changed) else None,
            prioritize_early_pick=short,
        )
        return short

    def _run(self):
        self.transition("plan")
        if self.influenced:
            self._stop("initial_contact")
            return
        future = self.forecast()
        if self.standing and len(future.times) > 1:
            future = yield from self._forecast_grasp_window(future)
            if future is None:
                return
        early = self.standing and len(future.times) > 1 and self._short_upright_window()
        proposal = self._select(future, prioritize_early_pick=early) if len(future.times) > 1 else None
        if proposal is None:
            self._stop("no_transfer_plan")
            return
        args = proposal.azimuth, proposal.pitch, proposal.sign, proposal.shift
        self._log("selected_grasp", angles_rad=args[:2], sign=args[2], shift_m=args[3], merit=proposal.merit)
        self.controller.initial_joint = proposal.stage_joints
        self.offset_grip = abs(proposal.shift) > 0.025
        self.direct = self.offset_grip or self._object()[1][:, 2] @ self._rack()[1][:, 0] > np.cos(0.65)
        self._log("carry_geometry", offset_grip=self.offset_grip, direct=self.direct)

        def stage():
            point, wrist = self._pinch(*self._object(), *args)
            return point - 0.065 * wrist[:, 2], wrist

        if self.standing:
            point, wrist = stage()
            centre, bottle = self._object()
            top, table = self._table()
            up = table[:, 2]
            hull = centre + self._points @ bottle.T
            if not self._direct_stage_clear(self._eef(), self._eef_rotation(), point, wrist, hull, top, up):
                # Clear the entire upright bottle before sweeping the fingers across its footprint.
                height = np.max(hull @ up) - np.min((GRIPPER_HULL @ wrist.T) @ up) + 0.025
                retreat = self._eef() + max(0, height - self._eef() @ up) * up
                initial = self._eef_rotation()
                if not (yield from self._drive(lambda: (retreat, initial), "clear", 80, 0.014)):
                    return
                before = point - 0.035 * wrist[:, 2]
                before += max(0, height - before @ up) * up
                if not (yield from self._drive(lambda: (before, wrist), "above", 110, 0.018)):
                    return
        if not (yield from self._drive(stage, "approach", 110, 0.015)):
            return
        if not (yield from self._intercept(args)) or not (yield from self._close_once(args)):
            return
        pick, wrist = self._eef(), self._eef_rotation()
        lift = pick + 0.072 * self._table()[1][:, 2]
        if not (yield from self._drive(lambda: (lift, wrist), "lift", 85, 0.016, loaded=True)):
            return

        self.controller.initial_joint = proposal.hover_joints.copy()
        _, finish = self._slot_target(proposal, proposal.hover_height)
        angle = _turn_angle(self._eef_rotation(), finish)
        self._log("loaded_turn", angle_rad=angle)
        # An upright bottle needs clearance for its vertical sweep even during a smaller turn.
        needs_turn_plan = angle > 1.6 or (self.standing and angle > 1.25)
        if needs_turn_plan and not self.direct:
            if not (yield from self._loaded_path(proposal, detour_only=angle <= 1.6)):
                return

        def hover():
            point, wrist = self._slot_target(proposal, proposal.hover_height)
            if not self.standing or self.offset_grip:
                return point, wrist
            up = self._rack()[1][:, 2]
            bottle = self._object()[1]
            final = wrist @ self._eef_rotation().T @ bottle
            # Compensate part of the vertical sweep without delaying entry onto the moving rails.
            current_bottom = np.min(self._points @ (bottle.T @ up))
            horizontal_bottom = np.min(self._points @ (final.T @ up))
            return point + 0.75 * max(0.0, horizontal_bottom - current_bottom) * up, wrist

        # An eccentric upright pinch carries a larger moment during a quarter-turn or more.
        slow_turn = self.standing and self.offset_grip and angle > 1.6
        if not (yield from self._drive(hover, "transfer", 140, 0.017, loaded=True, slow_turn=slow_turn)):
            return
        self.transition("seat")
        self._trim.fill(0)
        height = proposal.hover_height
        # Bottles picked up from the rack can drift axially during a direct descent.
        guided_seat = self.direct and self.starts_on_rack
        for i in range(130):
            conditions = self.env.get_metrics()["success"]["subconditions"]
            centre, bottle = self._object()
            slot = self.env.d.site_xpos[self.slot_site]
            rack_origin, rack_frame = self._rack()
            local = rack_frame.T @ (centre - slot)
            if self.direct and not guided_seat:
                lateral_error = np.array([proposal.goal_x - local[0], -local[1], 0.0])
                # Stay clear of the rails until the carried bottle is laterally centred.
                crossing_rail = height <= 0.055 and (abs(local[1]) >= 0.014 or not conditions["aligned"])
                if crossing_rail:
                    height = min(proposal.hover_height, height + 0.002)
                    self._trim = np.clip(self._trim + 0.06 * (rack_frame @ lateral_error), -0.020, 0.020)
                elif i:
                    height = max(-0.015, height - 0.002)
            else:
                lateral_error = np.array([proposal.goal_x - local[0], -local[1], 0.0])
                if abs(lateral_error[0]) < 0.022 and abs(lateral_error[1]) < 0.015 and conditions["aligned"]:
                    height = max(-0.012, height - 0.002)
                self._trim = np.clip(self._trim + 0.06 * (rack_frame @ lateral_error), -0.020, 0.020)
            point, self.orientation = self._slot_target(proposal, height)
            twist = body_origin_twist(self.env.m, self.env.d, self.env.rack_body_id)
            rack_velocity = twist[3:] + np.cross(twist[:3], centre - rack_origin)
            relative = body_origin_twist(self.env.m, self.env.d, self.env.bottle_body_id)[3:] - rack_velocity
            over_cradle = (
                conditions["inside_selected_slot"]
                and abs(local[1]) < 0.012
                and local[2] < 0.045
                and np.linalg.norm(relative) < 0.12
            )
            over_rails = conditions["aligned"] and self._above_both_rails(
                local, rack_frame.T @ bottle[:, 2], proposal.goal_x, rack_frame.T @ relative
            )
            # A higher drop gives relative motion more time to carry the bottle off the rails.
            drop_speed_limit = 0.075 if local[2] > 0.065 else 0.115
            can_drop = np.linalg.norm(relative) < drop_speed_limit and (over_cradle or over_rails)
            # A moving, off-centre drop has little margin for the hand's lag while the pads open.
            off_centre = abs(local[0]) > 0.018 or abs(local[1]) > 0.010
            rack_drift = np.linalg.norm(rack_velocity) * self.motion.mapper.profile.response_time_s
            relative_drift = np.linalg.norm(relative) * self.motion.mapper.profile.response_time_s
            matched_rack = relative_drift < 0.010
            quiet_drop = can_drop and (not off_centre or rack_drift < 0.012 or matched_rack)
            if conditions["aligned"] and (conditions["supported"] or quiet_drop):
                self._log("open_over_slot", local_m=local, relative_speed=float(np.linalg.norm(relative)))
                break
            if not self._holding():
                if conditions["inside_selected_slot"] and conditions["aligned"] and conditions["released"]:
                    self._log("settling_over_slot", local_m=local)
                    break
                self._stop("seat_lost_grasp")
                return
            top, table = self._table()
            half = self.env.m.geom_size[self.env.roles["table_geom"], :2]
            rack_xy = (table.T @ (rack_origin - top))[:2]
            if np.any(np.abs(rack_xy) > half):
                self._stop("rack_at_table_edge")
                return
            yield self._command(point, limit=0.012 if self.direct else 0.022)
        else:
            self._log("seat_end", local_m=local, conditions=conditions, relative_speed=np.linalg.norm(relative))
            self._stop("seat_failed")
            return
        self.transition("release")
        self.rack_future = None
        self.grip = OPEN
        self._trim.fill(0)
        self._loaded = False
        point = self._eef()
        retreat_axis = self.orientation[:, 2].copy()
        # After a moving intercept, track the rack while unloading if its motion and
        # the bottle's residual slip both exceed the slot clearance over the opening time.
        opening_time = 12 * self.control_dt
        rim_intercept = self.intercepting_rack and abs(local[1]) >= 0.012
        follow_rack = (self.tipped_during_pick or rim_intercept) and (
            opening_time * min(np.linalg.norm(rack_velocity), np.linalg.norm(relative)) > 0.012
        )
        # Keep the fingers alongside the bottle while they open over a moving slot.
        follow_opening = not conditions["released"] and np.linalg.norm(rack_velocity) * opening_time > 0.012
        origin, frame = self._rack()
        hand_local = frame.T @ (point - origin)
        wrist_local = frame.T @ self.orientation
        self._log(
            "unload",
            follow_rack=bool(follow_rack or follow_opening),
            rack_speed_m_s=float(np.linalg.norm(rack_velocity)),
        )
        for tick in range(152):
            if self.env.get_metrics()["success"]["passed"]:
                self.verified = True
                self.transition("done")
                return
            if follow_rack or (follow_opening and tick < 12):
                origin, frame = self._rack()
                self.orientation = frame @ wrist_local
                hand = origin + frame @ hand_local
                retreat = min(0.09, max(0, tick - 12) * 0.006)
                target = hand - retreat * self.orientation[:, 2]
                if not follow_rack:
                    point = hand
                    retreat_axis = self.orientation[:, 2].copy()
            else:
                target = point if tick < 12 else point - 0.09 * retreat_axis
            yield self._command(target)
        self._stop("release_unstable")


class MJWarpWineRackFutureOracle(MJWarpHostSync, WineRackFutureOracle):
    """Replay pickup and rack motion with separate CUDA contact boundaries."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        batch = self.batch
        horizon = UPRIGHT_WINDOW_STEPS * self.control_dt
        self.forecaster = MJWarpForecaster(batch, self.binding, horizon, max_horizon_s=horizon)
        self.forecaster.permission = lambda: not self.influenced and not self.binding.contact(self.env.d)
        self.rack_forecaster = MJWarpForecaster(
            batch, self.rack_binding, RACK_FORECAST_STEPS * self.control_dt, use_binding_masks=True
        )
        self.rack_forecaster.permission = lambda: (
            self._loaded
            and self.state.time_s - self.rack_contact_time >= self.control_dt
            and not self.rack_binding.contact(self.env.d)
        )
        previous = getattr(batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            self._observe_interval()

        batch.interval_observer = observe
        self._future_resources.callback(setattr, batch, "interval_observer", previous)
        for predictor in (self.forecaster, self.rack_forecaster):
            self._future_resources.callback(setattr, predictor, "permission", lambda: False)

    def _observe_interval(self):
        history = self.batch.contact_history
        start = self.env._physics_step_index - self.batch.steps
        if not self.influenced:
            hits = np.flatnonzero(history & 2)
            if len(hits):
                tick = start + int(hits[0])
                self._first_influence(tick, tick * self.batch.dt)
        if self._loaded:
            hits = np.flatnonzero(history & 4)
            if len(hits):
                self._rack_contact((start + int(hits[-1]) + 1) * self.batch.dt)

    @property
    def forecast_calls(self):
        return self.forecaster.calls + self.rack_forecaster.calls

    def _native_future(self, binding, steps, epoch):
        batch = self.batch
        tick = int(batch.tick.numpy()[0])
        if tick != self.env._physics_step_index or tick != batch.policy_step * batch.steps:
            raise RuntimeError("WineRack forecast requires a synchronized CUDA control boundary")
        predictor = self.rack_forecaster if binding is self.rack_binding else self.forecaster
        maximum = predictor.max_steps
        if not 1 <= steps <= maximum:
            raise ValueError(f"WineRack forecast requires 1 to {maximum} control steps")
        try:
            predictor.max_steps = steps
            return predictor.forecast(epoch=epoch)
        finally:
            predictor.max_steps = maximum
