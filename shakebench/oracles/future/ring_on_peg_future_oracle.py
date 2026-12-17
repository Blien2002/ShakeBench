"""Forecast a free ring's wall pinch, then thread it using the measured ring and peg."""

from collections import Counter

import numpy as np

from shakebench.oracles.future.arrival import Segment, blend
from shakebench.oracles.future.base import ContactPlan, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import PassiveBinding, body_origin_twist, certified_cpu_forecast
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary import ring_oracle as ring
from shakebench.oracles.ordinary.kinematics import _ArmKinematics, _frame, _rotation, _turn_angle


class RingOnPegFutureOracle(ShakeBenchFutureOracle, ring.RingStackOracle):
    """Intercept one rim at a time. Only released and separated hands may query again."""

    require_control_step = True
    forecast_horizon_s = 0.85

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self.data = env.sim.data._data
        self.context = env.get_policy_task_context()
        self.order = self.context["placement_order"]
        self.active = self.order[0]
        self.binding = PassiveBinding(env)
        self.binding.body_ids = [env.ring_body_ids[self.active]]
        self.pads = {
            env.sim.model.geom_name2id(name)
            for side in ("left_fingerpad", "right_fingerpad")
            for name in env.robots[0].gripper["right"].important_geoms[side]
        }
        self.gate, self.epoch, self.forecast_calls = "free", 0, 0
        self.last_near = -np.inf
        self.last_time = self.state.time_s
        self.side = 1
        self.grasp_axis = self.home_closing
        self._bind_physics()

    def _bind_physics(self):
        self._observe_physics(self._observe)
        self._observe(self.state.time_s)

    def _observe(self, time_s, policy_step=False):
        if self.binding.contact(self.data, tolerance=0.002):
            self.last_near = time_s
            if self.binding.contact(self.data):
                self._influence(time_s)

    def _influence(self, time_s):
        if self.gate == "free":
            self.gate = "controlled"
            self._clear_contact_plan()
            self.motion.hold_target = None
            self.orientation = self._eef_rotation()
            self._log("influence", time_s=time_s, ring=self.active, epoch=self.epoch)

    def _check_clock(self):
        if (
            self.env._physics_step_index < self.start_tick
            or self.data is not self.env.sim.data._data
            or self.state.time_s < self.last_time
        ):
            self.reset()
        self.last_time = self.state.time_s

    def _prepare_action(self, observation, *, time_s):
        self._check_clock()
        super()._prepare_action(observation, time_s=time_s)

    def _passive_future(self):
        return certified_cpu_forecast(
            self.env, self.binding, round(self.forecast_horizon_s / self.control_dt), self.epoch
        )

    def forecast(self):
        self._require_open()
        self._check_clock()
        if self.gate != "free" or self.binding.contact(self.data):
            raise RuntimeError("ring forecast requires separation from robot influence")
        if self.env._physics_step_index % self.env._control_steps:
            raise RuntimeError("ring forecast requires a complete control interval")
        if self._contact_prediction is not None and self.contact_plan is None:
            if abs(self._contact_prediction.times[0] - self.state.time_s) > 1e-6:
                self._clear_contact_plan()
        if self._contact_prediction is None:
            future = self._passive_future()
            self._contact_prediction = future
            self.forecast_calls += 1
            self._log(
                "forecast",
                ring=self.active,
                epoch=self.epoch,
                start=future.times[0],
                end=future.times[-1],
                source=future.source_hash,
                reason=future.stop_reason,
            )
        return self._contact_prediction

    @property
    def _body(self):
        return self.env.ring_body_ids[self.active]

    def _grasp(self, center, rotation, *, closing=None, side=None):
        up = rotation[:, 2] * np.sign(rotation[2, 2])
        frame = _frame(self.grasp_axis if closing is None else closing, -up)
        spec = self.context["rings"][self.active]
        radius = (spec["outer_radius"] + spec["inner_radius"]) / 2
        side = self.side if side is None else side
        return center + side * radius * frame[:, 0] + ring.GRASP_HEIGHT_OFFSET_M * up, frame

    def _live_grasp(self):
        return self._grasp(self.data.xpos[self._body], self.data.xmat[self._body].reshape(3, 3))

    def _select_side(self, avoid_side=None):
        other = next(name for name in self.order if name != self.active)
        neighbor = self.data.xpos[self.env.ring_body_ids[other]]
        clearance = self.context["rings"][other]["outer_radius"] + ring.OPEN_FINGER_SWEEP_RADIUS_M
        choices = []
        for side in (-1, 1):
            self.side = side
            point, _ = self._live_grasp()
            choices.append(
                (
                    np.linalg.norm(point[:2] - neighbor[:2]) < clearance,
                    self.side == avoid_side,
                    np.linalg.norm(point - self._eef()),
                    self.side,
                )
            )
        self.side = min(choices)[-1]

    def _select_plan(self, future):
        start, wrist = self._eef(), self._eef_rotation()
        spec = self.context["rings"][self.active]
        wall = spec["outer_radius"] - spec["inner_radius"]
        gripper = self.env.robots[0].gripper["right"]
        ranges = self.env.sim.model.actuator_ctrlrange[self.binding.finger_actuators]
        travel_per_step = np.sum(np.ptp(ranges, axis=1)) * gripper.speed / 2
        # The measured jaws lag their actuator targets by about 0.1 s during a rim pinch.
        response_steps = int(np.ceil(0.1 / self.control_dt))
        close_steps = max(1, int(np.ceil((self.state.opening() - wall) / travel_per_step))) + response_steps
        ik = _ArmKinematics(self.env)
        rejected = Counter()
        frames = [self._grasp(p[0], r[0]) for p, r in zip(future.positions, future.rotations)]
        lead = self.controller.kd / self.controller.kp
        for tracking in (True, False):
            for end in range(close_steps + 2, len(future.times)):
                close = end - close_steps
                point, frame = frames[end]
                duration = future.times[close] - future.times[0]
                if 1.875 * np.linalg.norm(frames[close][0] - start) > ring.APPROACH_SPEED_MPS * duration:
                    rejected["distance"] += 1
                    continue
                curve = Segment(future.times[0], duration, start, point, wrist, frame)
                poses = []
                for i, t in enumerate(future.times[: end + 1]):
                    pos, rot = curve.sample(t)[:2]
                    if tracking:
                        u = blend(t - future.times[0], duration)[0]
                        pos += u * (frames[i][0] - point)
                    poses.append((pos, rot))
                if not tracking:
                    sweep = future.positions[close : end + 1, 0] - future.positions[end, 0]
                    if np.max(np.linalg.norm(sweep, axis=1)) > spec["inner_radius"] - 0.012:
                        rejected["rim_clearance"] += 1
                        continue
                plan = ContactPlan(future.times[: end + 1], *zip(*poses), future.times[close], future.source_hash)
                if np.max(np.abs(plan.twists * lead / self.state.action_scale)) > 1:
                    rejected["osc_budget"] += 1
                    continue
                if np.isfinite(ik.path_margin(poses[::3] + [poses[-1]], minimum_margin=0.02)):
                    return plan
                rejected["ik"] += 1
        self._log("no_plan", samples=len(future.times), close_steps=close_steps, rejection_counts=dict(rejected))
        return None

    def _intercept(self, hover_height, avoid_side=None, *, staged=False):
        self.transition("approach", ring=self.active)
        if not staged:
            self._select_side(avoid_side)
        near_hover_steps = 0
        for _ in range(100):
            point, self.orientation = self._live_grasp()
            hover = point - hover_height * self.orientation[:, 2]
            if self.gate != "free":
                return "influence_before_interception"
            distance = np.linalg.norm(hover - self._eef())
            if distance < 0.025 and self.state.opening() > 0.070:
                break
            # Compensate tracking lag if the open hand stays near a moving hover point.
            near_hover_steps = near_hover_steps + 1 if distance < 0.04 else 0
            if near_hover_steps * self.control_dt >= 0.4:
                twist = body_origin_twist(self.env.sim.model._model, self.data, self._body)
                velocity = twist[3:] + np.cross(twist[:3], hover - self.data.xpos[self._body])
                hover += self.controller.kd[:3] / self.controller.kp[:3] * velocity
            yield self._command(hover, -1, limit=0.04)
        else:
            return "hover_unreachable"

        # Narrow the empty jaws above the rim so the final closure fits a short passive window.
        spec = self.context["rings"][self.active]
        pregrasp_width = spec["outer_radius"] - spec["inner_radius"] + 0.025
        for _ in range(12):
            if np.abs(self.data.ctrl[self.binding.finger_actuators]).sum() <= pregrasp_width:
                break
            point, self.orientation = self._live_grasp()
            if self.gate != "free":
                return "influence_before_interception"
            yield self._command(point - hover_height * self.orientation[:, 2], 1, limit=0.03)

        if self.gate != "free":
            return "influence_before_interception"
        self._clear_contact_plan()
        self.transition("intercept", ring=self.active)
        for _ in range(8):
            future = self.forecast()
            self.contact_plan = self._select_plan(future)
            if self.contact_plan is not None:
                plan = self.contact_plan
                self._log("commit", close_s=plan.close_at_s, contact_s=plan.contact_time_s, ring=self.active)
                for i, clock in enumerate(plan.times[:-1]):
                    if self.gate != "free":
                        if self.active == "small" and plan.close_at_s - clock > 0.30:
                            return "premature_rim_contact"
                        return
                    if abs(clock - self.state.time_s) > 1e-6 or future.epoch != self.epoch:
                        break
                    error, turn = pose_replay_error(
                        future.positions[i, 0],
                        future.rotations[i, 0],
                        self.data.xpos[self._body],
                        self.data.xmat[self._body].reshape(3, 3),
                    )
                    if error > REPLAY_POSITION_TOLERANCE_M or turn > REPLAY_ROTATION_TOLERANCE_RAD:
                        self._log("live_divergence", position_m=error, rotation_rad=turn)
                        break
                    p, self.orientation, twist, _ = plan.sample(clock + self.control_dt / 2)
                    lead = self.controller.kd[:3] / self.controller.kp[:3]
                    yield self._command(p + lead * twist[:3], 1 if clock >= plan.close_at_s else 0, limit=0.05)
            if self.gate != "free":
                return
            self._clear_contact_plan()
            point, self.orientation = self._live_grasp()
            reopen = self.state.opening() < pregrasp_width - 0.008
            yield self._command(point - 0.024 * self.orientation[:, 2], -1 if reopen else 0, limit=0.025)
            if self.gate != "free":
                return "influence_before_interception"
        return "no_qualified_ring_intercept"

    def _separated(self):
        return self.state.opening() > 0.07 and self.state.time_s - self.last_near > 2 * self.control_dt

    def _new_epoch(self):
        self.epoch += 1
        self.gate = "free"
        self._clear_contact_plan()

    def _pickup(self):
        avoid_side = None
        early_contact = False
        for attempt in range(3):
            reason = yield from self._intercept(0.030 if attempt == 0 else 0.045, avoid_side)
            if reason is None:
                return
            if reason not in ("influence_before_interception", "no_qualified_ring_intercept") or attempt == 2:
                return reason
            avoid_side = self.side if reason == "no_qualified_ring_intercept" else None
            if reason == "influence_before_interception":
                if early_contact and self.active == "small":
                    return reason
                early_contact = True
                self.transition("clear_early_contact", ring=self.active)
            else:
                # An achieved-pose hold close to the worktable can repeatedly truncate the passive window.
                self.transition("restage_pickup", ring=self.active, reason=reason)
            if not (yield from self._withdraw(self._eef() + [0, 0, 0.07])):
                return "hand_did_not_separate"

    def _withdraw(self, clear):
        for _ in range(60):
            yield self._command(clear, -1, limit=0.035)
            if self._separated() and np.linalg.norm(clear - self._eef()) < 0.02:
                if self.gate != "free":
                    self._new_epoch()
                return True
        return False

    def _recovery_grasp(self, tried, height, hover_height):
        """Select a different rim with a continuous IK path through an overhead pose."""
        ik = _ArmKinematics(self.env)
        center = self.data.xpos[self._body]
        rotation = self.data.xmat[self._body].reshape(3, 3)
        other = next(name for name in self.order if name != self.active)
        neighbor = self.data.xpos[self.env.ring_body_ids[other]]
        clearance = self.context["rings"][other]["outer_radius"] + ring.OPEN_FINGER_SWEEP_RADIUS_M
        low_overhead = height - self._table()[0][2] < 0.18
        start = self._eef()[:2]
        peg_from_start = self.data.xpos[self.env.peg_body_id, :2] - start
        peg_clearance = self.context["peg_head_radius_m"] + ring.OPEN_FINGER_SWEEP_RADIUS_M
        candidates = []
        for degrees in (-60, 60, -30, 30, -90, 90):
            closing = _rotation((0, 0, 1), np.deg2rad(degrees)) @ self.home_closing
            overhead = _frame(closing, (0, 0, -1))
            for side in (-1, 1):
                if (degrees, side) in tried:
                    continue
                point, frame = self._grasp(center, rotation, closing=closing, side=side)
                if np.linalg.norm(point[:2] - neighbor[:2]) < clearance:
                    continue
                if low_overhead:
                    segment = point[:2] - start
                    fraction = np.clip((peg_from_start @ segment) / max(segment @ segment, 1e-12), 0.0, 1.0)
                    if np.linalg.norm(peg_from_start - fraction * segment) < peg_clearance:
                        continue
                hover = point - hover_height * frame[:, 2]
                above = np.r_[point[:2], height]
                margin, travel, _, _ = ik.track([(above, overhead), (hover, frame), (point, frame)])
                if margin >= 0.02:
                    candidates.append((float(travel.sum()), degrees, side, closing))
        return min(candidates, default=None, key=lambda entry: entry[:3])

    def _recover_pickup(self, reason):
        tried = set()
        hover_height = 0.04
        for _ in range(4):
            self.transition("recover_pickup", ring=self.active, reason=reason)
            self.orientation = self._eef_rotation()
            clear = self._eef()
            clear[2] = max(clear[2], self._table()[0][2] + 0.24)
            if not (yield from self._withdraw(clear)):
                return "hand_did_not_separate"
            overhead_height = clear[2]
            choice = self._recovery_grasp(tried, overhead_height, hover_height)
            if choice is None and self.active == "small":
                # Far rims can be reached when the overhead pose is closer to the worktable.
                overhead_height = self._table()[0][2] + 0.16
                choice = self._recovery_grasp(tried, overhead_height, hover_height)
            if choice is None:
                self._log("no_recovery_rim", ring=self.active)
                return reason
            _, degrees, self.side, self.grasp_axis = choice
            tried.add((degrees, self.side))
            self._log("recover_rim", ring=self.active, heading_deg=degrees, side=self.side, height_m=overhead_height)
            self.orientation = _frame(self.grasp_axis, (0, 0, -1))
            for _ in range(55):
                point, _ = self._live_grasp()
                above = np.r_[point[:2], overhead_height]
                if self.gate != "free":
                    break
                if (
                    np.linalg.norm(above - self._eef()) < 0.025
                    and _turn_angle(self._eef_rotation(), self.orientation) < 0.15
                ):
                    reason = yield from self._intercept(hover_height, staged=True)
                    if reason is None:
                        reason = yield from self._pinch()
                    if reason is None:
                        return
                    break
                yield self._command(above, -1, limit=0.04, rotation_limit=0.22)
            else:
                self._log("recovery_hover_timeout", ring=self.active)
        return reason

    def _pinched(self):
        return self.state.touching_geoms(self.env.ring_geom_ids[self.active], self.pads) == self.pads

    def _low_release_clear(self, up, lateral, clearance, peg_twist, drop_height, *, plane_cosine=1.0):
        """Estimate lateral clearance through a short drop over a moving cap."""
        peg = self.env.peg_body_id
        center = self.data.xpos[self._body] - self.data.xpos[peg]
        height = center @ up
        if not 0 < drop_height <= 2 * self.context["ring_half_height_m"] / plane_cosine or lateral >= clearance - 0.002:
            return False
        model = self.env.sim.model._model
        gravity = -(model.opt.gravity @ up)
        if gravity <= 0:
            return False
        ring_twist = body_origin_twist(model, self.data, self._body)
        relative_velocity = ring_twist[3:] - peg_twist[3:] - np.cross(peg_twist[:3], center)
        axial_speed = relative_velocity @ up
        flight = (axial_speed + np.sqrt(axial_speed**2 + 2 * gravity * drop_height)) / gravity
        drift = relative_velocity - axial_speed * up
        return np.linalg.norm(center - height * up + flight * drift) < clearance - 0.003

    def _pinch(self):
        self.transition("pinch", ring=self.active)
        for step in range(36 if self.active == "small" else 22):
            point, self.orientation = self._live_grasp()
            if self._pinched():
                return
            error = point - self._eef()
            # Give a centered small rim time to settle into both pads after an early finger contact.
            if step >= 22 and np.linalg.norm(error) > 0.025:
                break
            # An early touch can be on top of the wall. Descend with room for it between the pads.
            down = self.orientation[:, 2]
            high = error @ down > self.context["ring_half_height_m"]
            twist = body_origin_twist(self.env.sim.model._model, self.data, self._body)
            velocity = twist[3:] + np.cross(twist[:3], point - self.data.xpos[self._body])
            lead = self.controller.kd[:3] / self.controller.kp[:3]
            yield self._command(point + lead * velocity, -1 if high else 1, limit=0.045)
        return "rim_pinch_unconfirmed"

    def _carry(self):
        peg = self.env.peg_body_id
        self.transition("lift", ring=self.active)
        lift = self._eef() + [0, 0, ring.PEG_TRANSIT_HEIGHT_M]
        for _ in range(60):
            if self.data.xpos[self._body, 2] > self.data.xpos[peg, 2] + ring.PEG_TRANSIT_HEIGHT_M - 0.02:
                break
            yield self._command(lift, 1, limit=0.025)
        else:
            self.abort("ring_lift_failed")
            return

        # Keep the jaws outside the cap while lowering the held rim. Both offsets are measured every action.
        half_height = self.context["ring_half_height_m"]
        peg_height = self.context["peg_height_m"]
        small_ring = self.active == "small"
        release_height = peg_height + half_height + 0.004
        if small_ring:
            # Engage the shaft before opening the narrow ring over a moving target.
            release_height = peg_height - 2 * half_height
        previous_velocity = None
        centering_bias = np.zeros(3)
        for phase, height in (
            ("carry", ring.PEG_TRANSIT_HEIGHT_M),
            ("align", release_height),
        ):
            inserting = phase == "align" and small_ring
            self.transition(phase, ring=self.active)
            for step in range(220 if inserting else 120):
                up = self.data.xmat[peg].reshape(3, 3)[:, 2]
                delta = self.data.xpos[peg] + height * up - self.data.xpos[self._body]
                twist = body_origin_twist(self.env.sim.model._model, self.data, peg)
                if phase == "carry":
                    if np.linalg.norm(delta) < 0.015:
                        break
                else:
                    axial = np.dot(delta, up)
                    planar_error = delta - axial * up
                    lateral = np.linalg.norm(planar_error)
                    hole = self.context["rings"][self.active]["inner_radius"]
                    cap_radius = self.context["peg_head_radius_m"]
                    clearance = hole * np.cos(np.pi / self.context["ring_segments"]) - cap_radius
                    threaded = self.env.get_metrics()["success"]["subconditions"][self.active]["threaded"]
                    if small_ring:
                        ring_up = self.data.xmat[self._body].reshape(3, 3)[:, 2]
                        cosine = float(np.clip(ring_up @ up, -1, 1))
                        sine = np.sqrt(1 - cosine**2)
                        tilt = np.arctan2(sine, cosine)
                        if tilt > np.deg2rad(7) and sine > 1e-6:
                            self.orientation = _rotation(np.cross(ring_up, up), min(tilt, 0.15)) @ self._eef_rotation()
                        outer = self.context["rings"][self.active]["outer_radius"]
                        rim_above_cap = height - axial + half_height * abs(cosine) + outer * sine - peg_height
                        late = step * self.control_dt >= 4.0
                        retrying = step * self.control_dt >= 6.0
                        level = tilt <= np.deg2rad(10)
                        centered = lateral < clearance - 0.002
                        # Reserve clearance for the cap's projection across the tilted slab.
                        can_lower_tilted = (
                            late
                            and not level
                            and tilt <= np.deg2rad(20)
                            and lateral + (half_height * sine + cap_radius * (1 - cosine)) / cosine < clearance - 0.001
                        )
                        if retrying and threaded and centered and not level and tilt <= np.deg2rad(28):
                            can_lower_tilted = True
                        if threaded and (
                            (rim_above_cap <= 0 and (level or can_lower_tilted))
                            or (level and self._low_release_clear(up, lateral, clearance, twist, rim_above_cap))
                        ):
                            break
                        if late and threaded and np.deg2rad(10) < tilt <= np.deg2rad(40) and lateral < 0.004:
                            # Capture starts when the cap reaches the tilted hole's lower face.
                            cap_normal = (axial + peg_height - height) * cosine - lateral * sine
                            if cap_normal >= -half_height:
                                drop = (half_height - cap_normal) / cosine
                                if drop <= 0 or self._low_release_clear(
                                    up, lateral, clearance, twist, drop, plane_cosine=cosine
                                ):
                                    break
                        if centered and (level or can_lower_tilted):
                            # Decouple descent from centering so a lateral jolt does not keep lifting the ring.
                            vertical = np.clip(axial, -0.015 if can_lower_tilted else -0.024, 0.010)
                        elif rim_above_cap > 0 and not (retrying and height - axial < peg_height + half_height):
                            standoff = peg_height + half_height + 0.003
                            vertical = np.clip(standoff - (height - axial), -0.008, 0.012)
                        else:
                            vertical = 0.0
                        delta += (vertical - axial) * up
                        if late and np.deg2rad(10) < tilt <= np.deg2rad(28 if retrying else 20) and lateral < 0.018:
                            # Remove the persistent centering error while the held rim rests near the cap.
                            centering_bias += 2 * self.control_dt * planar_error
                            centering_bias -= (centering_bias @ up) * up
                            centering_bias *= min(1.0, 0.012 / max(np.linalg.norm(centering_bias), 1e-12))
                            delta += centering_bias
                    elif threaded and lateral < clearance - 0.002 and abs(axial) < 0.005:
                        break
                velocity = twist[3:] + np.cross(twist[:3], height * up)
                lead = self.controller.kd[:3] / self.controller.kp[:3]
                target = self._eef() + delta + lead * velocity
                if inserting and previous_velocity is not None:
                    # OSC applies a position command over a whole control interval.
                    acceleration = (velocity - previous_velocity) / self.control_dt
                    target += 0.5 * self.control_dt * velocity + acceleration * (
                        1 / self.controller.kp[:3] + 0.5 * self.control_dt * lead
                    )
                previous_velocity = velocity
                yield self._command(target, 1, limit=0.05 if inserting else 0.04)
            else:
                self.abort("peg_alignment_timeout")
                return

    def _run(self):
        if self.context["initial_phase"] == "middle":
            # Let the scorer confirm the pre-seated large ring before choosing a pickup.
            for _ in range(round(20 / self.control_dt)):
                if self.env.get_metrics()["success"]["stage"]:
                    break
                peg = self.env.peg_body_id
                delta = self.data.xmat[peg].reshape(3, 3).T @ (self.data.xpos[self._body] - self.data.xpos[peg])
                if (
                    np.linalg.norm(delta[:2])
                    > self.context["rings"][self.active]["outer_radius"] + self.context["peg_head_radius_m"]
                ):
                    break
                yield self._command(self._eef(), -1)
            else:
                self.abort("preseated_ring_did_not_settle")
                return
        for index, name in enumerate(self.order):
            if self.env.get_metrics()["success"]["stage"] > index:
                continue
            self.active = name
            self.binding.body_ids = [self._body]
            for retry in range(2):
                reason = yield from self._place(index, name)
                if self.abort_requested:
                    return
                if reason is None:
                    break
                conditions = self.env.get_metrics()["success"]["subconditions"][name]
                supports = {self.env.table_geom_id} | self.env.board_geom_ids
                if (
                    retry
                    or not self._separated()
                    or not conditions["released"]
                    or not conditions["upright"]
                    or conditions["threaded"]
                    or not self.state.touching_geoms(self.env.ring_geom_ids[name], supports)
                ):
                    self.abort(reason)
                    return
                self.transition("recover_released_ring", ring=name, reason=reason)
                self._new_epoch()
            if index + 1 < len(self.order):
                self._new_epoch()
        self.verified = self.env.get_metrics()["success"]["passed"]
        self.transition("done")

    def _place(self, index, name):
        self.grasp_axis = self.home_closing
        reason = yield from self._pickup()
        if reason is None:
            reason = yield from self._pinch()
        if reason is not None:
            reason = yield from self._recover_pickup(reason)
            if reason is not None:
                self.abort(reason)
                return
        yield from self._carry()
        if self.abort_requested:
            return
        self.transition("release", ring=name)
        # Follow the moving pedestal during the finite jaw-opening time. Stop correcting from
        # the ring pose once released so a falling ring never pulls the tool down onto the cap.
        peg = self.env.peg_body_id
        peg_frame = self.data.xmat[peg].reshape(3, 3)
        release_offset = peg_frame.T @ (self._eef() - self.data.xpos[peg])
        for _ in range(ring.OPEN_STEPS):
            offset = self.data.xmat[peg].reshape(3, 3) @ release_offset
            twist = body_origin_twist(self.env.sim.model._model, self.data, peg)
            velocity = twist[3:] + np.cross(twist[:3], offset)
            lead = self.controller.kd[:3] / self.controller.kp[:3]
            yield self._command(self.data.xpos[peg] + offset + lead * velocity, -1, limit=0.04)
        self.transition("retreat", ring=name)
        clear = self._eef() + [0, 0, 0.09]
        for elapsed in range(round(20 / self.control_dt)):
            yield self._command(clear, -1, limit=0.03)
            score = self.env.get_metrics()["success"]
            # Solver support can disappear briefly on an upward jolt while the ring stays threaded.
            ring_to_peg = self.data.xpos[self._body] - self.data.xpos[self.env.peg_body_id]
            if elapsed > round(1.5 / self.control_dt) and np.linalg.norm(ring_to_peg) > self.context["peg_height_m"]:
                return "released_ring_off_peg"
            if score["stage"] > index and self._separated():
                break
        else:
            return "ring_did_not_seat"

    def _task_diagnostics(self):
        return dict(super()._task_diagnostics(), gate=self.gate, epoch=self.epoch, forecast_calls=self.forecast_calls)

    def _close_task(self):
        super()._close_task()
        self.device_forecaster = None


class MJWarpRingOnPegFutureOracle(RingOnPegFutureOracle):
    """Read native CUDA passive replays and the live substep contact latch."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.device_forecaster = MJWarpForecaster(self.batch, self.binding, self.forecast_horizon_s)
        self.device_forecaster.permission = lambda: self.gate == "free"
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            start = self.env._physics_step_index - self.batch.steps
            self.last_near = (int(self.batch.last_near_tick.numpy()[0]) + 1) * self.batch.dt
            ticks = np.flatnonzero(self.batch.contact_history & 2)
            if len(ticks):
                self._influence((start + int(ticks[0]) + 1) * self.batch.dt)

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)
        self._observe(self.state.time_s)

    def _passive_future(self):
        return self.device_forecaster.forecast(epoch=self.epoch)
