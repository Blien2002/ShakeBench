"""Time a closed-hand EdgeRescue approach against a replay-qualified passive future."""

import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.environments.edge_rescue import IN_ZONE_HOLD_RULE, SAFE_HALF_XY_M
from shakebench.models.objects.shakebench_objects import APPLE_STABLE_QUATS_WXYZ
from shakebench.oracles.future.arrival import Segment
from shakebench.oracles.future.base import ContactPlan, MJWarpHostSync, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import (
    CONTACT_TOLERANCE_M,
    PassiveBinding,
    body_origin_twist,
    certified_cpu_forecast,
)
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    pose_replay_error,
)
from shakebench.oracles.ordinary import edge_rescue_oracle as edge
from shakebench.oracles.ordinary.grasp import finger_geom_groups
from shakebench.oracles.ordinary.kinematics import IK_MARGIN_MIN_RAD, _ArmKinematics
from shakebench.oracles.ordinary.motion import CLOSE, OPEN

EDGE_INWARD_NORMALS = {"near": (1, 0), "left": (0, 1), "right": (0, -1)}
OUTBOARD_MARGIN_M = 0.045
OUTBOARD_HOVER_M = 0.105
OUTBOARD_TRANSIT_SPEED_MPS = 0.43
BALL_BRAKE_DISTANCE_M = 0.14
BALL_BRAKE_SPEED_MPS = 0.065
BALL_BRAKE_GAIN_S = 0.12
BALL_BRAKE_MIN_LEAD_M = -0.003
BALL_BRAKE_MAX_LEAD_M = 0.007
BALL_RETREAT_STEPS = 12
APPLE_CONTACT_SPEED_MPS = 0.22
APPLE_PUSH_SPEED_MPS = (0.035, 0.10)
APPLE_PUSH_SPEED_GAIN_S = 0.14
APPLE_REST_NORMALS = Rotation.from_quat(np.roll(APPLE_STABLE_QUATS_WXYZ, -1, axis=1)).as_matrix()[:, 2, :]
S2_PAD_STAGE_LEAD_S = (2.6, 2.9)
S2_PAD_DESCENT_LEAD_S = 1.63
S2_PAD_RELEASE_LEAD_S = 0.185


class EdgeRescueFutureOracle(ShakeBenchFutureOracle, edge.EdgeRescueOracle):
    """Plan the rear-face intercept, then perform the stroke and verification from live state."""

    require_control_step = True

    def _initialize_task(self):
        super()._initialize_task()
        self.gate, self.epoch = "free", 0
        self.last_tick = self.start_tick
        self.object_contact = False
        self.guided_face = None
        self.binding = PassiveBinding(self.env)
        self.binding.body_ids = [self.env.object_body_id, self.worktable]
        self.max_forecast_steps = round(1.25 / self.control_dt)
        self.forecast_calls = 0
        self.last_near_tick = -np.inf
        self._soft_s1_ball = False
        self._s2_release_checked = False
        self._s2_ball_release = None
        self._contact_speed_mps = None
        self._outboard_heading = None
        self._apple_follows_deck = False
        self._seat_apple_support = False
        self._soft_orbital_apple_stroke = False
        self._apple_push_progress = None
        self._orbital_apple = (
            self.env.task_state["variant"] == "apple" and "orbit_period_s" in self.env.success_criteria
        )
        self._orbital_can = (
            self.env.task_state["variant"] == "tomato_soup_can" and "orbit_period_s" in self.env.success_criteria
        )
        if self._orbital_apple:
            model = self.env.sim.model._model
            self._arm_origin_body = int(model.site_bodyid[model.site("robot0_right_center").id])
        self._bind_physics()
        if self.binding.contact(self.env.sim.data._data):
            self._influence(self.start_tick)

    def _bind_physics(self):
        robot, dynamic = self.binding.robot_geoms, self.binding.dynamic_geoms
        influence = np.outer(robot, dynamic)
        influence |= influence.T
        gripper, target = np.zeros_like(robot), np.zeros_like(robot)
        gripper[list(self.env.robot_geom_ids)] = True
        target[list(self.env.object_geom_ids)] = True
        stroke = np.outer(gripper, target)
        # Distinguish scene influence from a gripper contact that confirms the stroke.
        self._native_contact_kinds = influence.astype(np.uint8)
        self._native_contact_kinds[influence & (stroke | stroke.T)] = 2
        self._observe_physics(self._observe_native_contact)
        self.last_object_tick = -np.inf

    def _observe_native_contact(self, time_s, policy_step=False):
        env = self.env
        data = env.sim.data._data
        self.last_tick = env._physics_step_index
        if data.ncon:
            a, b = data.contact.geom.T
            kinds = self._native_contact_kinds[a, b]
            distances = data.contact.dist
            if kinds[~(distances > 0.002)].any():
                self.last_near_tick = self.last_tick
                touching = kinds[distances <= CONTACT_TOLERANCE_M]
                if touching.any():
                    self._influence(self.last_tick)
                    if (touching == 2).any():
                        self.last_object_tick = self.last_tick
        self.object_contact = self.last_tick - self.last_object_tick < env._control_steps

    def _contact(self):
        return self.object_contact or super()._contact()

    def _check_clock(self):
        if self.env._physics_step_index < self.last_tick:
            self.reset()

    def _prepare_action(self, observation, *, time_s):
        self._check_clock()
        super()._prepare_action(observation, time_s=time_s)

    def _influence(self, tick):
        if self.gate == "free":
            self.gate = "controlled"
            self._clear_contact_plan()
            self.command_target = self.motion.hold_target = None
            self.orientation = self._eef_rotation()
            self._log("influence", tick=tick, epoch=self.epoch)

    def forecast(self, *, steps=None):
        self._require_open()
        self._check_clock()
        if self.env._physics_step_index % self.env._control_steps:
            raise RuntimeError("edge forecast requires a synchronized control boundary")
        if self.gate != "free" or self.binding.contact(self.env.sim.data._data):
            raise RuntimeError("edge forecast requires physical separation")
        steps = self.max_forecast_steps if steps is None else steps
        if not isinstance(steps, int) or not 1 <= steps <= self.max_forecast_steps:
            raise ValueError(f"edge forecast requires 1 to {self.max_forecast_steps} control steps")
        future = self._passive_forecast(steps)
        self.forecast_calls += 1
        self._log(
            "forecast",
            epoch=self.epoch,
            start=future.times[0],
            end=future.times[-1],
            reason=future.stop_reason,
            source=future.source_hash,
        )
        return future

    def _passive_forecast(self, steps):
        return certified_cpu_forecast(self.env, self.binding, steps, self.epoch)

    def _prepare_s1_ball(self, direction):
        future = self.forecast()
        local = np.einsum("nji,nj->ni", future.rotations[:, 1], future.positions[:, 0] - future.positions[:, 1])[:, :2]
        edge_distance = np.abs(direction) @ self.env.arena.table_half_size[:2]
        drift = (local[0] - local[-1]) @ direction
        clearance = edge_distance + local[-1] @ direction - edge.variant_spec("tennis_ball")["size"][0]
        if drift < edge.CONTACT_TOLERANCE_M:
            return
        self._soft_s1_ball = 0 <= clearance <= edge.CONTACT_TOLERANCE_M
        if direction[1] and edge.APPROACH_STANDOFF_M < clearance < edge.APPROACH_STANDOFF_M + edge.CONTACT_STANDOFF_M:
            yield from self._approach_outboard(direction, local[-1], edge_distance, limit=edge.TRANSIT_COMMAND_LIMIT_M)

    def _prepare_round_object(self, direction):
        variant = self.env.task_state["variant"]
        future = self.forecast()
        rotations = future.rotations[:, 1]
        local = np.einsum("nji,nj->ni", rotations, future.positions[:, 0] - future.positions[:, 1])
        relative = np.swapaxes(rotations, 1, 2) @ future.rotations[:, 0]
        outward = relative.transpose(0, 2, 1) @ np.r_[-direction, 0.0]
        radius = np.array([edge.object_support(variant, axis) for axis in outward])
        edge_distance = np.abs(direction) @ self.env.arena.table_half_size[:2]
        clearance = edge_distance + local[:, :2] @ direction - radius
        closest = int(np.argmin(clearance))
        orbital = "orbit_period_s" in self.env.success_criteria
        if (
            orbital
            and variant == "apple"
            and direction[0] > 0
            and 0 <= clearance[closest] <= edge.APPROACH_STANDOFF_M
            and clearance[-1] > 3 * edge.APPROACH_STANDOFF_M
            and abs(local[-1, 1] - edge.safe_center_xy_m(self.env.task_state)[1]) > SAFE_HALF_XY_M[1]
        ):
            # Use the diagonal return when the forecast brings the apple back within reach.
            self._log("outboard_diagonal_intercept", time_s=float(future.times[-1]))
            return
        if variant == "apple" and direction[1]:
            self._apple_follows_deck = orbital and clearance[closest] < -0.5 * radius[closest]
            scenario = getattr(self.env.deck_driver.trajectory, "mode_params", {}).get("scenario")
            drift = local[-1, :2] - local[0, :2]
            corner = (
                scenario == "S1"
                and local[-1, 0] < -0.17
                and clearance[closest] < OUTBOARD_MARGIN_M
                and drift[0] > CONTACT_TOLERANCE_M
                and drift @ direction < -CONTACT_TOLERANCE_M
            )
            overhang = scenario == "S2" and direction[1] < 0 and clearance[closest] < -3 * CONTACT_TOLERANCE_M
            left_clearance = (
                orbital
                and direction[1] > 0
                and 0 < clearance[closest] < 2.5 * edge.APPROACH_STANDOFF_M
                and clearance[-1] > edge.APPROACH_STANDOFF_M
            )
            # Use the high approach and a gentler stroke when the apple is still drifting outward.
            self._soft_orbital_apple_stroke = (
                left_clearance and clearance[-1] - clearance[closest] <= CONTACT_TOLERANCE_M
            )
            self._seat_apple_support = (
                orbital
                and direction[1] > 0
                and clearance[closest] >= 2.5 * edge.APPROACH_STANDOFF_M
                and self.env.success_criteria["orbit_period_s"] < 0.65
            )
            if orbital and clearance[closest] >= 2 * edge.APPROACH_STANDOFF_M:
                self._contact_speed_mps = APPLE_CONTACT_SPEED_MPS
                self._log("rear_approach_has_clearance", clearance_m=float(clearance[closest]))
                return
            if corner or overhang or (left_clearance and not self._soft_orbital_apple_stroke):
                self._contact_speed_mps = APPLE_CONTACT_SPEED_MPS
                self._log("outboard_direct", time_s=float(future.times[-1]))
                yield from self._approach_outboard(
                    direction, local[-1, :2], edge_distance, limit=edge.TRANSIT_COMMAND_LIMIT_M, hover_first=False
                )
                return
        if clearance[closest] > edge.APPROACH_STANDOFF_M and not (variant == "apple" and orbital and direction[1]):
            if variant != "tomato_soup_can":
                return
            scenario = getattr(self.env.deck_driver.trajectory, "mode_params", {}).get("scenario")
            corner_room = not orbital or clearance[closest] > edge.APPROACH_STANDOFF_M + 3 * CONTACT_TOLERANCE_M
            corner = direction[1] and local[closest, 0] < -0.12 and clearance[closest] < 0.05 and corner_room
            near = direction[0] > 0 and clearance[closest] < 2.5 * edge.APPROACH_STANDOFF_M
            if not (corner or near and scenario in ("S1", "S4")):
                return
        if variant == "tomato_soup_can" and orbital and direction[0] > 0:
            axis = self._cylinder_axis()
            toward_goal = edge.safe_center_xy_m(self.env.task_state) - local[closest, :2]
            if (
                axis is not None
                and abs(axis[1]) > 0.35
                and abs(axis @ toward_goal) > 0.94 * np.linalg.norm(toward_goal)
            ):
                # Use the cap when it points inboard instead of rolling the flank towards a side edge.
                self._log("outboard_axial_plan", time_s=float(future.times[closest]))
                return
        self._contact_speed_mps = APPLE_CONTACT_SPEED_MPS
        self._log("outboard", clearance_m=float(clearance[closest]), time_s=float(future.times[closest]))
        yield from self._approach_outboard(
            direction, local[closest, :2], edge_distance, limit=edge.TRANSIT_COMMAND_LIMIT_M
        )

    def _approach_outboard(self, direction, position, edge_distance, *, limit, hover_first=True):
        # Lower the hand outside the rim before reaching toward the rolling object.
        self._heading = direction
        self._aim()
        self._attempt = 1
        tangent = position - (position @ direction) * direction
        outside = tangent - direction * (edge_distance + OUTBOARD_MARGIN_M)
        height = self._height()
        speed = OUTBOARD_TRANSIT_SPEED_MPS if hover_first else 0.30
        self.phase = "approach_outboard"
        if hover_first:
            hover = self._world([*outside, OUTBOARD_HOVER_M])
            for action in self._transit(hover, timeout=34, speed=speed, limit=limit):
                if self.gate != "free":
                    return
                top, table = self._table()
                local_hand = table.T @ (self._eef() - top)
                if -local_hand[:2] @ direction > edge_distance + edge.APPROACH_STANDOFF_M:
                    break
                yield action
            else:
                return
        lower = self._transit(
            self._world([*outside, height]),
            timeout=52,
            speed=speed,
            limit=limit,
            tolerance=0.020 if hover_first else edge.TRANSIT_TOLERANCE_M,
        )
        while self.gate == "free":
            try:
                action = next(lower)
            except StopIteration as result:
                if not result.value:
                    return
                break
            yield action
        self.phase = "descend"
        if not (yield from self._descend(direction, height)):
            return
        self.phase = "push"
        if not hover_first and self._orbital_apple:
            self._outboard_heading = direction
        try:
            yield from self._push(direction, height, self._center_of_mass(), False)
        finally:
            self._outboard_heading = None
        yield from self._release()
        if self._conditions()["inside_safe_zone"]:
            yield from self._wait_for_hold()

    def _run(self):
        state = self.env.task_state
        normal = EDGE_INWARD_NORMALS.get(state.get("edge"))
        if self.gate == "free" and normal is not None:
            direction = np.asarray(normal, dtype=float)
            scenario = getattr(self.env.deck_driver.trajectory, "mode_params", {}).get("scenario")
            if state["variant"] in ("apple", "tomato_soup_can"):
                yield from self._prepare_round_object(direction)
            elif state["variant"] == "tennis_ball" and scenario == "S1":
                yield from self._prepare_s1_ball(direction)
        yield from super()._run()

    def _plan(self):
        variant = self.env.task_state["variant"]
        if variant == "tennis_ball":
            return super()._plan()
        # Near the reach limit the direct rear face can be inaccessible after release.
        forward = self._stroke_heading()
        side = np.array([-forward[1], forward[0]])
        angles = np.radians([30, -30, 60, -60])
        candidates = np.outer(np.cos(angles), forward) + np.outer(np.sin(angles), side)
        position = self._object()[:2]
        relative = self._table()[1].T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
        extent = edge.object_extents(self.env.task_state["variant"], relative)[:2]
        room = np.maximum(self.env.arena.table_half_size[:2] - extent, np.abs(position))
        ends = position + edge.PLANNED_STROKE_LENGTH_M * candidates
        return super()._plan(fallback_headings=candidates[np.all(np.abs(ends) <= room, axis=1)])

    def _stroke_heading(self):
        if self._outboard_heading is not None and self._conditions()["edge_clearance_m"] < 0.08:
            return self._outboard_heading
        return super()._stroke_heading()

    def _push(self, direction, height, start, corrective):
        variant = self.env.task_state["variant"]
        self._can_outside_steps = None
        self._apple_push_progress = None
        if variant == "apple" and not corrective and self.env.success_criteria.get("hold_rule") == IN_ZONE_HOLD_RULE:
            self._apple_push_progress = (0, np.inf)
        direction = yield from super()._push(direction, height, start, corrective)
        if self.gate == "controlled" and variant == "apple" and "orbit_period_s" in self.env.success_criteria:
            conditions = self._conditions()
            if conditions["edge_clearance_m"] > edge.RESEAT_TABLE_MARGIN_M and not conditions["slow"]:
                yield from self._guide_rolling_apple()
        return direction

    def _push_complete(self, error, tolerance):
        if super()._push_complete(error, tolerance):
            return True
        if self._orbital_can:
            if self._conditions()["inside_safe_zone"]:
                self._can_outside_steps = 0
            elif self._can_outside_steps is not None:
                self._can_outside_steps += 1
                if self._can_outside_steps >= 4:
                    self._log("can_stroke_left_zone")
                    return True
        elif self._apple_push_progress is not None:
            best_step, best_distance = self._apple_push_progress
            distance = np.linalg.norm(error)
            if distance < best_distance - edge.MIN_STROKE_PROGRESS_M:
                self._apple_push_progress = self.steps, distance
            elif self.steps - best_step >= edge.PUSH_STALL_STEPS and not self._conditions()["inside_safe_zone"]:
                hold_steps = int(np.ceil(self.env.success_criteria["hold_duration_s"] / self.control_dt))
                if self.env.horizon - self.steps > edge.APPROACH_TIMEOUT_STEPS + hold_steps:
                    # Rocking counts as instantaneous motion, but a fresh approach needs time to finish.
                    self._log("apple_stroke_stalled", goal_distance_m=distance, best_distance_m=best_distance)
                    return True
        return False

    def _velocity_from_arm_base(self, body):
        model, data = self.env.sim.model._model, self.env.sim.data._data
        base = self._arm_origin_body
        base_twist = body_origin_twist(model, data, base)
        base_velocity = base_twist[3:] + np.cross(base_twist[:3], data.xpos[body] - data.xpos[base])
        return body_origin_twist(model, data, body)[3:] - base_velocity

    def _command(self, target, grip=None, limit=None, rotation_limit=None):
        if self._orbital_apple and self.gate == "controlled" and self.phase == "push":
            _, rotation = self._table()
            velocity = rotation[:, :2].T @ self._velocity_from_arm_base(self.env.object_body_id)
            target = target + rotation[:, :2] @ np.clip(0.085 * velocity, -0.018, 0.018)
            limit = 0.028
        return super()._command(target, grip, limit, rotation_limit)

    def _lead(self, error, speed):
        lead = super()._lead(error, speed)
        state = self.env.task_state
        variant = state["variant"]
        if variant == "apple":
            target_speed = np.clip(np.linalg.norm(error), *APPLE_PUSH_SPEED_MPS)
            if self._soft_orbital_apple_stroke:
                target_speed = edge.PUSH_TARGET_SPEED_MPS
            return float(np.clip(lead + APPLE_PUSH_SPEED_GAIN_S * (target_speed - speed), -0.005, 0.020))
        if variant == "tomato_soup_can":
            target_speed = np.clip(np.linalg.norm(error), 0.045, 0.11)
            return float(np.clip(lead + 0.10 * (target_speed - speed), -0.004, 0.012))
        soft_stroke = self._soft_s1_ball
        s2_stroke = state.get("edge") == "left"
        if s2_stroke and getattr(self.env.deck_driver.trajectory, "mode_params", {}).get("scenario") == "S2":
            soft_stroke = True
        if soft_stroke and np.linalg.norm(error) < BALL_BRAKE_DISTANCE_M:
            braking = BALL_BRAKE_GAIN_S * max(0.0, speed - BALL_BRAKE_SPEED_MPS)
            return max(BALL_BRAKE_MIN_LEAD_M, min(lead, BALL_BRAKE_MAX_LEAD_M) - braking)
        return lead

    def _guide_rolling_apple(self):
        """Use fully open fingers as side stops and roll the broad face onto the moving table."""
        data = self.env.sim.data._data
        body = self.env.object_body_id
        goal = edge.safe_center_xy_m(self.env.task_state)
        normal = APPLE_REST_NORMALS[np.argmax(APPLE_REST_NORMALS @ self._support_normal())]
        seat_angle = np.radians(13)
        previous = self._center_of_mass()[:2]
        drift = np.zeros(2)
        low = False
        tried_capture = False
        self.phase = "guide"
        for _ in range(round(4.0 / self.control_dt)):
            center = self._center_of_mass()
            top, table = self._table()
            wrist = table.T @ (self._eef() - top)
            delta = goal - center[:2]
            drift += 0.25 * ((center[:2] - previous) / self.control_dt - drift)
            previous = center[:2]
            relative = table.T @ data.xmat[body].reshape(3, 3)
            face = relative @ normal
            conditions = self._conditions()
            seated = face[2] > np.cos(seat_angle)
            if conditions["inside_safe_zone"] and conditions["supported"] and seated and conditions["slow"]:
                break
            if np.linalg.norm(delta) < 0.065:
                # Rolling towards the horizontal projection of the outward normal seats this face.
                if seated and conditions["supported"] and np.linalg.norm(drift) < edge.PUSH_TARGET_SPEED_MPS:
                    break
                if not seated and np.linalg.norm(face[:2]) > min(0.08, np.sin(seat_angle)):
                    delta = -face[:2] * center[2]
            # The leading pad brakes a mesh that would coast past the desired position.
            delta -= 0.35 * drift
            distance = np.linalg.norm(delta)
            if distance < edge.GEOMETRY_EPS:
                break
            axis = table[:, :2] @ (delta / distance)
            if axis @ self._eef_rotation()[:, 0] < 0:
                axis = -axis
            down = -table[:, 2]
            self.orientation = np.column_stack((axis, np.cross(down, axis), down))
            offset = np.linalg.norm(wrist[:2] - center[:2])
            if low:
                low = offset < 0.060
            else:
                low = offset < 0.020 and self.state.opening() > 0.074 and axis @ self._eef_rotation()[:, 0] > 0.90
            if not tried_capture and conditions["edge_clearance_m"] > 0.07 and np.linalg.norm(goal - center[:2]) < 0.13:
                tried_capture = True
                if (yield from self._damp_apple_on_table(goal)):
                    self.guided_face = APPLE_REST_NORMALS[np.argmax(APPLE_REST_NORMALS @ self._support_normal())]
                    return
                self.phase = "guide"
            velocity = self._velocity_from_arm_base(body)
            xy = center[:2] + np.clip(0.09 * (table.T @ velocity)[:2], -0.015, 0.015)
            if low:
                travel = 0.6 * distance
                # Take up the gap between the trailing pad and the apple for a small final roll.
                trailing = relative.T @ np.r_[-delta / distance, 0]
                radius = edge.object_support("apple", trailing)
                travel += max(0.0, 0.5 * self.state.opening() - radius)
                xy += delta / distance * min(travel, 0.018)
            z = center[2] + (0.001 if low else 0.055)
            yield self._command(self._world([*xy, z]), OPEN, limit=np.array([0.040, 0.040, 0.026]), rotation_limit=0.5)
        self._log(
            "guide_end",
            face_alignment=float(face[2]),
            distance_m=np.linalg.norm(goal - center[:2]),
            drift_m_s=drift.tolist(),
            speed_m_s=conditions["speed_m_s"],
            spin_rad_s=conditions["spin_rad_s"],
        )
        self.guided_face = normal

    def _damp_apple_on_table(self, goal):
        """Brake between the pads while holding the apple at tabletop height."""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        body = self.env.object_body_id
        fingers = finger_geom_groups(model)
        target = self.env.object_geom_ids
        face = None
        if self._seat_apple_support:
            alignments = APPLE_REST_NORMALS @ self._support_normal()
            # Use the wider stem-up support when the wrist can roll towards it without inverting the apple.
            face = APPLE_REST_NORMALS[1 if alignments[1] >= 0.35 else np.argmax(alignments)]
        self.phase = "apple_straddle"
        for _ in range(round(1.0 / self.control_dt)):
            top, rotation = self._table()
            center = self._center_of_mass()
            wrist = rotation.T @ (self._eef() - top)
            velocity = rotation[:, :2].T @ self._velocity_from_arm_base(body)
            xy = center[:2] + np.clip(0.065 * velocity, -0.012, 0.012)
            planar_error = np.linalg.norm(wrist[:2] - center[:2])
            oriented = True
            if face is not None:
                projected = (rotation.T @ data.xmat[body].reshape(3, 3) @ face)[:2]
                if np.linalg.norm(projected) > 0.25:
                    axis = rotation[:, :2] @ (projected / np.linalg.norm(projected))
                    if axis @ self._eef_rotation()[:, 0] < 0:
                        axis = -axis
                    down = -rotation[:, 2]
                    self.orientation = np.column_stack((axis, np.cross(down, axis), down))
                oriented = self._eef_rotation()[:, 0] @ self.orientation[:, 0] > 0.92
            if oriented and planar_error < 0.017 and self.state.opening() > 0.071 and abs(wrist[2] - center[2]) < 0.013:
                break
            approach_height = 0.040 if not oriented or planar_error > 0.028 or self.state.opening() < 0.071 else 0.003
            yield self._command(self._world([*xy, center[2] + approach_height]), OPEN, limit=[0.036, 0.036, 0.020])
        else:
            return False

        self.phase = "apple_damping"
        for _ in range(round(0.5 / self.control_dt)):
            touching = set()
            for contact in data.contact[: data.ncon]:
                if contact.dist <= CONTACT_TOLERANCE_M:
                    a, b = contact.geom
                    if a in target:
                        touching.add(b)
                    if b in target:
                        touching.add(a)
            if all(group & touching for group in fingers) and self.state.opening() > 0.04:
                break
            _, rotation = self._table()
            velocity = rotation[:, :2].T @ self._velocity_from_arm_base(body)
            center = self._center_of_mass()
            xy = center[:2] + np.clip(0.075 * velocity, -0.012, 0.012)
            yield self._command(self._world([*xy, center[2] + 0.001]), CLOSE, limit=0.035)
        else:
            return False

        self._log("apple_damping_contact", time_s=self.state.time_s)
        center = self._center_of_mass()
        top, rotation = self._table()
        hand = rotation.T @ (self._eef() - top)
        offset = hand[:2] - center[:2]
        local_anchor = np.r_[goal + offset, hand[2]]
        anchor = self._world(local_anchor)
        deck = self.worktable

        def release_target():
            if not self._apple_follows_deck:
                return anchor
            # Match the deck through opening for apples recovered from a large predicted overhang.
            lead = np.clip(0.075 * self._velocity_from_arm_base(deck)[:2], -0.014, 0.014)
            return self._world(local_anchor) + np.r_[lead, 0.0]

        period = self.env.success_criteria["orbit_period_s"]
        periods = 3.5 if face is not None else 2.5
        settled = 0
        for _ in range(round(periods * period / self.control_dt)):
            conditions = self._conditions()
            if self.state.opening() < 0.040 or conditions["edge_clearance_m"] < 0.04:
                return False
            _, rotation = self._table()
            object_rotation = data.xmat[body].reshape(3, 3)
            relative = rotation.T @ object_rotation
            gap = self._object()[2] - edge.object_support("apple", -relative[2])
            seated = True
            if face is not None:
                anchor[2] = self._eef()[2] - np.clip(gap - 0.0001, -0.002, 0.004)
                face_world = object_rotation @ face
                alignment = face_world @ rotation[:, 2]
                seated = alignment >= np.cos(np.radians(18))
                if alignment < np.cos(np.radians(12)):
                    correction = np.cross(face_world, rotation[:, 2])
                    self.orientation = Rotation.from_rotvec(0.22 * correction).as_matrix() @ self._eef_rotation()
            elif gap > 0.002:
                drop = min(gap, 0.004)
                anchor[2] -= drop
                local_anchor[2] -= drop
            twist = body_origin_twist(model, data, body)
            velocity = twist[3:]
            if self._apple_follows_deck:
                velocity = velocity - body_origin_twist(model, data, deck)[3:]
            quiet = seated and np.linalg.norm(velocity) < 0.045 and np.linalg.norm(twist[:3]) < 1.4
            settled = settled + 1 if quiet and conditions["inside_safe_zone"] else 0
            if settled * self.control_dt >= 0.3 and gap < 0.0005:
                break
            yield self._command(
                release_target(), CLOSE, limit=[0.032, 0.032, 0.006], rotation_limit=0.25 if face is not None else None
            )
        for _ in range(round(0.35 / self.control_dt)):
            if self.state.opening() > 0.074:
                break
            yield self._command(release_target(), OPEN, limit=[0.030, 0.030, 0.006])
        self.phase = "guide"
        self._log("apple_damping_end", time_s=self.state.time_s, settled_steps=settled)
        return True

    def _release(self):
        if self.phase == "push" and self.env.task_state["variant"] == "tennis_ball":
            scenario = getattr(self.env.deck_driver.trajectory, "mode_params", {}).get("scenario")
            remaining = (self.env.horizon - self.steps) * self.control_dt
            hold = self.env.success_criteria["hold_duration_s"]
            if (
                scenario == "S1"
                and remaining <= hold + BALL_RETREAT_STEPS * self.control_dt
                and self._conditions()["inside_safe_zone"]
            ):
                # Move upward and away from the settled ball to start the hold before the deadline.
                _, table = self._table()
                target = self._eef() - 0.055 * (table[:, :2] @ self._heading)
                target[2] = max(target[2], self._world(self._object())[2] + edge.RELEASE_CLEAR_DISTANCE_M + 0.025)
                self.phase = "withdraw"
                for _ in range(BALL_RETREAT_STEPS):
                    if self._conditions()["released"]:
                        break
                    yield self._command(target, CLOSE, limit=0.045)
        if self.phase == "guide":
            # Keep the jaws open until the fingertips have cleared the mesh.
            self.phase = "withdraw"
            for _ in range(edge.RELEASE_TIMEOUT_STEPS):
                if self._conditions()["released"]:
                    break
                center = self._center_of_mass()
                target = self._world([*center[:2], center[2] + edge.RELEASE_CLEAR_DISTANCE_M])
                yield self._command(target, OPEN, limit=0.045)
        released = yield from super()._release()
        if released:
            self.motion.grip = CLOSE
        if released and self.gate == "controlled":
            if self.env._physics_step_index - self.last_near_tick <= 2 * self.env._control_steps:
                return released
            self.epoch += 1
            self.gate = "free"
            self._clear_contact_plan()
            self._log("separated", epoch=self.epoch, time_s=self.state.time_s)
        return released

    def _s2_ball_speed_correction(self, release_s, velocity):
        speed = np.linalg.norm(velocity)
        direction = self._heading = velocity / speed
        self._tilt_rad = 0.0
        self._aim()
        height = self._height() - 0.0078
        self.phase = "ball_pulse_approach"
        rear = self._rear(direction, height, edge.APPROACH_STANDOFF_M)
        hover = self._world([*rear, height + edge.APPROACH_HEIGHT_OFFSET_M])
        if not (yield from self._transit(hover, timeout=32, tolerance=0.016, speed=0.35)):
            return
        while self.state.time_s < release_s - S2_PAD_DESCENT_LEAD_S and self.gate == "free":
            rear = self._rear(direction, height, edge.APPROACH_STANDOFF_M)
            yield self._command(self._world([*rear, height + edge.APPROACH_HEIGHT_OFFSET_M]), CLOSE, limit=0.030)
        self.phase = "descend"
        if not (yield from self._descend(direction, height)):
            return

        model, data = self.env.sim.model._model, self.env.sim.data._data
        ball, table = self.env.object_body_id, self.worktable
        self.phase = "ball_timed_pulse"
        while self.state.time_s < release_s - S2_PAD_RELEASE_LEAD_S:
            conditions = self._conditions()
            if not conditions["inside_safe_zone"] or conditions["position_m"][2] > 0.039:
                break
            body = body_origin_twist(model, data, ball)
            deck = body_origin_twist(model, data, table)
            relative = body[3:] - deck[3:] - np.cross(deck[:3], data.xpos[ball] - data.xpos[table])
            along = self._table()[1] @ np.r_[direction, 0.0]
            lead = np.clip(0.001 + 0.1 * (speed - relative @ along), -0.004, 0.005)
            rear = self._rear(direction, height, -lead)
            yield self._command(self._world([*rear, height]), CLOSE, limit=edge.DEFAULT_PUSH_COMMAND_LIMIT_M)
        self._log("timed_single_pad_release", time_s=self.state.time_s, target_s=release_s)

    def _withdraw_s2_ball_pad(self):
        top, table = self._table()
        local = table.T @ (self._eef() - top)
        retreat = self._world(local + np.r_[-0.10 * self._heading, 0.075])
        self.phase = "withdraw"
        for _ in range(10):
            if self._conditions()["released"]:
                break
            yield self._command(retreat, OPEN, limit=0.045)
        return (yield from self._release())

    def _s2_release_opportunity(self):
        self._s2_release_checked = True
        program = self.env.deck_driver.trajectory
        if (
            self.env.task_state.get("edge") == "right"
            and not isinstance(self, MJWarpHostSync)
            and np.any(program.line_accel_amplitude)
        ):
            from shakebench.oracles.future.edge_rescue_release import s2_ball_release_opportunity

            earliest = self.state.time_s + S2_PAD_STAGE_LEAD_S[1]
            release = s2_ball_release_opportunity(self.env, earliest, self.env.horizon * self.control_dt)
            if release is not None:
                time_s, velocity = release
                self._log("s2_release_opportunity", target_s=time_s, velocity_m_s=velocity.tolist())
            return release
        return None

    def _wait_for_hold(self):
        face, self.guided_face = self.guided_face, None
        if self.env.success_criteria["hold_rule"] == IN_ZONE_HOLD_RULE:
            return (yield from super()._wait_for_hold())
        if face is not None and self.gate == "free":
            self.phase = "verify"
            parked = self._eef()
            outside = no_progress = 0
            best_hold = 0.0
            period = self.env.success_criteria["orbit_period_s"]
            for _ in range(round(7 * period / self.control_dt)):
                conditions = self._conditions()
                if not conditions["released"]:
                    break
                outside = 0 if conditions["inside_safe_zone"] else outside + 1
                if outside >= edge.COVERAGE_RETRY_STEPS:
                    return False
                no_progress += 1
                hold = conditions["hold_elapsed_s"]
                if hold >= max(edge.MIN_HOLD_PROGRESS_S, best_hold + self.control_dt):
                    best_hold, no_progress = hold, 0
                if no_progress * self.control_dt >= 3 * period:
                    break
                yield self._command(parked, rotation_limit=edge.HOLD_ROTATION_LIMIT)
        if (
            self.env.task_state["variant"] == "tennis_ball"
            and getattr(self.env.deck_driver.trajectory, "mode_params", {}).get("scenario") == "S2"
        ):
            # A released ball can ride out fast excursions while it still covers the goal.
            self.phase = "verify"
            parked = self._eef()
            outside = 0
            timed_release = self.env.task_state.get("edge") == "right" and not isinstance(self, MJWarpHostSync)
            while True:
                self.phase = "verify"
                conditions = self._conditions()
                outside = 0 if conditions["inside_safe_zone"] else outside + 1
                if not conditions["released"] or outside >= edge.COVERAGE_RETRY_STEPS:
                    break
                if timed_release and outside == 0 and self.gate == "free":
                    if not self._s2_release_checked:
                        self._s2_ball_release = self._s2_release_opportunity()
                    if self._s2_ball_release is not None:
                        release_s, velocity = self._s2_ball_release
                        remaining = release_s - self.state.time_s
                        if remaining < S2_PAD_STAGE_LEAD_S[0]:
                            self._s2_ball_release = None
                        elif remaining <= S2_PAD_STAGE_LEAD_S[1] and conditions["hold_elapsed_s"] < 0.2:
                            self._s2_ball_release = None
                            yield from self._s2_ball_speed_correction(release_s, velocity)
                            yield from self._withdraw_s2_ball_pad()
                            parked = self._eef()
                yield self._command(parked, rotation_limit=edge.HOLD_ROTATION_LIMIT)
        return (yield from super()._wait_for_hold())

    def _select_plan(self, future, direction, height, speed_mps=None):
        speed_mps = edge.CONTACT_SPEED_MPS if speed_mps is None else speed_mps
        start, wrist = self._eef(), self._eef_rotation()
        self._aim()
        local_wrist = self._table()[1].T @ self.orientation
        ipos = self.env.sim.model._model.body_ipos[self.env.object_body_id]
        ik = _ArmKinematics(self.env)
        lag = self.controller.kd / self.controller.kp
        rejected = {"distance": 0, "action": 0, "ik": 0}
        for i in range(1, len(future.times)):
            obj, table = future.positions[i]
            obj_rot, table_rot = future.rotations[i]
            top = table + table_rot[:, 2] * self.env.arena.table_half_size[2]
            origin = table_rot.T @ (obj - top)
            relative = table_rot.T @ obj_rot
            center = origin + relative @ ipos
            offset = self._surface_offset(direction, height, origin, center, relative)
            rear = center[:2] - direction * (offset - edge.PUSH_MIN_LEAD_M)
            touch = top + table_rot @ np.r_[rear, height]
            duration = future.times[i] - future.times[0]
            if 1.875 * np.linalg.norm(touch - start) > speed_mps * duration:
                rejected["distance"] += 1
                continue
            frame = table_rot @ local_wrist
            segment = Segment(future.times[0], duration, start, touch, wrist, frame)
            times = future.times[: i + 1]
            poses = [segment.sample(t)[:2] for t in times]
            plan = ContactPlan(times, *zip(*poses), None, future.source_hash)
            if (
                np.max(np.abs(plan.twists[:, :3] * lag[:3]))
                > min(edge.CONTACT_COMMAND_LIMIT_M, *self.state.action_scale[:3])
                or np.max(np.abs(plan.twists[:, 3:] * lag[3:] / self.state.action_scale[3:]))
                > edge.CONTACT_ROTATION_LIMIT
            ):
                rejected["action"] += 1
                continue
            stroke = touch + table_rot[:, :2] @ direction * edge.PLANNED_STROKE_LENGTH_M
            if np.isfinite(ik.path_margin([poses[-1], (stroke, frame)], minimum_margin=IK_MARGIN_MIN_RAD)):
                self._log("commit", epoch=self.epoch, contact_s=plan.contact_time_s, target=touch)
                return plan
            rejected["ik"] += 1
        self._log("no_plan", epoch=self.epoch, rejected=rejected)
        return None

    def _descend(self, direction, height):
        speed = getattr(self, "_contact_speed_mps", None) or edge.CONTACT_SPEED_MPS
        for attempt in range(3):
            if self.gate != "free":
                break
            # Reserve two samples beyond the nominal minimum-jerk arrival. A retry
            # a few millimetres from the face needs only a short native replay.
            rear = self._rear(direction, height, -edge.PUSH_MIN_LEAD_M)
            distance = np.linalg.norm(self._world([*rear, height]) - self._eef())
            travel_steps = int(np.ceil(1.875 * distance / (speed * self.control_dt)))
            future = self._contact_prediction = self.forecast(steps=min(travel_steps + 2, self.max_forecast_steps))
            plan = self.contact_plan = self._select_plan(future, direction, height, speed)
            if plan is not None:
                for i, clock in enumerate(plan.times[:-1]):
                    if self.gate != "free":
                        break
                    data, ids = self.env.sim.data._data, self.binding.body_ids
                    error, turn = pose_replay_error(
                        future.positions[i], future.rotations[i], data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3)
                    )
                    if (
                        abs(clock - self.state.time_s) > 1e-5
                        or error > REPLAY_POSITION_TOLERANCE_M
                        or turn > REPLAY_ROTATION_TOLERANCE_RAD
                    ):
                        self._log("divergence", time_s=self.state.time_s, position_m=error, angle_rad=turn)
                        break
                    point, frame, twist, _ = plan.sample(clock + self.control_dt / 2)
                    lead = self.controller.kd / self.controller.kp
                    self.orientation = Rotation.from_rotvec(lead[3:] * twist[3:]).as_matrix() @ frame
                    yield self._command(
                        point + lead[:3] * twist[:3],
                        limit=edge.CONTACT_COMMAND_LIMIT_M,
                        rotation_limit=edge.CONTACT_ROTATION_LIMIT,
                    )
            self._clear_contact_plan()
            if self.gate != "free":
                break
            if plan is None and len(future.times) == 1 and future.stop_reason == "robot_influence":
                # The passive hold touched during the next interval, before it could publish another sample.
                self.orientation = self._eef_rotation()
                self._log("await_contact", epoch=self.epoch)
                yield self._command(self._eef())
            elif attempt == 0:
                # A short prefix or a live mismatch can make the hover-to-face
                # trajectory unusable. Shorten the approach on measured geometry.
                restage = super()._descend(direction, height, standoff=edge.CONTACT_TOLERANCE_M, speed_mps=speed)
                while self.gate == "free":
                    action = next(restage, None)
                    if action is None:
                        break
                    yield action
            elif plan is None and attempt == 1:
                yield self._command(self._eef())
        if self.gate == "free":
            return False
        # Touching the table also invalidates the forecast. Confirm the object separately.
        self._aim()
        for _ in range(edge.CONTACT_TIMEOUT_STEPS):
            if self._contact():
                self._log("stroke_contact", time_s=self.state.time_s, epoch=self.epoch)
                return True
            target = self._world([*self._rear(direction, height, -edge.PUSH_MIN_LEAD_M), height])
            yield self._command(target, limit=edge.DEFAULT_PUSH_COMMAND_LIMIT_M)
        return False


class MJWarpEdgeRescueFutureOracle(MJWarpHostSync, EdgeRescueFutureOracle):
    """Use device replay and the native substep contact history on CUDA."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.forecaster = MJWarpForecaster(self.batch, self.binding, horizon_s=1.25)
        self.forecaster.permission = lambda: self.gate == "free"
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            self._observe_interval()

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)

    def _observe_interval(self):
        self.last_tick = self.env._physics_step_index
        self.last_near_tick = int(self.batch.last_near_tick.numpy()[0])
        history = self.batch.contact_history
        self.object_contact = bool(np.any(history & 4))
        touched = np.flatnonzero(history & 2)
        if len(touched):
            tick = self.last_tick - self.batch.steps + int(touched[0])
            self._influence(tick)

    def _close_task(self):
        if getattr(self, "forecaster", None) is not None:
            self.forecaster.permission = lambda: False
            self.forecaster = None
        super()._close_task()

    def _passive_forecast(self, steps):
        if self.env._physics_step_index != int(self.batch.tick.numpy()[0]):
            raise RuntimeError("edge forecast requires a synchronized control boundary")
        maximum = self.forecaster.max_steps
        self.forecaster.max_steps = steps
        try:
            return self.forecaster.forecast(epoch=self.epoch)
        finally:
            self.forecaster.max_steps = maximum
