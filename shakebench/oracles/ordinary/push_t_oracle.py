"""Privileged, closed-loop planar pushing oracle for the static Push-T task."""

import numpy as np
from robosuite.utils.control_utils import orientation_error

from shakebench.environments.push_t import PRE_STANDOFF_M, REACH_RADIUS_M
from shakebench.models.objects.push_t import CONTOUR_SAMPLE_SPACING_M, DECAL_RECTANGLES, OUTLINE
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.grasp import FOOTPRINT_HALF_ACROSS_M, FOOTPRINT_HALF_ALONG_M, PUSHER_HALF_WIDTH
from shakebench.oracles.ordinary.motion import OSC_LAG_S

# The two non-overlapping collision boxes have uniform density.
PRESSURE_CENTER = np.array([0.0, (0.0045 * 0.06 - 0.0036 * 0.015) / 0.0081])
# Pusher-object friction 0.5 -> 26.6 deg cone; stop predicting a push once the face has turned 20 deg.
FRICTION_CONE_RAD = np.radians(20.0)
FAR_LENGTHS = (0.02, 0.04, 0.06, 0.09, 0.12)
NEAR_LENGTHS = (0.002, 0.004, 0.008)
# Top-down reach at push height, measured as horizontal distance from the robot base: 0.766 m already
# stalls 4 mm above the push height, 0.78 m tracks with ~2 mm error at 25 mm.
# Push directions within the 26.6 deg friction cone: the T follows a sticking pusher off the face normal.
SKEWS_RAD = (np.radians(-15.0), 0.0, np.radians(15.0))
# Rotate first when far off in yaw: greedy vertex error prefers translation and can strand the T where the
# faces needed to turn it are out of reach.
ROTATE_FIRST_RAD = np.radians(30.0)
ROTATE_FIRST_PULL = 0.3
# Translation pushes may not re-open the yaw error past this (otherwise the modes ping-pong).
TRANSLATE_MAX_YAW_RAD = np.radians(25.0)
# Predicted T outline must stay this far inside the tabletop edges.
TABLE_HALF_XY_M = np.array([0.325, 0.30])
TABLE_MARGIN_M = 0.010
# Motion budget (control steps are 50 ms; delta-mode OSC moves ~6.1 x the commanded delta per second).
TRANSIT_SITE_Z_M = 0.045  # fingertip ~36 mm; a 0.22 m/s transit sags up to ~8 mm (38 mm swept the T on state 6)
PUSH_SITE_Z_M = 0.016  # fingertip ~7 mm above the table
TRANSIT_SPEED_MPS = 0.22
DESCEND_SPEED_MPS = 0.12
# Descend as close as the finger footprint allows: first standoff (pusher centre to contact) whose footprint
# clears the T outline by FOOTPRINT_CLEARANCE_M; 20 mm lands on the crossbar next to the stem otherwise.
DESCEND_STANDOFFS_M = (0.020, 0.026, 0.032)
FOOTPRINT_CLEARANCE_M = 0.003
# Push lead by live error: ~6 mm/s in contact at 1.5 mm (1 mm lost to 0.3 N friction at ~0.6 N/mm).
FAR_LEAD_M, MID_LEAD_M, NEAR_LEAD_M = 0.0035, 0.0020, 0.0015
MID_ERROR_M, NEAR_ERROR_M = 0.020, 0.010
# Re-contact path: back-off, rise, transit and descent are followed as one path by a pursuit point placed
# speed * OSC_LAG_S ahead of the end effector; the pursuit point slows toward each corner so corner cuts stay small.
CORNER_SPEED_MPS = 0.05
PATH_ACCEL_MPS2 = 1.0
ORIENT_GATE_RAD = 0.10  # do not start the descent segment until the tool is this close to its push orientation
APPROACH_FAST_STEP_M, APPROACH_SLOW_ZONE_M = 0.001, 0.003
# Low-torque far-field pushes (predicted |yaw rate| below this) run at a longer lead (~20 mm/s).
FAST_LEAD_M = 0.004
FAST_MAX_YAW_RATE = 2.0  # rad per metre of object translation
# Stop a push once the whole T sits inside the decal with this much of its 8 mm margin to spare.
INSIDE_SPARE_M = 0.002
# The T has been engaged once it has moved this far along the push in the table frame.
ENGAGE_MOTION_M = 0.0015
# Stop decisions use an exponentially smoothed error so table-excitation jitter does not end a push early.
SCORE_SMOOTHING = 0.5


# Oracle parameters (SI units unless the name specifies otherwise).
PATH_TOLERANCE_M = 0.003
PATH_TIMEOUT_STEPS = 260
PATH_MIN_COMMAND_M = 0.008
PATH_ROTATION_LIMIT = 0.5
PATH_STALL_DISTANCE_M = 2e-5
PATH_STALL_STEPS = 25
PRESSURE_RADIUS_M = 0.055
ROLLOUT_STEP_M = 0.004
RECOVER_SPEED_MPS = 0.08
RECOVER_TIMEOUT_STEPS = 40
MAX_EXCLUDED_CONTACTS = 6
FOOTPRINT_EDGE_SAMPLES = 8
NEAR_LOOKAHEAD_M = 0.008
NEAR_PLAN_ERROR_M = 0.012
FAR_LOOKAHEAD_M = 0.020
CONTACT_END_MARGIN_M = 0.012
CONTACT_SAMPLE_SPACING_M = 0.012
NEAR_PREDICT_DISTANCE_M = 0.008
PREDICT_DISTANCE_GAIN = 1.7
PREDICT_MIN_DISTANCE_M = 0.02
PREDICT_MAX_DISTANCE_M = 0.12
STANDOFF_BACKOFF_M = 0.040
EXCLUDED_CONTACT_RADIUS_M = 0.01
CONTACT_MIN_X_M = 0.33
CONTACT_MAX_X_M = 0.11
CONTACT_MAX_ABS_Y_M = 0.26
STANDOFF_MIN_X_M = 0.35
STANDOFF_MAX_X_M = 0.14
STANDOFF_MAX_ABS_Y_M = 0.29
NEAR_PUSH_DISTANCE_GAIN = 2
FAR_PUSH_MAX_DISTANCE_M = 0.12
FAR_PUSH_DISTANCE_GAIN = 1.5
CHANGE_FACE_PENALTY_M = 0.0003
RECONTACT_PENALTY_M = 0.0005
MIN_PLAN_IMPROVEMENT_M = 0.0002
PLAN_OVERHEAD_STEPS = 50
PLAN_CONTROL_RATE_HZ = 20
MAX_PUSH_ATTEMPTS = 45
VERIFY_STEPS = 12
HEADING_PARITY_GATE = 0.2
RECOVER_TRANSIT_SPEED_MPS = 0.16
APPROACH_TIMEOUT_STEPS = 50
APPROACH_SLOW_STEP_M = 0.0005
APPROACH_COMMAND_LIMIT_M = 0.005
PUSH_BUDGET_STEP_M = 0.001
PUSH_EXTRA_STEPS = 120
PUSH_MIN_COMMAND_M = 0.0025
MIN_SCORE_PROGRESS_M = 0.0001
NEAR_SCORE_REGRESSION_M = 0.0003
FAR_SCORE_REGRESSION_M = 0.0015
STALE_SCORE_STEPS = 12
YAW_PREDICTION_TOLERANCE_RAD = 0.05
YAW_PREDICTION_RELATIVE_TOLERANCE = 0.5
RETREAT_BACKOFF_M = 0.004
RETREAT_SPEED_MPS = 0.03
RETREAT_TIMEOUT_STEPS = 30
RETREAT_CLEARANCE_M = 0.010
NUMERICAL_EPS = 1e-12
NORM_EPS = 1e-9
DIRECTION_EPS = 1e-6


class PushTOracle(ShakeBenchOracle):
    """Choose short pushes from privileged T pose and verify after withdrawal."""

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self.pads = [env.sim.model.geom_name2id(f"gripper0_right_finger{index}_pad_collision") for index in (1, 2)]
        self.pusher_geoms = {
            env.sim.model.geom_name2id(name)
            for name in env.sim.model.geom_names
            if name.startswith("gripper0_right_") and name.endswith("_collision")
        }
        self.excluded = []
        self._clear = None
        self.rotating = False

    def _pose(self):
        data = self.env.sim.data._data
        top, table_rotation = self._table()
        position = table_rotation.T @ (data.xpos[self.env.tee_body_id] - top)
        rotation = table_rotation.T @ data.xmat[self.env.tee_body_id].reshape(3, 3)
        return position[:2], np.arctan2(rotation[1, 0], rotation[0, 0])

    def _pusher(self):
        data = self.env.sim.data._data
        return np.mean(data.geom_xpos[self.pads], axis=0).copy()

    def _contact(self):
        data = self.env.sim.data._data
        return any(
            (c.geom1 in self.env.tee_geom_ids and c.geom2 in self.pusher_geoms)
            or (c.geom2 in self.env.tee_geom_ids and c.geom1 in self.pusher_geoms)
            for c in data.contact[: data.ncon]
        )

    def _follow(self, waypoints, speeds, *, gate_segment=None, tolerance=PATH_TOLERANCE_M, timeout=PATH_TIMEOUT_STEPS):
        """Follow a polyline of world points without stopping at intermediate corners."""
        points = [self._eef().copy()] + [np.asarray(p, dtype=float) for p in waypoints]
        lengths = np.array([np.linalg.norm(b - a) for a, b in zip(points, points[1:])])
        ends = np.cumsum(lengths)
        total = float(ends[-1]) if len(ends) else 0.0

        def point_at(arc):
            arc = float(np.clip(arc, 0.0, total))
            index = int(min(np.searchsorted(ends, arc), len(lengths) - 1))
            start_arc = ends[index] - lengths[index]
            fraction = 0.0 if lengths[index] < NORM_EPS else (arc - start_arc) / lengths[index]
            return points[index] + fraction * (points[index + 1] - points[index]), index

        progress, previous, stalled = 0.0, self._eef(), 0
        for _ in range(timeout):
            eef = self._eef()
            # progress of the end effector: nearest point on the remaining path, never moving backwards
            best = progress
            best_distance = np.inf
            for index, (a, b) in enumerate(zip(points, points[1:])):
                if ends[index] < progress - NORM_EPS or lengths[index] < NORM_EPS:
                    continue
                t = float(np.clip(np.dot(eef - a, b - a) / lengths[index] ** 2, 0.0, 1.0))
                arc = ends[index] - lengths[index] + t * lengths[index]
                distance = np.linalg.norm(a + t * (b - a) - eef)
                if arc >= progress - NORM_EPS and distance < best_distance:
                    best, best_distance = arc, distance
            progress = best
            _, index = point_at(progress)
            to_corner = ends[index] - progress
            speed = min(speeds[index], CORNER_SPEED_MPS + np.sqrt(2 * PATH_ACCEL_MPS2 * max(to_corner, 0.0)))
            carrot = progress + speed * OSC_LAG_S
            gated = False
            if gate_segment is not None and index < gate_segment:
                error = orientation_error(self.orientation, self.env.sim.data.site_xmat[self.site].reshape(3, 3))
                if np.linalg.norm(error) > ORIENT_GATE_RAD:
                    carrot = min(carrot, ends[gate_segment - 1])
                    gated = True
            target, _ = point_at(carrot)
            if carrot >= total and np.linalg.norm(eef - points[-1]) < tolerance:
                return True
            yield self._command(
                target, limit=max(PATH_MIN_COMMAND_M, speed * OSC_LAG_S), rotation_limit=PATH_ROTATION_LIMIT
            )
            # waiting at the gate for the wrist to turn is not a stall
            stalled = (
                0 if gated else stalled + 1 if np.linalg.norm(self._eef() - previous) < PATH_STALL_DISTANCE_M else 0
            )
            if stalled >= PATH_STALL_STEPS:
                return False
            previous = self._eef()
        return False

    def _score(self, position, yaw, rotation_only=False):
        target = np.asarray(self.env.target_xy_m)
        if rotation_only:
            # goal orientation placed at the T's current pressure centre, plus a weak pull toward the goal
            com = position + self._rot(yaw) @ PRESSURE_CENTER
            goal_com = target + self._rot(self.env.target_yaw_rad) @ PRESSURE_CENTER
            target = com - self._rot(self.env.target_yaw_rad) @ PRESSURE_CENTER
            actual = position + OUTLINE @ self._rot(yaw).T
            desired = target + OUTLINE @ self._rot(self.env.target_yaw_rad).T
            return float(np.linalg.norm(actual - desired, axis=1).mean()) + ROTATE_FIRST_PULL * float(
                np.linalg.norm(com - goal_com)
            )
        target_yaw = self.env.target_yaw_rad
        actual = position + OUTLINE @ self._rot(yaw).T
        desired = target + OUTLINE @ self._rot(target_yaw).T
        return float(np.linalg.norm(actual - desired, axis=1).mean())

    @staticmethod
    def _rot(yaw):
        return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])

    def _rollout(self, position, yaw, contact_body, direction, length, c=PRESSURE_RADIUS_M, step=ROLLOUT_STEP_M):
        com = position + self._rot(yaw) @ PRESSURE_CENTER
        start_yaw, travelled = yaw, 0.0
        while travelled < length - NORM_EPS:
            ds = min(step, length - travelled)
            arm = self._rot(yaw) @ (contact_body - PRESSURE_CENTER)
            torque = arm[0] * direction[1] - arm[1] * direction[0]
            translation = ds / (1 + (torque / c) ** 2)
            com = com + direction * translation
            yaw = yaw + translation * torque / c**2
            travelled += ds
            if abs(yaw - start_yaw) > FRICTION_CONE_RAD:
                break
        return com - self._rot(yaw) @ PRESSURE_CENTER, yaw

    def _give_up_on(self, pre, above):
        """Exclude an unreachable pre-contact point, back up to transit height, and allow a replan."""
        self.excluded.append(np.asarray(pre, dtype=float).copy())
        self.phase = "recover"
        lifted = self._eef().copy()
        lifted[2] = max(lifted[2], above[2])
        yield from self._move(lifted, speed=RECOVER_SPEED_MPS, timeout=RECOVER_TIMEOUT_STEPS)
        if len(self.excluded) > MAX_EXCLUDED_CONTACTS:
            self.abort_requested = True
            return False
        return True

    def _inside_decal(self, position, yaw, spare=0.0):
        """T outline (sampled every 2 mm, flat) inside the decal rectangles shrunk by `spare`."""
        goal_rotation = self._rot(self.env.target_yaw_rad)
        corners = position + OUTLINE @ self._rot(yaw).T
        points = []
        for start, end in zip(corners, np.roll(corners, -1, axis=0)):
            count = max(1, int(np.ceil(np.linalg.norm(end - start) / CONTOUR_SAMPLE_SPACING_M)))
            points.append(start + np.linspace(0, 1, count, endpoint=False)[:, None] * (end - start))
        local = (np.vstack(points) - np.asarray(self.env.target_xy_m)) @ goal_rotation
        inside = np.zeros(len(local), dtype=bool)
        for center, size in DECAL_RECTANGLES:
            inside |= np.all(np.abs(local - center) <= np.asarray(size) - spare, axis=1)
        return bool(inside.all())

    def _footprint_clearance(self, centre, direction, position, yaw):
        """Smallest distance from the fingertip footprint boundary to the T outline (negative if overlapping)."""
        across = np.array([-direction[1], direction[0]])
        a, b = FOOTPRINT_HALF_ALONG_M, FOOTPRINT_HALF_ACROSS_M
        corners = [centre + direction * sa * a + across * sb * b for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        samples = np.vstack(
            [np.linspace(corners[i], corners[(i + 1) % 4], FOOTPRINT_EDGE_SAMPLES, endpoint=False) for i in range(4)]
        )
        polygon = position + OUTLINE @ self._rot(yaw).T
        starts, ends = polygon, np.roll(polygon, -1, axis=0)
        edges = ends - starts
        rel = samples[:, None, :] - starts[None, :, :]
        t = np.clip((rel * edges).sum(-1) / (edges**2).sum(-1), 0, 1)
        distance = np.linalg.norm(rel - t[..., None] * edges, axis=-1).min(axis=1)
        # even-odd rule: samples inside the T count as overlapping
        y0, y1 = starts[None, :, 1], ends[None, :, 1]
        crosses = ((y0 > samples[:, None, 1]) != (y1 > samples[:, None, 1])) & (
            samples[:, None, 0]
            < starts[None, :, 0]
            + (samples[:, None, 1] - y0) * edges[None, :, 0] / np.where(y1 - y0 == 0, NUMERICAL_EPS, y1 - y0)
        )
        inside = crosses.sum(axis=1) % 2 == 1
        return float(np.where(inside, -distance, distance).min())

    def _plan(self):
        position, yaw = self._pose()
        rotation = self._rot(yaw)
        baseline = self._score(position, yaw)
        yaw_error = np.arctan2(np.sin(self.env.target_yaw_rad - yaw), np.cos(self.env.target_yaw_rad - yaw))
        rotate_first = abs(yaw_error) > ROTATE_FIRST_RAD
        self.rotating = rotate_first
        rotation_baseline = self._score(position, yaw, rotation_only=True)
        current = self._pusher()
        top, table_rotation = self._table()
        current_xy = (table_rotation.T @ (current - top))[:2]
        best = None
        best_value = 0.0
        lookahead = NEAR_LOOKAHEAD_M if baseline < NEAR_PLAN_ERROR_M else FAR_LOOKAHEAD_M
        # ponytail: The fixed pressure-center model omits stick/slip; replace only if rollout errors demand it.
        c = PRESSURE_RADIUS_M
        for start, end in zip(OUTLINE, np.roll(OUTLINE, -1, axis=0)):
            tangent = end - start
            length = np.linalg.norm(tangent)
            outward = np.array([tangent[1], -tangent[0]]) / length
            normal = -(rotation @ outward)
            margin = min(CONTACT_END_MARGIN_M, length / 2)
            count = max(1, int((length - 2 * margin) / CONTACT_SAMPLE_SPACING_M) + 1)
            fractions = [0.5] if count == 1 else np.linspace(margin / length, 1 - margin / length, count)
            for fraction, skew in ((f, k) for f in fractions for k in SKEWS_RAD):
                direction = np.array([[np.cos(skew), -np.sin(skew)], [np.sin(skew), np.cos(skew)]]) @ normal
                point = start + fraction * tangent
                contact = position + rotation @ point
                pre = contact - direction * PRE_STANDOFF_M
                push_distance = (
                    NEAR_PREDICT_DISTANCE_M
                    if baseline < NEAR_PLAN_ERROR_M
                    else float(
                        np.clip(
                            PREDICT_DISTANCE_GAIN * np.dot(np.asarray(self.env.target_xy_m) - position, direction),
                            PREDICT_MIN_DISTANCE_M,
                            PREDICT_MAX_DISTANCE_M,
                        )
                    )
                )
                finish = contact + direction * push_distance
                safe = pre - direction * STANDOFF_BACKOFF_M
                base_xy = (table_rotation.T @ (self.base_world - top))[:2]
                if max(np.linalg.norm(xy - base_xy) for xy in (pre, finish, safe)) > REACH_RADIUS_M:
                    continue
                if any(np.linalg.norm(pre - bad) < EXCLUDED_CONTACT_RADIUS_M for bad in self.excluded):
                    continue
                if not all(
                    -CONTACT_MIN_X_M <= xy[0] <= CONTACT_MAX_X_M and abs(xy[1]) <= CONTACT_MAX_ABS_Y_M
                    for xy in (pre, finish)
                ) or not (-STANDOFF_MIN_X_M <= safe[0] <= STANDOFF_MAX_X_M and abs(safe[1]) <= STANDOFF_MAX_ABS_Y_M):
                    continue
                # Line contact: the flat finger face carries the resultant at the point of the contact
                # segment nearest to the line through the pressure centre along the push direction.
                unit = tangent / length
                d_body = rotation.T @ direction
                w = PRESSURE_CENTER - start
                denom = unit[0] * d_body[1] - unit[1] * d_body[0]
                along = np.clip(
                    (w[0] * d_body[1] - w[1] * d_body[0]) / denom if abs(denom) > DIRECTION_EPS else np.dot(w, unit),
                    max(0.0, fraction * length - PUSHER_HALF_WIDTH),
                    min(length, fraction * length + PUSHER_HALF_WIDTH),
                )
                effective = start + along * unit
                arm = rotation @ (effective - PRESSURE_CENTER)
                torque = np.linalg.det(np.stack((arm, direction)))
                lengths = NEAR_LENGTHS if baseline < NEAR_PLAN_ERROR_M else FAR_LENGTHS
                predicted, used = min(
                    (
                        self._score(
                            *self._rollout(position, yaw, effective, direction, length_, c), rotation_only=rotate_first
                        ),
                        length_,
                    )
                    for length_ in lengths
                )
                push_distance = (
                    NEAR_PUSH_DISTANCE_GAIN * used
                    if baseline < NEAR_PLAN_ERROR_M
                    else min(FAR_PUSH_MAX_DISTANCE_M, FAR_PUSH_DISTANCE_GAIN * used)
                )
                finish = contact + direction * push_distance
                if not (-CONTACT_MIN_X_M <= finish[0] <= CONTACT_MAX_X_M and abs(finish[1]) <= CONTACT_MAX_ABS_Y_M):
                    continue
                end_position, end_yaw = self._rollout(position, yaw, effective, direction, used, c)
                outline = end_position + OUTLINE @ self._rot(end_yaw).T
                if np.any(np.abs(outline) > TABLE_HALF_XY_M - TABLE_MARGIN_M):
                    continue
                end_yaw_error = np.arctan2(
                    np.sin(self.env.target_yaw_rad - end_yaw), np.cos(self.env.target_yaw_rad - end_yaw)
                )
                if not rotate_first and abs(end_yaw_error) > max(TRANSLATE_MAX_YAW_RAD, abs(yaw_error)):
                    continue
                standoff = next(
                    (
                        d
                        for d in DESCEND_STANDOFFS_M
                        if self._footprint_clearance(contact - direction * d, direction, position, yaw)
                        >= FOOTPRINT_CLEARANCE_M
                    ),
                    None,
                )
                if standoff is None:
                    continue
                improvement = (rotation_baseline if rotate_first else baseline) - predicted
                if skew != 0.0:
                    improvement -= CHANGE_FACE_PENALTY_M
                improvement -= RECONTACT_PENALTY_M if self.trace else 0
                if improvement <= MIN_PLAN_IMPROVEMENT_M:
                    continue
                travel = np.linalg.norm(pre - current_xy)
                lead = (
                    NEAR_LEAD_M
                    if baseline < NEAR_ERROR_M
                    else FAST_LEAD_M if abs(torque / c**2) < FAST_MAX_YAW_RATE else FAR_LEAD_M
                )
                # ponytail: 50 steps approximates contact setup; tune only if measured rollout steps regress.
                estimated_steps = (
                    PLAN_OVERHEAD_STEPS
                    + PLAN_CONTROL_RATE_HZ * travel / TRANSIT_SPEED_MPS
                    + PLAN_CONTROL_RATE_HZ * push_distance * OSC_LAG_S / lead
                )
                value = improvement / estimated_steps
                if value > best_value:
                    best_value = value
                    best = (pre, direction, push_distance, predicted, torque / c**2, standoff)
        return best

    def _run(self):
        env = self.env
        for attempt in range(MAX_PUSH_ATTEMPTS):
            if env.get_metrics()["task_rule_violation"]:
                self.abort_requested = True
                return
            if env.get_metrics()["inside_target"]:
                self.phase = "verify"
                for _ in range(VERIFY_STEPS):
                    yield self._command(self._eef())
                metrics = env.get_metrics()
                if metrics["success"]["passed"] and metrics["inside_target"]:
                    self.verified = True
                    self.phase = "done"
                    return
            plan = self._plan()
            if plan is None:
                self.abort_requested = True
                return
            pre, direction, distance, predicted, yaw_rate, standoff = plan
            top, table_rotation = self._table()
            direction_world = table_rotation @ np.r_[direction, 0.0]
            down = -table_rotation[:, 2]
            reference = self.home_closing
            if abs(np.dot(direction_world, reference)) < HEADING_PARITY_GATE:
                reference = self.env.sim.data.site_xmat[self.site].reshape(3, 3)[:, 0]
            closing = direction_world if np.dot(direction_world, reference) >= 0 else -direction_world
            self.orientation = np.column_stack((closing, np.cross(down, closing), down))
            above = self._world(np.r_[pre - direction * STANDOFF_BACKOFF_M, TRANSIT_SITE_Z_M])
            low = self._world(np.r_[pre + direction * (PRE_STANDOFF_M - standoff), PUSH_SITE_Z_M])
            self.phase = "transit"
            waypoints, speeds = [above, low], [TRANSIT_SPEED_MPS, DESCEND_SPEED_MPS]
            if self._clear is not None:
                waypoints, speeds = [self._clear] + waypoints, [RECOVER_TRANSIT_SPEED_MPS] + speeds
                self._clear = None
            if not (yield from self._follow(waypoints, speeds, gate_segment=len(waypoints) - 1)):
                if not (yield from self._give_up_on(pre, above)):
                    return
                continue
            self.phase = "orient"
            if not (yield from self._orient()):
                self.abort_requested = True
                return
            self.phase = "approach"
            pusher_offset = self._pusher() - self._eef()
            reference = low + pusher_offset
            approach_position, _ = self._pose()
            engaged = False
            gap = standoff - FOOTPRINT_HALF_ALONG_M  # leading finger face to the contact point at the descent point
            travelled = 0.0
            for _ in range(APPROACH_TIMEOUT_STEPS):
                position, _ = self._pose()
                if self._contact() or np.dot(position - approach_position, direction) > ENGAGE_MOTION_M:
                    engaged = True
                    break
                # 20 mm/s until 3 mm before the expected contact, then 10 mm/s for the impact
                advance = APPROACH_FAST_STEP_M if travelled < gap - APPROACH_SLOW_ZONE_M else APPROACH_SLOW_STEP_M
                reference += direction_world * advance
                travelled += advance
                yield self._command(reference - pusher_offset, limit=APPROACH_COMMAND_LIMIT_M)
            if engaged:
                self.phase = "push"
                before_position, before_yaw = self._pose()
                baseline = self._score(before_position, before_yaw, rotation_only=self.rotating)
                start_pusher = self._pusher()
                start_eef = self._eef()
                best_score, stale, score = baseline, 0, baseline
                for index in range(int(distance / PUSH_BUDGET_STEP_M) + PUSH_EXTRA_STEPS):
                    if np.dot(self._pusher() - start_pusher, direction_world) >= distance:
                        break
                    # Hold the pusher on the planned world line: lateral and height errors are corrected,
                    # progress along the line is limited to `lead` ahead of the current pusher.
                    lead = NEAR_LEAD_M if score < NEAR_ERROR_M else MID_LEAD_M if score < MID_ERROR_M else FAR_LEAD_M
                    if lead == FAR_LEAD_M and abs(yaw_rate) < FAST_MAX_YAW_RATE:
                        lead = FAST_LEAD_M
                    progress = np.dot(self._eef() - start_eef, direction_world)
                    yield self._command(
                        start_eef + direction_world * (progress + lead), limit=max(PUSH_MIN_COMMAND_M, lead)
                    )
                    position, yaw = self._pose()
                    score = SCORE_SMOOTHING * score + (1 - SCORE_SMOOTHING) * self._score(
                        position, yaw, rotation_only=self.rotating
                    )
                    if score < best_score - MIN_SCORE_PROGRESS_M:
                        best_score, stale = score, 0
                    else:
                        stale += 1
                    moved = np.dot(position - before_position, direction)
                    turned = np.arctan2(np.sin(yaw - before_yaw), np.cos(yaw - before_yaw))
                    if (
                        (not self.rotating and self._inside_decal(position, yaw, INSIDE_SPARE_M))
                        or score
                        > best_score
                        + (NEAR_SCORE_REGRESSION_M if best_score < NEAR_PLAN_ERROR_M else FAR_SCORE_REGRESSION_M)
                        or stale >= STALE_SCORE_STEPS
                        or abs(turned - yaw_rate * moved)
                        > YAW_PREDICTION_TOLERANCE_RAD + YAW_PREDICTION_RELATIVE_TOLERANCE * abs(yaw_rate * moved)
                    ):
                        break
                after_position, after_yaw = self._pose()
                self.trace.append(
                    {
                        "attempt": attempt,
                        "predicted_error_m": predicted,
                        "actual_error_m": self._score(after_position, after_yaw),
                        "translation_m": float(np.linalg.norm(after_position - before_position)),
                        "rotation_rad": float(
                            np.arctan2(np.sin(after_yaw - before_yaw), np.cos(after_yaw - before_yaw))
                        ),
                    }
                )
            self.phase = "retreat"
            if not (
                yield from self._move(
                    self._eef() - direction_world * RETREAT_BACKOFF_M,
                    speed=RETREAT_SPEED_MPS,
                    timeout=RETREAT_TIMEOUT_STEPS,
                )
            ):
                self.abort_requested = True
                return
            # The back-off-and-rise point becomes the first waypoint of the next re-contact path.
            clear = self._eef() - direction_world * RETREAT_CLEARANCE_M
            clear[2] = above[2]
            self._clear = clear
        self.abort_requested = True
