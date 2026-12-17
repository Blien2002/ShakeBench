"""Forecast a passive T-block intercept, then push with tabletop-frame feedback."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.models.objects.push_t import BOX_CENTERS, BOX_SIZES, OUTLINE
from shakebench.oracles.future.base import ContactPlan, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import CONTACT_TOLERANCE_M, PassiveBinding, certified_cpu_forecast
from shakebench.oracles.future.replay import pose_replay_error
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import ControlProfile
from shakebench.oracles.ordinary.grasp import FOOTPRINT_HALF_ACROSS_M, FOOTPRINT_HALF_ALONG_M
from shakebench.oracles.ordinary.motion import CLOSE

PUSH_Z = 0.019
TRANSIT_Z = 0.054
PRECONTACT_GAP = 0.013
RELEASE_CLEARANCE = 0.002
FORECAST_S = 0.95
PUSH_LENGTHS = np.array([0.006, 0.012, 0.024, 0.041, 0.065, 0.090])
END = np.roll(OUTLINE, -1, axis=0)
EDGES = END - OUTLINE
EDGE_LENGTHS = np.linalg.norm(EDGES, axis=1)
TANGENTS = EDGES / EDGE_LENGTHS[:, None]
NORMALS = np.column_stack((-TANGENTS[:, 1], TANGENTS[:, 0]))


def rotate(points, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = np.moveaxis(np.asarray(points), -1, 0)
    return np.stack((c * x - s * y, s * x + c * y), axis=-1)


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def contour_candidates():
    for edge, length in enumerate(EDGE_LENGTHS):
        distances = np.linspace(min(0.009, length / 2), length - min(0.009, length / 2), max(3, round(length / 0.009)))
        for distance in distances:
            for skew in (-0.22, 0.0, 0.22):
                yield edge, distance, skew


FACES, DISTANCES, SKEWS = map(np.asarray, zip(*contour_candidates()))
POINTS = OUTLINE[FACES] + DISTANCES[:, None] * TANGENTS[FACES]
DIRECTIONS = rotate(NORMALS[FACES], SKEWS)


@dataclass(frozen=True)
class Push:
    face: int
    distance: float
    skew: float
    length: float

    @property
    def point(self):
        return OUTLINE[self.face] + self.distance * TANGENTS[self.face]

    @property
    def direction(self):
        return rotate(NORMALS[self.face], self.skew)


class PushTBinding(PassiveBinding):
    """Mark influence through the entire moving support, separately from pushing."""

    def __init__(self, env):
        super().__init__(env)
        self.body_ids = [env.tee_body_id, env.sim.model.body_name2id(env.worktable_body_name)]
        prefix = env.robots[0].gripper["right"].naming_prefix
        self.pusher_geoms = {
            i
            for i, name in enumerate(env.sim.model.geom_names)
            if name.startswith(prefix) and name.endswith("_collision")
        }
        self.tee_geoms = env.tee_geom_ids
        self.scene_pairs = self.robot_geoms[:, None] & self.dynamic_geoms
        self.scene_pairs |= self.scene_pairs.T
        self.push_pairs = np.zeros_like(self.scene_pairs)
        self.push_pairs[np.ix_(list(self.pusher_geoms), list(self.tee_geoms))] = True
        self.push_pairs |= self.push_pairs.T

    def contact(self, data, tolerance=CONTACT_TOLERANCE_M):
        a, b = data.contact.geom[: data.ncon].T
        return bool(
            np.any(self.scene_pairs[a, b] & (a >= 0) & (b >= 0) & (data.contact.dist[: data.ncon] <= tolerance))
        )

    def pushing(self, data):
        a, b = data.contact.geom[: data.ncon].T
        return bool(
            np.any(
                self.push_pairs[a, b] & (a >= 0) & (b >= 0) & (data.contact.dist[: data.ncon] <= CONTACT_TOLERANCE_M)
            )
        )


class PushTFutureOracle(ShakeBenchFutureOracle, ShakeBenchOracle):
    """Use calibrated table tracking and short, geometrically screened push strokes."""

    require_control_step = True
    control_profile = ControlProfile(position_limit_m=0.05, rotation_limit=0.7, rotation_error="rotvec")

    def __init__(self, env, *, horizon_s=FORECAST_S):
        if not np.isfinite(horizon_s) or not 0.05 <= horizon_s <= 2.0:
            raise ValueError("Push-T forecast horizon must be in [0.05, 2.0] seconds")
        self.horizon_s = horizon_s
        super().__init__(env)

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self.binding = PushTBinding(env)
        self.com = env.sim.model._model.body_ipos[env.tee_body_id, :2].copy()
        self.goal_yaw = env.target_yaw_rad
        self.goal_com = np.asarray(env.target_xy_m) + rotate(self.com, self.goal_yaw)
        self.deck = env.sim.model.body_name2id(env.deck_driver.config.deck_body_name)
        d = env.sim.data
        self.deck_to_top = d.xmat[self.deck].reshape(3, 3).T @ (self._table()[0] - d.xpos[self.deck])
        self.drive_rotation = Rotation.from_quat(np.asarray(env.deck_driver.config.deck_quat_wxyz)[[1, 2, 3, 0]])
        self.drive = env.deck_driver.trajectory
        self.epoch = self.forecast_calls = 0
        self.gate = "free"
        self.last_near_tick = -np.inf
        self.last_push_tick = -np.inf
        self.push_height = PUSH_Z
        self.excluded = {}
        self.face_misses = np.zeros(len(OUTLINE), dtype=int)
        self._clear_contact_plan()
        self._bind_physics()

    def _bind_physics(self):
        self._observe_physics(self._observe)

    def _observe(self, time_s, policy_step=False):
        d = self.env.sim.data._data
        tick = round(time_s / self.env.model_timestep)
        if self.binding.contact(d, RELEASE_CLEARANCE):
            self.last_near_tick = tick
            if self.binding.contact(d):
                self._influence(time_s)
            if self.binding.pushing(d):
                self.last_push_tick = tick

    def _influence(self, time_s):
        if self.gate == "free":
            self.gate = "controlled"
            self.trace.append(dict(event="influence", time_s=float(time_s), phase=self.phase, epoch=self.epoch))
            self._clear_contact_plan()
            self.motion.hold_target = None

    def _prepare_action(self, observation, *, time_s):
        if self.env._physics_step_index < self.start_tick:
            self.reset()
        super()._prepare_action(observation, time_s=time_s)

    def _native_future(self):
        steps = int(np.ceil(self.horizon_s / self.control_dt - 1e-9))
        return certified_cpu_forecast(self.env, self.binding, steps, self.epoch)

    def forecast(self):
        self._require_open()
        if self.gate != "free" or self.binding.contact(self.env.sim.data._data):
            raise RuntimeError("passive T-block forecast requires separation from the robot")
        if self.env._physics_step_index % self.env._control_steps:
            raise RuntimeError("passive T-block forecast requires a complete control boundary")
        result = self._native_future()
        self.forecast_calls += 1
        clock_tolerance = max(1e-7, 2 * float(np.spacing(np.float32(result.times[-1]))))
        if not np.allclose(np.diff(result.times), self.control_dt, atol=clock_tolerance, rtol=0):
            raise RuntimeError("passive T-block forecast is off the control clock")
        self.trace.append(
            dict(
                event="forecast",
                time_s=float(result.times[0]),
                end_s=float(result.times[-1]),
                reason=result.stop_reason,
                epoch=self.epoch,
                source=result.source_hash,
            )
        )
        return result

    def _pose(self):
        data = self.env.sim.data
        top, table = self._table()
        pos = data.xpos[self.env.tee_body_id]
        rot = data.xmat[self.env.tee_body_id].reshape(3, 3)
        return self._relative_pose(pos, rot, top, table)

    @staticmethod
    def _relative_pose(pos, rot, top, table):
        local = table.T @ (pos - top)
        heading = table.T @ rot[:, 0]
        return local[:2], np.arctan2(heading[1], heading[0])

    def _error(self, pos, yaw):
        d = pos + rotate(self.com, yaw) - self.goal_com
        turn = wrap(yaw - self.goal_yaw)
        return np.sqrt(np.sum(d * d, axis=-1) + (0.079 * turn) ** 2)

    def _tool(self, pos, yaw, push, gap):
        direction = rotate(push.direction, yaw)
        # With a skewed push, the leading corner meets the face first.
        radius = FOOTPRINT_HALF_ALONG_M + FOOTPRINT_HALF_ACROSS_M * abs(np.tan(push.skew))
        xy = pos + rotate(push.point, yaw) - (radius + gap) * direction
        return xy, direction

    @staticmethod
    def _tool_clear(centres, directions, half_length):
        axes = np.stack((directions, directions[:, ::-1] * [-1, 1]), axis=1)
        delta = BOX_CENTERS[None] - centres[:, None]
        extent = np.array([half_length, FOOTPRINT_HALF_ACROSS_M])
        clear_box_axes = np.any(abs(delta) > BOX_SIZES + (extent @ abs(axes))[:, None], axis=-1)
        on_tool_axes = abs(np.einsum("nbi,nki->nbk", delta, axes))
        clear_tool_axes = np.any(on_tool_axes > extent + BOX_SIZES @ abs(axes).transpose(0, 2, 1), axis=-1)
        return np.all(clear_box_axes | clear_tool_axes, axis=1)

    def _select_push(self, pos, yaw, top, table):
        directions = rotate(DIRECTIONS, yaw)
        normals = rotate(NORMALS[FACES], yaw)
        centres = pos + rotate(POINTS, yaw)
        radius = FOOTPRINT_HALF_ALONG_M + FOOTPRINT_HALF_ACROSS_M * abs(np.tan(SKEWS))
        start = centres - (radius + PRECONTACT_GAP)[:, None] * directions
        # Sweep the fingertip from staging to just before the contact face.
        sweep = PRECONTACT_GAP - 0.002
        body_centres = POINTS - (radius + PRECONTACT_GAP - sweep / 2)[:, None] * DIRECTIONS
        clear = self._tool_clear(body_centres, DIRECTIONS, FOOTPRINT_HALF_ALONG_M + sweep / 2)

        # Project the line of action onto the flat fingertip's contact patch.
        tangents = rotate(TANGENTS[FACES], yaw)
        com = pos + rotate(self.com, yaw)
        rel = com - centres
        offset = np.clip(
            np.sum(rel * normals, axis=1) * -np.tan(SKEWS) + np.sum(rel * tangents, axis=1),
            -FOOTPRINT_HALF_ACROSS_M,
            FOOTPRINT_HALF_ACROSS_M,
        )
        offset = np.clip(offset, -DISTANCES, EDGE_LENGTHS[FACES] - DISTANCES)
        arm = centres + offset[:, None] * tangents - com
        torque = arm[:, 0] * directions[:, 1] - arm[:, 1] * directions[:, 0]
        pressure_radius = 0.051
        linear_gain = 1 / (1 + (torque / pressure_radius) ** 2)
        turn_rate = torque * linear_gain / pressure_radius**2
        stroke = PUSH_LENGTHS[None, :]
        turn = stroke * turn_rate[:, None]
        # A rotating push follows its face; integrate the translation at the middle heading.
        end_com = com + stroke[..., None] * linear_gain[:, None, None] * rotate(directions[:, None], turn / 2)
        end_yaw = yaw + turn
        end_pos = end_com - rotate(self.com, end_yaw)
        error = self._error(end_pos, end_yaw)
        start_error = self._error(pos, yaw)

        base = (table.T @ (self.base_world - top))[:2]
        finish = start[:, None] + (PRECONTACT_GAP + stroke)[..., None] * directions[:, None]
        reach = np.maximum(np.linalg.norm(start - base, axis=1)[:, None], np.linalg.norm(finish - base, axis=-1))
        bounds = self.env.arena.table_half_size[:2] - 0.012
        outline = end_pos[:, :, None] + rotate(OUTLINE, end_yaw[:, :, None])
        allowed = clear[:, None] & (reach < 0.731) & (abs(turn) < 0.55)
        allowed &= np.all(abs(outline) < bounds, axis=(2, 3))
        # Repeated misses on nearby samples of one edge call for a different face.
        allowed &= (self.face_misses[FACES] < 2)[:, None]
        current = (table.T @ (self._eef() - top))[:2]
        travel = np.linalg.norm(start - current, axis=1)
        penalty = np.array(
            [self.excluded.get((int(face), round(float(distance), 3)), 0) for face, distance in zip(FACES, DISTANCES)]
        )
        duration = 1.05 + travel[:, None] / 0.20 + stroke / 0.027
        value = (start_error - error) / duration - penalty[:, None]
        value[~allowed] = -np.inf
        i, j = np.unravel_index(np.argmax(value), value.shape)
        if value[i, j] <= 0.0001:
            return None
        return Push(int(FACES[i]), float(DISTANCES[i]), float(SKEWS[i]), float(PUSH_LENGTHS[j]))

    def _tracking_command(self, local, direction, *, velocity=None, acceleration=None, limit=0.05, closing_sign=None):
        """Invert OSC's damping for a table-relative setpoint under a held 20 Hz action."""
        now = self.state.time_s
        dt = self.control_dt
        top, table = self._table()
        q = self.drive.evaluate(now + dt * np.array([0.0, 0.5, 1.0])).q
        frames = (self.drive_rotation * Rotation.from_rotvec(q[:, 3:].copy())).as_matrix()
        deck = self.env.sim.data.xmat[self.deck].reshape(3, 3)
        delta = frames @ frames[0].T
        offset = deck @ self.deck_to_top + table @ local
        points = self.drive_rotation.apply(q[:, :3] - q[0, :3]) + delta @ offset - offset
        deck_velocity = (points[2] - points[0]) / dt
        deck_acceleration = (points[2] + points[0] - 2 * points[1]) / (dt / 2) ** 2
        if velocity is not None:
            deck_velocity += table @ velocity
            deck_acceleration += table @ acceleration
        kp, kd = self.controller.kp[:3], self.controller.kd[:3]
        goal = top + table @ local + points[1] + (kd * deck_velocity + deck_acceleration) / kp

        down = -table[:, 2]
        closing = table @ np.r_[direction, 0.0]
        if closing_sign is None:
            closing_sign = -1.0 if closing @ self._eef_rotation()[:, 0] < 0 else 1.0
        closing *= closing_sign
        omega = Rotation.from_matrix(delta[2]).as_rotvec() / dt
        lead = Rotation.from_rotvec(omega * (dt / 2 + self.controller.kd[3] / self.controller.kp[3]))
        self.orientation = lead.as_matrix() @ np.column_stack((closing, np.cross(down, closing), down))
        return self._command(goal, grip=CLOSE, limit=limit)

    def _sample(self, forecast, i):
        pos, base = forecast.positions[i]
        rot, table = forecast.rotations[i]
        table = table.reshape(3, 3)
        top = base + table[:, 2] * self.env.arena.table_half_size[2]
        centre, yaw = self._relative_pose(pos, rot.reshape(3, 3), top, table)
        return centre, yaw, top, table

    def _intercept(self, push):
        future = self.forecast()
        top, table = self._table()
        start = self._eef()
        current = table.T @ (start - top)
        height = self.push_height
        horizon = len(future.times) - 1
        frames = [self._sample(future, i) for i in range(horizon + 1)]
        for follow, i in ((follow, i) for follow in (True, False) for i in range(14, horizon + 1)):
            pos, yaw, top, table = frames[i]
            stage, _ = self._tool(pos, yaw, push, PRECONTACT_GAP)
            contact, _ = self._tool(pos, yaw, push, -0.004)
            world = top + np.stack((np.r_[stage, height], np.r_[contact, height])) @ table.T
            if np.max(np.linalg.norm(world[:, :2] - self.base_world[:2], axis=1)) > 0.735:
                continue
            duration = i * self.control_dt
            reach_time = max(abs(current[2] - height) / 0.095, np.linalg.norm(current[:2] - stage) / 0.15) + 0.31
            if duration < reach_time:
                continue
            targets, rotations, local, headings = [start], [self._eef_rotation()], [], []
            qualified = True
            first_touch = i
            for step, (p, angle, t, r) in enumerate(frames[: i + 1]):
                u = step / i
                descend = min(u / 0.64, 1)
                descend = descend**2 * (3 - 2 * descend)
                advance = np.clip((u - 0.57) / 0.43, 0, 1)
                advance = advance**2 * (3 - 2 * advance)
                gap = PRECONTACT_GAP - (PRECONTACT_GAP + 0.004) * advance
                if gap <= CONTACT_TOLERANCE_M:
                    first_touch = min(first_touch, step)
                xy, heading = self._tool(p if follow else pos, angle if follow else yaw, push, gap)
                xy = (1 - descend) * current[:2] + descend * xy
                point = np.r_[xy, (1 - descend) * current[2] + descend * height]
                if not follow and point[2] < 0.031 and gap > 0.003:
                    centre = rotate(xy - p, -angle)[None]
                    direction = rotate(heading, -angle)[None]
                    if not self._tool_clear(centre, direction, FOOTPRINT_HALF_ALONG_M)[0]:
                        qualified = False
                        break
                local.append(point)
                headings.append(heading)
                if step:
                    closing = r @ np.r_[heading, 0.0]
                    if closing @ rotations[0][:, 0] < 0:
                        closing = -closing
                    targets.append(t + r @ point)
                    rotations.append(np.column_stack((closing, np.cross(-r[:, 2], closing), -r[:, 2])))
            if not qualified:
                continue
            velocity = np.gradient(local, self.control_dt, axis=0)
            acceleration = np.gradient(velocity, self.control_dt, axis=0)
            if np.max(np.linalg.norm(velocity, axis=1)) > 0.16:
                continue
            self.contact_plan = ContactPlan(future.times[: i + 1], targets, rotations, None, future.source_hash)
            self._contact_prediction = future
            self.trace.append(
                dict(
                    event="intercept",
                    time_s=self.state.time_s,
                    arrival_s=float(future.times[first_touch]),
                    follow=follow,
                )
            )
            return list(zip(local, headings, velocity, acceleration))
        return None

    def _matches(self, future, index):
        d, ids = self.env.sim.data, self.binding.body_ids
        if future.epoch != self.epoch or abs(float(d.time) - future.times[index]) > 1e-7:
            return False
        p, r = pose_replay_error(
            d.xpos[ids], d.xmat[ids].reshape(2, 3, 3), future.positions[index], future.rotations[index].reshape(2, 3, 3)
        )
        return p < 0.006 and r < 0.07

    def _push_recently(self, steps):
        return self.env._physics_step_index - self.last_push_tick <= steps * self.env._control_steps + 1

    def _wrist_at_limit(self):
        wrist = self.env.sim.data.qpos[self.controller.qpos_index[-1]]
        low, high = self.env.sim.model.jnt_range[self.controller.joint_index[-1]]
        return min(wrist - low, high - wrist) < 0.05

    def _retreat(self, direction):
        self._clear_contact_plan()
        self.transition("release")
        top, table = self._table()
        point = table.T @ (self._eef() - top)
        if point[2] < 0.035:
            point[:2] -= 0.012 * direction
        point[2] = max(point[2], TRANSIT_Z)
        for _ in range(14):
            yield self._tracking_command(point, direction, limit=0.047)
            if (self._table()[1].T @ (self._eef() - self._table()[0]))[2] > 0.036:
                if self.env._physics_step_index - self.last_near_tick > 2 * self.env._control_steps:
                    if self.gate == "controlled":
                        self.epoch += 1
                        self.gate = "free"
                    return

    def _run(self):
        direction = np.array([1.0, 0.0])
        for _ in range(240):
            metrics = self.env.get_metrics()
            if metrics["success"]["passed"]:
                self.verified = True
                self.transition("done")
                return
            if metrics["task_rule_violation"]:
                self.abort("block_lifted")
                return
            if self.gate != "free" or metrics["inside_target"]:
                yield from self._retreat(direction)
                continue
            pos, yaw = self._pose()
            top, table = self._table()
            push = self._select_push(pos, yaw, top, table)
            if push is None:
                self.excluded.clear()
                self.face_misses.fill(0)
                hold = table.T @ (self._eef() - top)
                hold[2] = max(hold[2], TRANSIT_Z)
                self.transition("wait_for_reach")
                for _ in range(4):
                    yield self._tracking_command(hold, direction)
                continue
            self.transition("stage", face=push.face, distance=push.distance, skew=push.skew, length=push.length)
            best_stage_error = np.inf
            last_stage_progress = 0
            closing_sign = None
            for step in range(65):
                pos, yaw = self._pose()
                xy, direction = self._tool(pos, yaw, push, PRECONTACT_GAP)
                point = np.r_[xy, TRANSIT_Z]
                top, table = self._table()
                eef = table.T @ (self._eef() - top)
                if self.gate != "free" or self.env.get_metrics()["inside_target"]:
                    break
                position_error = np.linalg.norm(point - eef)
                heading = self._eef_rotation()[:, 0] @ (table @ np.r_[direction, 0])
                alignment = min(1.0, abs(heading) if closing_sign is None else heading * closing_sign)
                if position_error < 0.014 and alignment > 0.991:
                    break
                # Compare position and finger-tip displacement from the heading error.
                stage_error = position_error + FOOTPRINT_HALF_ALONG_M * np.sqrt(2 * (1 - alignment))
                if stage_error < best_stage_error - 0.001:
                    best_stage_error, last_stage_progress = stage_error, step
                elif step - last_stage_progress >= 16:
                    if closing_sign is not None or eef[2] < TRANSIT_Z - 0.012 or not self._wrist_at_limit():
                        self.trace.append(
                            dict(event="stage_stalled", time_s=self.state.time_s, position_error_m=position_error)
                        )
                        break
                    # The closed pusher admits the opposite jaw heading without changing the push.
                    closing_sign = -1.0 if heading >= 0.0 else 1.0
                    best_stage_error, last_stage_progress = np.inf, step
                    self.trace.append(dict(event="stage_reorient", time_s=self.state.time_s, face=push.face))
                if eef[2] < TRANSIT_Z - 0.012:
                    point[:2] = eef[:2]
                yield self._tracking_command(point, direction, closing_sign=closing_sign)
            if self.gate != "free" or self.env.get_metrics()["inside_target"]:
                continue
            path = self._intercept(push)
            if path is not None:
                self.transition("intercept")
                for index, (point, direction, velocity, acceleration) in enumerate(path[1:]):
                    if self.gate != "free" or not self._matches(self._contact_prediction, index):
                        break
                    yield self._tracking_command(point, direction, velocity=velocity, acceleration=acceleration)
            gain = 0.0
            touched = self._push_recently(1)
            if path is not None and self.gate == "controlled" and not touched and self.push_height == PUSH_Z:
                # Recover fingertip clearance after contact interrupted the approach before a push.
                self.push_height = PUSH_Z + 0.005
                self.trace.append(
                    dict(event="raise_push_clearance", time_s=self.state.time_s, height_m=self.push_height)
                )
            if touched:
                self.transition("push", time_of_touch_s=float(self.last_push_tick * self.env.model_timestep))
                pos, yaw = self._pose()
                start_com = pos + rotate(self.com, yaw)
                initial_yaw = yaw
                push_error = best = self._error(pos, yaw)
                stale = 0
                for _ in range(18 + round(push.length / 0.0011)):
                    metrics = self.env.get_metrics()
                    if metrics["inside_target"] or metrics["task_rule_violation"] or not self._push_recently(5):
                        break
                    pos, yaw = self._pose()
                    travelled = np.linalg.norm(pos + rotate(self.com, yaw) - start_com)
                    turned = abs(wrap(yaw - initial_yaw))
                    score = self._error(pos, yaw)
                    stale += 1
                    if score < best - 0.00045:
                        best, stale = score, 0
                    if stale >= 17 or travelled + 0.045 * turned >= push.length or turned > 0.60:
                        break
                    penetration = np.clip(0.35 * score, 0.0028, 0.006)
                    xy, direction = self._tool(pos, yaw, push, -penetration)
                    yield self._tracking_command(np.r_[xy, self.push_height], direction)
                gain = push_error - best
            # Contact alone can repeat on a face that makes no measurable progress.
            if gain > 0.003:
                self.excluded.clear()
                self.face_misses.fill(0)
            else:
                self.excluded[push.face, round(push.distance, 3)] = 0.012
                self.face_misses[push.face] += 1
            yield from self._retreat(direction)
        self.abort("push_attempt_budget")

    def _task_diagnostics(self):
        return {
            **super()._task_diagnostics(),
            "epoch": self.epoch,
            "gate": self.gate,
            "forecast_calls": self.forecast_calls,
        }


class CudaPushTExecution:
    """Bind the same policy to the native CUDA forecast and substep contact audit."""

    def __init__(self, batch, **kwargs):
        self.batch = batch
        super().__init__(batch.envs[0], **kwargs)

    def _bind_physics(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.forecaster = MJWarpForecaster(self.batch, self.binding, horizon_s=self.horizon_s)
        self.forecaster.permission = lambda: self.gate == "free"
        previous = getattr(self.batch, "interval_observer", None)

        def observe():
            if previous is not None:
                previous()
            end_tick = self.env._physics_step_index
            start_tick = end_tick - self.batch.steps
            history = self.batch.contact_history
            near = np.flatnonzero(history & 1)
            if len(near):
                self.last_near_tick = start_tick + int(near[-1])
            influence = np.flatnonzero(history & 2)
            if len(influence):
                self._influence((start_tick + int(influence[0])) * self.batch.dt)
            pushed = np.flatnonzero(history & 4)
            if len(pushed):
                self.last_push_tick = start_tick + int(pushed[-1])

        self.batch.interval_observer = observe
        self._future_resources.callback(setattr, self.batch, "interval_observer", previous)
        self._future_resources.callback(setattr, self.forecaster, "permission", lambda: False)

    def _native_future(self):
        return self.forecaster.forecast(epoch=self.epoch)


class CudaPushTOracle(CudaPushTExecution, PushTFutureOracle):
    """Push-T future oracle on one synchronized MJWarp world."""
