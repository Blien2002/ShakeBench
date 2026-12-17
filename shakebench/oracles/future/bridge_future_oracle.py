"""Intercept the free bridge parts and assemble them using live support feedback."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.environments.stack_bridge import (
    ARCH_BASE_CLEARANCE_M,
    ARCH_DEPTH,
    ARCH_HEIGHT,
    HALF,
    HOLD_S,
    PUSH_DISTANCE,
    REFERENCE_EPS_M,
    REFERENCE_HALF_M,
    push_channel,
    target_xy,
    target_yaw,
)
from shakebench.models.objects.shakebench_objects import TARGET_SURFACE_SLIDING_MU
from shakebench.oracles.future.arrival import blend
from shakebench.oracles.future.base import ContactPlan, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import (
    CONTACT_TOLERANCE_M,
    PassiveBinding,
    body_origin_twist,
    certified_cpu_forecast,
)
from shakebench.oracles.future.replay import pose_replay_error
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.kinematics import _ArmKinematics

LANDING_MARGIN_M = 0.003
GRASP_CAPTURE_CORRIDOR_M = np.array([0.018, 0.022, 0.020])


class BridgeBinding(PassiveBinding):
    """Include the fixed support and tabletop in the influence gate."""

    def __init__(self, env):
        super().__init__(env)
        self.dynamic_geoms[env._scene_mask] = True
        self.body_ids = [env.body_ids["movable"], env.body_ids["arch"], env.table_body_id]
        fingers = env.robots[0].gripper["right"].important_geoms
        # Side pushes can first meet the outside of a closed finger.
        self.pusher_geoms = [
            env.sim.model.geom_name2id(name) for side in ("left_finger", "right_finger") for name in fingers[side]
        ]
        self.movable_geoms = sorted(env.geom_ids["movable"])
        self.other_scene_geoms = self.dynamic_geoms.copy()
        self.other_scene_geoms[self.movable_geoms] = False

    def push_contact(self, data):
        pairs = data.contact.geom[: data.ncon]
        a, b = pairs[data.contact.dist[: data.ncon] <= CONTACT_TOLERANCE_M].T
        return bool(
            np.any(
                (np.isin(a, self.pusher_geoms) & np.isin(b, self.movable_geoms))
                | (np.isin(b, self.pusher_geoms) & np.isin(a, self.movable_geoms))
            )
        )

    def collateral_contact(self, data):
        pairs = data.contact.geom[: data.ncon]
        valid = (pairs >= 0).all(axis=1) & (data.contact.dist[: data.ncon] <= CONTACT_TOLERANCE_M)
        a, b = pairs[valid].T
        return bool(
            np.any(
                (self.robot_geoms[a] & self.other_scene_geoms[b]) | (self.robot_geoms[b] & self.other_scene_geoms[a])
            )
        )


def tool_frame(closing, down, current):
    closing = closing if closing @ current[:, 0] >= 0 else -closing
    return np.column_stack((closing, np.cross(down, closing), down))


class BridgeFutureOracle(ShakeBenchFutureOracle, ShakeBenchOracle):
    """Use phased push/grasp intercepts and seat the arch over both measured bases."""

    require_control_step = True

    def __init__(self, env, *, horizon_s=1.25):
        if not np.isfinite(horizon_s) or not 0.05 <= horizon_s <= 12:
            raise ValueError("bridge forecast horizon must be between 0.05 and 12 seconds")
        self.horizon_s = horizon_s
        super().__init__(env)

    def _initialize_task(self):
        super()._initialize_task()
        self.model, self.data = self.env.sim.model._model, self.env.sim.data._data
        self.binding = BridgeBinding(self.env)
        self.parts = ("movable", "arch")
        self.table_site = self.model.site("table_top").id
        self.pads = [next(iter(g)) for g in self.env.pad_ids]
        self.pad_offset = self._eef_rotation().T @ (self.data.geom_xpos[self.pads].mean(axis=0) - self._eef())
        self.jaw_step = 0.08 * self.env.robots[0].gripper["right"].speed / 2
        self.lead = self.controller.kd / self.controller.kp
        self._clear_contact_plan()
        self.gate, self.epoch, self.forecast_calls = "free", 0, 0
        self.last_influence = -np.inf
        self.first_influence_is_push = False
        self.push_blocked = False
        self.active = "movable"
        self.grip = -1
        self.hold_width = None
        self.previous_twist = None
        self.query_count = 0
        self.query_tick = None
        self.base_target = target_xy(self.env.task_state)
        program = self.env.deck_driver.trajectory
        rms = np.asarray(getattr(program, "axis_accel_rms", (0.0,) * 6))
        self.short_transit = np.linalg.norm(rms[:2]) > 3.1
        self.recovery_feedforward = (
            self.short_transit and callable(getattr(program, "evaluate", None)) and not np.any(rms[3:] > 1e-6)
        )
        self.precise_base_placement = self.recovery_feedforward and (
            np.linalg.norm(self._base_com()[:2] - self.base_target) <= HALF
        )
        self.short_transit = self.short_transit and not self.precise_base_placement
        self.recovering_bridge = False
        self.push_zone_since_s = None
        self.push_probe = None
        self.parked_arch = False
        self.retry_arch_wrist = False
        self.preview_recovery_used = False
        self.preview_requests_base = False
        self._bind_contact_gate()

    def _bind_contact_gate(self):
        self._observe_physics(self._observe)
        self._observe(float(self.data.time))

    def _observe(self, time_s, policy_step=False):
        if self.binding.contact(self.data):
            if self.phase == "push" and not self.push_blocked and self.binding.collateral_contact(self.data):
                self.push_blocked = True
            push_contact = self.gate == "free" and self.active == "movable" and self.binding.push_contact(self.data)
            self._influence(time_s, time_s, push_contact=push_contact)

    def _influence(self, first, last, *, push_contact=False):
        self.last_influence = last
        self.push_zone_since_s = None
        self.push_probe = None
        if self.gate == "free":
            self.gate = "contact"
            self.first_influence_is_push = push_contact
            self._clear_contact_plan()
            self.trace.append(dict(event="first_influence", time_s=float(first), part=self.active, epoch=self.epoch))

    def _rearm(self):
        if (
            self.binding.contact(self.data)
            or self.data.time - self.last_influence < 0.1 - 1e-6
            or self.state.opening() < 0.06
        ):
            return False
        self._clear_contact_plan()
        self.gate = "free"
        self.first_influence_is_push = False
        self.epoch += 1
        self.query_count = 0
        if self.push_probe is not None and self.push_probe[0] != self.data.time:
            self.push_probe = None
        return True

    def _prepare_action(self, observation, *, time_s):
        if self.env.sim.data._data is not self.data or self.env.timestep < self.expected_timestep - 1:
            self.reset()
        super()._prepare_action(observation, time_s=time_s)
        self._observe_push_zone()

    def _base_com(self):
        top, table = self._table_pose_world()
        return table.T @ (self.data.xipos[self.env.body_ids["movable"]] - top)

    def _observe_push_zone(self):
        if self.gate != "free" or not self._in_push_zone(self._base_com()):
            self.push_zone_since_s = None
            self.push_probe = None
        elif self.push_zone_since_s is None:
            self.push_zone_since_s = float(self.data.time)

    def _can_push_back(self):
        return self.gate == "free" and self._push_back_clear()

    def _should_recover_base(self):
        return (
            self.push_zone_since_s is not None
            and self.data.time - self.push_zone_since_s >= 2 * self.control_dt - 1e-6
            and self._push_window_ready()
        )

    def _in_push_zone(self, local):
        delta = local[..., :2] - self.base_target
        return (
            (np.abs(local[..., 2] - HALF) <= 0.006)
            & (np.max(np.abs(delta), axis=-1) > REFERENCE_HALF_M + REFERENCE_EPS_M)
            & (np.linalg.norm(delta, axis=-1) <= PUSH_DISTANCE)
        )

    def _push_back_clear(self):
        local = self._base_com()
        if not self._in_push_zone(local):
            return False
        fixed, _ = self.env.table_pose("fixed")
        arch, _ = self.env.table_pose("arch")
        return push_channel(local[:2], self.base_target, fixed[:2], arch[:2])[1]

    def _push_window_ready(self):
        if not self._can_push_back():
            return False
        now = float(self.data.time)
        if self.push_probe is not None:
            checked, _, accepted = self.push_probe
            return checked == now and accepted
        if self.query_count >= 3 or self.query_tick == self.env._physics_step_index:
            return False
        self._aim_push()
        _, table = self._table_pose_world()
        wrist = self._eef_rotation()
        point, frame = self._push_pose(*self._pose("movable"), table, wrist)
        point -= 0.026 * (table[:, :2] @ self.push_direction)
        high = point - 0.10 * frame[:, 2]
        low = point - 0.046 * frame[:, 2]
        approach = self._travel_steps(self._eef(), wrist, high, frame, 0.25)
        approach += self._travel_steps(high, frame, low, frame, 0.25)
        # Leave room for descent and contact after reaching both hover waypoints.
        steps = approach + round(0.45 / self.control_dt)
        if steps > 240:
            return False
        future = self.forecast(max(steps, round(self.horizon_s / self.control_dt)))
        accepted = self._push_window_end(future) > steps
        self.push_probe = (now, future, accepted)
        self.trace[-1].update(purpose="push_window", approach_steps=steps, accepted=accepted)
        return accepted

    def _forecast_base_com(self, future):
        local_com = self.model.body_ipos[self.env.body_ids["movable"]]
        com = future.positions[:, 0] + future.rotations[:, 0] @ local_com
        top, table = self._table_pose_world()
        top_offset = table.T @ (top - self.data.xpos[self.env.table_body_id])
        table_frames = future.rotations[:, 2].transpose(0, 2, 1)
        return np.einsum("nij,nj->ni", table_frames, com - future.positions[:, 2]) - top_offset

    def _push_window_end(self, future):
        outside = np.flatnonzero(~self._in_push_zone(self._forecast_base_com(future)))
        return int(outside[0]) if len(outside) else len(future.times)

    def forecast(self, control_steps=None):
        self._require_open()
        self._observe(float(self.data.time))
        tick = self.env._physics_step_index
        if self.gate != "free" or self.query_count >= 5:
            raise RuntimeError("bridge forecast requires a clear scene and remaining queries in this contact epoch")
        if self.query_tick == tick:
            raise RuntimeError("only a single query is allowed at each bridge control boundary")
        if tick % self.env._control_steps:
            raise ValueError("bridge forecast requires a full control boundary")
        steps = max(1, round(self.horizon_s / self.control_dt)) if control_steps is None else control_steps
        if type(steps) is not int or not 1 <= steps <= 240:
            raise ValueError("bridge forecast requires 1 to 240 control steps")
        future = self._passive_future(steps)
        if not np.allclose(
            future.times, future.times[0] + self.control_dt * np.arange(len(future.times)), rtol=0, atol=6e-6
        ):
            raise RuntimeError("bridge forecast samples do not align with the control clock")
        self.query_tick = tick
        self.query_count += 1
        self.forecast_calls += 1
        self.trace.append(
            dict(
                event="forecast",
                part=self.active,
                epoch=self.epoch,
                time_s=float(future.times[0]),
                valid_until_s=float(future.times[-1]),
                stop=future.stop_reason,
                source=future.source_hash,
            )
        )
        return future

    def _passive_future(self, steps):
        env, arm = self.env, self.controller
        driver = env.deck_driver
        if (
            self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER
            or self.model.nplugin
            or arm.name != "OSC_POSE"
            or arm.input_type != "delta"
            or arm._goal_update_mode != "achieved"
            or arm.impedance_mode != "fixed"
            or arm.interpolator_pos
            or arm.interpolator_ori
            or not env.lite_physics
            or env._post_integration_refresh_stride != 1
            or mujoco.get_mjcb_control() is not None
            or mujoco.get_mjcb_passive() is not None
            or env._pre_physics_step_hooks != [driver.pre_physics_step, self._observe]
            or env._post_integration_refresh_hooks != [driver.post_integration_refresh]
            or env._post_physics_step_hooks
            != [driver.post_physics_step, env._record_post_physics_metrics, env._update_imu_provider, self._observe]
        ):
            raise ValueError("native bridge forecast requires Euler and the standard achieved-delta OSC callbacks")
        return certified_cpu_forecast(env, self.binding, steps, self.epoch)

    def _pose(self, part):
        body = self.env.body_ids[part]
        return self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()

    def _table_pose_world(self):
        return self.data.site_xpos[self.table_site].copy(), self.data.xmat[self.env.table_body_id].reshape(3, 3).copy()

    def _twist(self, body, point):
        w, v = np.split(body_origin_twist(self.model, self.data, body), 2)
        return np.r_[v + np.cross(w, point - self.data.xpos[body]), w]

    def _servo(self, point, frame, grip, twist=None, acceleration=None):
        xyz = point - self._eef()
        turn = Rotation.from_matrix(frame @ self._eef_rotation().T).as_rotvec()
        if twist is not None:
            if acceleration is None:
                acceleration = (
                    np.zeros(6) if self.previous_twist is None else (twist - self.previous_twist) / self.control_dt
                )
                twist_gain = self.lead + self.control_dt / 2
            else:
                twist_gain = self.lead
            effort = twist_gain * twist + np.clip(acceleration, -8, 8) / self.controller.kp
            xyz += effort[:3]
            turn += effort[3:]
        self.previous_twist = twist
        if grip > 0 and self.hold_width is not None and (self.active != "arch" or self.env.arch_grasped):
            target_width = float(np.abs(self.data.ctrl[self.binding.finger_actuators]).sum())
            grip = 1 if target_width > self.hold_width + self.jaw_step / 2 else 0
        self.orientation, self.grip = frame, grip
        return self.motion.mapper.action(xyz, turn, grip, rotation_limit=1.0)

    def _support_servo(self, point, frame, grip, twist):
        """Follow prescribed deck motion while reading the supports live."""
        use_feedforward = (
            self.active == "arch"
            if self.precise_base_placement
            else self.recovery_feedforward and self.recovering_bridge
        )
        if not use_feedforward:
            return self._servo(point, frame, grip, twist)
        now = float(self.data.time)
        _, table = self._table_pose_world()
        sample = self.env.deck_driver.trajectory.evaluate(np.array([now, now + self.control_dt / 2]))
        delta = table @ (sample.q[1, :3] - sample.q[0, :3])
        tuned_twist = twist.copy()
        tuned_twist[:3] += table @ (sample.qdot[1, :3] - sample.qdot[0, :3])
        acceleration = np.r_[table @ sample.qdd[1, :3], np.zeros(3)]
        return self._servo(point + delta, frame, grip, tuned_twist, acceleration)

    def _grasp_pose(self, position, rotation, wrist):
        if self.active == "arch":
            closing, up = rotation[:, 1], rotation[:, 2]
            centre = position + (ARCH_HEIGHT - 0.012) * up
        else:
            up = rotation @ self.cube_up
            closing = rotation @ self.cube_closing
            centre = position + 0.008 * up
        frame = tool_frame(closing, -up, wrist)
        return centre - frame @ self.pad_offset, frame

    def _push_pose(self, position, rotation, table, wrist):
        direction = table[:, :2] @ self.push_direction
        up = table[:, 2]
        frame = tool_frame(np.cross(up, direction), -up, wrist)
        # The pusher moves through the cube's centreline, which intersects a face before the projected silhouette.
        extent = HALF / np.max(np.abs(rotation.T @ direction)) + self.pad_half_length
        point = position - direction * extent - 0.004 * up - frame @ self.pad_offset
        return point + 0.002 * direction, frame

    @property
    def pad_half_length(self):
        return float(self.model.geom_size[self.pads[0], 0])

    def _contact_pose(self, position, rotation, table, wrist, push):
        if not push:
            return self._grasp_pose(position, rotation, wrist)
        return self._push_pose(position, rotation, table, wrist)

    def _target(self, wrist, push):
        position, rotation = self._pose(self.active)
        _, table = self._table_pose_world()
        return self._contact_pose(position, rotation, table, wrist, push)

    def _late_arch_recovery(self):
        return (
            self.active == "arch"
            and self.recovering_bridge
            and not self.precise_base_placement
            and (self.env.horizon - self.env.timestep) * self.control_dt <= 7.0
        )

    def _travel_steps(self, start, wrist, point, frame, minimum):
        angle = Rotation.from_matrix(frame @ wrist.T).magnitude()
        speed, turn_rate = (0.36, 2.5) if self.short_transit or self._late_arch_recovery() else (0.27, 2.1)
        duration = max(minimum, 1.875 * np.linalg.norm(point - start) / speed, 1.875 * angle / turn_rate)
        return int(np.ceil(duration / self.control_dt))

    def _travel(self, target, grip, minimum=0.55):
        """Blend to a moving waypoint while leaving adequate tool clearance."""
        start, wrist = self._eef(), self._eef_rotation()
        point, frame, _ = target()
        count = self._travel_steps(start, wrist, point, frame, minimum)
        for i in range(count):
            point, frame, twist = target()
            u, du, _ = blend(i * self.control_dt, count * self.control_dt)
            turn = Rotation.from_matrix(frame @ wrist.T).as_rotvec()
            yield self._servo(
                start + u * (point - start),
                Rotation.from_rotvec(u * turn).as_matrix() @ wrist,
                grip,
                np.r_[du * (point - start), du * turn] + u * twist,
            )

    def _hover(self, wrist, push, clearance):
        part = self.env.body_ids[self.active]
        point, frame = self._target(wrist, push)
        point = point - clearance * frame[:, 2]
        if push:
            _, table = self._table_pose_world()
            point -= 0.026 * (table[:, :2] @ self.push_direction)
        return point, frame, self._twist(part, point)

    def _select(self, future, wrist, push):
        rejected = dict(horizon=0, reach_speed=0, action_budget=0, ik=0)
        self.trace[-1]["rejected_candidates"] = rejected
        dt = self.control_dt
        idx = self.parts.index(self.active)
        poses = [
            self._contact_pose(p[idx], r[idx], r[2], wrist, push) for p, r in zip(future.positions, future.rotations)
        ]
        if len(poses) < 6:
            rejected["horizon"] = 1
            return None
        points, frames = map(np.asarray, zip(*poses))
        start, start_frame = self._eef(), self._eef_rotation()
        close_steps = max(2, int(np.ceil((0.08 - ARCH_DEPTH) / self.jaw_step)) + 1)
        min_steps = max(close_steps + 1, round(0.35 / dt))
        # Keep following the same passive trajectory while the pads finish closing after arrival.
        settle_steps = round((0.10 if push else 0.20) / dt)
        limit = len(poses)
        if push:
            limit = self._push_window_end(future)
            if limit < len(poses):
                rejected["push_window"] = len(poses) - limit
        rank = sorted(
            range(min_steps, limit),
            key=lambda end: np.linalg.norm(np.diff(points[end - 3 : end + 1], axis=0), axis=1).mean()
            + 0.004 * (end * dt),
        )
        if not rank:
            rejected["horizon"] = 1
            return None
        ik = _ArmKinematics(self.env)
        for end in rank:
            duration = end * dt
            if np.linalg.norm(points[end] - start) > duration * 0.22:
                rejected["reach_speed"] += 1
                continue
            final = min(end + settle_steps, limit - 1)
            path, rotations = [], []
            initial_turn = Rotation.from_matrix(start_frame @ frames[0].T).as_rotvec()
            for i in range(final + 1):
                u, _, _ = blend(i * dt, duration)
                path.append(points[i] + (1 - u) * (start - points[0]))
                rotations.append(Rotation.from_rotvec((1 - u) * initial_turn).as_matrix() @ frames[i])
            plan = ContactPlan(
                future.times[: final + 1],
                path,
                rotations,
                None if push else future.times[end - close_steps],
                future.source_hash,
            )
            if np.max(np.abs(plan.twists * self.lead / self.state.action_scale)) > 0.97:
                rejected["action_budget"] += 1
                continue
            check = zip(plan.positions[1::2], plan.rotations[1::2])
            margin = ik.path_margin([*check, (plan.positions[-1], plan.rotations[-1])], minimum_margin=0.018)
            if np.isfinite(margin):
                self.controller.initial_joint = ik.end_joints.copy()
                self.trace.append(
                    dict(
                        event="plan",
                        part=self.active,
                        epoch=self.epoch,
                        arrival_s=float(future.times[end]),
                        contact_s=plan.contact_time_s,
                        close_s=plan.close_at_s,
                        joint_margin_rad=float(margin),
                    )
                )
                return plan
            rejected["ik"] += 1
        return None

    def _frame_matches(self, future, now):
        index = round((now - future.times[0]) / self.control_dt)
        if future.epoch != self.epoch or not 0 <= index < len(future.times) or abs(now - future.times[index]) > 6e-6:
            return False
        ids = self.binding.body_ids
        p, r = pose_replay_error(
            future.positions[index], future.rotations[index], self.data.xpos[ids], self.data.xmat[ids].reshape(-1, 3, 3)
        )
        # Small backend solver variation is tolerable within the pad approach corridor.
        return p <= 0.002 and r <= 0.025

    def _jaw_command(self, point, frame):
        offset = frame.T @ (self._eef() - point)
        if abs(offset[0]) < 0.012 and abs(offset[1]) < 0.016 and abs(offset[2]) < 0.015:
            return 1
        width = float(np.abs(self.data.ctrl[self.binding.finger_actuators]).sum())
        minimum = 2 * (0.026 + abs(offset[0]))
        return -1 if width < minimum else float(width - self.jaw_step > minimum)

    def _intercept(self, wrist, push, *, switch_to_push=False):
        travel_grip = 1 if push else -1
        if self.active == "movable" and not push:
            _, rotation = self._pose(self.active)
            vertical = int(np.argmax(np.abs(rotation[2])))
            self.cube_up = np.eye(3)[vertical] * np.sign(rotation[2, vertical])
            closing = np.abs(wrist[:, 0] @ rotation)
            closing[vertical] = -1
            self.cube_closing = np.eye(3)[np.argmax(closing)]
        self.transition("hover", part=self.active, push=push)
        for clearance in (0.10, 0.046):
            if push:
                self._aim_push()
            minimum = 0.25 if push else (0.30 if self._late_arch_recovery() else 0.55)
            for action in self._travel(lambda: self._hover(wrist, push, clearance), travel_grip, minimum=minimum):
                if self.gate != "free" or (push and not self._can_push_back()):
                    return False
                yield action
        if self.gate != "free" or (push and not self._can_push_back()):
            return False
        if not push and (self.active == "arch" or switch_to_push) and self._should_recover_base():
            return False
        self.transition("intercept", part=self.active, push=push)
        while self.gate == "free" and self.query_count < 5:
            if push:
                self._aim_push()
            if self.push_probe is not None and self.push_probe[0] == self.data.time:
                future = self.push_probe[1]
                self.trace[-1]["reused_push_forecast"] = True
            else:
                future = self.forecast()
            if (
                self.active == "arch"
                and self.recovery_feedforward
                and self.recovering_bridge
                and not self.precise_base_placement
                and not self.preview_recovery_used
                and future.times[-1] - future.times[0] >= self.horizon_s - self.control_dt / 2
            ):
                offsets = self._forecast_base_com(future)[:, :2] - self.base_target
                tail = round(0.20 / self.control_dt) + 1
                if len(offsets) >= tail and np.all(
                    np.max(np.abs(offsets[-tail:]), axis=1) > REFERENCE_HALF_M + REFERENCE_EPS_M
                ):
                    self.preview_recovery_used = self.preview_requests_base = True
                    self.trace[-1]["miss"] = "base_outside_reference_at_approach"
                    self._clear_contact_plan()
                    return False
            self._contact_prediction = future
            self.contact_plan = self._select(future, wrist, push)
            hover_clearance = 0.046
            if self.contact_plan is None:
                selection = self.trace[-1]
                selection["miss"] = "no_feasible_approach"
                if (
                    self.active == "arch"
                    and self.recovering_bridge
                    and not self.precise_base_placement
                    and selection["rejected_candidates"]["ik"] > 0
                ):
                    hover_clearance = 0.030
            committed = self.contact_plan is not None
            while self.contact_plan is not None:
                if push and not self._can_push_back():
                    self._clear_contact_plan()
                    return False
                now = float(self.data.time)
                plan = self.contact_plan
                if now > plan.contact_time_s + 6e-6 or not self._frame_matches(future, now):
                    self.trace.append(dict(event="plan_missed", time_s=now, part=self.active, epoch=self.epoch))
                    self._clear_contact_plan()
                    break
                point, frame, twist, acceleration = plan.sample(now + self.control_dt / 2)
                grip = travel_grip
                if not push and now >= plan.close_at_s - 6e-6:
                    grip = self._jaw_command(point, frame)
                yield self._servo(point, frame, grip, twist, acceleration)
            if self.gate == "contact":
                return committed
            self._clear_contact_plan()
            for action in self._travel(lambda: self._hover(wrist, push, hover_clearance), travel_grip, minimum=0.25):
                if self.gate != "free":
                    if committed and not push:
                        point, frame = self._target(wrist, False)
                        offset = frame.T @ (self._eef() - point)
                        if np.all(np.abs(offset) <= GRASP_CAPTURE_CORRIDOR_M):
                            self.trace.append(
                                dict(event="late_grasp_contact", part=self.active, time_s=float(self.data.time))
                            )
                            return True
                    return False
                if push and not self._can_push_back():
                    return False
                yield action
        return False

    def _pinched(self):
        geoms = self.env.geom_ids[self.active]
        pads = set()
        for contact in self.data.contact[: self.data.ncon]:
            a, b = map(int, contact.geom)
            if contact.dist < 0.0005 and contact.efc_address >= 0:
                if a in geoms and b in self.pads:
                    pads.add(b)
                if b in geoms and a in self.pads:
                    pads.add(a)
        return len(pads) == 2

    def _arch_wrist(self, wrist):
        position, rotation = self._pose("arch")
        _, frame = self._grasp_pose(position, rotation, wrist)
        ik = _ArmKinematics(self.env)
        candidates = (frame, frame @ np.diag([-1, -1, 1]))
        if self.retry_arch_wrist:
            candidates = candidates[::-1]
        for candidate in candidates:
            point, grasp = self._grasp_pose(position, rotation, candidate)
            poses = [(point - height * grasp[:, 2], grasp) for height in (0.10, 0.046, 0.0)]
            margin = ik.path_margin(poses, minimum_margin=0.025)
            if np.isfinite(margin):
                if candidate is not frame:
                    self.controller.initial_joint = ik.end_joints.copy()
                    self.trace.append(dict(event="alternate_arch_wrist", time_s=float(self.data.time)))
                return grasp
        return frame

    def _grasp(self, wrist, *, switch_to_push=False):
        self.hold_width = None
        if self.active == "arch":
            wrist = self._arch_wrist(wrist)
        if not (yield from self._intercept(wrist, False, switch_to_push=switch_to_push)):
            return False
        self.transition("pinch", part=self.active)
        body = self.env.body_ids[self.active]
        for _ in range(round(0.85 / self.control_dt)):
            point, frame = self._target(wrist, False)
            if self._pinched():
                self.hold_width = max(0.0, self.state.opening() - 0.022)
                return True
            grip = self._jaw_command(point, frame)
            if self.active == "arch" and self.recovery_feedforward and not self.precise_base_placement and grip < 0:
                offset = frame.T @ (self._eef() - point)
                if np.any(np.abs(offset) > GRASP_CAPTURE_CORRIDOR_M):
                    self.retry_arch_wrist = True
                    self.trace.append(dict(event="arch_left_grasp_corridor", time_s=float(self.data.time)))
                    return False
            support_twist = self._twist(self.env.table_body_id, point)
            twist = self._twist(body, point)
            twist = support_twist + np.clip(twist - support_twist, -0.06, 0.06)
            yield self._servo(point, frame, grip, twist)
        return False

    def _retreat(self, rise=0.11, *, follow_table=False):
        self.hold_width = None
        self.transition("retreat", part=self.active)
        late = self._late_arch_recovery()
        if late:
            rise = min(rise, 0.085)
        point, frame = self._eef() + [0, 0, rise], self._eef_rotation()
        if follow_table:
            top, table = self._table_pose_world()
            offset = table.T @ (self._eef() - top)
            orientation = table.T @ frame
            duration = 0.60 if self.short_transit or late else 0.8
            for i in range(round(duration / self.control_dt)):
                top, table = self._table_pose_world()
                u, du, _ = blend(i * self.control_dt, duration)
                point = top + table @ (offset + [0, 0, rise * u])
                twist = self._twist(self.env.table_body_id, point)
                twist[:3] += table[:, 2] * (rise * du)
                yield self._support_servo(point, table @ orientation, -1, twist)
            return
        yield from self._travel(lambda: (point, frame, np.zeros(6)), -1, minimum=0.35 if late else 0.55)

    def _complete_separation(self):
        if self.grip < 0 and self._rearm():
            return True
        if self.grip >= 0 and self.phase == "seat":
            # Open in the table frame so a moving cube does not catch a departing jaw.
            top, table = self._table_pose_world()
            offset = table.T @ (self._eef() - top)
            orientation = table.T @ self._eef_rotation()
            self.transition("unload_base", part="movable")
            for _ in range(round(0.35 / self.control_dt)):
                top, table = self._table_pose_world()
                point = top + table @ offset
                yield self._servo(point, table @ orientation, -1, self._twist(self.env.table_body_id, point))
        yield from self._retreat()
        return self._rearm()

    def _aim_push(self):
        local, _ = self.env.table_pose("movable")
        delta = target_xy(self.env.task_state) - local[:2]
        length = np.linalg.norm(delta)
        self.push_direction = delta / length if length > 0.002 else np.array([0.0, -1.0])

    def _push(self):
        wrist = self._eef_rotation()
        distance = float(np.linalg.norm(self._base_com()[:2] - self.base_target))
        self.trace.append(dict(event="push_attempt", time_s=float(self.data.time), distance_m=distance))
        if not (yield from self._intercept(wrist, True)):
            reason = "no_intercept"
        elif not self.first_influence_is_push:
            reason = "contact_outside_push_pair"
        elif not self._push_back_clear():
            reason = "outside_recovery_window"
        else:
            reason = None
        if reason is not None:
            self.trace.append(dict(event="push_cancelled", time_s=float(self.data.time), reason=reason))
            self.push_zone_since_s = None
            return False
        self.push_blocked = False
        self.transition("push", part=self.active)
        for _ in range(round(1.2 / self.control_dt)):
            if self.push_blocked or self.binding.collateral_contact(self.data):
                self.trace.append(dict(event="push_support_contact", time_s=float(self.data.time)))
                break
            local, _ = self.env.table_pose("movable")
            error = target_xy(self.env.task_state) - local[:2]
            remaining = error @ self.push_direction
            if self.env._base_interacted and (np.linalg.norm(error) < 0.009 or remaining < -0.005):
                break
            point, frame = self._target(wrist, True)
            direction = self._table_pose_world()[1][:, :2] @ self.push_direction
            point += 0.005 * direction
            yield self._servo(point, frame, 1, self._twist(self.env.table_body_id, point))

        # Unload the side face before opening the jaws near the moved cube.
        top, table = self._table_pose_world()
        tool_local = table.T @ (self._eef() - top)
        local_frame = table.T @ self._eef_rotation()
        for i in range(round(0.30 / self.control_dt)):
            top, table = self._table_pose_world()
            u, du, _ = blend((i + 1) * self.control_dt, 0.30)
            outward = table @ np.r_[-0.019 * self.push_direction, 0.045]
            point = top + table @ tool_local + u * outward
            twist = self._twist(self.env.table_body_id, point)
            twist[:3] += du * outward
            yield self._servo(point, table @ local_frame, 1, twist)
        yield from self._retreat(0.065)
        return self.env.base_adjusted and self._base_close_to_target()

    def _base_close_to_target(self):
        local, _ = self.env.table_pose("movable")
        return np.linalg.norm(target_xy(self.env.task_state) - local[:2]) <= 0.024

    def _seat_pose(self, symmetry):
        top, table = self._table_pose_world()
        up = table[:, 2]
        if self.active == "movable":
            p = top + table @ np.r_[target_xy(self.env.task_state), HALF]
            yaw = target_yaw(self.env.task_state) + symmetry * np.pi / 2
            r = table @ Rotation.from_euler("z", yaw).as_matrix()
        else:
            fixed, fr = self._pose("fixed")
            base, br = self._pose("movable")
            left, right = fixed + HALF * fr[:, 2], base + HALF * br[:, 2]
            direction = right - left
            # The arch can use either foot on the fixed base.
            x = direction / np.linalg.norm(direction)
            x *= 1 if symmetry == 0 else -1
            y = np.cross(up, x)
            y /= np.linalg.norm(y)
            r = np.column_stack((x, y, np.cross(x, y)))
            p = (left + right) / 2
        return p, r

    def _place(self, *, recover_base=False):
        part = self.active
        self.transition("lift", part=part)
        rise = 0.095 if (self.short_transit and part == "arch") or self._late_arch_recovery() else 0.13
        point, wrist = self._eef() + [0, 0, rise], self._eef_rotation()
        yield from self._travel(lambda: (point, wrist, np.zeros(6)), 1)
        pos, rot = self._pose(part)
        if not self._pinched() or (part == "arch" and not self.env.arch_grasped):
            return False
        local = rot.T @ (self._eef() - pos)
        attach = rot.T @ self._eef_rotation()
        symmetries = range(4 if part == "movable" else 2)
        watch_base = recover_base and not self.parked_arch
        result = yield from self._set_down(
            self._seat_pose, local, attach, rot, symmetries, watch_base=watch_base, on_bases=part == "arch"
        )
        if result == "base_drift":
            self.recovering_bridge = True
            if (yield from self._park_arch(local, attach, rot)):
                yield from self._recenter_cube()
        return result == "placed"

    def _base_in_reference(self):
        return self.env.get_metrics()["success"]["subconditions"]["movable_com_in_reference"]

    def _base_has_landing_margin(self):
        # The quiet-table margin is less informative during strong translation.
        return self.recovery_feedforward or (
            np.max(np.abs(self._base_com()[:2] - self.base_target)) <= REFERENCE_HALF_M - LANDING_MARGIN_M
        )

    def _set_down(self, seat_pose, local, attach, reference, symmetries, *, watch_base=False, on_bases=False):
        part = self.active
        ranked = sorted(
            symmetries,
            key=lambda i: -np.trace(seat_pose(i)[1] @ reference.T),
        )

        def goal(clearance, symmetry):
            pos, rot = seat_pose(symmetry)
            dest = pos + rot @ local + clearance * rot[:, 2]
            return dest, rot @ attach, self._twist(self.env.table_body_id, dest)

        late = self._late_arch_recovery()
        overhead = 0.045 if late else (0.060 if self.short_transit and part == "arch" else 0.085)
        ik = _ArmKinematics(self.env)
        for symmetry in ranked:
            hover, frame, _ = goal(overhead, symmetry)
            seat, seat_frame, _ = goal(0.0, symmetry)
            if np.isfinite(ik.path_margin([(hover, frame), (seat, seat_frame)], minimum_margin=0.015)):
                break
        else:
            self.trace.append(dict(event="unreachable_seat", part=part, time_s=float(self.data.time)))
            return "unreachable"
        self.controller.initial_joint = ik.end_joints.copy()

        self.transition("carry", part=part, symmetry=symmetry)
        yield from self._travel(lambda: goal(overhead, symmetry), 1)
        if not self._pinched():
            return False
        if watch_base and not self._base_in_reference():
            # Wait above the supports for a brief excursion to settle before parking the arch.
            normal_wait = round(0.30 / self.control_dt)
            extend_wait = self.recovery_feedforward and not self.precise_base_placement
            max_wait = round(1.05 / self.control_dt) if extend_wait else normal_wait
            for tick in range(max_wait):
                if tick == normal_wait:
                    if not self._in_push_zone(self._base_com()):
                        return "base_drift"
                    self.recovering_bridge = True
                point, frame, twist = goal(overhead, symmetry)
                yield self._support_servo(point, frame, 1, twist)
                if not self._pinched():
                    return False
                if self._base_in_reference():
                    break
            else:
                return "base_drift"
        self.transition("seat", part=part)
        seat_steps = round((1.35 if late else 1.8) / self.control_dt)
        settle_steps = round(0.25 / self.control_dt)
        release_at = None
        for i in range(seat_steps):
            u, _, _ = blend(i * self.control_dt, 0.45 if late else 0.65)
            target, frame, twist = goal(overhead * (1 - u) - 0.001 * u, symmetry)
            pos, rot = self._pose(part)
            desired, seat_frame = seat_pose(symmetry)
            d = desired - pos
            up = seat_frame[:, 2]
            gap = -d @ up
            lateral = np.linalg.norm(d + gap * up)
            pinched = self._pinched()
            if i > 6 and gap < 0.003 and lateral < 0.012:
                # Seating can unload a jaw before both feet settle. Late retries keep the short retreat.
                if (
                    not on_bases
                    or not self.recovery_feedforward
                    or self.precise_base_placement
                    or (not late and not pinched)
                    or i + 1 == seat_steps
                    or (release_at is not None and i >= release_at)
                ):
                    break
                if self.env.get_metrics()["diagnostics"]["arch_bottom_on_both_bases"]:
                    break
                if release_at is None:
                    acceleration = self.env.deck_driver.trajectory.evaluate(float(self.data.time)).qdd
                    normal = max(0.0, np.linalg.norm(self.model.opt.gravity) + acceleration[2])
                    if np.linalg.norm(acceleration[:2]) > TARGET_SURFACE_SLIDING_MU * normal:
                        break
                    release_at = i + settle_steps
            # Compensate small shifts inside the pinch without pressing the hand down through the object.
            hand_error = self._eef() - (pos + rot @ local)
            correction = np.clip(hand_error, -0.008, 0.008)
            if late and on_bases:
                correction += up * (np.clip(hand_error @ up, -0.020, 0.020) - correction @ up)
            target += correction
            if not pinched:
                return False
            yield self._support_servo(target, frame, 1, twist)
        else:
            return False
        if watch_base and not self._base_in_reference() and self._pinched():
            return "base_drift"
        self.hold_width = None
        self.transition("release", part=part, gap_m=float(gap), lateral_m=float(lateral))
        for i in range(round(0.40 / self.control_dt)):
            target, frame, twist = goal(0.002 + max(0, i - 3) * 0.004, symmetry)
            if on_bases and not self.recovery_feedforward and i <= 3:
                # Dampen upward drag from the opening jaws until the planned rise starts.
                _, table = self._table_pose_world()
                up = table[:, 2]
                lift = (self._pose(part)[0] - seat_pose(symmetry)[0]) @ up
                target -= 0.5 * np.clip(lift, 0.0, 0.020) * up
            yield self._support_servo(target, frame, -1, twist)
        # While the open fingers clear the part, follow the vibrating support.
        yield from self._retreat(follow_table=True)
        return "placed"

    def _park_arch(self, local, attach, reference):
        """Set the held arch down beside the bridge so the gripper can recover its base."""
        target = target_xy(self.env.task_state)
        nominal = np.asarray(self.env.task_state["arch_xy_m"])
        candidates = [target + [0.07, 0.13], nominal, np.array([0.015, 0.145])]
        positions = np.array([self.env.table_pose(name)[0][:2] for name in ("fixed", "movable")])
        free = [xy for xy in candidates if np.min(np.linalg.norm(positions - xy, axis=1)) >= ARCH_BASE_CLEARANCE_M]
        if not free:
            return False
        arch, _ = self.env.table_pose("arch")
        yaw = self.env.task_state["arch_yaw_rad"]
        self.parked_arch = True
        self.transition("park_arch", part="arch")
        if arch[2] < 0.085:
            high, wrist = self._eef() + [0, 0, 0.065], self._eef_rotation()
            yield from self._travel(lambda: (high, wrist, np.zeros(6)), 1)
            if not self._pinched():
                return False

        def parking_pose(symmetry):
            top, table = self._table_pose_world()
            rotation = table @ Rotation.from_euler("z", yaw + symmetry * np.pi).as_matrix()
            return top + table @ np.r_[xy, 0.0], rotation

        for xy in sorted(free, key=lambda p: np.linalg.norm(p - arch[:2])):
            result = yield from self._set_down(parking_pose, local, attach, reference, range(2))
            if result != "unreachable":
                return result == "placed"
        return False

    def _adjust_cube(self):
        if not self._push_window_ready():
            held = yield from self._grasp(self._eef_rotation(), switch_to_push=True)
            if held:
                return (yield from self._place())
            if not self._should_recover_base():
                return False
        if (yield from self._push()):
            return True
        if self.gate != "free" and not (yield from self._complete_separation()):
            return False
        if self.env.base_adjusted and self._base_in_reference():
            return True
        held = yield from self._grasp(self._eef_rotation())
        return held and (yield from self._place())

    def _recenter_cube(self):
        if not self._rearm():
            return False
        self.active = "movable"
        try:
            placed = yield from self._adjust_cube()
            return placed and self._rearm() and self._base_in_reference()
        finally:
            self.active = "arch"

    def _arch_grasp(self):
        self.preview_requests_base = False
        held = yield from self._grasp(self._eef_rotation())
        # The placement stage checks the supports again after lifting the held arch clear.
        if held or not (self.preview_requests_base or self._should_recover_base()):
            return held
        if not (yield from self._recenter_cube()):
            return False
        return (yield from self._grasp(self._eef_rotation()))

    def _run(self):
        for attempt in range(3):
            placed = yield from self._adjust_cube()
            if self.env.base_adjusted and self._base_in_reference() and (placed or self.grip < 0 or attempt == 2):
                if not (yield from self._complete_separation()):
                    self.abort("base_not_separated")
                    return
                if self._base_in_reference() and (attempt == 2 or self._base_has_landing_margin()):
                    break
                if attempt < 2:
                    continue
            if attempt == 2:
                self.abort("base_adjustment_failed")
                return
            inside_since = None
            for action in self._retreat():
                if not self._base_in_reference():
                    inside_since = None
                elif inside_since is None:
                    inside_since = self.data.time
                yield action
            if not self._rearm():
                self.abort("base_retry_not_separated")
                return
            if (
                self.env.base_adjusted
                and (
                    not self.recovery_feedforward
                    or self.precise_base_placement
                    or (inside_since is not None and self.data.time - inside_since >= HOLD_S - 1e-9)
                )
                and self._base_in_reference()
                and self._base_has_landing_margin()
            ):
                break
        self.active = "arch"
        for attempt in range(5):
            held = yield from self._arch_grasp()
            placed = held and (yield from self._place(recover_base=attempt in (0, 1, 3)))
            if placed:
                self.transition("verify_support", part=self.active)
                for _ in range(round(HOLD_S / self.control_dt)):
                    if self.env.get_metrics()["success"]["currently_passed"]:
                        break
                    yield self._servo(self._eef(), self._eef_rotation(), -1)
                if self.env.get_metrics()["success"]["currently_passed"]:
                    self.verified = True
                    self.transition("done")
                    return
            if attempt == 4:
                self.abort("bridge_not_supported" if placed else "arch_grasp_or_seat_failed")
                return
            self.recovering_bridge = True
            if attempt == 2:
                self.retry_arch_wrist = self._base_in_reference()
                # A later disturbance can move a base after an earlier recovery succeeded.
                self.parked_arch = False
                self.trace.append(dict(event="retry_after_base_drift", part="arch", time_s=float(self.data.time)))
            if not placed and self.phase != "retreat":
                yield from self._retreat()
            if not self._rearm():
                self.abort("arch_retry_not_separated")
                return

    def _task_diagnostics(self):
        return {
            **super()._task_diagnostics(),
            "gate": self.gate,
            "epoch": self.epoch,
            "forecast_calls": self.forecast_calls,
        }


class MJWarpBridgeFutureOracle(BridgeFutureOracle):
    """Read live MJWarp state and invalidate from its substep contact audit."""

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _bind_contact_gate(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        self.device_forecaster = MJWarpForecaster(self.batch, self.binding, self.horizon_s)
        self.device_forecaster.permission = lambda: self.gate == "free"
        self.batch.interval_observer = self._observe_interval
        self._future_resources.callback(setattr, self.batch, "interval_observer", None)
        self._observe(float(self.data.time))

    def _passive_future(self, steps):
        self.device_forecaster.max_steps = steps
        return self.device_forecaster.forecast(epoch=self.epoch)

    def _observe_interval(self):
        history = self.batch.contact_history
        if np.any(history & 8) and self.phase == "push":
            self.push_blocked = True
        indices = np.flatnonzero(history & 2)
        if len(indices):
            start = (self.batch.policy_step - 1) * self.control_dt
            self._influence(
                start + (indices[0] + 1) * self.batch.dt,
                start + (indices[-1] + 1) * self.batch.dt,
                push_contact=bool(history[indices[0]] & 4),
            )
