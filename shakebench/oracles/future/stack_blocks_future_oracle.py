"""Time a side-face pinch on a passive cube, then seat it on its measured support."""

import hashlib
import pickle
from collections import Counter

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.oracles.future.arrival import Segment, blend
from shakebench.oracles.future.base import ContactPlan, ShakeBenchFutureOracle
from shakebench.oracles.future.passive import (
    PassiveBinding,
    PassiveForecast,
    PassiveWorld,
    body_origin_twist,
    capture_passive_state,
    integration_state,
)
from shakebench.oracles.future.replay import (
    REPLAY_POSITION_TOLERANCE_M,
    REPLAY_ROTATION_TOLERANCE_RAD,
    REPLAY_TIME_TOLERANCE_S,
    common_replay_prefix,
    pose_replay_error,
)
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.kinematics import _ArmKinematics


def grasp_frame(cube, wrist):
    """Choose the cube face facing up and the closest equivalent side-face pinch."""
    vertical = int(np.argmax(np.abs(cube[2])))
    down = -np.sign(cube[2, vertical]) * cube[:, vertical]
    sides = np.delete(cube, vertical, axis=1)
    axis = sides[:, np.argmax(np.abs(wrist[:, 0] @ sides))]
    closing = axis if wrist[:, 0] @ axis >= 0 else -axis
    return np.column_stack((closing, np.cross(down, closing), down))


class StackBlocksFutureOracle(ShakeBenchFutureOracle, ShakeBenchOracle):
    """Forecast-timed pickups with live placement on the table or the supporting cube."""

    require_control_step = True
    opening_forecast_s = 4.5

    def _initialize_task(self):
        super()._initialize_task()
        env, arm = self.env, self.controller
        self.model, self.data = env.sim.model._model, env.sim.data._data
        if (
            env.joint != "plain"
            or not env.lite_physics
            or env._post_integration_refresh_stride != 1
            or self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER
            or self.model.nplugin
            or arm.name != "OSC_POSE"
            or arm.input_type != "delta"
            or arm._goal_update_mode != "achieved"
            or arm.impedance_mode != "fixed"
            or arm.interpolator_pos
            or arm.interpolator_ori
        ):
            raise ValueError("Plain StackBlocks with native Euler and a fixed achieved-delta pose controller required")
        self.binding = PassiveBinding(env)
        context = env.get_policy_task_context()
        self.order = context["order"]
        self.half = context["block_half_m"]
        self.bodies = [env.block_body_ids[name] for name in self.order]
        self.binding.body_ids = self.bodies
        gripper = env.robots[0].gripper["right"]
        self.pads = [
            self.model.geom(gripper.important_geoms[key][0]).id for key in ("left_fingerpad", "right_fingerpad")
        ]
        local_pad = self._eef_rotation().T @ (self.data.geom_xpos[self.pads].mean(axis=0) - self._eef())
        # Seat the pads in the upper half of the side faces and leave room below for the support.
        self.site_rise = self.half * 0.94 + local_pad[2]
        self.open_width = 2 * float(np.max(np.abs(self.model.actuator_ctrlrange[self.binding.finger_actuators])))
        self.closing_rate = self.open_width * gripper.speed / (2 * self.control_dt)
        self.hold_width = None
        self.forecast_calls = self.epoch = 0
        self.gate = "free"
        self.queried = False
        self.last_influence = -np.inf
        self.last_time = float(self.data.time)
        self.forecast_log, self.plans, self.contact_log = [], [], []
        self.last_trace = {}
        names = gripper.important_geoms
        self.fingers = {self.model.geom(n).id for side in ("left_finger", "right_finger") for n in names[side]}
        self.palm = self.model.geom(f"{gripper.naming_prefix}hand_collision").id
        self.active = 1
        self._observe_physics(self._observe)
        self._observe(float(self.data.time))

    def _observe(self, time_s, policy_step=False):
        if self.binding.contact(self.data):
            self.last_influence = float(time_s)
            if self.gate == "free":
                self._clear_contact_plan()
                self.gate = "contact"
                block = self.order[self.active]
                touched = self.state.touching_geoms(self.env.block_geom_ids[block], self.fingers)
                self.contact_log.append(
                    dict(epoch=self.epoch, time_s=float(time_s), block=block, finger_on_target=bool(touched))
                )

    def _check_clock(self):
        data = self.env.sim.data._data
        if data is not self.data or data.time + REPLAY_TIME_TOLERANCE_S < self.last_time:
            self.reset()
        self.last_time = float(data.time)

    def _prepare_action(self, observation, *, time_s):
        self._check_clock()
        super()._prepare_action(observation, time_s=time_s)

    def _rearm_after_release(self):
        if (
            self.binding.contact(self.data)
            or self.data.time - self.last_influence < 2 * self.control_dt
            or self.state.opening() < 2 * self.half + 0.01
        ):
            raise RuntimeError("next grasp requires open jaws and sustained physical separation")
        self.epoch += 1
        self.gate, self.queried = "free", False

    def _fingerprint(self):
        arm = {k: v for k, v in vars(self.controller).items() if k != "sim"}
        env = self.env
        source = (
            arm,
            env.robots[0].gripper["right"].current_action,
            env._physics_step_index,
            env.timestep,
            env.cur_time,
            env.table_imu_provider,
            env.rng,
            env.deck_driver.trajectory.to_dict(),
            env.deck_driver.config,
            env._history,
            env._conditions,
            env._diagnostics,
            env._stage,
            env._candidate_since,
            env._success,
            env._last_metric_time,
            env._force_sum,
            env._force_ticks,
            env._seat_gaps,
            env._last_diagnostic_time,
            env.deck_driver._pending_command,
        )
        digest = hashlib.sha256(integration_state(self.model, self.data).tobytes())
        digest.update(pickle.dumps(source, protocol=5))
        for values in (
            self.model.body_mass,
            self.model.body_inertia,
            self.model.pair_friction,
            self.model.pair_solref,
            self.model.qpos_spring,
        ):
            digest.update(values.tobytes())
        return digest.hexdigest()

    def _replay(self, snapshot, steps, source):
        shadow = PassiveWorld(snapshot, self.binding)
        times, positions, rotations, joints, speeds = [], [], [], [], []
        reason = "horizon"
        for tick in range(steps * self.env._control_steps + 1):
            if tick and not shadow.step():
                reason = "robot_influence"
                break
            if tick % self.env._control_steps == 0:
                data = shadow.data
                times.append(data.time)
                positions.append(data.xpos[self.binding.body_ids].copy())
                rotations.append(data.xmat[self.binding.body_ids].reshape(-1, 3, 3).copy())
                joints.append(data.qpos.copy())
                speeds.append(data.qvel.copy())
        return PassiveForecast(
            *(np.asarray(a) for a in (times, positions, rotations, joints, speeds)), source, self.epoch, reason
        )

    def forecast(self, control_steps, *, target_only=False, include_table=False):
        """Replay the scene twice, certifying the selected bodies and optionally their table frame."""
        self._require_open()
        self._check_clock()
        self._observe(self.data.time)
        if self.gate != "free" or self.queried:
            raise RuntimeError("future access forbidden after influence or this epoch's single query")
        if type(control_steps) is not int or not 1 <= control_steps <= 240:
            raise ValueError("forecast horizon must be 1 to 240 control steps")
        if self.env._physics_step_index % self.env._control_steps:
            raise ValueError("complete control boundary required")
        self.binding.body_ids = [self.bodies[self.active]] if target_only else self.bodies
        if include_table:
            self.binding.body_ids = [*self.binding.body_ids, self.worktable]
        future = self._passive_future(control_steps)
        self.queried = True
        self.forecast_calls += 1
        self.forecast_log.append(
            dict(
                epoch=self.epoch,
                time_s=float(future.times[0]),
                valid_until_s=float(future.times[-1]),
                stop_reason=future.stop_reason,
                source_hash=future.source_hash,
            )
        )
        return future

    def _passive_future(self, control_steps):
        # PassiveWorld reproduces this driver. Arbitrary force callbacks or moving robot bases
        # could couple the robot to a block even without a robot/scene contact pair.
        env, driver = self.env, self.env.deck_driver
        if (
            mujoco.get_mjcb_control() is not None
            or mujoco.get_mjcb_passive() is not None
            or env._pre_physics_step_hooks != [driver.pre_physics_step, self._observe]
            or env._post_integration_refresh_hooks != [driver.post_integration_refresh]
            or env._post_physics_step_hooks
            != [driver.post_physics_step, env._record_post_physics_metrics, env._update_imu_provider, self._observe]
        ):
            raise ValueError("passive forecast requires the native StackBlocks physics hooks")
        robot_base = self.model.body(env.robot_base_body_name).id
        while robot_base:
            if self.model.body_dofnum[robot_base] or self.model.body_mocapid[robot_base] >= 0:
                raise ValueError("passive forecast requires a fixed robot base")
            robot_base = self.model.body_parentid[robot_base]
        source = self._fingerprint()
        try:
            snapshot = capture_passive_state(self.env)
            return common_replay_prefix(
                self._replay(snapshot, control_steps, source), self._replay(snapshot, control_steps, source)
            )
        finally:
            if self._fingerprint() != source:
                raise RuntimeError("shadow rollout changed source state")

    def _matches_passive_frame(self, future, now):
        i = round((now - future.times[0]) / self.control_dt)
        if (
            future.epoch != self.epoch
            or not 0 <= i < len(future.times)
            or abs(now - future.times[i]) > REPLAY_TIME_TOLERANCE_S
        ):
            return False
        p, r = pose_replay_error(
            future.positions[i],
            future.rotations[i],
            self.data.xpos[self.binding.body_ids],
            self.data.xmat[self.binding.body_ids].reshape(-1, 3, 3),
        )
        return p <= REPLAY_POSITION_TOLERANCE_M and r <= REPLAY_ROTATION_TOLERANCE_RAD

    def _duration(self, displacement, *, minimum=0.55, speed=0.32):
        return (
            np.ceil(max(minimum, np.linalg.norm(displacement) * 1.875 / speed) * self.env.control_freq)
            / self.env.control_freq
        )

    def _select(self, future):
        target = self.data.xpos[self.bodies[self.active]]
        far_reach = 0.675 if self.active == 0 else 0.685
        may_stage = self.active == 1 or (self.active == 0 and self.epoch == 0)
        if may_stage and np.linalg.norm(target[:2] - self.base_world[:2]) > far_reach:
            # Bend the elbow before extending toward the far face with the open hand.
            plan = self._select_approach(future, staged=True)
            if plan is not None:
                self.plans[-1]["staged_approach"] = True
                return plan
            self.forecast_log[-1]["staged_rejected"] = self.forecast_log[-1].pop("rejected")
        return self._select_approach(future, staged=False)

    def _select_approach(self, future, *, staged):
        """Rank closing windows by lateral drift, then check the approach on the continuous IK branch."""
        dt = self.control_dt
        start, wrist = self._eef(), self._eef_rotation()
        target = self.binding.body_ids.index(self.bodies[self.active])
        positions = future.positions[:, target]
        rotations = future.rotations[:, target]
        close_steps = max(1, int(np.ceil((self.open_width - 2 * self.half) / (self.closing_rate * dt)))) + 1
        lower_steps = max(close_steps, round(0.65 / dt))
        hover = 2.8 * self.half
        rejected = Counter()
        feasible = []
        jaw_turns = Rotation.from_euler("z", [0, np.pi / 2, -np.pi / 2, np.pi]).as_matrix()
        for end in range(lower_steps + 2, len(positions) - 1):
            begin = end - lower_steps
            frame = grasp_frame(rotations[end], wrist)
            above = positions[begin] - frame[:, 2] * (hover + self.site_rise)
            duration = begin * dt
            if duration < self._duration(above - start):
                rejected["approach_budget"] += 1
                continue
            if staged:
                inward = self.base_world[:2] - above[:2]
                via = above + np.r_[0.09 * inward / max(np.linalg.norm(inward), 1e-9), 0.025]
                into_via = self._duration(via - start)
                out_of_via = self._duration(above - via)
            window = positions[end - close_steps : end + 2]
            for face, jaw_turn in enumerate(jaw_turns):
                rotation = frame if face == 0 else frame @ jaw_turn
                turn = Rotation.from_matrix(rotation @ wrist.T).magnitude()
                first = max(into_via, np.ceil(1.875 * turn / (1.5 * dt)) * dt) if staged else duration
                if 1.875 * turn > 1.5 * first or (staged and first + out_of_via > duration + 1e-9):
                    rejected["approach_budget"] += 1
                    continue
                lateral = np.ptp(window @ rotation[:, :2], axis=0)
                cost = np.linalg.norm(lateral) + 0.004 * end * dt
                feasible.append(
                    (
                        (face != 0, cost, turn if face else 0),
                        end,
                        begin,
                        above,
                        rotation,
                        face,
                        (via, first) if staged else None,
                    )
                )
        ik = _ArmKinematics(self.env)
        for _, end, begin, above, rotation, face, waypoint in sorted(feasible, key=lambda item: item[0]):
            initial = None
            if waypoint is not None:
                via, first = waypoint
                initial = Segment(future.times[0], first, start, via, wrist, rotation)
                approach = Segment(future.times[0] + first, begin * dt - first, via, above, rotation, rotation)
            else:
                approach = Segment(future.times[0], begin * dt, start, above, wrist, rotation)
            points, frames = [], []
            for i, clock in enumerate(future.times[: end + 1]):
                if i <= begin:
                    segment = initial if initial is not None and clock < approach.start_s else approach
                    p, r, *_ = segment.sample(clock)
                else:
                    u, *_ = blend((i - begin) * dt, lower_steps * dt)
                    p = positions[i] - (self.site_rise + (1 - u) * hover) * rotation[:, 2]
                    r = rotation
                points.append(p)
                frames.append(r)
            plan = ContactPlan(
                future.times[: end + 1], points, frames, future.times[end - close_steps], future.source_hash
            )
            # Endpoint IK alone misses excursions during the moving descent.
            poses = [(points[i], frames[i]) for i in range(1 if staged else begin, end, 2)]
            if self._accept_grasp(plan, [*poses, (points[end], frames[end])], ik, rejected, grasp_side=face):
                return plan
        self.forecast_log[-1]["rejected"] = dict(rejected)
        return None

    def _accept_grasp(self, plan, poses, ik, rejected, **details):
        lead = self.controller.kd / self.controller.kp + self.control_dt / 2
        if np.max(np.abs(plan.twists * lead / self.state.action_scale)) > 1.1:
            rejected["osc_budget"] += 1
            return False
        margin = ik.path_margin(poses, minimum_margin=0.025)
        if not np.isfinite(margin):
            rejected["ik"] += 1
            return False
        if not self._intercept_has_clearance(plan, ik):
            rejected["other_block_clearance"] += 1
            return False
        self.controller.initial_joint = ik.end_joints.copy()
        self.plans.append(
            dict(
                block=self.order[self.active],
                epoch=self.epoch,
                contact_s=plan.contact_time_s,
                close_s=float(plan.close_at_s),
                source_hash=plan.source_hash,
                joint_margin_rad=float(margin),
                rejected=dict(rejected),
                **details,
            )
        )
        return True

    def _intercept_has_clearance(self, plan, ik):
        """Reject close passes against non-target cubes before committing the wrist path."""
        future = self._contact_prediction
        if future is None:
            return True
        obstacles = [
            (index, body)
            for index, body in enumerate(self.binding.body_ids)
            if body in self.bodies and body != self.bodies[self.active]
        ]
        if not obstacles:
            return True
        start = int(np.searchsorted(future.times, plan.times[0]))
        samples = future.positions[start : start + len(plan.times), [index for index, _ in obstacles]]
        near = np.linalg.norm(samples - plan.positions[:, None], axis=-1) < 0.12
        if not near.any():
            return True
        tool_geoms = (*self.fingers, *self.pads, self.palm)
        open_jaws = self.open_width / 2 * np.sign(self.data.qpos[self.binding.finger_qpos])
        q = ik.rest.copy()
        for index, (point, rotation) in enumerate(zip(plan.positions, plan.rotations)):
            ik.data.qpos[:] = future.qpos[start + index]
            ik.data.qpos[self.binding.finger_qpos] = open_jaws
            q, converged = ik.solve(point, rotation, q)
            if not converged:
                return False
            if near[index].any():
                for close, (_, body) in zip(near[index], obstacles):
                    if not close:
                        continue
                    geoms = self.env.block_geom_ids[self.order[self.bodies.index(body)]]
                    if any(
                        mujoco.mj_geomDistance(self.model, ik.data, tool, other, 0.008, None) < 0.008
                        for tool in tool_geoms
                        for other in geoms
                    ):
                        return False
        return True

    def _approach_grip(self):
        """Keep room for the cube until both pads can overlap its side faces."""
        body = self.bodies[self.active]
        wrist = self._eef_rotation()
        offset = wrist.T @ (self.data.xpos[body] - self.data.geom_xpos[self.pads].mean(axis=0))
        extent = self.half * np.abs(wrist.T @ self.data.xmat[body].reshape(3, 3)).sum(axis=1)
        pad = self.pads[0]
        pad_extent = np.abs(wrist.T @ self.data.geom_xmat[pad].reshape(3, 3)) @ self.model.geom_size[pad]
        overlaps = np.all(np.abs(offset[1:]) <= extent[1:] + 0.5 * pad_extent[1:])
        if overlaps and abs(offset[0]) <= 0.25 * self.half:
            return 1
        width = np.sum(np.abs(self.data.ctrl[self.binding.finger_actuators]))
        clearance = 2 * (extent[0] + abs(offset[0]) + 0.002)
        if width < clearance:
            return -1
        next_width = width - self.closing_rate * self.control_dt
        return float(next_width > clearance)

    def _servo(self, position, rotation, grip, velocity=None):
        linear = position - self._eef()
        angular = Rotation.from_matrix(rotation @ self._eef_rotation().T).as_rotvec()
        if velocity is not None:
            lead = self.controller.kd / self.controller.kp
            linear += lead[:3] * velocity[:3]
            angular += lead[3:] * velocity[3:]
        if grip == 1 and self.phase in ("intercept", "pinch"):
            grip = self._approach_grip()
        if grip == 1 and self.hold_width is not None:
            # Once the fingers have a loaded pinch, hold the actuator target there. Integrating
            # "close" to the stop adds opening latency while the moving support rises into the palm.
            target_width = np.sum(np.abs(self.data.ctrl[self.binding.finger_actuators]))
            error = target_width - self.hold_width
            grip = float(np.sign(error)) if abs(error) > self.closing_rate * self.control_dt / 2 else 0.0
        self.orientation, self.grip = rotation, grip
        return self.motion.mapper.action(linear, angular, grip, rotation_limit=1.0)

    def _pinched(self):
        hits = set()
        target = self.env.block_geom_ids[self.order[self.active]]
        force = np.zeros(6)
        for i, contact in enumerate(self.data.contact[: self.data.ncon]):
            a, b = map(int, contact.geom)
            pad = a if b in target else b if a in target else -1
            if pad in self.pads:
                mujoco.mj_contactForce(self.model, self.data, i, force)
                if force[0] > 0.5:
                    hits.add(pad)
        return len(hits) == 2

    def _execute_intercept(self, future):
        self._contact_prediction = future
        try:
            self.contact_plan = self._select(future)
            if self.contact_plan is None:
                return "no_reachable_intercept"
            while self.contact_plan is not None and self.data.time < self.contact_plan.contact_time_s - 1e-8:
                if not self._matches_passive_frame(future, self.data.time):
                    return "passive_frame_mismatch"
                p, r, v, _ = self.contact_plan.sample(self.data.time + self.control_dt / 2)
                grip = 1 if self.data.time >= self.contact_plan.close_at_s - 1e-8 else -1
                yield self._servo(p, r, grip, v)
        finally:
            self._clear_contact_plan()

    def _intercept(self, future=None):
        if future is None:
            future = self.forecast(min(240, max(1, round(4.5 / self.control_dt))))
        reason = yield from self._execute_intercept(future)
        if reason is not None:
            self.abort(reason)

    def _pickup(self, future=None):
        self.hold_width = None
        nominal_rise = self.site_rise
        try:
            for attempt in range(2):
                self.transition("intercept", block=self.order[self.active])
                if self.gate != "free":
                    self.abort("initial_influence")
                    return
                yield from self._intercept(future)
                if self.abort_requested:
                    return
                reason = yield from self._pinch()
                if reason is None:
                    return
                if reason != "missing_bilateral_pinch" or attempt:
                    self.abort(reason)
                    return
                if not (yield from self._reset_missed_pinch()):
                    self.abort(reason)
                    return
                future = None
                self.site_rise = nominal_rise - 0.20 * self.half
        finally:
            self.site_rise = nominal_rise

    def _pinch(self):
        self.transition("pinch", block=self.order[self.active])
        body = self.bodies[self.active]
        previous = body_origin_twist(self.model, self.data, body)[3:]
        nominal_steps = round(0.55 / self.control_dt)
        steps = round(1.15 / self.control_dt)
        for step in range(steps + 1):
            if self.gate == "contact" and not self.contact_log[-1]["finger_on_target"]:
                return "unintended_first_contact"
            if self._pinched():
                self.hold_width = max(0.0, self.state.opening() - 0.012)
                self.plans[-1]["pinched_s"] = float(self.data.time)
                return None
            if step == steps:
                break
            r = grasp_frame(self.data.xmat[body].reshape(3, 3), self._eef_rotation())
            velocity = body_origin_twist(self.model, self.data, body)[3:]
            target = self.data.xpos[body] - self.site_rise * r[:, 2]
            # A vibrating cube can repeatedly slip out of the closing corridor during a nominal pinch.
            if step >= nominal_steps:
                target += self._support_lead(velocity, previous)
            previous = velocity
            yield self._servo(target, r, 1, np.r_[velocity, np.zeros(3)])
        return "missing_bilateral_pinch"

    def _reset_missed_pinch(self):
        self.transition("retry_pinch", block=self.order[self.active])
        rotation = self._eef_rotation()
        normal = self._table()[1][:, 2]
        hover = self._eef() + (normal + self._inward(normal)) * (3 * self.half)
        yield from self._move(hover, rotation, 0.55, -1)
        for _ in range(round(0.4 / self.control_dt)):
            if (
                not self.binding.contact(self.data)
                and self.data.time - self.last_influence >= 2 * self.control_dt
                and self.state.opening() >= 2 * self.half + 0.01
            ):
                self._rearm_after_release()
                return True
            yield self._servo(hover, rotation, -1)
        return False

    def _inward(self, normal):
        inward = self.base_world - self._eef()
        inward -= (inward @ normal) * normal
        return inward / max(np.linalg.norm(inward), 1e-9)

    def _move(self, target, rotation, duration, grip):
        curve = Segment(self.data.time, duration, self._eef(), target, self._eef_rotation(), rotation)
        for _ in range(round(duration / self.control_dt)):
            p, r, v, _, w, _ = curve.sample(self.data.time + self.control_dt / 2)
            yield self._servo(p, r, grip, np.r_[v, w])

    def _stack(self):
        """Lift on a verified pinch and place relative to the live supporting block."""
        body, support = self.bodies[self.active], self.bodies[self.active - 1]
        data, dt = self.data, self.control_dt
        self.transition("lift", block=self.order[self.active])
        initial_z = data.xpos[body, 2]
        wrist = self._eef_rotation()
        yield from self._move(self._eef() + [0, 0, 4 * self.half], wrist, 0.55, 1)
        if not self._pinched() or data.xpos[body, 2] - initial_z < self.half:
            self.abort("lost_on_lift")
            return
        start = data.xpos[body].copy()
        normal = self._table()[1][:, 2]
        support_pos = data.xpos[support].copy()
        extended_reach = np.linalg.norm(support_pos[:2] - self.base_world[:2]) > 0.62
        relocated_block = any(row.get("phase") == "relocate" for row in self.trace)
        rebound_gap = self.half * (0.14 if self.active == 2 else 0.08)
        release = False
        # Preserve the grasp attachment, but align the held cube with the current upper support face.
        attachment = data.xmat[body].reshape(3, 3).T @ self._eef_rotation()
        cube_orientations = Rotation.create_group("O").as_matrix()
        targets = data.xmat[support].reshape(3, 3) @ cube_orientations @ attachment
        turns = Rotation.from_matrix(targets @ wrist.T).magnitude()
        alignment = int(np.argmin(turns))
        if self.active == 2 and extended_reach:
            ik = _ArmKinematics(self.env)
            local_offset = self._eef_rotation().T @ (self._eef() - data.xpos[body])
            turn_point = self._eef() + 3 * self.half * self._inward(normal)
            for candidate in np.argsort(turns):
                rotation = targets[candidate]
                if rotation[:, 2] @ normal > -0.85:
                    continue
                seat = support_pos + 2 * self.half * normal + rotation @ local_offset
                hover = seat + 2 * self.half * normal
                if not np.isfinite(
                    ik.path_margin([(turn_point, rotation), (hover, rotation), (seat, rotation)], minimum_margin=0.08)
                ):
                    continue
                seat_joints = ik.end_joints.copy()
                if not np.isfinite(ik.path_margin([(turn_point, rotation)], minimum_margin=0.08)):
                    continue
                self.controller.initial_joint = ik.end_joints.copy()
                self.transition("turn_before_carry", block=self.order[self.active], angle_rad=float(turns[candidate]))
                turn_s = max(0.70, np.ceil(1.875 * turns[candidate] / (1.5 * dt)) * dt)
                yield from self._move(turn_point, rotation, turn_s, 1)
                if not self._pinched():
                    self.abort("lost_during_preplacement_turn")
                    return
                self.controller.initial_joint = seat_joints
                alignment = candidate
                self.plans[-1]["preplacement_turn_rad"] = float(turns[candidate])
                start = data.xpos[body].copy()
                wrist = self._eef_rotation()
                support_pos = data.xpos[support].copy()
                normal = self._table()[1][:, 2]
                break
        carry_s = self._duration(support_pos + 4 * self.half * normal - start, speed=0.4)
        self.transition("carry", block=self.order[self.active])
        symmetry = cube_orientations[alignment]
        last_velocity = body_origin_twist(self.model, data, support)[3:]
        seat_steps = round((carry_s + 4.0) / dt)
        for step in range(seat_steps + round(0.45 / dt)):
            if step >= seat_steps and not release:
                return False
            elapsed = (step + 0.5) * dt
            support_velocity = body_origin_twist(self.model, data, support)[3:]
            feedforward = self._support_lead(support_velocity, last_velocity)
            support_pos = data.xpos[support].copy()
            normal = self._table()[1][:, 2]
            normal_speed = max(abs(support_velocity @ normal), abs(last_velocity @ normal))
            last_velocity = support_velocity
            # Keep the top cube over the tower's base when the first placement is offset.
            base_delta = data.xpos[self.bodies[0]] - support_pos
            planar_bias = base_delta - (base_delta @ normal) * normal
            bias_length = np.linalg.norm(planar_bias)
            goal = support_pos + planar_bias * min(0.5, self.half * 0.25 / max(bias_length, 1e-9))
            offset = data.xpos[body] - support_pos
            height = np.dot(offset, normal)
            lateral = np.linalg.norm(offset - height * normal)
            # Relative centre and projected half-extents also work for a cube resting on a different face.
            extent = sum(self.half * np.abs(normal @ data.xmat[b].reshape(3, 3)).sum() for b in (support, body))
            gap = height - extent
            seat_wrist = data.xmat[support].reshape(3, 3) @ symmetry @ attachment
            if elapsed <= carry_s:
                u, du, _ = blend(elapsed, carry_s)
                turn = Rotation.from_matrix(seat_wrist @ wrist.T).as_rotvec()
                rotation = Rotation.from_rotvec(u * turn).as_matrix() @ wrist
                dest = goal + normal * (extent + 2 * self.half)
                desired = start + u * (dest - start + feedforward)
                velocity = du * (dest - start) + u * support_velocity
            else:
                rotation = seat_wrist
                if self.phase == "carry":
                    self.transition("seat", block=self.order[self.active])
                    pinch_height = float((self._eef() - data.xpos[body]) @ normal)
                u, du, _ = blend(elapsed - carry_s, 0.75)
                clearance = (1 - u) * 2 * self.half
                clearance = max(clearance, np.clip(lateral - self.half * 0.5, 0, self.half))
                desired = goal + normal * (extent + clearance) + feedforward
                velocity = support_velocity - normal * (2 * self.half * du)
                if (
                    (extended_reach or relocated_block or gap < rebound_gap)
                    and not release
                    and gap < 0.6 * self.half
                    and support_velocity @ normal < -0.10
                ):
                    # Let a fast falling support separate rather than meet its rebound with downward momentum.
                    desired -= min(0.0, feedforward @ normal) * normal
                    velocity -= min(0.0, velocity @ normal + 0.05) * normal
                slip = pinch_height - (self._eef() - data.xpos[body]) @ normal
                if not release and self._ready_to_release(
                    lateral, gap, slip, normal_speed, support_velocity @ normal, normal
                ):
                    release = True
                    self.transition(
                        "release", block=self.order[self.active], gap_m=float(gap), lateral_m=float(lateral)
                    )
                    release_offset = self._eef() - data.xpos[body]
                if release:
                    # Slide the open hand with the support and stop lowering once seated.
                    desired = goal + normal * (extent + 0.002) + feedforward
                    velocity = support_velocity.copy()
                    clearance_to_palm = self._palm_gap()
                    # The rising tower can catch the palm while the finger actuators are still opening.
                    if clearance_to_palm < self.half * 0.65:
                        desired += normal * min(0.004, self.half * 0.65 - clearance_to_palm)
                        velocity -= min(0.0, velocity @ normal) * normal
                    if self.state.opening() > 2 * self.half + 0.012 and not self.state.touching_geoms(
                        self.env.block_geom_ids[self.order[self.active]], self.fingers
                    ):
                        if clearance_to_palm >= 0.35 * self.half:
                            return True
                        desired += normal * (0.5 * self.half - clearance_to_palm)
                        velocity -= min(0.0, velocity @ normal) * normal
            hand_offset = release_offset if release else self._eef() - data.xpos[body]
            target = desired + hand_offset
            if self.phase in ("seat", "release"):
                # A rising support can slide the cube up through closed fingers. Preserve the original palm clearance.
                palm_compensation = max(0.0, pinch_height - hand_offset @ normal)
                if (
                    not release
                    and palm_compensation > 0.10 * self.half
                    and elapsed > carry_s + 0.75
                    and gap > 0.14 * self.half
                    and lateral < 0.45 * self.half
                    and normal_speed < 0.10
                ):
                    palm_margin = 0.40 * self.half
                    if self.active == 2:
                        # Give the top cube more descent when its support has little normal motion.
                        palm_margin = self.half * np.interp(normal_speed, (0.05, 0.10), (0.20, 0.40))
                    palm_compensation -= min(palm_compensation, max(0.0, self._palm_gap() - palm_margin))
                target += normal * palm_compensation
            yield self._servo(target, rotation, -1 if release else 1, np.r_[velocity, np.zeros(3)])
        if release:
            self.abort("placement_window_missed")
            return
        return False

    def _ready_to_release(self, lateral, gap, slip, normal_speed, support_vz, normal):
        # A fast rising support can launch the cube before the opening fingers clear it.
        if lateral >= self.half * 0.45 or gap > self.half * 0.14:
            return False
        if normal_speed < 0.10:
            return True
        # Slip can signal load transfer only while contact with the support persists.
        slipping_into_gripper = slip > self.half * 0.10 and gap < self.half * 0.08
        if not slipping_into_gripper:
            # On a loaded seat the previous velocity can lag the handoff by a control step.
            body = self.bodies[self.active]
            if abs(support_vz) >= 0.09:
                return False
            if abs(body_origin_twist(self.model, self.data, body)[3:] @ normal - support_vz) >= 0.04:
                return False
        upper, lower = (self.env.block_geom_ids[self.order[i]] for i in (self.active, self.active - 1))
        return bool(self.state.touching_geoms(upper, lower, max_distance=0.0))

    def _retreat(self):
        """Clear the cube while the open fingers still straddle its moving side faces."""
        support = self.bodies[self.active - 1]
        rotation = self._eef_rotation()
        support_frame = self._table()[1]
        offset = support_frame.T @ (self._eef() - self.data.xpos[support])
        previous_velocity = body_origin_twist(self.model, self.data, support)[3:]
        dt = self.control_dt
        for step in range(round(0.45 / dt)):
            u, du, _ = blend((step + 0.5) * dt, 0.45)
            support_frame = self._table()[1]
            normal = support_frame[:, 2]
            velocity = body_origin_twist(self.model, self.data, support)[3:]
            lead = self._support_lead(velocity, previous_velocity)
            previous_velocity = velocity
            target = self.data.xpos[support] + support_frame @ offset + normal * (4 * self.half * u)
            palm_gap = self._palm_gap()
            if palm_gap < 0.5 * self.half:
                # Separate from the released cube before following any downward support motion.
                target += normal * (0.5 * self.half - palm_gap)
                lead -= min(0.0, lead @ normal) * normal
                velocity -= min(0.0, velocity @ normal) * normal
            yield self._servo(target + lead, rotation, -1, np.r_[velocity + normal * (4 * self.half * du), np.zeros(3)])

    def _palm_gap(self):
        target = self.env.block_geom_ids[self.order[self.active]]
        return min(mujoco.mj_geomDistance(self.model, self.data, self.palm, geom, self.half, None) for geom in target)

    def _support_lead(self, velocity, previous_velocity):
        dt = self.control_dt
        acceleration = np.clip((velocity - previous_velocity) / dt, -4.0, 4.0)
        kp, kd = self.controller.kp[:3], self.controller.kd[:3]
        return acceleration / kp + 0.5 * dt * (velocity + kd / kp * acceleration)

    def _parking_target(self, future):
        """Choose a clear landing site for a sliding block or a base near the arm's reach limit."""
        top, frame = self._table()
        x, y, _ = (self.data.xpos[self.bodies[0]] - top) @ frame
        # Use the near site when vertical table travel exceeds the seating window at a far corner.
        far_corner = x > -2 * self.half and abs(y) > 5 * self.half
        # The worktable origin also moves during roll. Measure vertical travel at the deck pivot.
        deck = self.model.body(self.env.deck_driver.config.deck_body_name).id
        to_pivot = frame.T @ (self.data.xpos[deck] - self.data.xpos[self.worktable])
        vertical_travel = np.ptp(future.positions[:, -1, 2] + future.rotations[:, -1, 2, :] @ to_pivot)
        # Skip the optional pickup if the deck sweeps farther than a full finger pad.
        pad_height = 2 * self.model.geom_size[self.pads[0], 2]
        move_base = (0, None) if far_corner and 0.14 * self.half < vertical_travel < pad_height else None
        if future.times[-1] - future.times[0] < 1.2 - REPLAY_TIME_TOLERANCE_S:
            return move_base
        radial = np.linalg.norm((future.positions[:, 0] - self.base_world)[:, :2], axis=1)
        if x > -2 * self.half and np.quantile(radial, 0.90) > 0.68:
            # A sustained outer reach can leave the elbow extended when placing the top cube.
            move_base = (0, None)
        time = future.times - future.times.mean()
        relative = future.positions[:, :-1] - future.positions[:, -1:]
        xy = (relative @ future.rotations[:, -1])[:, :, :2]
        drift = np.einsum("t,tij->ij", time, xy) / (time @ time)
        limits = self.model.geom_size[self.env.table_geom_id, :2] - 1.5 * self.half
        # The base must stay on the table through both placements, the top block until its pickup.
        remaining = np.array([13.0, 3.0, 8.0])[:, None]
        clearance = limits - np.abs(xy[0] + drift * remaining)
        block = int(np.argmin(clearance.min(axis=1)))
        if clearance[block].min() >= 0 or block == 1:
            return move_base
        return block, drift[block]

    def _park(self, drift=None):
        """Place the held block on a clear part of the table and withdraw with open jaws."""
        body = self.bodies[self.active]
        wrist = self._eef_rotation()
        self.transition("relocate", block=self.order[self.active])
        yield from self._move(self._eef() + [0, 0, 4 * self.half], wrist, 0.55, 1)
        if not self._pinched():
            self.abort("lost_on_lift")
            return
        top, frame = self._table()
        others = ((self.data.xpos[[b for b in self.bodies if b != body]] - top) @ frame)[:, :2]
        if drift is None:
            # Keep the temporary green placement clear of the new base site near the robot.
            y = -0.07 if self.active == 0 else 0.11
            spots = [np.array([x, y]) for x in (-0.22, -0.14, -0.08)]
            xy = max(spots, key=lambda p: np.min(np.linalg.norm(others - p, axis=1)))
        else:
            # Choose a clear lane for the fingers as the other two blocks pass the landing site.
            center = np.clip(-6 * drift, -0.13, 0.13)
            cross_track = np.array([-drift[1], drift[0]]) / max(np.linalg.norm(drift), 1e-9)
            spots = [np.array([x, center[1]]) for x in (-0.22, -0.12, 0.02)]
            if self.active == 0:
                # Leave reach for both placements when a clear nearer lane is available.
                near_spots = [p for p in spots[:-1] if np.min(np.linalg.norm(others - p, axis=1)) >= 3 * self.half]
                spots = near_spots or spots
            xy = max(
                spots,
                key=lambda p: (
                    np.min(np.abs((others - p) @ cross_track)) + 0.20 * np.min(np.linalg.norm(others - p, axis=1))
                ),
            )
        landing = top + frame @ [*xy, self.half]
        offset = self._eef() - self.data.xpos[body]
        above = landing + offset + frame[:, 2] * (4 * self.half)
        yield from self._move(above, wrist, self._duration(above - self._eef(), speed=0.4), 1)
        for step in range(round(1.3 / self.control_dt)):
            top, frame = self._table()
            u, du, _ = blend((step + 0.5) * self.control_dt, 0.70)
            landing = top + frame @ [*xy, self.half]
            gap = (self.data.xpos[body] - landing) @ frame[:, 2]
            if gap < 0.0035:
                break
            target = landing + offset + frame[:, 2] * (4 * self.half * (1 - u))
            yield self._servo(target, wrist, 1, np.r_[-frame[:, 2] * (4 * self.half * du), np.zeros(3)])
        else:
            self.abort("relocation_not_seated")
            return
        release = frame.T @ (self._eef() - top)
        # Preserve the grasp's palm clearance when the table pushes the cube up through the pads.
        release[2] = max(release[2], self.half + offset @ frame[:, 2])
        previous_velocity = None
        clearance = 0.0
        for _ in range(round(0.50 / self.control_dt)):
            top, frame = self._table()
            normal = frame[:, 2]
            target = top + frame @ release
            twist = body_origin_twist(self.model, self.data, self.worktable)
            velocity = twist[3:] + np.cross(twist[:3], target - self.data.xpos[self.worktable])
            lead = self._support_lead(velocity, velocity if previous_velocity is None else previous_velocity)
            previous_velocity = velocity
            palm_gap = self._palm_gap()
            # Open over the landing site while separating vertically from the payload and its rebound.
            if self.state.opening() > 2 * self.half + 0.008 or not self._pinched():
                clearance = min(2 * self.half, clearance + 0.25 * self.half)
            target += normal * (clearance + max(0.0, 0.5 * self.half - palm_gap))
            lead -= min(0.0, lead @ normal) * normal
            velocity -= min(0.0, velocity @ normal) * normal
            yield self._servo(target + lead, wrist, -1, np.r_[velocity, np.zeros(3)])
        yield from self._move(self._eef() + frame[:, 2] * (3 * self.half), wrist, 0.45, -1)

    def _run(self):
        if self.gate != "free":
            self.abort("initial_influence")
            return
        opening = self.forecast(round(self.opening_forecast_s / self.control_dt), include_table=True)
        parking = self._parking_target(opening)
        if parking is not None:
            self.active, drift = parking
            yield from self._pickup(opening)
            if self.abort_requested:
                return
            yield from self._park(drift)
            if self.abort_requested:
                return
            self._rearm_after_release()
            opening = None
        for index, name in enumerate(self.order[1:], 1):
            self.active = index
            if index > 1:
                self._rearm_after_release()
            yield from self._pickup(opening)
            opening = None
            if self.abort_requested:
                return
            placed = yield from self._stack()
            if placed is False and self._pinched():
                # Recover the grasp once. Give the first placement a closer base for its retry.
                for next_block in (0, index) if index == 1 else (index,):
                    yield from self._park()
                    if self.abort_requested:
                        return
                    self._rearm_after_release()
                    self.active = next_block
                    yield from self._pickup()
                    if self.abort_requested:
                        return
                placed = yield from self._stack()
            if placed is False:
                self.abort("placement_window_missed")
            if self.abort_requested:
                return
            self.transition("retreat", block=name)
            yield from self._retreat()
            self.transition("verify", block=name)
            for _ in range(self.env.horizon - self.env.timestep):
                metrics = self.env.get_metrics()["success"]
                if metrics["stage"] >= index:
                    break
                support = self.bodies[index - 1]
                if np.linalg.norm(self.data.xpos[self.bodies[index]] - self.data.xpos[support]) > 4 * self.half:
                    self.abort("released_block_off_support")
                    return
                yield np.r_[np.zeros(6), -1]
            else:
                self.abort("stack_stage_not_stable")
                return
        self.verified = True
        self.transition("done")

    def _compute_action(self, observation, *, time_s):
        calls = self.forecast_calls
        action = super()._compute_action(observation, time_s=time_s)
        self.last_trace = dict(
            gate=self.gate,
            epoch=self.epoch,
            new_predictions=self.forecast_calls - calls,
            block=self.order[self.active],
            forecast_calls=self.forecast_calls,
        )
        return action


class MJWarpStackBlocksFutureOracle(StackBlocksFutureOracle):
    """Use device passive replays and the first influencing substep of each grasp."""

    opening_forecast_s = 1.5

    def __init__(self, batch):
        self.batch = batch
        super().__init__(batch.envs[0])

    def _initialize_task(self):
        from shakebench.oracles.future.mjwarp import MJWarpForecaster

        super()._initialize_task()
        self.device_forecaster = MJWarpForecaster(self.batch, self.binding)
        self.batch.interval_observer = self.after_step
        self._future_resources.callback(setattr, self.batch, "interval_observer", None)

    def _passive_future(self, control_steps):
        self.device_forecaster.max_steps = control_steps
        return self.device_forecaster.forecast(epoch=self.epoch)

    def _select(self, future):
        """Plan the final open-jaw approach within the certified device prefix."""
        start, wrist = self._eef(), self._eef_rotation()
        target = self.binding.body_ids.index(self.bodies[self.active])
        samples = future.positions[:, target]
        dt = self.control_dt
        close_steps = int(np.ceil((self.open_width - 2 * self.half) / (self.closing_rate * dt))) + 1
        ik = _ArmKinematics(self.env)
        rejected = Counter()
        ends = range(close_steps + 2, len(samples))
        if not ends:
            rejected["short_prefix"] += 1
        ranked = sorted(
            ends, key=lambda e: np.linalg.norm(np.ptp(samples[e - close_steps : e + 1], axis=0)) + 0.002 * e * dt
        )
        for tracking in (True, False):
            for end in ranked:
                frame = grasp_frame(future.rotations[end, target], wrist)
                duration = future.times[end] - future.times[0]
                if not tracking:
                    sweep = (samples[end - close_steps : end + 1] - samples[end]) @ frame[:, 0]
                    if np.max(np.abs(sweep)) >= self.open_width * 0.5 - self.half - 0.003:
                        rejected["finger_clearance"] += 1
                        continue
                segment = Segment(
                    future.times[0], duration, start, samples[end] - self.site_rise * frame[:, 2], wrist, frame
                )
                poses = []
                for i, t in enumerate(future.times[: end + 1]):
                    point, rot, *_ = segment.sample(t)
                    if tracking:
                        u, *_ = blend(t - future.times[0], duration)
                        point += samples[i] - ((1 - u) * samples[0] + u * samples[end])
                    poses.append((point, rot))
                plan = ContactPlan(
                    future.times[: end + 1], *zip(*poses), future.times[end - close_steps], future.source_hash
                )
                if self._accept_grasp(plan, poses[1:], ik, rejected, tracking=tracking):
                    return plan
        self.forecast_log[-1]["rejected"] = dict(rejected)
        return None

    def _intercept(self, future=None):
        # Finish gross travel above the block before spending a short, reproducible device forecast on closure.
        body = self.bodies[self.active]

        def hover():
            frame = grasp_frame(self.data.xmat[body].reshape(3, 3), self._eef_rotation())
            return self.data.xpos[body] - (self.site_rise + 1.8 * self.half) * frame[:, 2], frame

        point, frame = hover()
        ik = _ArmKinematics(self.env)
        if not np.isfinite(ik.path_margin([(point, frame)], minimum_margin=0.025)):
            self.abort("unreachable_hover")
            return
        self.controller.initial_joint = ik.end_joints.copy()
        duration = max(
            self._duration(point - self._eef()),
            1.875 * Rotation.from_matrix(frame @ self._eef_rotation().T).magnitude() / 1.5,
        )
        top, table_frame = self._table()
        normal = table_frame[:, 2]
        # Cross the existing stack with the fingertips above its highest corner.
        highest = max(
            (self.data.xpos[b] - top) @ normal + self.half * np.abs(normal @ self.data.xmat[b].reshape(3, 3)).sum()
            for b in self.bodies
        )
        clearance = max(0.0, highest + 2 * self.half - (point - top) @ normal)
        offsets = [clearance, 0.0] if clearance > self.half else [0.0]
        for index, lift in enumerate(offsets):
            start = self._eef()
            point, frame = hover()
            goal = point + lift * normal
            travel = self._duration(goal - start)
            if index == 0:
                travel = max(duration, travel)
            curve = Segment(self.data.time, travel, start, goal, self._eef_rotation(), frame)
            for _ in range(round(travel / self.control_dt)):
                if self.gate != "free":
                    self.abort("unintended_hover_contact")
                    return
                clock = self.data.time + self.control_dt / 2
                p, r, v, _, w, _ = curve.sample(clock)
                u, du, _ = blend(clock - curve.start_s, travel)
                current, _ = hover()
                delta = current - point
                velocity = body_origin_twist(self.model, self.data, body)[3:]
                yield self._servo(p + u * delta, r, -1, np.r_[v + du * delta + u * velocity, w])
        for _attempt in range(4):
            for _ in range(4):
                if self.gate != "free":
                    self.abort("unintended_hover_contact")
                    return
                point, frame = hover()
                velocity = body_origin_twist(self.model, self.data, body)[3:]
                yield self._servo(point, frame, -1, np.r_[velocity, np.zeros(3)])
            if self.gate != "free":
                self.abort("unintended_hover_contact")
                return
            self.queried = False
            future = self.forecast(round(1.2 / self.control_dt), target_only=True)
            reason = yield from self._execute_intercept(future)
            if reason is None:
                return
            self.forecast_log[-1]["miss"] = reason
        self.abort(reason)

    def after_step(self):
        history = self.batch.contact_history
        indices = np.flatnonzero(history & 2)
        if not len(indices):
            return
        start = (self.batch.policy_step - 1) * self.control_dt
        self.last_influence = start + (indices[-1] + 1) * self.batch.dt
        if self.gate == "free":
            self._clear_contact_plan()
            self.gate = "contact"
            self.contact_log.append(
                dict(
                    epoch=self.epoch,
                    time_s=start + (indices[0] + 1) * self.batch.dt,
                    block=self.order[self.active],
                    finger_on_target=bool(history[indices[0]] & (4 << self.active)),
                )
            )
