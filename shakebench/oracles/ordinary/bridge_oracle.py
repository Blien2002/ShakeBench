"""Staged, current-state StackBridge controller; optional no-op future only in free windows."""

from copy import deepcopy

import mujoco
import numpy as np
from robosuite.utils.control_utils import orientation_error

from shakebench.environments import stack_bridge as b
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import DEADBAND_CONTROL as CONTROL_PROFILE
from shakebench.oracles.ordinary.control import UNCOUPLE_POSITION_ORIENTATION
from shakebench.oracles.ordinary.kinematics import _ArmKinematics

PUSH_ALIGNMENT_RAD = np.deg2rad(10)
MAX_PUSH_STROKES = 2
LOW_ALIGNMENT_CLEARANCE_M = 0.001
LOW_ALIGNMENT_MAX_CLEARANCE_M = 0.010


# Oracle parameters (SI units unless the name specifies otherwise).
FORECAST_ENABLED = True
BRIDGE_AXIS_HEIGHT_M = 0.050
ACTION_RESPONSE_S = 0.05
AIRBORNE_ROTATION_LIMIT = 0.20
CONTACT_ROTATION_LIMIT = 0.08
MOVE_SPEED_REFERENCE = 0.4
MOVE_POSITION_TOLERANCE_M = 0.003
MOVE_TIMEOUT_STEPS = 240
HELD_POSITION_GAIN = 0.8
FREE_POSITION_GAIN = 0.4
MOVE_ROTATION_TOLERANCE_RAD = 0.025
REACH_MARGIN_MIN_RAD = 0.02
PUSH_APPROACH_DISTANCE_M = 0.075
PUSH_TRANSIT_HEIGHT_M = 0.12
PUSH_SITE_HEIGHT_M = 0.028
PUSH_DESCEND_SPEED_REFERENCE = 0.2
PUSH_TOLERANCE_MIN_M = 0.001
PUSH_TOLERANCE_MAX_M = 0.012
PUSH_TOLERANCE_FRACTION = 0.5
PUSH_MIN_BUDGET_STEPS = 240
PUSH_BUDGET_STEP_M = 0.00035
PUSH_EXTRA_STEPS = 120
PUSH_CONTACT_OFFSET_M = 0.026
PUSH_COMMAND_LIMIT = 0.10
PUSH_BRAKING_DISTANCE_M = 0.050
PUSH_IK_REFRESH_STEPS = 20
PUSH_POSITION_GAIN = 5
PUSH_RETREAT_DISTANCE_M = 0.035
PUSH_RETREAT_SPEED_REFERENCE = 0.25
PUSH_RETREAT_HEIGHT_M = 0.11
PUSH_OPEN_STEPS = 5
PINCH_CONTACT_DISTANCE_M = 0.0005
LOW_ALIGNMENT_DRIFT_M = 0.005
LOW_GRASP_OFFSET_M = 0.008
LOW_APPROACH_HEIGHT_M = 0.09
LOW_DESCEND_SPEED_REFERENCE = 0.16
LOW_DESCEND_TOLERANCE_M = 0.002
LOW_CLOSE_STEPS = 8
LOW_ALIGN_TIMEOUT_STEPS = 160
LOW_ALIGN_TOLERANCE_M = 0.003
LOW_ALIGN_POSITION_GAIN = 20
LOW_ALIGN_COMMAND_LIMIT = 0.10
LOW_PLACE_CLEARANCE_M = 0.0005
LOW_PLACE_SPEED_REFERENCE = 0.06
LOW_PLACE_TOLERANCE_M = 0.0015
LOW_PLACE_TIMEOUT_STEPS = 100
LOW_OPEN_STEPS = 8
LOW_RETREAT_HEIGHT_M = 0.10
MOVABLE_GRASP_OFFSET_M = 0.008
ARCH_GRASP_OFFSET_M = 0.052
PICK_APPROACH_HEIGHT_M = 0.10
PICK_DESCEND_SPEED_REFERENCE = 0.20
PICK_DESCEND_TOLERANCE_M = 0.003
PICK_CLOSE_STEPS = 8
PICK_LIFT_HEIGHT_M = 0.10
MOVABLE_MIN_LIFT_HEIGHT_M = 0.045
ARCH_MIN_LIFT_HEIGHT_M = 0.035
ARCH_TRANSIT_CLEARANCE_M = 0.06
DEFAULT_TRANSIT_CLEARANCE_M = 0.10
CARRY_SPEED_REFERENCE = 0.45
CARRY_TOLERANCE_M = 0.004
PLACE_CLEARANCE_M = 0.001
PLACE_SPEED_REFERENCE = 0.10
PLACE_TOLERANCE_M = 0.002
PLACE_TIMEOUT_STEPS = 240
PICK_OPEN_STEPS = 8
PICK_RETREAT_HEIGHT_M = 0.12
VERIFY_STEPS = 60
NORM_EPS = 1e-9
RELEASE_WAIT_STEPS = 6


class BridgeOracle(ShakeBenchOracle):
    """Adjust base by one immutable route, withdraw, grasp arch, seat, release and verify."""

    control_profile = CONTROL_PROFILE

    def __init__(self, env, *, forecast=FORECAST_ENABLED):
        self._forecast_enabled = forecast
        super().__init__(env)

    def _initialize_task(self):
        env = self.env
        self.push_strokes = 0
        self.low_alignment_used = False
        self.low_alignment_max_com_height_m = 0.0
        self.low_alignment_max_xy_drift_m = 0.0
        self.low_alignment_anchor_xy = None
        self.requested_route = env.task_state["requested_route"]
        self.controller.uncoupling = UNCOUPLE_POSITION_ORIENTATION
        super()._initialize_task()
        if self._forecast_enabled:
            env.forecaster = BridgeNoOpForecast(env)
            env.forecaster.reanchor(reset=True)

    def _phase(self, name):
        self.transition(name)

    def _fail(self, reason):
        self.failure_reason = reason
        self.env.failure_reason = reason
        self.abort_requested = True

    def _yaw(self, name):
        _, r = self.env.table_pose(name)
        return float(np.arctan2(r[1, 0], r[0, 0]))

    def _push_yaw_error(self):
        return float(b.square_yaw(b.target_yaw(self.env.task_state) - self._yaw("movable")))

    def _orientation(self, yaw):
        r = self.env.sim.data.xmat[self.env.table_body_id].reshape(3, 3) @ b.yaw_rotation(yaw)
        x, z = r[:, 0], -r[:, 2]
        self.orientation = np.column_stack((x, np.cross(z, x), z))

    def _current_tool_yaw(self):
        table = self.env.sim.data.xmat[self.env.table_body_id].reshape(3, 3)
        tool = table.T @ self.env.sim.data.site_xmat[self.site].reshape(3, 3)
        return float(np.arctan2(tool[1, 0], tool[0, 0]))

    def _airborne_move(self):
        return self.phase.rsplit("_", 1)[-1] in {
            "approach",
            "lift",
            "carry",
            "withdraw",
        }

    def _bridge_pose(self):
        """Centre the arch on the observed supports after the base adjustment."""
        fixed, _ = self.env.table_pose("fixed")
        movable, _ = self.env.table_pose("movable")
        support = movable[:2]
        target = (fixed[:2] + support) / 2
        delta = support - fixed[:2]
        heading = float(np.arctan2(delta[1], delta[0]))
        return np.r_[target, BRIDGE_AXIS_HEIGHT_M], heading

    def _osc_action(self, velocity_world, grip):
        return self.motion.velocity_command(
            velocity_world,
            grip,
            response_s=ACTION_RESPONSE_S,
            rotation_limit=AIRBORNE_ROTATION_LIMIT if self._airborne_move() else CONTACT_ROTATION_LIMIT,
        )

    def _move(
        self, target, grip, *, speed=MOVE_SPEED_REFERENCE, tolerance=MOVE_POSITION_TOLERANCE_M, steps=MOVE_TIMEOUT_STEPS
    ):
        """Select calibrated phase gains and track the live target with the shared move."""

        def gain():
            if (grip > 0 and self.phase.startswith("arch_")) or self._airborne_move():
                return 1.0
            if self.phase.endswith("_descend"):
                return HELD_POSITION_GAIN
            return FREE_POSITION_GAIN

        def command(waypoint, **_):
            return self._osc_action((waypoint - self._eef()) / ACTION_RESPONSE_S, grip)

        result = yield from self.motion.move_to(
            target,
            speed=speed * ACTION_RESPONSE_S / self.control_profile.response_time_s,
            tolerance=tolerance,
            timeout_s=steps * self.control_dt,
            rotation_tolerance=MOVE_ROTATION_TOLERANCE_RAD,
            position_gain=gain,
            stall_s=None,
            command=command,
        )
        point = np.asarray(target() if callable(target) else target)
        self.trace.append(
            {
                "phase": self.phase,
                "event": "pose_reached" if result.ok else "pose_timeout",
                "ticks": result.steps,
                "position_error_m": float(np.linalg.norm(point - self._eef())),
                "orientation_error": float(np.linalg.norm(self.motion.mapper.rotation_error(self.orientation))),
            }
        )
        if not result.ok:
            self._fail(f"{self.phase}_{result.reason}")
        return result

    def _reach(self, points):
        k = _ArmKinematics(self.env)
        margin = k.path_margin([(p, self.orientation) for p in points])
        if np.isfinite(margin) and margin > REACH_MARGIN_MIN_RAD:
            self.env.robots[0].part_controllers["right"].initial_joint = k.end_joints.copy()
            return True
        return False

    def _route(self):
        env = self.env
        p, _ = env.table_pose("movable")
        target = b.target_xy(env.task_state)
        delta = target - p[:2]
        fixed, _ = env.table_pose("fixed")
        arch, _ = env.table_pose("arch")
        behind, clear = b.push_channel(
            p[:2],
            target,
            fixed[:2],
            arch[:2],
            approach_m=PUSH_APPROACH_DISTANCE_M,
        )
        current = self._current_tool_yaw()
        self._orientation(current + float(b.square_yaw(self._yaw("movable") - current)))
        points = [
            env.table_to_world([*behind, PUSH_TRANSIT_HEIGHT_M]),
            env.table_to_world([*behind, PUSH_SITE_HEIGHT_M]),
            env.table_to_world([*target, PUSH_SITE_HEIGHT_M]),
        ]
        reachable = self._reach(points) if clear else False
        route = b.select_route(
            p[:2],
            self._yaw("movable"),
            target,
            b.target_yaw(env.task_state),
            reachable=reachable,
            channel_clear=clear,
            policy_version=env.task_state["task"]["version"],
        )
        self.trace.append(
            {
                "time_s": float(env.sim.data.time),
                "phase": "route_selection",
                "distance_m": float(np.linalg.norm(delta)),
                "yaw_error_rad": float(b.square_yaw(self._yaw("movable") - b.target_yaw(env.task_state))),
                "channel_clear": clear,
                "push_reachable": reachable,
                "selected_route": route,
            }
        )
        return route, behind

    def _push_base(self, behind):
        for stroke in range(MAX_PUSH_STROKES):
            self.push_strokes = stroke + 1
            self.trace.append({"phase": "push_stroke", "stroke": self.push_strokes, "purpose": "translation"})
            reached = yield from self._push_position_once(behind)
            if self.abort_requested:
                return
            if reached:
                break
            if self.push_strokes == MAX_PUSH_STROKES:
                self._fail("push_target_not_reached_in_two_strokes")
                return
            p, _ = self.env.table_pose("movable")
            fixed, _ = self.env.table_pose("fixed")
            arch, _ = self.env.table_pose("arch")
            behind, clear = b.push_channel(
                p[:2], b.target_xy(self.env.task_state), fixed[:2], arch[:2], approach_m=PUSH_APPROACH_DISTANCE_M
            )
            if not clear:
                self._fail("push_recontact_blocked")
                return
        else:
            self._fail("push_target_not_reached_in_two_strokes")
            return
        if abs(self._push_yaw_error()) > PUSH_ALIGNMENT_RAD:
            yield from self._low_align_base()

    def _push_position_once(self, behind):
        """One continuous translation push; orientation is refined separately."""
        env = self.env
        current = self._current_tool_yaw()
        self._orientation(current + float(b.square_yaw(self._yaw("movable") - current)))
        if not self._reach([env.table_to_world([*behind, z]) for z in (PUSH_TRANSIT_HEIGHT_M, PUSH_SITE_HEIGHT_M)]):
            self._fail("push_approach_unreachable")
            return False
        self._phase("push_approach")
        yield from self._move(lambda: env.table_to_world([*behind, PUSH_TRANSIT_HEIGHT_M]), 1)
        if self.abort_requested:
            return False
        self._phase("push_descend")
        yield from self._move(
            lambda: env.table_to_world([*behind, PUSH_SITE_HEIGHT_M]), 1, speed=PUSH_DESCEND_SPEED_REFERENCE
        )
        if self.abort_requested:
            return False
        self._phase("push_adjust")
        delta = b.target_xy(env.task_state) - env.table_pose("movable")[0][:2]
        initial_distance = float(np.linalg.norm(delta))
        tolerance = max(PUSH_TOLERANCE_MIN_M, min(PUSH_TOLERANCE_MAX_M, PUSH_TOLERANCE_FRACTION * initial_distance))
        direction = delta / max(initial_distance, NORM_EPS)
        initial_direction = direction.copy()
        reached = False
        for tick in range(
            max(PUSH_MIN_BUDGET_STEPS, int(np.ceil(initial_distance / PUSH_BUDGET_STEP_M)) + PUSH_EXTRA_STEPS)
        ):
            p, _ = env.table_pose("movable")
            delta = b.target_xy(env.task_state) - p[:2]
            distance = float(np.linalg.norm(delta))
            if env._base_lifted:
                self._fail("push_base_lifted")
                return False
            if env._base_interacted and distance < tolerance:
                reached = True
                break
            if env._base_interacted and delta @ initial_direction < 0:
                break
            direction = delta / max(distance, NORM_EPS)
            point = p[:2] - direction * PUSH_CONTACT_OFFSET_M
            error = env.table_to_world([*point, PUSH_SITE_HEIGHT_M]) - env.sim.data.site_xpos[self.site]
            cap = (
                PUSH_COMMAND_LIMIT * min(1.0, distance / PUSH_BRAKING_DISTANCE_M)
                if env._base_interacted
                else PUSH_COMMAND_LIMIT
            )
            if tick % PUSH_IK_REFRESH_STEPS == 0:
                self.trace.append(
                    {
                        "phase": self.phase,
                        "event": "push_progress",
                        "stroke": self.push_strokes,
                        "distance_m": distance,
                        "yaw_error_rad": self._push_yaw_error(),
                    }
                )
            yield self._osc_action(np.clip(error * PUSH_POSITION_GAIN, -cap, cap), 1)
        self._phase("push_withdraw")
        away = env.sim.data.site_xpos[self.site].copy() - np.r_[direction, 0.0] * PUSH_RETREAT_DISTANCE_M
        yield from self._move(away, 1, speed=PUSH_RETREAT_SPEED_REFERENCE)
        yield from self._move(away + [0, 0, PUSH_RETREAT_HEIGHT_M], 1)
        yield from self._hold(-1, PUSH_OPEN_STEPS)
        return reached

    def _movable_pinched(self):
        data = self.env.sim.data._data
        pairs = np.asarray(data.contact.geom[: data.ncon])
        touching = np.asarray(data.contact.dist[: data.ncon]) <= PINCH_CONTACT_DISTANCE_M
        cube = np.isin(pairs, list(self.env.geom_ids["movable"])).any(axis=1)
        return all(bool(np.any(cube & touching & np.isin(pairs, list(pad)).any(axis=1))) for pad in self.env.pad_ids)

    def _low_alignment_safe(self):
        position = self.env.table_pose("movable")[0]
        height = float(position[2])
        self.low_alignment_max_com_height_m = max(self.low_alignment_max_com_height_m, height)
        if height > b.HALF + LOW_ALIGNMENT_MAX_CLEARANCE_M:
            self._fail("low_alignment_height_exceeded")
            return False
        drift = float(np.linalg.norm(position[:2] - self.low_alignment_anchor_xy))
        self.low_alignment_max_xy_drift_m = max(self.low_alignment_max_xy_drift_m, drift)
        if drift > LOW_ALIGNMENT_DRIFT_M:
            self._fail("low_alignment_position_drift")
            return False
        return True

    def _low_align_base(self):
        self.low_alignment_used = True
        self.low_alignment_anchor_xy = self.env.table_pose("movable")[0][:2].copy()
        self.trace.append(
            {
                "phase": "base_low_alignment",
                "mode": "low_grip_rotation",
                "position_route": "push",
                "clearance_m": LOW_ALIGNMENT_CLEARANCE_M,
                "max_clearance_m": LOW_ALIGNMENT_MAX_CLEARANCE_M,
            }
        )
        for action in self._low_alignment_actions():
            if not self._low_alignment_safe():
                return
            yield action
        self._low_alignment_safe()

    def _low_alignment_actions(self):
        env = self.env
        anchor = env.table_pose("movable")[0][:2].copy()
        current = self._current_tool_yaw()
        self._orientation(current + float(b.square_yaw(self._yaw("movable") - current)))

        def grasp(extra=0.0):
            p, rotation = env.table_pose("movable")
            return env.table_to_world(p + rotation @ [0, 0, LOW_GRASP_OFFSET_M] + [0, 0, extra])

        if not self._reach([grasp(LOW_APPROACH_HEIGHT_M), grasp()]):
            self._fail("low_alignment_unreachable")
            return
        self._phase("base_align_approach")
        yield from self._move(lambda: grasp(LOW_APPROACH_HEIGHT_M), -1)
        if self.abort_requested:
            return
        self._phase("base_align_descend")
        yield from self._move(grasp, -1, speed=LOW_DESCEND_SPEED_REFERENCE, tolerance=LOW_DESCEND_TOLERANCE_M)
        if self.abort_requested:
            return
        self._phase("base_align_grasp")
        yield from self._hold(1, LOW_CLOSE_STEPS)
        if not self._movable_pinched():
            self._fail("low_alignment_grip_not_verified")
            return

        def place(clearance):
            offset = env.sim.data.xpos[env.body_ids["movable"]] - env.sim.data.site_xpos[self.site]
            return env.table_to_world([*anchor, b.HALF + clearance]) - offset

        self._phase("base_align_rotate")
        for _ in range(LOW_ALIGN_TIMEOUT_STEPS):
            if not self._movable_pinched():
                self._fail("low_alignment_grip_lost")
                return
            error = place(LOW_ALIGNMENT_CLEARANCE_M) - env.sim.data.site_xpos[self.site]
            yaw = self._push_yaw_error()
            if abs(yaw) <= PUSH_ALIGNMENT_RAD and np.linalg.norm(error) < LOW_ALIGN_TOLERANCE_M:
                self._orientation(self._current_tool_yaw())
                break
            self._orientation(self._current_tool_yaw() + yaw)
            yield self._osc_action(
                np.clip(error * LOW_ALIGN_POSITION_GAIN, -LOW_ALIGN_COMMAND_LIMIT, LOW_ALIGN_COMMAND_LIMIT), 1
            )
        else:
            self._fail("low_alignment_rotation_timeout")
            return
        self._phase("base_align_seat")
        yield from self._move(
            lambda: place(LOW_PLACE_CLEARANCE_M),
            1,
            speed=LOW_PLACE_SPEED_REFERENCE,
            tolerance=LOW_PLACE_TOLERANCE_M,
            steps=LOW_PLACE_TIMEOUT_STEPS,
        )
        if self.abort_requested:
            return
        self._phase("base_align_release")
        yield from self._hold(-1, LOW_OPEN_STEPS)
        self._phase("base_align_withdraw")
        retreat = env.sim.data.site_xpos[self.site].copy() + [0, 0, LOW_RETREAT_HEIGHT_M]
        yield from self._move(retreat, -1)

    def _pick_place(self, name, target_origin, *, yaw_target, square=False):
        env = self.env
        yaw = self._yaw(name)
        current = self._current_tool_yaw()
        # Panda pads close along tool X; pinch the 50 mm arch depth, not its 160 mm span.
        wrist_yaw = current + float(b.square_yaw(yaw - current)) if square else yaw + np.pi / 2
        self._orientation(wrist_yaw)
        grip_z = MOVABLE_GRASP_OFFSET_M if name == "movable" else ARCH_GRASP_OFFSET_M

        def grasp(height=0.0):
            pos, rot = env.table_pose(name)
            return env.table_to_world(pos + rot @ np.array([0, 0, grip_z]) + [0, 0, height])

        first = grasp()
        if not self._reach([first + [0, 0, PICK_APPROACH_HEIGHT_M], first]):
            self._fail(f"{name}_grasp_unreachable")
            return
        self._phase(f"{name}_approach")
        yield from self._move(lambda: grasp(PICK_APPROACH_HEIGHT_M), -1)
        if self.abort_requested:
            return
        self._phase(f"{name}_descend")
        yield from self._move(grasp, -1, speed=PICK_DESCEND_SPEED_REFERENCE, tolerance=PICK_DESCEND_TOLERANCE_M)
        if self.abort_requested:
            return
        self._phase(f"{name}_grasp")
        yield from self._hold(1, PICK_CLOSE_STEPS)
        self._phase(f"{name}_lift")
        # The base bottom stays 20 mm above the 80 mm arch during transit.
        lift = env.sim.data.site_xpos[self.site].copy() + [0, 0, PICK_LIFT_HEIGHT_M]
        yield from self._move(lift, 1)
        if self.abort_requested:
            return
        p, _ = env.table_pose(name)
        if p[2] < (MOVABLE_MIN_LIFT_HEIGHT_M if name == "movable" else ARCH_MIN_LIFT_HEIGHT_M):
            self._fail(f"{name}_grasp_lost")
            return
        current_yaw = self._yaw(name)
        turn = (
            float(b.square_yaw(yaw_target - current_yaw))
            if square
            else float((yaw_target - current_yaw + np.pi / 2) % np.pi - np.pi / 2)
        )
        self._orientation(wrist_yaw + turn)
        self._phase(f"{name}_carry")

        def place(extra):
            body_pos = env.sim.data.xpos[env.body_ids[name]]
            offset = body_pos - env.sim.data.site_xpos[self.site]
            return env.table_to_world(np.asarray(target_origin) + [0, 0, extra]) - offset

        clearance = ARCH_TRANSIT_CLEARANCE_M if name == "arch" else DEFAULT_TRANSIT_CLEARANCE_M
        yield from self._move(lambda: place(clearance), 1, speed=CARRY_SPEED_REFERENCE, tolerance=CARRY_TOLERANCE_M)
        if self.abort_requested:
            return
        self._phase(f"{name}_seat")
        yield from self._move(
            lambda: place(PLACE_CLEARANCE_M),
            1,
            speed=PLACE_SPEED_REFERENCE,
            tolerance=PLACE_TOLERANCE_M,
            steps=PLACE_TIMEOUT_STEPS,
        )
        if self.abort_requested:
            return
        self._phase(f"{name}_release")
        yield from self._hold(-1, PICK_OPEN_STEPS)
        self._phase(f"{name}_withdraw")
        retreat = env.sim.data.site_xpos[self.site].copy() + [0, 0, PICK_RETREAT_HEIGHT_M]
        yield from self._move(retreat, -1)

    def _free_window(self):
        for _ in range(RELEASE_WAIT_STEPS):
            if self.env.separated():
                break
            yield from self._hold(-1, 1)
        if self.env.forecaster is not None:
            self.env.forecaster.reanchor()

    def _run(self):
        env = self.env
        route, behind = self._route()
        # Rejection preserves the requested quota slot; no secret push-to-grasp recovery.
        if route != self.requested_route:
            self._fail("route_infeasible_resample_same_stratum")
            return
        if route == "push":
            yield from self._push_base(behind)
        else:
            yield from self._pick_place(
                "movable",
                [*b.target_xy(env.task_state), b.HALF],
                yaw_target=b.target_yaw(env.task_state),
                square=True,
            )
        if self.abort_requested:
            return
        yield from self._free_window()
        base_conditions = env.conditions()
        if (
            not env.base_adjusted
            or env.actual_route != self.requested_route
            or not base_conditions["movable_com_in_reference"]
        ):
            self._fail("base_not_verified")
            return
        if route == "push":
            error = self._push_yaw_error()
            self.trace.append({"phase": "push_quality", "yaw_error_rad": error, "tolerance_rad": PUSH_ALIGNMENT_RAD})
            if abs(error) > PUSH_ALIGNMENT_RAD:
                self._fail("push_alignment_lost_after_withdrawal")
                return
        target, heading = self._bridge_pose()
        yield from self._pick_place("arch", target, yaw_target=heading)
        if self.abort_requested:
            return
        yield from self._free_window()
        self._phase("verify_bridge")
        for _ in range(VERIFY_STEPS):
            aligned = route != "push" or abs(self._push_yaw_error()) <= PUSH_ALIGNMENT_RAD
            if env.get_metrics()["success"]["currently_passed"] and aligned:
                self.verified = True
                self._phase("done")
                return
            yield from self._hold(-1, 1)
        self._fail("push_alignment_not_verified" if not aligned else "bridge_not_stable_or_dual_supported")


# Optional passive forecast for the ordinary Bridge plan.


def copy_bridge_state(env, shadow):
    """Anchor an independent CPU forecast to the latest native or device state."""
    source, target = env.sim.model._model, shadow.sim.model._model
    if (source.nq, source.nv, source.ngeom, source.nbody) != (target.nq, target.nv, target.ngeom, target.nbody):
        raise RuntimeError("bridge forecast topology mismatch")
    mujoco.mj_copyData(shadow.sim.data._data, target, env.sim.data._data)
    for name in ("cur_time", "timestep", "_physics_step_index"):
        setattr(shadow, name, deepcopy(getattr(env, name)))
    shadow.done = False
    shadow._last_physics_sample = None
    shadow.deck_driver.trajectory = deepcopy(env.deck_driver.trajectory)
    for side, controller in env.robots[0].part_controllers.items():
        other = shadow.robots[0].part_controllers[side]
        for key, value in vars(controller).items():
            if isinstance(value, (np.ndarray, float, int, bool, str, type(None))):
                setattr(other, key, deepcopy(value))
        other.new_update = True
    shadow.robots[0].gripper["right"].current_action = deepcopy(env.robots[0].gripper["right"].current_action)
    shadow._reset_metrics()
    shadow.last_grip = env.last_grip
    shadow.sim.forward()


class BridgeNoOpForecast:
    """Cache one forecast epoch; any relevant robot contact invalidates all of it."""

    def __init__(self, env, horizon_steps=6):
        if type(horizon_steps) is not int or horizon_steps <= 0:
            raise ValueError("positive forecast horizon required")
        self.env, self.horizon_steps = env, horizon_steps
        self.shadow = None
        self.epoch = 0
        self._frames = None
        self.invalid_reason = "not_anchored"
        self.anchor_time = None

    def invalidate(self, reason, *, sample=None):
        self._frames = None
        self.invalid_reason = reason

    @property
    def frames(self):
        if self.env.robot_touching_scene():
            self.invalidate("robot_scene_contact")
        if self._frames and self.env.sim.data.time >= self._frames[-1]["time_s"] - 1e-9:
            self.invalidate("horizon_expired")
        return deepcopy(self._frames)

    def reanchor(self, *, reset=False):
        env = self.env
        if env.robot_touching_scene() or (not reset and not env.separated()):
            self.invalidate("release_not_separated")
            return False
        if self.shadow is None:
            from shakebench.environments.stack_bridge import StackBridge

            self.shadow = StackBridge(
                task_state=env.task_state,
                physics_profile=env.physics_profile,
                geometry_profile=env.geometry_profile["profile_id"],
                vibration=env.vibration_config,
                controller_configs=deepcopy(env.bridge_controller_configs),
                imu_mode=env.table_imu_provider.imu.mode,
                horizon=100000,
                ignore_done=True,
            )
        shadow = self.shadow
        copy_bridge_state(env, shadow)
        self.anchor_time = float(env.sim.data.time)
        self.epoch += 1
        frames = []
        action = np.r_[np.zeros(6), env.last_grip]
        for _ in range(self.horizon_steps):
            shadow.step(action)
            frames.append(
                {
                    "time_s": float(shadow.sim.data.time),
                    "qpos": shadow.sim.data.qpos.copy(),
                    "poses": {name: shadow.table_pose(name)[0].copy() for name in env.body_ids},
                }
            )
        self._frames = frames
        self.invalid_reason = None
        return True

    def close(self):
        if self.shadow is not None:
            self.shadow.close()
            self.shadow = None
