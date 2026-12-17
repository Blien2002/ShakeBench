"""Contact-based locomotive towing Oracle using the shared Panda OSC moves."""

import numpy as np

from shakebench.environments.rail_return import HOLD_DURATION_S, SPEED_LIMIT_M_S, travel_direction
from shakebench.models.objects.rail_return_train import MODEL_SCALE
from shakebench.oracles.ordinary.base import ShakeBenchOracle

GRASP_HEIGHT_M = 0.086 * MODEL_SCALE  # Pinch the scaled cab while the palm clears the roof.
DRAG_LEAD_M = 0.012


# Oracle parameters (SI units unless the name specifies otherwise).
TOW_ATTEMPTS = 4
APPROACH_HEIGHT_M = 0.16
APPROACH_SPEED_MPS = 0.20
APPROACH_TIMEOUT_STEPS = 220
APPROACH_ROTATION_LIMIT = 0.5
DESCEND_SPEED_MPS = 0.08
CLOSE_STEPS = 30
GRIP_COMMAND_LIMIT_M = 0.004
WHEEL_PRESS_DEPTH_M = 0.0015
DRAG_INITIAL_LEAD_M = 0.004
DRAG_TIMEOUT_STEPS = 650
STATION_TOLERANCE_M = 0.004
DRAG_LEAD_STEP_M = 0.001
DRAG_ROTATION_LIMIT = 0.10
OPEN_TIMEOUT_STEPS = 25
RELEASE_OPENING_M = 0.078
RETREAT_HEIGHT_M = 0.18
RETREAT_SPEED_MPS = 0.14
RETREAT_TIMEOUT_STEPS = 180
VERIFY_EXTRA_S = 0.5
GRASP_STABLE_STEPS = 3
GRASP_LOST_STEPS = 3


class RailReturnOracle(ShakeBenchOracle):
    """Pinch the locomotive, tow its wagon along the live rail, release and verify."""

    close_steps = CLOSE_STEPS
    grasp_recovery_steps = 0
    max_grasp_recoveries = 0
    tow_attempts = TOW_ATTEMPTS

    def _initialize_task(self):
        self.grip = -1
        self.grasp_count = 0
        self.dragged_distance_m = 0.0
        super()._initialize_task()
        self.cab = self.env.sim.model.geom_name2id("rail_return_cab")

    def _rail(self):
        data = self.env.sim.data._data
        body = self.env.track_body_id
        return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def _world(self, point):
        """Transform a rail-local waypoint using the live vibrating track pose."""
        origin, rotation = self._rail()
        return origin + rotation @ point

    def _grasp_target(self, height):
        origin, rotation = self._rail()
        point = rotation.T @ (self.env.sim.data._data.geom_xpos[self.cab] - origin)
        point[2] = height
        return origin + rotation @ point

    def _holding(self):
        return self.env._check_grasp(self.env.robots[0].gripper["right"], self.env.train_geom_names)

    def _opening(self):
        robot = self.env.robots[0]
        fingers = self.env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]]
        return float(fingers[0] - fingers[1])

    def _pinch_command(self, hold):
        return self._command(hold, limit=GRIP_COMMAND_LIMIT_M)

    def _tow_command(self, target, drag_limit):
        return self._command(target, limit=drag_limit, rotation_limit=DRAG_ROTATION_LIMIT)

    def _at_station(self, remaining, speed):
        return abs(remaining) < STATION_TOLERANCE_M and speed < SPEED_LIMIT_M_S

    def _confirm_grasp(self, steps):
        """Close until the live grasp check stays positive across control intervals."""
        hold = self._eef()
        stable = 0
        for _ in range(steps):
            yield self._pinch_command(hold)
            stable = stable + 1 if self._holding() else 0
            if stable >= GRASP_STABLE_STEPS:
                return True
        return False

    def _approach(self):
        _, rotation = self._rail()
        across = rotation[:, 0]
        closing = across if np.dot(across, self.home_closing) >= 0 else -across
        down = -rotation[:, 2]
        self.orientation = np.column_stack((closing, np.cross(down, closing), down))
        self.phase = "approach"
        if not (
            yield from self._move(
                self._grasp_target(APPROACH_HEIGHT_M),
                speed=APPROACH_SPEED_MPS,
                timeout=APPROACH_TIMEOUT_STEPS,
                rotation_limit=APPROACH_ROTATION_LIMIT,
            )
        ):
            return False
        if not (yield from self._orient()):
            return False
        self.phase = "descend"
        return (yield from self._move(self._grasp_target(GRASP_HEIGHT_M), speed=DESCEND_SPEED_MPS))

    def _release(self):
        self.phase = "release"
        self.grip = -1
        hold = self._eef()
        for _ in range(OPEN_TIMEOUT_STEPS):
            yield self._command(hold, limit=GRIP_COMMAND_LIMIT_M)
            if self._opening() >= RELEASE_OPENING_M:
                break
        else:
            return False
        self.phase = "withdraw"
        origin, rotation = self._rail()
        retreat = rotation.T @ (self._eef() - origin)
        retreat[2] = RETREAT_HEIGHT_M
        if not (yield from self._move(self._world(retreat), speed=RETREAT_SPEED_MPS, timeout=RETREAT_TIMEOUT_STEPS)):
            return False
        return True

    def _retry_unqualified_park(self):
        return False

    def _run(self):
        env = self.env
        station = env.task_state["station_position_m"]
        for attempt in range(self.tow_attempts):
            if env.get_metrics()["task_rule_violation"]:
                self.abort_requested = True
                return
            self.grip = -1
            if not (yield from self._approach()):
                self.abort_requested = True
                return

            self.phase = "grasp"
            self.grip = 1
            if (yield from self._confirm_grasp(self.close_steps)):
                self.grasp_count += 1
                origin, rotation = self._rail()
                grasp = rotation.T @ (self._eef() - origin)
                grasp[2] -= WHEEL_PRESS_DEPTH_M  # Keep the wheels loaded while the arm accelerates along the rail.
                previous = float(env.sim.data.qpos[env.wagon_travel_qpos_id])
                offset = grasp[1] - float(env.sim.data.qpos[env.travel_qpos_id])
                lost = 0
                recoveries = 0
                drag_limit = DRAG_INITIAL_LEAD_M
                tow_phase = "tow_positive" if travel_direction(env.task_state) > 0 else "tow_negative"
                self.phase = tow_phase
                for _ in range(DRAG_TIMEOUT_STEPS):
                    q = float(env.sim.data.qpos[env.travel_qpos_id])
                    wagon_q = float(env.sim.data.qpos[env.wagon_travel_qpos_id])
                    speed = max(
                        abs(float(env.sim.data.qvel[env.travel_dof_id])),
                        abs(float(env.sim.data.qvel[env.wagon_travel_dof_id])),
                    )
                    holding = self._holding()
                    if holding:
                        self.dragged_distance_m += abs(wagon_q - previous)
                    previous = wagon_q
                    lost = 0 if holding else lost + 1
                    if env.get_metrics()["task_rule_violation"] or self._at_station(station - wagon_q, speed):
                        break
                    if lost and recoveries < self.max_grasp_recoveries:
                        self.phase = "regrasp"
                        recoveries += 1
                        if not (yield from self._confirm_grasp(self.grasp_recovery_steps)):
                            break
                        self.phase = tow_phase
                        origin, rotation = self._rail()
                        grasp = rotation.T @ (self._eef() - origin)
                        grasp[2] -= WHEEL_PRESS_DEPTH_M
                        offset = grasp[1] - float(env.sim.data.qpos[env.travel_qpos_id])
                        previous = float(env.sim.data.qpos[env.wagon_travel_qpos_id])
                        lost, drag_limit = 0, DRAG_INITIAL_LEAD_M
                        continue
                    if lost >= GRASP_LOST_STEPS:
                        break
                    drag_limit = min(DRAG_LEAD_M, drag_limit + DRAG_LEAD_STEP_M)
                    lead = float(np.clip(station - wagon_q, -drag_limit, drag_limit))
                    target = self._world([grasp[0], q + offset + lead, grasp[2]])
                    yield self._tow_command(target, drag_limit)

            if not (yield from self._release()):
                self.abort_requested = True
                return
            self.phase = "verify"
            for _ in range(round((HOLD_DURATION_S + VERIFY_EXTRA_S) * env.control_freq)):
                yield self._command(self._eef())
                success = env.get_metrics()["success"]
                if success["passed"]:
                    self.verified = True
                    self.phase = "done"
                    return
                if success["subconditions"]["rail_parked"]:
                    if attempt + 1 < self.tow_attempts and self._retry_unqualified_park():
                        break
                    self.abort("parked_without_towed_arrival")
                    return
        self.abort_requested = True
