"""Privileged closed-loop controller for static official-physics panel episodes."""

import numpy as np

from shakebench.environments.panel_state import STEP_CONTROL, TASK_TYPE
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import RAMPED_ROTATION_CONTROL as CONTROL_PROFILE
from shakebench.oracles.ordinary.grasp import VERIFY_STEPS
from shakebench.oracles.ordinary.kinematics import (
    IK_MARGIN_MIN_RAD,
    _ArmKinematics,
    _frame,
    _rotation,
    _slerp,
    _turn_angle,
    _unit,
)
from shakebench.oracles.ordinary.motion import CLOSE, OPEN
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_MINIMUM_DELTA_M as MOVE_MINIMUM_DELTA_M
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_ROTATION_LIMIT as MOVE_ROTATION_LIMIT
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_ROTATION_TOLERANCE_RAD as MOVE_ROTATION_TOLERANCE
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_STALL_DISTANCE_M as MOVE_STALL_DISTANCE_M
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_STALL_ROTATION_RAD as MOVE_STALL_ROTATION_RAD
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_TIMEOUT_STEPS as MOVE_TIMEOUT_STEPS

MAX_REPLANS = 2
KNOB_GRIP_OUTWARD_M = 0.0022


# Oracle parameters (SI units unless the name specifies otherwise).
KNOB_GRASP_YAW_OFFSETS_DEG = (0, 90)
LEVER_PAD_CLEARANCE_M = 0.016
LEVER_GRASP_INSET_M = 0.003
LEVER_APPROACH_HEIGHT_M = 0.05
CONTROL_APPROACH_HEIGHT_M = 0.06
KNOB_TURN_DEG = 135
KNOB_APPROACH_SPEED_MPS = 0.18
CONTROL_APPROACH_SPEED_MPS = 0.25
KNOB_LARGE_TURN_SPEED_RAD_S = 0.35
KNOB_TURN_SPEED_RAD_S = 0.5
CONTROL_TURN_SPEED_RAD_S = 0.8
APPROACH_MIN_DURATION_S = 1.0
APPROACH_COMMAND_LIMIT_M = 0.013
KNOB_APPROACH_ROTATION_LIMIT = 0.15
CONTROL_APPROACH_ROTATION_LIMIT = 0.3
APPROACH_TOLERANCE_M = 0.005
APPROACH_TIMEOUT_STEPS = 220
CONTACT_SPEED_MPS = 0.04
KNOB_CONTACT_SPEED_MPS = 0.06
CONTACT_TOLERANCE_M = 0.003
CONTACT_TIMEOUT_STEPS = 140
PRESS_TRAVEL_M = 0.006
PRESS_STEP_M = 0.0002
CONTACT_COMMAND_LIMIT_M = 0.004
LEVER_GOAL_DEG = 25
LEVER_STEP_M = 0.0006
LEVER_TRAVEL_M = 0.035
KNOB_CLOSE_STEPS = 30
KNOB_ENDPOINT_TOLERANCE_DEG = 2
KNOB_TURN_STEPS = 150
KNOB_ROTATION_LIMIT = 0.5
RETREAT_DISTANCE_M = 0.08
PRESS_STEPS = 30
LEVER_STEPS = 80


def control_geometry(env, kind, step=None):
    """Read a control's interaction point and axes from the current MuJoCo state."""
    model, data = env.sim.model._model, env.sim.data._data
    geom_id = env.panel_control_geom_ids[kind]
    joint_id = env.panel_joint_ids[kind]
    if kind == "knob":
        centre, rotation, _ = env.knob_grasp_frame()
        centre, rotation = centre.copy(), rotation.copy()
    else:
        centre = data.geom_xpos[geom_id].copy()
        rotation = data.geom_xmat[geom_id].reshape(3, 3).copy()
    axis = rotation[:, 2]
    normal = _unit(data.xaxis[env.panel_joint_ids["button"]])
    result = {"normal": normal, "centre": centre, "axis": axis}
    if kind == "button":
        top = centre + np.sign(np.dot(axis, normal)) * model.geom_size[geom_id, 2] * axis
        long_axis = rotation[:, int(np.argmax(model.geom_size[geom_id, :2]))]
        result.update(point=top, closing=long_axis, push=-normal)
    elif kind == "lever":
        pivot = data.xanchor[joint_id].copy()
        half_length = model.geom_size[geom_id, 1]
        endpoints = [centre - half_length * axis, centre + half_length * axis]
        tip = max(endpoints, key=lambda point: np.linalg.norm(point - pivot))
        tangent = _unit(np.cross(_unit(data.xaxis[joint_id]), tip - pivot))
        if step == "toggle_down":
            tangent = -tangent
        result.update(
            point=tip,
            pivot=pivot,
            closing=_unit(data.xaxis[joint_id]),
            tangent=tangent,
            radius=float(model.geom_size[geom_id, 0]),
        )
    else:
        pivot = data.xanchor[joint_id].copy()
        height = np.dot(centre - pivot, normal)
        # Keep the grasp on the spin axis so turning does not drag the handle sideways.
        point = pivot + (height + KNOB_GRIP_OUTWARD_M) * normal
        result.update(point=point, closing=rotation[:, 1], spin=_unit(data.xaxis[joint_id]))
    return result


class PanelOracle(ShakeBenchOracle):
    """Operate each control and wait for the environment's step latch."""

    requires_static = True
    control_profile = CONTROL_PROFILE
    move_rotation_tolerance = MOVE_ROTATION_TOLERANCE
    move_minimum_delta_m = MOVE_MINIMUM_DELTA_M
    move_stall_distance_m = MOVE_STALL_DISTANCE_M
    move_stall_rotation_rad = MOVE_STALL_ROTATION_RAD
    move_timeout_steps = MOVE_TIMEOUT_STEPS
    move_rotation_limit = MOVE_ROTATION_LIMIT

    def _initialize_task(self):
        env = self.env
        if env.task_state is None or env.task_state["task"]["task_type"] != TASK_TYPE:
            raise ValueError("PanelOracle requires a panel_operation task state")
        if env.physics_profile.status != "official_immutable":
            raise ValueError("PanelOracle requires the official physics profile")
        if self.requires_static and env.deck_driver.trajectory.level_scale != 0.0:
            raise ValueError("PanelOracle requires static gamma=0 excitation")
        model = env.sim.model
        self.pads = {model.geom_name2id(f"gripper0_right_finger{index}_pad_collision") for index in (1, 2)}
        self.gripper_geom_ids = {model.geom_name2id(name) for name in model.geom_names if name.startswith("gripper0_")}
        self.grip = OPEN
        self.orientation = self._eef_rotation()
        self.motion.hold_target = self._eef()
        self._target_geom = -1
        self._target_geoms = frozenset()
        self.retries = 0

    def _touched(self):
        return self.state.touching_geoms(self._target_geoms, self.gripper_geom_ids)

    def _plan(self, kind, step, excluded=(), *, knob_turn_rad=None):
        geometry = control_geometry(self.env, kind, step)
        normal, point = geometry["normal"], geometry["point"]
        if kind == "lever":
            # Leave clearance for the closed finger pad during normal descent,
            # before moving tangentially into the lever.
            contact = point - (geometry["radius"] + LEVER_PAD_CLEARANCE_M) * geometry["tangent"]
            contact -= LEVER_GRASP_INSET_M * _unit(geometry["pivot"] - point)
            above = contact + LEVER_APPROACH_HEIGHT_M * normal
        else:
            contact = point
            above = point + CONTROL_APPROACH_HEIGHT_M * normal
        candidates = []
        kinematics = _ArmKinematics(self.env)
        # The knob command ramps to 135 degrees to overcome compliant grasp lag.
        # Validate that same sweep; a reachable approach alone is not a safe turn.
        # Use the box handle's other pair of faces if its short-side grasp cannot
        # turn safely. Diagonal grasps introduce rotational slip before the pads
        # load a face, so keep both choices aligned with actual handle faces.
        offsets = KNOB_GRASP_YAW_OFFSETS_DEG if kind == "knob" else (0,)
        for offset_index, offset in enumerate(offsets):
            for jaw_sign in (1, -1):
                sign = jaw_sign * (offset_index + 1)
                if sign in excluded:
                    continue
                orientation = _frame(jaw_sign * geometry["closing"], -normal)
                if offset:
                    orientation = _rotation(geometry["spin"], np.deg2rad(offset)) @ orientation
                margin = kinematics.path_margin([(above, orientation), (contact, orientation)])
                if margin >= IK_MARGIN_MIN_RAD:
                    turn_reachable = False
                    if kind == "knob":
                        direction = 1 if step == "turn_on" else -1
                        sweep = np.deg2rad(KNOB_TURN_DEG) if knob_turn_rad is None else knob_turn_rad
                        turn_orientation = _rotation(geometry["spin"], direction * sweep) @ orientation
                        turn_reachable = (
                            kinematics.path_margin(
                                [(above, orientation), (contact, orientation), (contact, turn_orientation)]
                            )
                            >= IK_MARGIN_MIN_RAD
                        )
                    candidates.append((turn_reachable, margin, sign, orientation))
            if kind != "knob" or (offset_index == 0 and any(candidate[0] for candidate in candidates)):
                break
        if not candidates:
            return None
        if kind in {"button", "lever"}:
            # Both jaw directions work; among IK-safe paths, avoid a needless half-turn during OSC approach.
            _, margin, sign, orientation = min(
                candidates, key=lambda candidate: _turn_angle(self._eef_rotation(), candidate[3])
            )
        else:
            turn_candidates = [candidate for candidate in candidates if candidate[0]]
            if not turn_candidates:
                return None
            _, margin, sign, orientation = min(
                turn_candidates,
                key=lambda candidate: _turn_angle(self._eef_rotation(), candidate[3]),
            )
        return {
            **geometry,
            "step": step,
            "above": above,
            "contact": contact,
            "orientation": orientation,
            "margin": margin,
            "sign": sign,
        }

    def _approach(self, plan, kind):
        self.orientation = self._eef_rotation()
        self.grip = OPEN if kind == "knob" else CLOSE
        self.phase = "approach"
        # Execute the coupled position/rotation path that the IK check validated.
        # Sending the final wrist pose while still holding the start position makes
        # the wrist bend and unwind along a different joint path. A fixed 50-step
        # knob ramp also outruns the OSC's rotation limit for large reorientations.
        start_position, start_orientation = self._eef(), self._eef_rotation()
        distance = np.linalg.norm(plan["above"] - start_position)
        angle = _turn_angle(start_orientation, plan["orientation"])
        speed = KNOB_APPROACH_SPEED_MPS if kind == "knob" else CONTROL_APPROACH_SPEED_MPS
        angular_speed = (
            (KNOB_LARGE_TURN_SPEED_RAD_S if angle > np.pi / 2 else KNOB_TURN_SPEED_RAD_S)
            if kind == "knob"
            else CONTROL_TURN_SPEED_RAD_S
        )
        duration = max(APPROACH_MIN_DURATION_S, 1.875 * distance / speed, 1.875 * angle / angular_speed)
        count = int(np.ceil(duration / self.control_dt))
        for index in range(1, count + 1):
            fraction = index / count
            fraction = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
            self.orientation = _slerp(start_orientation, plan["orientation"], fraction)
            waypoint = start_position + fraction * (plan["above"] - start_position)
            yield self._command(
                waypoint,
                limit=APPROACH_COMMAND_LIMIT_M,
                rotation_limit=KNOB_APPROACH_ROTATION_LIMIT if kind == "knob" else CONTROL_APPROACH_ROTATION_LIMIT,
            )
        self.orientation = plan["orientation"]
        if not (
            yield from self._move(
                plan["above"],
                speed=KNOB_APPROACH_SPEED_MPS if kind == "knob" else CONTROL_APPROACH_SPEED_MPS,
                tolerance=APPROACH_TOLERANCE_M,
                timeout=APPROACH_TIMEOUT_STEPS,
                rotation_limit=KNOB_APPROACH_ROTATION_LIMIT if kind == "knob" else CONTROL_APPROACH_ROTATION_LIMIT,
            )
        ):
            return False
        self.phase = "contact"
        if kind == "button":
            motion = self._move(
                plan["contact"], speed=CONTACT_SPEED_MPS, tolerance=CONTACT_TOLERANCE_M, timeout=CONTACT_TIMEOUT_STEPS
            )
            while True:
                try:
                    action = next(motion)
                except StopIteration as result:
                    return result.value
                yield action
                if self.env.panel_button_on != self.env._step_baseline["button"]:
                    return True
        return (
            yield from self._move(
                plan["contact"],
                speed=CONTACT_SPEED_MPS if kind == "lever" else KNOB_CONTACT_SPEED_MPS,
                tolerance=CONTACT_TOLERANCE_M,
                timeout=CONTACT_TIMEOUT_STEPS,
            )
        )

    def _press(self, plan):
        self.phase = "press"
        start_on = self.env._step_baseline["button"]
        point, normal = plan["point"], plan["normal"]
        for index in range(1, (PRESS_STEPS + 1)):
            if self.env.panel_button_on != start_on:
                return True
            target = point - min(PRESS_TRAVEL_M, index * PRESS_STEP_M) * normal
            yield self._command(target, limit=CONTACT_COMMAND_LIMIT_M)
        self._stop("press_not_registered")
        return False

    def _toggle(self, plan, step):
        self.phase = "toggle"
        goal = np.deg2rad(LEVER_GOAL_DEG) * (1 if step == "toggle_up" else -1)
        tangent = plan["tangent"]
        start = self._eef()
        for index in range(1, (LEVER_STEPS + 1)):
            angle = self.env.sim.data.qpos[self.env.panel_qpos_indexes[1]]
            if (step == "toggle_up" and angle >= goal) or (step == "toggle_down" and angle <= goal):
                return True
            yield self._command(
                start + min(index * LEVER_STEP_M, LEVER_TRAVEL_M) * tangent, limit=CONTACT_COMMAND_LIMIT_M
            )
        self._stop("toggle_target_not_reached")
        return False

    def _turn(self, plan, step):
        self.phase = "grasp"
        for _ in range(KNOB_CLOSE_STEPS):
            if self.pads <= self._touched():
                break
            self.grip = CLOSE
            yield self._command(plan["contact"])
        if not self.pads <= self._touched():
            self._stop("knob_grasp_missed")
            return False
        self.phase = "turn"
        start_orientation = self._eef_rotation()
        sign = 1 if step == "turn_on" else -1
        for index in range(1, (KNOB_TURN_STEPS + 1)):
            angle = self.env.sim.data.qpos[self.env.panel_qpos_indexes[0]]
            if (step == "turn_on" and angle >= self.env.KNOB_RANGE_RAD - np.deg2rad(KNOB_ENDPOINT_TOLERANCE_DEG)) or (
                step == "turn_off" and angle <= np.deg2rad(KNOB_ENDPOINT_TOLERANCE_DEG)
            ):
                return True
            fraction = index / KNOB_TURN_STEPS
            fraction = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
            self.orientation = _rotation(plan["spin"], sign * np.deg2rad(KNOB_TURN_DEG) * fraction) @ start_orientation
            yield self._command(plan["contact"], rotation_limit=KNOB_ROTATION_LIMIT)
        self._stop("knob_endpoint_not_reached")
        return False

    def _run(self):
        completed = self.env.get_metrics()["completed_steps"]
        for step in self.env.task_state["steps"][completed:]:
            target_count = self.env.get_metrics()["completed_steps"] + 1
            kind = STEP_CONTROL[step]
            self._target_geom = self.env.panel_control_geom_ids[kind]
            self._target_geoms = self.env.panel_control_contact_geom_ids[kind]
            plan = None
            excluded = set()
            for attempt in range(MAX_REPLANS + 1):
                plan = self._plan(kind, step, excluded)
                if plan is None:
                    self._stop("no_reachable_plan")
                    return
                self._log(
                    "plan",
                    task_step=step,
                    control=kind,
                    point_m=plan["point"],
                    orientation=plan["orientation"],
                    ik_margin_rad=plan["margin"],
                    attempt=attempt,
                )
                if (yield from self._approach(plan, kind)):
                    break
                if self._touched():
                    self._stop("approach_stalled_after_contact")
                    return
                if attempt == MAX_REPLANS:
                    self._stop("approach_stalled")
                    return
                excluded.add(plan["sign"])
                self.retries += 1
            if self.env.get_metrics()["completed_steps"] < target_count:
                if kind == "button":
                    if not (yield from self._press(plan)):
                        return
                elif kind == "lever":
                    if not (yield from self._toggle(plan, step)):
                        return
                elif not (yield from self._turn(plan, step)):
                    return
            self.phase = "retreat"
            self.grip = OPEN if kind == "knob" else CLOSE
            self.orientation = self._eef_rotation()
            if not (yield from self._retreat_leg(RETREAT_DISTANCE_M * plan["normal"])):
                self._stop("retreat_stalled")
                return
            self.phase = "verify"
            for _ in range(VERIFY_STEPS):
                metrics = self.env.get_metrics()
                if metrics["task_rule_violation"]:
                    self._stop("task_rule_violation")
                    return
                if metrics["completed_steps"] >= target_count:
                    self._log(
                        "step_verified", task_step=step, time_s=metrics["step_results"][target_count - 1]["time_s"]
                    )
                    break
                yield self._command(self._eef())
            else:
                self._stop("step_not_latched")
                return
        self.verified = True
        self.phase = "done"

    def _retreat_leg(self, displacement):
        return (
            yield from self.motion.retreat(
                displacement,
                clear=lambda: not self._touched(),
                command=self._command,
            )
        )
