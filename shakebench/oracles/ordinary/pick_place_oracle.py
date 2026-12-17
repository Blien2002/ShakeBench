"""Contact-based pick, carry and release using the shared oracle runtime."""

import mujoco
import numpy as np

from shakebench.environments.pick_place import PickPlaceTaskContext
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import ControlProfile
from shakebench.oracles.ordinary.grasp import PAD_CENTRE_BEHIND_SITE_M, ContactGrasp
from shakebench.oracles.ordinary.kinematics import _rotation
from shakebench.utils.evaluation.metrics import collision_support_points_in_frame

# Oracle parameters (SI units unless the name specifies otherwise).
CONTROL_PROFILE = ControlProfile(rotation_limit=0.5, rotation_error="rotvec")
MOVE_ROTATION_LIMIT = 0.5
MOVE_ROTATION_TOLERANCE = 0.08
MIN_GRASP_OPENING_M = 0.005
PAD_DISTANCE_QUERY_M = 0.002
PAD_CONTACT_TOLERANCE_M = 0.001
FULL_PREOPENING_M = 0.080
FINGER_RESPONSE_S = 0.1
PREOPENING_TOLERANCE_M = 0.004
APPROACH_CLEARANCE_M = 0.12
APPROACH_SPEED_MPS = 0.20
DESCEND_SPEED_MPS = 0.06
GRASP_POSITION_TOLERANCE_M = 0.004
INSERT_SPEED_MPS = 0.04
CLOSE_DURATION_S = 0.5
GRASP_CONFIRM_TIMEOUT_S = 0.75
CARRY_CLEARANCE_M = 0.04
CARRY_SPEED_MPS = 0.12
TRANSPORT_POSITION_TOLERANCE_M = 0.003
PLACE_CLEARANCE_M = 0.001
PLACE_SPEED_MPS = 0.05
PLACE_POSITION_TOLERANCE_M = 0.004
OPEN_DURATION_S = 0.5
WITHDRAW_DISTANCE_M = 0.12
VERIFY_TIMEOUT_S = 3.0
WITHDRAW_SPEED_MPS = 0.12


class PickPlaceOracle(ShakeBenchOracle):
    """Place the selected object in the crate; the environment owns success."""

    control_profile = CONTROL_PROFILE
    move_rotation_limit = MOVE_ROTATION_LIMIT
    move_rotation_tolerance = MOVE_ROTATION_TOLERANCE

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self.context = PickPlaceTaskContext.from_mapping(env.get_policy_task_context())
        self.grip = -1.0
        self.object_geoms = set(env.object_geom_ids)
        self.pads = {env.sim.model.geom_name2id(name) for name in env.finger_pad_geom_names}
        self.bottom_geoms = {env.sim.model.geom_name2id(name) for name in env.target_bottom_geom_names}
        self.points = collision_support_points_in_frame(
            env.sim, env.object_body_name, env.task_object.contact_geoms, env.object_body_name
        )
        self.grasp = ContactGrasp(
            self,
            contacts=lambda: self.state.touching_geoms(self.object_geoms, self.pads),
            pads=lambda: self.pads,
            object_pose=self._object,
            table=self._table,
            points=lambda: self.points,
            pinched=self._pinched,
        )
        reference = self.orientation.copy()
        pitch = self.context.object_grasp_pitch_rad
        reference = _rotation([0, 1, 0], pitch) @ reference
        if not self.context.object_grasp_yaw_free:
            reference = _rotation([0, 0, 1], self.context.object_pose_yaw_offset_rad) @ reference
        if np.dot(reference[:, 0], self.orientation[:, 0]) < 0:
            reference = reference @ np.diag([-1.0, -1.0, 1.0])
        self.grasp_rotation_object = self._object()[1].T @ reference
        self.carry_rotation_table = None

    def _object(self):
        data = self.env.sim.data
        return data.xpos[self.env.object_body_id].copy(), data.xmat[self.env.object_body_id].reshape(3, 3).copy()

    def _pinched(self):
        if self.grasp.pinched():
            return True
        # Native solver contacts can disappear at the final substep; check both pad surfaces too.
        model, data = self.env.sim.model._model, self.env.sim.data._data
        return self.state.opening() > MIN_GRASP_OPENING_M and all(
            any(
                mujoco.mj_geomDistance(model, data, pad, geom, PAD_DISTANCE_QUERY_M, None) <= PAD_CONTACT_TOLERANCE_M
                for geom in self.object_geoms
            )
            for pad in self.pads
        )

    def _grasp_target(self, *, insertion=False):
        position, rotation = self._object()
        return self._grasp_target_for_pose(position, rotation, self._table()[1], insertion=insertion)

    def _grasp_target_for_pose(self, position, rotation, table_rotation, *, insertion=False):
        point, self.orientation = self._grasp_pose_for(position, rotation, table_rotation, insertion=insertion)
        return point

    def _grasp_pose_for(self, position, rotation, table_rotation, *, insertion=False):
        orientation = self._grasp_orientation_for(rotation, table_rotation)
        offset = np.asarray(self.context.object_grasp_offset_object_m)
        point = position + rotation[:, : len(offset)] @ offset
        if len(offset) == 2:
            point += table_rotation[:, 2] * (
                self.context.object_start_pose_lower_support_m + self.context.object_grasp_pad_height_m
            )
        if insertion:
            point += rotation @ np.asarray(self.context.object_grasp_insertion_offset_m)
        return point + PAD_CENTRE_BEHIND_SITE_M * orientation[:, 2], orientation

    def _grasp_orientation_for(self, rotation, table_rotation):
        return rotation @ self.grasp_rotation_object

    def _command(self, target, grip=None, limit=None, rotation_limit=None):
        if self.carry_rotation_table is not None:
            self.orientation = self._table()[1] @ self.carry_rotation_table
        action = super()._command(target, grip, limit, rotation_limit)
        if (
            self.phase in {"approach", "descend", "insert"}
            and self.context.object_grasp_preopening_m < FULL_PREOPENING_M
        ):
            robot = self.env.robots[0]
            fingers = self.env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]]
            velocity = self.env.sim.data.qvel[robot._ref_gripper_joint_vel_indexes["right"]]
            # Panda integrates jaw commands; predict one finger time constant to avoid chatter.
            opening = np.sum(np.abs(fingers)) + FINGER_RESPONSE_S * np.dot(np.sign(fingers), velocity)
            error = opening - self.context.object_grasp_preopening_m
            action[6] = 0.0 if abs(error) < PREOPENING_TOLERANCE_M else np.sign(error)
        return action

    def _place_target(self, clearance):
        _, rotation = self._table()
        self.orientation = rotation @ self.carry_rotation_table
        centre, object_rotation = self._object()
        bottom = np.min((self.points @ object_rotation.T) @ rotation[:, 2])
        target = self.env.sim.data.xpos[self.worktable] + rotation @ self.env.target_frame_local_origin_m
        desired = target + (clearance - bottom) * rotation[:, 2]
        return self._eef() + desired - centre

    def _basket_waypoint_reached(self, distance):
        if self.phase == "transport":
            return distance < TRANSPORT_POSITION_TOLERANCE_M
        return distance < PLACE_POSITION_TOLERANCE_M or bool(
            self.state.touching_geoms(self.object_geoms, self.bottom_geoms)
        )

    def _approach_grasp(self):
        self.transition("approach")
        if not (
            yield from self._move(
                lambda: self._grasp_target() - APPROACH_CLEARANCE_M * self.orientation[:, 2], speed=APPROACH_SPEED_MPS
            )
        ):
            self.abort("approach_unreachable")
            return False
        self.transition("descend")
        insertion = np.any(self.context.object_grasp_insertion_offset_m)
        if not (
            yield from self._move(
                lambda: self._grasp_target(insertion=insertion),
                speed=DESCEND_SPEED_MPS,
                tolerance=GRASP_POSITION_TOLERANCE_M,
            )
        ):
            self.abort("grasp_unreachable")
            return False
        if insertion:
            self.transition("insert")
            if not (
                yield from self._move(self._grasp_target, speed=INSERT_SPEED_MPS, tolerance=GRASP_POSITION_TOLERANCE_M)
            ):
                self.abort("insertion_blocked")
                return False
        return True

    def _close_grasp(self):
        """Close on the reached grasp and wait for bilateral pad support."""
        yield from self.motion.close_gripper(CLOSE_DURATION_S, command=self._command)
        return (
            yield from self.motion.wait_until(
                self.grasp.is_pinched, timeout_s=GRASP_CONFIRM_TIMEOUT_S, command=self._command
            )
        )

    def _run(self):
        if not (yield from self._approach_grasp()):
            return
        self.transition("grasp")
        if not (yield from self._close_grasp()):
            self.abort("grasp_missed")
            return
        centre, rotation = self._object()
        self.grasp.local_point = rotation.T @ (self.grasp.pad_centre() - centre)
        self.grasp.width = self.state.opening()
        self.carry_rotation_table = self._table()[1].T @ self._eef_rotation()
        self.transition("lift")
        clearance = self.env.arena.target_container_spec["wall_height_m"] + CARRY_CLEARANCE_M
        lift = self._eef() + clearance * self._table()[1][:, 2]
        if not (yield from self._move(lift, speed=CARRY_SPEED_MPS, guard=self.grasp.holding)):
            self.abort("lift_failed")
            return
        self.transition("transport")
        if not (
            yield from self._move(
                lambda: self._place_target(clearance),
                speed=CARRY_SPEED_MPS,
                guard=self.grasp.holding,
                reached=self._basket_waypoint_reached,
            )
        ):
            self.abort("transport_failed")
            return
        self.transition("place")
        if not (
            yield from self._move(
                lambda: self._place_target(PLACE_CLEARANCE_M),
                speed=PLACE_SPEED_MPS,
                tolerance=PLACE_POSITION_TOLERANCE_M,
                guard=self.grasp.holding,
                reached=self._basket_waypoint_reached,
            )
        ):
            self.abort("placement_failed")
            return
        self.transition("release")
        yield from self.motion.open_gripper(OPEN_DURATION_S, command=self._command)
        self.transition("withdraw")
        if not (
            yield from self._move(self._eef() + WITHDRAW_DISTANCE_M * self._table()[1][:, 2], speed=WITHDRAW_SPEED_MPS)
        ):
            self.abort("withdrawal_failed")
            return
        self.transition("verify")
        result = yield from self.motion.wait_until(
            lambda: self.env.get_metrics()["success"]["passed"], timeout_s=VERIFY_TIMEOUT_S, command=self._command
        )
        if not result:
            self.abort("placement_not_verified")
            return
        self.verified = True
        self.transition("done")
