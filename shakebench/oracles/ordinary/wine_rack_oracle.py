"""Recover fallen bottles and place them in the rack using official contact physics.

Shared motion, grasp and IK helpers execute the task's calibrated plans. Rack
clearance, support-based recovery, pinch tracking and release checks stay here.
"""

from itertools import product

import mujoco
import numpy as np

from shakebench.environments.wine_rack import TASK_TYPE
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import RAMPED_ROTATION_CONTROL as CONTROL_PROFILE
from shakebench.oracles.ordinary.control import UNCOUPLE_POSITION_ORIENTATION, wrench_to_pose_delta
from shakebench.oracles.ordinary.grasp import (
    CARRY_SPEED_MPS,
    GRIPPER_HULL,
    OPEN_STEPS,
    PAD_CENTRE_BEHIND_SITE_M,
    PRE_GRASP_M,
    TRANSFER_RATE_RAD,
    TRANSFER_SAMPLES,
    TRANSIT_SPEED_MPS,
    VERIFY_STEPS,
    ContactGrasp,
)
from shakebench.oracles.ordinary.kinematics import (
    IK_MARGIN_MIN_RAD,
    _ArmKinematics,
    _frame,
    _rotation,
    _slerp,
    _smooth,
    _turn_angle,
    _unit,
    geom_pairs_clear,
)
from shakebench.oracles.ordinary.motion import CLOSE, OPEN
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_MINIMUM_DELTA_M as MOVE_MINIMUM_DELTA_M
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_ROTATION_LIMIT as MOVE_ROTATION_LIMIT
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_ROTATION_TOLERANCE_RAD as MOVE_ROTATION_TOLERANCE
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_STALL_DISTANCE_M as MOVE_STALL_DISTANCE_M
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_STALL_ROTATION_RAD as MOVE_STALL_ROTATION_RAD
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_TIMEOUT_STEPS as MOVE_TIMEOUT_STEPS

# Grasp search, in the rack frame (x: neck direction, away from the robot). ``beta`` turns the approach inward,
# toward the robot's centreline; ``phi`` pitches it down. Tried in this order; the best of the first few feasible
# camera-upright plans by camera uprightness and joint-limit margin is used.
# The reference excludes the 20-degree inward approach, which stalled under OSC despite passing IK.
# Negative inward angles approach from the outer side, keeping camera-upright grasps clear of the wrist limit.
BETA_INWARD_DEG = (40.0, 50.0, 30.0, 60.0, 70.0, -70.0, -60.0, -50.0, -40.0, -30.0)
# Negative pitches keep the palm closer to the robot when placing into farther randomized racks.
PHI_DEG = (5.0, 3.0, 8.0, 0.0, 10.0, -5.0, -10.0, -15.0, -20.0)
# ponytail: fixed lift and release waypoints; add intermediate grasps if extreme cross-table coverage is required.
MAX_FEASIBLE_PLANS = 6
WRIST_MARGIN_SCORE_WEIGHT = 0.1
# Cross above the bottle only when a direct, low approach to the stage would hit it.
CLEARANCE_ABOVE_TOP_M = 0.045
STAGE_BACK_M = 0.10
STAGE_UP_M = 0.12
LIFT_M = 0.14
RACK_NECK_LIFT_TOWARD_BASE_M = 0.06
WINE_EMPTY_HAND_RATE_RAD = 0.06
TRANSFER_SPEED_MPS = 0.18
# Release: the grip site (fingertips reach ~9 mm beyond it) sits this far above the cradled axis height, which puts
# the fingertips ~9 mm above the divider crowns (~102 mm) next to the centre-of-mass pinch.
RELEASE_AXIS_RISE_M = 0.053
ABOVE_M = 0.04
PLACE_SPEED_MPS = 0.05
TRIM_STEPS = 60
TRIM_GAIN = 0.3
TRIM_TOLERANCE_M = 0.0015
TRIM_MAX_M = 0.02
RETREAT_UP_M = 0.06
RETREAT_BACK_M = 0.08
WINE_EARLY_CLOSE_M = 0.02
NEAR_RIGHT_RELEASE_X_M = 0.14
NEAR_RIGHT_RELEASE_Y_M = -0.12
GRAVITY_MPS2 = 9.81
# OSC can use more wrist-roll range than the IK continuation. Prefer plans with an extra guard
# below joint 7's upper limit, retaining the true-limit fallback from the reference.
WRIST_JOINT_INDEX = 6
WRIST_GUARD_RAD = 0.6
# Any joint the IK plan leaves near a limit can still saturate under OSC; the stall then comes before the pinch
# closes, with the bottle untouched. Such stalls clear and replan from the current arm state without that plan.
MAX_PLAN_ATTEMPTS = 3
RETRYABLE_FAILURES = ("rise_stalled", "over_stalled", "stage_stalled", "approach_stalled", "descend_blocked")
UPRIGHT_COSINE_MIN = 0.99
CENTRAL_START_Y_LIMIT_M = 0.15


# Oracle parameters (SI units unless the name specifies otherwise).
WINE_BASE_GEOMETRY_M = (-0.128, 0.0339)
AIR_LEVEL_X_OFFSETS_M = (0.0, -0.04, -0.08, -0.12)
AIR_LEVEL_Y_OFFSETS_M = (0.0, -0.03, -0.06, -0.09)
BASE_DRAW_GRASP_HEIGHTS_M = (-0.08, -0.10)
BASE_DRAW_INSETS_M = (0.02, 0.025, 0.03)
STAND_GRASP_YAW_CANDIDATES_DEG = (0.0, 20.0, -20.0, 30.0, -30.0)
STAND_PLACEMENT_YAW_CANDIDATES_DEG = (0.0, 20.0, -20.0, 35.0, -35.0, 50.0, -50.0)
RACK_STAND_PITCH_CANDIDATES_DEG = (0.0, -20.0, -30.0, -45.0, 20.0, 30.0, 45.0)
PLACE_PITCH_RETRY_CANDIDATES_DEG = (-25.0, -35.0, -45.0)
ALLOW_VIBRATION = False
NECK_RETAINED_WIDTH_RATIO = 0.7
BODY_RETAINED_WIDTH_RATIO = 0.8
MIN_GRASP_WIDTH_M = 0.005
PINCH_SLIP_TOLERANCE_M = 0.005
COMMAND_LIMIT_M = 0.01
COMMAND_ROTATION_LIMIT = 0.3
DIRECT_STAGE_CLEARANCE_M = 0.005
WINE_DROP_X_M = 0.004
CENTRAL_RELEASE_RISE_M = 0.010
WINE_SIDE_PLACE_PITCH_DEG = 15.0
CENTRAL_ABOVE_CLEARANCE_M = 0.01
APPROACH_COLLISION_CLEARANCE_M = 0.005
GRASP_RISE_RETRY_M = 0.01
APPROACH_TOLERANCE_M = 0.01
RISE_TIMEOUT_STEPS = 150
OVER_COMMAND_LIMIT_M = 0.03
OVER_ROTATION_LIMIT = 0.6
OVER_TIMEOUT_STEPS = 250
STAGE_TIMEOUT_STEPS = 200
CENTRAL_EARLY_CLOSE_M = 0.005
TABLE_CONTACT_DISTANCE_M = 0.001
BASE_SETTLE_GAP_M = 0.001
BASE_SETTLE_COSINE_MIN = 0.9
BASE_SUPPORT_MARGIN_M = 0.001
BASE_DRAW_LAND_XY_TOLERANCE_M = 0.008
BASE_DRAW_LAND_GAP_M = 0.010
BASE_DRAW_TABLE_MARGIN_M = 0.005
AIR_LEVEL_TARGET_TILT_DEG = 8.0
AIR_LEVEL_RACK_CLEARANCE_M = 0.005
AIR_LEVEL_TRANSLATION_SAMPLES = 9
AIR_LEVEL_ROTATION_SAMPLES = 13
AIR_LEVEL_TABLE_CLEARANCE_M = 0.005
AIR_LEVEL_IK_MARGIN_RAD = 0.15
BASE_DRAW_GRASP_PITCH_DEG = 35.0
BASE_DRAW_DISTANCE_M = 0.24
BASE_DRAW_LIFT_M = 0.03
BASE_DRAW_PATH_SAMPLES = 7
BASE_DRAW_PALM_CLEARANCE_M = 0.003
BASE_DRAW_FINGER_CLEARANCE_M = 0.001
BASE_DRAW_TIMEOUT_STEPS = 180
BASE_DRAW_TARGET_TOLERANCE_M = 0.008
BASE_DRAW_COMMAND_LIMIT_M = 0.008
BASE_DRAW_RETREAT_UP_M = 0.06
BASE_DRAW_RETREAT_BACK_M = 0.04
BASE_DRAW_SETTLE_STEPS = 20
NECK_ENTRY_CLEARANCE_M = 0.003
WINE_NECK_GRASP_HEIGHT_M = 0.114
STAND_MIN_X_DISTANCE_M = 0.20
STAND_MAX_X_DISTANCE_M = 0.055
STAND_MAX_ABS_Y_M = 0.14
STAND_CLEAR_HEIGHT_M = 0.25
RACK_STAND_X_DISTANCE_M = 0.18
RACK_STAND_CLEARANCE_M = 0.020
STAND_APPROACH_UP_M = 0.06
STAND_APPROACH_BACK_M = 0.06
STAND_LIFT_SPEED_MPS = 0.05
STAND_LIFT_TOLERANCE_M = 0.008
STAND_LIFT_TIMEOUT_STEPS = 220
STAND_RACK_CLEARANCE_M = 0.005
STAND_UPRIGHT_TOLERANCE_DEG = 10.0
STAND_LEVEL_SPEED_MPS = 0.04
STAND_LEVEL_TOLERANCE_M = 0.008
STAND_LEVEL_TIMEOUT_STEPS = 120
STAND_TURN_TIMEOUT_STEPS = 200
STAND_TURN_STEP_DEG = 1.5
STAND_IK_REFRESH_STEPS = 10
STAND_TURN_COMMAND_LIMIT_M = 0.006
STAND_COSINE_PROGRESS = 0.001
STAND_STALL_STEPS = 60
WINE_STAND_BASE_DEPTH_M = 0.128
STAND_RAISE_TIMEOUT_STEPS = 260
STAND_SETTLE_MAX_GAP_M = 0.12
STAND_RAISE_BOTTOM_CLEARANCE_M = 0.003
STAND_RAISE_STEP_M = 0.004
STAND_RAISE_BRAKING_ANGLE_DEG = 40.0
STAND_RAISE_SLOW_STEP_M = 0.002
STAND_HEIGHT_OVERSHOOT_M = 0.03
STAND_MIN_HEIGHT_RANGE_M = 0.01
STAND_RAISE_COMMAND_LIMIT_M = 0.02
STAND_RAISE_COSINE_PROGRESS = 0.002
STAND_LOWER_TIMEOUT_STEPS = 150
STAND_RELEASE_TILT_DEG = 15.0
STAND_SETTLE_STEPS = 20
STAND_LOWER_MIN_STEP_M = 0.0003
STAND_LOWER_COMMAND_LIMIT_M = 0.008
STAND_SETTLE_MAX_SPIN_RAD_S = 0.3
STAND_FINAL_TILT_DEG = 2.0
STAND_FINAL_MAX_SPIN_RAD_S = 0.15
STAND_NO_SUPPORT_STEPS = 10
STAND_RETREAT_UP_M = 0.05
STAND_RETREAT_BACK_M = 0.05
WINE_VERIFY_STEPS = 240
STAND_VERIFY_MAX_ANGULAR_SPEED_RAD_S = 0.05
STAND_VERIFY_MAX_LINEAR_SPEED_MPS = 0.005
CARRY_LIFT_TOLERANCE_M = 0.008
CARRY_LIFT_TIMEOUT_STEPS = 120
TRANSFER_COMMAND_LIMIT_M = 0.03
DIRECT_TRANSFER_COMMAND_LIMIT_M = 0.01
TRANSFER_ROTATION_LIMIT = 0.5
ABOVE_TOLERANCE_M = 0.018
ABOVE_TIMEOUT_STEPS = 250
CENTRAL_RELEASE_TOLERANCE_M = 0.008
SIDE_RELEASE_TOLERANCE_M = 0.040
RELEASE_ROTATION_TOLERANCE_RAD = 0.05
CENTRAL_LOWER_TOLERANCE_M = 0.003
SIDE_LOWER_TOLERANCE_M = 0.020
LOWER_TIMEOUT_STEPS = 150
FINAL_RELEASE_TOLERANCE_M = 0.004
MOVE_POSITION_TOLERANCE_M = 0.003
DIRECTION_EPS = 1e-6
PINCH_STABLE_STEPS = 3
LYING_MAX_TILT_FROM_TABLE_DEG = 45.0
LYING_GRASP_PITCHES_DEG = (0.0, 15.0, -15.0, 20.0, 25.0, 30.0, -30.0, 45.0, -45.0)
LYING_BODY_SITE_RISE_M = 0.0164
LYING_POCKET_X_M = -0.16
LYING_RELEASE_TILT_MAX_DEG = 5.0
LEANING_BASE_FIRST_PITCH_DEG = 8.0


class WineRackOracle(ShakeBenchOracle):
    """Recover and align a bottle, then release it neck-first into its rack slot.

    Reuses the shared velocity-ramped delta-OSC commands, bounded moves, pinch check and retreat legs;
    only the task state, the plan and the release differ.
    """

    control_profile = CONTROL_PROFILE
    move_rotation_tolerance = MOVE_ROTATION_TOLERANCE
    move_minimum_delta_m = MOVE_MINIMUM_DELTA_M
    move_stall_distance_m = MOVE_STALL_DISTANCE_M
    move_stall_rotation_rad = MOVE_STALL_ROTATION_RAD
    move_timeout_steps = MOVE_TIMEOUT_STEPS
    move_rotation_limit = MOVE_ROTATION_LIMIT

    def __init__(self, env, *, allow_vibration=ALLOW_VIBRATION):
        self._allow_vibration = allow_vibration
        super().__init__(env)

    def _initialize_task(self):
        self.grasp = ContactGrasp(
            self,
            contacts=self._touched,
            pads=lambda: self.pads,
            object_pose=self._object,
            table=self._table,
            points=lambda: self._points,
            pinched=self._pinched,
            holding=self._holding,
        )
        env = self.env
        if env.task_state["task"]["task_type"] != TASK_TYPE:
            raise ValueError("WineRackOracle requires a wine_rack task state")
        if env.physics_profile.status != "official_immutable":
            raise ValueError("WineRackOracle requires the official physics profile")
        if env.deck_driver.trajectory.level_scale != 0.0 and not (
            self._allow_vibration and env.task_state["task"]["version"] == 11
        ):
            raise ValueError(
                "WineRackOracle requires static gamma=0 excitation; version11 explicit vibration validation only"
            )
        model = env.sim.model
        self.location = env.task_state["location"]
        robot = env.robots[0]
        self.controller.uncoupling = UNCOUPLE_POSITION_ORIENTATION
        self.worktable = model.body_name2id(env.worktable_body_name)
        self.base = env.sim.data.xpos[model.body_name2id(robot.robot_model.root_body)].copy()
        self.pads = {model.geom_name2id(f"gripper0_right_finger{index}_pad_collision") for index in (1, 2)}
        self.finger_contacts = tuple(
            {
                model.geom_name2id(f"gripper0_right_finger{index}_pad_collision"),
                model.geom_name2id(f"gripper0_right_finger{index}_collision"),
            }
            for index in (1, 2)
        )
        self.gripper_geom_ids = {model.geom_name2id(name) for name in model.geom_names if name.startswith("gripper0_")}
        self.hand_collision_geoms = {
            geom for geom in self.gripper_geom_ids if model.geom_contype[geom] or model.geom_conaffinity[geom]
        }
        self.slot_site = model.site_name2id(f"wine_rack_{self.location}_target")
        self._arm_dofs = np.array(robot._ref_joint_vel_indexes)
        self._points = env.bottle_points
        self.grip = OPEN
        self._loaded = False
        self._neck_pinch = False
        self._pinch_step = -1
        self._pinch_streak = 0
        self._base_draw_attempted = False
        self._trim = np.zeros(3)
        # Replans after a stall before the pinch. Such episodes contain the detour; filter them if unwanted.
        self.retries = 0
        self.orientation = self._eef_rotation()
        self.motion.hold_target = self._eef()

    # --- state -------------------------------------------------------------------------------------------

    def _object(self):
        data = self.env.sim.data._data
        body = self.env.bottle_body_id
        return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def _touched(self):
        return self.state.touching_geoms(self.env.bottle_geom_ids, self.gripper_geom_ids)

    def _rack(self):
        data = self.env.sim.data._data
        body = self.env.rack_body_id
        return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def _pinched(self):
        touched = self._touched()
        # The wine collision hull can load both finger shells before either inset pad touches.
        # The subsequent lift and transfer still verify that the bottle follows the pinch.
        return self.pads <= touched or all(side & touched for side in self.finger_contacts)

    def _track_pinch(self):
        """Track real sliding inside a sustained, closed bilateral pinch.

        The original 15 mm anchor check remains the fallback when contacts drop out.
        Three measured pinches and retained jaw width exclude transient contact on closing air.
        """
        if getattr(self, "_pinch_step", -1) == self.steps:
            return
        previous = getattr(self, "_pinch_step", -2)
        self._pinch_step = self.steps
        # The neck rolls from the 28 mm cap onto its 20 mm shaft during extraction.
        retained_width = (
            NECK_RETAINED_WIDTH_RATIO if getattr(self, "_neck_pinch", False) else BODY_RETAINED_WIDTH_RATIO
        ) * self.grasp.width
        stable = (
            self.grip > 0 and self.grasp.width > MIN_GRASP_WIDTH_M and self.grasp.finger_opening() >= retained_width
        )
        stable = stable and self._pinched()
        self._pinch_streak = (
            (getattr(self, "_pinch_streak", 0) + 1 if previous == self.steps - 1 else 1) if stable else 0
        )
        if self._pinch_streak >= PINCH_STABLE_STEPS:
            centre, rotation = self._object()
            local = rotation.T @ (self.grasp.pad_centre() - centre)
            slip = float(np.linalg.norm(local - self.grasp.local_point))
            if slip > PINCH_SLIP_TOLERANCE_M:
                self._log("pinch_slide", distance_m=slip)
                self.grasp.local_point = local

    def _holding(self):
        self._track_pinch()
        return self.grasp.holding()

    # --- control -----------------------------------------------------------------------------------------

    def _payload_offset(self, rotational=False):
        """Compensate the held bottle's force or moment through the corresponding OSC task inertia."""
        model, data = self.env.sim.model._model, self.env.sim.data._data
        jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, self.site)
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, full, data.qM)
        mass = full[np.ix_(self._arm_dofs, self._arm_dofs)]
        weight = model.body_mass[self.env.bottle_body_id] * GRAVITY_MPS2 * self._table()[1][:, 2]
        moment = np.cross(data.xipos[self.env.bottle_body_id] - data.site_xpos[self.site], weight)
        if not self.controller.uncoupling:
            jacobian = np.vstack((jacp, jacr))[:, self._arm_dofs]
            offset = wrench_to_pose_delta(mass, jacobian, np.r_[weight, moment], self.controller.kp)
            return offset[3:] if rotational else offset[:3]
        jacobian = (jacr if rotational else jacp)[:, self._arm_dofs]
        gains = self.controller.kp[3:] if rotational else self.controller.kp[:3]
        return wrench_to_pose_delta(mass, jacobian, moment if rotational else weight, gains)

    def _command(self, target, limit=COMMAND_LIMIT_M, rotation_limit=COMMAND_ROTATION_LIMIT):
        self._track_pinch()
        return self.motion.command(
            target,
            limit=limit,
            rotation_limit=rotation_limit,
            compensation=self._payload_compensation,
        )

    def _payload_compensation(self):
        """Add load support after motion clipping so braking cannot remove it."""
        linear, angular = np.zeros(3), np.zeros(3)
        if self._loaded:
            linear = self._payload_offset() + self._trim
            if not self._neck_pinch and abs(self.env.task_state["object_xy_m"][1]) < CENTRAL_START_Y_LIMIT_M:
                angular = self._payload_offset(rotational=True)
        return linear, angular

    # --- plan --------------------------------------------------------------------------------------------

    @staticmethod
    def _direct_stage_clear(eef, eef_rotation, stage, start, bottle_points, top, up):
        """Conservatively reject a low sweep through the standing bottle or table."""
        lower, upper = (
            GRIPPER_HULL.min(axis=0) - DIRECT_STAGE_CLEARANCE_M,
            GRIPPER_HULL.max(axis=0) + DIRECT_STAGE_CLEARANCE_M,
        )
        for fraction in np.linspace(0.0, 1.0, TRANSFER_SAMPLES):
            position = eef + fraction * (stage - eef)
            rotation = _slerp(eef_rotation, start, fraction)
            if np.min((position + GRIPPER_HULL @ rotation.T - top) @ up) < DIRECT_STAGE_CLEARANCE_M:
                return False
            local = (bottle_points - position) @ rotation
            if np.any(np.all((local >= lower) & (local <= upper), axis=1)):
                return False
        return True

    def _plan(self, kinematics, guarded=None, exclude=(), grasp_rise_m=0.0, place_pitch_deg=None):
        """Search pinch directions whose whole arm path stays clear of the joint limits.

        Prefer a camera-upright pinch, then joint-limit margin. With ``guarded`` (kinematics with a lowered
        joint-7 upper limit), plans feasible there too are preferred within each camera orientation.
        ``exclude`` holds (phi, inward, closing sign) keys of plans that already stalled.
        """
        model, data = self.env.sim.model._model, self.env.sim.data._data
        top, table = self._table()
        up = table[:, 2]
        # Native geom bounds include both the rack's meshes and its box-shaped feet/end blocks.
        rack_ids = [self.env.sim.model.geom_name2id(name) for name in self.env.rack_geom_names]
        bounds = model.geom_aabb[rack_ids]
        rotations = data.geom_xmat[rack_ids].reshape(-1, 3, 3)
        centres = data.geom_xpos[rack_ids] + np.einsum("nij,nj->ni", rotations, bounds[:, :3])
        heights = centres @ up + np.sum(np.abs(np.einsum("nij,i->nj", rotations, up)) * bounds[:, 3:], axis=1)
        obstacle_top = top + (float(np.max(heights)) - float(top @ up)) * up
        rack_position, rack = self._rack()
        centre_of_mass = data.xipos[self.env.bottle_body_id].copy()
        grasp_site = centre_of_mass + grasp_rise_m * up
        axial_com = float(model.body_ipos[self.env.bottle_body_id][2])
        # The bottle settles toward the near end; shift the drop point to load both support rails.
        central_start = abs(self.env.task_state["object_xy_m"][1]) < CENTRAL_START_Y_LIMIT_M
        drop_x = 0.0 if central_start else WINE_DROP_X_M
        release_rise = RELEASE_AXIS_RISE_M + (CENTRAL_RELEASE_RISE_M if central_start else 0.0)
        release = (
            data.site_xpos[self.slot_site]
            + rack @ [axial_com + drop_x + (grasp_rise_m if central_start else 0.0), 0.0, 0.0]
            + release_rise * up
        )
        side = 1.0 if (rack.T @ (centre_of_mass - rack_position))[1] >= 0.0 else -1.0
        centre, rotation = self._object()
        bottle_points = centre + self.env.bottle_points @ rotation.T
        bottle_top = float(np.max(bottle_points @ up))
        eef, eef_rotation = self._eef(), self._eef_rotation()
        camera = self.env.sim.model.camera_name2id("robot0_eye_in_hand")
        camera_up_local = eef_rotation.T @ data.cam_xmat[camera].reshape(3, 3)[:, 1]
        clearance = max(bottle_top + CLEARANCE_ABOVE_TOP_M, float(eef @ up))
        rise = eef + (clearance - float(eef @ up)) * up
        feasible = []
        for phi_deg in PHI_DEG:
            phi = np.radians(phi_deg)
            for inward_deg, sign in ((inward, sign) for inward in BETA_INWARD_DEG for sign in (1.0, -1.0)):
                if (phi_deg, inward_deg, sign) in exclude:
                    continue
                beta = -side * np.radians(inward_deg)
                approach = rack @ [np.cos(phi) * np.cos(beta), np.cos(phi) * np.sin(beta), -np.sin(phi)]
                # The fingers are symmetric: both closing senses make the same pinch, 180 degrees of wrist apart.
                closing = sign * (rack @ [-np.sin(beta), np.cos(beta), 0.0])
                start = _frame(closing, approach)
                wrist_up_cosine = float(up @ start @ camera_up_local)
                place_phi = (
                    np.radians(-WINE_SIDE_PLACE_PITCH_DEG if place_pitch_deg is None else place_pitch_deg)
                    if central_start
                    else phi
                )
                end = _frame(sign * rack[:, 1], rack @ [-np.sin(place_phi), 0.0, -np.cos(place_phi)])
                horizontal = _unit(approach - up * np.dot(approach, up))
                stage = grasp_site - STAGE_BACK_M * horizontal + STAGE_UP_M * up
                over = stage + (clearance - float(stage @ up)) * up
                lift = grasp_site + LIFT_M * up
                above = release + (CENTRAL_ABOVE_CLEARANCE_M if central_start else ABOVE_M) * up
                withdrawal = RETREAT_UP_M * up - RETREAT_BACK_M * rack[:, 0]
                retreat = release + withdrawal
                direct_stage = self._direct_stage_clear(eef, eef_rotation, stage, start, bottle_points, top, up)
                poses = [
                    *([(stage, start)] if direct_stage else [(rise, eef_rotation), (over, start), (stage, start)]),
                    (grasp_site - PRE_GRASP_M * approach, start),
                    (grasp_site, start),
                    (lift, start),
                    (lift, end),
                    (above, end),
                    (release, end),
                    (retreat, end),
                ]
                grasp_poses = poses[:-5]
                bump = self.grasp.transfer_bump(grasp_site, start, end, lift, above, obstacle_top, up)
                serial_poses = poses
                if bump is not None:
                    poses = (
                        poses[:-4]
                        + [
                            self.grasp.transfer_pose(lift, above, start, end, bump, fraction, up)
                            for fraction in np.linspace(0.0, 1.0, TRANSFER_SAMPLES)[1:]
                        ]
                        + poses[-2:]
                    )
                margin = kinematics.path_margin(poses)
                guard_margin = (
                    guarded.path_margin(poses) if guarded is not None and margin >= IK_MARGIN_MIN_RAD else margin
                )
                if bump is not None and min(margin, guard_margin) < IK_MARGIN_MIN_RAD:
                    # Keep the proven turn-then-carry route when the shorter route loses reachability.
                    poses, bump = serial_poses, None
                    margin = kinematics.path_margin(poses)
                    guard_margin = (
                        guarded.path_margin(poses) if guarded is not None and margin >= IK_MARGIN_MIN_RAD else margin
                    )
                if margin < IK_MARGIN_MIN_RAD and direct_stage:
                    # A collision-free shortcut can still leave the IK branch; use the elevated entry instead.
                    direct_stage = False
                    poses = [(rise, eef_rotation), (over, start), *poses]
                    margin = kinematics.path_margin(poses)
                    guard_margin = (
                        guarded.path_margin(poses) if guarded is not None and margin >= IK_MARGIN_MIN_RAD else margin
                    )
                if margin < IK_MARGIN_MIN_RAD:
                    continue
                entry = (
                    grasp_poses
                    if direct_stage
                    else [(rise, eef_rotation), (over, start), (stage, start), *grasp_poses[-2:]]
                )
                if kinematics.path_margin(entry) < IK_MARGIN_MIN_RAD:
                    continue
                # Guarded joint-limit IK can still put link 5 through the tabletop at the pinch.
                table_geom = model.geom("table_collision").id
                if any(
                    mujoco.mj_geomDistance(
                        model,
                        kinematics.data,
                        table_geom,
                        model.geom(name).id,
                        APPROACH_COLLISION_CLEARANCE_M,
                        None,
                    )
                    < APPROACH_COLLISION_CLEARANCE_M
                    for name in self.env.robots[0].robot_model.contact_geoms
                ):
                    continue
                feasible.append(
                    {
                        "key": (phi_deg, inward_deg, sign),
                        "grasp_rise_m": grasp_rise_m,
                        "wrist_upright": wrist_up_cosine > 0.0,
                        "wrist_up_cosine": wrist_up_cosine,
                        "guarded": guard_margin >= IK_MARGIN_MIN_RAD,
                        "guard_margin_rad": guard_margin,
                        "direct_stage": direct_stage,
                        "grasp_poses": entry,
                        "rise": rise,
                        "rise_rotation": eef_rotation,
                        "over": over,
                        "stage": stage,
                        "site": grasp_site,
                        "lift": lift,
                        "above": above,
                        "release": release,
                        "withdrawal": withdrawal,
                        "start": start,
                        "end": end,
                        "turn_rad": _turn_angle(start, end),
                        "transfer_bump_m": bump,
                        "beta_deg": float(np.degrees(beta)),
                        "phi_deg": phi_deg,
                        "place_phi_deg": float(np.degrees(place_phi)),
                        "margin_rad": margin,
                    }
                )
                if sum(plan["guarded"] and plan["wrist_upright"] for plan in feasible) >= MAX_FEASIBLE_PLANS:
                    return self._best(feasible)
        if grasp_rise_m == 0.0 and not any(plan["wrist_upright"] for plan in feasible):
            # A pinch 10 mm above COM clears the arm. The unchanged release shifts the bottle 10 mm toward
            # the robot, inside the rack's end clearance; support and containment must still verify after drop.
            raised = self._plan(
                kinematics, guarded, exclude, grasp_rise_m=GRASP_RISE_RETRY_M, place_pitch_deg=place_pitch_deg
            )
            if raised is not None and raised["wrist_upright"]:
                return raised
        return self._best(feasible)

    @staticmethod
    def _best(feasible):
        """Prefer upright, guarded paths, then synchronous transfers and camera levelness."""
        if not feasible:
            return None
        return max(
            feasible,
            key=lambda plan: (
                plan["wrist_upright"],
                plan["guarded"],
                plan["transfer_bump_m"] is not None,
                plan["wrist_up_cosine"] + WRIST_MARGIN_SCORE_WEIGHT * plan["margin_rad"],
                plan["guard_margin_rad"],
                plan["margin_rad"],
            ),
        )

    # --- episode -----------------------------------------------------------------------------------------

    def _reach_and_pinch(self, plan):
        """Reach the safe stage behind the bottle, then approach and pinch."""
        direct_stage = plan.get("direct_stage", False)
        if not direct_stage:
            self.phase = "rise"
            self.orientation = plan["rise_rotation"]
            if not (
                yield from self._move(
                    plan["rise"], speed=TRANSIT_SPEED_MPS, tolerance=APPROACH_TOLERANCE_M, timeout=RISE_TIMEOUT_STEPS
                )
            ):
                self._stop("rise_stalled")
                return False
        self.phase = "stage" if direct_stage else "over"
        position, rotation = self._eef(), self._eef_rotation()
        target = plan["stage"] if direct_stage else plan["over"]
        distance = np.linalg.norm(target - position)
        angle = _turn_angle(rotation, plan["start"])
        # Follow the IK's straight/shortest-arc path without jumping the OSC orientation goal.
        transit_steps = max(distance / (TRANSIT_SPEED_MPS * self.control_dt), angle / WINE_EMPTY_HAND_RATE_RAD)
        count = max(1, int(np.ceil(1.875 * transit_steps)))
        for index in range(1, count + 1):
            time = index / count
            fraction = _smooth(time)
            self.orientation = _slerp(rotation, plan["start"], fraction)
            yield self._command(
                position + fraction * (target - position),
                limit=OVER_COMMAND_LIMIT_M,
                rotation_limit=OVER_ROTATION_LIMIT,
            )
        if not (
            yield from self._move(
                target,
                speed=TRANSIT_SPEED_MPS,
                tolerance=APPROACH_TOLERANCE_M,
                timeout=OVER_TIMEOUT_STEPS,
                rotation_limit=OVER_ROTATION_LIMIT,
            )
        ):
            self._stop("stage_stalled" if direct_stage else "over_stalled")
            return False
        if not direct_stage:
            self.phase = "stage"
            if not (
                yield from self._move(
                    plan["stage"], speed=TRANSIT_SPEED_MPS, tolerance=APPROACH_TOLERANCE_M, timeout=STAGE_TIMEOUT_STEPS
                )
            ):
                self._stop("stage_stalled")
                return False
        if nullspace := plan.get("grasp_nullspace"):
            self.controller.initial_joint = nullspace["joints"]
            self._log("grasp_nullspace", **nullspace)
        central_start = abs(self.env.task_state["object_xy_m"][1]) < CENTRAL_START_Y_LIMIT_M
        early_close = CENTRAL_EARLY_CLOSE_M if central_start else WINE_EARLY_CLOSE_M
        return (yield from self.grasp.grasp(plan["site"], early_close=plan.get("early_close_m", early_close)))

    def _run(self):
        if self.grasp.up_cosine() < UPRIGHT_COSINE_MIN:
            self._log("fallen_start", up_cosine=self.grasp.up_cosine())
            if self.grasp.up_cosine() < np.sin(np.radians(LYING_MAX_TILT_FROM_TABLE_DEG)):
                yield from self._run_lying()
                return
            if not (yield from self._stand_fallen()):
                return
            self._log("handover_to_wine_rack_oracle")
        yield from self._run_upright()

    def _lying_plan(self, *, table_only=False):
        """Pinch the exposed body, draw clear of the rack and turn at table height before lifting."""
        top, table = self._table()
        up = table[:, 2]
        centre, bottle = self._object()
        axis, closing = self.grasp.horizontal_object_axes()
        rack = self._rack()[1]
        level_axis = np.cross(bottle[:, 2], axis)
        level_angle = np.arctan2(np.linalg.norm(level_axis), bottle[:, 2] @ axis)
        level = _rotation(level_axis, level_angle) if level_angle > DIRECTION_EPS else np.eye(3)
        yaw = np.arctan2(up @ np.cross(axis, rack[:, 0]), axis @ rack[:, 0])
        turn = _rotation(up, yaw) @ level
        pocket = top + table @ [LYING_POCKET_X_M, 0.0, 0.0]
        best = None
        base = self.env.d.xpos[self.env.m.body(self.env.robot_base_body_name).id]
        best_score = None
        for compensate_tilt, sign, pitch in product((False, True), (1.0, -1.0), LYING_GRASP_PITCHES_DEG):
            if compensate_tilt and best is not None:
                break
            start = _rotation(closing, np.radians(pitch)) @ _frame(sign * closing, -up)
            if compensate_tilt:
                # Counter the bottle's lean so leveling preserves a reachable wrist pitch at the rack.
                start = level.T @ start
            # The upper-cylinder pinch leaves the palm clear of the 34 mm body radius.
            site = self.env.sim.data._data.xipos[self.env.bottle_body_id] - LYING_BODY_SITE_RISE_M * start[:, 2]
            if not self._neck_entry_clear(_ArmKinematics(self.env), site, start):
                continue
            offset = site - centre
            draw = pocket + ((centre - top) @ up) * up + offset
            level_rotation, end = level @ start, turn @ start
            level_height = -float(np.min(self._points @ (level @ bottle).T @ up))
            low = pocket + level_height * up + level @ offset
            turned = pocket + level_height * up + turn @ offset
            lift = turned + LIFT_M * up
            drop_x = WINE_DROP_X_M
            release = (
                self.env.sim.data.site_xpos[self.slot_site]
                + drop_x * rack[:, 0]
                + RELEASE_AXIS_RISE_M * up
                + turn @ offset
            )
            above = release + ABOVE_M * up
            stage = site - PRE_GRASP_M * start[:, 2]
            poses = [(stage, start), (site, start), (draw, start), (low, level_rotation)]
            poses += [
                (
                    pocket + level_height * up + _rotation(up, yaw * f) @ level @ offset,
                    _rotation(up, yaw * f) @ level_rotation,
                )
                for f in np.linspace(0, 1, TRANSFER_SAMPLES)[1:]
            ]
            if not table_only:
                poses += [(lift, end), (above, end), (release, end)]
            kin = _ArmKinematics(self.env)
            margin = kin.path_margin(poses)
            # On a table-only draw, an inward pre-grasp keeps the elbow bent at the far edge.
            # The second grasp is planned independently once the bottle has been drawn closer.
            score = (-np.linalg.norm((table.T @ (stage - base))[:2]), margin) if table_only else (margin,)
            if margin >= IK_MARGIN_MIN_RAD and (best_score is None or score > best_score):
                best_score = score
                best = dict(
                    start=start,
                    site=site,
                    stage=stage,
                    draw=draw,
                    low=low,
                    level=level_rotation,
                    end=end,
                    lift=lift,
                    above=above,
                    release=release,
                    yaw=yaw,
                    pocket=pocket + level_height * up,
                    offset=level @ offset,
                    margin=margin,
                )
        return best

    def _run_lying(self, *, second_grasp=False):
        rack_supported = self.env.get_metrics()["privileged"]["rack_contact"]
        plan = self._lying_plan()
        regrasp = plan is None and not second_grasp
        if regrasp:
            plan = self._lying_plan(table_only=True)
        if plan is None:
            self._stop("no_reachable_body_recovery")
            return
        self._log("lying_plan", margin_rad=plan["margin"], yaw_rad=plan["yaw"], site=plan["site"])
        kin = _ArmKinematics(self.env)
        kin.path_margin([(plan["stage"], plan["start"]), (plan["site"], plan["start"])])
        self.controller.initial_joint = kin.end_joints.copy()
        approach = dict(plan, direct_stage=True, early_close_m=0.0)
        if not (yield from self._reach_and_pinch(approach)):
            return
        self._loaded = True
        draw_speed = STAND_LEVEL_SPEED_MPS
        if regrasp:
            # A fast tabletop draw lets the wine bottle slide in the fingers.
            draw_speed = STAND_LIFT_SPEED_MPS
        for phase, target, orientation, speed in (
            ("lying_draw", plan["draw"], plan["start"], draw_speed),
            ("lying_lower", plan["low"], plan["level"], STAND_LEVEL_SPEED_MPS),
        ):
            self.phase, self.orientation = phase, orientation
            if not (
                yield from self._move(
                    target,
                    speed=speed,
                    tolerance=FINAL_RELEASE_TOLERANCE_M,
                    timeout=STAND_LIFT_TIMEOUT_STEPS,
                )
            ):
                self._log(
                    phase + "_error",
                    position_error_m=target - self._eef(),
                    rotation_error_rad=self._orientation_error(),
                )
                self._stop(phase + "_stalled")
                return
            if not self._holding():
                self._stop(phase + "_lost_grasp")
                return
        self.phase = "lying_turn"
        count = max(1, int(np.ceil(1.875 * abs(plan["yaw"]) / TRANSFER_RATE_RAD)))
        up = self._table()[1][:, 2]
        for index in range(1, count + 1):
            turn = _rotation(up, plan["yaw"] * _smooth(index / count))
            self.orientation = turn @ plan["level"]
            yield self._command(plan["pocket"] + turn @ plan["offset"])
            if not self._holding():
                self._stop("lying_turn_lost_grasp")
                return
        if regrasp:
            self.phase = "lying_regrasp"
            if self.grasp.bottom_gap(self._table()[0], up) > FINAL_RELEASE_TOLERANCE_M:
                self._stop("lying_regrasp_above_table")
                return
            yield from self.grasp.open()
            self._loaded = False
            if not (yield from self.grasp.retreat_leg(BASE_DRAW_RETREAT_UP_M * up)) or not self._table_contact():
                self._stop("lying_regrasp_not_clear")
                return
            yield from self._run_lying(second_grasp=True)
            return
        for phase, target in (
            ("lying_lift", plan["lift"]),
            ("lying_carry", plan["above"]),
            ("lying_release_position", plan["release"]),
        ):
            self.phase = phase
            fallback = None
            if phase == "lying_release_position":
                correction = self._lying_release_correction()
                drop_x = WINE_DROP_X_M
                target = self._centred_release(target) + drop_x * self._rack()[1][:, 0]
                wrist = self._eef_rotation()
                offset = self._object()[0] - self._eef()
                tilted = abs(self._rack()[1][:, 2] @ self._object()[1][:, 2]) > np.sin(
                    np.radians(LYING_RELEASE_TILT_MAX_DEG)
                )
                if rack_supported:
                    base_first = (
                        _rotation(self._rack()[1][:, 1], -np.radians(LEANING_BASE_FIRST_PITCH_DEG)) @ correction
                    )
                    base_target = target + offset - base_first @ offset if tilted else target
                    if _ArmKinematics(self.env).path_margin([(base_target, base_first @ wrist)]) >= IK_MARGIN_MIN_RAD:
                        fallback = (target + (offset - correction @ offset) if tilted else target, correction @ wrist)
                        correction = base_first
                        self._log("base_first_release")
                self.orientation = correction @ wrist
                if tilted:
                    target += offset - correction @ offset
            speed = CARRY_SPEED_MPS if second_grasp and phase != "lying_release_position" else PLACE_SPEED_MPS
            while True:
                kin = _ArmKinematics(self.env)
                joints, reachable = kin.solve(target, self.orientation)
                if reachable:
                    self.controller.initial_joint = joints
                if (
                    yield from self._move(
                        target, speed=speed, tolerance=FINAL_RELEASE_TOLERANCE_M, timeout=ABOVE_TIMEOUT_STEPS
                    )
                ):
                    break
                if phase == "lying_release_position" and self._holding():
                    self._log("release_trim_retry", error_m=np.linalg.norm(target - self._eef()))
                    reached = yield from self._trim_release(
                        target, integrate_within=SIDE_LOWER_TOLERANCE_M, extend_clear_approach=True
                    )
                    self._trim.fill(0)
                    if reached and self.env.get_metrics()["success"]["subconditions"]["aligned"]:
                        break
                    if fallback is not None and self._holding():
                        target, self.orientation = fallback
                        fallback = None
                        if _ArmKinematics(self.env).path_margin([(target, self.orientation)]) >= IK_MARGIN_MIN_RAD:
                            self._log("retry_level_release")
                            continue
                self._stop(phase + "_stalled")
                return
            if not self._holding():
                self._stop(phase + "_lost_grasp")
                return
        self.phase = "lying_seat"
        rack_geoms = self.env.roles["rack_geoms"]
        held = self.env.bottle_geom_ids | self.hand_collision_geoms
        pairs = tuple(product(held, rack_geoms))
        target = self._eef().copy()
        step_m = PLACE_SPEED_MPS * self.control_dt
        for _ in range(int(RELEASE_AXIS_RISE_M / step_m)):
            if not geom_pairs_clear(self.env.m, self.env.d, pairs, STAND_RACK_CLEARANCE_M):
                break
            if not self._holding():
                self._stop("lying_seat_lost_grasp")
                return
            target -= step_m * up
            yield self._command(target, limit=step_m)
        self._log(
            "release",
            bottle_in_rack_m=self._rack()[1].T @ (self._object()[0] - self._rack()[0]),
            bottle_axis_rack=self._rack()[1].T @ self._object()[1][:, 2],
        )
        yield from self._drop(
            RETREAT_UP_M * up - RETREAT_BACK_M * self._rack()[1][:, 0], verify_steps=WINE_VERIFY_STEPS
        )

    def _lying_release_correction(self):
        """Correct measured in-hand sag before releasing, without standing the bottle."""
        rack = self._rack()[1]
        axis = rack.T @ self._object()[1][:, 2]
        yaw = _rotation(rack[:, 2], -np.arctan2(axis[1], axis[0]))
        pitch = np.arcsin(np.clip(axis[2], -1, 1))
        limit = np.radians(LYING_RELEASE_TILT_MAX_DEG)
        return _rotation(rack[:, 1], pitch - np.clip(pitch, -limit, limit)) @ yaw

    def _table_contact(self):
        data, model = self.env.sim.data._data, self.env.sim.model._model
        table = model.geom("table_collision").id
        return any(
            c.dist <= TABLE_CONTACT_DISTANCE_M and table in c.geom and bool(set(c.geom) & self.env.bottle_geom_ids)
            for c in data.contact[: data.ncon]
        )

    def _base_can_settle(self, *, gap_limit=BASE_SETTLE_GAP_M):
        """Release near the table only when the measured COM lies inside the base rim.

        A near-zero positive collision gap may produce no contact yet. Opening here lets
        gravity finish the landing; the later upright check still requires real contact.
        """
        if self.grasp.up_cosine() < BASE_SETTLE_COSINE_MIN:
            return False
        base_z, radius = WINE_BASE_GEOMETRY_M
        centre, rotation = self._object()
        top, table = self._table()
        up = table[:, 2]
        lowest = self.grasp.bottom_gap(top, up)
        if lowest > gap_limit:
            return False
        offset = self.env.sim.data._data.xipos[self.env.bottle_body_id] - centre - base_z * rotation[:, 2]
        planar = offset - (offset @ up) * up
        # A tilted circular rim projects to an ellipse. Its inscribed circle is
        # conservative for every lean direction, unlike the unprojected radius.
        return np.linalg.norm(planar) < radius * self.grasp.up_cosine() - BASE_SUPPORT_MARGIN_M

    def _base_draw_can_land(self, target):
        """Allow a short gravity landing after the measured horizontal draw is complete."""
        if self.env.get_metrics()["privileged"]["rack_contact"]:
            return False
        top, table = self._table()
        if np.linalg.norm((table.T @ (self._eef() - target))[:2]) > BASE_DRAW_LAND_XY_TOLERANCE_M:
            return False
        centre, rotation = self._object()
        points = (centre + self._points @ rotation.T - top) @ table
        model = self.env.sim.model._model
        half_size = model.geom_size[model.geom("table_collision").id, :2]
        return np.min(points[:, 2]) <= BASE_DRAW_LAND_GAP_M and np.all(
            np.abs(points[:, :2]) < half_size - BASE_DRAW_TABLE_MARGIN_M
        )

    def _air_level_pocket(self):
        """Find room for the measured bottle to turn, checking the entire held-object path."""
        top, table = self._table()
        up, start, wrist = table[:, 2], self._eef(), self._eef_rotation()
        centre, bottle = self._object()
        axis = bottle[:, 2]
        tilt = np.arctan2(np.linalg.norm(np.cross(axis, up)), axis @ up)
        goal = _rotation(_unit(np.cross(axis, up)), max(0.0, tilt - np.radians(AIR_LEVEL_TARGET_TILT_DEG))) @ wrist
        held = (centre + self._points @ bottle.T - start) @ wrist
        model, data = self.env.sim.model._model, self.env.sim.data._data
        rack_points = []
        corners = np.array(list(product((-1, 1), repeat=3)))
        for name in self.env.rack_geom_names:
            g = model.geom(name).id
            bounds = model.geom_aabb[g]
            points = bounds[:3] + corners * bounds[3:]
            world = data.geom_xpos[g] + points @ data.geom_xmat[g].reshape(3, 3).T
            rack_points.append((world - top) @ table)
        rack_points = np.concatenate(rack_points)
        lo, hi = rack_points.min(0) - AIR_LEVEL_RACK_CLEARANCE_M, rack_points.max(0) + AIR_LEVEL_RACK_CLEARANCE_M
        offsets = sorted(product(AIR_LEVEL_X_OFFSETS_M, AIR_LEVEL_Y_OFFSETS_M), key=lambda p: np.linalg.norm(p))
        for dx, dz in offsets:
            point = start + dx * table[:, 0] + dz * up
            poses = [(start + f * (point - start), wrist) for f in np.linspace(0, 1, AIR_LEVEL_TRANSLATION_SAMPLES)]
            poses += [(point, _slerp(wrist, goal, f)) for f in np.linspace(0, 1, AIR_LEVEL_ROTATION_SAMPLES)]
            clear = True
            for pos, rot in poses:
                p = (pos + held @ rot.T - top) @ table
                if p[:, 2].min() < AIR_LEVEL_TABLE_CLEARANCE_M or not (np.any(p.max(0) < lo) or np.any(p.min(0) > hi)):
                    clear = False
                    break
            if not clear:
                continue
            kin = _ArmKinematics(self.env)
            margin = kin.path_margin([(point, wrist), (point, goal)])
            if margin >= AIR_LEVEL_IK_MARGIN_RAD:
                return point, margin
        return None

    def _draw_fallen_from_rack(self):
        """Draw an inaccessible neck into reach using the exposed base, then regrasp.

        Natural forward falls can leave the neck beyond the arm workspace. The
        bottle stays physically supported while it slides off the cradle; no
        rigid lift or in-place turn of a base pinch is assumed.
        """
        top, table = self._table()
        up = table[:, 2]
        centre, rotation = self._object()
        axis, closing = self.grasp.horizontal_object_axes()
        model = self.env.sim.model._model
        rack_ids = [model.geom(name).id for name in self.env.rack_geom_names]
        gripper_ids = self.gripper_geom_ids & self.env.robot_geom_ids
        palm_ids = {g for g in gripper_ids if "finger" not in model.geom(g).name}

        def clear(data, first, second, gap):
            return geom_pairs_clear(model, data, product(first, second), gap)

        best = None
        for grasp_z in BASE_DRAW_GRASP_HEIGHTS_M:
            for sign in (1.0, -1.0):
                # Approach from the exposed base side. A vertical descent at
                # this reach unfolds the elbow through its extension singularity.
                orientation = _rotation(closing, np.radians(BASE_DRAW_GRASP_PITCH_DEG)) @ _frame(sign * closing, -up)
                for inset in BASE_DRAW_INSETS_M:
                    # Pinch the exposed upper cylinder, leaving the palm clear
                    # instead of driving the grip-site centre into the bottle axis.
                    site = centre + grasp_z * rotation[:, 2] + (PAD_CENTRE_BEHIND_SITE_M - inset) * orientation[:, 2]
                    pre = site - PRE_GRASP_M * orientation[:, 2]
                    target = site - BASE_DRAW_DISTANCE_M * axis + BASE_DRAW_LIFT_M * up
                    kin = _ArmKinematics(self.env)
                    margin = kin.path_margin(
                        [
                            (pre, orientation),
                            (site, orientation),
                            (target, orientation),
                        ]
                    )
                    if margin < IK_MARGIN_MIN_RAD or (best is not None and margin <= best[0]):
                        continue
                    kin.path_margin([(pre, orientation)])
                    joints, unobstructed = kin.end_joints, True
                    for fraction in np.linspace(0, 1, BASE_DRAW_PATH_SAMPLES):
                        joints, reachable = kin.solve(pre + fraction * (site - pre), orientation, start=joints)
                        if not reachable or not (
                            clear(kin.data, gripper_ids, rack_ids, BASE_DRAW_PALM_CLEARANCE_M)
                            and clear(kin.data, palm_ids, self.env.bottle_geom_ids, BASE_DRAW_PALM_CLEARANCE_M)
                            and clear(kin.data, gripper_ids, self.env.bottle_geom_ids, BASE_DRAW_FINGER_CLEARANCE_M)
                        ):
                            unobstructed = False
                            break
                    if not unobstructed:
                        continue
                    best = (margin, site, orientation, target, inset)
        if best is None:
            self._stop("no_reachable_base_draw")
            return False
        margin, site, self.orientation, target, inset = best
        kin = _ArmKinematics(self.env)
        if (
            kin.path_margin([(site - PRE_GRASP_M * self.orientation[:, 2], self.orientation), (site, self.orientation)])
            < IK_MARGIN_MIN_RAD
        ):
            self._stop("base_draw_entry_unreachable")
            return False
        self.controller.initial_joint = kin.end_joints.copy()
        self._neck_pinch, self._loaded = False, False
        self._log(
            "base_draw_plan",
            site=site,
            target=target,
            margin_rad=margin,
            grasp_joints_rad=kin.end_joints,
            approach_inset_m=inset,
            palm_clearance_checked_m=BASE_DRAW_PALM_CLEARANCE_M,
        )
        if not (yield from self.grasp.grasp(site)):
            return False
        kin = _ArmKinematics(self.env)
        if kin.path_margin([(target, self.orientation)]) >= IK_MARGIN_MIN_RAD:
            self.controller.initial_joint = kin.end_joints.copy()
        self.phase = "base_draw"
        for _ in range(BASE_DRAW_TIMEOUT_STEPS):
            if self._table_contact() and not self.env.get_metrics()["privileged"]["rack_contact"]:
                break
            if not self._holding():
                self._stop("base_draw_lost_grasp")
                return False
            if np.linalg.norm(self._eef() - target) < BASE_DRAW_TARGET_TOLERANCE_M:
                break
            if self._base_draw_can_land(target):
                self._log("base_draw_gravity_landing", target=target)
                break
            yield self._command(target, limit=BASE_DRAW_COMMAND_LIMIT_M)
        else:
            self._stop("base_draw_timeout")
            return False
        self.phase, self.grip = "base_draw_release", OPEN
        hold = self._eef()
        yield from self.motion.open_gripper(OPEN_STEPS * self.control_dt, target=hold, command=self._command)
        self.phase = "base_draw_retreat"
        if not (yield from self.grasp.retreat_leg(BASE_DRAW_RETREAT_UP_M * up - BASE_DRAW_RETREAT_BACK_M * axis)):
            self._stop("base_draw_retreat_stalled")
            return False
        hold = self._eef()
        yield from self.motion.hold(BASE_DRAW_SETTLE_STEPS * self.control_dt, target=hold, command=self._command)
        if not self._table_contact():
            self._stop("base_draw_no_table_landing")
            return False
        return True

    def _neck_entry_clear(self, kinematics, site, orientation):
        """Check the open hand's measured approach against the rack, table and bottle palm clearance."""
        model = kinematics.model
        gripper = self.gripper_geom_ids & self.env.robot_geom_ids
        rack = {model.geom(name).id for name in self.env.rack_geom_names}
        obstacles = rack | {model.geom("table_collision").id}
        pairs = [(hand, other) for hand in gripper for other in obstacles]
        pairs += [
            (hand, bottle)
            for hand in gripper
            if "finger" not in model.geom(hand).name
            for bottle in self.env.bottle_geom_ids
        ]
        poses = [(site - PRE_GRASP_M * orientation[:, 2], orientation), (site, orientation)]
        margin = kinematics.path_margin(
            poses,
            include_start=True,
            minimum_margin=IK_MARGIN_MIN_RAD,
            check=lambda data: geom_pairs_clear(model, data, pairs, NECK_ENTRY_CLEARANCE_M),
        )
        return margin >= IK_MARGIN_MIN_RAD

    def _stand_fallen(self):
        """Neck pinch, clear the rack, and roll about measured table support before regrasping.

        The bottle turns inside the pinch. Following the support arc avoids driving its neck down
        with a distant straight-line target while the base is constrained by the table.
        """
        top, table = self._table()
        up = table[:, 2]
        centre, rotation = self._object()
        grasp_z = WINE_NECK_GRASP_HEIGHT_M
        site = centre + grasp_z * rotation[:, 2] - PAD_CENTRE_BEHIND_SITE_M * up
        local = table.T @ (site - top)
        stand_xy = np.array(
            [
                np.clip(local[0], -STAND_MIN_X_DISTANCE_M, -STAND_MAX_X_DISTANCE_M),
                np.clip(local[1], -STAND_MAX_ABS_Y_M, STAND_MAX_ABS_Y_M),
            ]
        )
        rack_start = self.env.get_metrics()["privileged"]["rack_contact"] or not self._table_contact()
        clear_height = STAND_CLEAR_HEIGHT_M
        if rack_start:
            # Clear the base as well as the neck before lowering; a short carry leaves it on the rack.
            stand_xy[0] = -RACK_STAND_X_DISTANCE_M
            model, data = self.env.sim.model._model, self.env.sim.data._data
            ids = [self.env.sim.model.geom_name2id(name) for name in self.env.rack_geom_names]
            bounds = model.geom_aabb[ids]
            rotations = data.geom_xmat[ids].reshape(-1, 3, 3)
            centres = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotations, bounds[:, :3])
            heights = centres @ up + np.sum(np.abs(np.einsum("nij,i->nj", rotations, up)) * bounds[:, 3:], axis=1)
            rack_height = float(np.max(heights) - top @ up)
            # The bottle can hang vertically from the neck. Clear its full radius about the pinch first.
            reach = float(np.max(np.linalg.norm(self._points - [0.0, 0.0, grasp_z], axis=1)))
            clear_height = rack_height + reach + RACK_STAND_CLEARANCE_M
        carry = top + table @ np.r_[stand_xy, clear_height]
        axis, closing = self.grasp.horizontal_object_axes()
        # Lead the neck toward the base so the swinging tail clears the front cradle.
        toward_base = -_unit(rotation[:, 2] - up * float(rotation[:, 2] @ up))
        best = None
        for grasp_yaw, grasp_pitch, sign in product(
            STAND_GRASP_YAW_CANDIDATES_DEG, STAND_PLACEMENT_YAW_CANDIDATES_DEG, (1.0, -1.0)
        ):
            if best is not None and (grasp_yaw, grasp_pitch) != (0.0, 0.0):
                break
            orientation = (
                _rotation(up, np.radians(grasp_yaw))
                @ _rotation(closing, np.radians(grasp_pitch))
                @ _frame(sign * closing, -up)
            )
            site = centre + grasp_z * rotation[:, 2] + PAD_CENTRE_BEHIND_SITE_M * orientation[:, 2]
            if not self._neck_entry_clear(_ArmKinematics(self.env), site, orientation):
                continue
            for pitch in RACK_STAND_PITCH_CANDIDATES_DEG if rack_start else (0.0,):
                transport_rotation = _rotation(closing, np.radians(pitch)) @ orientation
                lift = (
                    site + (clear_height - float((site - top) @ up)) * up + RACK_NECK_LIFT_TOWARD_BASE_M * toward_base
                    if rack_start
                    else site + STAND_APPROACH_UP_M * up - STAND_APPROACH_BACK_M * table[:, 0]
                )
                kinematics = _ArmKinematics(self.env)
                poses = [
                    (site - PRE_GRASP_M * orientation[:, 2], orientation),
                    (site, orientation),
                    (lift, transport_rotation),
                    (carry, transport_rotation),
                ]
                if rack_start:
                    poses.append((carry, orientation))
                margin = kinematics.path_margin(poses)
                if margin >= IK_MARGIN_MIN_RAD:
                    if best is None or margin > best[0]:
                        best = (margin, orientation, lift, transport_rotation, site, grasp_yaw, grasp_pitch)
                    break
        if best is None:
            if rack_start and not getattr(self, "_base_draw_attempted", False):
                self._base_draw_attempted = True
                if not (yield from self._draw_fallen_from_rack()):
                    return False
                if self.grasp.up_cosine() >= UPRIGHT_COSINE_MIN:
                    return True
                return (yield from self._stand_fallen())
            self._stop("no_reachable_neck_recovery")
            return False
        self.orientation = best[1]
        site = best[4]
        self._neck_pinch = True
        self._log(
            "stand_plan",
            strategy="neck_clear_support_arc",
            margin_rad=best[0],
            site=site,
            lift=best[2],
            carry=carry,
            clear_height_m=clear_height,
            grasp_yaw_deg=best[5],
            grasp_pitch_deg=best[6],
        )
        # Execute the checked straight/shortest-arc entry without jumping the wrist goal.
        kin = _ArmKinematics(self.env)
        stage = site - PRE_GRASP_M * self.orientation[:, 2]
        if kin.path_margin([(stage, self.orientation), (site, self.orientation)]) < IK_MARGIN_MIN_RAD:
            self._stop("stand_entry_unreachable")
            return False
        self.controller.initial_joint = kin.end_joints.copy()
        self._log("stand_entry_posture", joints=kin.end_joints, bounded_pose_path=True)
        grabbed = yield from self._reach_and_pinch(
            dict(direct_stage=True, stage=stage, start=self.orientation.copy(), site=site, early_close_m=0.0)
        )
        if not grabbed:
            return False
        # The pinch can briefly lift a table-supported bottle; retain the route checked before grasping.
        supported_start = not rack_start
        self._loaded = not supported_start
        # Level the measured held bottle below; a fixed wrist reset can slide the neck out of the pinch.
        transport = () if supported_start else (("stand_clear", best[2]), ("stand_carry", carry))
        for phase, target in transport:
            self.phase = phase
            self.orientation = best[3]
            kin = _ArmKinematics(self.env)
            joints, reachable = kin.solve(target, self.orientation)
            if reachable:
                self.controller.initial_joint = joints
            if not (
                yield from self._move(
                    target,
                    speed=STAND_LIFT_SPEED_MPS,
                    tolerance=STAND_LIFT_TOLERANCE_M,
                    timeout=STAND_LIFT_TIMEOUT_STEPS,
                )
            ):
                self._stop(phase + "_stalled")
                return False
            if not self._holding():
                self._stop(phase + "_lost_grasp")
                return False
            if phase == "stand_clear" and rack_start:
                lowest = self.grasp.bottom_gap(top, up)
                if lowest < rack_height + STAND_RACK_CLEARANCE_M:
                    self._stop("stand_not_clear_of_rack")
                    return False
        if not supported_start and self.grasp.up_cosine() < np.cos(np.radians(STAND_UPRIGHT_TOLERANCE_DEG)):
            # A neck pinch can retain a different bottle-to-hand rotation after
            # extraction. Level the measured bottle while fully clear of the rack;
            # a fixed wrist target cannot account for this real sliding.
            plan = self._air_level_pocket()
            if plan is None:
                self._stop("stand_air_level_no_clear_path")
                return False
            hold, margin = plan
            self._log("stand_air_plan", target=hold, margin_rad=margin)
            self.phase = "stand_air_stage"
            self.orientation = self._eef_rotation()
            kin = _ArmKinematics(self.env)
            joints, reachable = kin.solve(hold, self.orientation)
            if reachable:
                self.controller.initial_joint = joints
            if not (
                yield from self._move(
                    hold,
                    speed=STAND_LEVEL_SPEED_MPS,
                    tolerance=STAND_LEVEL_TOLERANCE_M,
                    timeout=STAND_LEVEL_TIMEOUT_STEPS,
                )
            ):
                self._stop("stand_air_stage_stalled")
                return False
            self.phase = "stand_air_level"
            best_cosine, stale = self.grasp.up_cosine(), 0
            for index in range(STAND_TURN_TIMEOUT_STEPS):
                cosine = self.grasp.up_cosine()
                if cosine >= np.cos(np.radians(STAND_UPRIGHT_TOLERANCE_DEG)):
                    break
                if not self._holding():
                    self._stop("stand_air_level_lost_grasp")
                    return False
                axis = self._object()[1][:, 2]
                turn_axis = np.cross(axis, up)
                angle = np.arctan2(np.linalg.norm(turn_axis), cosine)
                turn = _rotation(_unit(turn_axis), min(np.radians(STAND_TURN_STEP_DEG), angle))
                self.orientation = turn @ self._eef_rotation()
                if index % STAND_IK_REFRESH_STEPS == 0:
                    kin = _ArmKinematics(self.env)
                    joints, reachable = kin.solve(hold, self.orientation)
                    if not reachable:
                        self._stop("stand_air_level_unreachable")
                        return False
                    self.controller.initial_joint = joints
                    self._log("stand_air_level", up_cosine=cosine)
                yield self._command(hold, limit=STAND_TURN_COMMAND_LIMIT_M)
                best_cosine, stale = (
                    (cosine, 0) if cosine > best_cosine + STAND_COSINE_PROGRESS else (best_cosine, stale + 1)
                )
                if stale >= STAND_STALL_STEPS:
                    self._stop("stand_air_level_stalled")
                    return False
            else:
                self._stop("stand_air_level_timeout")
                return False
        if supported_start:
            self.phase = "stand_lift"
            start = self._eef()
            start_height = float((start - top) @ up)
            stand_height = WINE_STAND_BASE_DEPTH_M + grasp_z - PAD_CENTRE_BEHIND_SITE_M
            destination = top + table @ np.r_[stand_xy, stand_height]
            horizontal = destination - start - ((destination - start) @ up) * up
            height, best_cosine, stale = start_height, self.grasp.up_cosine(), 0
            for _ in range(STAND_RAISE_TIMEOUT_STEPS):
                cosine = self.grasp.up_cosine()
                # Once the COM can land inside the projected base, lower to a
                # real fulcrum instead of lifting against an unreachable wrist tail.
                if cosine >= np.cos(np.radians(STAND_UPRIGHT_TOLERANCE_DEG)) or self._base_can_settle(
                    gap_limit=STAND_SETTLE_MAX_GAP_M
                ):
                    break
                if not self._holding():
                    if self._base_can_settle():
                        self._log("stand_release_on_base", up_cosine=cosine)
                        break
                    self._stop("stand_lift_lost_grasp")
                    return False
                # A neck-down bottle rests on its neck or shoulder, not its raised base rim.
                gap = self.grasp.bottom_gap(top, up)
                # Let gravity swing a neck-down bottle below the pinch before seeking a table fulcrum.
                if gap > STAND_RAISE_BOTTOM_CLEARANCE_M and cosine >= 0.0:
                    height = min(height, float((self._eef() - top) @ up)) - (gap - STAND_RAISE_BOTTOM_CLEARANCE_M)
                else:
                    rate = STAND_RAISE_STEP_M
                    if cosine >= np.sin(np.radians(STAND_RAISE_BRAKING_ANGLE_DEG)):
                        # The neck accelerates around its last few degrees; retain Upright's slow lift tail.
                        rate = (
                            STAND_RAISE_SLOW_STEP_M
                            * np.sqrt(max(0.0, 1.0 - cosine * cosine))
                            / np.cos(np.radians(STAND_RAISE_BRAKING_ANGLE_DEG))
                        )
                    height = min(height + rate, stand_height + STAND_HEIGHT_OVERSHOOT_M)
                fraction = np.clip(
                    (height - start_height) / max(stand_height - start_height, STAND_MIN_HEIGHT_RANGE_M), 0.0, 1.0
                )
                yield self._command(
                    start + fraction * horizontal + (height - start_height) * up, limit=STAND_RAISE_COMMAND_LIMIT_M
                )
                best_cosine, stale = (
                    (cosine, 0) if cosine > best_cosine + STAND_RAISE_COSINE_PROGRESS else (best_cosine, stale + 1)
                )
                if stale >= STAND_STALL_STEPS:
                    self._stop("stand_lift_stalled")
                    return False
            else:
                self._stop("stand_lift_timeout")
                return False
        self.phase = "stand_lower"
        for _ in range(STAND_LOWER_TIMEOUT_STEPS):
            # The table-start arc needs a real fulcrum, not merely a safe near-table release.
            if self._table_contact() or (not supported_start and self._base_can_settle()):
                break
            if not self._holding():
                if self.grasp.up_cosine() >= np.cos(np.radians(STAND_RELEASE_TILT_DEG)) and self._base_can_settle(
                    gap_limit=STAND_SETTLE_MAX_GAP_M
                ):
                    # The neck can slide out as the bottle becomes vertical. Observe its real landing;
                    # only a stable, actually supported upright bottle may proceed to the regrasp.
                    self.phase = "stand_wait_landing"
                    self._loaded, self.grip = False, OPEN
                    self.orientation = self._eef_rotation()
                    hold = self._eef()
                    self._log("stand_wait_landing")
                    yield from self.motion.hold(
                        STAND_SETTLE_STEPS * self.control_dt, target=hold, command=self._command
                    )
                    if self._base_can_settle():
                        break
                self._stop("stand_lower_lost_grasp")
                return False
            lowest = self.grasp.bottom_gap(top, up)
            yield self._command(
                self._eef() - max(STAND_LOWER_MIN_STEP_M, lowest) * up, limit=STAND_LOWER_COMMAND_LIMIT_M
            )
        else:
            self._stop("stand_no_table_support")
            return False
        self._loaded = False
        self.phase = "stand_arc"
        best_cosine, stale, no_support = self.grasp.up_cosine(), 0, 0
        for index in range(STAND_TURN_TIMEOUT_STEPS):
            cosine = self.grasp.up_cosine()
            spin = np.linalg.norm(self.env.sim.data._data.cvel[self.env.bottle_body_id][:3])
            if spin < STAND_SETTLE_MAX_SPIN_RAD_S and self._base_can_settle():
                self._log("stand_release_on_base", up_cosine=cosine)
                break
            if cosine >= np.cos(np.radians(STAND_FINAL_TILT_DEG)) and spin < STAND_FINAL_MAX_SPIN_RAD_S:
                break
            if not self._holding():
                if self._base_can_settle():
                    self._log("stand_release_on_base", up_cosine=cosine)
                    break
                self._stop("stand_arc_lost_grasp")
                return False
            no_support = 0 if self._table_contact() else no_support + 1
            if no_support > STAND_NO_SUPPORT_STEPS:
                self._stop("stand_arc_lost_support")
                return False
            centre, rotation = self._object()
            points = centre + self._points @ rotation.T
            if supported_start and no_support:
                gap = float(np.min((points - top) @ up))
                self._log("stand_reseat", gap_m=gap)
                yield self._command(
                    self._eef() - max(STAND_LOWER_MIN_STEP_M, gap) * up, limit=STAND_TURN_COMMAND_LIMIT_M
                )
                continue
            pivot = points[np.argmin((points - top) @ up)].copy()
            pivot -= np.dot(pivot - top, up) * up
            turn_axis = np.cross(rotation[:, 2], up)
            angle = np.arctan2(np.linalg.norm(turn_axis), cosine)
            turn = (
                _rotation(_unit(turn_axis), min(np.radians(STAND_TURN_STEP_DEG), angle))
                if angle > DIRECTION_EPS
                else np.eye(3)
            )
            target = pivot + turn @ (self._eef() - pivot)
            # Keep the measured collision rim seated instead of accumulating a small positive gap.
            target -= float(np.min((points - top) @ up)) * up
            if index % STAND_IK_REFRESH_STEPS == 0:
                kin = _ArmKinematics(self.env)
                joints, reachable = kin.solve(target, self.orientation)
                if reachable:
                    self.controller.initial_joint = joints
                self._log(
                    "stand_arc",
                    up_cosine=cosine,
                    pivot=pivot,
                    target=target,
                    joint_margin_rad=float(np.min(np.minimum(kin.rest - kin.lower, kin.upper - kin.rest))),
                )
            yield self._command(target, limit=STAND_TURN_COMMAND_LIMIT_M)
            best_cosine, stale = (
                (cosine, 0) if cosine > best_cosine + STAND_COSINE_PROGRESS else (best_cosine, stale + 1)
            )
            if stale >= STAND_STALL_STEPS:
                self._stop("stand_arc_stalled")
                return False
        else:
            self._stop("stand_arc_timeout")
            return False
        self.phase = "stand_release"
        self.grip = OPEN
        hold = self._eef()
        self.orientation = self._eef_rotation()
        self._loaded = False
        yield from self.motion.open_gripper(OPEN_STEPS * self.control_dt, target=hold, command=self._command)
        self.phase = "stand_retreat"
        if not (yield from self.grasp.retreat_leg(STAND_RETREAT_UP_M * up - STAND_RETREAT_BACK_M * table[:, 0])):
            self._stop("stand_retreat_stalled")
            return False
        hold = self._eef()
        # A released wine bottle can rock on its rim beyond the original 3s window.
        settle_steps = max(VERIFY_STEPS, WINE_VERIFY_STEPS)
        for _ in range(settle_steps):
            velocity = self.env.sim.data._data.cvel[self.env.bottle_body_id]
            if (
                self.grasp.up_cosine() >= UPRIGHT_COSINE_MIN
                and not self._touched()
                and self._table_contact()
                and np.linalg.norm(velocity[:3]) < STAND_VERIFY_MAX_ANGULAR_SPEED_RAD_S
                and np.linalg.norm(velocity[3:]) < STAND_VERIFY_MAX_LINEAR_SPEED_MPS
            ):
                self._neck_pinch = False
                self.motion.mapper.linear_delta[:] = 0.0
                self.motion.mapper.angular_delta[:] = 0.0
                return True
            yield self._command(hold)
        self._stop("not_standing_after_release")
        return False

    def _run_upright(self):
        excluded = set()
        central_start = abs(self.env.task_state["object_xy_m"][1]) < CENTRAL_START_Y_LIMIT_M
        for attempt in range(MAX_PLAN_ATTEMPTS):
            kinematics, guarded = _ArmKinematics(self.env), _ArmKinematics(self.env)
            guarded.upper[WRIST_JOINT_INDEX] -= WRIST_GUARD_RAD
            plan = self._plan(kinematics, guarded, excluded)
            if plan is None and central_start:
                # Tilt the palm back toward the robot when the farther slot loses wrist reach.
                for pitch in PLACE_PITCH_RETRY_CANDIDATES_DEG:
                    plan = self._plan(kinematics, guarded, excluded, place_pitch_deg=pitch)
                    if plan is not None:
                        break
            if plan is None:
                self._stop("no_reachable_plan")
                return
            self._log(
                "plan",
                attempt=attempt,
                location=self.location,
                beta_deg=plan["beta_deg"],
                phi_deg=plan["phi_deg"],
                place_phi_deg=plan.get("place_phi_deg"),
                grasp_rise_m=plan["grasp_rise_m"],
                closing_sign=plan["key"][2],
                wrist_upright=plan["wrist_upright"],
                wrist_up_cosine=plan["wrist_up_cosine"],
                turn_rad=plan["turn_rad"],
                transfer_bump_m=plan["transfer_bump_m"],
                margin_rad=plan["margin_rad"],
                guarded=plan["guarded"],
                guard_margin_rad=plan["guard_margin_rad"] if np.isfinite(plan["guard_margin_rad"]) else None,
            )
            if (not plan["guarded"] or central_start) and kinematics.path_margin(
                plan["grasp_poses"]
            ) >= IK_MARGIN_MIN_RAD:
                # A guarded IK solution can still differ from the branch selected by OSC's original rest pose.
                # Central starts need its elbow branch; near-limit wrists also need room for tracking drift.
                grasp_joints = kinematics.end_joints.copy()
                wrist_margin = kinematics.upper[WRIST_JOINT_INDEX] - grasp_joints[WRIST_JOINT_INDEX]
                if not plan["guarded"] or central_start or wrist_margin < 2.0 * WRIST_GUARD_RAD:
                    nullspace = {"joints": grasp_joints, "wrist_margin_rad": wrist_margin}
                    if central_start:
                        plan["grasp_nullspace"] = nullspace
                    else:
                        self.controller.initial_joint = grasp_joints
                        self._log("grasp_nullspace", **nullspace)
            if (yield from self._reach_and_pinch(plan)):
                break
            _, rotation = self._object()
            upright = float(rotation[:, 2] @ self._table()[1][:, 2]) >= UPRIGHT_COSINE_MIN
            if self.failure_reason not in RETRYABLE_FAILURES or attempt == MAX_PLAN_ATTEMPTS - 1:
                return
            if not upright:
                self.failure_reason = "bottle_disturbed_before_pinch"
                return
            # The stall came before the pinch closed and the bottle still stands: replan from here without it.
            self._log("retry", reason=self.failure_reason)
            excluded.add(plan["key"])
            self.retries += 1
            self.abort_requested, self.failure_reason, self.phase = False, None, "replan"
        self._loaded = True
        self._log("payload_offset", offset_m=self._payload_offset())
        release_joints, release_reachable = kinematics.solve(plan["release"], plan["end"], start=kinematics.rest)
        self.phase = "lift"
        if not (
            yield from self._move(
                plan["lift"], speed=CARRY_SPEED_MPS, tolerance=CARRY_LIFT_TOLERANCE_M, timeout=CARRY_LIFT_TIMEOUT_STEPS
            )
        ):
            self._stop("lift_stalled")
            return
        if not self._holding():
            self._stop("bottle_slipped_in_lift")
            return
        top, table = self._table()
        release_table = table.T @ (plan["release"] - top)
        if release_reachable and (
            central_start or (release_table[0] < NEAR_RIGHT_RELEASE_X_M and release_table[1] < NEAR_RIGHT_RELEASE_Y_M)
        ):
            # Retire the central pinch's folded posture; the near-right wine corner also needs this branch.
            self.controller.initial_joint = release_joints
            self._log("release_nullspace", joints=release_joints)
        bump = plan["transfer_bump_m"]
        self.phase = "transfer" if bump is not None else "turn"
        up = self._table()[1][:, 2]
        length = 0.0
        hold = plan["lift"]
        if bump is not None:
            samples = [
                self.grasp.transfer_pose(plan["lift"], plan["above"], plan["start"], plan["end"], bump, f, up)[0]
                for f in np.linspace(0.0, 1.0, TRANSFER_SAMPLES)
            ]
            length = float(np.sum(np.linalg.norm(np.diff(samples, axis=0), axis=1)))
            hold = plan["above"]
        # Quintic timing bounds both translation and rotation and starts/ends at rest.
        count = int(
            np.ceil(1.875 * max(length / (TRANSFER_SPEED_MPS * self.control_dt), plan["turn_rad"] / TRANSFER_RATE_RAD))
        )
        for index in range(1, count + 1):
            time = index / count
            fraction = _smooth(time)
            target, self.orientation = self.grasp.transfer_pose(
                plan["lift"], hold, plan["start"], plan["end"], bump or 0.0, fraction, up
            )
            yield self._command(
                target,
                limit=TRANSFER_COMMAND_LIMIT_M if bump is not None else DIRECT_TRANSFER_COMMAND_LIMIT_M,
                rotation_limit=TRANSFER_ROTATION_LIMIT,
            )
            if not self._holding():
                self._stop("bottle_slipped_in_transfer" if bump is not None else "bottle_slipped_in_turn")
                return
        self.phase = "carry"
        if not (
            yield from self._move(
                plan["above"], speed=CARRY_SPEED_MPS, tolerance=ABOVE_TOLERANCE_M, timeout=ABOVE_TIMEOUT_STEPS
            )
        ):
            self._stop("carry_stalled")
            return
        self.phase = "lower"
        if central_start:
            axis = self._rack()[1].T @ self._object()[1][:, 2]
            self.orientation = _rotation(up, -np.arctan2(axis[1], axis[0])) @ self._eef_rotation()
            plan["release"] = self._centred_release(plan["release"])

        # Loaded delta OSC can stop short despite collision-free IK. Hand the last 40 mm to the bounded
        # integral servo; release still requires the original 4 mm measured position tolerance.

        def near_release():
            return (
                np.linalg.norm(plan["release"] - self._eef())
                <= (CENTRAL_RELEASE_TOLERANCE_M if central_start else SIDE_RELEASE_TOLERANCE_M)
                and self._orientation_error() < RELEASE_ROTATION_TOLERANCE_RAD
                and self._holding()
            )

        # Reach with the proportional move before integral trim; integrating a 20 mm moving
        # error winds up behind the command's acceleration limit.
        lower_tolerance = CENTRAL_LOWER_TOLERANCE_M if central_start else SIDE_LOWER_TOLERANCE_M
        lowered = yield from self._move(
            plan["release"], speed=PLACE_SPEED_MPS, tolerance=lower_tolerance, timeout=LOWER_TIMEOUT_STEPS
        )
        if not lowered and near_release():
            self._log("lower_trim_handoff", error_m=np.linalg.norm(plan["release"] - self._eef()))
            lowered = True
        if not lowered and release_reachable and self._holding():
            self.controller.initial_joint = release_joints
            self._log("release_nullspace_retry", joints=release_joints)
            lowered = yield from self._move(
                plan["release"], speed=PLACE_SPEED_MPS, tolerance=lower_tolerance, timeout=LOWER_TIMEOUT_STEPS
            )
            if not lowered and near_release():
                self._log("lower_trim_handoff", error_m=np.linalg.norm(plan["release"] - self._eef()))
                lowered = True
        if not lowered:
            self._stop("lower_stalled")
            return
        if not (yield from self._trim_release(plan["release"])):
            self._stop("release_not_reached")
            return
        if not self._holding():
            self._stop("bottle_slipped_before_release")
            return
        rack_position, rack = self._rack()
        bottle_centre, bottle_rotation = self._object()
        self._log(
            "release",
            site_error_m=np.linalg.norm(plan["release"] - self._eef()),
            bottle_in_rack_m=rack.T @ (bottle_centre - rack_position),
            bottle_axis_rack=rack.T @ bottle_rotation[:, 2],
        )
        yield from self._drop(plan["withdrawal"])

    def _trim_release(self, target, *, integrate_within=np.inf, extend_clear_approach=False):
        """Track the release pose with bounded commands; integrate load error only near the target."""
        if extend_clear_approach:
            payload = self.env.bottle_geom_ids | self.hand_collision_geoms
            obstacles = set(self.env.roles["rack_geoms"]) | {self.env.roles["table_geom"]}
        for _ in range(TRIM_STEPS):
            error = target - self._eef()
            distance = np.linalg.norm(error)
            if distance < TRIM_TOLERANCE_M:
                break
            if not self._holding():
                return False
            # A stalled loaded wrist can be outside the nominal trim band before reaching any support.
            # Use the wider approach band only while aligned and clear; never integrate into a blockage.
            extended = extend_clear_approach and distance > integrate_within
            if extended and self.state.touching_geoms(payload, obstacles):
                self._trim.fill(0)
                return False
            if distance <= integrate_within or (
                extended
                and distance <= SIDE_RELEASE_TOLERANCE_M
                and self._orientation_error() < RELEASE_ROTATION_TOLERANCE_RAD
            ):
                self._trim = np.clip(self._trim + TRIM_GAIN * error, -TRIM_MAX_M, TRIM_MAX_M)
            yield self._command(target)
        return np.linalg.norm(target - self._eef()) <= FINAL_RELEASE_TOLERANCE_M

    def _centred_release(self, site):
        """Centre the held bottle's measured root in the slot without changing divider clearance."""
        up = self._table()[1][:, 2]
        target = self.env.sim.data.site_xpos[self.slot_site].copy()
        error = target - self._object()[0] - (site - self._eef())
        return site + error - np.dot(error, up) * up

    def _drop(self, retreat, *, verify_steps=VERIFY_STEPS):
        """Open over the slot, rise, and wait for the environment's released-and-supported success latch."""
        self.phase = "release"
        yield from self.grasp.open()
        self._loaded, self._trim = False, np.zeros(3)
        self.phase = "retreat"
        if not (yield from self.grasp.retreat_leg(retreat)):
            self._stop("retreat_stalled")
            return
        self.phase = "verify"
        hold = self._eef()
        for step in range(verify_steps + 1):
            metrics = self.env.get_metrics()
            conditions = metrics["success"]["subconditions"]
            if metrics["success"]["passed"] and all(conditions.values()):
                self.verified = True
                self._log("verified")
                self.phase = "done"
                return
            if step == verify_steps or (
                step >= VERIFY_STEPS
                and not (conditions["inside_selected_slot"] and conditions["aligned"] and conditions["released"])
            ):
                break
            yield self._command(hold)
        missing = [name for name, value in conditions.items() if not value]
        self._stop("success_not_latched:" + ",".join(missing) if missing else "success_not_latched")

    def _move(self, target, *, close_within=0.0, clearance_m=0.0, **kwargs):
        conditions = self.grasp.move_conditions(
            close_within=close_within,
            clearance_m=clearance_m,
            tolerance=kwargs.get("tolerance", MOVE_POSITION_TOLERANCE_M),
        )
        return (yield from super()._move(target, **kwargs, **conditions))
