"""Privileged, closed-loop oracle that stands the fallen Upright object on the static worktable.

The plans target the official fingertip contact (condim 4, 0.005 m torsional friction). A closed Panda
pinch then transmits at most about 0.1-0.2 N*m about its closing axis, which splits the current objects:

* ``wine_bottle`` (1.1 kg): no pinch can hold its gravity torque (>1 N*m), so the neck is pinched from
  above and lifted straight up. The bottle turns inside the pinch while its base slides under it on the
  low-friction table; once past its tipping point the bottle is released onto its base. (A pivot about the
  base rim does not work here: with table friction 0.25, millimetre tracking errors of the stiff OSC already
  push the base away.)
* ``mug``, ``boxed_drink`` and ``tomato_soup_can``: a rigid pinch lifts and turns the object before setdown.
  The grasp points the wrist camera toward the lying object's top so the camera ends above the grip.
  That side grasp suits the Panda only while its approach points to
  the left of the line from the robot base (see ``PLACE_APPROACH_DELTAS_RAD``), so the flip usually has to turn the
  object about the table normal too. The staged flip does that turn first, a joint-7 spin while the grip still points
  down, and then tips the object up about the closing axis, a forearm roll; turning both at once can sweep the
  approach across the forearm, where joints 5 and 7 align and the OSC counter-rotates them. Candidate plans (wrist-turn
  way, placement, approach, flip shape) are ranked by the joint path the arm is expected to take: weighted joint
  travel, closeness to that wrist singularity and to the joint limits, and flip time. Where joint 7 cannot reach a
  camera-up grasp at all (the object's top points back toward the robot, a little to its right), the object is first
  turned on the spot and regrasped; see ``REORIENT_YAWS_RAD``. With no camera-up plan the oracle stops.

Every plan is checked against the arm's joint limits with inverse kinematics on scratch data before it
runs. ``verified`` is set only after the gripper has released and withdrawn and the environment's
released-and-still success has latched.
"""

import mujoco
import numpy as np

from shakebench.environments.upright import UP_COSINE_MIN, UPRIGHT_OBJECTS
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import RAMPED_ROTATION_CONTROL as CONTROL_PROFILE
from shakebench.oracles.ordinary.grasp import (
    ANGULAR_ACCEL_RAD_S2,
    APPROACH_LEG_TOLERANCE_M,
    CARRY_SPEED_MPS,
    CLOSE_STEPS,
    CONTACT_GRASP_TOLERANCE_M,
    DESCEND_SPEED_MPS,
    FINGERS_ON_AIR_M,
    GRIP_DRIFT_MAX_M,
    GRIP_SETTLE_STEPS,
    GRIPPER_HULL,
    LINEAR_ACCEL_MPS2,
    OPEN_CLEARANCE_M,
    OPEN_STEPS,
    PAD_CENTRE_BEHIND_SITE_M,
    PRE_GRASP_M,
    RETREAT_SPEED_MPS,
    RETREAT_TIMEOUT_STEPS,
    SETTLE_SPEED_MPS,
    SETTLE_STEPS,
    SETTLE_TOLERANCE_M,
    TABLE_CLEARANCE_M,
    TRANSFER_BUMPS_M,
    TRANSFER_RATE_RAD,
    TRANSFER_SAMPLES,
    TRANSIT_SPEED_MPS,
    VERIFY_STEPS,
    WRIST_LEG_TIMEOUT_STEPS,
    WRIST_LEG_TOLERANCE_RAD,
    ContactGrasp,
)
from shakebench.oracles.ordinary.kinematics import (
    BRANCH_JUMP_RAD,
    IK_MARGIN_MIN_RAD,
    JOINT_TRAVEL_WEIGHTS,
    MARGIN_SOFT_RAD,
    MARGIN_WEIGHT,
    WRIST_ALIGN_SOFT,
    WRIST_ALIGN_WEIGHT,
    WRIST_HALF_TURN_BAND_RAD,
    WRIST_LEG_RAD,
    _ArmKinematics,
    _frame,
    _json_value,
    _rotation,
    _rotvec,
    _slerp,
    _smooth,
    _turn_angle,
    _twist,
    _unit,
    _wrist_turns,
)
from shakebench.oracles.ordinary.motion import CLOSE, OPEN, OSC_LAG_S
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_MINIMUM_DELTA_M as MOVE_MINIMUM_DELTA_M
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_ROTATION_LIMIT as MOVE_ROTATION_LIMIT
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_ROTATION_TOLERANCE_RAD as MOVE_ROTATION_TOLERANCE
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_STALL_DISTANCE_M as MOVE_STALL_DISTANCE_M
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_STALL_ROTATION_RAD as MOVE_STALL_ROTATION_RAD
from shakebench.oracles.ordinary.motion import RAMPED_MOVE_TIMEOUT_STEPS as MOVE_TIMEOUT_STEPS

UPRIGHT_ACCEL_SCALE = 0.75  # soften phase handoffs without slowing the shared wine-rack and panel controllers
UPRIGHT_APPROACH_ROTATION_LIMIT = 0.45

# Wine bottle, object frame: base disc at z = -0.128 m (r 33.9 mm), neck r ~12.5-13 mm for z in [0.072, 0.128].
# While the bottle turns inside the pinch, the rim of the neck top sweeps a radius sqrt(d^2 + 13^2) mm around
# the pinch (d: pinch to neck top), and the palm sits only 27.4 mm behind the pad centre. Pinching at
# z = 0.114 (d = 14 mm, sweep 19 mm) leaves room for ~5 mm of pinch slip along the neck and keeps the finger
# bodies on the neck.
BOTTLE_GRASP_Z_M = 0.114
BOTTLE_BASE_Z_M = -0.128
BOTTLE_BASE_RADIUS_M = 0.0339
# Stand-up lift: the base slides under the pinch (table mu 0.25) while the bottle turns inside it.
# Hand off to straightening at 80 deg, before OSC lag and the final fast rotation lift the base off the table.
LIFT_RATE_M = 0.004
LIFT_SLOW_RATE_M = 0.002  # taper further toward vertical to stop the neck lift without reversing it
LIFT_SLOW_ELEVATION_RAD = np.radians(40.0)
LIFT_OVERSHOOT_M = 0.03  # allowance for the OSC sag under the bottle's weight
STAND_ELEVATION_RAD = np.radians(80.0)
STAND_MIN_ELEVATION_RAD = np.radians(78.0)
BASE_LIFTOFF_M = 0.003
# Straighten before letting go: hold the pinch above the base centre until the bottle is this close to vertical
# and this slow (a fast final fall can swing it ~10 deg past vertical).
STRAIGHT_TOLERANCE_RAD = np.radians(2.0)
STRAIGHT_SPIN_MAX_RAD_S = 0.3
STRAIGHT_STEPS = 20
LIFT_TIMEOUT_STEPS = 260
LIFT_STALL_STEPS = 40
# The standing bottle's base centre (under the final pinch) must end inside this table-frame box: on_table needs
# |x| < 0.28 and |y| < 0.25, and pointing-down reach at the 0.23 m final pinch height ends near table x = 0.0.
BOTTLE_STAND_BOX_T = ((-0.23, -0.04), (-0.18, 0.18))
# The standing pinch is already near the top of the pointing-down workspace. The open fingers straddle the neck
# along the closing axis, so the gripper may leave diagonally: up and back toward the robot at once.
BOTTLE_RISE_M = 0.05
BOTTLE_BACK_OFF_M = 0.05

# Rigidly held objects, object frame: pinch point and how far above it (world up) the grip site sits.
# Mug: the body axis runs through (0, 0.0144); the site 5 mm above it keeps the palm 2.6 mm above the
# widest body wall (33.4 mm) while the pads still reach the wall's equator, and keeps the fingertips ~7 mm
# above the handle, which hangs 28 deg below horizontal on one side. z = 0.012 puts the pinch 20 mm from the
# centre of mass (0.06 N*m) while the upright palm still clears the table by ~17 mm.
# Serum box: raise the grip site to give the palm clearance on both resting faces.
RIGID_GRASPS = {
    "mug": {"point": (0.0, 0.0144, 0.012), "site_rise_m": 0.005, "early_close_m": 0.0},
    "boxed_drink": {"point": (0.0, 0.0, 0.012), "site_rise_m": 0.008, "early_close_m": 0.012},
    # Pinch 20 mm below the lid so the forearm clears the table when the can is set down.
    "tomato_soup_can": {"point": (0.0, 0.0, 0.030), "site_rise_m": 0.004, "early_close_m": 0.0},
}
# early_close_m: start closing this far above the grasp point. Early closure lets the fingers reach the box's
# narrow dimension during the descent. Round pinches (neck, mug body) close at the grasp point, on their equator.
# Transfer: lift straight off the table, then lift, turn and carry in one motion to just above the placement.
# The turn is limited to TRANSFER_RATE_RAD per step (0.9 rad/s); a parabolic height bump, the smallest in
# TRANSFER_BUMPS_M that keeps every object vertex and the gripper hull TABLE_CLEARANCE_M above the table,
# makes room for the turn.
TRANSFER_LIFT_M = 0.03
PLACE_ABOVE_M = 0.015
PLACE_SPEED_MPS = 0.04
# Touch down slowly: a 4 cm/s contact can leave the light box rocking on its base for seconds.
PLACE_SLOW_GAP_M = 0.008
PLACE_SLOW_SPEED_MPS = 0.015
LEVEL_STEP_RAD = 0.02  # per-step correction of the grip target toward the measured object axis
RETREAT_M = 0.05
RISE_M = 0.04
APPROACH_TURN_WEIGHT = 0.6
# An object whose top points back toward the robot and a little to its right has no camera-up grasp inside joint 7's
# range (and, next to that sector, no camera-up turn that stays inside joints 5 and 7). Rather than place it with the
# wrist camera underneath (inside the table for the mug), the oracle first picks it, turns it on the spot about the
# table normal. It keeps a matching grasp or sets the object down to change grip sides.
REORIENT_YAWS_RAD = np.radians((-60.0, -90.0, -120.0, -150.0, 60.0, 90.0, 120.0, 150.0))
REORIENT_EDGE_MARGIN_M = 0.02  # every landed collision point stays this far inside the table top
REORIENT_BOX_T = (0.25, 0.22)  # landed origin, table frame; on_table needs |x| < 0.28 and |y| < 0.25
REORIENT_CLEARANCE_M = 0.03  # open fingertips above the lying object before the regrasp turns the wrist in place
REORIENT_SETTLE_STEPS = 20
REORIENT_CONTINUE_ANGLE_RAD = 0.1  # a held grasp can flow into the upright without turning the wrist in place
# The regrasp is planned from a predicted pose, so turns whose pick, turn and predicted upright all keep this joint
# margin come first; the cheapest plan above IK_MARGIN_MIN_RAD is only the fallback. (Mug 0104: a +60 degree turn
# at 0.09 rad margin ended in a fast q5/q7 counter-rotation that slipped the mug 12 degrees in the pinch.)
REORIENT_MARGIN_MIN_RAD = 0.3
# Camera-up placement. The upright turn keeps the wrist camera (grip-site +y) on the side the grasp gave it, so a
# camera-up flip must pinch with the camera side toward the lying object's top, and it ends in a side grasp with the
# camera on top. The Panda holds that side grasp on its ordinary elbow-up branch only while the approach points to the
# left of the radial line from the robot base: to the right joint 7 would need about +-pi, inside its 28-degree gap,
# and the arm falls onto a twisted shoulder branch (q1 ~ -1.5, q2 ~ -1.4, q3 ~ 1.6); a radial approach folds the elbow
# at these ranges. Approaches are therefore measured from the placement's bearing, and the object may stand away from
# where it lay (the task only asks for it upright on the table).
PLACE_APPROACH_DELTAS_RAD = np.radians(np.arange(30.0, 151.0, 15.0))
PLACE_QUICK_DELTAS_RAD = np.radians((60.0, 90.0, 120.0))
PLACE_OFFSETS_T = tuple((dx, dy) for dx in (0.0, 0.06) for dy in (0.0, 0.06, 0.12, 0.18, -0.06))
PLACE_QUICK_OFFSETS_T = ((0.0, 0.0), (0.0, 0.12))
PLACE_BOX_T = np.array((0.17, 0.17))  # placed origin, table frame; on_table needs |x| < 0.28 and |y| < 0.25
PLACE_EDGE_MARGIN_M = 0.02  # every placed collision point stays this far inside the table top
# Staged flip: the approach azimuth first turns about the table normal (a joint-7 spin while the grip still points
# down), then the tip-up about the closing axis raises the approach to horizontal. The geodesic flip changes both at
# once; with a large twist it sweeps the approach across the forearm, joints 5 and 7 align and the OSC counter-rotates
# them (the "awkward" wrist). Fractions of the flip at which the yaw ends and the tip-up starts:
STAGED_YAW_END = 0.6
STAGED_TIP_START = 0.35
# The yaw turns the lying object about the table normal, a torque the pads carry as a friction couple; only the tip-up
# loads the pinch about its closing axis (torsional friction, ~0.1-0.2 N*m), so only the tip-up keeps
# TRANSFER_RATE_RAD.
STAGED_YAW_RATE_RAD = 0.09
GEODESIC_TWIST_MAX_RAD = np.radians(60.0)  # beyond this the staged flip was always cheaper (and near-singular)
FLIP_SAMPLES = 41
FLIP_TIME_WEIGHT_PER_S = 0.1


# Oracle parameters (SI units unless the name specifies otherwise).
GEODESIC_CLEARANCE_SAMPLES = (0.25, 0.5, 0.75, 1.0)
CYLINDER_OUTLINE_SAMPLES = 12
WRIST_TURN_ROTATION_LIMIT = 0.6
RELEASE_UP_COSINE_MIN = 0.95
BOTTLE_TIP_COMMAND_LIMIT_M = 0.02
BOTTLE_PROGRESS_DEG = 0.2
BOTTLE_STAND_COMMAND_LIMIT_M = 0.01
PLACEMENT_SEPARATION_M = 0.01
PLACEMENT_CLEARANCE_M = 0.001
CLEARANCE_SAMPLE_START = 0.1
CLEARANCE_SAMPLE_COUNT = 10
REORIENT_MARGIN_WEIGHT = 0.5
REORIENT_MARGIN_CAP_RAD = 0.6
RIGID_LIFT_TIMEOUT_STEPS = 60
REORIENT_ROTATION_LIMIT = 0.5
SETDOWN_TIMEOUT_STEPS = 80
SETDOWN_CLEARANCE_M = 0.0001
SETDOWN_COMMAND_LIMIT_M = 0.008
TRANSFER_COMMAND_LIMIT_M = 0.03
TRANSFER_ROTATION_LIMIT = 0.5
SLOW_DESCENT_UP_COSINE_MIN = 0.97
DEFAULT_RELEASE_UP_COSINE_MIN = 0.9995
MOVE_POSITION_TOLERANCE_M = 0.003
DIRECTION_EPS = 1e-6


class UprightOracle(ShakeBenchOracle):
    """Stand the selected fallen object up from privileged object state."""

    control_profile = CONTROL_PROFILE
    move_rotation_tolerance = MOVE_ROTATION_TOLERANCE
    move_minimum_delta_m = MOVE_MINIMUM_DELTA_M
    move_stall_distance_m = MOVE_STALL_DISTANCE_M
    move_stall_rotation_rad = MOVE_STALL_ROTATION_RAD
    move_timeout_steps = MOVE_TIMEOUT_STEPS
    move_rotation_limit = MOVE_ROTATION_LIMIT

    def _initialize_task(self):
        self.grasp = ContactGrasp(
            self,
            contacts=self._touched,
            pads=lambda: self.pads,
            object_pose=self._object,
            table=self._table,
            points=lambda: self._points,
            pinched=self._pinched,
        )
        env = self.env
        if env.task_state["task"]["task_type"] != "upright":
            raise ValueError("UprightOracle requires an upright task state")
        if env.physics_profile.status != "official_immutable":
            raise ValueError("UprightOracle requires the official physics profile")
        self.object_id = env.task_state["task"]["object_id"]
        self.spec = UPRIGHT_OBJECTS[self.object_id]
        self.worktable = env.sim.model.body_name2id(env.worktable_body_name)
        self.pads = {env.sim.model.geom_name2id(f"gripper0_right_finger{index}_pad_collision") for index in (1, 2)}
        self.base = env.sim.data.xpos[env.sim.model.body_name2id(env.robots[0].robot_model.root_body)].copy()
        self.orientation = env.sim.data.site_xmat[self.site].reshape(3, 3).copy()
        self.grip = OPEN
        self._points = self._object_points()
        self.motion.hold_target = self._eef()
        self.motion.acceleration_scale = UPRIGHT_ACCEL_SCALE
        self.grasp.approach_rotation_limit = UPRIGHT_APPROACH_ROTATION_LIMIT

    # --- state -------------------------------------------------------------------------------------------

    def _pinched(self):
        return self.grasp.pinched()

    def _object(self):
        data = self.env.sim.data._data
        body = self.env.object_body_id
        return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def _touched(self):
        return self.state.touching_geoms(self.env.object_geom_ids, self.env.gripper_geom_ids)

    def _object_points(self):
        """Points on the object's collision geometry, in the object body frame.

        Mesh geoms contribute their vertices; box, capsule, cylinder and sphere geoms
        contribute their corners or points sampled around their end caps. Only when the object has no collision
        geoms of these types does the body's visual mesh stand in.
        """
        model, data = self.env.sim.model._model, self.env.sim.data._data
        body = self.env.object_body_id
        rotation, origin = data.xmat[body].reshape(3, 3), data.xpos[body]
        types = mujoco.mjtGeom
        sampled = (
            types.mjGEOM_MESH,
            types.mjGEOM_BOX,
            types.mjGEOM_CAPSULE,
            types.mjGEOM_CYLINDER,
            types.mjGEOM_SPHERE,
        )
        geoms = [geom for geom in sorted(self.env.object_geom_ids) if model.geom_type[geom] in sampled]
        if not geoms:
            geoms = [
                geom
                for geom in range(model.ngeom)
                if model.geom_bodyid[geom] == body and model.geom_type[geom] == types.mjGEOM_MESH
            ]
        ring = np.array(
            [
                [np.cos(a), np.sin(a), 0.0]
                for a in np.linspace(0.0, 2.0 * np.pi, CYLINDER_OUTLINE_SAMPLES, endpoint=False)
            ]
        )
        points = []
        for geom in geoms:
            kind, size = model.geom_type[geom], model.geom_size[geom]
            if kind == types.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                local = model.mesh_vert[start : start + count]
            elif kind == types.mjGEOM_BOX:
                local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
            elif kind == types.mjGEOM_SPHERE:
                local = np.vstack((ring, ring[:, [2, 0, 1]], ring[:, [1, 2, 0]])) * size[0]
            else:  # capsule or cylinder along the geom z axis, half-length size[1]
                caps = [ring * size[0] + [0.0, 0.0, end * size[1]] for end in (-1.0, 1.0)]
                if kind == types.mjGEOM_CAPSULE:
                    caps += [[0.0, 0.0, end * (size[1] + size[0])] for end in (-1.0, 1.0)]
                local = np.vstack(caps)
            world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            points.append((world - origin) @ rotation)
        return np.vstack(points)

    # --- control -----------------------------------------------------------------------------------------

    def _level(self):
        """Correct measured tilt while preserving the held object's lowest collision point."""
        up = self._table()[1][:, 2]
        centre, rotation = self._object()
        axis = rotation[:, 2]
        correction = np.cross(axis, up)
        norm = np.linalg.norm(correction)
        turn = np.eye(3)
        if norm > DIRECTION_EPS:
            angle = min(np.arctan2(norm, np.dot(axis, up)), LEVEL_STEP_RAD)
            turn = _rotation(correction / norm, angle)
        # Rebase on the actual wrist: adding to the previous target winds up while the OSC is still tracking it.
        self.orientation = turn @ self._eef_rotation()
        eef = self._eef()
        points = centre + self._points @ rotation.T
        turned = eef + (points - eef) @ turn.T
        return eef + (np.min(points @ up) - np.min(turned @ up)) * up

    # --- shared grasp, release and verification ------------------------------------------------------------

    def _turn_wrist(self, legs):
        """Turn the wrist in place through planned intermediate rotations, so the OSC turns the planned way."""
        self.phase = "wrist"
        hold = self._eef()
        for leg in legs:
            self.orientation = leg
            for _ in range(WRIST_LEG_TIMEOUT_STEPS):
                if self._orientation_error() < WRIST_LEG_TOLERANCE_RAD:
                    break
                yield self._command(hold, rotation_limit=WRIST_TURN_ROTATION_LIMIT)
            else:
                self._stop("wrist_turn_stalled")
                return False
        return True

    @staticmethod
    def _released(metrics):
        """Check the current released-and-still conditions; the success latch may describe an earlier pose."""
        return (
            metrics["up_cosine"] >= UP_COSINE_MIN
            and metrics["touching_table"]
            and not metrics["touching_gripper"]
            and metrics["on_table"]
            and metrics["still"]
        )

    def _release(self, retreat):
        """Open, withdraw along the given world displacements, and wait for the success latch."""
        self.phase = "release"
        yield from self.grasp.open()
        self.phase = "retreat"
        for displacement in retreat:
            if not (yield from self._retreat_leg(displacement)):
                self._stop("retreat_stalled")
                return
            if self._released(self.env.get_metrics()):
                break  # Wait stationary for the latch: another leg can disturb the released object.
        self.phase = "verify"
        hold = self._eef()
        for _ in range(VERIFY_STEPS):
            metrics = self.env.get_metrics()
            if metrics["success"]["passed"] and self._released(metrics):
                self.verified = True
                self._log("verified", up_cosine=metrics["up_cosine"])
                self.phase = "done"
                return
            yield self._command(hold)
        metrics = self.env.get_metrics()
        self._stop(
            "not_upright_after_release"
            if metrics["up_cosine"] < RELEASE_UP_COSINE_MIN
            else "not_released" if metrics["touching_gripper"] else "success_not_latched"
        )

    # --- wine bottle: neck pinch and stand-up lift -----------------------------------------------------------

    def _elevation(self, axis, up):
        """Bottle axis elevation above the table, measured in the vertical plane of the lying bottle."""
        bottle = self._object()[1][:, 2]
        return float(np.arctan2(np.dot(bottle, up), np.dot(bottle, axis)))

    def _base_gap(self, top, up):
        """Height of the bottle's lowest base-rim point above the table."""
        centre, rotation = self._object()
        bottle = rotation[:, 2]
        tilt = up - bottle * np.dot(up, bottle)
        rim = -tilt / np.linalg.norm(tilt) if np.linalg.norm(tilt) > DIRECTION_EPS else np.zeros(3)
        return float(np.dot(centre + BOTTLE_BASE_Z_M * bottle + BOTTLE_BASE_RADIUS_M * rim - top, up))

    def _toward_robot(self, point):
        """Horizontal unit vector from a world point toward the robot base."""
        up = self._table()[1][:, 2]
        offset = self.base - point
        return _unit(offset - up * np.dot(offset, up))

    def _plan_bottle(self, kinematics):
        """Pointing-down neck pinch and stand point, with the closing-axis sign that keeps the best joint margin."""
        top, table = self._table()
        up = table[:, 2]
        centre, rotation = self._object()
        axis, turn = self.grasp.horizontal_object_axes()
        site = centre + BOTTLE_GRASP_Z_M * rotation[:, 2] - PAD_CENTRE_BEHIND_SITE_M * up
        # The bottle ends standing under the final pinch: keep that point inside the safe table box.
        local = table.T @ (site - top)
        stand = np.array([np.clip(local[index], *BOTTLE_STAND_BOX_T[index]) for index in (0, 1)])
        stand_site = top + table @ np.r_[stand, abs(BOTTLE_BASE_Z_M) + BOTTLE_GRASP_Z_M - PAD_CENTRE_BEHIND_SITE_M]
        best = None
        for sign in (1.0, -1.0):
            orientation = _frame(sign * turn, -up)
            poses = [
                (site - PRE_GRASP_M * orientation[:, 2], orientation),
                (site, orientation),
                (0.5 * (site + stand_site), orientation),
                (stand_site + LIFT_OVERSHOOT_M * up, orientation),
                (stand_site + BOTTLE_RISE_M * up + BOTTLE_BACK_OFF_M * self._toward_robot(stand_site), orientation),
            ]
            margin = kinematics.path_margin(poses)
            # Among feasible signs, prefer the smaller wrist turn from the current pose (the approach's slowest part).
            cost = _turn_angle(kinematics.start[1], orientation)
            if margin >= IK_MARGIN_MIN_RAD and (best is None or cost < best[0]):
                best = (cost, margin, orientation)
        if best is None:
            return None
        return {"site": site, "stand_site": stand_site, "orientation": best[2], "axis": axis, "margin_rad": best[1]}

    def _bottle(self):
        plan = self._plan_bottle(_ArmKinematics(self.env))
        if plan is None:
            self._stop("no_reachable_bottle_plan")
            return
        shift = plan["stand_site"] - plan["site"]
        self._log("plan", strategy="neck_lift", shift_m=float(np.hypot(*shift[:2])), margin_rad=plan["margin_rad"])
        self.orientation = plan["orientation"]
        if not (yield from self._grasp(plan["site"])):
            return
        yield from self._lift_bottle(plan)

    def _lift_bottle(self, plan):
        """Stand a bottle from an established neck pinch with live base and tilt feedback."""
        self.phase = "lift"
        top, table = self._table()
        up, axis = table[:, 2], plan["axis"]
        start = self._eef()
        start_height = float(np.dot(start - top, up))
        stand_height = float(np.dot(plan["stand_site"] - top, up))
        horizontal = (plan["stand_site"] - start) - up * np.dot(plan["stand_site"] - start, up)
        height, best, stale = start_height, -np.inf, 0
        for _ in range(LIFT_TIMEOUT_STEPS):
            elevation = self._elevation(axis, up)
            gap = self._base_gap(top, up)
            if elevation >= STAND_ELEVATION_RAD or (gap > BASE_LIFTOFF_M and elevation >= STAND_MIN_ELEVATION_RAD):
                break
            if not self.grasp.holding():
                if elevation >= STAND_MIN_ELEVATION_RAD:
                    break  # past the tipping point: the bottle falls onto its base by itself
                self._stop("lift_lost_grasp")
                return
            if gap > BASE_LIFTOFF_M:
                # The base left the table before the bottle turned upright: set it back down to slide on.
                height = min(height, float(np.dot(self._eef() - top, up))) - (gap - BASE_LIFTOFF_M)
            else:
                rate = LIFT_RATE_M
                if elevation >= LIFT_SLOW_ELEVATION_RAD:
                    rate = LIFT_SLOW_RATE_M * np.cos(elevation) / np.cos(LIFT_SLOW_ELEVATION_RAD)
                height = min(height + rate, stand_height + LIFT_OVERSHOOT_M)
            fraction = np.clip((height - start_height) / (stand_height - start_height), 0.0, 1.0)
            target = start + fraction * horizontal + (height - start_height) * up
            yield self._command(target, limit=BOTTLE_TIP_COMMAND_LIMIT_M)
            best, stale = (elevation, 0) if elevation > best + np.radians(BOTTLE_PROGRESS_DEG) else (best, stale + 1)
            if stale >= LIFT_STALL_STEPS:
                self._stop("lift_stalled")
                return
        else:
            self._stop("lift_timeout")
            return
        self.phase = "settle"
        standing = min(stand_height, float(np.dot(self._eef() - top, up)))
        for _ in range(STRAIGHT_STEPS):
            centre, rotation = self._object()
            spin = np.linalg.norm(self.env.sim.data._data.cvel[self.env.object_body_id][:3])
            if abs(self._elevation(axis, up) - np.pi / 2) < STRAIGHT_TOLERANCE_RAD and spin < STRAIGHT_SPIN_MAX_RAD_S:
                break
            base = centre + BOTTLE_BASE_Z_M * rotation[:, 2]
            base = base - up * np.dot(base - top, up)
            # Above the neck/base support-height maximum, straightening must lower the pinch. Holding a
            # nominal standing height instead lifts the base as the bottle turns through its final degrees.
            correction = np.cross(rotation[:, 2], up)
            norm = np.linalg.norm(correction)
            turn = (
                np.eye(3)
                if norm < DIRECTION_EPS
                else _rotation(correction / norm, np.arctan2(norm, self.grasp.up_cosine()))
            )
            eef = self._eef()
            points = centre + self._points @ rotation.T
            straight_gap = float(np.min((eef + (points - eef) @ turn.T - top) @ up))
            standing = min(standing, float(np.dot(eef - top, up)) - straight_gap)
            yield self._command(base + standing * up, limit=BOTTLE_STAND_COMMAND_LIMIT_M)
        centre, rotation = self._object()
        self._log(
            "stood",
            elevation_rad=self._elevation(axis, up),
            base_gap_m=self._base_gap(top, up),
            base_xy_t=(table.T @ (centre + BOTTLE_BASE_Z_M * rotation[:, 2] - top))[:2],
        )
        yield from self._release([BOTTLE_RISE_M * up + BOTTLE_BACK_OFF_M * self._toward_robot(self._eef())])

    # --- mug and serum box: rigid lift, turn and place ----------------------------------------------------

    @staticmethod
    def _flip_pose(plan, fraction, up):
        """Site pose a fraction of the way along a planned flip (quintic timing; geodesic or staged turn)."""
        progress = _smooth(fraction)
        position = plan["lift"] + progress * (plan["above"] - plan["lift"])
        position = position + 4.0 * progress * (1.0 - progress) * plan["bump"] * up
        if plan["shape"] == "geodesic":
            return position, _slerp(plan["start"], plan["end"], progress)
        # Approach azimuth follows the yaw, approach elevation the tip-up (both are quintic in their windows).
        yaw = _smooth(fraction / STAGED_YAW_END)
        tip = _smooth((fraction - STAGED_TIP_START) / (1.0 - STAGED_TIP_START))
        return (
            position,
            _rotation(up, yaw * plan["twist"]) @ _rotation(plan["turn_axis"], tip * plan["tilt"]) @ plan["start"],
        )

    def _flip_bump(self, plan, site, top, up, pose=None):
        """Smallest height bump that keeps the held object and the gripper clear of the table along the flip."""
        centre, rotation = self._object() if pose is None else pose
        held = np.vstack(((centre + self._points @ rotation.T - site) @ plan["start"], GRIPPER_HULL))
        # The turn does not depend on the bump, which only adds 4 p (1 - p) * bump to every height.
        heights, lifts = [], []
        for fraction in np.linspace(0.0, 1.0, FLIP_SAMPLES):
            position, orientation = self._flip_pose({**plan, "bump": 0.0}, fraction, up)
            progress = _smooth(fraction)
            heights.append(float(np.min((position + held @ orientation.T - top) @ up)))
            lifts.append(4.0 * progress * (1.0 - progress))
        heights, lifts = np.array(heights), np.array(lifts)
        for bump in TRANSFER_BUMPS_M:
            if np.all(heights + lifts * bump >= TABLE_CLEARANCE_M):
                return bump
        return None

    def _flip_steps(self, plan, up):
        """Control steps for the flip: site speed at most CARRY_SPEED_MPS, and the turn about the closing axis at most
        TRANSFER_RATE_RAD (a staged yaw at most STAGED_YAW_RATE_RAD) per step, under the quintic timing."""
        progress = np.array([_smooth(fraction) for fraction in np.linspace(0.0, 1.0, FLIP_SAMPLES)])
        positions = (
            plan["lift"]
            + progress[:, None] * (plan["above"] - plan["lift"])
            + (4.0 * progress * (1.0 - progress) * plan["bump"])[:, None] * up
        )
        linear = float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1))) * (FLIP_SAMPLES - 1)
        if plan["shape"] == "geodesic":
            angular = 1.875 * _turn_angle(plan["start"], plan["end"]) / TRANSFER_RATE_RAD
        else:
            angular = max(
                1.875 / STAGED_YAW_END * abs(plan["twist"]) / STAGED_YAW_RATE_RAD,
                1.875 / (1.0 - STAGED_TIP_START) * plan["tilt"] / TRANSFER_RATE_RAD,
            )
        return int(np.ceil(max(linear / (CARRY_SPEED_MPS * self.control_dt), angular)))

    def _plan_rigid(self, kinematics, pose=None, require_camera=True, quick=False, merge_turn=True):
        """Camera-up top-down pinch and lift-turn-carry flip with the cheapest joint-space path, or None.

        Only camera-up plans exist: the grasp puts the wrist camera toward the lying object's top, so it ends above the
        grip. Candidates vary the wrist-turn way onto the grasp, the placement (the lying position plus offsets), the
        final approach measured from the placement's bearing, and the flip shape. Each is tracked by continuation IK
        from the current joints and ranked by weighted joint travel, wrist-singularity and joint-margin penalties and
        flip time. ``pose`` (centre, rotation) plans for a predicted object pose; ``quick`` searches a reduced set.
        ``merge_turn`` spreads the wrist legs along the approach (from the start pose); otherwise they turn in place.
        ``require_camera`` is kept for callers; camera-down plans are never returned.
        """
        del require_camera
        top, table = self._table()
        up = table[:, 2]
        centre, rotation = self._object() if pose is None else pose
        grasp = RIGID_GRASPS[self.object_id]
        site = centre + rotation @ np.asarray(grasp["point"]) + grasp["site_rise_m"] * up
        axis = _unit(rotation[:, 2] - up * np.dot(rotation[:, 2], up))
        turn = _unit(np.cross(axis, up))
        tilt = float(np.arccos(np.clip(np.dot(rotation[:, 2], up), -1.0, 1.0)))
        upright = _rotation(turn, tilt)
        lift = site + TRANSFER_LIFT_M * up
        data = self.env.sim.data._data
        camera = self.env.sim.model._model.camera("robot0_eye_in_hand").id
        camera_offset = self._eef_rotation().T @ (data.cam_xpos[camera] - self._eef())
        start = _frame(-turn, -up)  # grip-site +y (the wrist camera side) along the lying top: it ends on top
        lying_t = (table.T @ (centre - top))[:2]
        base_t = (table.T @ (self.base - top))[:2]
        edge = np.asarray(self.env.arena.table_half_size[:2]) - PLACE_EDGE_MARGIN_M
        offsets = PLACE_QUICK_OFFSETS_T if quick else PLACE_OFFSETS_T
        deltas = PLACE_QUICK_DELTAS_RAD if quick else PLACE_APPROACH_DELTAS_RAD
        shapes = ("staged",) if quick else ("staged", "geodesic")
        best = None
        pre_grasp = site - PRE_GRASP_M * start[:, 2]
        for wrist_angle, wrist in _wrist_turns(kinematics.start[1], start, up):
            count = len(wrist) + 1
            legs = [
                (kinematics.start[0] + (k / count if merge_turn else 0.0) * (pre_grasp - kinematics.start[0]), leg)
                for k, leg in enumerate(wrist, 1)
            ]
            prefix = legs + [(pre_grasp, start), (site, start), (lift, start)]
            margin0, travel0, align0, q_lift = kinematics.track(prefix)
            if margin0 < IK_MARGIN_MIN_RAD:
                continue
            places = []
            for offset in offsets:  # offsets clipped onto the same spot near the table edge are tried once
                place_t = np.clip(lying_t + offset, -PLACE_BOX_T, PLACE_BOX_T)
                if all(np.linalg.norm(place_t - other) > PLACEMENT_SEPARATION_M for other in places):
                    places.append(place_t)
            for place_t in places:
                placed = top + table @ np.r_[place_t, -self.spec["upright_lower_z_m"] + PLACEMENT_CLEARANCE_M]
                bearing = float(np.arctan2(*(place_t - base_t)[::-1]))
                for delta in deltas:
                    approach = table @ [np.cos(bearing + delta), np.sin(bearing + delta), 0.0]
                    twist = float(np.arctan2(np.dot(np.cross(axis, approach), up), np.dot(axis, approach)))
                    motion = _rotation(up, twist) @ upright
                    standing = placed + (self._points @ rotation.T) @ motion.T
                    if np.any(np.abs(((standing - top) @ table)[:, :2]) > edge):
                        continue
                    end = motion @ start
                    final = placed + motion @ (site - centre)
                    retreat = [-RETREAT_M * approach + RISE_M * up]
                    placement = [(final, end)] + [(final + sum(retreat[: i + 1]), end) for i in range(len(retreat))]
                    if not all(np.dot(position + end @ camera_offset - top, up) > 0 for position, _ in placement):
                        continue
                    above = final + PLACE_ABOVE_M * up
                    for shape in shapes:
                        if shape == "geodesic" and abs(twist) > GEODESIC_TWIST_MAX_RAD:
                            continue
                        plan = {
                            "shape": shape,
                            "site": site,
                            "wrist": wrist,
                            "wrist_legs": legs,
                            "merge_turn": bool(merge_turn),
                            "start": start,
                            "end": end,
                            "lift": lift,
                            "above": above,
                            "bump": 0.0,
                            "twist": twist,
                            "tilt": tilt,
                            "turn_axis": turn,
                            "retreat": retreat,
                        }
                        bump = self._flip_bump(plan, site, top, up, pose)
                        if bump is None:
                            continue
                        plan["bump"] = bump
                        samples = (
                            GEODESIC_CLEARANCE_SAMPLES
                            if shape == "geodesic"
                            else np.linspace(CLEARANCE_SAMPLE_START, 1.0, CLEARANCE_SAMPLE_COUNT)
                        )
                        poses = [self._flip_pose(plan, fraction, up) for fraction in samples] + placement
                        margin1, travel1, align1, _ = kinematics.track(poses, q=q_lift, start=(lift, start))
                        margin = min(margin0, margin1)
                        if margin < IK_MARGIN_MIN_RAD:
                            continue
                        travel, align = travel0 + travel1, max(align0, align1)
                        steps = self._flip_steps(plan, up)
                        cost = (
                            float(JOINT_TRAVEL_WEIGHTS @ travel)
                            + WRIST_ALIGN_WEIGHT * max(0.0, align - WRIST_ALIGN_SOFT)
                            + MARGIN_WEIGHT * max(0.0, MARGIN_SOFT_RAD - margin)
                            + FLIP_TIME_WEIGHT_PER_S * steps * self.control_dt
                        )
                        if best is None or cost < best["cost"]:
                            plan.update(
                                turn_rad=_turn_angle(start, end),
                                wrist_rad=float(wrist_angle),
                                margin_rad=margin,
                                camera_clear=True,
                                cost=cost,
                                align=align,
                                travel=travel,
                                steps=steps,
                                place_t=place_t,
                                approach_deg=float(np.degrees(bearing + delta)),
                            )
                            best = plan
        return best

    def _plan_reorient(self, kinematics):
        """Plan a table-normal yaw before the camera-up upright.

        Each candidate predicts a landed pose for the upright check. After yaw, the measured pose determines
        whether the held grasp continues or the object must be set down and regrasped.
        """
        top, table = self._table()
        up = table[:, 2]
        centre, rotation = self._object()
        grasp = RIGID_GRASPS[self.object_id]
        site = centre + rotation @ np.asarray(grasp["point"]) + grasp["site_rise_m"] * up
        axis = _unit(rotation[:, 2] - up * np.dot(rotation[:, 2], up))
        turn = _unit(np.cross(axis, up))
        lift = site + TRANSFER_LIFT_M * up
        # Rise until the open fingertips clear the lying object, so that the regrasp can turn the wrist in place.
        above_site = float(np.max((centre + self._points @ rotation.T - site) @ up))
        rise = max(RISE_M, above_site + float(np.max(GRIPPER_HULL[:, 2])) + REORIENT_CLEARANCE_M)
        edge = np.asarray(self.env.arena.table_half_size[:2]) - REORIENT_EDGE_MARGIN_M
        follow = _ArmKinematics(self.env)
        best = None
        for sign in (1.0, -1.0):
            start = _frame(sign * turn, -up)
            for wrist_angle, wrist in _wrist_turns(kinematics.start[1], start, up):
                pick = [(kinematics.start[0], leg) for leg in wrist]
                pick += [(site - PRE_GRASP_M * start[:, 2], start), (site, start), (lift, start)]
                if kinematics.path_margin(pick) < IK_MARGIN_MIN_RAD:
                    continue
                for yaw in REORIENT_YAWS_RAD:
                    spin = _rotation(up, yaw)
                    landed = (site + spin @ (centre - site), spin @ rotation)
                    points = (landed[0] + self._points @ landed[1].T - top) @ table
                    origin = table.T @ (landed[0] - top)
                    if np.any(np.abs(points[:, :2]) > edge) or np.any(np.abs(origin[:2]) > REORIENT_BOX_T):
                        continue
                    end = spin @ start
                    count = int(np.ceil(abs(yaw) / WRIST_LEG_RAD))
                    poses = pick + [(lift, _rotation(up, yaw * k / count) @ start) for k in range(1, count + 1)]
                    poses += [(site, end), (site + rise * up, end)]
                    margin = kinematics.path_margin(poses)
                    if margin < IK_MARGIN_MIN_RAD:
                        continue
                    follow.rest, follow.start = kinematics.end_joints, (site + rise * up, end)
                    upright = self._plan_rigid(follow, pose=landed, quick=True, merge_turn=False)
                    if upright is None:
                        continue
                    # The loaded turn on the spot runs at the in-air turn rate.
                    cost = APPROACH_TURN_WEIGHT * wrist_angle + abs(yaw) + upright["cost"]
                    margin = min(margin, upright["margin_rad"])
                    key = (
                        margin < REORIENT_MARGIN_MIN_RAD,
                        cost - REORIENT_MARGIN_WEIGHT * min(margin, REORIENT_MARGIN_CAP_RAD),
                    )
                    if best is None or key < best[0]:
                        best = (
                            key,
                            {
                                "site": site,
                                "wrist": wrist,
                                "start": start,
                                "next_start": upright["start"],
                                "lift": lift,
                                "yaw_rad": float(yaw),
                                "rise_m": rise,
                                "wrist_rad": float(wrist_angle),
                                "margin_rad": margin,
                            },
                        )
        return None if best is None else best[1]

    def _reorient(self, plan):
        """Yaw the held object, then continue a matching grasp or set it down for regrasp."""
        up = self._table()[1][:, 2]
        if plan["wrist"] and not (yield from self._turn_wrist(plan["wrist"])):
            return False
        self.orientation = plan["start"]
        if not (yield from self._grasp(plan["site"], RIGID_GRASPS[self.object_id]["early_close_m"])):
            return False
        self.phase = "lift"
        if not (
            yield from self._move(
                plan["lift"], speed=CARRY_SPEED_MPS, timeout=RIGID_LIFT_TIMEOUT_STEPS, clearance_m=TABLE_CLEARANCE_M
            )
        ):
            self._stop("lift_stalled" if self.grasp.holding() else "lift_lost_grasp")
            return False
        self.phase = "reorient"
        hold = self._eef()
        count = int(np.ceil(1.875 * abs(plan["yaw_rad"]) / TRANSFER_RATE_RAD))
        for index in range(1, count + 1):
            time = index / count
            fraction = _smooth(time)
            # Each target is a small step along the planned sense, so the OSC's shortest arc turns that way too.
            self.orientation = _rotation(up, fraction * plan["yaw_rad"]) @ plan["start"]
            yield self._command(hold, rotation_limit=REORIENT_ROTATION_LIMIT)
            if not self.grasp.holding():
                self._stop("object_slipped_in_reorient")
                return False
        # A matching camera-up grasp can continue from the measured held pose without setting the object down.
        if (
            self.grasp.holding()
            and not self.env.get_metrics()["touching_table"]
            and _turn_angle(self._eef_rotation(), plan["next_start"]) < REORIENT_CONTINUE_ANGLE_RAD
        ):
            centre, rotation = self._object()
            grasp = RIGID_GRASPS[self.object_id]
            site = centre + rotation @ np.asarray(grasp["point"]) + grasp["site_rise_m"] * up
            grip_error = float(np.linalg.norm(site - self._eef()))
            if grip_error < GRIP_DRIFT_MAX_M:
                lift_height = float(np.dot(self._eef() - plan["site"], up))
                landed = (centre - lift_height * up, rotation)
                upright = self._plan_rigid(_ArmKinematics(self.env), pose=landed, require_camera=True)
                if (
                    upright is not None
                    and _turn_angle(self._eef_rotation(), upright["start"]) < REORIENT_CONTINUE_ANGLE_RAD
                    and np.linalg.norm(self._eef() - upright["lift"]) < TRANSFER_LIFT_M
                ):
                    self._log("continued_grasp", grip_error_m=grip_error)
                    return upright
        self.phase = "set_down"
        top = self._table()[0]
        for _ in range(SETDOWN_TIMEOUT_STEPS):
            if self.env.get_metrics()["touching_table"]:
                break
            gap = self.grasp.bottom_gap(top, up)
            speed = PLACE_SPEED_MPS if gap > PLACE_SLOW_GAP_M else PLACE_SLOW_SPEED_MPS
            yield self._command(
                self._eef() - min(speed * OSC_LAG_S, max(gap - SETDOWN_CLEARANCE_M, 0.0)) * up,
                limit=SETDOWN_COMMAND_LIMIT_M,
            )
        else:
            self._stop("set_down_timeout")
            return False
        self.phase = "regrasp"
        self.grip = OPEN
        hold = self._eef()
        for _ in range(OPEN_STEPS):
            if self.grasp.finger_opening() >= self.grasp.width + OPEN_CLEARANCE_M:
                break
            yield self._command(hold)
        if not (yield from self._retreat_leg(plan["rise_m"] * up)):
            self._stop("retreat_stalled")
            return False
        hold = self._eef()
        for _ in range(REORIENT_SETTLE_STEPS):
            if self.env.get_metrics()["still"]:
                break
            yield self._command(hold)
        return True

    def _rigid(self):
        continued = False
        plan = self._plan_rigid(_ArmKinematics(self.env))
        if plan is None:
            # No camera-up pinch inside joint 7's range (the object's top points back toward the robot, a little to
            # its right): pick it, turn it on the spot and continue or regrasp. Never fall back to camera-down.
            reorient = self._plan_reorient(_ArmKinematics(self.env))
            if reorient is not None:
                self._log(
                    "plan",
                    strategy="reorient",
                    yaw_rad=reorient["yaw_rad"],
                    wrist_rad=reorient["wrist_rad"],
                    margin_rad=reorient["margin_rad"],
                )
                handoff = yield from self._reorient(reorient)
                if not handoff:
                    return
                continued = handoff is not True
                # After a set-down the hand is right above the object: the regrasp turns the wrist in place.
                plan = handoff if continued else self._plan_rigid(_ArmKinematics(self.env), merge_turn=False)
        if plan is None:
            self._stop("no_camera_up_plan")
            return
        self._log(
            "plan",
            strategy="lift_turn_place",
            shape=plan["shape"],
            turn_rad=plan["turn_rad"],
            twist_rad=plan["twist"],
            wrist_rad=plan["wrist_rad"],
            bump_m=plan["bump"],
            margin_rad=plan["margin_rad"],
            wrist_align=plan["align"],
            joint_cost=plan["cost"],
            place_t=plan["place_t"],
            approach_deg=plan["approach_deg"],
            camera_up=plan["camera_clear"],
        )
        if not continued:
            if plan["wrist"] and not plan["merge_turn"] and not (yield from self._turn_wrist(plan["wrist"])):
                return
            self.orientation = plan["start"]
            legs = plan["wrist_legs"] if plan["merge_turn"] else ()
            if not (yield from self._grasp(plan["site"], RIGID_GRASPS[self.object_id]["early_close_m"], legs=legs)):
                return
            self.phase = "lift"
            if not (
                yield from self._move(
                    plan["lift"], speed=CARRY_SPEED_MPS, timeout=RIGID_LIFT_TIMEOUT_STEPS, clearance_m=TABLE_CLEARANCE_M
                )
            ):
                self._stop("lift_stalled" if self.grasp.holding() else "lift_lost_grasp")
                return
        self.phase = "transfer"
        up = self._table()[1][:, 2]
        count = self._flip_steps(plan, up)
        for index in range(1, count + 1):
            # Each target is a small step along the planned turn, so the OSC's shortest arc turns that way too.
            position, self.orientation = self._flip_pose(plan, index / count, up)
            yield self._command(position, limit=TRANSFER_COMMAND_LIMIT_M, rotation_limit=TRANSFER_ROTATION_LIMIT)
            if not self.grasp.holding():
                self._stop("object_slipped_in_transfer")
                return
            if self.grasp.up_cosine() >= SLOW_DESCENT_UP_COSINE_MIN:
                break  # finish the remaining tilt in the support-preserving descent, never chase a stale hover
        # A loaded pinch can finish with residual tilt; leveling preserves support while removing it.
        if not self.grasp.holding() or self.grasp.up_cosine() < UP_COSINE_MIN:
            self._stop("object_slipped_in_turn")
            return
        self.phase = "place"
        top, _ = self._table()
        for _ in range(SETDOWN_TIMEOUT_STEPS):
            gap = self.grasp.bottom_gap(top, up)
            if self.env.get_metrics()["touching_table"] and self.grasp.up_cosine() > DEFAULT_RELEASE_UP_COSINE_MIN:
                break
            target = self._level()
            speed = PLACE_SPEED_MPS if gap > PLACE_SLOW_GAP_M else PLACE_SLOW_SPEED_MPS
            descent = min(speed * OSC_LAG_S, max(gap - SETDOWN_CLEARANCE_M, 0.0))
            yield self._command(target - descent * up, limit=SETDOWN_COMMAND_LIMIT_M)
        else:
            self._stop("place_timeout")
            return
        self._log("placed", up_cosine=self.grasp.up_cosine())
        yield from self._release(plan["retreat"])

    # --- episode ---------------------------------------------------------------------------------------------

    def _run(self):
        if self.object_id == "wine_bottle":
            yield from self._bottle()
        else:
            yield from self._rigid()

    def _move(self, target, *, close_within=0.0, clearance_m=0.0, **kwargs):
        conditions = self.grasp.move_conditions(
            close_within=close_within,
            clearance_m=clearance_m,
            tolerance=kwargs.get("tolerance", MOVE_POSITION_TOLERANCE_M),
        )
        return (yield from super()._move(target, **kwargs, **conditions))

    def _grasp(self, site, early_close=0.0, legs=()):
        def measured_site():
            grasp = RIGID_GRASPS[self.object_id]
            centre, rotation = self._object()
            return centre + rotation @ grasp["point"] + grasp["site_rise_m"] * self._table()[1][:, 2]

        live_site = measured_site if self.object_id == "tomato_soup_can" else None
        return (yield from self.grasp.grasp(site, early_close, legs, live_site=live_site))

    def _retreat_leg(self, displacement):
        return (yield from self.grasp.retreat_leg(displacement))
