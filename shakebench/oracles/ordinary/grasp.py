"""Contact-grasp geometry and sequences, composed only by tasks that need them.

Object pose, contact evidence, support frame and geometry are explicit bindings.
No task must implement a hidden _object/_points contract to use ordinary motion.
"""

import numpy as np

from shakebench.oracles.ordinary.control import ANGULAR_ACCEL_RAD_S2, LINEAR_ACCEL_MPS2
from shakebench.oracles.ordinary.kinematics import _slerp, _unit
from shakebench.oracles.ordinary.motion import CLOSE, OPEN

# Grip-site frame (z = approach): pad centres sit 3.6 mm behind the site, the palm 31 mm behind it.
PAD_CENTRE_BEHIND_SITE_M = 0.0036
PRE_GRASP_M = 0.05
TRANSIT_SPEED_MPS = 0.30
DESCEND_SPEED_MPS = 0.10
CARRY_SPEED_MPS = 0.12
RETREAT_SPEED_MPS = 0.15
RETREAT_TIMEOUT_STEPS = 60
# The finger targets ramp from open to closed in 10 steps; the pinch has its full force only after that.
CLOSE_STEPS = 10
OPEN_STEPS = 10
OPEN_CLEARANCE_M = 0.008  # retreat once the fingers are this much wider than the pinch
SETTLE_STEPS = 10  # at most, above the grasp before descending
SETTLE_SPEED_MPS = 0.02
SETTLE_TOLERANCE_M = 0.003
GRIP_SETTLE_STEPS = 3  # extra steps allowed for both pad contacts to appear after closing
FINGERS_ON_AIR_M = 0.005  # finger opening below which the pinch holds nothing (narrowest pinch: 25 mm neck)
GRIP_DRIFT_MAX_M = 0.015  # the recorded pinch point may drift this far from the pad centre
CONTACT_GRASP_TOLERANCE_M = 0.004  # both pads can stop a broad box just outside the nominal site tolerance
TRANSFER_RATE_RAD = 0.045
TRANSFER_BUMPS_M = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12)
TABLE_CLEARANCE_M = 0.012
TRANSFER_SAMPLES = 21
# Grip-site frame corners of the Panda hand and fingertips (fingers at most 50 mm off the closing centre).
GRIPPER_HULL = np.array(
    [[x, y, z] for x in (-0.1, 0.1) for y in (-0.0316, 0.0316) for z in (-0.123, -0.031)]
    + [[x, y, 0.0092] for x in (-0.05, 0.05) for y in (-0.0105, 0.0105)]
)
WRIST_LEG_TOLERANCE_RAD = 0.25  # hand over to the next leg this close to the current one
WRIST_LEG_TIMEOUT_STEPS = 60
# From the start pose the planned wrist legs are spread along the approach, so the wrist turns while the arm moves
# instead of spinning in place first. (After a set-down the regrasp still turns in place above the object.)
APPROACH_LEG_TOLERANCE_M = 0.03
VERIFY_STEPS = 60
# Closed Panda fingertip with the closing axis along the push: one finger face, 17.8 mm wide (collision mesh).
PUSHER_HALF_WIDTH = 0.0089
# Closed fingertip footprint: 29.6 mm along the push (two fingers in line) x 17.8 mm across.
FOOTPRINT_HALF_ALONG_M, FOOTPRINT_HALF_ACROSS_M = 0.0148, PUSHER_HALF_WIDTH


def finger_geom_groups(model):
    """Fingers and pads are both load-bearing on the official Panda."""
    return tuple(
        {model.geom(f"gripper0_right_finger{i}{suffix}_collision").id for suffix in ("", "_pad")} for i in (1, 2)
    )


class ContactGrasp:
    """Bind task evidence to robot-only grasp and retreat operations."""

    def __init__(self, oracle, *, contacts, pads, object_pose, table, points, pinched=None, holding=None):
        self.oracle = oracle
        self.contacts = contacts
        self.pads = pads
        self.object_pose = object_pose
        self.table = table
        self.points = points
        self.is_pinched = self.pinched if pinched is None else pinched
        self.is_holding = self.holding if holding is None else holding
        self.local_point = np.zeros(3)
        self.width = 0.0
        self.closed_at = 0
        self.approach_rotation_limit = 0.6

    def move_conditions(self, *, close_within=0.0, clearance_m=0.0, tolerance=0.003):
        """Supply contact/clearance evidence to the same move used by every task."""

        def reached(distance):
            if clearance_m:
                top, rotation = self.table()
                return self.bottom_gap(top, rotation[:, 2]) >= clearance_m
            return distance < tolerance or (
                close_within > 0 and distance < CONTACT_GRASP_TOLERANCE_M and self.is_pinched()
            )

        def before_step(distance):
            if distance < close_within:
                self.close()

        return {
            "reached": reached,
            "before_step": before_step,
            "guard": self.is_holding if clearance_m else None,
        }

    def pinched(self):
        return self.pads() <= self.contacts()

    def finger_opening(self):
        return self.oracle.state.opening()

    def open(self):
        """Open at the measured wrist pose; retreat still checks actual contact clearance."""
        self.oracle.grip = OPEN
        self.oracle.orientation = self.oracle._eef_rotation()
        return (
            yield from self.oracle.motion.wait_until(
                lambda: self.finger_opening() >= self.width + OPEN_CLEARANCE_M,
                timeout_s=OPEN_STEPS * self.oracle.control_dt,
                command=self.oracle._command,
            )
        )

    def close(self):
        if self.oracle.grip != CLOSE:
            self.oracle.grip = CLOSE
            self.closed_at = self.oracle.steps

    def pad_centre(self):
        return self.oracle._eef() - PAD_CENTRE_BEHIND_SITE_M * self.oracle._eef_rotation()[:, 2]

    def holding(self):
        """Geometric grasp check: fingers still on the object and the pinch point still between the pads.

        The stiff official pad contacts are single points that drop out of the contact list for a step or two
        while an object turns inside the pinch, so contact presence alone is not a usable signal. The pinch
        point is recorded in the object frame when the grasp closes; it lies on the in-hand turning axis.
        """
        if self.finger_opening() < FINGERS_ON_AIR_M:
            return False
        centre, rotation = self.object_pose()
        return bool(np.linalg.norm(centre + rotation @ self.local_point - self.pad_centre()) < GRIP_DRIFT_MAX_M)

    def up_cosine(self):
        _, rotation = self.object_pose()
        return float(np.dot(self.table()[1][:, 2], rotation[:, 2]))

    def grasp(self, site, early_close=0.0, legs=(), *, live_site=None):
        """Approach along the planned approach axis, descend with open fingers and pinch.

        ``legs`` are (position, rotation) waypoints on the way to the pre-grasp: the wrist turns the planned way
        through their rotations while the arm moves. If the object moved during approach, ``live_site``
        tracks its grasp point through descent and finger closure.
        """
        approach = self.oracle.orientation[:, 2]
        final = self.oracle.orientation
        self.oracle.phase = "approach"
        pre_grasp = site - PRE_GRASP_M * approach
        for position, rotation in legs:
            self.oracle.orientation = rotation
            for _ in range(WRIST_LEG_TIMEOUT_STEPS):
                current = self.oracle._eef()
                close = np.linalg.norm(current - position) < APPROACH_LEG_TOLERANCE_M
                if close and self.oracle._orientation_error() < WRIST_LEG_TOLERANCE_RAD:
                    break
                delta = position - current
                distance = float(np.linalg.norm(delta))
                # Brake for the pre-grasp, not for each waypoint: the arm passes through them.
                step = min(
                    distance, self.oracle._travel_step(float(np.linalg.norm(pre_grasp - current)), TRANSIT_SPEED_MPS)
                )
                waypoint = current + (delta * step / distance if distance > 1e-9 else 0.0)
                yield self.oracle._command(waypoint, limit=max(0.004, step), rotation_limit=0.6)
            else:
                self.oracle._stop("wrist_turn_stalled")
                return False
        self.oracle.orientation = final
        if not (
            yield from self.oracle._move(
                pre_grasp,
                speed=TRANSIT_SPEED_MPS,
                tolerance=0.006,
                timeout=250,
                rotation_limit=self.approach_rotation_limit,
            )
        ):
            self.oracle._stop("approach_stalled")
            return False
        # The approach ends inside a loose tolerance while still moving; settle before descending so the residual
        # speed does not carry the fingers sideways onto a neighbouring part.
        previous = self.oracle._eef()
        for _ in range(SETTLE_STEPS):
            yield self.oracle._command(pre_grasp, limit=0.01)
            speed = np.linalg.norm(self.oracle._eef() - previous) / self.oracle.control_dt
            previous = self.oracle._eef()
            if speed < SETTLE_SPEED_MPS and np.linalg.norm(self.oracle._eef() - pre_grasp) < SETTLE_TOLERANCE_M:
                break
        self.oracle.phase = "descend"
        if live_site is not None and np.linalg.norm(live_site() - site) > CONTACT_GRASP_TOLERANCE_M:
            site = live_site
        if not (yield from self.oracle._move(site, speed=DESCEND_SPEED_MPS, tolerance=0.002, close_within=early_close)):
            self.oracle._stop("descend_blocked")
            return False
        self.oracle.phase = "grasp"
        self.close()
        for _ in range(CLOSE_STEPS + GRIP_SETTLE_STEPS):
            if self.oracle.steps - self.closed_at >= CLOSE_STEPS and self.is_pinched():
                centre, rotation = self.object_pose()
                self.local_point = rotation.T @ (self.pad_centre() - centre)
                self.width = self.finger_opening()
                return True
            yield self.oracle._command(site)
        self.oracle._stop("grasp_missed")
        return False

    def retreat_leg(self, displacement):
        return (
            yield from self.oracle.motion.retreat(
                displacement,
                clear=lambda: not self.contacts(),
                command=self.oracle._command,
            )
        )

    def horizontal_object_axes(self):
        """Horizontal bottle axis (base toward neck) and the horizontal axis normal to it, in world coordinates."""
        _, rotation = self.object_pose()
        up = self.table()[1][:, 2]
        axis = _unit(rotation[:, 2] - up * np.dot(rotation[:, 2], up))
        return axis, _unit(np.cross(axis, up))

    @staticmethod
    def transfer_pose(lift, above, start, end, bump, fraction, up):
        """Site pose a fraction of the way along the lift-turn-carry transfer."""
        position = lift + fraction * (above - lift) + 4.0 * fraction * (1.0 - fraction) * bump * up
        return position, _slerp(start, end, fraction)

    def transfer_bump(self, site, start, end, lift, above, top, up, pose=None):
        """Smallest height bump that keeps the held object and the gripper clear of the table, or None.

        ``pose`` (centre, rotation) replaces the measured object pose, for a plan from a predicted pose.
        """
        centre, rotation = self.object_pose() if pose is None else pose
        # Object vertices and gripper hull in grip-site coordinates at the planned grasp.
        held = np.vstack(((centre + self.points() @ rotation.T - site) @ start, GRIPPER_HULL))
        for bump in TRANSFER_BUMPS_M:
            for fraction in np.linspace(0.0, 1.0, TRANSFER_SAMPLES):
                position, orientation = self.transfer_pose(lift, above, start, end, bump, fraction, up)
                if np.min((position + held @ orientation.T - top) @ up) < TABLE_CLEARANCE_M:
                    break
            else:
                return bump
        return None

    def bottom_gap(self, top, up):
        centre, rotation = self.object_pose()
        return float(np.min((centre + self.points() @ rotation.T - top) @ up))
