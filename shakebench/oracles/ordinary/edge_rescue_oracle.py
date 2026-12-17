"""Contact-only EdgeRescue controller with reachable strokes and released verification.

Geometry is read from live host kinematics. All physical motion uses the existing
OSC action interface; planning uses scratch arm kinematics and never steps physics.
The environment owns coverage, support, release and continuous-hold acceptance.
"""

import numpy as np
from robosuite.utils.control_utils import orientation_error
from scipy.spatial import ConvexHull

from shakebench.environments.edge_rescue import (
    IN_ZONE_HOLD_RULE,
    RELEASE_DISTANCE_M,
    object_extents,
    object_support,
    safe_center_xy_m,
    safe_projection_fraction,
    variant_spec,
)
from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.grasp import FOOTPRINT_HALF_ACROSS_M, FOOTPRINT_HALF_ALONG_M
from shakebench.oracles.ordinary.kinematics import (
    IK_MARGIN_MIN_RAD,
    JOINT_TRAVEL_WEIGHTS,
    MARGIN_SOFT_RAD,
    MARGIN_WEIGHT,
    WRIST_ALIGN_SOFT,
    WRIST_ALIGN_WEIGHT,
    _ArmKinematics,
)
from shakebench.oracles.ordinary.motion import CLOSE, OSC_LAG_S

FAR_PULL_TILT_RAD = np.radians(30.0)


# Oracle parameters (SI units unless the name specifies otherwise).
PUSH_TILT_CANDIDATES_DEG = [0, 15, 30, 45, 60]
MESH_COVERAGE_HEADROOM = 0.05
DEFAULT_COVERAGE_HEADROOM = 0.10
MAX_SAFE_COVERAGE = 0.98
RELEASE_COVERAGE_HEADROOM = 0.05
FINGERTIP_DROP_M = 0.006
MESH_MIN_PUSH_HEIGHT_M = 0.055
MESH_PUSH_HEIGHT_OFFSET_M = 0.025
DEFAULT_MIN_PUSH_HEIGHT_M = 0.045
DEFAULT_PUSH_HEIGHT_OFFSET_M = 0.015
CONTACT_DISTANCE_M = 0.001
MIN_HORIZONTAL_AXIS_NORM = 0.9
CYLINDER_MIN_PUSH_HEIGHT_M = 0.030
CYLINDER_PUSH_HEIGHT_OFFSET_M = 0.006
FAR_PULL_LEAD_M = 0.012
FAR_PULL_ERROR_M = 0.10
NEAR_PULL_LEAD_M = 0.004
PUSH_BASE_LEAD_M = 0.004
PUSH_SPEED_GAIN_S = 0.10
PUSH_TARGET_SPEED_MPS = 0.035
PUSH_MIN_LEAD_M = 0.002
PUSH_MAX_LEAD_M = 0.007
NEAR_PUSH_MAX_LEAD_M = 0.003
NEAR_PUSH_ERROR_M = 0.045
MIN_HEADING_PROGRESS_M = 0.010
HEADING_DUPLICATE_COSINE = 0.999
SAME_FACE_ANGLE_DEG = 10
APPROACH_STANDOFF_M = 0.012
APPROACH_MIN_HEIGHT_M = 0.12
APPROACH_HEIGHT_OFFSET_M = 0.07
PLANNED_STROKE_LENGTH_M = 0.035
BARYCENTRIC_TOLERANCE = 1e-7
SUPPORT_ALIGNMENT_EXPONENT = 4
SUPPORT_TILT_MARGIN_FRACTION = 0.5
SUPPORT_MIN_TILT_TOLERANCE_DEG = 0.5
SUPPORT_MAX_TILT_TOLERANCE_DEG = 5
RESEAT_FOOTPRINT_MARGIN_M = 0.003
RESEAT_PRESS_DEPTH_M = 0.006
RESEAT_PRESS_ANGLE_DEG = 45
RESEAT_MIN_PRESS_FRACTION = 0.25
RESEAT_MIN_SITE_HEIGHT_M = 0.028
RESEAT_SITE_CLEARANCE_M = 0.006
RESEAT_HOVER_HEIGHT_M = 0.17
APPROACH_TIMEOUT_STEPS = 80
RESEAT_CONTACT_STEPS = 40
RESEAT_COMMAND_LIMIT_M = 0.015
RESEAT_ROTATION_LIMIT = 0.3
RESEAT_TIMEOUT_STEPS = 150
RESEAT_STALL_STEPS = 40
RESEAT_NO_CONTACT_STEPS = 40
RESEAT_SPEED_MPS = 0.035
RESEAT_BRAKE_ANGLE_DEG = 25
RESEAT_TABLE_MARGIN_M = 0.020
RESEAT_VERTICAL_COMMAND_LIMIT_M = 0.006
RESEAT_RETREAT_TIMEOUT_STEPS = 70
TRANSIT_TOLERANCE_M = 0.008
TRANSIT_SPEED_MPS = 0.25
TRANSIT_ROTATION_TOLERANCE_RAD = 0.08
TRANSIT_MIN_PROGRESS_M = 0.0005
TRANSIT_STALL_STEPS = 30
TRANSIT_COMMAND_LIMIT_M = 0.035
TRANSIT_ROTATION_LIMIT = 0.5
RELEASE_CLEAR_DISTANCE_M = 0.115
RELEASE_BACKOFF_M = 0.020
RELEASE_BACKOFF_STEPS = 20
RELEASE_BACKOFF_TOLERANCE_M = 0.004
RELEASE_BACKOFF_COMMAND_LIMIT_M = 0.006
RELEASE_ROTATION_LIMIT = 0.3
RELEASE_MIN_LIFT_M = 0.06
RELEASE_HEIGHT_MARGIN_M = 0.03
RELEASE_TIMEOUT_STEPS = 70
RELEASE_SPEED_MPS = 0.25
RELEASE_COMMAND_LIMIT_M = 0.030
COVERAGE_RETRY_STEPS = 8
MAX_COVERAGE_HEADROOM = 0.20
COVERAGE_HEADROOM_STEP = 0.03
HOLD_EARLY_RETRY_S = 2.0
HOLD_VERIFY_TIMEOUT_S = 3.75
MIN_HOLD_PROGRESS_S = 0.2
HOLD_ROTATION_LIMIT = 0.3
TILT_RETRY_STEP_DEG = 15
CONTACT_TIMEOUT_STEPS = 70
CONTACT_STANDOFF_M = 0.010
CONTACT_TOLERANCE_M = 0.004
CONTACT_SPEED_MPS = 0.15
CONTACT_COMMAND_LIMIT_M = 0.025
CONTACT_ROTATION_LIMIT = 0.4
CORRECTION_DRIFT_GAIN = 2
CORRECTION_MIN_DISTANCE_M = 0.003
CORRECTION_MAX_DISTANCE_M = 0.020
PUSH_TIMEOUT_STEPS = 240
PUSH_GOAL_TOLERANCE_M = 0.015
PUSH_ALONG_TOLERANCE_M = 0.012
PUSH_HEADING_CHANGE_DEG = 25
PUSH_MIN_PROGRESS_M = 0.0001
PUSH_NO_CONTACT_STEPS = 30
PUSH_STALL_STEPS = 45
MIN_STROKE_PROGRESS_M = 0.002
MESH_PUSH_COMMAND_LIMIT_M = 0.015
DEFAULT_PUSH_COMMAND_LIMIT_M = 0.009
MESH_PUSH_ROTATION_LIMIT = 0.25
DEFAULT_PUSH_ROTATION_LIMIT = 0.3
NUMERICAL_EPS = 1e-12
NORM_EPS = 1e-9
GEOMETRY_EPS = 1e-8
DIRECTION_EPS = 1e-6


class EdgeRescueOracle(ShakeBenchOracle):
    """Plan contact strokes, measure their execution, then release and await the scorer."""

    def _initialize_task(self):
        super()._initialize_task()
        env = self.env
        self._pull_pose = env.task_state.get("start_region") == "far_reachable"
        self._tilt_rad = FAR_PULL_TILT_RAD if self._pull_pose else 0.0
        self._heading = None
        self._minimum_tilt = 0.0
        self._coverage_headroom = (
            MESH_COVERAGE_HEADROOM
            if variant_spec(env.task_state["variant"])["kind"] == "mesh"
            else DEFAULT_COVERAGE_HEADROOM
        )
        self._withdrawal_shift = None
        self._support_retries = 0
        self._support_recenter = False
        self._rejected_support_faces = []
        self.__dict__.pop("_support_face", None)
        self._withdrawal_drift = 0.0
        self._attempt = 0
        self.command_target = None

    def _uses_pull_pose(self):
        return getattr(self, "_pull_pose", self.env.task_state.get("start_region") == "far_reachable")

    def _conditions(self):
        return self.env.get_metrics()["success"]["subconditions"]

    def _before_action(self):
        metrics = self.env.get_metrics()
        if self.verified or metrics["success"]["passed"]:
            self.verified, self.phase = True, "done"
        elif metrics.get("task_rule_violation") or metrics.get("invalid_execution"):
            self.abort_requested, self.phase = True, "failed"

    def _command(self, target, *args, **kwargs):
        self.command_target = np.asarray(target).copy()
        return super()._command(target, *args, **kwargs)

    def _push_complete(self, error, tolerance):
        conditions = self._conditions()
        if self.env.safe_zone_rule == "projected_area_fraction":
            fraction = conditions.get("safe_projection_fraction")
            target = min(
                MAX_SAFE_COVERAGE,
                self.env.success_criteria["safe_projection_min_fraction"]
                + getattr(self, "_coverage_headroom", DEFAULT_COVERAGE_HEADROOM),
            )
            if fraction is None or fraction < target:
                return False
            # Leave a round mesh near the zone center instead of releasing at its first safe crossing.
            variant = self.env.task_state["variant"]
            if variant_spec(variant)["kind"] == "mesh" and np.linalg.norm(error) > tolerance:
                return False
            if variant == "tomato_soup_can" and np.linalg.norm(error) > NEAR_PUSH_ERROR_M:
                return False
            shift = getattr(self, "_withdrawal_shift", None)
            if shift is not None:
                predicted = self._object().copy()
                predicted[:2] += shift
                _, table = self._table()
                rotation = table.T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
                after_release = safe_projection_fraction(
                    self.env.task_state["variant"],
                    predicted,
                    rotation,
                    center_xy_m=safe_center_xy_m(self.env.task_state),
                )
                return after_release >= min(
                    MAX_SAFE_COVERAGE,
                    self.env.success_criteria["safe_projection_min_fraction"] + RELEASE_COVERAGE_HEADROOM,
                )
            return True
        return np.linalg.norm(error) < tolerance or conditions.get("inside_safe_zone", False)

    def _object(self):
        top, rotation = self._table()
        data = self.env.sim.data._data
        return rotation.T @ (data.xpos[self.env.object_body_id] - top)

    def _center_of_mass(self):
        """Use live body kinematics, including on synchronized MJWarp host states."""
        top, rotation = self._table()
        data, model = self.env.sim.data._data, self.env.sim.model._model
        body = self.env.object_body_id
        center = data.xpos[body] + data.xmat[body].reshape(3, 3) @ model.body_ipos[body]
        return rotation.T @ (center - top)

    def _aim(self):
        error = safe_center_xy_m(self.env.task_state) - self._center_of_mass()[:2]
        distance = np.linalg.norm(error)
        direction = error / distance if distance > NORM_EPS else np.array([1.0, 0.0])
        if getattr(self, "_heading", None) is not None:
            direction = self._heading
        _, rotation = self._table()
        along, normal = rotation @ np.r_[direction, 0], rotation[:, 2]
        tilt = getattr(self, "_tilt_rad", FAR_PULL_TILT_RAD if self._uses_pull_pose() else 0.0)
        variant = self.env.task_state["variant"]
        wide_push = variant_spec(variant)["kind"] == "mesh" or variant == "tomato_soup_can"
        closing = np.cross(normal, along) if tilt or wide_push else along
        if np.dot(closing, self.home_closing) < 0:
            closing = -closing
        down = -normal * np.cos(tilt) - along * np.sin(tilt)
        self.orientation = np.column_stack((closing, np.cross(down, closing), down))
        return direction

    def _aim_in_contact(self):
        """Follow a small contact turn using the nearest equivalent symmetric finger frame."""
        closing = self.orientation[:, 0].copy()
        direction = self._aim()
        if self.orientation[:, 0] @ closing < 0:
            self.orientation[:, :2] *= -1
        return direction

    def _offset(self, direction, height=None):
        _, rotation = self._table()
        relative_rotation = rotation.T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
        return self._surface_offset(direction, height, self._object(), self._center_of_mass(), relative_rotation)

    def _surface_offset(self, direction, height, position, center, relative_rotation):
        far_pull = self._uses_pull_pose()
        tilt = getattr(self, "_tilt_rad", FAR_PULL_TILT_RAD if far_pull else 0.0)
        variant = self.env.task_state["variant"]
        mesh = variant_spec(variant)["kind"] == "mesh"
        # The finger side is nearly vertical; its closing-direction back face has a 17.5deg bevel.
        pusher_half = FOOTPRINT_HALF_ACROSS_M if mesh or variant == "tomato_soup_can" else FOOTPRINT_HALF_ALONG_M
        tip_drop = FINGERTIP_DROP_M
        if far_pull:
            pusher_half = FOOTPRINT_HALF_ACROSS_M * np.cos(tilt) - FINGERTIP_DROP_M * np.sin(tilt)
            tip_drop = FOOTPRINT_HALF_ACROSS_M * np.sin(tilt) + FINGERTIP_DROP_M * np.cos(tilt)
            height = max(MESH_MIN_PUSH_HEIGHT_M, position[2] + MESH_PUSH_HEIGHT_OFFSET_M) if height is None else height
            if self.env.task_state["variant"] == "tennis_ball":
                radius = variant_spec("tennis_ball")["size"][0]
                section = np.sqrt(max(0, radius**2 - (height - tip_drop - position[2]) ** 2))
                return float(section + pusher_half)
        if mesh:
            height = (
                max(DEFAULT_MIN_PUSH_HEIGHT_M, position[2] + DEFAULT_PUSH_HEIGHT_OFFSET_M) if height is None else height
            )
            origin = relative_rotation.T @ np.r_[center[:2] - position[:2], height - tip_drop - position[2]]
            ray = relative_rotation.T @ np.r_[-direction, 0]
            planes = variant_spec(self.env.task_state["variant"])["planes"]
            along = planes[:, :3] @ ray
            distance = -(planes[:, :3] @ origin + planes[:, 3])
            exits = along > NUMERICAL_EPS
            entries = along < -NUMERICAL_EPS
            if np.any(exits) and np.all(distance[np.abs(along) <= NUMERICAL_EPS] >= 0):
                offset = np.min(distance[exits] / along[exits])
                entry = np.max(distance[entries] / along[entries]) if np.any(entries) else -np.inf
                if offset >= max(entry, 0):
                    return float(offset + pusher_half)
        if variant == "tomato_soup_can":
            # A centre-line pusher must reach the cylinder section, not its off-axis support point.
            height = (
                max(DEFAULT_MIN_PUSH_HEIGHT_M, position[2] + DEFAULT_PUSH_HEIGHT_OFFSET_M) if height is None else height
            )
            origin = relative_rotation.T @ np.r_[center[:2] - position[:2], height - tip_drop - position[2]]
            ray = relative_rotation.T @ np.r_[-direction, 0]
            radius, half_length = variant_spec(variant)["size"]
            if np.linalg.norm(origin[:2]) <= radius and abs(origin[2]) <= half_length:
                distances = []
                a = np.dot(ray[:2], ray[:2])
                if a > NUMERICAL_EPS:
                    b = np.dot(origin[:2], ray[:2])
                    c = np.dot(origin[:2], origin[:2]) - radius**2
                    distances.append((-b + np.sqrt(max(0, b * b - a * c))) / a)
                if abs(ray[2]) > NUMERICAL_EPS:
                    distances.append((np.copysign(half_length, ray[2]) - origin[2]) / ray[2])
                return float(min(distances) + pusher_half)
        return object_support(self.env.task_state["variant"], relative_rotation.T @ np.r_[direction, 0]) + pusher_half

    def _contact(self):
        data = self.env.sim.data._data
        return any(
            c.dist <= CONTACT_DISTANCE_M
            and (
                (c.geom1 in self.env.object_geom_ids and c.geom2 in self.env.robot_geom_ids)
                or (c.geom2 in self.env.object_geom_ids and c.geom1 in self.env.robot_geom_ids)
            )
            for c in data.contact[: data.ncon]
        )

    def _cylinder_axis(self):
        _, table = self._table()
        axis = (table.T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3))[:2, 2]
        norm = np.linalg.norm(axis)
        return axis / norm if norm > MIN_HORIZONTAL_AXIS_NORM else None

    def _stroke_heading(self):
        """A cylinder rolls sideways and slides axially; plan those contacts separately."""
        error = safe_center_xy_m(self.env.task_state) - self._center_of_mass()[:2]
        distance = np.linalg.norm(error)
        if distance < GEOMETRY_EPS:
            return np.array([1.0, 0.0])
        if self.env.task_state["variant"] == "tomato_soup_can":
            axis = self._cylinder_axis()
            if axis is not None:
                across = np.array([-axis[1], axis[0]])
                direction = max((axis, across), key=lambda vector: abs(error @ vector))
                return direction * np.sign(error @ direction)
        return error / distance

    def _height(self):
        position = self._object()
        if self.env.task_state["variant"] == "tomato_soup_can":
            return self._center_of_mass()[2] + FINGERTIP_DROP_M
        mesh_slide = variant_spec(self.env.task_state["variant"])["kind"] == "mesh" and not self._uses_pull_pose()
        if getattr(self, "_support_recenter", False) or mesh_slide:
            # Keep the fingertip clear of the table while the vertical finger side spans the COM.
            return max(CYLINDER_MIN_PUSH_HEIGHT_M, self._center_of_mass()[2] + CYLINDER_PUSH_HEIGHT_OFFSET_M)
        if self._uses_pull_pose():
            return max(MESH_MIN_PUSH_HEIGHT_M, position[2] + MESH_PUSH_HEIGHT_OFFSET_M)
        return max(DEFAULT_MIN_PUSH_HEIGHT_M, position[2] + DEFAULT_PUSH_HEIGHT_OFFSET_M)

    def _support_normal(self):
        """Table normal in body coordinates; its change measures tilt without counting yaw."""
        _, table = self._table()
        rotation = self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
        return rotation.T @ table[:, 2]

    def _lead(self, error, speed):
        if variant_spec(self.env.task_state["variant"])["kind"] == "mesh":
            return FAR_PULL_LEAD_M if np.linalg.norm(error) > FAR_PULL_ERROR_M else NEAR_PULL_LEAD_M
        lead = float(
            np.clip(
                PUSH_BASE_LEAD_M + PUSH_SPEED_GAIN_S * (PUSH_TARGET_SPEED_MPS - speed), PUSH_MIN_LEAD_M, PUSH_MAX_LEAD_M
            )
        )
        return min(lead, NEAR_PUSH_MAX_LEAD_M) if np.linalg.norm(error) < NEAR_PUSH_ERROR_M else lead

    def _rear(self, direction, height, gap):
        return self._center_of_mass()[:2] - direction * (self._offset(direction, height) + gap)

    def _plan(self, *, fallback_headings=()):
        """Track arm paths; change a mesh's contact angle after an unstable released rest."""
        previous_heading = self._heading
        primary = self._stroke_heading()
        error = safe_center_xy_m(self.env.task_state) - self._center_of_mass()[:2]
        headings = [primary]
        if self.env.task_state["variant"] == "tomato_soup_can":
            direct = error / max(np.linalg.norm(error), NORM_EPS)
            axis = self._cylinder_axis()
            candidates = [direct]
            if axis is not None:
                across = np.array([-axis[1], axis[0]])
                candidates.extend(vector * np.sign(error @ vector) for vector in (axis, across))
            for heading in candidates:
                if error @ heading > MIN_HEADING_PROGRESS_M and all(
                    heading @ old < HEADING_DUPLICATE_COSINE for old in headings
                ):
                    headings.append(heading)
        arm = _ArmKinematics(self.env)
        preferred = (
            FAR_PULL_TILT_RAD
            if self.env.task_state.get("start_region") == "far_reachable"
            and not getattr(self, "_support_recenter", False)
            else 0.0
        )
        tilts = sorted(set([preferred, *np.radians(PUSH_TILT_CANDIDATES_DEG)]))
        mesh = variant_spec(self.env.task_state["variant"])["kind"] == "mesh"
        for heading in (*headings, *fallback_headings):
            self._heading = heading
            same_face = previous_heading is None or heading @ previous_heading > np.cos(np.radians(SAME_FACE_ANGLE_DEG))
            minimum = self._minimum_tilt if same_face else 0.0
            best = None
            for tilt in tilts:
                if tilt + GEOMETRY_EPS < minimum or tilt + GEOMETRY_EPS < preferred:
                    continue
                self._tilt_rad, self._pull_pose = float(tilt), bool(tilt)
                direction = self._aim()
                height = self._height()
                rear = self._rear(direction, height, APPROACH_STANDOFF_M)
                hover = self._world([*rear, max(APPROACH_MIN_HEIGHT_M, height + APPROACH_HEIGHT_OFFSET_M)])
                touch = self._world([*rear, height])
                end = touch + self._table()[1] @ np.r_[direction * PLANNED_STROKE_LENGTH_M, 0]
                poses = [(point, self.orientation) for point in (hover, touch, end)]
                margin, travel, alignment, _ = arm.track(poses)
                if margin < IK_MARGIN_MIN_RAD:
                    continue
                cost = (
                    float(JOINT_TRAVEL_WEIGHTS @ travel)
                    + WRIST_ALIGN_WEIGHT * max(0.0, alignment - WRIST_ALIGN_SOFT)
                    + MARGIN_WEIGHT * max(0.0, MARGIN_SOFT_RAD - margin)
                )
                if best is None or cost < best[0]:
                    best = (cost, float(tilt), height, margin, alignment)
                if mesh:
                    break
            if best is not None:
                cost, tilt, height, margin, alignment = best
                self._tilt_rad, self._pull_pose = tilt, bool(tilt)
                self._aim()
                self.trace.append(
                    dict(
                        attempt=self._attempt,
                        reason="planned_contact",
                        tilt_rad=tilt,
                        heading=heading.tolist(),
                        joint_margin_rad=margin,
                        wrist_alignment=alignment,
                        joint_path_cost=cost,
                    )
                )
                return height
        self._heading = previous_heading
        self.trace.append(dict(attempt=self._attempt, reason="no_reachable_contact", heading=primary.tolist()))
        return None

    def _stable_support_face(self, *, prefer_nearby=True):
        """Prefer a broad nearby stable face instead of inverting an already resting mesh."""
        if prefer_nearby and hasattr(self, "_support_face"):
            return self._support_face
        vertices = variant_spec(self.env.task_state["variant"])["vertices"]
        hull = ConvexHull(vertices)
        triangles = vertices[hull.simplices]
        normals, distances = hull.equations[:, :3], hull.equations[:, 3]
        com = self.env.sim.model._model.body_ipos[self.env.object_body_id]
        projection = com - (normals @ com + distances)[:, None] * normals
        a, b, p = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], projection - triangles[:, 0]
        dot = lambda x, y: np.sum(x * y, axis=1)
        aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
        u = (bb * dot(p, a) - ab * dot(p, b)) / (aa * bb - ab * ab)
        v = (aa * dot(p, b) - ab * dot(p, a)) / (aa * bb - ab * ab)
        stable = np.flatnonzero(
            (u >= -BARYCENTRIC_TOLERANCE) & (v >= -BARYCENTRIC_TOLERANCE) & (u + v <= 1 + BARYCENTRIC_TOLERANCE)
        )
        areas = np.linalg.norm(np.cross(a, b), axis=1) / 2
        # Area alone selects the opposite pole of a round mesh and causes a near inversion.
        score = areas[stable].copy()
        if prefer_nearby:
            alignment = np.clip(-normals[stable] @ self._support_normal(), -1.0, 1.0)
            score *= ((1.0 + alignment) / 2.0) ** SUPPORT_ALIGNMENT_EXPONENT
        for normal, tolerance in getattr(self, "_rejected_support_faces", []):
            score[-normals[stable] @ normal >= np.cos(tolerance)] = 0.0
        index = stable[np.argmax(score)]
        triangle, point = triangles[index], projection[index]
        margins = [
            np.linalg.norm(np.cross(triangle[(i + 1) % 3] - triangle[i], point - triangle[i]))
            / np.linalg.norm(triangle[(i + 1) % 3] - triangle[i])
            for i in range(3)
        ]
        height = -(normals[index] @ com + distances[index])
        tolerance = float(
            np.clip(
                SUPPORT_TILT_MARGIN_FRACTION * np.arctan2(min(margins), height),
                np.radians(SUPPORT_MIN_TILT_TOLERANCE_DEG),
                np.radians(SUPPORT_MAX_TILT_TOLERANCE_DEG),
            )
        )
        self._support_face = -normals[index], float(areas[index]), tolerance
        return self._support_face

    def _mesh_surface_height(self, xy, position, relative):
        origin = relative.T @ np.r_[xy - position[:2], -position[2]]
        ray = relative.T @ [0, 0, 1]
        planes = variant_spec(self.env.task_state["variant"])["planes"]
        along = planes[:, :3] @ ray
        distance = -(planes[:, :3] @ origin + planes[:, 3])
        upper = np.min(distance[along > NUMERICAL_EPS] / along[along > NUMERICAL_EPS])
        lower = np.max(distance[along < -NUMERICAL_EPS] / along[along < -NUMERICAL_EPS])
        return float(upper) if upper >= lower else None

    def _rim_reseat(self):
        """Roll using tangential top contact; a radial rim normal mostly translates the body."""
        target_normal, face_area, tolerance = self._stable_support_face()
        table = self._table()[1]

        def heading():
            relative = table.T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
            axis = relative @ np.cross(target_normal, self._support_normal())
            direction = np.cross(axis, [0, 0, 1])[:2]
            return (
                direction / np.linalg.norm(direction)
                if np.linalg.norm(direction) > DIRECTION_EPS
                else self._stroke_heading()
            )

        def aim(direction):
            self._heading, self._tilt_rad, self._pull_pose = direction, 0.0, False
            closing = np.cross(table[:, 2], table @ np.r_[direction, 0])
            if closing @ self.home_closing < 0:
                closing = -closing
            down = -table[:, 2]
            self.orientation = np.column_stack((closing, np.cross(down, closing), down))

        def contact_point(direction, offset, xy=None):
            center, position = self._center_of_mass(), self._object()
            relative = table.T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
            if xy is None:
                xy = center[:2] + direction * offset
            else:
                points = variant_spec(self.env.task_state["variant"])["vertices"] @ relative.T + position
                footprint = ConvexHull(points[:, :2]).equations
                delta = np.asarray(xy) - center[:2]
                rates = footprint[:, :2] @ delta
                room = -(footprint[:, :2] @ center[:2] + footprint[:, 2]) - RESEAT_FOOTPRINT_MARGIN_M
                positive = rates > NUMERICAL_EPS
                fraction = min(1.0, float(np.min(room[positive] / rates[positive]))) if np.any(positive) else 1.0
                xy = center[:2] + np.clip(fraction, 0.0, 1.0) * delta
            surface = self._mesh_surface_height(xy, position, relative)
            if surface is None:
                surface = position[2] + object_extents(self.env.task_state["variant"], relative)[2]
            angle = np.arccos(np.clip(self._support_normal() @ target_normal, -1, 1))
            depth = RESEAT_PRESS_DEPTH_M * np.clip(
                angle / np.radians(RESEAT_PRESS_ANGLE_DEG), RESEAT_MIN_PRESS_FRACTION, 1.0
            )
            return self._world([*xy, max(RESEAT_MIN_SITE_HEIGHT_M, surface + RESEAT_SITE_CLEARANCE_M - depth)])

        direction = heading()
        aim(direction)
        start_center, normal = self._center_of_mass(), self._support_normal()
        # A rearward downward load opposes the intended top-contact roll.
        # Start over the COM, then apply the tangential feedback without that tipping arm.
        initial_offset = 0.0
        press = contact_point(direction, initial_offset)
        local = table.T @ (press - self._table()[0])
        hover = self._world([*local[:2], RESEAT_HOVER_HEIGHT_M])
        end = press + table @ np.r_[direction * PLANNED_STROKE_LENGTH_M, 0]
        end_local = table.T @ (end - self._table()[0])
        end_hover = self._world([*end_local[:2], RESEAT_HOVER_HEIGHT_M])
        arm = _ArmKinematics(self.env)
        margin, _, _, _ = arm.track([(point, self.orientation) for point in (hover, press, end, end_hover)])
        if margin < IK_MARGIN_MIN_RAD:
            self.trace.append(dict(attempt=self._attempt, reason="no_reachable_rim_contact"))
            return False
        self.phase = "reseat_approach"
        self.trace.append(
            dict(
                attempt=self._attempt,
                reason="planned_top_sweep",
                heading=direction.tolist(),
                support_face_normal=target_normal.tolist(),
                support_face_area_m2=face_area,
                target_tolerance_degrees=float(np.degrees(tolerance)),
            )
        )
        if not (yield from self._transit(hover, timeout=APPROACH_TIMEOUT_STEPS)):
            return False
        touched, rolling_steps = False, 0
        best_angle, stalled, no_contact = np.inf, 0, 0
        braking_target = None
        self.phase = "reseat_press"
        for _ in range(RESEAT_CONTACT_STEPS):
            if self._contact():
                touched = True
                break
            yield self._command(
                contact_point(direction, initial_offset),
                limit=RESEAT_COMMAND_LIMIT_M,
                rotation_limit=RESEAT_ROTATION_LIMIT,
            )
        # A short drag followed by a lift lets gravity return the body to its old face.
        # Keep the top contact through the complete roll and steer from the live body normal.
        for step in range(RESEAT_TIMEOUT_STEPS):
            angle = np.arccos(np.clip(self._support_normal() @ target_normal, -1, 1))
            spin = self._conditions()["spin_rad_s"]
            if angle + spin * OSC_LAG_S <= tolerance:
                break
            if angle < best_angle - min(np.radians(1), tolerance / 2):
                best_angle, stalled = angle, 0
            elif angle > tolerance:
                stalled += 1
            else:
                stalled = 0
            if stalled >= RESEAT_STALL_STEPS:
                self.trace.append(dict(attempt=self._attempt, reason="rolling_pose_stall", step=step))
                break
            direction = heading()
            self._heading = direction
            contact = self._contact()
            touched = touched or contact
            no_contact = 0 if contact else no_contact + 1
            if no_contact >= RESEAT_NO_CONTACT_STEPS:
                self.trace.append(dict(attempt=self._attempt, reason="rolling_contact_lost", step=step))
                break
            # Follow the actual fingertip in both axes; a changing COM-axis projection adds a lateral shove.
            local_eef = table.T @ (self._eef() - self._table()[0])
            lead = RESEAT_SPEED_MPS * OSC_LAG_S * np.clip(angle / np.radians(RESEAT_BRAKE_ANGLE_DEG), 0.0, 1.0)
            press = contact_point(direction, 0.0, xy=local_eef[:2] + direction * lead)
            if angle <= tolerance:
                # Keep pressure while braking instead of releasing a still-spinning narrow support face.
                if braking_target is None:
                    braking_target = contact_point(direction, 0.0, xy=local_eef[:2])
                press = braking_target
            else:
                braking_target = None
            target_local = table.T @ (press - self._table()[0])
            target_hover = self._world([*target_local[:2], RESEAT_HOVER_HEIGHT_M])
            margin, _, _, _ = _ArmKinematics(self.env).track(
                [(point, self.orientation) for point in (press, target_hover)]
            )
            if margin < IK_MARGIN_MIN_RAD:
                self.trace.append(dict(attempt=self._attempt, reason="sweep_tracking_unreachable", step=step))
                break
            relative = table.T @ self.env.sim.data._data.xmat[self.env.object_body_id].reshape(3, 3)
            extent = object_extents(self.env.task_state["variant"], relative)
            if (
                min(self.env.arena.table_half_size[:2] - np.abs(self._object()[:2]) - extent[:2])
                < RESEAT_TABLE_MARGIN_M
            ):
                self.trace.append(dict(attempt=self._attempt, reason="rolling_table_edge", step=step))
                break
            rolling_steps = step + 1
            yield self._command(
                press,
                limit=np.array([RESEAT_COMMAND_LIMIT_M, RESEAT_COMMAND_LIMIT_M, RESEAT_VERTICAL_COMMAND_LIMIT_M]),
                rotation_limit=RESEAT_ROTATION_LIMIT,
            )
        self.trace.append(
            dict(
                attempt=self._attempt,
                reason="top_sweep_outcome",
                contact=touched,
                sweeps=1,
                rolling_steps=rolling_steps,
                tilt_change_degrees=float(np.degrees(np.arccos(np.clip(normal @ self._support_normal(), -1, 1)))),
                displacement_m=float(np.linalg.norm(self._center_of_mass()[:2] - start_center[:2])),
                release_spin_rad_s=float(self._conditions()["spin_rad_s"]),
                support_face_error_degrees=float(
                    np.degrees(np.arccos(np.clip(self._support_normal() @ target_normal, -1, 1)))
                ),
            )
        )
        self._support_recenter = touched
        self.phase = "withdraw"
        local = table.T @ (self._eef() - self._table()[0])
        yield from self._transit(self._world([*local[:2], RESEAT_HOVER_HEIGHT_M]), timeout=RESEAT_RETREAT_TIMEOUT_STEPS)
        return True

    def _transit(
        self, target, *, timeout, tolerance=TRANSIT_TOLERANCE_M, speed=TRANSIT_SPEED_MPS, limit=TRANSIT_COMMAND_LIMIT_M
    ):
        """Bound each path stage by measured progress; return control for replanning on a stall."""
        best, stalled = np.inf, 0
        for _ in range(timeout):
            delta = target - self._eef()
            distance = np.linalg.norm(delta)
            angle = np.linalg.norm(
                orientation_error(self.orientation, self.env.sim.data.site_xmat[self.site].reshape(3, 3))
            )
            if distance < tolerance and angle < TRANSIT_ROTATION_TOLERANCE_RAD:
                return True
            if distance < best - TRANSIT_MIN_PROGRESS_M:
                best, stalled = distance, 0
            else:
                stalled += 1
            if stalled >= TRANSIT_STALL_STEPS:
                return False
            lead = min(distance, speed * OSC_LAG_S)
            yield self._command(
                self._eef() + delta * lead / max(distance, NORM_EPS),
                limit=limit,
                rotation_limit=TRANSIT_ROTATION_LIMIT,
            )
        return False

    def _release(self):
        self.phase = "withdraw"
        top, rotation = self._table()
        local = rotation.T @ (self._eef() - top)
        position = self._object()
        if self.env.task_state["variant"] == "tomato_soup_can":
            # Vertical clearance holds throughout a horizontal table orbit, including after parking.
            target = self._world([*local[:2], position[2] + RELEASE_DISTANCE_M + RELEASE_HEIGHT_MARGIN_M])
            for _ in range(RELEASE_TIMEOUT_STEPS):
                clearance = (self._eef() - self._world(self._object())) @ rotation[:, 2]
                if self._conditions()["released"] and clearance > RELEASE_CLEAR_DISTANCE_M:
                    self.motion.grip = CLOSE
                    return True
                yield self._command(target, limit=RELEASE_COMMAND_LIMIT_M, rotation_limit=RELEASE_ROTATION_LIMIT)
            return False
        if (
            self._conditions().get("released", False)
            and np.linalg.norm(self._eef() - self._world(position)) > RELEASE_CLEAR_DISTANCE_M
        ):
            return True
        if variant_spec(self.env.task_state["variant"])["kind"] == "mesh" and self._heading is not None:
            # Clear the curved face upwards as well as backwards to avoid catching it again at finger height.
            back = self._world([*(local[:2] - self._heading * RELEASE_BACKOFF_M), local[2] + RELEASE_BACKOFF_M])
            for _ in range(RELEASE_BACKOFF_STEPS):
                if np.linalg.norm(back - self._eef()) < RELEASE_BACKOFF_TOLERANCE_M:
                    break
                yield self._command(back, limit=RELEASE_BACKOFF_COMMAND_LIMIT_M, rotation_limit=RELEASE_ROTATION_LIMIT)
            local = rotation.T @ (self._eef() - top)
        target = self._world(
            [*local[:2], max(local[2] + RELEASE_MIN_LIFT_M, position[2] + RELEASE_DISTANCE_M + RELEASE_HEIGHT_MARGIN_M)]
        )
        for _ in range(RELEASE_TIMEOUT_STEPS):
            if (
                self._conditions().get("released", False)
                and np.linalg.norm(self._eef() - self._world(position)) > RELEASE_CLEAR_DISTANCE_M
            ):
                return True
            delta = target - self._eef()
            yield self._command(
                self._eef() + delta * min(1, RELEASE_SPEED_MPS * OSC_LAG_S / max(np.linalg.norm(delta), NORM_EPS)),
                limit=RELEASE_COMMAND_LIMIT_M,
                rotation_limit=RELEASE_ROTATION_LIMIT,
            )
        self.trace.append(dict(attempt=self._attempt, reason="release_stall"))
        return False

    def _wait_for_hold(self):
        """Wait for continuous support, then physically re-seat a persistently rocking pose."""
        self.phase = "verify"
        target = self._eef()
        outside, maximum_hold = 0, 0.0
        zone_hold = self.env.success_criteria.get("hold_rule") == IN_ZONE_HOLD_RULE
        for step in range(round(HOLD_VERIFY_TIMEOUT_S * self.env.control_freq)):
            conditions = self._conditions()
            maximum_hold = max(maximum_hold, conditions.get("hold_elapsed_s", 0.0))
            if not conditions.get("inside_safe_zone", False):
                outside += 1
                if outside >= COVERAGE_RETRY_STEPS and (zone_hold or conditions.get("slow", False)):
                    self._coverage_headroom = min(
                        MAX_COVERAGE_HEADROOM, self._coverage_headroom + COVERAGE_HEADROOM_STEP
                    )
                    return False
            else:
                outside = 0
            if (
                step >= round(HOLD_EARLY_RETRY_S * self.env.control_freq)
                and (zone_hold or conditions.get("slow", False))
                and maximum_hold < MIN_HOLD_PROGRESS_S
            ):
                break
            yield self._command(target, rotation_limit=HOLD_ROTATION_LIMIT)
        if not self._conditions().get("inside_safe_zone", False):
            self._coverage_headroom = min(MAX_COVERAGE_HEADROOM, self._coverage_headroom + COVERAGE_HEADROOM_STEP)
            self.trace.append(dict(attempt=self._attempt, reason="left_safe_zone_during_hold"))
            return False
        fraction = self._conditions().get("safe_projection_fraction")
        if fraction is not None:
            threshold = self.env.success_criteria["safe_projection_min_fraction"]
            self._coverage_headroom = max(
                self._coverage_headroom, min(MAX_SAFE_COVERAGE, fraction + RELEASE_COVERAGE_HEADROOM) - threshold
            )
        self.trace.append(dict(attempt=self._attempt, reason="continuous_hold_incomplete", maximum_hold_s=maximum_hold))
        if variant_spec(self.env.task_state["variant"])["kind"] == "mesh":
            self._support_retries = getattr(self, "_support_retries", 0) + 1
            if hasattr(self, "_support_face"):
                normal, _, tolerance = self._support_face
                rejected = getattr(self, "_rejected_support_faces", [])
                self._rejected_support_faces = rejected + [(normal.copy(), tolerance)]
                del self._support_face
        return True

    def _descend(self, direction, height, *, standoff=CONTACT_STANDOFF_M, speed_mps=None):
        speed = CONTACT_SPEED_MPS if speed_mps is None else speed_mps
        for _ in range(CONTACT_TIMEOUT_STEPS):
            target = self._world([*self._rear(direction, height, standoff), height])
            delta = target - self._eef()
            if self._contact() or np.linalg.norm(delta) < CONTACT_TOLERANCE_M:
                return True
            yield self._command(
                self._eef() + delta * min(1, speed * OSC_LAG_S / max(np.linalg.norm(delta), NORM_EPS)),
                limit=CONTACT_COMMAND_LIMIT_M,
                rotation_limit=CONTACT_ROTATION_LIMIT,
            )
        return False

    def _push(self, direction, height, start, corrective):
        """Push from the confirmed face and return the final stroke direction."""
        mesh = variant_spec(self.env.task_state["variant"])["kind"] == "mesh"
        stroke_direction = direction.copy()
        previous = start
        corrective_distance = float(
            np.clip(
                CORRECTION_DRIFT_GAIN * getattr(self, "_withdrawal_drift", 0.0),
                CORRECTION_MIN_DISTANCE_M,
                CORRECTION_MAX_DISTANCE_M,
            )
        )
        variant = self.env.task_state["variant"]
        stroke_axis = self._cylinder_axis() if variant == "tomato_soup_can" else None
        steer_mesh = mesh and not corrective
        no_motion, no_contact = 0, 0
        for _ in range(PUSH_TIMEOUT_STEPS):
            center = self._center_of_mass()
            error = safe_center_xy_m(self.env.task_state) - center[:2]
            # A re-seat must change the support pose even when coverage is already sufficient.
            corrective_motion_done = not corrective or np.linalg.norm(center[:2] - start[:2]) >= corrective_distance
            if self._push_complete(error, PUSH_GOAL_TOLERANCE_M) and corrective_motion_done:
                break
            if np.dot(error, direction) < PUSH_ALONG_TOLERANCE_M and corrective_motion_done:
                break
            # A rolling body can change yaw; end the stroke before the face normal changes too far.
            if stroke_axis is not None:
                live_axis = self._cylinder_axis()
                if live_axis is None or abs(live_axis @ stroke_axis) < np.cos(np.radians(PUSH_HEADING_CHANGE_DEG)):
                    break
            elif corrective_motion_done and self._stroke_heading() @ stroke_direction < np.cos(
                np.radians(PUSH_HEADING_CHANGE_DEG)
            ):
                break
            contact = self._contact()
            # Intermittent pushes can separate before the control-step contact sample.
            progress = float((center[:2] - previous[:2]) @ direction)
            no_contact = 0 if contact or progress >= PUSH_MIN_PROGRESS_M else no_contact + 1
            moved = np.linalg.norm(center[:2] - previous[:2])
            no_motion = no_motion + 1 if moved < PUSH_MIN_PROGRESS_M else 0
            if no_contact >= PUSH_NO_CONTACT_STEPS or no_motion >= PUSH_STALL_STEPS:
                self.trace.append(
                    dict(
                        attempt=self._attempt,
                        reason="ineffective_stroke",
                        contact=contact,
                        displacement_m=float(np.linalg.norm(center - start)),
                    )
                )
                if np.linalg.norm(center - start) < MIN_STROKE_PROGRESS_M:
                    self._minimum_tilt = self._tilt_rad + np.radians(TILT_RETRY_STEP_DEG)
                break
            if steer_mesh:
                previous_orientation, previous_heading = self.orientation.copy(), self._heading.copy()
                self._heading = self._stroke_heading()
                direction = self._aim_in_contact()
            speed = max(0, float(np.dot((center[:2] - previous[:2]) * self.env.control_freq, direction)))
            lead = self._lead(error, speed)
            previous = center.copy()
            target = self._world([*self._rear(direction, height, -lead), height])
            if steer_mesh and np.linalg.norm(self.orientation - previous_orientation) > GEOMETRY_EPS:
                margin, _, _, _ = _ArmKinematics(self.env).track([(target, self.orientation)])
                if margin < IK_MARGIN_MIN_RAD:
                    self.orientation, self._heading = previous_orientation, previous_heading
                    self.trace.append(dict(attempt=self._attempt, reason="contact_turn_unreachable"))
                    break
            yield self._command(
                target,
                limit=MESH_PUSH_COMMAND_LIMIT_M if mesh else DEFAULT_PUSH_COMMAND_LIMIT_M,
                rotation_limit=MESH_PUSH_ROTATION_LIMIT if mesh else DEFAULT_PUSH_ROTATION_LIMIT,
            )
        return direction

    def _run(self):
        self._attempt = 0
        mesh = variant_spec(self.env.task_state["variant"])["kind"] == "mesh"
        reseat = False
        while True:
            if self._conditions().get("inside_safe_zone", False) and not reseat:
                yield from self._release()
                reseat = yield from self._wait_for_hold()
                if not reseat:
                    continue
            if mesh and reseat:
                self._attempt += 1
                yield from self._rim_reseat()
                reseat = False
                if self._conditions().get("inside_safe_zone", False):
                    reseat = yield from self._wait_for_hold()
                continue
            corrective = reseat
            reseat = False
            self._attempt += 1
            self.phase = "plan"
            height = self._plan()
            if height is None:
                self.abort("no_reachable_contact")
                return
            direction = self._heading.copy()
            self.phase = "approach"
            rear = self._rear(direction, height, APPROACH_STANDOFF_M)
            hover = self._world([*rear, max(APPROACH_MIN_HEIGHT_M, height + APPROACH_HEIGHT_OFFSET_M)])
            if not (yield from self._transit(hover, timeout=APPROACH_TIMEOUT_STEPS)):
                self._minimum_tilt = self._tilt_rad + np.radians(TILT_RETRY_STEP_DEG)
                continue
            self.phase = "descend"
            if not (yield from self._descend(direction, height)):
                self.trace.append(dict(attempt=self._attempt, reason="descent_stall"))
                yield from self._release()
                self._minimum_tilt = self._tilt_rad + np.radians(TILT_RETRY_STEP_DEG)
                continue
            self.phase = "push"
            start = self._center_of_mass()
            direction = yield from self._push(direction, height, start, corrective)
            before_release = self._center_of_mass().copy()
            yield from self._release()
            self._withdrawal_drift = max(0.0, float((before_release[:2] - self._center_of_mass()[:2]) @ direction))
            if mesh:
                self._withdrawal_shift = self._center_of_mass()[:2] - before_release[:2]
            if np.linalg.norm(self._center_of_mass() - start) >= MIN_STROKE_PROGRESS_M:
                self._minimum_tilt = 0.0
            if self._conditions().get("inside_safe_zone", False):
                reseat = yield from self._wait_for_hold()
