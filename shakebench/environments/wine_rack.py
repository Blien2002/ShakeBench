"""Two-slot bottle placement using the shared ShakeBench scene and lifecycle.

The XML assembly replaces the historical standalone C945 binary runtime.
Task states and the released, supported, aligned 0.25-second success rule remain
explicit; the common Panda controller, reset, stepping and IMU belong to the base.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from copy import deepcopy

import mujoco
import numpy as np

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.registry import (
    TaskDefinition,
    register_state_loader,
    register_task,
    validate_common_state_fields,
)
from shakebench.models.objects.shakebench_objects import add_wine_rack_scene, make_wine_rack_bottle, wine_rack_config
from shakebench.utils.evaluation.metrics import collision_support_points_in_frame
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE, CollisionSupport, analytic_departure_reason
from shakebench.utils.simulation.sampling import ContactCalibration, contact_force

CONFIG = wine_rack_config()
TASK_TYPE = "wine_rack"
TASK_VERSION = 11
STATE_SCHEMA = "shakebench.wine_c945.states"
COMMON_VERSION = CONFIG["version"]
LOCATIONS = ("left", "right")
BOTTLE_VARIANTS = ("wine_3",)
SCHEMA_VERSION = 1
DEFAULT_BOTTLE_VARIANT = "wine_3"
DEFAULT_LOCATION = "left"
QUATERNION_NORM_ATOL = 1e-8
DEFAULT_HORIZON = 900
RACK_SLIDING_MU = 0.30
CRADLE_SLIDING_MU = CONFIG["physics"]["rack"]["cradle_sliding_mu"]
RESET_SETTLE_DURATION_S = 0.5
HOLD_DURATION_S = 0.25
SCORING_REVISION = "rail_supported_overhang"
CONTAINMENT_TOLERANCE_M = 0.001
RELEASE_CONTACT_DISTANCE_M = 0.001
SLOT_LOW_M = (-0.15, -0.046, 0.020)
SLOT_HIGH_M = (0.15, 0.046, 0.125)
ALIGNMENT_MAX_DEG = 15
SUPPORT_FORCE_MIN_N = 0.05
DEPARTURE_TOLERANCE_M = 0.0001
INITIAL_POSES = ("upright", "lying", "leaning")
SAMPLING_PROFILE = "wine_rack_resting_v1"
RACK_XY_LOW_M = (0.15, -0.05)
RACK_XY_HIGH_M = (0.16, 0.05)
UPRIGHT_XY_LOW_M = (-0.065, -0.04)
UPRIGHT_XY_HIGH_M = (-0.03, 0.04)
LYING_XY_LOW_M = (-0.25, -0.24)
LYING_XY_HIGH_M = (0.25, 0.24)
LEANING_RACK_OFFSET_LOW_M = (-0.18, -0.09)
LEANING_RACK_OFFSET_HIGH_M = (-0.11, 0.09)
INITIAL_EDGE_MARGIN_M = 0.005
INITIAL_LINEAR_SPEED_M_S = 0.002
INITIAL_ANGULAR_SPEED_RAD_S = 0.02
INITIAL_POSITION_DRIFT_M = 0.0005
INITIAL_ROTATION_DRIFT_RAD = np.deg2rad(0.5)
INITIAL_QUIET_S = 0.3
INITIAL_MAX_SETTLE_S = 3.0


def state_variants(*, purpose="wm"):
    """Balance rest poses and target slots for the glass bottle."""
    if purpose not in ("wm", "il"):
        raise ValueError("WineRack purpose must be wm or il")
    poses = ("upright",) if purpose == "wm" else INITIAL_POSES
    return {
        bottle: {
            "strata": [
                dict(bottle_variant=bottle, purpose=purpose, initial_pose=pose, location=slot)
                for pose in poses
                for slot in LOCATIONS
            ]
        }
        for bottle in BOTTLE_VARIANTS
    }


def default_state(variant=DEFAULT_BOTTLE_VARIANT, *, location=DEFAULT_LOCATION):
    """Return a complete deterministic v11 start for a bottle and target slot."""
    if variant not in BOTTLE_VARIANTS:
        raise ValueError(f"unsupported wine_rack bottle variant {variant!r}")
    if location not in LOCATIONS:
        raise ValueError(f"unsupported wine_rack slot {location!r}")
    return {
        "state_id": f"WINE_MINUS10_{variant}_UPRIGHT_INTERFACE",
        "task": {"task_type": TASK_TYPE, "version": TASK_VERSION},
        "bottle_variant": variant,
        "location": location,
        "object_xy_m": [-0.05460360202273847, 0.0004712421108384948],
        "object_z_table_m": 0.12900000356146513,
        "object_quat_wxyz": [0.4291229835690669, 0.0, 0.0, -0.9032460711084119],
        "rack_xy_m": [0.15948808407511067, -0.005914522020974963],
        "rack_yaw_rad": -0.02244002766857027,
        "excitation_seed": 771401,
        "imu_seed": 771402,
        "t0_s": 0.0,
        "origin": "accepted_A01_same_common_translation",
        "common_version": COMMON_VERSION,
    }


def validate_state(state):
    """Validate and copy the explicit v11 poses, goal and random-stream fields."""
    validate_common_state_fields(state)
    if not isinstance(state, Mapping):
        raise ValueError("wine_rack state must be a mapping")
    if not {"object_xy_m", "object_quat_wxyz", "rack_xy_m"} <= set(state):
        raise ValueError("wine_rack state must include explicit bottle and rack poses")
    result = deepcopy(dict(state))
    task = result.get("task")
    if (
        not isinstance(task, Mapping)
        or type(task.get("version")) is not int
        or task != {"task_type": TASK_TYPE, "version": TASK_VERSION}
    ):
        raise ValueError("wine_rack state must declare task version 11")
    variant = result.get("bottle_variant", result.get("variant"))
    if variant not in BOTTLE_VARIANTS:
        raise ValueError(f"unsupported wine_rack bottle variant {variant!r}")
    if result.get("location") not in LOCATIONS:
        raise ValueError("wine_rack location must be left or right")
    for key, size in (("object_xy_m", 2), ("object_quat_wxyz", 4), ("rack_xy_m", 2)):
        try:
            array = np.asarray(result[key], dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a finite {size}-vector") from None
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"{key} must be a finite {size}-vector")
        result[key] = array.tolist()
    if not np.isclose(np.linalg.norm(result["object_quat_wxyz"]), 1.0, atol=QUATERNION_NORM_ATOL):
        raise ValueError("object_quat_wxyz must be a normalized wxyz quaternion")
    for key in ("object_z_table_m", "rack_yaw_rad"):
        value = result.get(key, None if key == "object_z_table_m" else 0.0)
        if isinstance(value, bool):
            raise ValueError(f"{key} must be finite")
        try:
            result[key] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be finite") from None
        if not np.isfinite(result[key]):
            raise ValueError(f"{key} must be finite")
    result["bottle_variant"] = variant
    result["common_version"] = COMMON_VERSION
    result.setdefault("origin", "explicit_requested_reset")
    result["t0_s"] = float(state["t0_s"])
    if "purpose" in state or "initial_pose" in state:
        if state.get("purpose") not in ("wm", "il") or state.get("initial_pose") not in INITIAL_POSES:
            raise ValueError("WineRack requires an explicit wm/il purpose and initial_pose")
        if state["purpose"] == "wm" and state["initial_pose"] != "upright":
            raise ValueError("WineRack WM starts must be upright")
    if "rack_z_table_m" in state or "rack_quat_wxyz" in state:
        quat = np.asarray(state.get("rack_quat_wxyz"), dtype=float)
        z = state.get("rack_z_table_m")
        if (
            quat.shape != (4,)
            or not np.isfinite(quat).all()
            or not np.isclose(np.linalg.norm(quat), 1.0, atol=QUATERNION_NORM_ATOL, rtol=0)
            or isinstance(z, bool)
            or not isinstance(z, (int, float))
            or not np.isfinite(z)
        ):
            raise ValueError("settled rack requires a finite height and unit quaternion")
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        if not np.isclose(np.arctan2(rotation[3], rotation[0]), result["rack_yaw_rad"], atol=1e-8):
            raise ValueError("rack quaternion and yaw disagree")
        result.update(rack_z_table_m=float(z), rack_quat_wxyz=quat.tolist())
    return result


def sample_state(
    rng,
    *,
    state_id=None,
    split="train",
    bottle_variant="wine_3",
    purpose="wm",
    initial_pose="upright",
    location=None,
    _env=None,
    stats=None,
):
    """Propose poses, settle without excitation, and retain genuinely resting starts.

    Acceptance never depends on a future vibration outcome or an Oracle rollout.
    A caller generating a batch can reuse one quiet environment per bottle type.
    """
    if split not in ("train", "eval"):
        raise ValueError("split must be train or eval")
    state = default_state(bottle_variant, location=DEFAULT_LOCATION if location is None else location)
    state.update(purpose=purpose, initial_pose=initial_pose, split=split)
    validate_state(state)
    if _env is None:
        env = WineRack(task_state=default_state(bottle_variant))
        try:
            return sample_state(
                rng,
                state_id=state_id,
                split=split,
                bottle_variant=bottle_variant,
                purpose=purpose,
                initial_pose=initial_pose,
                location=location,
                _env=env,
                stats=stats,
            )
        finally:
            env.close()
    env = _env
    if env.variant != bottle_variant or env.deck_driver.trajectory.level_scale != 0:
        raise ValueError("WineRack sampling requires a matching bottle and gamma=0 environment")
    state["location"] = str(rng.choice(LOCATIONS)) if location is None else location
    model, data = env.m, mujoco.MjData(env.m)
    arm_q, arm_v = np.r_[env.arm_q, env.finger_q], np.r_[env.arm_v, env.finger_v]
    arm_pose = env.d.qpos[arm_q].copy()
    for _ in range(300):
        if stats is not None:
            stats["proposals"] = stats.get("proposals", 0) + 1
        state["rack_xy_m"] = rng.uniform(RACK_XY_LOW_M, RACK_XY_HIGH_M).tolist()
        state["rack_yaw_rad"] = float(rng.uniform(-np.pi / 36, np.pi / 36))
        state.pop("rack_z_table_m", None)
        state.pop("rack_quat_wxyz", None)
        yaw, spin = rng.uniform(-np.pi, np.pi, 2)
        tilt = 0.0 if initial_pose == "upright" else np.pi / 2
        if initial_pose == "upright":
            xy = rng.uniform(UPRIGHT_XY_LOW_M, UPRIGHT_XY_HIGH_M)
        elif initial_pose == "lying":
            xy = rng.uniform(LYING_XY_LOW_M, LYING_XY_HIGH_M)
        else:
            # Place the foot outside the near rail and let the upper bottle settle onto it.
            yaw = state["rack_yaw_rad"] + rng.uniform(-0.45, 0.45)
            tilt = rng.uniform(np.pi / 4, 4 * np.pi / 9)
            a = state["rack_yaw_rad"]
            xy = np.asarray(state["rack_xy_m"]) + np.array(
                [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            ) @ rng.uniform(LEANING_RACK_OFFSET_LOW_M, LEANING_RACK_OFFSET_HIGH_M)
        qyaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        qtilt = np.array([np.cos(tilt / 2), 0, np.sin(tilt / 2), 0])
        qspin = np.array([np.cos(spin / 2), 0, 0, np.sin(spin / 2)])
        quat, intermediate, matrix = np.empty(4), np.empty(4), np.empty(9)
        mujoco.mju_mulQuat(intermediate, qyaw, qtilt)
        mujoco.mju_mulQuat(quat, intermediate, qspin)
        mujoco.mju_quat2Mat(matrix, quat)
        rotation = matrix.reshape(3, 3)
        lowest = (rotation @ env.shapes[0].support(-rotation[2]))[2]
        state.update(object_xy_m=xy.tolist(), object_z_table_m=float(-lowest + 0.0001), object_quat_wxyz=quat.tolist())
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.ctrl[:] = env.d.qpos, env.d.ctrl
        env._place_initial_state(state, data)
        mujoco.mj_forward(model, data)
        if not env._initial_geometry_valid(data):
            continue
        stable_since, reference = None, None
        interval = round(0.05 / model.opt.timestep)
        for step in range(round(INITIAL_MAX_SETTLE_S / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[arm_q], data.qvel[arm_v] = arm_pose, 0.0
            if (step + 1) % interval:
                continue
            mujoco.mj_forward(model, data)
            if not env._initial_geometry_valid(data):
                break
            if not env.initial_state_is_resting(data, initial_pose):
                stable_since, reference = None, None
                continue
            poses = env._initial_body_poses(data)
            if (
                reference is None
                or np.max(np.linalg.norm(poses[:, :3] - reference[:, :3], axis=1)) > INITIAL_POSITION_DRIFT_M
                or np.any(
                    np.abs(np.sum(poses[:, 3:] * reference[:, 3:], axis=1)) < np.cos(INITIAL_ROTATION_DRIFT_RAD / 2)
                )
            ):
                stable_since, reference = data.time, poses
            if data.time - stable_since >= INITIAL_QUIET_S:
                bottle, rack = poses
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, rack[3:])
                state.update(
                    state_id=(
                        state_id if state_id is not None else f"wine-rack-{bottle_variant}-{purpose}-{initial_pose}"
                    ),
                    object_xy_m=bottle[:2].tolist(),
                    object_z_table_m=float(bottle[2]),
                    object_quat_wxyz=bottle[3:].tolist(),
                    rack_xy_m=rack[:2].tolist(),
                    rack_z_table_m=float(rack[2]),
                    rack_quat_wxyz=rack[3:].tolist(),
                    rack_yaw_rad=float(np.arctan2(rotation[3], rotation[0])),
                    excitation_seed=int(rng.integers(2**32)),
                    imu_seed=int(rng.integers(2**32)),
                    origin=SAMPLING_PROFILE,
                )
                if stats is not None:
                    stats["accepted"] = stats.get("accepted", 0) + 1
                return validate_state(state)
    raise RuntimeError(f"could not sample a resting {bottle_variant}/{initial_pose} in 300 proposals")


def load_states(payload):
    """Load a nonempty, uniquely identified set of explicit v11 states."""
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported wine_rack state schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("wine_rack states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate wine_rack state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class WineRack(ShakeBenchEnv):
    """Place either bottle in its requested slot and release it for 0.25 seconds."""

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        pads = self.robots[0].gripper["right"].important_geoms
        fingers = {model.geom(n).id for n in pads["left_fingerpad"] + pads["right_fingerpad"]}
        objects = set(self.bottle_geom_ids)
        rack = {model.geom(n).id for n in self.rack_geom_names}
        table = model.geom("table_collision").id
        supports = {table} | rack
        return self._runtime_spec_for(
            self.bottle_body_id,
            objects,
            bodies=(self.rack_body_id,),
            geoms=tuple(supports),
            # MJWarp can generate more than 128 broad-phase pairs during release between the rails.
            contact_capacity=256,
            contact_rules=(
                # Rack/table contacts may be implicit; geom overrides cover those contacts.
                ContactCalibration(tuple(rack), (table,), support),
                ContactCalibration(tuple(objects), tuple(supports), support, True),
                ContactCalibration(tuple(objects), tuple(fingers), finger, True),
            ),
            geom_solref=((tuple(objects | supports), support),),
        )

    def __init__(
        self,
        robots="Panda",
        *,
        task_state,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        horizon=DEFAULT_HORIZON,
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        physics_profile="official",
        controller_configs=None,
        use_object_obs=True,
        **kwargs,
    ):
        self.task_state = validate_state(task_state)
        self.variant = self.task_state["bottle_variant"]
        self._candidate_since, self._conditions = None, {}
        self.fatal, self.unsafe_contact_observed = None, False
        self.peak_ncon = self.peak_nefc = 0
        super().__init__(
            robots=robots,
            task_state=self.task_state,
            physics_profile=physics_profile,
            geometry_profile=geometry_profile,
            vibration=vibration,
            imu_mode=imu_mode,
            imu_seed=imu_seed,
            horizon=horizon,
            controller_configs=controller_configs,
            use_object_obs=use_object_obs,
            **kwargs,
        )

    def _build_task_scene(self):
        self.rack_geom_names, self.slot_support_names = add_wine_rack_scene(self.arena)
        self.bottle = make_wine_rack_bottle(self.variant)
        return [self.bottle]

    def _configure_task_model(self):
        # The cradle lining resists sliding on either rail during vibration.
        pads = self.robots[0].gripper["right"].important_geoms
        fingers = pads["left_fingerpad"] + pads["right_fingerpad"]
        lined = {name for slot in self.slot_support_names.values() for rail in slot.values() for name in rail}
        for geom in self.bottle.contact_geoms:
            for partner in ["table_collision", *self.rack_geom_names, *fingers]:
                finger = partner in fingers
                mu = float(self.physics_profile.contact["sliding_mu"]["finger_object" if finger else "table_object"])
                attrs = self.physics_profile.pair_attributes(mu, finger_contact=finger)
                if partner in self.rack_geom_names:
                    friction = attrs["friction"].split()
                    friction[0] = friction[1] = str(CRADLE_SLIDING_MU if partner in lined else RACK_SLIDING_MU)
                    attrs["friction"] = " ".join(friction)
                ET.SubElement(self.model.contact, "pair", geom1=geom, geom2=partner, **attrs)

    def _setup_task_references(self):
        self.m, self.d = self.sim.model._model, self.sim.data._data
        self.bottle_body_id = self.sim.model.body_name2id(self.bottle.root_body)
        self.rack_body_id = self.sim.model.body_name2id("wine_rack")
        self.bottle_geom_ids = {self.sim.model.geom_name2id(n) for n in self.bottle.contact_geoms}
        self.robot_geom_ids = {
            i for i in range(self.m.ngeom) if (self.m.geom(i).name or "").startswith(("robot0_", "gripper0_"))
        }
        rack_geoms = [self.sim.model.geom_name2id(n) for n in self.rack_geom_names]
        table_geom = self.sim.model.geom_name2id("table_collision")
        self.roles = dict(
            bottle=self.bottle_body_id,
            rack=self.rack_body_id,
            bottle_geoms=sorted(self.bottle_geom_ids),
            rack_geoms=rack_geoms,
            robot_geoms=sorted(self.robot_geom_ids),
            table_geom=table_geom,
            table_body=int(self.m.geom_bodyid[table_geom]),
        )
        self.slot_support_ids = {
            slot: {rail: {self.sim.model.geom_name2id(n) for n in names} for rail, names in rails.items()}
            for slot, rails in self.slot_support_names.items()
        }
        self.sim.forward()
        self.bottle_points = collision_support_points_in_frame(
            self.sim, self.bottle.root_body, self.bottle.contact_geoms, self.bottle.root_body
        )
        self.shapes = [CollisionSupport(self.m, self.roles[k], self.roles[k + "_geoms"]) for k in ("bottle", "rack")]
        robot = self.robots[0]
        self.arm_q, self.arm_v = robot._ref_joint_pos_indexes, robot._ref_joint_vel_indexes
        self.finger_q = robot._ref_gripper_joint_pos_indexes["right"]
        self.finger_v = robot._ref_gripper_joint_vel_indexes["right"]

    def _reset_task_state(self):
        self.fatal, self.unsafe_contact_observed = None, False
        if not self.deterministic_reset:
            self._place_initial_state(self.task_state, self.d)
            self._settle()

    def _place_initial_state(self, state, data):
        yaw = state["rack_yaw_rad"]
        for joint, position, quat in (
            (
                "wine_rack_free",
                [*state["rack_xy_m"], state.get("rack_z_table_m", 0.0)],
                state.get("rack_quat_wxyz", [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
            ),
            (self.bottle.joints[0], [*state["object_xy_m"], state["object_z_table_m"]], state["object_quat_wxyz"]),
        ):
            joint_id = self.m.joint(joint).id
            q, v = self.m.jnt_qposadr[joint_id], self.m.jnt_dofadr[joint_id]
            data.qpos[q : q + 7] = np.r_[self.arena.table_top_abs + position, quat]
            data.qvel[v : v + 6] = 0.0

    def _initial_body_poses(self, data):
        top, table = self._table_frame(sample=data)
        poses = []
        for body in (self.bottle_body_id, self.rack_body_id):
            rotation = table.T @ data.xmat[body].reshape(3, 3)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            poses.append(np.r_[table.T @ (data.xpos[body] - top), quat])
        return np.asarray(poses)

    def _initial_geometry_valid(self, data):
        if not all(np.isfinite(getattr(data, name)).all() for name in ("qpos", "qvel", "qacc")):
            return False
        if np.any(data.warning.number):
            return False
        top, table = self._table_frame(sample=data)
        half = self.m.geom_size[self.roles["table_geom"], :2]
        for body, shape in zip((self.bottle_body_id, self.rack_body_id), self.shapes):
            position = table.T @ (data.xpos[body] - top)
            rotation = table.T @ data.xmat[body].reshape(3, 3)
            for axis in range(2):
                for sign in (-1, 1):
                    extent = sign * (position + rotation @ shape.support(sign * rotation[axis]))[axis]
                    if extent > half[axis] - INITIAL_EDGE_MARGIN_M:
                        return False
        subjects = self.bottle_geom_ids | set(self.roles["rack_geoms"])
        for contact in data.contact[: data.ncon]:
            pair = set(contact.geom)
            if pair & subjects and (contact.dist < -0.0015 or (pair & self.robot_geom_ids and contact.dist < 0.001)):
                return False
        return True

    def initial_state_is_resting(self, data, initial_pose):
        """Check live speed, contact support and rest class without clearing velocity."""
        if not self._initial_geometry_valid(data):
            return False
        for body in (self.bottle_body_id, self.rack_body_id):
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(self.m, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            if (
                np.linalg.norm(velocity[:3]) > INITIAL_ANGULAR_SPEED_RAD_S
                or np.linalg.norm(velocity[3:]) > INITIAL_LINEAR_SPEED_M_S
            ):
                return False
        table_force, rack_force = 0.0, 0.0
        force = np.empty(6)
        for index, contact in enumerate(data.contact[: data.ncon]):
            a, b = map(int, contact.geom)
            other = b if a in self.bottle_geom_ids else a if b in self.bottle_geom_ids else None
            if other is None:
                continue
            mujoco.mj_contactForce(self.m, data, index, force)
            if other == self.roles["table_geom"]:
                table_force += max(0.0, force[0])
            elif other in self.roles["rack_geoms"]:
                rack_force += max(0.0, force[0])
        _, table = self._table_frame(sample=data)
        up = (table.T @ data.xmat[self.bottle_body_id].reshape(3, 3))[2, 2]
        if table_force < SUPPORT_FORCE_MIN_N:
            return False
        if initial_pose == "upright":
            return bool(up >= np.cos(np.deg2rad(10)) and rack_force < SUPPORT_FORCE_MIN_N)
        if initial_pose == "lying":
            return bool(abs(up) <= np.sin(np.deg2rad(15)) and rack_force < SUPPORT_FORCE_MIN_N)
        return bool(initial_pose == "leaning" and up < np.cos(np.deg2rad(10)) and rack_force >= SUPPORT_FORCE_MIN_N)

    def _settle(self):
        """Settle task objects with robot joints fixed, before sensor reset."""
        qi, vi = np.r_[self.arm_q, self.finger_q], np.r_[self.arm_v, self.finger_v]
        pose = self.d.qpos[qi].copy()
        for _ in range(round(RESET_SETTLE_DURATION_S / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            self.d.qpos[qi], self.d.qvel[vi] = pose, 0.0
        if "initial_pose" in self.task_state:
            mujoco.mj_forward(self.m, self.d)
            initial = self._initial_body_poses(self.d)
            interval = round(0.05 / self.m.opt.timestep)
            for step in range(round(INITIAL_QUIET_S / self.m.opt.timestep)):
                mujoco.mj_step(self.m, self.d)
                self.d.qpos[qi], self.d.qvel[vi] = pose, 0.0
                if (step + 1) % interval == 0:
                    mujoco.mj_forward(self.m, self.d)
                    current = self._initial_body_poses(self.d)
                    if (
                        not self.initial_state_is_resting(self.d, self.task_state["initial_pose"])
                        or np.max(np.linalg.norm(current[:, :3] - initial[:, :3], axis=1)) > INITIAL_POSITION_DRIFT_M
                        or np.any(
                            np.abs(np.sum(current[:, 3:] * initial[:, 3:], axis=1))
                            < np.cos(INITIAL_ROTATION_DRIFT_RAD / 2)
                        )
                    ):
                        raise ValueError("WineRack initial pose does not remain at rest after reset")
        if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():
            raise RuntimeError("non-finite wine rack reset")
        self.d.qvel[:], self.d.qacc_warmstart[:], self.d.time = 0.0, 0.0, 0.0
        self.reset_settle_duration_s = RESET_SETTLE_DURATION_S + (
            INITIAL_QUIET_S if "initial_pose" in self.task_state else 0
        )

    def _reset_task_metrics(self):
        self._candidate_since, self._conditions = None, {}
        self.fatal, self.unsafe_contact_observed = None, False
        self.peak_ncon = self.peak_nefc = 0
        self._sample_warning_baseline = self.d.warning.number.copy()
        self._conditions = self._success_conditions()
        if all(self._conditions.values()):
            self._candidate_since = float(self.d.time)

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        self._conditions = self._success_conditions(sample=sample)
        if all(self._conditions.values()):
            if self._candidate_since is None:
                self._candidate_since = sample_time_s
            if sample_time_s - self._candidate_since >= HOLD_DURATION_S - 1e-12:
                self._success = True
        else:
            self._candidate_since = None
        self._record_task_diagnostics(sample=sample)
        if self.fatal:
            raise RuntimeError(self.fatal)

    def _table_frame(self, sample=None):
        """Return the moving tabletop origin and rotation in world coordinates."""
        sample = self.capture_physics_sample() if sample is None else sample
        g = self.roles["table_geom"]
        R = sample.geom_xmat[g].reshape(3, 3)
        return sample.geom_xpos[g] + R @ np.r_[0.0, 0.0, self.m.geom_size[g, 2]], R

    def _success_conditions(self, sample=None):
        sample = self.capture_physics_sample() if sample is None else sample
        R = sample.xmat[self.rack_body_id].reshape(3, 3)
        B = sample.xmat[self.bottle_body_id].reshape(3, 3)
        p = (self.bottle_points @ B.T + sample.xpos[self.bottle_body_id] - sample.xpos[self.rack_body_id]) @ R
        p[:, 1] -= CONFIG["physics"]["rack"]["slots"][self.task_state["location"]]
        lo = np.array(SLOT_LOW_M)
        hi = np.array(SLOT_HIGH_M)
        within = (p >= lo - CONTAINMENT_TOLERANCE_M) & (p <= hi + CONTAINMENT_TOLERANCE_M)
        inside = bool(np.all(within))
        check_overhang = not inside and np.all(within[:, 1:])
        rails = self.slot_support_ids[self.task_state["location"]]
        forces = {"body": 0.0, "neck": 0.0}
        if check_overhang:
            com = sample.xipos[self.bottle_body_id]
            axial_moments = {"body": 0.0, "neck": 0.0}
            other_load = 0.0
        released = True
        f = np.zeros(6)
        for i, c in enumerate(sample.contact[: sample.ncon]):
            a, b = map(int, c.geom)
            other = b if a in self.bottle_geom_ids else a if b in self.bottle_geom_ids else None
            if other is None:
                continue
            if other in self.robot_geom_ids and c.dist <= RELEASE_CONTACT_DISTANCE_M:
                released = False
            if other in rails["body"]:
                rail = "body"
            elif other in rails["neck"]:
                rail = "neck"
            else:
                if check_overhang:
                    contact_force(self.m, sample, i, f)
                    other_load += max(0.0, float(f[0]))
                continue
            contact_force(self.m, sample, i, f)
            load = max(0.0, float(f[0]))
            forces[rail] += load
            if check_overhang:
                axial_moments[rail] += load * ((c.pos - com) @ R[:, 0])
        supported = all(x > SUPPORT_FORCE_MIN_N for x in forces.values())
        if check_overhang and supported and released:
            # The rack is open-ended. The two rail load centres must bracket the COM along the rack axis.
            inside = bool(axial_moments["body"] <= 0 <= axial_moments["neck"] and other_load <= SUPPORT_FORCE_MIN_N)
        return {
            "inside_selected_slot": inside,
            "aligned": bool((R.T @ B[:, 2])[0] >= np.cos(np.deg2rad(ALIGNMENT_MAX_DEG))),
            "supported": supported,
            "released": released,
        }

    def _record_task_diagnostics(self, sample=None):
        """Record capacity, finite-state, departure and unsafe-contact checks."""
        sample = self.capture_physics_sample() if sample is None else sample
        self.peak_ncon = max(self.peak_ncon, int(sample.ncon))
        self.peak_nefc = max(self.peak_nefc, int(sample.nefc))
        if sample.invalid:
            self.fatal = "invalid_physics_sample"
            return
        if not all(np.isfinite(getattr(sample, k)).all() for k in ["qpos", "qvel", "qacc"]):
            self.fatal = "nonfinite"
            return
        top, T = self._table_frame(sample=sample)
        half = self.m.geom_size[self.roles["table_geom"]]
        for name, shape in zip(["bottle", "rack"], self.shapes):
            body = self.roles[name]
            p = T.T @ (sample.xpos[body] - top) + np.r_[0.0, 0.0, half[2]]
            R = T.T @ sample.xmat[body].reshape(3, 3)
            # A convex-envelope point above the tabletop and inside its footprint proves both departure checks.
            witness = p + R @ shape.interior
            if abs(witness[0]) <= half[0] and abs(witness[1]) <= half[1] and witness[2] >= half[2]:
                continue
            why = analytic_departure_reason(shape, R, p, half, DEPARTURE_TOLERANCE_M)
            if why:
                self.fatal = name + "_departure:" + why
        # Intended finger-bottle grasp contact is not passive WM invalidity.
        for c in sample.contact[: sample.ncon]:
            a, b = map(int, c.geom)
            if c.dist <= 0 and (
                (
                    a in self.bottle_geom_ids
                    and b in self.robot_geom_ids
                    and not self.m.geom(b).name.startswith("gripper0_")
                )
                or (
                    b in self.bottle_geom_ids
                    and a in self.robot_geom_ids
                    and not self.m.geom(a).name.startswith("gripper0_")
                )
            ):
                self.unsafe_contact_observed = True

    def get_policy_task_context(self):
        return {
            "task_type": TASK_TYPE,
            "version": TASK_VERSION,
            "runtime_backend": "shakebench_env_xml_v1",
            "location": self.task_state["location"],
            "bottle_variant": self.variant,
            "scoreable": False,
            "slot_y_m": dict(CONFIG["physics"]["rack"]["slots"]),
            "cradle_sliding_mu": CRADLE_SLIDING_MU,
            "requested_state": dict(self.task_state),
            "success_hold_s": HOLD_DURATION_S,
            "scoring_revision": SCORING_REVISION,
            "containment_tolerance_m": CONTAINMENT_TOLERANCE_M,
            "frozen_c945_equivalence_verified": False,
        }

    def _get_task_metrics(self):
        sample = self._last_physics_sample
        if sample is None:
            sample = self.capture_physics_sample()
        top, T = self._table_frame(sample=sample)
        axis = T.T @ sample.xmat[self.bottle_body_id].reshape(3, 3)[:, 2]
        tilt = float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1))))
        rackcontact = False
        for c in sample.contact[: sample.ncon]:
            a, b = map(int, c.geom)
            if c.dist <= 0 and (
                (a in self.bottle_geom_ids and b in self.roles["rack_geoms"])
                or (b in self.bottle_geom_ids and a in self.roles["rack_geoms"])
            ):
                rackcontact = True
        return {
            "success": {"passed": bool(self._success), "subconditions": dict(self._conditions)},
            "scoring_revision": SCORING_REVISION,
            "invalid_execution": bool(self.fatal),
            "fatal": self.fatal,
            "unsafe_contact_observed": self.unsafe_contact_observed,
            "peak_ncon": self.peak_ncon,
            "peak_nefc": self.peak_nefc,
            "privileged": {
                "tilt_deg": tilt,
                "actual_COM_height_mm": float((T.T @ (sample.xipos[self.bottle_body_id] - top))[2] * 1000),
                "rack_contact": rackcontact,
            },
        }


register_task(
    TASK_TYPE,
    TaskDefinition(
        env_factory=WineRack,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": f"{TASK_TYPE}.{state['location']}",
            "instruction": (
                f"Place the bottle in the {state['location']} slot as viewed from the robot base. "
                "Point the neck away from the base."
            ),
        },
        fingerprint=lambda state: {
            key: value for key, value in state.items() if key not in {"state_id", "split", "purpose", "initial_pose"}
        },
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
