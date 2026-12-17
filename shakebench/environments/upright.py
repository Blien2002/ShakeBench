"""Stand a fallen mug, wine bottle, serum box, or tomato soup can on the moving worktable."""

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
from shakebench.models.objects.shakebench_objects import (
    OBJECTS,
    UPRIGHT_ASSETS,
    make_upright_object,
    registered_rest_pose,
)
from shakebench.utils.evaluation.metrics import pose_twist_in_frame
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.utils.simulation.sampling import ContactCalibration

STATE_SCHEMA = "shakebench.upright.states"
TASK_VERSION = 7
SCHEMA_VERSION = 7
UP_COSINE_MIN = 0.94
LINEAR_SPEED_MAX_M_S = 0.06
ANGULAR_SPEED_MAX_RAD_S = 0.24
SUCCESS_HOLD_S = 0.50
TABLE_CONTACT_GRACE_S = 0.010
START_X_RANGE_M = (-0.14, -0.09)
START_Y_RANGE_M = (-0.115, 0.115)
_SIDE_QUAT = (2**-0.5, 0.0, -(2**-0.5), 0.0)
_MUG_SIDE_QUAT, _MUG_SIDE_LOWER_Z = registered_rest_pose("mug", "side_double_wall")
OBJECT_IDS = tuple(UPRIGHT_ASSETS)
UPRIGHT_STABILITY = dict(
    up_cosine_min=UP_COSINE_MIN,
    linear_speed_max_m_s=LINEAR_SPEED_MAX_M_S,
    angular_speed_max_rad_s=ANGULAR_SPEED_MAX_RAD_S,
    success_hold_s=SUCCESS_HOLD_S,
    table_contact_grace_s=TABLE_CONTACT_GRACE_S,
)
# The serum box rests on its narrow YZ face (-X) or broad XZ face (-Y).
BOXED_DRINK_REST_POSES = {
    "narrow_side": (_SIDE_QUAT, -0.030145),
    "broad_side": ((2**-0.5, 2**-0.5, 0.0, 0.0), -0.022559),
}
UPRIGHT_OBJECTS = {
    "mug": {
        **UPRIGHT_ASSETS["mug"],
        "start_quat_wxyz": _MUG_SIDE_QUAT,
        "start_lower_z_m": _MUG_SIDE_LOWER_Z,
        "upright_quat_wxyz": OBJECTS["mug"]["start_quat_wxyz"],
        "upright_lower_z_m": OBJECTS["mug"]["start_pose_support"][0],
        "instruction": "mug",
    },
    "wine_bottle": {
        **UPRIGHT_ASSETS["wine_bottle"],
        "start_quat_wxyz": _SIDE_QUAT,
        "start_lower_z_m": -0.033682,
        "upright_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
        "upright_lower_z_m": -0.128000,
        "instruction": "wine bottle",
    },
    "boxed_drink": {
        **UPRIGHT_ASSETS["boxed_drink"],
        "start_quat_wxyz": BOXED_DRINK_REST_POSES["narrow_side"][0],
        "start_lower_z_m": BOXED_DRINK_REST_POSES["narrow_side"][1],
        "upright_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
        "upright_lower_z_m": -0.060201,
        "instruction": "serum box",
    },
    "tomato_soup_can": {
        **UPRIGHT_ASSETS["tomato_soup_can"],
        "start_quat_wxyz": _SIDE_QUAT,
        "start_lower_z_m": -0.033,
        "upright_quat_wxyz": (1.0, 0.0, 0.0, 0.0),
        "upright_lower_z_m": -0.050,
        "instruction": "tomato soup can",
    },
}


def state_variants():
    """Return the sampling variants and balanced conditions for this task."""
    return {
        obj: {
            "strata": [
                {"object_id": obj, "object_rest_pose": pose}
                for pose in (BOXED_DRINK_REST_POSES if obj == "boxed_drink" else (None,))
            ]
        }
        for obj in OBJECT_IDS
    }


def default_state():
    """One explicit, side-lying mug start on the bare worktable."""
    return {
        "state_id": "upright-mug-000",
        "task": {"task_type": "upright", "version": TASK_VERSION, "object_id": "mug"},
        "object_xy_m": [-0.115, 0.0],
        "object_yaw_rad": 0.0,
        "excitation_seed": 0,
        "imu_seed": 0,
        "t0_s": 0.0,
    }


def validate_state(state):
    """Accept only reproducible starts in the Panda-visible tabletop region."""
    validate_common_state_fields(state)
    required = set(default_state())
    if (
        not isinstance(state, Mapping)
        or not required <= set(state)
        or set(state) - required - {"split", "object_rest_pose"}
    ):
        raise ValueError(f"upright state fields must match version {TASK_VERSION}")
    if (
        not isinstance(state["task"], Mapping)
        or set(state["task"]) != {"task_type", "version", "object_id"}
        or state["task"]["task_type"] != "upright"
        or type(state["task"].get("version")) is not int
        or state["task"]["version"] not in (6, TASK_VERSION)
        or (state["task"]["version"] == 6 and state["task"]["object_id"] == "tomato_soup_can")
        or state["task"]["object_id"] not in UPRIGHT_OBJECTS
    ):
        raise ValueError(f"upright version {TASK_VERSION} supports {', '.join(OBJECT_IDS)}")
    if state["task"]["object_id"] == "boxed_drink" and "object_rest_pose" not in state:
        raise ValueError("boxed_drink requires an explicit object_rest_pose")
    if "object_rest_pose" in state and (
        state["task"]["object_id"] != "boxed_drink"
        or not isinstance(state["object_rest_pose"], str)
        or state["object_rest_pose"] not in BOXED_DRINK_REST_POSES
    ):
        raise ValueError("object_rest_pose supports only boxed_drink narrow_side or broad_side")
    try:
        xy = np.asarray(state["object_xy_m"], dtype=float)
        yaw = float(state["object_yaw_rad"])
        t0 = float(state["t0_s"])
    except (TypeError, ValueError):
        raise ValueError("object pose and t0_s must be finite numbers") from None
    if (
        xy.shape != (2,)
        or not np.isfinite(xy).all()
        or not START_X_RANGE_M[0] <= xy[0] <= START_X_RANGE_M[1]
        or not START_Y_RANGE_M[0] <= xy[1] <= START_Y_RANGE_M[1]
        or not np.isfinite(yaw)
        or not -np.pi <= yaw <= np.pi
    ):
        raise ValueError("upright start pose or time is outside its bounds")
    if isinstance(state["object_yaw_rad"], bool):
        raise ValueError("object_yaw_rad must be a number")
    result = deepcopy(dict(state))
    result["task"]["version"] = TASK_VERSION
    result["object_xy_m"], result["object_yaw_rad"], result["t0_s"] = xy.tolist(), yaw, t0
    return result


def sample_state(rng, *, object_id="mug", split="train", state_id=None, object_rest_pose=None):
    """Sample XY, yaw and a serum box resting face, or use an explicit resting face."""
    if split not in ("train", "eval") or object_id not in UPRIGHT_OBJECTS:
        raise ValueError("split or upright object_id is unsupported")
    state = default_state()
    state["task"]["object_id"] = object_id
    state.update(
        state_id=f"upright-{object_id}-000" if state_id is None else state_id,
        split=split,
        object_xy_m=[float(rng.uniform(*START_X_RANGE_M)), float(rng.uniform(*START_Y_RANGE_M))],
        object_yaw_rad=float(rng.uniform(-np.pi, np.pi)),
        excitation_seed=int(rng.integers(2**32)),
        imu_seed=int(rng.integers(2**32)),
    )
    if object_id == "boxed_drink":
        state["object_rest_pose"] = (
            str(rng.choice(tuple(BOXED_DRINK_REST_POSES))) if object_rest_pose is None else object_rest_pose
        )
    elif object_rest_pose is not None:
        raise ValueError("object_rest_pose supports only boxed_drink")
    return validate_state(state)


def load_states(payload):
    """Load an explicit development state set; it has no official score authority."""
    if (
        payload.get("schema_id") != STATE_SCHEMA
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported upright state schema/version")
    if not isinstance(payload.get("states"), list) or not payload["states"]:
        raise ValueError("upright states must be a nonempty list")
    states = [validate_state(state) for state in payload["states"]]
    if len({state["state_id"] for state in states}) != len(states):
        raise ValueError("duplicate upright state_id")
    return {"states": states, "authority": {"kind": STATE_SCHEMA, "scoreable": False}}


class Upright(ShakeBenchEnv):
    """Use the existing Panda, deck, table, camera scene and rigid task objects."""

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        pads = self.robots[0].gripper["right"].important_geoms
        fingers = {model.geom(n).id for n in pads["left_fingerpad"] + pads["right_fingerpad"]}
        objects, supports = set(self.object_geom_ids), {self.table_geom_id}
        fingers = set(self.gripper_geom_ids)
        return self._runtime_spec_for(
            self.object_body_id,
            objects,
            contact_rules=(
                ContactCalibration(tuple(objects), tuple(supports), support, True),
                ContactCalibration(tuple(objects), tuple(fingers), finger, True),
            ),
            geom_solref=((tuple(objects | supports), support),),
        )

    def __init__(
        self,
        robots="Panda",
        *,
        task_state=None,
        physics_profile="official",
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        use_object_obs=True,
        controller_configs=None,
        **kwargs,
    ):
        self.task_state = validate_state(default_state() if task_state is None else task_state)
        self._candidate_since = None
        self._last_table_contact_s = -np.inf
        self._conditions = {}
        super().__init__(
            robots=robots,
            task_state=self.task_state,
            physics_profile=physics_profile,
            geometry_profile=geometry_profile,
            vibration=vibration,
            imu_mode=imu_mode,
            imu_seed=imu_seed,
            use_object_obs=use_object_obs,
            controller_configs=controller_configs,
            **kwargs,
        )

    def _build_task_scene(self):
        self.object = make_upright_object(self.task_state["task"]["object_id"])
        return [self.object]

    def _configure_task_model(self):
        robot = self.robots[0]
        spec = UPRIGHT_OBJECTS[self.task_state["task"]["object_id"]]
        for name in self.object.contact_geoms:
            for partner in ["table_collision", *robot.gripper["right"].contact_geoms]:
                geom = self.model.worldbody.find(f".//geom[@name='{partner}']")
                geom.set("conaffinity", "2")
                attributes = self.physics_profile.pair_attributes(
                    spec["table_mu"] if partner == "table_collision" else 1.0,
                    finger_contact=partner != "table_collision",
                )
                ET.SubElement(self.model.contact, "pair", geom1=name, geom2=partner, **attributes)

    def _setup_task_references(self):
        self.object_body_id = self.sim.model.body_name2id(self.object.root_body)
        self.table_body_id = self.sim.model.body_name2id(self.arena.worktable_body_name)
        self.object_geom_ids = {self.sim.model.geom_name2id(name) for name in self.object.contact_geoms}
        self.table_geom_id = self.sim.model.geom_name2id("table_collision")
        self.gripper_geom_ids = {
            self.sim.model.geom_name2id(name) for name in self.robots[0].gripper["right"].contact_geoms
        }

    def _reset_task_state(self):
        if not self.deterministic_reset:
            spec = UPRIGHT_OBJECTS[self.task_state["task"]["object_id"]]
            start_quat, lower_z = spec["start_quat_wxyz"], spec["start_lower_z_m"]
            if self.task_state["task"]["object_id"] == "boxed_drink":
                start_quat, lower_z = BOXED_DRINK_REST_POSES[self.task_state["object_rest_pose"]]
            yaw = self.task_state["object_yaw_rad"]
            yaw_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            quat = np.zeros(4)
            mujoco.mju_mulQuat(quat, yaw_quat, np.asarray(start_quat))
            self.sim.data.set_joint_qpos(
                self.object.joints[0],
                [
                    *(self.arena.table_top_abs + [*self.task_state["object_xy_m"], -lower_z + 0.001]),
                    *quat,
                ],
            )
            self._settle()

    def _reset_task_metrics(self):
        self._candidate_since = None
        self._last_table_contact_s = -np.inf
        self._conditions = {}
        self._record_post_physics_metrics(float(self.sim.data.time))

    def _settle(self):
        """Settle the object with the Panda fixed before the episode clock starts."""
        model, data = self.sim.model._model, self.sim.data._data
        robot = self.robots[0]
        qpos_ids = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
        qvel_ids = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
        fixed_pose = data.qpos[qpos_ids].copy()
        for _ in range(round(0.5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[qpos_ids], data.qvel[qvel_ids] = fixed_pose, 0
        data.qvel[:], data.qacc_warmstart[:], data.time = 0, 0, 0

    def _score_sample(self, sample, policy_step=False):
        sample_time_s = sample.time
        data = sample
        table_rotation = data.xmat[self.table_body_id].reshape(3, 3)
        object_rotation = data.xmat[self.object_body_id].reshape(3, 3)
        up_cosine = float(np.dot(table_rotation[:, 2], object_rotation[:, 2]))
        relative = pose_twist_in_frame(sample.view, self.object.root_body, self.arena.worktable_body_name)
        touching_table = False
        touching_gripper = False
        for contact in data.contact[: data.ncon]:
            pair = {contact.geom1, contact.geom2}
            if pair & self.object_geom_ids:
                touching_table |= self.table_geom_id in pair and contact.dist <= 0.001
                touching_gripper |= bool(pair & self.gripper_geom_ids) and contact.dist <= 0.001
        on_table = abs(relative.position_m[0]) < 0.28 and abs(relative.position_m[1]) < 0.25
        still = (
            np.linalg.norm(relative.linear_velocity_m_s) < LINEAR_SPEED_MAX_M_S
            and np.linalg.norm(relative.angular_velocity_rad_s) < ANGULAR_SPEED_MAX_RAD_S
        )
        if touching_table:
            self._last_table_contact_s = sample_time_s
        # Short contact gaps may preserve a hold that started on the table.
        supported = touching_table or (
            self._candidate_since is not None
            and sample_time_s - self._last_table_contact_s <= TABLE_CONTACT_GRACE_S + 1e-12
        )
        ready = up_cosine >= UP_COSINE_MIN and supported and not touching_gripper and on_table and still
        if ready:
            if self._candidate_since is None:
                self._candidate_since = sample_time_s
            if touching_table and sample_time_s - self._candidate_since >= SUCCESS_HOLD_S - 1e-12:
                self._success = True
        else:
            self._candidate_since = None
        self._conditions = {
            "up_cosine": up_cosine,
            "touching_table": touching_table,
            "touching_gripper": touching_gripper,
            "on_table": bool(on_table),
            "still": bool(still),
        }

    def get_policy_task_context(self):
        object_id = self.task_state["task"]["object_id"]
        return {
            "task_type": "upright",
            "version": TASK_VERSION,
            "object_id": object_id,
            "object_asset": UPRIGHT_OBJECTS[object_id]["asset"],
            "scoreable": False,
            "up_cosine_min": UP_COSINE_MIN,
            "success_hold_s": SUCCESS_HOLD_S,
        }

    def _get_task_metrics(self):
        return {"success": {"passed": bool(self._success)}, **deepcopy(self._conditions)}


register_task(
    "upright",
    TaskDefinition(
        env_factory=Upright,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": f"upright.{state['task']['object_id']}",
            "instruction": f"Stand the fallen {UPRIGHT_OBJECTS[state['task']['object_id']]['instruction']} upright on the table.",
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
