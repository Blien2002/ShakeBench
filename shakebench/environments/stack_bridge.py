"""Two deck-mounted/free supports and a physically hollow arch, additive Stack task."""

import xml.etree.ElementTree as ET
from collections import deque
from copy import deepcopy

import mujoco
import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.models.tasks import ManipulationTask

from shakebench.environments.base import ShakeBenchTask
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.models.objects import stack_parts
from shakebench.physics.calibration import build_vibration_program
from shakebench.physics.deck import DeckDriver
from shakebench.physics.profile import resolve_physics_profile
from shakebench.scene.config import DECK_VISUAL_BODY_NAME, configure_scene_rendering
from shakebench.scene.geometry import (
    DEFAULT_GEOMETRY_PROFILE,
    geometry_scene_path,
    load_geometry_profile,
    worktable_mount,
)
from shakebench.sensors.providers import POLICY_FIELD_CONTRACT, TableIMUProvider
from shakebench.tasks import bridge as b
from shakebench.tasks.metrics import pose_twist_in_frame
from shakebench.tasks.privilege import assert_policy_observation_is_clean
from shakebench.tasks.registry import TaskDefinition, register_state_loader, register_task


class StackBridge(ShakeBenchTask):
    """Align a free cube with a marked target, then grasp and seat the arch on both cubes."""

    def __init__(
        self,
        robots="Panda",
        *,
        bridge_state=None,
        physics_profile="official",
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        use_object_obs=True,
        controller_configs=None,
        **kwargs,
    ):
        self.task_state = b.validate_state(b.default_state() if bridge_state is None else bridge_state)
        self.physics_profile = resolve_physics_profile(physics_profile)
        self.geometry_profile = load_geometry_profile(geometry_profile)
        self.worktable_mount = worktable_mount(geometry_profile)
        if self.worktable_mount != "rigid":
            raise ValueError("bridge v1 requires a rigid table-to-deck mount")
        self.scene_path = geometry_scene_path(geometry_profile)
        self.table_imu_provider = TableIMUProvider(
            seed=self.task_state["imu_seed"] if imu_seed is None else imu_seed, imu_mode=imu_mode
        )
        self.vibration_config = deepcopy(
            vibration
            if vibration is not None
            else {
                "mode": "multisine_v1",
                "gamma": 0.0,
                "seed": self.task_state["excitation_seed"],
                "t0_s": self.task_state["t0_s"],
            }
        )
        self.deck_driver = DeckDriver(
            trajectory=build_vibration_program(self.vibration_config),
            config=self.physics_profile.deck_driver_config(),
            body_handles={"isolated_worktable": "worktable", "deck_visual": DECK_VISUAL_BODY_NAME},
            required_roles=("isolated_worktable", "deck_visual"),
        )
        self.forecaster = None
        self._reset_metrics()
        eager = kwargs.pop("load_model_on_init", True)
        if kwargs.pop("control_freq", 20) != 20:
            raise ValueError("StackBridge requires 20 Hz control")
        for key, value in {
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "initialization_noise": None,
            "hard_reset": False,
            "seed": self.task_state["excitation_seed"],
        }.items():
            kwargs.setdefault(key, value)
        config = controller_configs or load_composite_controller_config(robot="Panda")
        self.bridge_controller_configs = deepcopy(config)
        super().__init__(
            robots=robots,
            controller_configs=config,
            base_types=self.geometry_profile["mount_type"],
            control_freq=20,
            model_timestep=self.physics_profile.model_timestep_s,
            load_model_on_init=False,
            **kwargs,
        )
        self.set_xml_processor(self.physics_profile.process_xml)
        self.deck_driver.install(self)
        self.add_post_physics_step_hook(self._contact_gate)
        self.add_post_physics_step_hook(self._record_post_physics_metrics)
        self.add_post_physics_step_hook(self._update_imu_provider)
        self.load_model_on_init = eager
        if eager:
            self.reset()

    def _reset_metrics(self):
        self._success, self._stage, self._candidate_since = False, 0, None
        self._conditions, self._history = {}, deque()
        self._first_success = None
        self._last_metric_time = -np.inf
        self._task_rule_violation = False
        self.base_adjusted = False
        self.arch_grasped = False
        self._base_interacted = False
        self._base_lifted = False
        self.requested_route = self.task_state["requested_route"]
        self.actual_route, self.failure_reason = None, None
        self.last_grip = -1.0
        self.robot_contact = False
        self._separated_since = None

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos = np.asarray(self.geometry_profile["initial_joint_qpos_rad"])
        robot.robot_model.set_base_xpos(self.geometry_profile["robot_base_pos_m"])
        self.robot_base_body_name = robot.robot_model.root_body
        self.gripper_body_name = robot.robot_model.eef_name["right"]
        self.arena = ShakeBenchArena(
            table_offset=self.geometry_profile["table_top_pos_m"],
            isolator_config=self.physics_profile.isolator_config(),
            worktable_mount="rigid",
            scene_config=self.scene_path,
        )
        self.worktable_body_name = self.arena.worktable_body_name
        support = (
            ET.parse(xml_path_completion(self.geometry_profile["robot_support_mjcf"]))
            .getroot()
            .find("./worldbody/body[@name='robot_support']")
        )
        self.arena.worldbody.append(support)
        discrete_layout = self.task_state["task"]["version"] >= 2
        camera_pos = self.arena.table_top_abs + ([-0.42, -0.48, 0.38] if discrete_layout else [-0.10, -0.55, 0.36])
        forward = (
            self.arena.table_top_abs + ([-0.07, 0.02, 0.04] if discrete_layout else [0.0, 0.015, 0.03]) - camera_pos
        )
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(-forward, right)
        ET.SubElement(
            self.arena.worldbody,
            "camera",
            name="bridge_view",
            pos=b._fmt(camera_pos),
            xyaxes=b._fmt([*right, *up]),
            fovy="48",
        )
        table = self.arena.worldbody.find(f".//body[@name='{self.worktable_body_name}']")
        table_pos = np.fromstring(table.get("pos"), sep=" ")
        local_top = self.arena.table_top_abs - table_pos
        plain_meshes = stack_parts.add_stack_assets(self.arena.asset, "plain")
        fixed = ET.SubElement(
            table,
            "body",
            name="bridge_fixed",
            pos=b._fmt(local_top + [*b.fixed_xy(self.task_state), b.HALF]),
            quat=b._fmt([np.cos(b.fixed_yaw(self.task_state) / 2), 0, 0, np.sin(b.fixed_yaw(self.task_state) / 2)]),
        )
        ET.SubElement(
            fixed,
            "geom",
            name="bridge_fixed_cube",
            type="box",
            size=".025 .025 .025",
            density=str(b.DENSITY),
            rgba=".65 .55 .36 1",
        )
        fixed.find("geom[@name='bridge_fixed_cube']").set("rgba", "0 0 0 0")
        stack_parts.visual_geom(fixed, "bridge_fixed_visual", plain_meshes["blue"], "stack_wood_blue", [0, 0, 0])
        from shakebench.models.objects.bridge_visual import (
            add_legacy_mount_assets,
            add_legacy_mount_visual,
            add_mount_assets,
            add_mount_visual,
            add_target_decal,
        )

        fixed_geoms = ["bridge_fixed_cube"]
        if self.task_state["task"]["version"] >= 3:
            add_mount_assets(self.arena.asset)
            add_mount_visual(fixed)
        else:
            # Retained retired layouts keep their original physical mounting ears.
            add_legacy_mount_assets(self.arena.asset)
            for side in (-1, 1):
                name = f"bridge_fixed_ear_{side}"
                ET.SubElement(
                    fixed,
                    "geom",
                    name=name,
                    type="box",
                    size=".020 .009 .003",
                    pos=b._fmt([0, side * 0.033, -0.022]),
                    density="7800",
                    rgba="0 0 0 0",
                )
                fixed_geoms.append(name)
                add_legacy_mount_visual(fixed, side)
        add_target_decal(
            self.arena.asset, table, local_top, b.target_xy(self.task_state), b.target_yaw(self.task_state)
        )
        self.geom_names_by_part = {"fixed": fixed_geoms}
        for name in ("movable", "arch"):
            body = ET.SubElement(self.arena.worldbody, "body", name=f"bridge_{name}")
            ET.SubElement(body, "freejoint", name=f"bridge_{name}_joint")
            if name == "movable":
                ET.SubElement(
                    body,
                    "geom",
                    name="bridge_movable_cube",
                    type="box",
                    size=".025 .025 .025",
                    density=str(b.DENSITY),
                    rgba=".65 .55 .36 1",
                )
                body.find("geom[@name='bridge_movable_cube']").set("rgba", "0 0 0 0")
                stack_parts.visual_geom(
                    body, "bridge_movable_visual", plain_meshes["green"], "stack_wood_green", [0, 0, 0]
                )
                self.geom_names_by_part[name] = ["bridge_movable_cube"]
            else:
                self.geom_names_by_part[name] = b.add_arch(
                    self.arena.asset, body, version=self.task_state["task"]["version"]
                )
                b.add_arch_visual(self.arena.asset, body, version=self.task_state["task"]["version"])
        self.model = ManipulationTask(self.arena, [robot.robot_model], [])
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        pads = robot.gripper["right"].important_geoms
        fingers = pads["left_fingerpad"] + pads["right_fingerpad"]
        table_mu = float(self.physics_profile.contact["sliding_mu"]["table_object"])
        finger_mu = float(self.physics_profile.contact["sliding_mu"]["finger_object"])
        for part in ("movable", "arch"):
            for geom in self.geom_names_by_part[part]:
                for partner, mu, finger in [("table_collision", table_mu, False)] + [
                    (f, finger_mu, True) for f in fingers
                ]:
                    ET.SubElement(
                        self.model.contact,
                        "pair",
                        geom1=geom,
                        geom2=partner,
                        **self.physics_profile.pair_attributes(mu, finger_contact=finger),
                    )
        for first, second in (("movable", "fixed"), ("arch", "fixed"), ("arch", "movable")):
            for a in self.geom_names_by_part[first]:
                for c in self.geom_names_by_part[second]:
                    ET.SubElement(
                        self.model.contact, "pair", geom1=a, geom2=c, **self.physics_profile.pair_attributes(0.45)
                    )

    def _setup_references(self):
        super()._setup_references()
        m = self.sim.model
        self.body_ids = {name: m.body_name2id(f"bridge_{name}") for name in ("fixed", "movable", "arch")}
        self.geom_ids = {name: {m.geom_name2id(g) for g in geoms} for name, geoms in self.geom_names_by_part.items()}
        self.foot_ids = {side: m.geom_name2id(f"bridge_arch_{side}_foot") for side in ("left", "right")}
        self.table_geom_id = m.geom_name2id("table_collision")
        self.table_body_id = int(m._model.geom_bodyid[self.table_geom_id])
        self.robot_geom_ids = {
            m.geom_name2id(name) for name in m.geom_names if name.startswith(("robot0_", "gripper0_"))
        }
        pads = self.robots[0].gripper["right"].important_geoms
        self.pad_ids = [{m.geom_name2id(n) for n in pads[key]} for key in ("left_fingerpad", "right_fingerpad")]
        self._robot_mask = np.zeros(m._model.ngeom, dtype=bool)
        self._robot_mask[list(self.robot_geom_ids)] = True
        self._scene_mask = np.zeros(m._model.ngeom, dtype=bool)
        self._scene_mask[list(set().union(*self.geom_ids.values(), {self.table_geom_id}))] = True

    def _reset_internal(self):
        super()._reset_internal()
        self._reset_metrics()
        if not self.deterministic_reset:
            for name, height in (("movable", b.HALF), ("arch", 0.0)):
                yaw = self.task_state[f"{name}_yaw_rad"]
                self.sim.data.set_joint_qpos(
                    f"bridge_{name}_joint",
                    [
                        *(self.arena.table_top_abs + [*self.task_state[f"{name}_xy_m"], height + 0.0005]),
                        np.cos(yaw / 2),
                        0,
                        0,
                        np.sin(yaw / 2),
                    ],
                )
            model, data = self.sim.model._model, self.sim.data._data
            robot = self.robots[0]
            qi = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
            vi = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
            pose = data.qpos[qi].copy()
            for _ in range(round(0.3 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                data.qpos[qi], data.qvel[vi] = pose, 0.0
            data.qvel[:], data.qacc_warmstart[:], data.time = 0.0, 0.0, 0.0
        self.sim.forward()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        if self.forecaster is not None:
            self.forecaster.invalidate("reset")

    def table_pose(self, name):
        d = self.sim.data._data
        r = d.xmat[self.table_body_id].reshape(3, 3)
        # The top-site supplies the true moving tabletop origin, including deck dynamics.
        origin = d.site_xpos[self.sim.model.site_name2id("table_top")]
        body = self.body_ids[name]
        return r.T @ (d.xpos[body] - origin), r.T @ d.xmat[body].reshape(3, 3)

    def table_to_world(self, point):
        d = self.sim.data._data
        return d.site_xpos[self.sim.model.site_name2id("table_top")] + d.xmat[self.table_body_id].reshape(
            3, 3
        ) @ np.asarray(point)

    def robot_touching_scene(self):
        d = self.sim.data._data
        pairs = d.contact.geom[: d.ncon]
        return bool(
            np.any(
                np.any(self._robot_mask[pairs], axis=1)
                & np.any(self._scene_mask[pairs], axis=1)
                & (d.contact.dist[: d.ncon] <= 0.001)
            )
        )

    def _contact_gate(self, sample_time_s, policy_step=False):
        self.robot_contact = self.robot_touching_scene()
        d = self.sim.data._data
        contacts = (
            [c for c in d.contact[: d.ncon] if c.geom[0] in self.robot_geom_ids or c.geom[1] in self.robot_geom_ids]
            if self.robot_contact
            else []
        )
        touching = {
            part: any(
                c.dist <= 0.001
                and (
                    (c.geom[0] in ids and c.geom[1] in self.robot_geom_ids)
                    or (c.geom[1] in ids and c.geom[0] in self.robot_geom_ids)
                )
                for c in contacts
            )
            for part, ids in self.geom_ids.items()
        }
        pads = [
            any(
                c.dist <= 0.001
                and (
                    (c.geom[0] in ids and c.geom[1] in self.geom_ids["arch"])
                    or (c.geom[1] in ids and c.geom[0] in self.geom_ids["arch"])
                )
                for c in contacts
            )
            for ids in self.pad_ids
        ]
        self.record_contact_sample(
            sample_time_s,
            self.robot_contact,
            touching["movable"],
            all(pads),
            self.table_pose("movable")[0][2],
            self.table_pose("arch")[0][2],
        )

    def record_contact_sample(self, sample_time_s, robot_contact, base_contact, arch_pads, base_z, arch_z):
        """Shared contact-event state machine; inputs come from actual solver substeps."""
        self.robot_contact = bool(robot_contact)
        self._base_interacted |= bool(base_contact)
        if self._base_interacted and not self.base_adjusted and base_z > b.HALF + 0.015 and base_contact:
            self._base_lifted = True
        if self._base_interacted and not self.base_adjusted:
            self.actual_route = "grasp" if self._base_lifted else "push"
        if arch_pads and self.last_grip > 0:
            grasped = bool(arch_z > 0.015)
            if grasped and not self.base_adjusted:
                self._task_rule_violation = True
                self.failure_reason = "arch_grasp_before_base_adjustment"
            self.arch_grasped |= bool(grasped and self.base_adjusted)
        if self.robot_contact:
            self._separated_since = None
            if self.forecaster is not None:
                self.forecaster.invalidate("robot_scene_contact")
        elif self._separated_since is None:
            self._separated_since = sample_time_s

    def separated(self):
        return (
            self.last_grip < 0
            and not self.robot_contact
            and self._separated_since is not None
            and self.sim.data.time - self._separated_since >= 0.1 - 1e-9
        )

    def _support_force(self, object_geoms, support_geoms, support_body=None):
        # MJWarp 3.9 downloads contact.geom, but does not refresh the legacy
        # geom1/geom2 fields. Read the actual pair array on both backends.
        m, d = self.sim.model._model, self.sim.data._data
        force, total = np.zeros(6), 0.0
        up = d.xmat[self.table_body_id].reshape(3, 3)[:, 2]
        for i, c in enumerate(d.contact[: d.ncon]):
            if c.geom[0] in object_geoms and c.geom[1] in support_geoms:
                sign = -1.0
            elif c.geom[1] in object_geoms and c.geom[0] in support_geoms:
                sign = 1.0
            else:
                continue
            if support_body is not None:
                r = d.xmat[support_body].reshape(3, 3)
                p = r.T @ (c.pos - d.xpos[support_body])
                if abs(p[2] - b.HALF) > 0.004 or np.any(np.abs(p[:2]) > b.HALF + 0.001):
                    continue
            mujoco.mj_contactForce(m, d, i, force)
            total += max(0.0, force[0]) * max(0.0, sign * float(c.frame[:3] @ up))
        return float(total)

    def _bottom_face_force(self, part, side=None):
        """Actual upward contact on the two square undersides, excluding side/top contact."""
        m, d = self.sim.model._model, self.sim.data._data
        arch = self.body_ids["arch"]
        rotation = d.xmat[arch].reshape(3, 3)
        up = d.xmat[self.table_body_id].reshape(3, 3)[:, 2]
        total = 0.0
        feet = set(self.foot_ids.values()) if side is None else {self.foot_ids[side]}
        for i, c in enumerate(d.contact[: d.ncon]):
            if c.geom[0] in feet and c.geom[1] in self.geom_ids[part]:
                sign = -1.0
            elif c.geom[1] in feet and c.geom[0] in self.geom_ids[part]:
                sign = 1.0
            else:
                continue
            point = rotation.T @ (c.pos - d.xpos[arch])
            normal = sign * c.frame[:3]
            if abs(point[2]) > 0.002 or normal @ rotation[:, 2] <= 0.5 or normal @ up <= 0.5:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, force)
            total += max(0.0, force[0])
        return float(total)

    def conditions(self, sample=None):
        pose = self.table_pose if sample is None else sample["poses"].__getitem__
        pos, rot = pose("movable")
        arch, arot = pose("arch")
        fixed, _ = pose("fixed")
        target = b.target_xy(self.task_state)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        gap = np.linalg.norm(pos[:2] - fixed[:2]) - 2 * b.HALF
        feet_ok = (
            np.asarray(sample["feet_forces"]) > 0.02
            if sample is not None
            else [
                [
                    self._support_force({self.foot_ids[side]}, self.geom_ids[part], self.body_ids[part]) > 0.02
                    for part in ("fixed", "movable")
                ]
                for side in ("left", "right")
            ]
        )
        # Project the true inertial COM into the hull of the two top support squares.
        com = arch + arot @ self.sim.model._model.body_ipos[self.body_ids["arch"]]
        axis = pos[:2] - fixed[:2]
        length = np.linalg.norm(axis)
        axis = axis / max(length, 1e-12)
        tangent = np.array([-axis[1], axis[0]])
        relative = com[:2] - fixed[:2]
        com_ok = -0.020 <= relative @ axis <= length + 0.020 and abs(relative @ tangent) <= 0.020
        base_com = pos + rot @ self.sim.model._model.body_ipos[self.body_ids["movable"]]
        reference = b.yaw_rotation(b.target_yaw(self.task_state))[:2, :2].T @ (base_com[:2] - target)
        bottom_forces = np.asarray(
            sample["bottom_forces"]
            if sample is not None
            else [[self._bottom_face_force(name, side) for name in ("fixed", "movable")] for side in ("left", "right")]
        )
        bottom_contacts = bottom_forces > 1e-4
        return {
            "movable_com_in_reference": bool(np.all(np.abs(reference) <= b.REFERENCE_HALF_M + b.REFERENCE_EPS_M)),
            "arch_above_bases": bool(com[2] > max(base_com[2], fixed[2])),
            "arch_bottom_on_both_bases": bool(
                (bottom_contacts[0, 0] and bottom_contacts[1, 1]) or (bottom_contacts[0, 1] and bottom_contacts[1, 0])
            ),
            "base_target": bool(
                np.linalg.norm(pos[:2] - target) <= 0.006
                and abs(b.square_yaw(yaw - b.target_yaw(self.task_state))) <= np.deg2rad(5)
            ),
            "base_upright": bool(rot[2, 2] >= np.cos(np.deg2rad(7))),
            "base_on_table": bool(
                (
                    sample["base_force"]
                    if sample is not None
                    else self._support_force(self.geom_ids["movable"], {self.table_geom_id})
                )
                > 0.02
            ),
            "positive_gap": bool(gap >= 0.040),
            "left_foot_on_base_top": bool(any(feet_ok[0])),
            "right_foot_on_base_top": bool(any(feet_ok[1])),
            "feet_on_distinct_bases": bool((feet_ok[0][0] and feet_ok[1][1]) or (feet_ok[0][1] and feet_ok[1][0])),
            "arch_height": bool(abs(arch[2] - 0.050) <= 0.004),
            "arch_upright": bool(arot[2, 2] >= np.cos(np.deg2rad(7))),
            "com_supported": bool(com_ok),
            "no_arch_table_support": bool(
                (
                    sample["arch_table_force"]
                    if sample is not None
                    else self._support_force(self.geom_ids["arch"], {self.table_geom_id})
                )
                <= 0.005
            ),
            "robot_released": not (sample["robot_contact"] if sample is not None else self.robot_touching_scene()),
        }

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False, sample=None):
        if sample_time_s - self._last_metric_time < 0.01 - 1e-9 and not policy_step:
            return
        self._last_metric_time = sample_time_s
        self._conditions = self.conditions(sample)
        poses = [(self.table_pose(n) if sample is None else sample["poses"][n]) for n in ("movable", "arch")]
        self._history.append((sample_time_s, poses))
        while self._history and sample_time_s - self._history[0][0] > b.HOLD_S + 1e-9:
            self._history.popleft()
        covered = sample_time_s - self._history[0][0] >= b.HOLD_S - 0.02
        drift = turn = 0.0
        for _, previous in self._history:
            for (p, r), (q, s) in zip(poses, previous):
                drift = max(drift, float(np.linalg.norm(p - q)))
                turn = max(turn, float(np.arccos(np.clip((np.trace(r.T @ s) - 1) / 2, -1.0, 1.0))))
        self._conditions["stable"] = bool(covered and drift <= b.DRIFT_M and turn <= b.DRIFT_RAD)
        self._conditions["base_adjusted_before_arch_grasp"] = bool(self.base_adjusted and self.arch_grasped)
        for p, _ in poses:
            if p[2] < -0.03 or np.any(np.abs(p[:2]) > [0.35, 0.33]):
                self._task_rule_violation = True
        if not np.isfinite(self.sim.data._data.qpos).all():
            self._task_rule_violation = True
            self.failure_reason = "physics_nonfinite"
        base_ok = self._conditions["movable_com_in_reference"]
        if self._base_interacted and base_ok and not self.robot_contact:
            self.base_adjusted = True
        self._stage = 2 if self._success else int(base_ok)
        if all(self._conditions[k] for k in b.EVAL_KEYS):
            if not self._success:
                bottom_forces = (
                    sample["bottom_forces"]
                    if sample is not None
                    else [
                        [self._bottom_face_force(part, side) for part in ("fixed", "movable")]
                        for side in ("left", "right")
                    ]
                )
                self._first_success = {
                    "time_s": float(sample_time_s),
                    "conditions": {k: self._conditions[k] for k in b.EVAL_KEYS},
                    "bottom_forces_N_rows_left_right_cols_fixed_movable": np.asarray(bottom_forces).tolist(),
                    "poses_table_xyz": {
                        n: (self.table_pose(n)[0] if sample is None else sample["poses"][n][0]).tolist()
                        for n in ("fixed", "movable", "arch")
                    },
                }
            self._success = True
            self._stage = 2

    def step(self, action):
        self.last_grip = float(action[-1])
        return super().step(action)

    def get_metrics(self):
        return {
            "success": {
                "passed": bool(self._success),
                "stage": self._stage,
                "subconditions": {k: self._conditions.get(k, False) for k in b.EVAL_KEYS},
                "currently_passed": bool(all(self._conditions.get(k, False) for k in b.EVAL_KEYS)),
                "first_pass": deepcopy(self._first_success),
            },
            "diagnostics": {k: v for k, v in self._conditions.items() if k not in b.EVAL_KEYS},
            "task_rule_violation": bool(self._task_rule_violation),
            "failure_category": self.failure_reason,
            "requested_route": self.requested_route,
            "actual_route": self.actual_route,
        }

    def _get_observations(self, force_update=False):
        obs = super()._get_observations(force_update=force_update)
        obs.update(self.table_imu_provider.observation(self.sim))
        for name in ("fixed", "movable", "arch"):
            pose = pose_twist_in_frame(self.sim, f"bridge_{name}", self.robot_base_body_name)
            obs[f"bridge_{name}_pos_robot_base"] = pose.position_m
            obs[f"bridge_{name}_quat_wxyz_robot_base"] = pose.quaternion_wxyz
        assert_policy_observation_is_clean(obs)
        return obs

    def observation_contract(self):
        contract = {key: dict(POLICY_FIELD_CONTRACT[key]) for key in self.table_imu_provider.policy_keys}
        for key, shape, units, frame in (
            ("robot0_joint_pos", (7,), "rad", "robot_base"),
            ("robot0_joint_vel", (7,), "rad/s", "robot_base"),
            ("robot0_gripper_qpos", (2,), "m", "gripper"),
            ("robot0_gripper_qvel", (2,), "m/s", "gripper"),
        ):
            contract[key] = {"shape": shape, "dtype": "float64", "units": units, "frame": frame}
        for name in ("fixed", "movable", "arch"):
            for suffix, shape, units in (("pos", (3,), "m"), ("quat_wxyz", (4,), "unit quaternion wxyz")):
                contract[f"bridge_{name}_{suffix}_robot_base"] = {
                    "shape": shape,
                    "dtype": "float64",
                    "units": units,
                    "frame": "robot_base",
                }
        return {
            key: {
                **value,
                "time": "delayed acquisition window" if key.startswith("table_imu") else "current control step",
            }
            for key, value in contract.items()
        }

    def get_policy_task_context(self):
        return {
            "task_type": "stack_bridge",
            "version": self.task_state["task"]["version"],
            "layout_version": 2 if self.task_state["task"]["version"] >= 2 else 1,
            "route_policy_version": 3 if self.task_state["task"]["version"] >= 3 else 1,
            "route_calibration_id": b.ROUTE_CALIBRATION_ID if self.task_state["task"]["version"] >= 3 else None,
            "push_max_centre_distance_m": (
                b.PUSH_DISTANCE if self.task_state["task"]["version"] >= 3 else b.LEGACY_PUSH_DISTANCE
            ),
            "lifecycle": "active" if self.task_state["task"]["version"] >= 3 else "retired",
            "goal_id": self.task_state.get("goal_id"),
            "goal_selection": "one_visible_active_goal" if "goal_id" in self.task_state else "legacy_explicit_pose",
            "fixed_xy_m": b.fixed_xy(self.task_state).tolist(),
            "scoreable": False,
            "geometry_version": b.geometry_version(self.task_state),
            "fixed_mount_geometry_version": 2 if self.task_state["task"]["version"] >= 3 else 1,
            "fixed_mount_visual_profile": (
                "socket_only_satin_v1" if self.task_state["task"]["version"] >= 3 else "legacy_ears_v1"
            ),
            "success_rule": "com_reference_bottom_face_dual_contact_v2",
            "evaluation_version": 2,
            "diagnostic_hold_duration_s": b.HOLD_S,
            "reference_half_xy_m": [b.REFERENCE_HALF_M, b.REFERENCE_HALF_M],
            "reference_numerical_tolerance_m": b.REFERENCE_EPS_M,
            "reference_boundary": "inclusive_outer_sticker_edge",
            "support_span_m": b.SPAN,
            "base_half_m": b.HALF,
            "target_xy_m": b.target_xy(self.task_state).tolist(),
            "target_yaw_symmetry_rad": np.pi / 2,
            "sticker": "push_t_style_visual_only_filled_63mm",
            "geometry_profile": self.geometry_profile["profile_id"],
        }

    def close(self):
        if self.forecaster is not None:
            self.forecaster.close()
        super().close()


register_task(
    "stack_bridge",
    TaskDefinition(
        env_factory=StackBridge,
        normalize_state=b.validate_state,
        lifecycle=lambda state: "active" if state["task"]["version"] >= 3 else "retired",
        env_kwargs=lambda state: {"bridge_state": state},
        describe=lambda state: {
            "task_id": f"stack_bridge.v{state['task']['version']}",
            "instruction": "Move the loose cube into the marked square, then grasp the arch and bridge the two separated cubes.",
        },
        fingerprint=lambda state: {
            **{k: v for k, v in state.items() if k not in {"state_id", "split", "requested_route"}},
            "geometry_version": b.geometry_version(state),
            "fixed_mount_geometry_version": 2 if state["task"]["version"] >= 3 else 1,
            "evaluation_version": 2,
            "layout_version": 2 if state["task"]["version"] >= 2 else 1,
        },
    ),
)
register_state_loader(b.SCHEMA, b.load_states)
