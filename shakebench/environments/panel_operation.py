"""Control-panel manipulation task and optional interactive scene.

The knob switches between 0 and 120 degrees, the lever has +/-30 degree stops, and the button has
4 mm of travel and toggles between raised OFF and recessed ON on successive presses. Joint resistance
and contact proxies are in panel.xml; observations use radians for hinges and
metres for the slide.
Green, amber and red indicators show knob ON state, positive lever tilt
and button ON state respectively.
"""

import xml.etree.ElementTree as ET
from copy import deepcopy

import mujoco
import numpy as np

from shakebench.environments.base import ShakeBenchEnv
from shakebench.environments.panel_state import (
    INSTRUCTIONS,
    PAIR_BY_STEPS,
    PANEL_HALF_FOOTPRINT_M,
    SCHEMA_VERSION,
    STATE_SCHEMA,
    STEP_CONTROL,
    STEPS,
    SUCCESS_HOLD_S,
    TASK_TYPE,
    TASK_VERSION,
    default_state,
    load_states,
    state_variants,
    validate_state,
)
from shakebench.environments.registry import TaskDefinition, register_state_loader, register_task
from shakebench.models.objects.shakebench_objects import SwitchComponent, add_control_panel, advance_switch
from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.utils.simulation.sampling import ContactCalibration


class PanelOperation(ShakeBenchEnv):
    """Panda control-panel scene with optional ordered actions."""

    panel_joint_names = ("panel_knob_joint", "panel_lever_joint", "panel_button_joint")
    KNOB_RANGE_RAD = np.deg2rad(120)
    KNOB_ON_THRESHOLD_RAD = np.deg2rad(115)
    KNOB_OFF_THRESHOLD_RAD = np.deg2rad(5)
    BUTTON_ON_DEPTH_M = -0.002
    BUTTON_OFF_SPRING_M = 0.0005
    BUTTON_PRESS_THRESHOLD_M = -0.0033
    BUTTON_RELEASE_THRESHOLD_M = -0.0025

    def device_batch_xml(self):
        xml = self.sim.model.get_xml()
        import xml.etree.ElementTree as ET

        root = ET.fromstring(xml)
        panel_body = root.find(".//body[@name='panel']")
        if panel_body is not None and panel_body.find("joint[@type='free']") is not None:
            # Free-body starts live in each world's qpos, not the shared kinematic tree.
            panel_body.set("pos", "0 0 0")
            panel_body.set("quat", "1 0 0 0")
        for joint in root.iter("joint"):
            if joint.get("name") in {"panel_knob_joint", "panel_button_joint"}:
                joint.set("springref", "0")
        for geom in root.iter("geom"):
            name = geom.get("name", "")
            if name == "panel_cap_visual" or (name.startswith("panel_annunciator_lamp") and name.endswith("_visual")):
                geom.set("material", "panel_runtime_material")
        # MuJoCo's cached mesh loader omits the inferred MIME type on later exports.
        for mesh in root.iter("mesh"):
            if mesh.get("file", "").endswith(".stl") and mesh.get("content_type") == "model/stl":
                mesh.attrib.pop("content_type")
        xml = ET.canonicalize(ET.tostring(root, encoding="unicode"))
        return xml

    def _make_runtime_spec(self):
        support = (0.004, 4.0)
        finger = (0.004, 1.0)
        model = self.sim.model._model
        controls = sorted(set().union(*self.panel_control_contact_geom_ids.values()))
        table = model.geom("table_collision").id
        return self._runtime_spec_for(
            self.panel_body_id,
            controls,
            contact_rules=(
                ContactCalibration((table,), tuple(range(model.ngeom)), support),
                ContactCalibration(tuple(controls), tuple(range(model.ngeom)), finger),
            ),
            components=self._switch_components(),
        )

    def __init__(
        self,
        robots="Panda",
        *,
        panel_xy_m=(0.0, 0.0),
        panel_yaw_rad=0.0,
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
        self.task_state = None if task_state is None else validate_state(task_state)
        if self.task_state is not None:
            if vibration is not None:
                vibration = {**vibration, "seed": self.task_state["excitation_seed"], "t0_s": self.task_state["t0_s"]}
            panel_xy_m = self.task_state["panel_xy_m"]
            panel_yaw_rad = self.task_state["panel_yaw_rad"]
            imu_seed = self.task_state["imu_seed"]
            kwargs["seed"] = self.task_state["excitation_seed"]
        self.panel_xy_m = np.asarray(panel_xy_m, dtype=float)
        self.panel_yaw_rad = float(panel_yaw_rad)
        if self.panel_xy_m.shape != (2,) or not np.isfinite(self.panel_xy_m).all():
            raise ValueError("panel_xy_m must contain two finite tabletop coordinates")
        if not np.isfinite(self.panel_yaw_rad):
            raise ValueError("panel_yaw_rad must be finite")
        super().__init__(
            robots=robots,
            task_state=self.task_state,
            physics_profile=physics_profile,
            geometry_profile=geometry_profile,
            vibration=vibration,
            imu_mode=imu_mode,
            imu_seed=imu_seed,
            use_object_obs=bool(use_object_obs),
            controller_configs=controller_configs,
            **kwargs,
        )

    def _install_task_hooks(self):
        # Keep the existing callback identities used by collection and device replay.
        self.add_post_integration_refresh_hook(self.update_state)
        self.add_post_physics_step_hook(self._record_post_physics_metrics)
        self.add_post_physics_step_hook(self._sample_imu)

    def _robot_initial_qpos(self):
        return super()._robot_initial_qpos() if self.task_state is None else self.task_state["arm_qpos_rad"]

    def _build_task_scene(self):
        # Check the compact case footprint with clearance around the rounded faceplate.
        c, s = np.cos(self.panel_yaw_rad), np.sin(self.panel_yaw_rad)
        half_extent = np.abs([[c, -s], [s, c]]) @ PANEL_HALF_FOOTPRINT_M
        if np.any(np.abs(self.panel_xy_m) + half_extent > self.arena.table_half_size[:2]):
            raise ValueError("panel footprint must fit on the worktable")
        self._panel_element = add_control_panel(self.arena, xy_m=self.panel_xy_m, yaw_rad=self.panel_yaw_rad)
        return []

    def _configure_task_model(self):
        knob = self._panel_element.find(".//body[@name='panel_knob']")
        self._panel_control_geom_names = {
            "knob": tuple(g.get("name") for g in knob.findall("geom[@name]") if g.get("name").endswith("_collision")),
            "lever": ("panel_lever_collision",),
            "button": ("panel_button_collision",),
        }
        controls = tuple(name for names in self._panel_control_geom_names.values() for name in names)
        table_contact = self.physics_profile.pair_attributes(1.0)
        friction = table_contact["friction"].split()
        friction[1] = friction[0]
        table_contact["friction"] = " ".join(friction)
        for geom in self._panel_element.findall(".//geom[@name]"):
            name = geom.get("name")
            if name.endswith("_collision") and name not in controls:
                ET.SubElement(self.model.contact, "pair", geom1=name, geom2="table_collision", **table_contact)
        pads = self.robots[0].gripper["right"].important_geoms
        finger_contact = self.physics_profile.pair_attributes(
            float(self.physics_profile.contact["sliding_mu"]["finger_object"]), finger_contact=True
        )
        for name in controls:
            for finger in pads["left_fingerpad"] + pads["right_fingerpad"]:
                ET.SubElement(self.model.contact, "pair", geom1=name, geom2=finger, **finger_contact)

    def _setup_task_references(self):
        model = self.sim.model._model
        joint_ids = [self.sim.model.joint_name2id(name) for name in self.panel_joint_names]
        self.panel_qpos_indexes = model.jnt_qposadr[joint_ids].copy()
        self.panel_qvel_indexes = model.jnt_dofadr[joint_ids].copy()
        self.panel_indicator_geom_ids = np.array([model.geom(f"panel_annunciator_lamp{i}_visual").id for i in range(3)])
        self.panel_indicator_material_ids = np.array(
            [[model.mat(f"panel_lens_{i}{suffix}").id for suffix in ("", "_on")] for i in range(3)]
        )

        self.panel_button_cap_geom_id = model.geom("panel_cap_visual").id
        self.panel_button_cap_material_ids = [
            model.mat(name).id for name in ("panel_button_finish", "panel_button_lit")
        ]
        self.panel_body_id = model.body("panel").id
        self.panel_joint_ids = {kind: model.joint(f"panel_{kind}_joint").id for kind in ("knob", "lever", "button")}
        self.panel_control_geom_ids = {
            kind: model.geom(f"panel_{kind}_collision").id for kind in ("knob", "lever", "button")
        }
        self.panel_control_contact_geom_ids = {
            kind: frozenset(model.geom(name).id for name in names)
            for kind, names in self._panel_control_geom_names.items()
        }
        self.panel_knob_grasp_site_id = model.site("panel_knob_grasp").id
        self.robot_geom_ids = {
            model.geom(name).id for name in self.sim.model.geom_names if name.startswith(("robot0_", "gripper0_"))
        }

    def _reset_task_state(self):
        state = self.task_state
        if state is not None or not self.deterministic_reset:
            yaw = self.panel_yaw_rad
            self.sim.data.set_joint_qpos(
                "panel_free",
                [*(self.arena.table_top_abs + [*self.panel_xy_m, 0.0001]), np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
            )
            if state is None:
                self.sim.data.qpos[self.panel_qpos_indexes] = 0.0
            else:
                controls = state["controls"]
                self.sim.data.qpos[self.panel_qpos_indexes] = [
                    self.KNOB_RANGE_RAD if controls["knob_on"] else 0.0,
                    np.pi / 6 if controls["lever_up"] else -np.pi / 6,
                    self.BUTTON_ON_DEPTH_M if controls["button_on"] else 0.0,
                ]
            self.sim.data.qvel[self.panel_qvel_indexes] = 0.0
            if state is not None:
                robot = self.robots[0]
                fingers = robot._ref_gripper_joint_pos_indexes["right"]
                self.sim.data.qpos[fingers] = robot.gripper["right"].init_qpos if state["gripper_open"] else 0.0
                self.sim.data.qvel[robot._ref_gripper_joint_vel_indexes["right"]] = 0.0
        self.sim.data.qfrc_applied[self.panel_qvel_indexes] = 0.0
        knob = self.sim.data.qpos[self.panel_qpos_indexes[0]]
        self.panel_knob_on = bool(state["controls"]["knob_on"]) if state is not None else False
        self.panel_button_on = bool(state["controls"]["button_on"]) if state is not None else False
        self.panel_button_armed = False
        self._button_total_flips = 0
        self._button_flip_count = 0
        model = self.sim.model._model
        model.qpos_spring[self.panel_qpos_indexes[0]] = self.KNOB_RANGE_RAD if knob >= self.KNOB_RANGE_RAD / 2 else 0.0
        model.qpos_spring[self.panel_qpos_indexes[2]] = (
            self.BUTTON_ON_DEPTH_M if self.panel_button_on else self.BUTTON_OFF_SPRING_M
        )
        self.sim.forward()
        self.update_state()
        if state is not None or not self.deterministic_reset:
            self._settle()

    def _reset_task_metrics(self):
        state = self.task_state
        self._button_flip_count = 0
        self._violation = None
        self._candidate_since = None
        self._conditions = {}
        self._completed_steps = 0
        self._step_results = (
            [] if state is None else [{"step": step, "passed": False, "time_s": None} for step in state["steps"]]
        )
        self._step_baseline = self._discrete_controls()
        self._record_post_physics_metrics(float(self.sim.data.time))

    def _settle(self):
        """Settle the free panel for 0.5 s while fixing the Panda joints and gripper."""
        model, data = self.sim.model._model, self.sim.data._data
        robot = self.robots[0]
        qpos_ids = [*robot._ref_joint_pos_indexes, *robot._ref_gripper_joint_pos_indexes["right"]]
        qvel_ids = [*robot._ref_joint_vel_indexes, *robot._ref_gripper_joint_vel_indexes["right"]]
        fixed_pose = data.qpos[qpos_ids].copy()
        for _ in range(round(0.5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            data.qpos[qpos_ids], data.qvel[qvel_ids] = fixed_pose, 0
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError("non-finite panel reset")
        data.qvel[:], data.qacc_warmstart[:], data.time = 0, 0, 0

    def _discrete_controls(self, sample=None):
        sample = self.capture_physics_sample() if sample is None else sample
        _, lever, _ = sample.qpos[self.panel_qpos_indexes]
        return {
            "knob": self.panel_knob_on,
            # Positive lever angle lights the amber indicator: up means +q.
            "lever": True if lever > np.deg2rad(5) else False if lever < -np.deg2rad(5) else None,
            "button": bool(self.panel_button_on),
        }

    def _score_sample(self, sample, policy_step=False):
        self._restore_component_state(sample.components)
        sample_time_s = sample.time
        if self.task_state is None or self._success or self._violation is not None:
            return
        target = STEP_CONTROL[self.task_state["steps"][self._completed_steps]]
        target_ids = self.panel_control_contact_geom_ids[target]
        released = True
        for contact in sample.contact[: sample.ncon]:
            if contact.dist <= 0.001 and (
                (contact.geom1 in target_ids and contact.geom2 in self.robot_geom_ids)
                or (contact.geom2 in target_ids and contact.geom1 in self.robot_geom_ids)
            ):
                released = False
                break
        self._record_control_metrics(
            sample_time_s, self._discrete_controls(sample=sample), sample.qpos[self.panel_qpos_indexes], released
        )

    def _record_control_metrics(self, sample_time_s, discrete, values, released):
        """Score one physics sample, shared by MuJoCo and the device trace replay."""
        if self.task_state is None or self._success or self._violation is not None:
            return
        steps = self.task_state["steps"]
        if self._completed_steps >= len(steps):
            return
        step = steps[self._completed_steps]
        target = STEP_CONTROL[step]
        for control in ("knob", "lever", "button"):
            if (
                control != target
                and discrete[control] is not None
                and discrete[control] != self._step_baseline[control]
            ):
                self._violation = {
                    "control": control,
                    "step_index": self._completed_steps,
                    "time_s": float(sample_time_s),
                }
                self._candidate_since = None
                self._conditions["no_violation"] = False
                return
        knob, lever, button = values
        reached = {
            "press": discrete["button"] != self._step_baseline["button"]
            and self._button_flip_count == 1
            and button > self.BUTTON_RELEASE_THRESHOLD_M,
            "toggle_up": lever >= np.deg2rad(20),
            "toggle_down": lever <= -np.deg2rad(20),
            "turn_on": knob >= self.KNOB_ON_THRESHOLD_RAD,
            "turn_off": knob <= self.KNOB_OFF_THRESHOLD_RAD,
        }[step]
        self._conditions = {"target_reached": bool(reached), "released": released, "no_violation": True}
        if reached and released:
            if self._candidate_since is None:
                self._candidate_since = sample_time_s
            if sample_time_s - self._candidate_since >= SUCCESS_HOLD_S - 1e-12:
                self._step_results[self._completed_steps] = {
                    "step": step,
                    "passed": True,
                    "time_s": float(sample_time_s),
                }
                self._completed_steps += 1
                self._candidate_since = None
                self._step_baseline = discrete
                self._button_flip_count = 0
                self._success = self._completed_steps == len(steps)
        else:
            self._candidate_since = None

    def _switch_components(self):
        return (
            SwitchComponent(
                self.panel_qpos_indexes[0],
                False,
                self.KNOB_OFF_THRESHOLD_RAD,
                self.KNOB_ON_THRESHOLD_RAD,
                self.KNOB_RANGE_RAD,
                0.0,
                self.KNOB_RANGE_RAD / 2,
            ),
            SwitchComponent(
                self.panel_qpos_indexes[2],
                True,
                self.BUTTON_PRESS_THRESHOLD_M,
                self.BUTTON_RELEASE_THRESHOLD_M,
                self.BUTTON_ON_DEPTH_M,
                self.BUTTON_OFF_SPRING_M,
            ),
        )

    def _component_state(self):
        return (
            (int(self.panel_knob_on), 0, 0),
            (int(self.panel_button_on), int(self.panel_button_armed), self._button_total_flips),
        )

    def _restore_component_state(self, states):
        self.panel_knob_on = bool(states[0][0])
        self.panel_button_on, self.panel_button_armed = map(bool, states[1][:2])
        total = int(states[1][2])
        self._button_flip_count += total - self._button_total_flips
        self._button_total_flips = total

    def update_state(self, sample_time_s=None, policy_step=False):
        model, data = self.sim.model._model, self.sim.data._data
        states = []
        for component, state in zip(self._switch_components(), self._component_state()):
            state, spring = advance_switch(component, data.qpos[component.qpos_id], state)
            states.append(state)
            model.qpos_spring[component.qpos_id] = spring
        self._restore_component_state(states)
        self.sync_device_visuals()

    def sync_device_visuals(self):
        model, data = self.sim.model._model, self.sim.data._data
        model.geom_matid[self.panel_button_cap_geom_id] = self.panel_button_cap_material_ids[int(self.panel_button_on)]
        active = np.array(
            [self.panel_knob_on, data.qpos[self.panel_qpos_indexes[1]] > np.deg2rad(5), self.panel_button_on]
        )
        model.geom_matid[self.panel_indicator_geom_ids] = self.panel_indicator_material_ids[
            np.arange(3), active.astype(int)
        ]

    def _sample_imu(self, sample_time_s, policy_step=False):
        self._update_phase05_provider(sample_time_s, policy_step=policy_step)

    def _get_task_observations(self):
        obs = {}
        if self.use_object_obs:
            for i, kind in enumerate(("knob", "lever", "button")):
                obs[f"panel_{kind}_pos"] = self.sim.data.qpos[self.panel_qpos_indexes[i : i + 1]].copy()
                obs[f"panel_{kind}_vel"] = self.sim.data.qvel[self.panel_qvel_indexes[i : i + 1]].copy()
        return obs

    def _task_observation_contract(self):
        fields = []
        if self.use_object_obs:
            for kind, unit in (("knob", "rad"), ("lever", "rad"), ("button", "m")):
                fields.extend(
                    [(f"panel_{kind}_pos", (1,), unit, "panel"), (f"panel_{kind}_vel", (1,), f"{unit}/s", "panel")]
                )
        return {
            key: {"shape": shape, "dtype": "float64", "units": units, "frame": frame}
            for key, shape, units, frame in fields
        }

    def current_instruction(self):
        """Return the action now requested, retaining the last after completion."""
        if self.task_state is None:
            return None
        steps = self.task_state["steps"]
        return INSTRUCTIONS[steps[min(self._completed_steps, len(steps) - 1)]]

    def knob_grasp_frame(self):
        """Return the world-space grasp centre, axes and half extents of the full knob handle."""
        model, data = self.sim.model._model, self.sim.data._data
        site = self.panel_knob_grasp_site_id
        return data.site_xpos[site], data.site_xmat[site].reshape(3, 3), model.site_size[site]

    def privileged_keypoints(self):
        """World-space interaction points and the free panel pose for oracle use."""
        model, data = self.sim.model._model, self.sim.data._data
        points = {}
        normal = data.xaxis[self.panel_joint_ids["button"]]
        for kind in ("button", "lever", "knob"):
            if kind == "knob":
                centre, rotation, size = self.knob_grasp_frame()
            else:
                geom_id = self.panel_control_geom_ids[kind]
                centre = data.geom_xpos[geom_id]
                rotation = data.geom_xmat[geom_id].reshape(3, 3)
                size = model.geom_size[geom_id]
            axis = rotation[:, 2]
            half_length = size[2 if kind == "button" else 1]
            ends = [centre - half_length * axis, centre + half_length * axis]
            if kind == "lever":
                pivot = data.xanchor[self.panel_joint_ids[kind]]
                point = max(ends, key=lambda end: np.linalg.norm(end - pivot))
            else:
                point = max(ends, key=lambda end: np.dot(end, normal))
            points[kind] = point.tolist()
        return {
            "panel_pos_m": data.xpos[self.panel_body_id].tolist(),
            "panel_quat_wxyz": data.xquat[self.panel_body_id].tolist(),
            "keypoints": points,
        }

    def get_policy_task_context(self):
        steps = [] if self.task_state is None else self.task_state["steps"]
        return {
            "task_type": TASK_TYPE,
            "version": TASK_VERSION,
            "scoreable": False,
            "success_defined": bool(steps),
            "instruction": self.current_instruction(),
            "steps": list(steps),
            "current_step_index": self._completed_steps,
            "controls_initial": None if self.task_state is None else deepcopy(self.task_state["controls"]),
            "panel_xy_m": self.panel_xy_m.tolist(),
            "panel_yaw_rad": self.panel_yaw_rad,
            "knob_range_rad": [0.0, self.KNOB_RANGE_RAD],
            "lever_range_rad": [-np.pi / 6, np.pi / 6],
            "button_range_m": [-0.004, 0.0],
            "geometry_profile": self.geometry_profile["profile_id"],
        }

    def _get_task_metrics(self):
        if self.task_state is None:
            return {"success": {"defined": False, "passed": False}}
        return {
            "success": {"passed": bool(self._success), "subconditions": deepcopy(self._conditions)},
            "completed_steps": self._completed_steps,
            "step_results": deepcopy(self._step_results),
            "violation": deepcopy(self._violation),
            "task_rule_violation": self._violation is not None,
            "current_step_index": self._completed_steps,
        }


register_task(
    TASK_TYPE,
    TaskDefinition(
        env_factory=PanelOperation,
        normalize_state=validate_state,
        env_kwargs=lambda state: {"task_state": state},
        describe=lambda state: {
            "task_id": TASK_TYPE + "." + PAIR_BY_STEPS.get(tuple(state["steps"]), "-".join(state["steps"])),
            "instruction": INSTRUCTIONS[state["steps"][0]],
        },
        fingerprint=lambda state: {key: value for key, value in state.items() if key not in {"state_id", "split"}},
    ),
)
register_state_loader(STATE_SCHEMA, load_states)
