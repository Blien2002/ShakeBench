"""Exact C945 two-slot Wine environment for registered collection, using explicit starts."""

from types import SimpleNamespace

import mujoco
import numpy as np

from shakebench.environments.wine_c945_core import CompiledWineEnv
from shakebench.physics.calibration import build_vibration_program
from shakebench.physics.deck import DeckDriver
from shakebench.scene.config import DECK_VISUAL_BODY_NAME
from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE, load_geometry_profile
from shakebench.sensors.providers import TableIMUProvider
from shakebench.tasks.wine_c945 import (
    CONFIG,
    ROOT,
    digest,
    normalize_state,
    rebase_imu_after_quiet,
    request_from_state,
    validate_initial_geometry,
)


class WineC945(CompiledWineEnv):
    """Native implementation of the common Panda environment API; no collection side effects."""

    def __init__(
        self,
        robots="Panda",
        *,
        task_state,
        vibration=None,
        imu_mode="canonical_noisy_v1",
        imu_seed=None,
        horizon=900,
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        physics_profile="official",
        controller_configs=None,
        **kwargs,
    ):
        if robots != "Panda" or physics_profile != "official":
            raise ValueError("Wine C945 requires the original Panda and official physics")
        state = normalize_state(task_state)
        _, _, packet, _ = request_from_state(state)
        super().__init__(state["bottle_variant"], packet, state["location"])
        self.initial_geometry = validate_initial_geometry(self.m, self.d)
        self.task_state = state
        self.request_packet = {k: v.copy() for k, v in packet.items()}
        self.geometry_profile = load_geometry_profile(geometry_profile)
        self._control_steps = 250
        self.action_dim = 7
        self.horizon = horizon
        self.timestep = 0
        self._post_physics_step_hooks = []
        self.reset_settle_duration_s = 0.5
        self.gripper_body_name = "gripper0_right_right_gripper"
        self.robot_base_body_name = "robot0_base"
        self.bottle = SimpleNamespace(root_body="wine_bottle_main")
        self.table_imu_provider = TableIMUProvider(
            seed=state["imu_seed"] if imu_seed is None else imu_seed, imu_mode=imu_mode
        )
        self.program = build_vibration_program(
            vibration or {"mode": "multisine_v1", "gamma": 0.0, "seed": state["excitation_seed"], "t0_s": state["t0_s"]}
        )
        self.deck_driver = DeckDriver(
            trajectory=self.program,
            config=self.physics_profile.deck_driver_config(),
            body_handles={"isolated_worktable": "worktable", "deck_visual": DECK_VISUAL_BODY_NAME},
            required_roles=("isolated_worktable", "deck_visual"),
        )
        self.deck_driver.bind(self.sim)
        robot = self.robots[0]
        robot.pose_in_base_from_name = self._pose_in_base
        robot._ref_gripper_joint_vel_indexes = {"right": self.finger_v}
        robot._ref_actuators_indexes_dict = {"right": self.arm_act, "right_gripper": self.finger_act}
        robot.composite_controller_config = controller_configs or {"OSC": CONFIG["version"]}
        robot.gripper = {
            "right": SimpleNamespace(
                root_body="gripper0_right_right_gripper",
                important_geoms={
                    "left_fingerpad": ["gripper0_right_finger1_pad_collision"],
                    "right_fingerpad": ["gripper0_right_finger2_pad_collision"],
                },
            )
        }
        self.preserve_authored_contacts = True
        self.model_source_sha256 = (
            CONFIG["physics"]["water"]["sha256"]
            if state["bottle_variant"] == "bottled_water_16"
            else CONFIG["physics"]["wine"]["model_sha256"]
        )
        self._metric_time = 0.0
        self._native_tick = 0
        self.initialize_controller()

    def _pose_in_base(self, name):
        b = self.m.body(name).id
        base = self.m.body("robot0_base").id
        B = self.d.xmat[base].reshape(3, 3)
        result = np.eye(4)
        result[:3, :3] = B.T @ self.d.xmat[b].reshape(3, 3)
        result[:3, 3] = B.T @ (self.d.xpos[b] - self.d.xpos[base])
        return result

    def reset(self, *, native_quiet=True):
        for field, value in self.request_packet.items():
            getattr(self.d, field)[:] = value
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        ids = np.r_[self.arm_q, self.finger_q]
        vids = np.r_[self.arm_v, self.finger_v]
        fixed = self.d.qpos[ids].copy()
        self.fatal = None
        self.unsafe_contact_observed = False
        for _ in range(2500):
            mujoco.mj_step(self.m, self.d)
            self.d.qpos[ids] = fixed
            self.d.qvel[vids] = 0.0
            self.monitor()
            if self.fatal:
                raise RuntimeError(self.fatal)
        self.d.qvel[:] = 0.0
        self.d.qacc_warmstart[:] = 0.0
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.initialize_controller()
        self._native_tick = 0
        self.table_imu_provider.reset(self.sim, timestamp_s=0.0)
        self._quiet = True
        if native_quiet:
            for _ in range(20):
                self.step(np.r_[np.zeros(6), -1.0])
        self._quiet = False
        # Change the episode clock only. Keep physical pose/velocities/OSC hold after genuine quiet.
        self.d.time = 0.0
        self._native_tick = 0
        self.timestep = 0
        self._metric_time = 0.0
        self._success = False
        self._candidate_since = None
        self.score()
        if native_quiet:
            rebase_imu_after_quiet(self.table_imu_provider.imu, 1.0)
            self.table_imu_provider._last_physics_time_s = 0.0
            self.table_imu_provider._next_acquisition_time_s = 0.005
        return self._get_observations()

    def step(self, action):
        action = np.asarray(action, float)
        if action.shape != (7,) or not np.isfinite(action).all() or np.any(abs(action) > 1):
            raise ValueError("Finite normalized 7D action required")
        self.controller.new_update = True
        self.controller.set_goal(action[:6])
        self.grip = np.clip(self.grip + np.array([-1.0, 1.0]) * 0.2 * np.sign(action[6]), -1.0, 1.0)
        ranges = self.m.actuator_ctrlrange[self.finger_act]
        targets = ranges.mean(1) + (ranges[:, 1] - ranges[:, 0]) * 0.5 * self.grip
        for _ in range(self._control_steps):
            if not getattr(self, "_quiet", False):
                self.deck_driver.pre_physics_step(float(self.d.time))
            mujoco.mj_step1(self.m, self.d)
            self.controller.new_update = True
            torque = self.controller.run_controller()
            self.d.ctrl[self.arm_act] = np.clip(torque, *self.m.actuator_ctrlrange[self.arm_act].T)
            self.d.ctrl[self.finger_act] = targets
            mujoco.mj_step2(self.m, self.d)
            self._native_tick += 1
            self.d.time = self._native_tick * 0.0002
            if not getattr(self, "_quiet", False):
                self.deck_driver.post_integration_refresh(float(self.d.time))
            mujoco.mj_forward(self.m, self.d)
            self.score()
            self.monitor()
            if self.fatal:
                raise RuntimeError(self.fatal)
            self.table_imu_provider.on_physics_sample(self.sim, float(self.d.time))
        self.timestep += 1
        return self._get_observations(), float(self._success), self.timestep >= self.horizon, self.get_metrics()

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        self.d.time = float(sample_time_s)
        self.score()

    def _get_observations(self, force_update=False):
        return {
            "robot0_joint_pos": self.d.qpos[self.arm_q].copy(),
            "robot0_joint_vel": self.d.qvel[self.arm_v].copy(),
            "robot0_gripper_qpos": self.d.qpos[self.finger_q].copy(),
            "robot0_gripper_qvel": self.d.qvel[self.finger_v].copy(),
            **self.table_imu_provider.observation(),
        }

    def get_policy_task_context(self):
        return {
            "task_type": "wine_rack",
            "version": 11,
            "common_version": CONFIG["version"],
            "common_config_sha256": digest(ROOT / "COMMON_CONFIG.json"),
            "model_sha256": self.model_source_sha256,
            "location": self.task_state["location"],
            "bottle_variant": self.variant,
            "scoreable": False,
            "slot_y_m": CONFIG["physics"]["rack"]["slots"],
            "requested_state": dict(self.task_state),
            "pose_distribution_status": CONFIG["initialization"]["pose_distribution_status"],
            "success_hold_s": 0.5,
            "containment_tolerance_m": 0.001,
            "contacts_retuned": False,
        }

    def observation_contract(self):
        return {"table_imu": self.table_imu_provider.policy_keys, "action_dim": 7, "control_hz": 20}

    @property
    def policy_observation_keys(self):
        return tuple(self._get_observations())

    def close(self):
        self.sim.free()
