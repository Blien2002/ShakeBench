"""Shared Panda scene, vibration and sensor lifecycle for ShakeBench tasks."""

import xml.etree.ElementTree as ET
from collections.abc import Mapping

import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.models.tasks import ManipulationTask

from shakebench.environments.runtime import WorktableRuntime
from shakebench.models import xml_path_completion
from shakebench.models.arenas import ShakeBenchArena
from shakebench.utils.sensing.privilege import assert_policy_observation_is_clean
from shakebench.utils.sensing.providers import POLICY_FIELD_CONTRACT, TableIMUProvider
from shakebench.utils.simulation.deck import DeckDriver
from shakebench.utils.simulation.geometry import (
    DEFAULT_GEOMETRY_PROFILE,
    geometry_scene_path,
    load_geometry_profile,
    worktable_mount,
)
from shakebench.utils.simulation.physics import resolve_physics_profile
from shakebench.utils.simulation.scene import DECK_VISUAL_BODY_NAME, configure_scene_rendering
from shakebench.utils.vibration.calibration import build_vibration_program


class ShakeBenchEnv(WorktableRuntime):
    """Template lifecycle for tasks assembled on the shared moving worktable.

    Subclasses validate their task state and initialize task-specific fields
    before calling this constructor: eager construction calls reset(). They
    implement scene assembly, placement/settling, metric reset and sampling,
    _get_task_metrics(), and get_policy_task_context(). Optional hooks extend model
    contacts, compiled references, robot starts and policy observations.

    A supplied deck_driver owns trajectory configuration instead of vibration;
    a supplied table_imu_provider owns IMU mode, seed and mount configuration.

    Placement owns deterministic-reset and settling semantics. Sensor reset
    follows placement; metric reset follows sensor reset. Protocol warmup
    remains owned by the rollout runtime. Metric and IMU callbacks stay
    separate so existing collection and device replay callers can use them.
    """

    _unregistered_env = True
    # Some migrated tasks intentionally retain the pre-update robot reset cache.
    _refresh_robot_state_on_reset = True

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
        deck_driver=None,
        table_imu_provider=None,
        use_object_obs=True,
        controller_configs=None,
        **kwargs,
    ):
        self.task_state = task_state
        self.use_object_obs = use_object_obs
        self.physics_profile = resolve_physics_profile(physics_profile)
        self.geometry_profile = load_geometry_profile(geometry_profile)
        self.worktable_mount = worktable_mount(geometry_profile)
        self.scene_path = geometry_scene_path(geometry_profile)
        state = {} if task_state is None else task_state
        seed = kwargs.setdefault("seed", state.get("excitation_seed", 17))
        # Task-owned components retain their trajectory, mount and sensor configuration.
        if deck_driver is not None and vibration is not None:
            raise ValueError("deck_driver cannot be combined with vibration")
        self.table_imu_provider = (
            table_imu_provider
            if table_imu_provider is not None
            else TableIMUProvider(
                seed=state.get("imu_seed", seed) if imu_seed is None else imu_seed,
                imu_mode=imu_mode,
            )
        )
        self.deck_driver = (
            deck_driver
            if deck_driver is not None
            else DeckDriver(
                trajectory=build_vibration_program(
                    vibration
                    if vibration is not None
                    else {
                        "mode": "multisine_v1",
                        "gamma": 0.0,
                        "seed": state.get("excitation_seed", 17 if seed is None else seed),
                        "t0_s": state.get("t0_s", 0.0),
                    }
                ),
                config=self.physics_profile.deck_driver_config(),
                body_handles={"isolated_worktable": "worktable", "deck_visual": DECK_VISUAL_BODY_NAME},
                required_roles=("isolated_worktable", "deck_visual"),
            )
        )
        self._success = False
        eager = kwargs.pop("load_model_on_init", True)
        if kwargs.pop("control_freq", 20) != 20:
            raise ValueError(f"{type(self).__name__} requires control_freq=20")
        timestep = kwargs.pop("model_timestep", self.physics_profile.model_timestep_s)
        if timestep is not None and not np.isclose(
            float(timestep), self.physics_profile.model_timestep_s, rtol=0.0, atol=1e-14
        ):
            raise ValueError("model_timestep must equal the selected physics profile timestep")
        if kwargs.pop("base_types", "default") not in ("default", self.geometry_profile["mount_type"]):
            raise ValueError("base_types conflicts with the selected geometry profile")
        for key, value in {
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "initialization_noise": None,
            "hard_reset": False,
        }.items():
            kwargs.setdefault(key, value)
        super().__init__(
            robots=robots,
            controller_configs=controller_configs or load_composite_controller_config(robot="Panda"),
            base_types=self.geometry_profile["mount_type"],
            control_freq=20,
            model_timestep=self.physics_profile.model_timestep_s,
            load_model_on_init=False,
            **kwargs,
        )
        self.set_xml_processor(self.physics_profile.process_xml)
        self.deck_driver.install(self)
        self._install_task_hooks()
        self.load_model_on_init = eager
        if eager:
            try:
                self.reset()
            except BaseException:
                self.close()
                raise

    def _check_robot_configuration(self, robots):
        requested = list(robots) if isinstance(robots, (list, tuple)) else [robots]
        if requested != ["Panda"]:
            raise ValueError(f"{type(self).__name__} supports exactly one Panda")

    def _install_task_hooks(self):
        """Install once, after the deck callbacks and before model compilation."""
        self.add_post_physics_step_hook(self._record_post_physics_metrics)
        self.add_post_physics_step_hook(self._update_phase05_provider)

    def _robot_initial_qpos(self):
        return self.geometry_profile["initial_joint_qpos_rad"]

    def _arena_kwargs(self):
        """Return task-specific arena options before shared scene assembly."""
        return {}

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0]
        robot.init_qpos = np.asarray(self._robot_initial_qpos())
        robot.robot_model.set_base_xpos(self.geometry_profile["robot_base_pos_m"])
        self.robot_base_body_name = robot.robot_model.root_body
        self.gripper_body_name = robot.robot_model.eef_name["right"]
        if type(robot.gripper["right"]).__name__ != "PandaGripper":
            raise ValueError(f"{type(self).__name__} requires PandaGripper")
        arena_kwargs = {
            "table_offset": self.geometry_profile["table_top_pos_m"],
            "isolator_config": self.physics_profile.isolator_config(),
            "worktable_mount": self.worktable_mount,
            "scene_config": self.scene_path,
        }
        arena_kwargs.update(self._arena_kwargs())
        self.arena = ShakeBenchArena(**arena_kwargs)
        self.worktable_body_name = self.arena.worktable_body_name
        support = (
            ET.parse(xml_path_completion(self.geometry_profile["robot_support_mjcf"]))
            .getroot()
            .find("./worldbody/body[@name='robot_support']")
        )
        if support is None:
            raise ValueError("robot support MJCF must contain a worldbody/robot_support body")
        self.arena.worldbody.append(support)
        objects = self._build_task_scene()
        self.model = ManipulationTask(self.arena, [robot.robot_model], objects)
        configure_scene_rendering(self.model.root, self.arena.scene_config)
        self._configure_task_model()

    def _build_task_scene(self):
        """Use shakebench_objects factories; return task objects to merge into the scene."""
        raise NotImplementedError

    def _configure_task_model(self):
        """Configure task contacts after the robot, arena and objects are merged."""

    def _setup_references(self):
        super()._setup_references()
        self._setup_task_references()

    def _setup_task_references(self):
        """Bind task indices on every reset, including model rebuilds."""

    def _reset_internal(self):
        self._last_physics_sample = None
        self._runtime_spec_model = None
        super()._reset_internal()
        self._reset_task_state()
        self.sim.forward()
        if self._refresh_robot_state_on_reset:
            self.update_state()
        self.deck_driver.reset_trace()
        self.table_imu_provider.reset(self.sim, timestamp_s=float(self.sim.data.time))
        self._success = False
        self._sample_warning_baseline = self.sim.data._data.warning.number.copy()
        self._reset_task_metrics()

    def _reset_task_state(self):
        """Initialize task dynamics and settle before the sensor/metric clocks start."""
        raise NotImplementedError

    def _reset_task_metrics(self):
        """Reset task history and, when required, score the initial physical state."""
        raise NotImplementedError

    def _record_post_physics_metrics(self, sample_time_s, policy_step=False):
        """Capture native solver results and run the shared task scoring path."""
        plan = self.runtime_spec.sampling
        tick = round(sample_time_s / self.sim.model.opt.timestep)
        if tick % plan.period_steps and not policy_step:
            return
        self.consume_physics_sample(self.capture_physics_sample(sample_time_s), policy_step=policy_step)

    def _score_sample(self, sample, policy_step=False):
        """Update task history using backend-independent solver samples."""
        raise NotImplementedError

    @property
    def runtime_spec(self):
        if getattr(self, "_runtime_spec_model", None) is not self.sim.model._model:
            self._runtime_spec = self._make_runtime_spec()
            self._runtime_spec_model = self.sim.model._model
        return self._runtime_spec

    def _make_runtime_spec(self):
        raise NotImplementedError("task must declare its sampling and physical configuration")

    def _runtime_spec_for(
        self,
        primary_body,
        object_geoms,
        *,
        bodies=(),
        sites=(),
        geoms=(),
        period_steps=1,
        contact_rules=(),
        geom_solref=(),
        components=(),
        support_geoms=None,
        contact_capacity=128,
        constraint_capacity=512,
    ):
        from shakebench.utils.simulation.sampling import SamplingPlan, TaskRuntimeSpec

        model = self.sim.model._model
        common = [
            self.robot_base_body_name,
            self.gripper_body_name,
            self.worktable_body_name,
            self.deck_driver.config.deck_body_name,
            self.deck_driver.config.driver_body_name,
        ]
        body_ids = set(bodies) | {model.body(n).id for n in common} | {primary_body}
        body_ids.update(map(int, model.geom_bodyid[list(object_geoms)]))
        site_ids = set(sites) | {self.robots[0].eef_site_id["right"]}
        geom_ids = set(geoms) | set(object_geoms)
        body_ids.update(map(int, model.geom_bodyid[list(geom_ids)]))
        return TaskRuntimeSpec(
            SamplingPlan(tuple(body_ids), tuple(site_ids), tuple(geom_ids), (), period_steps),
            primary_body,
            tuple(sorted(object_geoms)),
            tuple(contact_rules),
            tuple(geom_solref),
            tuple(components),
            (model.geom("table_collision").id,) if support_geoms is None else tuple(support_geoms),
            contact_capacity,
            constraint_capacity,
        )

    def capture_physics_sample(self, time_s=None):
        from shakebench.utils.simulation.sampling import capture_sample

        return capture_sample(
            self.sim.model._model,
            self.sim.data._data,
            self.runtime_spec.sampling,
            time_s=time_s,
            components=self._component_state(),
            warning_baseline=getattr(self, "_sample_warning_baseline", None),
        )

    def _component_state(self):
        return ()

    def _restore_component_state(self, states):
        if len(states):
            raise ValueError("task has no mechanical components")

    def sync_device_visuals(self):
        """Update appearance after device state and component history are delivered."""

    def consume_physics_sample(self, sample, *, policy_step=False):
        """The single CPU/GPU scoring entry point; samples are consumed in time order."""
        previous = getattr(self, "_last_physics_sample", None)
        if previous is not None and sample.time < previous.time - 1e-12:
            raise ValueError("task samples must be chronological; reset before replay")
        self._last_physics_sample = sample
        self._score_sample(sample, policy_step=policy_step)

    def device_batch_xml(self):
        return self.sim.model.get_xml()

    def device_observation(self):
        return self._get_observations(force_update=True)

    def step(self, action):
        self._before_task_action(action)
        return super().step(action)

    def _before_task_action(self, action):
        """Capture task-specific action state before the common simulation step."""

    def _update_phase05_provider(self, sample_time_s, policy_step=False):
        self.table_imu_provider.on_physics_sample(self.sim, sample_time_s, policy_step=policy_step)

    def _update_imu_provider(self, sample_time_s, policy_step=False):
        """Public sampling alias retained for CPU and device rollout callers."""
        self._update_phase05_provider(sample_time_s, policy_step=policy_step)

    def _get_observations(self, force_update=False):
        observations = super()._get_observations(force_update=force_update)
        observations.update(self.table_imu_provider.observation(self.sim))
        observations.update(self._get_task_observations())
        assert_policy_observation_is_clean(observations)
        self._validate_observation_contract(observations)
        return observations

    def _validate_observation_contract(self, observations):
        """Reject missing or malformed declared policy fields at their source."""
        for key, spec in self.observation_contract().items():
            if key not in observations:
                raise ValueError(f"missing declared policy observation: {key}")
            value = np.asarray(observations[key])
            if value.shape != tuple(spec["shape"]) or value.dtype != np.dtype(spec["dtype"]):
                raise ValueError(
                    f"policy observation {key} has {value.shape}/{value.dtype}; "
                    f"expected {tuple(spec['shape'])}/{spec['dtype']}"
                )

    def _get_task_observations(self):
        """Return task policy fields, respecting use_object_obs where applicable."""
        return {}

    @property
    def policy_observation_keys(self):
        return tuple(self.observation_contract())

    def observation_contract(self):
        contract = {key: dict(POLICY_FIELD_CONTRACT[key]) for key in self.table_imu_provider.policy_keys}
        for key, shape, units, frame in (
            ("robot0_joint_pos", (7,), "rad", "robot_base"),
            ("robot0_joint_vel", (7,), "rad/s", "robot_base"),
            ("robot0_gripper_qpos", (2,), "m", "gripper"),
            ("robot0_gripper_qvel", (2,), "m/s", "gripper"),
        ):
            contract[key] = {"shape": shape, "dtype": "float64", "units": units, "frame": frame}
        contract.update(self._task_observation_contract())
        return {
            key: {
                "time": "delayed acquisition window" if key.startswith("table_imu") else "current control step",
                **value,
            }
            for key, value in contract.items()
        }

    def _task_observation_contract(self):
        """Describe the fields supplied by _get_task_observations()."""
        return {}

    def get_policy_task_context(self):
        """Return public task metadata; task state schemas remain task-owned."""
        raise NotImplementedError

    def get_metrics(self, *args, **kwargs):
        """Expose task metrics through the common success contract."""
        metrics = self._get_task_metrics(*args, **kwargs)
        if not isinstance(metrics, Mapping) or not isinstance(metrics.get("success"), Mapping):
            raise ValueError("task metrics must include a success mapping")
        if not isinstance(metrics["success"].get("passed"), (bool, np.bool_)):
            raise ValueError("task metrics success.passed must be boolean")
        return metrics

    def _get_task_metrics(self):
        """Provide task-owned diagnostics and latched success without changing state."""
        raise NotImplementedError

    def _check_success(self):
        return bool(self._success)

    def reward(self, action=None):
        return float(self._check_success())
