"""Detached MuJoCo physics and robot influence contacts for passive forecasts."""

import copy
import hashlib
import pickle
from dataclasses import dataclass
from types import SimpleNamespace

import mujoco
import numpy as np
from robosuite.utils.binding_utils import MjSim

from shakebench.models.objects.components import advance_switch
from shakebench.oracles.future.replay import common_replay_prefix
from shakebench.utils.simulation.deck import DeckDriver

CONTACT_TOLERANCE_M = 0.001


def integration_state(model, data):
    """Return every MuJoCo integration field, including history and warmstart."""
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def body_origin_twist(model, data, body):
    """Read current angular/linear velocity at xpos, including the COM offset."""
    twist = np.asarray(data.cvel[body], dtype=float).copy()
    root_com = data.subtree_com[model.body_rootid[body]]
    twist[3:] += np.cross(twist[:3], data.xpos[body] - root_com)
    return twist


def body_descends_from(model, body, root):
    while body:
        if body == root:
            return True
        body = int(model.body_parentid[body])
    return False


class PassiveBinding:
    """Resolve the robot, dynamic scene geometry and actuators for a holding controller."""

    def __init__(self, env):
        model, robot = env.sim.model._model, env.robots[0]
        roots = [model.body(robot.robot_model.root_body).id, model.body(robot.gripper["right"].root_body).id]
        self.robot_bodies = np.array([any(body_descends_from(model, b, r) for r in roots) for b in range(model.nbody)])
        dynamic = np.zeros(model.nbody, dtype=bool)
        for body in range(1, model.nbody):
            dynamic[body] = bool(model.body_dofnum[body]) or dynamic[model.body_parentid[body]]
        self.robot_geoms = self.robot_bodies[model.geom_bodyid]
        self.dynamic_geoms = dynamic[model.geom_bodyid] & ~self.robot_geoms
        self.arm_actuators = np.array(robot._ref_actuators_indexes_dict["right"])
        self.finger_actuators = np.array(robot._ref_actuators_indexes_dict["right_gripper"])
        self.finger_qpos = np.array(robot._ref_gripper_joint_pos_indexes["right"])

    def contact(self, data, tolerance=CONTACT_TOLERANCE_M):
        # MJWarp downloads the canonical pair; the legacy geom1/geom2 fields may be unset.
        pairs = data.contact.geom[: data.ncon]
        valid = (pairs >= 0).all(axis=1)
        if np.any(pairs[valid] >= len(self.robot_geoms)):
            raise ValueError("invalid compiled contact geometry pair")
        a, b = pairs[valid & (data.contact.dist[: data.ncon] <= tolerance)].T
        return bool(
            np.any((self.robot_geoms[a] & self.dynamic_geoms[b]) | (self.robot_geoms[b] & self.dynamic_geoms[a]))
        )


def capture_passive_state(env):
    """Copy native state and controller inputs for a detached passive replay."""
    model = copy.copy(env.sim.model._model)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, env.sim.data._data)
    arm = env.robots[0].part_controllers["right"]
    return SimpleNamespace(
        model=model,
        data=data,
        arm=arm,
        components=env.runtime_spec.components,
        component_state=env._component_state(),
        program=copy.deepcopy(env.deck_driver.trajectory),
        driver_config=copy.deepcopy(env.deck_driver.config),
        role_handles=dict(env.deck_driver.role_handles),
        tick=env._physics_step_index,
        external={
            "controller": copy.deepcopy({key: value for key, value in vars(arm).items() if key != "sim"}),
            "clock": (env.timestep,),
        },
    )


class PassiveWorld:
    """A full CPU world, with one fixed measured OSC goal and unchanged gripper targets."""

    def __init__(self, snapshot, binding):
        self.binding = binding
        self.sim = MjSim(copy.copy(snapshot.model))
        self.model, self.data = self.sim.model._model, self.sim.data._data
        mujoco.mj_copyData(self.data, self.model, snapshot.data)
        # Explicitly detach the controller and all its numeric caches from the source sim.
        self.arm = copy.deepcopy(snapshot.arm, {id(snapshot.arm.sim): self.sim})
        for key, value in snapshot.external["controller"].items():
            setattr(self.arm, key, copy.deepcopy(value))
        self.arm.sim = self.sim
        self.driver = DeckDriver(
            copy.deepcopy(snapshot.program), copy.deepcopy(snapshot.driver_config), body_handles=snapshot.role_handles
        )
        self.driver.bind(self.sim)
        if hasattr(self.driver.trajectory, "bind_clock"):
            self.driver.trajectory.bind_clock(lambda: float(self.data.time))
            self.driver.trajectory._elapsed_override = None
        self.components = snapshot.components
        self.component_state = list(snapshot.component_state)
        self.tick = snapshot.tick
        self.warning_baseline = self.data.warning.number.copy()
        self.arm.new_update = True
        self.arm.set_goal(np.zeros(6))
        if snapshot.external["clock"][0] == 0:
            # No policy command exists at reset: initialize hold from actual finger opening.
            self.data.ctrl[binding.finger_actuators] = self.data.qpos[binding.finger_qpos]
        self.gripper_targets = self.data.ctrl[binding.finger_actuators].copy()

    def step(self):
        """Advance one native substep; reject any robot influence before publishing it."""
        self.driver.pre_physics_step(float(self.data.time))
        self.sim.step1()
        if self.binding.contact(self.data):
            return False
        self.arm.update_origin(
            self.data.site_xpos[self.model.site("robot0_right_center").id].copy(),
            self.data.site_xmat[self.model.site("robot0_right_center").id].reshape(3, 3).copy(),
        )
        self.arm.new_update = True
        torques = self.arm.run_controller()
        ids = self.binding.arm_actuators
        self.data.ctrl[ids] = np.clip(
            torques, self.model.actuator_ctrlrange[ids, 0], self.model.actuator_ctrlrange[ids, 1]
        )
        self.data.ctrl[self.binding.finger_actuators] = self.gripper_targets
        self.sim.step2()
        self.driver.post_integration_refresh(float(self.data.time))
        for index, component in enumerate(self.components):
            q = component.qpos_id
            self.component_state[index], self.model.qpos_spring[q] = advance_switch(
                component, self.data.qpos[q], self.component_state[index]
            )
        self.sim.forward()
        self.tick += 1
        if not np.isfinite(integration_state(self.model, self.data)).all():
            raise RuntimeError("nonfinite passive physics")
        if np.any(self.data.warning.number > self.warning_baseline):
            raise RuntimeError("MuJoCo warning in passive physics")
        return not self.binding.contact(self.data)


@dataclass(frozen=True)
class PassiveForecast:
    times: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    source_hash: str
    epoch: int
    stop_reason: str
    replay_position_error_m: float = 0.0
    replay_rotation_error_rad: float = 0.0
    rejected_replay_position_error_m: float = 0.0


def passive_source_hash(env):
    """Fingerprint native integration, control, clock, sensor and scoring state around CPU replay."""
    model, data = env.sim.model._model, env.sim.data._data
    digest = hashlib.sha256(integration_state(model, data).tobytes())
    robot = env.robots[0]
    controller = {k: v for k, v in vars(robot.part_controllers["right"]).items() if k != "sim"}
    for value in (
        controller,
        robot.gripper["right"].current_action,
        env._physics_step_index,
        env.timestep,
        env.deck_driver.trajectory,
        env.deck_driver.config,
        env.rng.bit_generator.state,
        env.table_imu_provider,
        env.get_metrics(),
        env._component_state(),
        model.qpos_spring,
    ):
        digest.update(pickle.dumps(value, protocol=5))
    return digest.hexdigest()


def certified_cpu_forecast(env, binding, steps, epoch):
    """Replay a detached achieved-pose hold twice and return its common valid prefix."""
    snapshot = capture_passive_state(env)
    source = passive_source_hash(env)

    def replay():
        world = PassiveWorld(snapshot, binding)
        frames = []
        reason = "horizon"
        for step in range(steps + 1):
            if step and not all(world.step() for _ in range(env._control_steps)):
                reason = "robot_influence"
                break
            d, ids = world.data, binding.body_ids
            frames.append(
                (d.time, d.xpos[ids].copy(), d.xmat[ids].reshape(-1, 3, 3).copy(), d.qpos.copy(), d.qvel.copy())
            )
        return PassiveForecast(*(np.asarray(x) for x in zip(*frames)), source, epoch, reason)

    try:
        return common_replay_prefix(replay(), replay())
    finally:
        if passive_source_hash(env) != source:
            raise RuntimeError("CPU passive replay changed live state")
