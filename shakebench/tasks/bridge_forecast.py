"""Contact-gated, full-scene CPU no-operation shadow for StackBridge only.

No candidate action, action rollout, or contact-time forecast API is exposed.
The hold baseline is zero new OSC increments, retaining the last grip command.
"""

from copy import deepcopy

import mujoco
import numpy as np


class BridgeNoOpForecast:
    """Cache one forecast epoch; any relevant robot contact invalidates all of it."""

    def __init__(self, env, horizon_steps=6):
        if type(horizon_steps) is not int or horizon_steps <= 0:
            raise ValueError("positive forecast horizon required")
        self.env, self.horizon_steps = env, horizon_steps
        self.shadow = None
        self.epoch = 0
        self._frames = None
        self.invalid_reason = "not_anchored"
        self.anchor_time = None

    def invalidate(self, reason):
        self._frames = None
        self.invalid_reason = reason

    @property
    def frames(self):
        if self.env.robot_touching_scene():
            self.invalidate("robot_scene_contact")
        if self._frames and self.env.sim.data.time >= self._frames[-1]["time_s"] - 1e-9:
            self.invalidate("horizon_expired")
        return deepcopy(self._frames)

    def reanchor(self, *, reset=False):
        env = self.env
        if env.robot_touching_scene() or (not reset and not env.separated()):
            self.invalidate("release_not_separated")
            return False
        if self.shadow is None:
            from shakebench.environments.stack_bridge import StackBridge

            self.shadow = StackBridge(
                bridge_state=env.task_state,
                physics_profile=env.physics_profile,
                geometry_profile=env.geometry_profile["profile_id"],
                vibration=env.vibration_config,
                controller_configs=deepcopy(env.bridge_controller_configs),
                imu_mode=env.table_imu_provider.imu.mode,
                horizon=100000,
                ignore_done=True,
            )
        shadow = self.shadow
        source, target = env.sim.model._model, shadow.sim.model._model
        if (source.nq, source.nv, source.ngeom, source.nbody) != (target.nq, target.nv, target.ngeom, target.nbody):
            raise RuntimeError("no-op clone topology mismatch")
        mujoco.mj_copyData(shadow.sim.data._data, target, env.sim.data._data)
        for name in ("cur_time", "timestep", "_physics_step_index"):
            setattr(shadow, name, deepcopy(getattr(env, name)))
        shadow.done = False
        # Controllers retain their own sim references; copy the numerical control state only.
        for side, controller in env.robots[0].part_controllers.items():
            other = shadow.robots[0].part_controllers[side]
            for key, value in vars(controller).items():
                if isinstance(value, (np.ndarray, float, int, bool, str, type(None))):
                    setattr(other, key, deepcopy(value))
        for key in ("current_action",):
            gripper = env.robots[0].gripper["right"]
            if hasattr(gripper, key):
                setattr(shadow.robots[0].gripper["right"], key, deepcopy(getattr(gripper, key)))
        shadow._reset_metrics()
        shadow.last_grip = env.last_grip
        shadow.sim.forward()
        self.anchor_time = float(env.sim.data.time)
        self.epoch += 1
        frames = []
        action = np.r_[np.zeros(6), env.last_grip]
        for _ in range(self.horizon_steps):
            shadow.step(action)
            frames.append(
                {
                    "time_s": float(shadow.sim.data.time),
                    "qpos": shadow.sim.data.qpos.copy(),
                    "poses": {name: shadow.table_pose(name)[0].copy() for name in env.body_ids},
                }
            )
        self._frames = frames
        self.invalid_reason = None
        return True

    def close(self):
        if self.shadow is not None:
            self.shadow.close()
            self.shadow = None
