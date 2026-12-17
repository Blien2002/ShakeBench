"""Robot input adapters for privileged and public-observation oracles.

Environment geometry stays in world coordinates; public observations stay in
robot-base coordinates. Only the adapter converts command vectors to the OSC
frame, so task geometry and controller coordinates cannot be mixed implicitly.
Neither adapter steps physics or reads evaluator results.
"""

from collections.abc import Mapping

import numpy as np

from shakebench.oracles.policy import OracleInputError


class EnvironmentState:
    """Read live robot proprioception, rebinding references after model rebuilds."""

    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        robot = self.env.robots[0]
        self.site = robot.eef_site_id["right"]
        self.controller = robot.part_controllers["right"]
        self.dt = 1.0 / self.env.control_freq

    def prepare(self, observation, time_s):
        if observation is not None or time_s is not None:
            raise OracleInputError("environment oracles read the bound environment; call action() without arguments")

    @property
    def time_s(self):
        return float(self.env.sim.data.time)

    def position(self):
        return self.env.sim.data.site_xpos[self.site].copy()

    def rotation(self):
        return self.env.sim.data.site_xmat[self.site].reshape(3, 3).copy()

    def opening(self):
        robot = self.env.robots[0]
        fingers = self.env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]]
        return float(fingers[0] - fingers[1])

    def touching_geoms(self, subject_ids, other_ids, *, max_distance=0.001):
        """Return members of other_ids touching the selected subject geometry."""
        data = self.env.sim.data._data
        touched = set()
        for contact in data.contact[: data.ncon]:
            if contact.dist > max_distance:
                continue
            if contact.geom1 in subject_ids and contact.geom2 in other_ids:
                touched.add(contact.geom2)
            elif contact.geom2 in subject_ids and contact.geom1 in other_ids:
                touched.add(contact.geom1)
        return touched

    @property
    def action_scale(self):
        return np.asarray(self.controller.output_max[:6], dtype=float)

    def controller_vectors(self, translation, rotation):
        if self.controller.input_ref_frame == "base":
            transform = self.controller.origin_ori.T
            return transform @ translation, transform @ rotation
        return translation, rotation


class ObservationState:
    """Read only supplied public payloads; no simulator or contact fallback."""

    def __init__(self, *, keys, rate_hz, position_scale, rotation_scale):
        if any(not np.isfinite(value) or value <= 0 for value in (rate_hz, position_scale, rotation_scale)):
            raise OracleInputError("public control rate and action scales must be finite and positive")
        self.keys = tuple(keys)
        self.dt = 1.0 / rate_hz
        self.action_scale = np.r_[np.full(3, position_scale), np.full(3, rotation_scale)]
        self.reset()

    def reset(self):
        self.observation = None
        self.time_s = None

    def prepare(self, observation, time_s):
        if not isinstance(observation, Mapping):
            raise OracleInputError("observation must be a mapping")
        missing = [key for key in self.keys if key not in observation]
        if missing:
            raise OracleInputError("missing observation payload: " + ", ".join(missing))
        timestamp = float(observation.get("episode_time_s", 0.0) if time_s is None else time_s)
        if not np.isfinite(timestamp) or timestamp < 0:
            raise OracleInputError("policy time must be finite and non-negative")
        self.observation = observation
        self.time_s = timestamp

    def _vector(self, key, size):
        if self.observation is None:
            raise OracleInputError("a public observation is required before reading robot state")
        value = np.asarray(self.observation[key], dtype=float)
        if value.shape != (size,) or not np.all(np.isfinite(value)):
            raise OracleInputError(f"{key} must be a finite {size}-vector")
        return value.copy()

    def position(self):
        return self._vector("robot0_eef_pos_robot_base", 3)

    def rotation(self):
        from shakebench.utils.core.rotations import xyzw_to_matrix

        return xyzw_to_matrix(self._vector("robot0_eef_quat_robot_base", 4))

    def opening(self):
        return float(np.sum(np.abs(self._vector("robot0_gripper_state", 4)[:2])))

    @staticmethod
    def controller_vectors(translation, rotation):
        return translation, rotation
