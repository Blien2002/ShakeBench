"""Native mechanics and unchanged Wine success predicate for the exact C945 compiled model."""

import json
from types import SimpleNamespace

import mujoco
import numpy as np
from robosuite.controllers.parts.arm.osc import OperationalSpaceController
from robosuite.utils.binding_utils import MjSim

from shakebench.physics.profile import resolve_physics_profile
from shakebench.tasks.wine_c945 import CONFIG, ROOT, collision_points, load_model, roles
from shakebench.tasks.wine_c945_geometry import CollisionSupport, analytic_departure_reason


class CompiledWineEnv:
    def __init__(self, variant, packet, location):
        self.variant = variant
        self.m = load_model(variant)
        self.sim = MjSim(self.m)
        self.d = self.sim.data._data
        for f, v in packet.items():
            if hasattr(self.d, f):
                getattr(self.d, f)[:] = v
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        r = roles(self.m)
        self.roles = r
        self.bottle_body_id = r["bottle"]
        self.rack_body_id = r["rack"]
        self.worktable_body_name = self.m.body(r["table_body"]).name
        self.bottle_geom_ids = set(r["bottle_geoms"])
        self.robot_geom_ids = set(r["robot_geoms"])
        self.rack_geom_names = [self.m.geom(g).name for g in r["rack_geoms"]]
        self.bottle_points = collision_points(self.m, r["bottle"], r["bottle_geoms"])
        self.arena = SimpleNamespace(table_half_size=self.m.geom_size[r["table_geom"]].copy())
        self.control_freq = 20
        self.physics_profile = resolve_physics_profile("official")
        self.deck_driver = SimpleNamespace(trajectory=SimpleNamespace(level_scale=0.0))
        top, R = self.table()
        self.task_state = {
            "task": {"task_type": "wine_rack", "version": 10},
            "location": location,
            "bottle_variant": variant,
            "object_xy_m": (R.T @ (self.d.xpos[r["bottle"]] - top))[:2].tolist(),
        }
        self.slot_support_ids = {
            s: {
                rail: {g for g in r["rack_geoms"] if self.m.geom(g).name.startswith(f"wine_rack_{s}_{rail}_")}
                for rail in ["body", "neck"]
            }
            for s in ["left", "right"]
        }
        assert all(len(ids) == 20 for s in self.slot_support_ids.values() for ids in s.values())
        joints = [self.m.joint(f"robot0_joint{i}").id for i in range(1, 8)]
        qids = self.m.jnt_qposadr[joints]
        vids = self.m.jnt_dofadr[joints]
        self.arm_act = np.asarray(
            [next(i for i in range(self.m.nu) if self.m.actuator_trnid[i, 0] == j) for j in joints]
        )
        finger_j = [self.m.joint(f"gripper0_right_finger_joint{i}").id for i in [1, 2]]
        self.finger_q = self.m.jnt_qposadr[finger_j]
        self.finger_v = self.m.jnt_dofadr[finger_j]
        self.finger_act = np.asarray(
            [next(i for i in range(self.m.nu) if self.m.actuator_trnid[i, 0] == j) for j in finger_j]
        )
        self.arm_q = qids
        self.arm_v = vids
        self.grip = np.zeros(2)
        self._success = False
        self._candidate_since = None
        self._conditions = {}
        self.robots = [
            SimpleNamespace(
                eef_site_id={"right": self.m.site("gripper0_right_grip_site").id},
                _ref_joint_pos_indexes=qids,
                _ref_joint_vel_indexes=vids,
                _ref_gripper_joint_pos_indexes={"right": self.finger_q},
                robot_model=SimpleNamespace(
                    joints=[self.m.joint(j).name for j in joints],
                    root_body="robot0_base",
                    contact_geoms=[
                        self.m.geom(g).name for g in r["robot_geoms"] if self.m.geom(g).name.startswith("robot0_")
                    ],
                ),
                part_controllers={},
            )
        ]
        self.controller = None
        self.fatal = None
        self.unsafe_contact_observed = False
        self.peak_ncon = 0
        self.peak_nefc = 0
        self.warning_baseline = np.asarray(self.d.warning.number).copy()
        self.shapes = [CollisionSupport(self.m, r[k], r[k + "_geoms"]) for k in ["bottle", "rack"]]
        self.score()

    def table(self):
        g = self.roles["table_geom"]
        R = self.d.geom_xmat[g].reshape(3, 3)
        return self.d.geom_xpos[g] + R @ np.r_[0.0, 0.0, self.m.geom_size[g, 2]], R

    def initialize_controller(self):
        cfg = json.loads((ROOT / "OSC_CONFIG.json").read_text())
        cfg.pop("type")
        cfg.pop("interpolation")
        cfg.pop("ramp_ratio")
        joints = [self.m.joint(f"robot0_joint{i}").id for i in range(1, 8)]
        self.controller = OperationalSpaceController(
            self.sim,
            "gripper0_right_grip_site",
            {"joints": joints, "qpos": self.arm_q, "qvel": self.arm_v},
            tuple(self.m.actuator_ctrlrange[self.arm_act].T),
            policy_freq=20,
            lite_physics=True,
            naming_prefix="robot0_",
            part_name="right",
            **cfg,
        )
        sid = self.m.site("robot0_right_center").id
        self.controller.update_origin(self.d.site_xpos[sid].copy(), self.d.site_xmat[sid].reshape(3, 3).copy())
        self.controller.update_initial_joints(self.d.qpos[self.arm_q].copy())
        self.robots[0].part_controllers["right"] = self.controller
        self.controller.new_update = True
        self.controller.set_goal(np.zeros(6))

    def settle(self):
        """Existing0.5s fixed-arm settle, qvel/warmstart reset, then1s controlled native quiet."""
        ids = np.r_[self.arm_q, self.finger_q]
        vids = np.r_[self.arm_v, self.finger_v]
        fixed = self.d.qpos[ids].copy()
        for _ in range(round(0.5 / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            self.d.qpos[ids] = fixed
            self.d.qvel[vids] = 0.0
        self.d.qvel[:] = 0.0
        self.d.qacc_warmstart[:] = 0.0
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.initialize_controller()
        for _ in range(20):
            self.step(np.r_[np.zeros(6), -1.0])
        self._success = False
        self._candidate_since = None
        self.score()

    def step(self, action):
        assert action.shape == (7,) and np.isfinite(action).all()
        self.controller.new_update = True
        self.controller.set_goal(action[:6])
        self.grip = np.clip(self.grip + np.array([-1.0, 1.0]) * 0.2 * np.sign(action[6]), -1.0, 1.0)
        ranges = self.m.actuator_ctrlrange[self.finger_act]
        targets = ranges.mean(axis=1) + (ranges[:, 1] - ranges[:, 0]) * 0.5 * self.grip
        for _ in range(round(0.05 / self.m.opt.timestep)):
            mujoco.mj_step1(self.m, self.d)
            self.controller.new_update = True
            torque = self.controller.run_controller()
            self.d.ctrl[self.arm_act] = np.clip(torque, *self.m.actuator_ctrlrange[self.arm_act].T)
            self.d.ctrl[self.finger_act] = targets
            mujoco.mj_step2(self.m, self.d)
            mujoco.mj_forward(self.m, self.d)
            self.score()
            self.monitor()
            if self.fatal:
                break

    def score(self):
        R = self.d.xmat[self.rack_body_id].reshape(3, 3)
        B = self.d.xmat[self.bottle_body_id].reshape(3, 3)
        p = (self.bottle_points @ B.T + self.d.xpos[self.bottle_body_id] - self.d.xpos[self.rack_body_id]) @ R
        p[:, 1] -= CONFIG["physics"]["rack"]["slots"][self.task_state["location"]]
        lo = np.array([-0.15, -0.046, 0.020])
        hi = np.array([0.15, 0.046, 0.125 + (0.015 if self.variant == "bottled_water_16" else 0.0)])
        forces = {"body": 0.0, "neck": 0.0}
        released = True
        f = np.zeros(6)
        for i, c in enumerate(self.d.contact[: self.d.ncon]):
            a, b = map(int, c.geom)
            other = b if a in self.bottle_geom_ids else a if b in self.bottle_geom_ids else None
            if other is None:
                continue
            if other in self.robot_geom_ids and c.dist <= 0.001:
                released = False
            for rail, ids in self.slot_support_ids[self.task_state["location"]].items():
                if other in ids:
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    forces[rail] += max(0.0, float(f[0]))
        self._conditions = {
            "inside_selected_slot": bool(np.all(p >= lo - 0.001) and np.all(p <= hi + 0.001)),
            "aligned": bool((R.T @ B[:, 2])[0] >= np.cos(np.deg2rad(15))),
            "supported": all(x > 0.05 for x in forces.values()),
            "released": released,
        }
        if all(self._conditions.values()):
            if self._candidate_since is None:
                self._candidate_since = float(self.d.time)
            if self.d.time - self._candidate_since >= 0.5 - 1e-12:
                self._success = True
        else:
            self._candidate_since = None

    def get_metrics(self):
        return {"success": {"passed": self._success, "subconditions": dict(self._conditions)}}

    def monitor(self):
        self.peak_ncon = max(self.peak_ncon, int(self.d.ncon))
        self.peak_nefc = max(self.peak_nefc, int(self.d.nefc))
        for name in ["mjWARN_CONTACTFULL", "mjWARN_CNSTRFULL"]:
            value = getattr(mujoco.mjtWarning, name, None)
            if value is not None and self.d.warning[int(value)].number > self.warning_baseline[int(value)]:
                self.fatal = "capacity_warning:" + name
                return
        if not all(np.isfinite(getattr(self.d, k)).all() for k in ["qpos", "qvel", "qacc"]):
            self.fatal = "nonfinite"
            return
        top, T = self.table()
        half = self.m.geom_size[self.roles["table_geom"]]
        for name, shape in zip(["bottle", "rack"], self.shapes):
            body = self.roles[name]
            p = T.T @ (self.d.xpos[body] - top) + np.r_[0.0, 0.0, half[2]]
            R = T.T @ self.d.xmat[body].reshape(3, 3)
            why = analytic_departure_reason(shape, R, p, half, 0.0001)
            if why:
                self.fatal = name + "_departure:" + why
        # Intended finger-bottle grasp contact is not passive WM invalidity.
        for c in self.d.contact[: self.d.ncon]:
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

    def coverage(self):
        top, T = self.table()
        axis = T.T @ self.d.xmat[self.bottle_body_id].reshape(3, 3)[:, 2]
        tilt = float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1))))
        rackcontact = False
        for c in self.d.contact[: self.d.ncon]:
            a, b = map(int, c.geom)
            if c.dist <= 0 and (
                (a in self.bottle_geom_ids and b in self.roles["rack_geoms"])
                or (b in self.bottle_geom_ids and a in self.roles["rack_geoms"])
            ):
                rackcontact = True
        return {
            "tilt_deg": tilt,
            "actual_COM_height_mm": float((T.T @ (self.d.xipos[self.bottle_body_id] - top))[2] * 1000),
            "rack_contact": rackcontact,
            "native_subconditions": dict(self._conditions),
        }
