"""Shared scene contacts and compiled references for handheld pedestal tools."""

import xml.etree.ElementTree as ET

import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

from shakebench.models.objects.shakebench_objects import add_ring_pedestal
from shakebench.utils.simulation.sampling import ContactCalibration

TARGET_RADIUS_M = 0.085


class PedestalToolScene:
    """Physics shared by PegPull and PegPush on the moving worktable."""

    def _make_runtime_spec(self):
        finger = (0.004, 1.0)
        model = self.sim.model._model
        objects = self.target_geom_ids | self.tool_geom_ids
        support = (0.002, 1.0)
        goal = model.geom(self.goal_support_geom_name).id
        fingers = {model.geom(n).id for n in self.robots[0].gripper["right"].contact_geoms}
        return self._runtime_spec_for(
            self.peg_body_id if self.tool_body_id is None else self.tool_body_id,
            objects,
            bodies=tuple(b for b in (self.peg_body_id, self.tool_body_id, self.table_body_id) if b is not None),
            contact_rules=(
                ContactCalibration(tuple(objects), tuple(range(model.ngeom)), support),
                # The thin mesh pad chatters at 2 ms in float32, breaking continuous support at rest.
                ContactCalibration(tuple(self.board_geom_ids), (goal,), (0.008, 1.0), require_all=True),
                ContactCalibration(tuple(objects), tuple(fingers), finger),
            ),
            geom_solref=((tuple(objects | {self.table_geom_id}), support),),
            support_geoms=tuple(sorted(self.peg_support_geom_ids)),
        )

    def _add_free_pedestal(self):
        contact = self.physics_profile.pair_attributes(
            float(self.physics_profile.contact["sliding_mu"]["table_object"])
        )
        contact["friction"] = array_to_string(
            [
                float(self.physics_profile.contact["sliding_mu"]["table_object"]),
                self.physics_profile.contact_torsional_mu,
                self.physics_profile.contact_rolling_mu,
            ]
        )
        contact["priority"] = "1"
        self.board_geom_names, self.peg_geom_names = add_ring_pedestal(self.arena.asset, self.arena.worldbody, contact)

    def _configure_task_model(self):
        robot = self.robots[0]
        option = self.model.root.find("option")
        option.set("jacobian", "dense")
        flag = option.find("flag")
        if flag is None:
            flag = ET.SubElement(option, "flag")
        flag.set("multiccd", "enable")
        fingers = robot.gripper["right"].important_geoms
        finger_names = fingers["left_fingerpad"] + fingers["right_fingerpad"]
        for name in self.board_geom_names + self.peg_geom_names + self.tool_geom_names:
            for partner in ["table_collision", *finger_names]:
                finger = partner in finger_names
                ET.SubElement(
                    self.model.contact,
                    "pair",
                    geom1=name,
                    geom2=partner,
                    **self.physics_profile.pair_attributes(
                        float(
                            self.physics_profile.contact["sliding_mu"]["finger_object" if finger else "table_object"]
                        ),
                        finger_contact=finger,
                    ),
                )
        for name in self.tool_geom_names:
            for partner in self.board_geom_names + self.peg_geom_names:
                ET.SubElement(
                    self.model.contact, "pair", geom1=name, geom2=partner, **self.physics_profile.pair_attributes(0.25)
                )
        for board in self.board_geom_names:
            ET.SubElement(
                self.model.contact,
                "pair",
                geom1=board,
                geom2=self.goal_support_geom_name,
                **self.physics_profile.pair_attributes(self.goal_sliding_mu),
            )

    def _setup_task_references(self):
        model = self.sim.model
        self.peg_body_id = model.body_name2id("ring_peg")
        self.tool_body_id = model.body_name2id(self._tool_body_name) if self.tool_geom_names else None
        self.table_body_id = model.body_name2id(self.worktable_body_name)
        self.table_geom_id = model.geom_name2id("table_collision")
        self.peg_support_geom_ids = {self.table_geom_id, model.geom_name2id(self.goal_support_geom_name)}
        for attr, names in (
            ("board_geom_ids", self.board_geom_names),
            ("peg_geom_ids", self.peg_geom_names),
            ("tool_geom_ids", self.tool_geom_names),
        ):
            setattr(self, attr, {model.geom_name2id(n) for n in names})
        self.target_geom_ids = self.board_geom_ids | self.peg_geom_ids
        self.robot_geom_ids = {
            model.geom_name2id(n) for n in model.geom_names if n.startswith(("robot0_", "gripper0_"))
        }

        self._board_geom_id = model.geom_name2id("ring_board_floor_collision")
        mesh = model.geom_dataid[self._board_geom_id]
        start = model.mesh_vertadr[mesh]
        self._board_vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]].copy()

    def _goal_margin(self, sample, table, top, goal_xy):
        """Distance from the outermost projected board vertex to the circular boundary."""
        geom = self._board_geom_id
        rotation = sample.geom_xmat[geom].reshape(3, 3)
        local_xy = (sample.geom_xpos[geom] - top) @ table[:, :2]
        footprint = self._board_vertices @ (rotation.T @ table[:, :2]) + local_xy
        return float(TARGET_RADIUS_M - np.max(np.linalg.norm(footprint - goal_xy, axis=1)))
