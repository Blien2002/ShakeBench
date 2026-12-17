"""Privileged, static-table ring stacking oracle using smooth OSC actions."""

import numpy as np

from shakebench.oracles.ordinary.base import ShakeBenchOracle
from shakebench.oracles.ordinary.control import DEADBAND_CONTROL as CONTROL_PROFILE

# Open Panda finger mesh reaches about 0.055 m from the EEF in XY; keep a small clearance.
OPEN_FINGER_SWEEP_RADIUS_M = 0.06


# Oracle parameters (SI units unless the name specifies otherwise).
NEAR_PEG_LIFT_M = 0.21
NEAR_PEG_DISTANCE_M = 0.1
FAR_PEG_LIFT_M = 0.12
APPROACH_HEIGHT_M = 0.06
APPROACH_SPEED_MPS = 0.41
APPROACH_ACCEL_MPS2 = 1.02
PATH_RESPONSE_SCALE = 0.2
GRASP_HEIGHT_OFFSET_M = 0.003
DESCEND_SPEED_MPS = 0.18
DESCEND_ACCEL_MPS2 = 0.3
DESCEND_TOLERANCE_M = 0.005
CLOSE_STEPS = 5
PEG_TRANSIT_HEIGHT_M = 0.22
PEG_RELEASE_HEIGHT_M = 0.177
CARRY_SPEED_MPS = 0.48
CARRY_ACCEL_MPS2 = 0.93
MIN_LIFT_M = 0.08
ALIGN_SPEED_MPS = 0.12
ALIGN_ACCEL_MPS2 = 0.3
OPEN_STEPS = 4
RETREAT_HEIGHT_M = 0.23
RETREAT_SPEED_MPS = 0.39
RETREAT_ACCEL_MPS2 = 0.93
SETTLE_STEPS = 20


class RingStackOracle(ShakeBenchOracle):
    """Grasp each ring wall, lift over the peg cap, align and release in order."""

    control_profile = CONTROL_PROFILE

    def _run(self):
        env = self.env
        rings = env.get_policy_task_context()["rings"]
        for index, (name, spec) in enumerate(rings.items()):
            body = env.ring_body_ids[name]
            start = env.sim.data.xpos[body].copy()
            peg = env.sim.data.xpos[env.peg_body_id].copy()
            radial = self.orientation[:, 0].copy()
            radial[2] = 0
            eef = env.sim.data.site_xpos[self.site]
            if name == "small":
                # Center the entering pad in the hole; keep the blue ring grasp unchanged.
                pad_names = env.robots[0].gripper["right"].important_geoms
                candidates = [
                    np.r_[eef[:2] - env.sim.data.geom_xpos[env.sim.model.geom_name2id(pad_names[key][0]), :2], 0]
                    for key in ("left_fingerpad", "right_fingerpad")
                ]
            else:
                radius = (spec["outer_radius"] + spec["inner_radius"]) / 2
                candidates = [side * radial * radius for side in (-1, 1)]
                neighbor = env.sim.data.xpos[env.ring_body_ids["small"]]
                clear = [
                    candidate
                    for candidate in candidates
                    if np.linalg.norm(start[:2] + candidate[:2] - neighbor[:2])
                    >= rings["small"]["outer_radius"] + OPEN_FINGER_SWEEP_RADIUS_M
                ]
                candidates = clear or candidates
            offset = min(candidates, key=lambda candidate: np.linalg.norm(start[:2] + candidate[:2] - eef[:2]))
            grasp = start + offset
            lift = NEAR_PEG_LIFT_M if np.linalg.norm(start[:2] - peg[:2]) < NEAR_PEG_DISTANCE_M else FAR_PEG_LIFT_M

            self.phase = "approach"
            yield from self._follow(
                [grasp + [0, 0, APPROACH_HEIGHT_M]],
                -1,
                speed=APPROACH_SPEED_MPS,
                acceleration=APPROACH_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                return
            self.phase = "descend"
            yield from self._follow(
                [grasp + [0, 0, GRASP_HEIGHT_OFFSET_M]],
                -1,
                speed=DESCEND_SPEED_MPS,
                acceleration=DESCEND_ACCEL_MPS2,
                position_tolerance=DESCEND_TOLERANCE_M,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                return
            self.phase = "grasp"
            yield from self._hold(1, CLOSE_STEPS)

            offset = env.sim.data.xpos[body].copy() - env.sim.data.site_xpos[self.site]
            peg = env.sim.data.xpos[env.peg_body_id].copy()
            self.phase = "carry"
            yield from self._follow(
                [
                    grasp + [0, 0, lift],
                    peg + [0, 0, PEG_TRANSIT_HEIGHT_M] - offset,
                    peg + [0, 0, PEG_RELEASE_HEIGHT_M] - offset,
                ],
                1,
                speed=CARRY_SPEED_MPS,
                acceleration=CARRY_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                return
            if env.sim.data.xpos[body][2] < start[2] + MIN_LIFT_M:
                self.abort_requested = True
                return

            # The ring can slide in the pads during transit; center its measured pose before opening.
            offset = env.sim.data.xpos[body].copy() - env.sim.data.site_xpos[self.site]
            peg = env.sim.data.xpos[env.peg_body_id].copy()
            self.phase = "align"
            yield from self._follow(
                [peg + [0, 0, PEG_RELEASE_HEIGHT_M] - offset],
                1,
                speed=ALIGN_SPEED_MPS,
                acceleration=ALIGN_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                return

            self.phase = "release"
            yield from self._hold(-1, OPEN_STEPS)
            self.phase = "retreat"
            yield from self._follow(
                [peg + [0, 0, RETREAT_HEIGHT_M] - offset],
                -1,
                speed=RETREAT_SPEED_MPS,
                acceleration=RETREAT_ACCEL_MPS2,
                response_scale=PATH_RESPONSE_SCALE,
            )
            if self.abort_requested:
                return

            self.phase = "settle"
            for _ in range(SETTLE_STEPS):
                if env.get_metrics()["success"]["stage"] == index + 1:
                    break
                yield from self._hold(-1, 1)
            if env.get_metrics()["success"]["stage"] != index + 1:
                self.abort_requested = True
                return
        self.phase = "done"
