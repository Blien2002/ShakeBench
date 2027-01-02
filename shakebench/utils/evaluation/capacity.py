"""Per-world peaks from a fixed action replay on one paired start per task and scenario.

Each row counts contacts, broad-phase collision pairs and constraints. A contact buffer also
bounds collision pairs in MuJoCo Warp. Do not treat a sample maximum as a physical bound.
"""

PEAKS = {
    "cup_trap": (105, 58, 333),
    "edge_rescue": (11, 16, 57),
    "panel_operation": (14, 24, 63),
    "peg_pull": (19, 26, 80),
    "peg_push": (20, 36, 83),
    "pick_place": (8, 9, 47),
    "push_t": (32, 21, 116),
    "rail_return": (63, 104, 217),
    "ring_on_peg": (136, 80, 424),
    "stack_blocks": (20, 13, 83),
    "stack_bridge": (32, 58, 124),
    "upright": (12, 10, 59),
    "wine_rack": (69, 68, 224),
}


def measured_limits(task):
    contacts, pairs, constraints = PEAKS[task]
    return (3 * max(contacts, pairs) + 1) // 2, (3 * constraints + 1) // 2
