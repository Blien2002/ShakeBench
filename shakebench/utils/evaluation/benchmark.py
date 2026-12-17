"""Shared suite selection and equal-variant success rates."""

BENCHMARK_METRIC_ID = "shakebench.variant_equal_success.v1"
BENCHMARK_SCENARIOS = ("S1", "S2", "S3", "S4")

# Successful CPU Future Oracle rollouts on frozen eval states: nearest-rank P90 + 150, rounded up to a multiple of 10.
VARIANT_HORIZON_STEPS = {
    "panel_operation": {
        "panel_operation/button_lever": 360,
        "panel_operation/button_knob": 580,
        "panel_operation/lever_knob": 650,
    },
    "pick_place": {"pick_place/mug": 380, "pick_place/apple": 380, "pick_place/can": 370},
    "ring_on_peg": {"ring_on_peg/default": 540},
    "upright": {
        "upright/mug": 370,
        "upright/wine_bottle": 540,
        "upright/boxed_drink": 390,
        "upright/tomato_soup_can": 320,
    },
    "peg_pull": {"peg_pull/default": 500},
    "peg_push": {"peg_push/default": 570},
    "push_t": {"push_t/default": 1020},
    "edge_rescue": {
        "edge_rescue/tennis_ball": 350,
        "edge_rescue/tomato_soup_can": 460,
        "edge_rescue/apple": 390,
    },
    "stack_bridge": {"stack_bridge/default": 500},
    "stack_blocks": {"stack_blocks/plain": 560},
    "rail_return": {"rail_return/default": 580},
    "cup_trap": {"cup_trap/ping_pong": 380, "cup_trap/tennis_ball": 380, "cup_trap/walnut_7": 390},
    "wine_rack": {"wine_rack/wine_3": 440},
}

# Task ceilings in 20 Hz control steps, shared by learned policies and built-in controllers.
TASK_HORIZON_STEPS = {task: max(budgets.values()) for task, budgets in VARIANT_HORIZON_STEPS.items()}


def suite_metrics(episodes, variants_by_scenario):
    """Score the planned episodes, averaging variants within each of the four scenarios."""
    expected = {
        (scenario, state_id): variant
        for scenario, members in variants_by_scenario.items()
        for state_id, variant in members.items()
    }
    seen = {}
    for episode in episodes:
        key = (episode["scenario"], episode["state_id"])
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate benchmark episode: {key}")
        if episode.get("variant_id") != expected[key]:
            raise ValueError("episode variant differs from the planned variant")
        seen[key] = episode
    scenarios = {}
    for scenario, members in variants_by_scenario.items():
        variants = sorted(set(members.values()))
        cells = {}
        for variant in variants:
            ids = [state_id for state_id, name in members.items() if name == variant]
            rows = [seen[scenario, state_id] for state_id in ids if (scenario, state_id) in seen]
            success = sum(row.get("score_outcome") == "success" for row in rows)
            cells[variant] = {
                "expected": len(ids),
                "attempted": len(rows),
                "success": success,
                "success_rate": success / len(ids) if len(rows) == len(ids) else None,
            }
            if variant.startswith("panel_operation/"):
                first = sum(
                    row.get("final_metrics", {}).get("completed_steps", 0) >= 1 or row.get("score_outcome") == "success"
                    for row in rows
                )
                violations = sum(row.get("termination_cause") == "task_rule_violation" for row in rows)
                cells[variant].update(
                    first_step_success=first,
                    first_step_success_rate=first / len(ids) if len(rows) == len(ids) else None,
                    non_target_violations=violations,
                    non_target_violation_rate=violations / len(ids) if len(rows) == len(ids) else None,
                )
        complete = bool(cells) and all(cell["success_rate"] is not None for cell in cells.values())
        scenarios[scenario] = {
            "variants": cells,
            "mean_success_rate": (
                sum(cell["success_rate"] for cell in cells.values()) / len(cells) if complete else None
            ),
        }
    complete = bool(expected) and len(seen) == len(expected)
    return {
        "metric_id": BENCHMARK_METRIC_ID,
        "scenarios": scenarios,
        "mean_success_rate": (
            sum(cell["mean_success_rate"] for cell in scenarios.values()) / len(scenarios)
            if complete and set(scenarios) == set(BENCHMARK_SCENARIOS)
            else None
        ),
    }
