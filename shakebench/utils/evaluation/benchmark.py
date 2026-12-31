"""Shared suite selection and equal-variant success rates."""

from collections import Counter

BENCHMARK_METRIC_ID = "shakebench.variant_equal_success.v1"
BENCHMARK_SCENARIOS = ("S1", "S2", "S3", "S4")
STATIC_SCENARIO = "S0"


def evaluation_config(scenario):
    """Use the normal excitation pipeline at exactly zero amplitude for the shared control."""
    from shakebench.utils.vibration.vibration_scenarios import canonical_scenario_config

    if scenario == STATIC_SCENARIO:
        return dict(canonical_scenario_config("S1"), gamma=0.0)
    return canonical_scenario_config(scenario)


# S1–S4 CPU Future Oracle successes on the frozen paired suite, including the December 25 retests.
# Round nearest-rank P90 + 300 up to a multiple of 10 control steps per variant.
# Push-T retains its original 1,020-step budget.
VARIANT_HORIZON_STEPS = {
    "panel_operation": {
        "panel_operation/button_lever": 510,
        "panel_operation/button_knob": 800,
        "panel_operation/lever_knob": 720,
    },
    "pick_place": {"pick_place/mug": 520, "pick_place/apple": 520, "pick_place/can": 520},
    "ring_on_peg": {"ring_on_peg/default": 710},
    "upright": {
        "upright/mug": 500,
        "upright/wine_bottle": 680,
        "upright/boxed_drink": 530,
        "upright/tomato_soup_can": 470,
    },
    "peg_pull": {"peg_pull/default": 590},
    "peg_push": {"peg_push/default": 730},
    "push_t": {"push_t/default": 1020},
    "edge_rescue": {
        "edge_rescue/tennis_ball": 480,
        "edge_rescue/tomato_soup_can": 600,
        "edge_rescue/apple": 520,
    },
    "stack_bridge": {"stack_bridge/default": 640},
    "stack_blocks": {"stack_blocks/plain": 700},
    "rail_return": {"rail_return/default": 700},
    "cup_trap": {"cup_trap/ping_pong": 510, "cup_trap/tennis_ball": 520, "cup_trap/walnut_7": 560},
    "wine_rack": {"wine_rack/wine_3": 630},
}

# Task ceilings in 20 Hz control steps, shared by learned policies and built-in controllers.
TASK_HORIZON_STEPS = {task: max(budgets.values()) for task, budgets in VARIANT_HORIZON_STEPS.items()}


def validate_paired_counts(task, counts, states):
    """Preserve scoring strata independently of the conditions being compared."""
    quota = {"panel_operation": 24, "push_t": 50}.get(task, 25)
    if counts != dict.fromkeys(VARIANT_HORIZON_STEPS[task], quota):
        raise ValueError(f"{task}: unexpected paired variant quotas")
    if task == "push_t" and Counter(s["goal_id"] for s in states) != {0: 25, 1: 25}:
        raise ValueError("Push-T requires 25 starts per goal")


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
            if complete and set(scenarios) in (set(BENCHMARK_SCENARIOS), {STATIC_SCENARIO})
            else None
        ),
    }
