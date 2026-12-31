"""Validate the frozen state files without invoking sampling or an expert."""

import importlib
import re

from shakebench import _TASKS
from shakebench.environments.registry import canonical_task_name
from shakebench.utils.evaluation.benchmark import BENCHMARK_SCENARIOS
from shakebench.utils.vibration.vibration_scenarios import REGISTRY, SCENARIO_CATALOG_VERSION

SCHEMA_ID = "shakebench.generated_states"
SCHEMA_VERSION = 2
SCENARIO_ID_PATTERN = re.compile(r"-eval-(S[0-9]+)-s[0-9]+-[0-9]+$")
TASKS = tuple(_TASKS.values())


def task_module(task):
    """Import a known task, never a module supplied by a state file."""
    task = canonical_task_name(task)
    if task not in TASKS:
        raise ValueError(f"unsupported task {task!r}")
    return importlib.import_module(f"shakebench.environments.{task}")


def load_generated_states(payload):
    """Validate mixed-task records using their registered task validators."""
    from shakebench.environments.registry import prepare_task_state, require_active_task, task_type

    if (
        payload.get("schema_id") != SCHEMA_ID
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("unsupported generated-state schema/version")
    if (
        payload.get("split") not in ("train", "eval")
        or not isinstance(payload.get("states"), list)
        or not payload["states"]
    ):
        raise ValueError("generated states require a split and nonempty states")
    file_scenario = payload.get("scenario")
    if "scenario" in payload and (
        not isinstance(file_scenario, str)
        or (file_scenario != "S0" and file_scenario not in REGISTRY)
        or payload["split"] != "eval"
    ):
        raise ValueError("scenario must name a registered vibration scenario on an eval asset")
    if "scenario_catalog_version" in payload:
        recorded_catalog = payload["scenario_catalog_version"]
        if not file_scenario or recorded_catalog != SCENARIO_CATALOG_VERSION:
            raise ValueError(
                f"eval asset requires its recorded scenario catalog {recorded_catalog!r}, "
                f"running {SCENARIO_CATALOG_VERSION!r}"
            )
    states, identifiers, scenario_by_state = [], [], {}
    for row in payload["states"]:
        task_module(task_type(row))
        state = prepare_task_state(row)
        require_active_task(state, consumer="state generation")
        if (
            state.get("split") != payload["split"]
            or not isinstance(state.get("state_id"), str)
            or not state["state_id"]
        ):
            raise ValueError("state split or ID does not match the asset")
        state_id = state["state_id"]
        scenario = file_scenario
        if match := SCENARIO_ID_PATTERN.search(state_id):
            scenario = match[1]
            if state["split"] != "eval" or scenario not in BENCHMARK_SCENARIOS:
                raise ValueError(f"invalid scenario in state ID: {state_id}")
            if file_scenario and scenario != file_scenario:
                raise ValueError(f"state ID disagrees with scenario {file_scenario}: {state_id}")
        if scenario:
            scenario_by_state[state_id] = scenario
        identifiers.append(state_id)
        states.append(state)
    variants = payload.get("variant_by_state", {})
    if len(set(identifiers)) != len(identifiers) or set(variants) != set(identifiers):
        raise ValueError("duplicate IDs or incomplete variant membership")
    if any(not isinstance(value, str) or not value for value in variants.values()):
        raise ValueError("variant IDs must be nonempty strings")
    variants = {key: canonical_task_name(value) for key, value in variants.items()}
    for row, state_id in zip(payload["states"], identifiers):
        if "variant" in row["task"] and variants[state_id] != f"{task_type(row)}/{row['task']['variant']}":
            raise ValueError(f"task.variant disagrees with variant_by_state for {state_id}")
    authority = {"kind": SCHEMA_ID, "split": payload["split"], "scoreable": False, "variant_by_state": variants}
    if scenario_by_state:
        authority["scenario_by_state"] = scenario_by_state
    return {"states": states, "authority": authority}
