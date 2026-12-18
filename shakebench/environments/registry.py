"""Task registration, state identity and shared environment construction."""

import json
import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from robosuite.controllers import load_composite_controller_config

from shakebench.utils.simulation.geometry import DEFAULT_GEOMETRY_PROFILE

INSTRUCTION_SET = "shakebench.instructions.v2"


@dataclass(frozen=True)
class TaskDefinition:
    """Adapter supplied by a task module.

    normalize_state validates and returns a state mapping without changing task
    identity. env_kwargs validates task-specific poses/specs and returns keyword
    arguments for env_factory. describe returns task_id and instruction strings.
    fingerprint returns a JSON-serializable execution identity, excluding IDs
    and split labels but including all poses, goals and random seeds.
    lifecycle marks active execution or retired historical compatibility.

    env_factory accepts the shared Panda runtime options. Its environment uses
    robosuite's four-value step, exposes _get_observations(), control_freq,
    action_dim, close(), get_policy_task_context(), policy_observation_keys,
    observation_contract() and get_metrics(). Metrics must contain
    success.passed (a latched bool); task_rule_violation is an optional bool.
    Camera mode additionally requires the existing Panda camera/IMU interface.
    """

    env_factory: Callable[..., Any]
    normalize_state: Callable[[Mapping], Mapping]
    env_kwargs: Callable[[Mapping], dict]
    describe: Callable[[Mapping], dict]
    fingerprint: Callable[[Mapping], Any]
    lifecycle: Callable[[Mapping], str] = lambda state: "active"


_TASKS: dict[str, TaskDefinition] = {}
_STATE_LOADERS: dict[str, Callable[[Mapping], dict]] = {}


class StateAssetError(RuntimeError):
    """Raised when a state asset cannot be read or its schema is unknown."""


def load_state_asset(path: str | Path) -> dict[str, Any]:
    """Load generated or task-owned states through their schema validator."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StateAssetError(f"state asset read failed: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise StateAssetError("state asset must be an object")
    from shakebench.environments.states import SCHEMA_ID, load_generated_states

    if payload.get("schema_id") == SCHEMA_ID:
        return load_generated_states(payload)
    extension = load_extension_states(payload)
    if extension is not None:
        return extension
    raise StateAssetError("unknown or retired state asset schema")


def validate_common_state_fields(state: Mapping) -> None:
    """Check the shared ID, split, random seeds and time offset at every task boundary."""
    if not isinstance(state, Mapping):
        raise ValueError("state must be a mapping")
    if not isinstance(state.get("state_id"), str) or not state["state_id"].strip():
        raise ValueError("state_id must be a nonempty string")
    if "split" in state and state["split"] not in ("train", "eval"):
        raise ValueError("split must be train or eval")
    for key in ("excitation_seed", "imu_seed"):
        if type(state.get(key)) is not int or not 0 <= state[key] < 2**32:
            raise ValueError(f"{key} must be a 32-bit unsigned integer")
    t0 = state.get("t0_s")
    if isinstance(t0, bool) or not isinstance(t0, Real) or not math.isfinite(t0) or t0 < 0:
        raise ValueError("t0_s must be a finite nonnegative number")


def register_task(task_type: str, definition: TaskDefinition) -> None:
    """Register each task once, without silently replacing its definition."""
    if not isinstance(task_type, str) or not task_type:
        raise ValueError("task_type must be nonempty")
    if task_type in _TASKS:
        raise ValueError(f"task already registered: {task_type}")
    if not isinstance(definition, TaskDefinition) or not all(
        callable(getattr(definition, field)) for field in TaskDefinition.__dataclass_fields__
    ):
        raise TypeError("TaskDefinition requires callable adapters")
    _TASKS[task_type] = definition


def canonical_task_name(name: str) -> str:
    """Accept the former PegPull task ID, including qualified variant selectors."""
    task, sep, variant = name.partition("/")
    return "peg_pull" + sep + variant if task == "hook_return" else name


def task_type(state: Mapping) -> str:
    """Resolve the explicit task identity carried by every state."""
    if not isinstance(state, Mapping):
        raise TypeError("state must be a mapping")
    spec = state.get("task")
    if not isinstance(spec, Mapping) or not isinstance(spec.get("task_type"), str) or not spec["task_type"]:
        raise ValueError("task must declare a nonempty task_type")
    return canonical_task_name(spec["task_type"])


def get_task_definition(state: Mapping) -> TaskDefinition:
    name = task_type(state)
    try:
        return _TASKS[name]
    except KeyError:
        raise ValueError(f"unregistered task {name!r}; import its registration module first") from None


def _without_variant_metadata(state):
    """Keep suite membership outside the task-specific execution schema."""
    spec = state.get("task") if isinstance(state, Mapping) else None
    if not isinstance(spec, Mapping) or "variant" not in spec:
        return state
    if not isinstance(spec["variant"], str) or not spec["variant"].strip():
        raise ValueError("task.variant must be a nonempty string")
    return {**state, "task": {key: value for key, value in spec.items() if key != "variant"}}


def prepare_task_state(state: Mapping) -> dict:
    """Validate a copy through its task, preserving the caller's source record."""
    name = task_type(state)
    result = dict(get_task_definition(state).normalize_state(deepcopy(_without_variant_metadata(state))))
    if task_type(result) != name:
        raise ValueError("state normalization must preserve task_type")
    return result


def describe_task(state: Mapping) -> dict[str, str]:
    result = get_task_definition(state).describe(deepcopy(state))
    if not isinstance(result, Mapping) or set(result) != {"task_id", "instruction"}:
        raise ValueError("task description must contain task_id and instruction")
    if not all(isinstance(value, str) and value.strip() for value in result.values()):
        raise ValueError("task description values must be nonempty strings")
    return dict(result)


def task_lifecycle(state: Mapping) -> str:
    """Distinguish active execution from retained historical state adapters."""
    status = get_task_definition(state).lifecycle(deepcopy(state))
    if status not in {"active", "retired"}:
        raise ValueError("task lifecycle must be active or retired")
    return status


def require_active_task(state: Mapping, *, consumer: str) -> None:
    if task_lifecycle(state) == "retired":
        name = describe_task(state)["task_id"]
        raise ValueError(f"{consumer}: {name} is retired (legacy-only); historical state loading remains available")


def register_state_loader(schema_id: str, loader: Callable[[Mapping], dict]) -> None:
    """Register a verifier/loader returning states and authority, or raising.

    The loader must authenticate its own schema/version and deterministic state
    construction before returning. Built-in schemas are reserved. Extension
    artifacts remain non-scoreable regardless of the loader's authority.
    """
    if (
        not isinstance(schema_id, str)
        or not schema_id
        or schema_id
        in {
            "shakebench.phase07.dev_states",
            "shakebench.phase08.committed_states",
            "shakebench.phase09.task_states",
            "shakebench.train_states",
        }
    ):
        raise ValueError("a new, nonempty state schema_id is required")
    if schema_id in _STATE_LOADERS or not callable(loader):
        raise ValueError("state loader must be callable and schema_id unregistered")
    _STATE_LOADERS[schema_id] = loader


def load_extension_states(payload: Mapping) -> dict | None:
    loader = _STATE_LOADERS.get(payload.get("schema_id"))
    if loader is None:
        return None
    payload = dict(deepcopy(payload))
    if isinstance(payload.get("states"), list):
        payload["states"] = [_without_variant_metadata(state) for state in payload["states"]]
    result = loader(payload)
    states = result["states"]
    if not isinstance(states, list) or not states:
        raise ValueError("state loader must return a nonempty states list")
    identifiers = []
    for state in states:
        prepared = prepare_task_state(state)
        identifier = prepared.get("state_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("state must have a nonempty state_id")
        identifiers.append(identifier)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("duplicate state_id in task asset")
    return {"states": deepcopy(states), "authority": {**result["authority"], "scoreable": False}}


def require_pick_place(state: Mapping, *, consumer: str) -> None:
    if task_type(state) != "pick_place":
        raise ValueError(f"{consumer} supports only pick_place; a task-specific adapter is required")


def split_overlap(train_states, eval_states) -> list[str]:
    """Compare task-owned execution identities, including task type."""

    def identity(state):
        if not isinstance(state, Mapping):
            return str(state)
        prepared = prepare_task_state(state)
        return json.dumps(
            [task_type(prepared), get_task_definition(prepared).fingerprint(prepared)],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )

    train = {
        identity(state): str(state.get("state_id", "unnamed-state")) if isinstance(state, Mapping) else str(state)
        for state in train_states
    }
    evaluation = {identity(state) for state in eval_states}
    return sorted(train[key] for key in train.keys() & evaluation)


def assert_split_disjoint(train_states, eval_states, *, train_label="train", eval_label="evaluation") -> None:
    overlap = split_overlap(train_states, eval_states)
    if overlap:
        raise ValueError(
            f"{train_label}/{eval_label} state overlap: {overlap[:5]}"
            + (f" (+{len(overlap)-5} more)" if len(overlap) > 5 else "")
        )


def make_environment(
    state,
    *,
    gamma,
    horizon,
    mode="multisine_v1",
    mode_params=None,
    physics_profile="official",
    free_ring_peg=None,
    success_purpose="evaluation",
    allow_retired_replay=False,
):
    """Build/reset a registered task and return (environment, excitation program).

    Task adapters own task arguments; the runtime owns controller, timing,
    excitation and sensor seeds. Conflicting arguments fail before construction.
    """
    state = prepare_task_state(state)
    if allow_retired_replay is not True or success_purpose == "collection":
        require_active_task(state, consumer="task runtime")
    definition = get_task_definition(state)
    seed = state["excitation_seed"]
    ring_task = task_type(state) == "ring_on_peg"
    if free_ring_peg is None:
        free_ring_peg = ring_task
    if free_ring_peg and not ring_task:
        raise ValueError("free_ring_peg requires a ring_on_peg state")
    task_kwargs = definition.env_kwargs(state)
    if success_purpose not in ("evaluation", "collection"):
        raise ValueError("success_purpose must be evaluation or collection")
    if task_type(state) == "edge_rescue":
        task_kwargs["success_purpose"] = success_purpose
    if ring_task:
        task_kwargs["free_peg"] = bool(free_ring_peg)
    controller_configs = load_composite_controller_config(robot="Panda")
    # Keep Oracle collection and learned-policy evaluation on the same decoupled OSC contract.
    controller_configs["body_parts"]["right"]["uncouple_pos_ori"] = True
    env = definition.env_factory(
        robots="Panda",
        controller_configs=controller_configs,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=False,
        physics_profile=physics_profile,
        geometry_profile=DEFAULT_GEOMETRY_PROFILE,
        imu_mode="canonical_noisy_v1",
        vibration={
            "mode": mode,
            "mode_params": {} if mode_params is None else mode_params,
            "gamma": gamma,
            "seed": seed,
            "t0_s": state["t0_s"],
        },
        **task_kwargs,
        imu_seed=state["imu_seed"],
        horizon=horizon,
        ignore_done=True,
        seed=seed,
        hard_reset=False,
    )
    try:
        env.reset()
        return env, env.deck_driver.trajectory
    except BaseException:
        env.close()
        raise
