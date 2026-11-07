"""Shared CPU environment construction for registered 20 Hz Panda tasks."""

from robosuite.controllers import load_composite_controller_config

from shakebench.scene.geometry import DEFAULT_GEOMETRY_PROFILE
from shakebench.tasks.registry import get_task_definition, prepare_task_state, require_active_task, task_type


def make_environment(
    state,
    *,
    gamma,
    horizon,
    mode="multisine_v1",
    mode_params=None,
    physics_profile="official",
    free_ring_peg=None,
    defer_protocol_warmup=False,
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
    seed = int(state.get("excitation_seed", state.get("seed", 0)))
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
            "t0_s": float(state.get("t0_s", 0.0)),
        },
        **task_kwargs,
        imu_seed=int(state.get("imu_seed", seed)),
        horizon=horizon,
        ignore_done=True,
        seed=seed,
        hard_reset=False,
    )
    try:
        env.reset()
        from shakebench.physics.vibration_protocol import prepare_cpu_environment

        prepare_cpu_environment(env, env.deck_driver.trajectory, defer_warmup=defer_protocol_warmup)
        return env, env.deck_driver.trajectory
    except BaseException:
        env.close()
        raise
