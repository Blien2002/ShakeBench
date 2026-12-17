"""Evaluate ShakeBench oracles with MJWarp CUDA physics and optional synchronized EGL cameras."""

from __future__ import annotations

from contextlib import ExitStack, closing
from time import perf_counter

from shakebench.environments.registry import make_environment, task_type
from shakebench.oracles.registry import oracle_class
from shakebench.utils.evaluation.device import execution_metadata
from shakebench.utils.evaluation.outcomes import resolve_termination_cause
from shakebench.utils.evaluation.rollout import ShakeBenchCameraObservation, episode_outcome
from shakebench.utils.vibration.calibration import vibration_record

TRACE_TASKS = ("cup_trap", "panel_operation", "push_t", "stack_bridge", "peg_pull", "peg_push", "wine_rack")


def run_episode(state, kind, config, horizon, device, *, render=True):
    """Run one world. Timings are host wall seconds, including device waits."""
    started = perf_counter()
    from shakebench.utils.data.mjwarp import MJWarpBatch

    task = task_type(state)
    cls = oracle_class(kind, task)
    steps = frames = 0
    timing = dict(setup=0.0, oracle=0.0, simulation=0.0, render=0.0)
    record = {"controller": f"{cls.__module__}.{cls.__name__}"}
    error_cause = "invalid_execution"
    cause = None
    try:
        with ExitStack() as stack:
            env, program = make_environment(
                state, **config, horizon=horizon, physics_profile="official", success_purpose="evaluation"
            )
            stack.enter_context(closing(env))
            if task in {"rail_return", "stack_blocks"}:
                record["success_rule"] = env.get_policy_task_context()["success_rule"]
            record["vibration"] = vibration_record(program)
            if task == "edge_rescue":
                record["success_rule"] = env.success_criteria
            if kind == "future":
                from shakebench.oracles.future.mjwarp import make_future_batch

                batch = make_future_batch(task, env, program, device)
            else:
                batch = MJWarpBatch([env], [program], device=device)
            observations = batch.reset()
            batch.download_world(0)
            reader = None
            if render:
                reader = stack.enter_context(closing(ShakeBenchCameraObservation(env, include_imu=False)))
            backend = execution_metadata(batch, reader, steps)
            record["backend"] = backend
            if not batch.device.is_cuda:
                raise RuntimeError("oracle evaluation requires a CUDA device")
            if render:
                gl = backend["rendering"]
                if "egl" not in gl["context"].lower() or "NVIDIA" not in gl["gl_vendor"]:
                    raise RuntimeError(f"official oracle evaluation requires NVIDIA CUDA and EGL: {backend}")
                start = perf_counter()
                reader.read(observations[0])
                timing["render"] += perf_counter() - start
                frames += 1

            error_cause = "policy_error"
            oracle = stack.enter_context(closing(cls(batch if kind == "future" else env)))
            timing["setup"] = perf_counter() - started - timing["render"]
            while cause is None:
                error_cause = "policy_error"
                start = perf_counter()
                action = oracle.action()
                timing["oracle"] += perf_counter() - start
                error_cause = "invalid_execution"
                start = perf_counter()
                observations, metrics = batch.step(action[None])
                timing["simulation"] += perf_counter() - start
                steps += 1
                if metrics["invalid"][0]:
                    cause = "invalid_execution"
                    break
                if render:
                    start = perf_counter()
                    reader.read(observations[0])
                    timing["render"] += perf_counter() - start
                    frames += 1
                error_cause = "policy_error"
                cause = resolve_termination_cause(
                    prior_cause=None,
                    task_rule_violation=bool(metrics["task_rule_violation"][0]),
                    success_latched=bool(metrics["success"][0]),
                    policy_abort=bool(oracle.abort_requested),
                    horizon_exhausted=steps >= horizon,
                )
            diag = oracle.diagnostics()
            if (task in TRACE_TASKS or task in {"rail_return", "stack_blocks"}) and cause != "invalid_execution":
                record["final_metrics"] = metrics["task_metrics"][0]
            record["diagnostics"] = {
                key: diag[key] for key in ("phase", "verified", "failure_reason", "epoch", "gate") if key in diag
            }
            if kind == "future":
                if task in TRACE_TASKS:
                    record["diagnostics"]["trace"] = diag["trace"]
                if task == "peg_pull":
                    record["diagnostics"]["parking"] = diag["parking"]
                forecaster = getattr(oracle, "forecaster", None)
                for key in ("epoch", "gate"):
                    if hasattr(oracle, key):
                        record["diagnostics"][key] = getattr(oracle, key)
                if forecaster is not None and hasattr(forecaster, "blocked"):
                    record["diagnostics"].update(
                        epoch=forecaster.epoch, gate="controlled" if forecaster.blocked else "free"
                    )
                record["diagnostics"]["forecast_calls"] = getattr(
                    oracle, "forecast_calls", getattr(forecaster, "calls", 0)
                )
            error_cause = "invalid_execution"
    except Exception as exc:
        cause = error_cause
        record["error"] = f"{type(exc).__name__}: {exc}"
    if "backend" in record:
        record["backend"]["physics"].update(
            batch_policy_steps=batch.policy_step, recorded_physics_substeps=batch.policy_step * batch.steps
        )
    validity, outcome = episode_outcome(cause)
    return dict(
        record,
        timing_s=dict(timing, total=perf_counter() - started),
        steps=steps,
        rendered_frame_pairs=frames,
        termination_cause=cause,
        episode_validity=validity,
        score_outcome=outcome,
    )
