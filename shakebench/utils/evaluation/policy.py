"""Run a batch of external policies on synchronized MJWarp worlds."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import time
from collections import deque

import numpy as np

from shakebench.environments.registry import make_environment, task_type
from shakebench.utils.evaluation import recording
from shakebench.utils.evaluation.cameras import WRIST_CAMERA, resolve_main_camera
from shakebench.utils.evaluation.outcomes import resolve_termination_cause
from shakebench.utils.evaluation.rollout import (
    ERROR_TAXONOMY,
    PolicyOutputError,
    PolicyTimeoutError,
    ShakeBenchCameraObservation,
)
from shakebench.utils.evaluation.rollout import _predict as predict_actions
from shakebench.utils.evaluation.rollout import (
    action_evidence,
    declared_deadline_s,
    episode_outcome,
    observation_features,
    proprioception_metadata,
    task_description,
    validated_actions,
)
from shakebench.utils.sensing.privilege import assert_policy_observation_is_clean
from shakebench.utils.vibration.calibration import vibration_record

OBSERVATION_SOURCE = "cameras_mjwarp"
TIMING = "device_simulation_paused_during_inference"


def load_policy_factory(spec):
    """Import "module:attribute" and return the policy factory callable."""
    module_name, separator, attribute = str(spec).partition(":")
    if not module_name or not separator or not attribute:
        raise ValueError("--policy must be given as module:factory")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise ValueError(f"policy factory {spec!r} is not callable")
    return factory


def parse_policy_args(items):
    """Parse repeated NAME=VALUE policy arguments without a shell-specific format."""
    arguments = {}
    for item in items:
        name, separator, value = str(item).partition("=")
        if not name or not separator:
            raise ValueError(f"--policy-arg must be NAME=VALUE, got {item!r}")
        try:
            arguments[name] = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            arguments[name] = value
    return arguments


def build_policy(factory, *, arguments, inference_timeout_s):
    """Call the factory with the arguments it declares, nothing else."""
    accepted = set(inspect.signature(factory).parameters)
    kwargs = {name: value for name, value in arguments.items() if name in accepted}
    if "inference_timeout_s" in accepted:
        kwargs["inference_timeout_s"] = inference_timeout_s
    unknown = sorted(set(arguments) - accepted)
    if unknown:
        raise ValueError(f"policy factory does not accept: {unknown}")
    policy = factory(**kwargs)
    if not hasattr(policy, "chunk_size"):
        raise ValueError("policy object is missing 'chunk_size'")
    if not any(callable(getattr(policy, name, None)) for name in ("predict", "predict_batch")):
        raise ValueError("policy must implement predict() or predict_batch(observations, *, world_ids)")
    if int(policy.chunk_size) < 1:
        raise ValueError("policy chunk_size must be positive")
    return policy


def observation_identity(main_name, main_camera, width, height):
    """Executable observation identity for one evaluation result."""
    return {
        "source": OBSERVATION_SOURCE,
        "renderer": "mujoco_host",
        "fields": observation_features(height, width, include_imu=True),
        "timestamp": {"shape": [1], "dtype": "float32", "units": "episode seconds"},
        "height": int(height),
        "width": int(width),
        "proprioception": proprioception_metadata(),
        "cameras": {
            "observation.images.main": {"kind": "compiled_camera", "camera": main_name, "preset": main_camera},
            "observation.images.wrist": {"kind": "compiled_camera", "camera": WRIST_CAMERA},
        },
    }


def _new_record(state, args, policy_id, gamma):
    return {
        "state_id": state.get("state_id"),
        "gamma": gamma,
        "horizon_steps": args.horizon_steps,
        "policy_id": policy_id,
        "success": False,
        "episode_validity": None,
        "score_outcome": None,
        "termination_cause": None,
        "terminated": False,
        "truncated": False,
        "invalid_execution_reason": None,
        "reward_sum": 0.0,
        "policy_calls": 0,
        "policy_errors": [],
        "error_taxonomy": ERROR_TAXONOMY,
        "inference_wall_time_s": 0.0,
        "action_horizon": args.action_horizon,
        "inference_timeout_s": args.inference_timeout_s,
        "timing": TIMING,
        "physics_backend": "mujoco_warp",
        "physics_profile": args.physics_profile,
        "_executed": [],
    }


def _predict(policy, observation, inference_timeout_s):
    """Run one policy call with the shared typed failure taxonomy."""
    started = time.perf_counter()
    try:
        chunk, elapsed = predict_actions(
            policy, observation, inference_timeout_s=inference_timeout_s, policy_deadline_s=declared_deadline_s(policy)
        )
    except PolicyTimeoutError as exc:
        return None, time.perf_counter() - started, "policy_timeout", str(exc)
    except PolicyOutputError as exc:
        return None, time.perf_counter() - started, "policy_output_violation", str(exc)
    except Exception as exc:  # noqa: BLE001 - one adapter failure must not lose the batch
        return None, time.perf_counter() - started, "policy_exception", f"{type(exc).__name__}: {exc}"
    return chunk, elapsed, None, None


def _terminate(record, cause):
    record["termination_cause"] = cause
    record["success"] = cause == "success_latched"
    record["episode_validity"], record["score_outcome"] = episode_outcome(cause)


def policy_observation(images, env, instruction, step):
    """Keep the complete measured camera/IMU payload and episode clock at the policy boundary."""
    assert_policy_observation_is_clean(images)
    current = getattr(env, "current_instruction", None)
    return {
        **images,
        "task": current() if callable(current) else instruction,
        "timestamp": np.array([step / 20], dtype=np.float32),
    }


def predict_worlds(policy, observations, world_ids, timeout):
    """Infer an ordered subset; batch adapters own history keyed by stable world IDs.

    Returns one (actions, attributed wall seconds, error type, message) tuple per world.
    A failed batch request invalidates every request member; valid siblings survive a
    malformed per-world action. Batch wall time is shared equally, never counted N times.
    """
    predict_batch = getattr(policy, "predict_batch", None)
    if not callable(predict_batch):
        return [_predict(policy, obs, timeout) for obs in observations]
    started = time.perf_counter()
    try:
        chunks = predict_batch(observations, world_ids=world_ids)
        elapsed = time.perf_counter() - started
        if timeout is not None and elapsed > timeout:
            raise PolicyTimeoutError(f"batch inference took {elapsed:.3f}s, exceeding {timeout}s")
        if len(chunks) != len(world_ids):
            raise PolicyOutputError("predict_batch must return one action chunk per requested world")
    except Exception as exc:
        if isinstance(exc, PolicyTimeoutError):
            error = "policy_timeout"
        elif isinstance(exc, PolicyOutputError):
            error = "policy_output_violation"
        else:
            error = "policy_exception"
        elapsed_per_world = (time.perf_counter() - started) / len(world_ids)
        return [(None, elapsed_per_world, error, str(exc)) for _ in world_ids]
    results = []
    for chunk in chunks:
        try:
            results.append((validated_actions(chunk), elapsed / len(world_ids), None, None))
        except PolicyOutputError as exc:
            results.append((None, elapsed / len(world_ids), "policy_output_violation", str(exc)))
    return results


def run_batch(policy, states, *, args, policy_id):
    """Simulate up to ``args.num_worlds`` states together on the device; one record per world."""
    stream = batch_steps(policy, states, args=args, policy_id=policy_id)
    try:
        next(stream)
    except StopIteration as done:
        return done.value
    finally:
        stream.close()
    raise RuntimeError("a synchronous policy batch unexpectedly suspended")


def batch_steps(policy, states, *, args, policy_id, pools=None):
    """Suspend only at pending inference or scoring, never between physics substeps."""
    from shakebench.utils.data.mjwarp import CapacityOverflow, MJWarpBatch
    from shakebench.utils.evaluation.capacity import measured_limits

    if not states:
        raise ValueError("at least one state is required")
    k = args.action_horizon
    delay_ms = getattr(args, "delay_ms", 0)
    delay = delay_ms // 50
    if not 1 <= k <= int(policy.chunk_size) or not 0 <= delay < args.horizon_steps or delay_ms % 50:
        raise ValueError("invalid policy horizon or action delay")
    deadline = declared_deadline_s(policy)
    timeout = args.inference_timeout_s
    if timeout is not None:
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("inference-timeout-s must be positive and finite")
        if deadline is None or deadline > timeout:
            raise ValueError("policy must declare deadline_s no greater than inference-timeout-s")
    reset = getattr(policy, "reset", None)
    reset_batch = getattr(policy, "reset_batch", None)
    batched = callable(getattr(policy, "predict_batch", None))
    if callable(reset_batch) and not batched:
        raise ValueError("reset_batch requires predict_batch with world_ids")
    if callable(reset) and len(states) > 1 and not (batched and callable(reset_batch)):
        raise ValueError("stateful multi-world policies require predict_batch and reset_batch(world_ids)")
    if callable(reset_batch):
        reset_batch(world_ids=list(range(len(states))))
    elif callable(reset):
        reset()
    seed_policy = getattr(policy, "set_episode_seeds", None)
    if callable(seed_policy):
        seed_policy([int.from_bytes(hashlib.sha256(s["state_id"].encode()).digest()[:8], "little") for s in states])
    envs, programs, readers = [], [], []
    try:
        conditions = getattr(args, "world_conditions", None)
        if conditions is None:
            conditions = [
                (getattr(args, "scenario", None), dict(gamma=args.gamma, mode=args.mode, mode_params=args.mode_params))
            ] * len(states)
        for state, (_, cfg) in zip(states, conditions, strict=True):
            env, program = make_environment(
                state,
                gamma=cfg["gamma"],
                mode=cfg["mode"],
                mode_params=cfg["mode_params"],
                horizon=args.horizon_steps,
                physics_profile=args.physics_profile,
                free_ring_peg=task_type(state) == "ring_on_peg",
            )
            envs.append(env)
            programs.append(program)
        if any(env.control_freq != 20 or env.action_dim != 7 for env in envs):
            raise ValueError("evaluation requires the current 20 Hz, 7D action contract")
        main_names = [resolve_main_camera(env.sim.model._model, args.main_camera) for env in envs]
        main_name = main_names[0]
        identity = observation_identity(main_name, args.main_camera, args.width, args.height)
        large_contacts = task_type(states[0]) in {
            "ring_on_peg",
            "stack_blocks",
            "cup_trap",
            "peg_pull",
            "peg_push",
        }
        fast = getattr(args, "experimental_fast", False)
        batch = MJWarpBatch(
            envs,
            programs,
            device=args.device,
            experimental=fast,
            limits=measured_limits(task_type(states[0])) if fast else None,
            nconmax=512 if large_contacts else 128,
            njmax=2048 if large_contacts else 512,
        )
        if pools is not None:
            predictor, batch.score_pool = pools
        for env, name in zip(envs, main_names, strict=True):
            readers.append(
                ShakeBenchCameraObservation(
                    env,
                    height=args.height,
                    width=args.width,
                    main_camera=name,
                    renderer=readers[0].renderer if fast and readers else None,
                )
            )
        observations = batch.reset()
        instructions = [task_description(state)["instruction"] for state in states]
        records = [
            _new_record(state, args, policy_id, cfg["gamma"])
            for state, (_, cfg) in zip(states, conditions, strict=True)
        ]
        if getattr(args, "world_conditions", None) is not None:
            for row, (scene, _) in zip(records, conditions, strict=True):
                row["scenario"] = scene
        if pools is not None:
            for record in records:
                record["timing"] = "own_batch_paused_during_inference"

        trace = getattr(args, "record", None)
        if trace:
            samples = [[recording.snapshot(env)] for env in envs]
            frames = [[] for _ in states] if getattr(args, "record_video", False) else None
            queries = [[] for _ in states]
        queues = [deque(np.zeros((delay, 7), dtype=np.float32)) for _ in states]

        def render_worlds(worlds):
            """Host-render the given worlds from the current device state."""

            images = {}
            snapshot = ShakeBenchCameraObservation.download_render_state(batch.data)
            for world in worlds:
                readers[world].sync_host_state(snapshot, world)
                images[world] = readers[world].read(observations[world])
            return images

        for step in range(args.horizon_steps):
            active = [w for w, record in enumerate(records) if record["termination_cause"] is None]
            if not active:
                break
            if step % k == 0 and step + delay < args.horizon_steps:
                try:
                    images = render_worlds(active)
                except Exception as exc:
                    for w in active:
                        records[w]["invalid_execution_reason"] = f"{type(exc).__name__}: {exc}"
                        _terminate(records[w], "invalid_execution")
                    break
                inputs = [policy_observation(images[w], envs[w], instructions[w], step) for w in active]
                if trace and frames is not None:
                    for w, obs in zip(active, inputs, strict=True):
                        frames[w].append(np.hstack([obs["observation.images.main"], obs["observation.images.wrist"]]))
                if pools is None:
                    predictions = predict_worlds(policy, inputs, active, args.inference_timeout_s)
                else:
                    future = predictor.submit(predict_worlds, policy, inputs, active, args.inference_timeout_s)
                    try:
                        yield
                    finally:
                        predictions = future.result()
                for w, (chunk, elapsed, error_type, message) in zip(active, predictions, strict=True):
                    record = records[w]
                    record["inference_wall_time_s"] += elapsed
                    if error_type is None and len(chunk) < k:
                        error_type, message = "policy_output_violation", f"expected at least {k} actions"
                    if error_type is not None:
                        record["policy_errors"].append({"step": step, "error_type": error_type, "message": message})
                        _terminate(record, "policy_error")
                        continue
                    record["policy_calls"] += 1
                    if trace:
                        queries[w].append((step, chunk[:k].copy()))
                    queues[w].extend(chunk[:k])
                active = [w for w in active if records[w]["termination_cause"] is None]
                if not active:
                    break
            actions = np.zeros((len(states), 7), dtype=np.float32)
            for w in active:
                actions[w] = queues[w].popleft()
            try:
                if fast:
                    mask = np.zeros(len(states), dtype=bool)
                    mask[active] = True
                    result = batch.step(actions, active=mask)
                    if pools is not None:
                        try:
                            yield
                        finally:
                            result = result.result()
                    observations, metrics = result
                else:
                    observations, metrics = batch.step(actions)
            except CapacityOverflow:
                raise
            except Exception as exc:
                for w in active:
                    records[w]["invalid_execution_reason"] = f"{type(exc).__name__}: {exc}"
                    _terminate(records[w], "invalid_execution")
                break
            for w in active:
                record = records[w]
                if trace:
                    samples[w].append(recording.snapshot(envs[w]))
                record["_executed"].append(actions[w].copy())
                if "privileged" in metrics:
                    record.setdefault("privileged_steps", []).append({"step": step + 1, **metrics["privileged"][w]})
                cause = None
                if bool(metrics["invalid"][w]):
                    cause = "invalid_execution"
                else:
                    if task_type(states[w]) == "panel_operation":
                        record["final_metrics"] = metrics["task_metrics"][w]
                    cause = resolve_termination_cause(
                        prior_cause=None,
                        task_rule_violation=bool(metrics.get("task_rule_violation", [False] * len(states))[w]),
                        success_latched=bool(metrics["success"][w]),
                        policy_abort=False,
                        horizon_exhausted=step + 1 == args.horizon_steps,
                    )
                if cause is not None:
                    _terminate(record, cause)
        episodes = []
        for world, record in enumerate(records):
            if record["termination_cause"] is None:
                _terminate(record, "horizon_exhausted")
            record["reward_sum"] = 1.0 if record["success"] else 0.0
            record["truncated"] = record["termination_cause"] == "horizon_exhausted"
            record["terminated"] = record["termination_cause"] in {
                "success_latched",
                "task_rule_violation",
                "policy_abort",
                "policy_error",
            }
            record["observation_identity"] = identity
            record["task_context"] = envs[world].get_policy_task_context()
            if callable(getattr(programs[world], "to_dict", None)):
                record["vibration"] = vibration_record(programs[world])
            executed = record.pop("_executed")
            record["steps"] = len(executed)
            record["delay_steps"] = delay
            record["gripper_switches"] = int(np.count_nonzero(np.diff(np.sign([a[6] for a in executed]))))
            record.update(action_evidence(executed))
            if trace:
                recording.write_recording(
                    trace / conditions[world][0],
                    envs[world],
                    record,
                    samples[world],
                    executed,
                    queries[world],
                    frames[world] if frames is not None else None,
                    k,
                )
            episodes.append(record)
        return episodes
    finally:
        for reader in reversed(readers):
            reader.close()
        for env in envs:
            env.close()
