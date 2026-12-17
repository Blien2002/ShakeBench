"""Run one frozen state with native MuJoCo. Diagnostic results never enter the CUDA score."""

import argparse
import json
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from time import perf_counter

from shakebench.utils.evaluation.benchmark import BENCHMARK_SCENARIOS, TASK_HORIZON_STEPS, VARIANT_HORIZON_STEPS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", choices=TASK_HORIZON_STEPS, default="pick_place")
    parser.add_argument("--scenario", choices=BENCHMARK_SCENARIOS, default="S1")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--index", type=int, default=0, help="Zero-based index in the selected task/scenario file")
    choice.add_argument("--state-id", help="Exact ID within the selected task/scenario")
    parser.add_argument("--steps", type=int, help="Stop early after this many control steps")
    parser.add_argument("--gamma", type=float, default=1.0, help="Amplitude multiplier (0 for static)")
    parser.add_argument("--observation-source", choices=["contract", "cameras"], default="contract")
    parser.add_argument("--policy", default="shakebench.policies.zero:make_policy")
    parser.add_argument("--policy-arg", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--async-inference", action="store_true", help="Run chunk predictions in a spawned process")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Wall seconds per simulated second in async mode")
    parser.add_argument("--output", type=Path, help="Optional new JSON result file")
    args = parser.parse_args(argv)
    if not args.async_inference and args.time_scale != 1:
        parser.error("--time-scale requires --async-inference")
    if args.output and args.output.exists():
        parser.error("output file already exists")

    from shakebench import __version__
    from shakebench.utils.evaluation.checkpoint import write_result
    from shakebench.utils.evaluation.policy import build_policy, load_policy_factory, parse_policy_args
    from shakebench.utils.evaluation.rollout import ShakeBenchTaskEnv, validated_actions
    from shakebench.utils.evaluation.suite import OFFICIAL_MANIFEST, load_suite
    from shakebench.utils.vibration.vibration_scenarios import canonical_scenario_config

    groups, labels, digest = load_suite()
    ids = json.loads(OFFICIAL_MANIFEST.read_bytes())["tasks"][args.task]["scenarios"][args.scenario]["state_ids"]
    if args.state_id is None and not 0 <= args.index < len(ids):
        parser.error(f"--index must be in 0..{len(ids)-1}")
    sid = args.state_id if args.state_id is not None else ids[args.index]
    if sid not in ids:
        parser.error("state ID is outside this task/scenario")
    state = next(
        s
        for (sc, task, _), rows in groups.items()
        if sc == args.scenario and task == args.task
        for s in rows
        if s["state_id"] == sid
    )
    variant = labels[args.scenario][sid]
    budget = VARIANT_HORIZON_STEPS[args.task][variant]
    steps = budget if args.steps is None else args.steps
    if not 1 <= steps <= budget:
        parser.error(f"--steps must be in 1..{budget}")
    config = canonical_scenario_config(args.scenario)
    config["gamma"] = args.gamma
    options = parse_policy_args(args.policy_arg)
    with ExitStack() as resources:
        task = resources.enter_context(
            closing(ShakeBenchTaskEnv(state, **config, horizon=steps, observation_source=args.observation_source))
        )
        if args.async_inference:
            from shakebench.policies.async_policy import AsyncPolicy, PacedTask

            policy = resources.enter_context(closing(AsyncPolicy(args.policy, options, time_scale=args.time_scale)))
            task = PacedTask(task, policy, time_scale=args.time_scale)
        else:
            policy = build_policy(load_policy_factory(args.policy), arguments=options, inference_timeout_s=None)
            if callable(getattr(policy, "close", None)):
                resources.callback(policy.close)
            if not callable(getattr(policy, "predict", None)):
                parser.error("CPU diagnostics require predict(observation)")
        if callable(getattr(policy, "reset", None)):
            policy.reset()
        obs, _ = task.reset()
        started = perf_counter()
        for i in range(steps):
            action = validated_actions(policy.predict(obs))[0]
            obs, _, terminated, truncated, info = task.step(action)
            if terminated or truncated:
                break
        result = dict(
            benchmark_version=__version__,
            manifest_sha256=digest,
            scoreable=False,
            backend="native_mujoco_cpu",
            timing="async" if args.async_inference else "sync",
            policy=args.policy,
            scenario=args.scenario,
            gamma=args.gamma,
            observation_source=args.observation_source,
            state_id=sid,
            variant=variant,
            horizon_steps=steps,
            steps=info["steps"],
            termination_cause=info["termination_cause"],
            success=info["success"],
            elapsed_s=perf_counter() - started,
        )
        if args.async_inference:
            result.update(
                time_scale=args.time_scale,
                overruns=task.overruns,
                max_overrun_s=task.max_overrun_s,
                timing_valid=task.overruns == 0,
                **policy.stats,
            )
    if args.output:
        write_result(args.output, result, exclusive=True)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
