"""Run an external policy or a built-in oracle on the official multi-task evaluation states."""

import hashlib
import json
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, closing
from copy import copy
from functools import partial
from pathlib import Path
from time import perf_counter

from shakebench import __version__
from shakebench.environments.panel_state import PAIR_STEPS
from shakebench.environments.registry import INSTRUCTION_SET, task_type
from shakebench.environments.stack_bridge import SUCCESS_RULE as BRIDGE_SUCCESS_RULE
from shakebench.environments.states import load_generated_states
from shakebench.utils.evaluation import policy as external_policy
from shakebench.utils.evaluation.benchmark import (
    BENCHMARK_SCENARIOS,
    STATIC_SCENARIO,
    TASK_HORIZON_STEPS,
    VARIANT_HORIZON_STEPS,
    evaluation_config,
    suite_metrics,
    validate_paired_counts,
)
from shakebench.utils.evaluation.checkpoint import checkpoint_lock, write_result
from shakebench.utils.evaluation.device import configure_device
from shakebench.utils.evaluation.outcomes import validate_outcome
from shakebench.utils.evaluation.report import eval_info

MANIFEST_SHA256 = "8d63f060948b2455fe6bb158b5dfc8195232669c02e96b9df85219abb71ae2d6"
OFFICIAL_MANIFEST = Path(__file__).resolve().parents[2] / "models/assets/eval_states_v3/manifest.json"


def _batch_key(state, *, experimental=False, merge_ring=False):
    """Group states whose compiled task models match."""
    name = task_type(state)
    model_variant = None
    if name == "push_t":
        model_variant = state.get("goal_id")
    elif name == "cup_trap":
        model_variant = (state.get("variant", "ping_pong"),) + tuple(
            state[key]
            for key in ("ball_mass_kg", "ball_sliding_friction", "ball_rolling_friction_m", "cup_inner_radius_m")
        )
    elif name == "peg_pull":
        model_variant = tuple(state["goal_xy_m"])
    elif name == "edge_rescue":
        model_variant = tuple(state[key] for key in ("variant", "mass_kg", "sliding_friction", "rolling_friction_m"))
    elif name == "rail_return":
        model_variant = (
            state["train_mass_kg"],
            state["wheel_rail_friction"],
        )
        if not experimental:
            model_variant += (
                float(state.get("track_yaw_rad", 0.0)),
                float(state.get("train_heading_rad", 0.0)),
                state["station_position_m"],
            )
    elif name == "ring_on_peg" and not (experimental and merge_ring):
        model_variant = state["peg_xy_m"]
    elif name == "stack_blocks":
        model_variant = (state["joint"],)
    elif name == "stack_bridge":
        model_variant = state["goal_id"]
    elif name == "wine_rack":
        # The rack free-joint pose is per-world qpos, not part of the compiled model.
        model_variant = state["bottle_variant"]
    return json.dumps((state.get("task"), model_variant), sort_keys=True)


def _verify_replacements(path, manifest, raw):
    """Verify the original slots, substitution IDs and untouched v2 states before loading."""
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("unrecognized v3 evaluation manifest")
    parent = path.parent.parent / "eval_states"
    source = (parent / "manifest.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest["parent_manifest_sha256"]:
        raise ValueError("v2 manifest has changed")
    logs = {}
    for name in ("exclusions", "replacements"):
        filename = "excluded.json" if name == "exclusions" else "replacements.json"
        data = (path.parent / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest[name + "_sha256"]:
            raise ValueError(f"v3 {name} log has changed")
        logs[name] = json.loads(data)
    removed = {r["state_id"] for r in logs["exclusions"]}
    replacements = {r["old"]: r for r in logs["replacements"]}
    if set(replacements) != removed or len(replacements) != len(logs["replacements"]):
        raise ValueError("v3 substitutions must match all excluded starts one to one")
    original = json.loads(source)
    if set(original["tasks"]) != set(manifest["tasks"]):
        raise ValueError("different evaluation task inventory")
    for task, entry in original["tasks"].items():
        for key in ("static", *entry["scenarios"]):
            ref = entry["static"] if key == "static" else entry["scenarios"][key]
            data = (parent / task / ref["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != ref["sha256"]:
                raise ValueError(f"{task}/{key}: v2 file has changed")
            old = json.loads(data)
            current = json.loads((path.parent / task / ref["file"]).read_bytes())
            for prior, state in zip(old["states"], current["states"], strict=True):
                sid = prior["state_id"]
                replacement = replacements.get(sid)
                if replacement is None:
                    if state != prior:
                        raise ValueError(f"{task}/{key}: retained state changed: {sid}")
                elif state["state_id"] != replacement["new"] or state["state_id"] in old["variant_by_state"]:
                    raise ValueError(f"{task}/{key}: mismatched replacement for {sid}")
                if old["variant_by_state"][sid] != current["variant_by_state"][state["state_id"]]:
                    raise ValueError(f"{task}/{key}: variant changed for {sid}")
            if task == "wine_rack":
                poses = Counter(s["initial_pose"] for s in current["states"])
                if poses != {"upright": 12, "lying": 13}:
                    raise ValueError("incorrect WineRack rest-pose counts")


def load_suite(*, static=False, experimental=False, merge_ring=False):
    """Load only the packaged manifest and verify its exact state files and episode membership."""
    path = OFFICIAL_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Official evaluation states have not been installed at {path}")
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("schema_id") != "shakebench.eval_state_manifest" or manifest.get("schema_version") != 3:
        raise ValueError(f"{path}: unsupported evaluation state manifest")
    _verify_replacements(path, manifest, raw)
    groups = defaultdict(list)
    variants = defaultdict(dict)
    if set(manifest["tasks"]) != set(VARIANT_HORIZON_STEPS) or manifest["pending_tasks"]:
        raise ValueError("incomplete paired task inventory")
    count = 0
    for task, task_entry in manifest["tasks"].items():
        if task not in TASK_HORIZON_STEPS or not task_entry["scenarios"]:
            raise ValueError(f"{path}: unknown task or empty scenario plan for {task}")
        entries = task_entry["scenarios"]
        if set(entries) != set(BENCHMARK_SCENARIOS) or "static" not in task_entry:
            raise ValueError(f"{task}: paired evaluation requires S0 and all four vibration scenarios")
        entries = {STATIC_SCENARIO: task_entry["static"], **entries}
        for scenario, entry in entries.items():
            if (scenario not in BENCHMARK_SCENARIOS and scenario != STATIC_SCENARIO) or (
                entry["vibration"] != evaluation_config(scenario)
            ):
                raise ValueError(f"{path}: incompatible scenario recipe for {scenario}")
            filename = entry["file"]
            if Path(filename).name != filename or not filename.endswith(".json"):
                raise ValueError(f"{path}: expected a packaged state filename for {scenario}")
            data = (path.parent / task / filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"{path}: state file hash mismatch for {scenario}")
            payload = json.loads(data)
            if payload.get("scenario") != scenario:
                raise ValueError(f"{task}: missing or incorrect scenario tag for {scenario}")
            if scenario == STATIC_SCENARIO:
                base = payload
            elif payload != dict(base, scenario=scenario):
                raise ValueError(f"{task}/{scenario}: states, order or membership differ from S0")
            asset = load_generated_states(payload)
            auth = asset["authority"]
            ids = [s["state_id"] for s in asset["states"]]
            members = auth["variant_by_state"]
            if (
                auth["split"] != "eval"
                or ids != entry["state_ids"]
                or len(ids) != entry["count"]
                or Counter(members.values()) != entry["count_by_variant"]
                or any(auth.get("scenario_by_state", {}).get(i, scenario) != scenario for i in ids)
            ):
                raise ValueError(f"{path}: state membership differs from the {scenario} plan")
            if scenario == STATIC_SCENARIO:
                validate_paired_counts(task, entry["count_by_variant"], asset["states"])
                if (
                    task_entry["source"] != f"{task}/{filename}"
                    or entry["sha256"] != task_entry["source_manifest_sha256"]
                ):
                    raise ValueError(f"{task}: static source identity mismatch")
            if static != (scenario == STATIC_SCENARIO):
                continue
            if members.keys() & variants[scenario].keys():
                raise ValueError(f"{path}: duplicate state IDs for {scenario}")
            if task == "panel_operation":
                planned = {
                    (f"{task}/{pair}", steps): 24 // len(chains)
                    for pair, chains in PAIR_STEPS.items()
                    for steps in chains
                }
                observed = Counter((members[s["state_id"]], tuple(s["steps"])) for s in asset["states"])
                if observed != planned:
                    raise ValueError(f"{path}: incorrect Panel pair or sequence quotas in {scenario}")
            variants[scenario].update(members)
            for state in asset["states"]:
                if task_type(state) != task or not members[state["state_id"]].startswith(task + "/"):
                    raise ValueError(f"unknown task or mismatched variant for {state['state_id']}")
                variant = members[state["state_id"]]
                key = _batch_key(state, experimental=experimental, merge_ring=merge_ring)
                groups[scenario, task, (variant, key)].append(state)
            count += len(ids)
    if (
        manifest["expected_episodes"] != len(BENCHMARK_SCENARIOS) * manifest["expected_static_episodes"]
        or manifest["expected_paired_episodes"] != manifest["expected_episodes"] + manifest["expected_static_episodes"]
    ):
        raise ValueError(f"{path}: inconsistent paired episode counts")
    if not count or count != manifest["expected_static_episodes" if static else "expected_episodes"]:
        raise ValueError(f"{path}: incorrect expected episode count")
    ready = {task for _, task, _ in groups}
    if sorted(manifest["pending_tasks"]) != sorted(TASK_HORIZON_STEPS.keys() - ready):
        raise ValueError(f"{path}: pending tasks differ from tasks without official states")
    return groups, variants, hashlib.sha256(raw).hexdigest()


def _runtime_digest():
    """Bind Oracle checkpoints to the installed simulator, controller code and assets."""
    from importlib.metadata import version

    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*")):
        if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc":
            digest.update(file.relative_to(root).as_posix().encode())
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    for package in ("robosuite", "mujoco", "mujoco-warp", "warp-lang", "numpy", "scipy"):
        digest.update(f"{package}={version(package)}".encode())
    return digest.hexdigest()


def _restore_oracle(path, result, jobs):
    """Validate every saved episode before excluding it from the new work list."""
    from shakebench.oracles.registry import ORACLES

    saved = json.loads(path.read_bytes())
    for key, value in result.items():
        if key in ("episodes", "complete", "scoreable"):
            continue
        if key not in saved or saved[key] != value:
            raise ValueError(f"cannot resume: {key} differs")
    for row in saved["episodes"]:
        key = row["scenario"], row["state_id"]
        if key not in jobs:
            raise ValueError(f"unexpected or duplicate checkpoint episode: {key}")
        task, variant, state = jobs.pop(key)
        kind = result["oracle"]
        controller = f"shakebench.oracles.{kind}.{ORACLES[kind][task]}"
        horizon = result["horizon_steps_by_variant"][variant]
        if (
            row["task"] != task
            or row["variant_id"] != variant
            or row["horizon_steps"] != horizon
            or row["controller"] != controller
            or not 0 <= row["steps"] <= horizon
            or (not result["render"] and row["rendered_frame_pairs"] != 0)
            or (
                result["render"]
                and "error" not in row
                and row["episode_validity"] == "valid"
                and row["rendered_frame_pairs"] != row["steps"] + 1
            )
            or (task == "panel_operation" and row["panel_steps"] != state["steps"])
            or ("error" not in row and row["vibration"]["excitation_seed"] != state["excitation_seed"])
        ):
            raise ValueError(f"checkpoint episode differs from the plan: {key}")
        validate_outcome(**{k: row[k] for k in ("episode_validity", "score_outcome", "termination_cause")})
    if saved["complete"] and jobs:
        raise ValueError("checkpoint marked complete has missing episodes")
    result["episodes"] = saved["episodes"]
    result["runs"] = saved.get("runs", [])


def _oracle_batches(args, jobs, horizons):
    """Keep CUDA worlds process-local. Only the caller writes the checkpoint."""
    from shakebench.oracles import evaluate as oracle

    run = partial(oracle.run_episode, render=False) if args.no_render else oracle.run_episode
    pool = None
    if args.workers > 1 and jobs:
        pool = ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=configure_device,
            initargs=(args.device, not args.no_render),
        )
    futures = {}
    try:
        for (scenario, _), (task, variant, state) in jobs.items():
            params = (state, args.oracle, evaluation_config(scenario), horizons[variant], args.device)
            if pool is None:
                yield scenario, task, [state], [run(*params)]
            else:
                futures[pool.submit(run, *params)] = (scenario, task, state)
        for future in as_completed(futures):
            scenario, task, state = futures[future]
            yield scenario, task, [state], [future.result()]
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


def _policy_jobs(args, groups, horizons):
    if getattr(args, "mixed_scenarios", False):
        pools = defaultdict(dict)
        scenes = (STATIC_SCENARIO, *BENCHMARK_SCENARIOS)
        for (scene, task, key), group in groups.items():
            pools[task, key][scene] = {s["state_id"]: s for s in group}
        for (task, (variant, _)), by_scene in pools.items():
            ids = by_scene[STATIC_SCENARIO].keys()
            if set(by_scene) != set(scenes) or any(m.keys() != ids for m in by_scene.values()):
                raise ValueError(f"scenario-specific model mismatch for {variant}")
            entries = [(scene, by_scene[scene][sid]) for sid in ids for scene in scenes]
            for start in range(0, len(entries), args.num_worlds):
                items = entries[start : start + args.num_worlds]
                opts = copy(args)
                opts.horizon_steps = horizons[variant]
                opts.world_conditions = [(s, evaluation_config(s)) for s, _ in items]
                yield None, task, [state for _, state in items], opts
        return
    for (scenario, task, (variant, _)), group in groups.items():
        batch_args = copy(args)
        batch_args.scenario = scenario
        config = evaluation_config(scenario)
        batch_args.mode, batch_args.gamma, batch_args.mode_params = (
            config["mode"],
            config["gamma"],
            config["mode_params"],
        )
        batch_args.horizon_steps = horizons[variant]
        for start in range(0, len(group), args.num_worlds):
            states = group[start : start + args.num_worlds]
            yield scenario, task, states, batch_args


def _policy_batches(args, groups, horizons, policy):
    jobs = _policy_jobs(args, groups, horizons)
    if getattr(args, "experimental_fast", False):
        from shakebench.utils.evaluation.accelerated import run_jobs

        yield from run_jobs(jobs, policy, overlap=args.overlap)
        return
    for scenario, task, states, batch_args in jobs:
        yield scenario, task, states, external_policy.run_batch(policy, states, args=batch_args, policy_id=args.policy)


def run(args, parser):
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.policy and (args.workers != 1 or args.no_render or args.resume):
        parser.error("--workers, --no-render and --resume are for Oracle evaluation only")
    if args.output.exists() and not args.resume:
        raise FileExistsError(args.output)
    if args.num_worlds < 1 or (args.oracle and (args.policy_arg or args.num_worlds != 1)):
        parser.error("oracles use one world and no policy arguments; --num-worlds must be positive")
    fast = getattr(args, "experimental_fast", False)
    groups, variants, manifest_sha256 = load_suite(
        static=args.static, experimental=fast, merge_ring=getattr(args, "merge_ring", False)
    )
    mixed = getattr(args, "mixed_scenarios", False)
    if mixed:
        static_groups, static_variants, digest = load_suite(static=True, experimental=fast, merge_ring=args.merge_ring)
        if digest != manifest_sha256:
            raise ValueError("paired manifests differ")
        groups.update(static_groups)
        variants.update(static_variants)
    available = {task for _, task, _ in groups}
    pending = sorted(TASK_HORIZON_STEPS.keys() - available)
    if waiting := set(args.task or ()) & set(pending):
        parser.error(f"official evaluation states pending for {', '.join(sorted(waiting))}")
    supported = available
    if args.oracle:
        from shakebench.oracles.registry import ORACLES

        supported = ORACLES[args.oracle].keys()
    tasks = sorted(set(args.task) if args.task else available & supported)
    if not tasks or set(tasks) - (available & supported):
        parser.error(f"available tasks for this controller: {', '.join(sorted(available & supported))}")
    groups = {key: states for key, states in groups.items() if key[1] in tasks}
    variants = {
        scenario: {state_id: variant for state_id, variant in members.items() if variant.split("/")[0] in tasks}
        for scenario, members in variants.items()
    }
    variants = {scenario: members for scenario, members in variants.items() if members}
    variant_horizons = {
        variant: VARIANT_HORIZON_STEPS[task][variant] if task in VARIANT_HORIZON_STEPS else TASK_HORIZON_STEPS[task]
        for _, task, (variant, _) in groups
    }
    parallel = bool(getattr(args, "devices", None))
    if parallel:
        from shakebench.utils.evaluation.parallel import distribute, worker_layout

        layout = worker_layout(args.devices, args.processes_per_device)
        device, egl_id = None, None
    else:
        device, egl_id = configure_device(args.device, False) if args.no_render else configure_device(args.device)
    if args.delay_ms // 50 >= min(variant_horizons.values()):
        parser.error("delay must leave time to execute at least one action in every selected variant")
    args.physics_profile, args.inference_timeout_s = "official", None
    args.width, args.height, args.main_camera = 256, 256, "task_close"
    parameters = external_policy.parse_policy_args(args.policy_arg)
    result = dict(
        schema_id="shakebench.frozen_suite_evaluation",
        instruction_set=INSTRUCTION_SET,
        benchmark_version=__version__,
        track="privileged_reference" if args.oracle else "policy",
        physics_backend="mjwarp_cuda",
        timing="device_simulation_paused_during_inference",
        schema_version=2,
        scoreable=False,
        manifest_sha256=manifest_sha256,
        static=args.static,
        evaluated_tasks=tasks,
        omitted_tasks=sorted(available - set(tasks)),
        pending_tasks=pending,
        policy=args.policy,
        policy_args=parameters,
        oracle=args.oracle,
        device=args.devices if parallel else args.device,
        cuda_uuid=None if parallel else device.uuid,
        egl_device_id=egl_id,
        physics_profile=args.physics_profile,
        horizon_steps_by_task={t: TASK_HORIZON_STEPS[t] for t in tasks},
        horizon_steps_by_variant=variant_horizons,
        action_horizon=args.action_horizon,
        delay_ms=args.delay_ms,
        expected_episodes=sum(map(len, variants.values())),
        episodes=[],
        complete=False,
    )
    if "stack_bridge" in tasks:
        result["stack_bridge_success_rule"] = BRIDGE_SUCCESS_RULE
    if fast:
        result["experimental_fast"] = dict(
            num_worlds=args.num_worlds, merge_ring=args.merge_ring, overlap=args.overlap, mixed_scenarios=mixed
        )
        if args.overlap:
            result["timing"] = "own_batch_paused_during_inference"
    with ExitStack() as stack:
        resume = False
        if args.oracle:
            stack.enter_context(checkpoint_lock(args.output))
            jobs = {
                (scenario, state["state_id"]): (task, variant, state)
                for (scenario, task, (variant, _)), group in groups.items()
                for state in group
            }
            order = {key: i for i, key in enumerate(jobs)}
            result.update(render=not args.no_render, runtime_sha256=_runtime_digest())
            resume = args.resume and args.output.exists()
            if resume:
                _restore_oracle(args.output, result, jobs)
            run = dict(workers=args.workers, completed=0, wall_time_s=0.0)
            if jobs:
                result.setdefault("runs", []).append(run)
            batches = _oracle_batches(args, jobs, variant_horizons)
        elif parallel:
            if args.record:
                args.record.mkdir(parents=True, exist_ok=False)
            result["worker_layout"] = layout
            batches = distribute(args, _policy_jobs(args, groups, variant_horizons))
        else:
            policy = external_policy.build_policy(
                external_policy.load_policy_factory(args.policy), arguments=parameters, inference_timeout_s=None
            )
            if callable(getattr(policy, "close", None)):
                stack.callback(policy.close)
            if int(policy.chunk_size) < args.action_horizon:
                parser.error("policy chunk_size is smaller than the requested --action-horizon")
            if fast:
                from shakebench.utils.evaluation.accelerated import check_policy

                try:
                    check_policy(policy, min(args.num_worlds, max(map(len, groups.values()))), args.overlap)
                except ValueError as exc:
                    parser.error(str(exc))
            if args.record:
                args.record.mkdir(parents=True, exist_ok=False)
            batches = _policy_batches(args, groups, variant_horizons, policy)

        stack.enter_context(closing(batches))
        info_path = getattr(args, "eval_info", None)
        info_started = perf_counter()

        def checkpoint(*, exclusive=False):
            write_result(args.output, result, exclusive=exclusive)
            if info_path:
                info = eval_info(result, variants, elapsed_s=perf_counter() - info_started)
                write_result(info_path, info, exclusive=exclusive)

        if not resume:
            checkpoint(exclusive=True)
        started = perf_counter()
        for scenario, task, states, rows in batches:
            for state, row in zip(states, rows, strict=True):
                state_id = state["state_id"]
                scene = row["scenario"] if mixed else scenario
                variant = variants[scene][state_id]
                if task == "panel_operation":
                    row["panel_steps"] = state["steps"]
                row.update(
                    task=task,
                    state_id=state_id,
                    scenario=scene,
                    variant_id=variant,
                    horizon_steps=variant_horizons[variant],
                )
                result["episodes"].append(row)
            if args.oracle:
                run.update(completed=run["completed"] + 1, wall_time_s=perf_counter() - started)
            checkpoint()
        if args.oracle:
            result["episodes"].sort(key=lambda row: order[row["scenario"], row["state_id"]])
            if run["completed"]:
                run["wall_time_s"] = perf_counter() - started
        result["complete"] = len(result["episodes"]) == result["expected_episodes"]
        if mixed:
            result["static_metrics"] = suite_metrics(
                [r for r in result["episodes"] if r["scenario"] == STATIC_SCENARIO],
                {STATIC_SCENARIO: variants[STATIC_SCENARIO]},
            )
            result["metrics"] = suite_metrics(
                [r for r in result["episodes"] if r["scenario"] != STATIC_SCENARIO],
                {s: variants[s] for s in BENCHMARK_SCENARIOS},
            )
        else:
            result["metrics"] = suite_metrics(result["episodes"], variants)
        invalid_execution = any(row["episode_validity"] == "invalid" for row in result["episodes"])
        result["scoreable"] = (
            result["complete"]
            and result["metrics"]["mean_success_rate"] is not None
            and (args.oracle is not None or (args.action_horizon == 5 and args.delay_ms == 0))
            and not (fast or args.static or args.no_render or invalid_execution or pending or result["omitted_tasks"])
        )
        checkpoint()
        return int(invalid_execution)
