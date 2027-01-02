"""Compact policy diagnostics. The suite result remains the only source of official scores."""

from collections import Counter, defaultdict
from pathlib import Path

from shakebench.utils.evaluation.benchmark import STATIC_SCENARIO, TASK_HORIZON_STEPS
from shakebench.utils.evaluation.outcomes import validate_outcome


def _episode(row, index):
    validate_outcome(**{k: row[k] for k in ("episode_validity", "score_outcome", "termination_cause")})
    valid = row["episode_validity"] == "valid"
    fields = (
        "state_id variant_id episode_validity termination_cause terminated truncated horizon_steps "
        "policy_calls inference_wall_time_s trajectory single_retest gripper_switches panel_steps"
    )
    episode = {k: row[k] for k in fields.split() if k in row}
    episode.update(
        episode_ix=index,
        seed=row.get("vibration", {}).get("excitation_seed"),
        elapsed_steps=row["steps"],
        success=(row["score_outcome"] == "success") if valid else None,
        sum_reward=row.get("reward_sum") if valid else None,
    )
    if row["task"] == "panel_operation":
        completed = row.get("final_metrics", {}).get("completed_steps")
        episode["completed_steps"] = 2 if episode["success"] else completed
    return episode


def _summary(episodes, expected):
    valid = [ep for ep in episodes if ep["success"] is not None]
    n = len(valid)
    wins = sum(ep["success"] for ep in valid)
    return dict(
        n_expected=expected,
        n_pending=expected - len(episodes),
        n_invalid=len(episodes) - n,
        n_episodes=n,
        n_success=wins,
        pc_success=100 * wins / n if n else None,
        avg_elapsed_steps=sum(ep["elapsed_steps"] for ep in valid) / n if n else None,
        termination_counts=dict(Counter(ep["termination_cause"] for ep in episodes)),
    )


def eval_info(result, variants, *, elapsed_s=None):
    """Summarize a suite checkpoint using stable (scenario, state_id) keys and valid-only rates."""
    if sum(map(len, variants.values())) != result["expected_episodes"]:
        raise ValueError("evaluation plan size differs from checkpoint")
    seen = {}
    for row in result["episodes"]:
        scene, sid = key = row["scenario"], row["state_id"]
        variant = variants.get(scene, {}).get(sid)
        if key in seen or not variant or row["variant_id"] != variant or row["task"] != variant.split("/")[0]:
            raise ValueError(f"unexpected, duplicate or mismatched episode: {key}")
        seen[key] = row

    tasks = []
    groups = {}
    overall = []
    planned = 0
    task_ids = {name: i for i, name in enumerate(sorted(TASK_HORIZON_STEPS))}
    for scene, members in sorted(variants.items()):
        by_task = defaultdict(list)
        for sid, variant in members.items():
            by_task[variant.split("/")[0]].append(sid)
        group = []
        for task, ids in sorted(by_task.items()):
            episodes = [_episode(seen[scene, sid], i) for i, sid in enumerate(sorted(ids)) if (scene, sid) in seen]
            metrics = _summary(episodes, len(ids))
            metrics["per_episode"] = episodes
            if task == "panel_operation":
                first = sum(ep["success"] is not None and (ep["completed_steps"] or 0) >= 1 for ep in episodes)
                metrics.update(n_first_step=first, n_both_steps=metrics["n_success"])
            tasks.append(dict(task_group=scene, task_id=task_ids[task], task=task, metrics=metrics))
            group.extend(episodes)
        groups[scene] = _summary(group, len(members))
        if scene != STATIC_SCENARIO or len(variants) == 1:
            overall.extend(group)
            planned += len(members)

    if result["complete"] and len(seen) != result["expected_episodes"]:
        raise ValueError("complete evaluation has missing episodes")
    if result["scoreable"] and (not result["complete"] or any(g["n_invalid"] for g in groups.values())):
        raise ValueError("invalid or incomplete evaluation cannot be scoreable")
    metadata = ("benchmark_version", "manifest_sha256", "track", "policy", "action_horizon", "delay_ms", "static")
    run = {k: result[k] for k in metadata}
    parameters = result.get("policy_args") or {}
    run["policy_seed"] = parameters.get("seed")
    if isinstance(parameters.get("checkpoint"), str):
        run["checkpoint"] = Path(parameters["checkpoint"]).name
    summary = _summary(overall, planned)
    summary["eval_s"] = elapsed_s
    return dict(
        schema_id="shakebench.eval_info.v1",
        run=run,
        complete=result["complete"],
        scoreable=result["scoreable"],
        official_mean_success_rate=result["metrics"]["mean_success_rate"] if result["scoreable"] else None,
        overall=summary,
        per_group=groups,
        per_task=tasks,
    )
