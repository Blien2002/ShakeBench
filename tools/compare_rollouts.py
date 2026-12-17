"""Compare packaged tasks on fixed starts, including sensors, physical states and scores."""

import argparse
import gc
import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np


def record(steps):
    from shakebench.environments.registry import make_environment
    from shakebench.utils.core.artifacts import json_ready
    from shakebench.utils.evaluation.benchmark import VARIANT_HORIZON_STEPS
    from shakebench.utils.evaluation.suite import load_suite
    from shakebench.utils.vibration.vibration_scenarios import canonical_scenario_config

    groups, labels, digest = load_suite()
    unique = {}
    for (scenario, task, (variant, _)), states in groups.items():
        if scenario == "S1":
            unique.setdefault(variant, (task, states[0]))
    assert len(unique) == 24 and sum(map(len, labels.values())) == 2488

    def collect(task, variant, state):
        env, _ = make_environment(
            state,
            **canonical_scenario_config("S1"),
            horizon=VARIANT_HORIZON_STEPS[task][variant],
            physics_profile="official",
            success_purpose="evaluation",
        )
        with closing(env):
            model, data = env.sim.model._model, env.sim.data._data
            assert env.control_freq == 20 and env.action_dim == 7 and model.opt.timestep == 0.0002
            sig = hashlib.sha256()

            def append(obs):
                assert not data.warning.number.any()
                for a in (data.qpos, data.qvel, data.ctrl, obs["table_imu_window"], obs["table_imu_timestamps_s"]):
                    assert np.isfinite(a).all()
                    sig.update(np.ascontiguousarray(a).tobytes())
                sig.update(json.dumps(json_ready(env.get_metrics()), sort_keys=True, allow_nan=False).encode())

            append(env._get_observations())
            for cmd in np.random.default_rng(1234).uniform(-0.08, 0.08, (steps, 7)):
                obs, _, _, _ = env.step(cmd)
                append(obs)
            return dict(id=state["state_id"], sha256=sig.hexdigest())

    result = dict(steps=steps, manifest=digest, variants={})
    for variant, (task, state) in sorted(unique.items()):
        result["variants"][variant] = collect(task, variant, state)
        print(variant, result["variants"][variant]["sha256"][:12], flush=True)
        gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    r = cmd.add_parser("record")
    r.add_argument("--steps", type=int, default=2)
    r.add_argument("--out", type=Path, required=True)
    d = cmd.add_parser("diff")
    d.add_argument("paths", type=Path, nargs=2)
    args = parser.parse_args()
    if args.command == "record":
        args.out.write_text(json.dumps(record(args.steps), indent=2) + "\n")
    else:
        a, b = (json.loads(p.read_bytes()) for p in args.paths)
        if a != b:
            changed = [v for v in a["variants"] if a["variants"][v] != b["variants"].get(v)]
            raise SystemExit(f"Different manifest, step count or rollouts: {changed}")
        print(f"Matched {len(a['variants'])} variants")


if __name__ == "__main__":
    main()
