"""Public package smoke checks; full simulation regressions are maintained separately."""

import argparse
import hashlib
import importlib
import json
import os
import pkgutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI_MODULES = (
    "shakebench.scripts.evaluate",
    "shakebench.scripts.evaluate_async",
    "shakebench.scripts.eval_websocket_policy",
    "shakebench.scripts.diagnose",
    "shakebench.scripts.inspect_suite",
)


def check_cli():
    # Help must work even when simulator/graphics imports are impossible.
    code = """import importlib.abc, runpy, sys
class NoSimulation(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'robosuite', 'mujoco', 'OpenGL'}:
            raise RuntimeError('help attempted simulator/graphics import: ' + fullname)
sys.meta_path.insert(0, NoSimulation())
module = sys.argv[1]
sys.argv = [module, '--help']
runpy.run_module(module, run_name='__main__', alter_sys=True)
"""
    for module in CLI_MODULES:
        result = subprocess.run([sys.executable, "-c", code, module], capture_output=True, text=True, timeout=60)
        if result.returncode != 0 or "usage:" not in result.stdout:
            raise RuntimeError(f"{module} help failed: {result.stderr[-3000:]}")
    print(json.dumps({"cli_modules": list(CLI_MODULES), "simulator_imports_blocked": True}))


def check_eval_info():
    from shakebench.utils.evaluation.report import eval_info

    variant = "panel_operation/button_knob"
    members = {"S0": {"a": variant}, "S1": {"a": variant, "b": variant, "c": variant, "d": variant}}
    success = dict(
        scenario="S0",
        task="panel_operation",
        variant_id=variant,
        state_id="a",
        steps=10,
        episode_validity="valid",
        score_outcome="success",
        termination_cause="success_latched",
    )
    failed = dict(
        success,
        scenario="S1",
        score_outcome="unsuccessful",
        termination_cause="horizon_exhausted",
        final_metrics={"completed_steps": 1},
    )
    invalid = dict(
        failed, state_id="b", episode_validity="invalid", score_outcome=None, termination_cause="invalid_execution"
    )
    result = dict(
        expected_episodes=5,
        episodes=[invalid, failed, success],
        complete=False,
        scoreable=False,
        static=False,
        benchmark_version="test",
        manifest_sha256="test",
        track="policy",
        policy="test",
        action_horizon=5,
        delay_ms=0,
    )
    info = eval_info(result, members)
    totals = info["overall"]
    assert info["per_group"]["S0"]["pc_success"] == 100 and totals["pc_success"] == 0
    assert (totals["n_episodes"], totals["n_invalid"], totals["n_pending"]) == (1, 1, 2)
    panel = info["per_task"][1]["metrics"]
    assert panel["n_first_step"] == 1 and panel["n_both_steps"] == 0
    assert [r["success"] for r in panel["per_episode"]] == [False, None]
    assert info["official_mean_success_rate"] is None
    try:
        eval_info(dict(result, episodes=[success, success]), members)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate (scenario, state_id) accepted")


def check_imports():
    check_eval_info()
    # Import MuJoCo's disabled GL path before upstream robosuite chooses its renderer defaults.
    os.environ["MUJOCO_GL"] = "disable"
    import mujoco  # noqa: F401

    import shakebench

    optional = {"torch", "safetensors", "draccus", "deployment", "warp", "mujoco_warp", "h5py", "gymnasium"}
    imported, unavailable = [], []
    for item in pkgutil.walk_packages(shakebench.__path__, prefix="shakebench."):
        try:
            importlib.import_module(item.name)
        except ModuleNotFoundError as exc:
            if not exc.name or exc.name.split(".")[0] not in optional:
                raise
            unavailable.append({"module": item.name, "dependency": exc.name})
        else:
            imported.append(item.name)
    # Request the lazy public exports too: default environments must remain registered.
    from robosuite.environments.base import REGISTERED_ENVS

    from shakebench.utils.evaluation.suite import load_suite

    _, labels, digest = load_suite()
    if len(labels) != 4 or not all(len(row) == 622 and len(set(row.values())) == 24 for row in labels.values()):
        raise RuntimeError("incorrect benchmark membership")
    controls, static_labels, static_hash = load_suite(static=True)
    assert digest == static_hash and all(static_labels["S0"] == v for v in labels.values())
    assert sum(map(len, controls.values())) == 622
    from types import SimpleNamespace

    from shakebench.utils.evaluation.accelerated import BatchView, check_policy
    from shakebench.utils.evaluation.benchmark import VARIANT_HORIZON_STEPS, evaluation_config
    from shakebench.utils.evaluation.capacity import PEAKS, measured_limits
    from shakebench.utils.evaluation.suite import _policy_jobs

    assert set(PEAKS) == set(VARIANT_HORIZON_STEPS)
    for task, (contacts, pairs, constraints) in PEAKS.items():
        assert measured_limits(task) == ((max(contacts, pairs) * 3 + 1) // 2, (constraints * 3 + 1) // 2)
    combined = {}
    for static in (False, True):
        groups, _, _ = load_suite(static=static, experimental=True)
        combined.update(groups)
    limits = {v: h for variants in VARIANT_HORIZON_STEPS.values() for v, h in variants.items()}
    for n in (25, 50):
        paired = []
        for _, task, states, opts in _policy_jobs(
            SimpleNamespace(mixed_scenarios=True, num_worlds=n), combined, limits
        ):
            assert len(states) <= n
            for state, (scene, config) in zip(states, opts.world_conditions, strict=True):
                assert config == evaluation_config(scene)
                paired.append((scene, state["state_id"]))
        assert len(paired) == len(set(paired)) == 3110

    for merge_ring, per_scene in ((False, 50), (True, 26)):
        for static, expected in ((True, static_labels), (False, labels)):
            groups, members, revision = load_suite(static=static, experimental=True, merge_ring=merge_ring)
            assert members == expected and revision == digest
            assert len(groups) == per_scene * len(expected) and max(map(len, groups.values())) == 25
            assert {(key[0], s["state_id"]) for key, states in groups.items() for s in states} == {
                (scene, sid) for scene, ids in expected.items() for sid in ids
            }

    class Seeded:
        chunk_size = 5
        capacity = 4
        pipeline_safe = True

        def set_episode_seeds(self, seeds):
            self.seeds = seeds

        def predict_batch(self, observations, *, world_ids):
            assert len(observations) == len(world_ids) <= self.capacity
            return [self.seeds[i] for i in world_ids]

    model = Seeded()
    check_policy(model, 25, True)
    view = BatchView(model)
    view.set_episode_seeds(list(range(100, 125)))
    assert view.predict_batch([None] * 5, world_ids=[24, 3, 1, 9, 7]) == [124, 103, 101, 109, 107]
    model.pipeline_safe = False
    try:
        check_policy(model, 25, False)
    except ValueError:
        pass
    else:
        raise AssertionError("unsafe policy accepted for capacity splitting")
    print("Verified 2,488 paired dynamic episodes and 622 static controls", digest)

    for name in shakebench.__all__:
        getattr(shakebench, name)
    if "PanelOperation" not in REGISTERED_ENVS or not REGISTERED_ENVS["PickPlace"].__module__.startswith("robosuite."):
        raise RuntimeError("default public exports did not register environments")
    print(json.dumps({"modules_imported": len(imported), "optional_unavailable": unavailable, "public_exports": True}))


def check_wheel(path):
    expected = {
        str(p.relative_to(ROOT)).replace(os.sep, "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "shakebench").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    }
    with zipfile.ZipFile(path) as wheel:
        names = [n for n in wheel.namelist() if not n.endswith("/")]
        actual = {n: hashlib.sha256(wheel.read(n)).hexdigest() for n in names if n.startswith("shakebench/")}
        forbidden = [n for n in names if n.startswith(("tests/", "docs/")) or "__pycache__" in n or n.endswith(".pyc")]
    if actual != expected or forbidden:
        raise RuntimeError(
            json.dumps(
                {
                    "missing": sorted(expected.keys() - actual.keys()),
                    "extra": sorted(actual.keys() - expected.keys()),
                    "changed": [k for k in expected.keys() & actual.keys() if expected[k] != actual[k]],
                    "forbidden": forbidden,
                }
            )
        )
    print(
        json.dumps(
            {
                "package_files": len(actual),
                "asset_files": sum(n.startswith("shakebench/models/assets/") for n in actual),
                "hashes_match": True,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cli", "imports", "wheel"])
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.mode == "cli":
        check_cli()
    elif args.mode == "imports":
        check_imports()
    else:
        if args.wheel is None:
            parser.error("wheel mode requires --wheel")
        check_wheel(args.wheel)


if __name__ == "__main__":
    main()
