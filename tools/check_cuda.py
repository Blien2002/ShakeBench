"""Short MJWarp smoke test on one frozen start. Produces no benchmark score."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--oracle", choices=("ordinary", "future"))
    parser.add_argument("--experimental-fast", action="store_true", help="Exercise two interleaved policy batches")
    args = parser.parse_args()
    if args.oracle and args.experimental_fast:
        parser.error("fast mode is policy-only")
    from shakebench.utils.evaluation.device import configure_device
    from shakebench.utils.evaluation.suite import load_suite
    from shakebench.utils.vibration.vibration_scenarios import canonical_scenario_config

    groups, _, _ = load_suite()
    state = next(rows[0] for (scene, task, _), rows in groups.items() if scene == "S1" and task == "stack_bridge")
    cfg = canonical_scenario_config("S1")
    device, _ = configure_device(args.device, render=args.oracle is None)
    if args.oracle:
        from shakebench.oracles.evaluate import run_episode

        record = run_episode(state, args.oracle, cfg, 2, device, render=False)
        assert record["backend"]["physics"]["is_cuda"]
    else:
        import numpy as np

        from shakebench.policies.zero import ZeroPolicy
        from shakebench.utils.evaluation.policy import run_batch

        class CheckInputs(ZeroPolicy):
            def predict(self, observation):
                assert observation["observation.state"].shape == (8,)
                assert observation["observation.table_imu_window"].shape == (10, 6)
                assert observation["observation.table_imu_timestamps_s"].shape == (10,)
                assert observation["task"]
                for name in ("main", "wrist"):
                    rgb = observation["observation.images." + name]
                    assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
                return super().predict(observation)

        options = SimpleNamespace(
            **cfg,
            device=args.device,
            physics_profile="official",
            action_horizon=5,
            scenario="S1",
            delay_ms=50,
            horizon_steps=7,
            width=256,
            height=256,
            main_camera="task_close",
            inference_timeout_s=None,
        )
        with TemporaryDirectory() as folder:
            options.record = Path(folder)
            if args.experimental_fast:
                from shakebench.utils.evaluation.suite import _policy_batches

                groups, _, _ = load_suite(experimental=True, merge_ring=True)
                short = {
                    key: states[:2]
                    for key, states in groups.items()
                    if key[0] == "S1" and key[1] in ("ring_on_peg", "rail_return")
                }
                assert len(short) == 2
                options.experimental_fast = True
                options.record_video = True
                options.num_worlds = 2
                options.overlap = True
                options.policy = "smoke"
                horizons = {key[2][0]: options.horizon_steps for key in short}
                records = [
                    row for _, _, _, rows in _policy_batches(options, short, horizons, CheckInputs()) for row in rows
                ]
                assert len(records) == 4 and len({r["state_id"] for r in records}) == 4
                assert all(r["termination_cause"] == "horizon_exhausted" and r["policy_calls"] == 2 for r in records)
                record = records[0]
                state = {"state_id": record["state_id"]}
            else:
                (record,) = run_batch(CheckInputs(), [state], args=options, policy_id="smoke")
            assert record["policy_calls"] == 2 and record["delay_steps"] == 1
            if args.experimental_fast:
                assert Path(record["video"]).stat().st_size > 0
            else:
                assert "video" not in record and not list(options.record.rglob("*.mp4"))
            with np.load(record["trajectory"]) as replay:
                assert replay["query_step"].tolist() == [0, 5]
                assert replay["predicted_prefix"].shape == (2, 5, 7)
                assert replay["executed_action"].shape == (7, 7)
                assert replay["eef_pose_base"].shape == (8, 4, 4)
                assert replay["finger_qpos_m"].shape == (8, 2)
                assert np.isfinite(replay["body_position_world_m"]).all()
        assert not any(module.startswith("shakebench.oracles") for module in sys.modules)
    if record.get("error") or record.get("policy_errors"):
        raise RuntimeError(record.get("error") or record["policy_errors"])
    assert record["steps"] == (2 if args.oracle else 7) and record["termination_cause"] == "horizon_exhausted", record
    print(f"OK: {args.oracle or 'RGB policy'} on {device.name}, {state['state_id']}, {record['steps']} steps")


if __name__ == "__main__":
    main()
