"""Short MJWarp smoke test on one frozen start. Produces no benchmark score."""

import argparse
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--oracle", choices=("ordinary", "future"))
    args = parser.parse_args()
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
            action_horizon=1,
            horizon_steps=2,
            width=256,
            height=256,
            main_camera="task_close",
            inference_timeout_s=None,
        )
        (record,) = run_batch(CheckInputs(), [state], args=options, policy_id="smoke")
        assert not any(module.startswith("shakebench.oracles") for module in sys.modules)
    if record.get("error") or record.get("policy_errors"):
        raise RuntimeError(record.get("error") or record["policy_errors"])
    assert record["steps"] == 2 and record["termination_cause"] == "horizon_exhausted", record
    print(f"OK: {args.oracle or 'RGB policy'} on {device.name}, {state['state_id']}, two steps")


if __name__ == "__main__":
    main()
