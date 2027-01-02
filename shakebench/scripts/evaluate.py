"""Evaluate a policy or privileged reference on the frozen CUDA suite."""

import argparse
from pathlib import Path


def main(argv=None):
    from shakebench.utils.evaluation.benchmark import TASK_HORIZON_STEPS

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("suite",), help="Run the official frozen evaluation suite")
    parser.add_argument(
        "--task",
        nargs="+",
        choices=TASK_HORIZON_STEPS,
        help="Evaluate specific official tasks",
    )
    agent = parser.add_mutually_exclusive_group(required=True)
    agent.add_argument("--policy", help="External module:factory")
    agent.add_argument("--oracle", choices=("ordinary", "future"))
    parser.add_argument("--policy-arg", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--num-worlds", type=int, help="Parallel policy worlds (default 1, experimental fast mode 25)")
    parser.add_argument("--experimental-fast", action="store_true", help="Use unscored batched policy diagnostics")
    parser.add_argument(
        "--mixed-scenarios", action="store_true", help="Pack paired S0–S4 worlds, reporting S0 separately"
    )
    parser.add_argument("--merge-ring", action="store_true", help="Also group RingOnPeg layouts (may change outcomes)")
    parser.add_argument("--overlap", action="store_true", help="Overlap independent batches for pipeline-safe policies")
    parser.add_argument("--workers", type=int, default=1, help="Independent single-world Oracle processes (default 1)")
    parser.add_argument(
        "--no-render", action="store_true", help="Skip Oracle cameras and EGL (diagnostic, not scoreable)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Keep completed Oracle episodes, including failures, in --output"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", help="Visible GPU IDs for pinned parallel policy workers")
    parser.add_argument("--processes-per-device", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--static", action="store_true", help="Run paired S0 controls outside dynamic scoring")
    parser.add_argument(
        "--action-horizon", type=int, help="Policy steps per call (default 5). Other values are diagnostic."
    )
    parser.add_argument("--delay-ms", type=int, default=0, help="Fixed action delay in multiples of 50 ms (diagnostic)")
    parser.add_argument("--record", type=Path, help="New directory for policy trajectories (NPZ)")
    parser.add_argument(
        "--eval-info", type=Path, help="Compact policy metrics JSON (default with --record: DIR/eval_info.json)"
    )
    parser.add_argument("--record-video", action="store_true", help="Also save failed-episode videos under --record")
    args = parser.parse_args(argv)
    if args.mixed_scenarios and (not args.experimental_fast or args.static):
        parser.error("--mixed-scenarios requires --experimental-fast without --static")
    if args.devices and (not args.experimental_fast or args.overlap):
        parser.error("--devices requires --experimental-fast without --overlap")
    if not args.devices and args.processes_per_device != 1:
        parser.error("--processes-per-device requires --devices")
    if args.experimental_fast and args.oracle:
        parser.error("--experimental-fast requires --policy")
    if (args.overlap or args.merge_ring) and not args.experimental_fast:
        parser.error("--overlap and --merge-ring require --experimental-fast")
    if args.num_worlds is None:
        args.num_worlds = 25 if args.experimental_fast else 1
    if args.record and args.oracle:
        parser.error("--record is for external policies")
    if args.eval_info and args.oracle:
        parser.error("--eval-info is for external policies")
    if args.record and args.eval_info is None:
        args.eval_info = args.record / "eval_info.json"
    if args.eval_info and (args.eval_info.resolve() == args.output.resolve() or args.eval_info.exists()):
        parser.error("--eval-info requires a new file distinct from --output")
    if args.record_video and not args.record:
        parser.error("--record-video requires --record DIR")
    if args.oracle and (args.action_horizon is not None or args.delay_ms):
        parser.error("--action-horizon and --delay-ms are policy options")
    if args.action_horizon is None:
        args.action_horizon = 1 if args.oracle else 5
    if args.action_horizon < 1 or args.delay_ms < 0 or args.delay_ms % 50:
        parser.error("K must be positive and delay must be a nonnegative multiple of 50 ms")
    from shakebench.utils.evaluation.suite import run

    return run(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
