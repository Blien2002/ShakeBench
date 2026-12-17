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
    parser.add_argument("--num-worlds", type=int, default=1, help="Parallel external-policy worlds")
    parser.add_argument("--workers", type=int, default=1, help="Independent single-world Oracle processes (default 1)")
    parser.add_argument(
        "--no-render", action="store_true", help="Skip Oracle cameras and EGL (diagnostic, not scoreable)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Keep completed Oracle episodes, including failures, in --output"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from shakebench.utils.evaluation.suite import run

    return run(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
