"""Verify the packaged state bank and print coverage without running a simulator."""

import argparse
from collections import Counter

from shakebench.utils.evaluation.benchmark import VARIANT_HORIZON_STEPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", action="store_true", help="Inspect the paired S0 control suite")
    args = parser.parse_args()
    from shakebench.utils.evaluation.suite import load_suite

    _, labels, digest = load_suite(static=args.static)
    cells = {scene: Counter(items.values()) for scene, items in labels.items()}
    print("variant                          ", *cells, "steps")
    for task, variants in VARIANT_HORIZON_STEPS.items():
        for variant, steps in variants.items():
            print(f"{variant:32}", *(f"{counts[variant]:3}" for counts in cells.values()), steps)
    print(
        f"{len(VARIANT_HORIZON_STEPS)} tasks, {sum(len(v) for v in VARIANT_HORIZON_STEPS.values())} variants, {sum(map(len,labels.values()))} episodes"
    )
    print("manifest SHA-256", digest)


if __name__ == "__main__":
    main()
