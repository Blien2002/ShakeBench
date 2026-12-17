"""Run a continuous CPU diagnostic using the same states as the synchronous diagnostic."""

import sys

from shakebench.scripts.diagnose import main

if __name__ == "__main__":
    raise SystemExit(main(["--async-inference", *sys.argv[1:]]))
