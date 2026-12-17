"""Evaluate an external WebSocket peer on the CUDA suite."""

import sys

from shakebench.scripts.evaluate import main

if __name__ == "__main__":
    raise SystemExit(main(["suite", "--policy", "shakebench.policies.websocket:make_policy", *sys.argv[1:]]))
