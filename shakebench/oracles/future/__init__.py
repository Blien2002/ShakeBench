"""Each task owns one *_future_oracle module, including its CPU and CUDA policies.

Shared modules own lifecycle (base), detached CPU physics (passive), trajectory
kinematics (arrival), replay certification (replay) and optional CUDA physics
(mjwarp). Import mjwarp at the device entry point.
"""

from shakebench.oracles.future.base import ShakeBenchFutureOracle

__all__ = ["ShakeBenchFutureOracle"]
