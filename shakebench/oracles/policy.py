"""Lifecycle and normalized action contract shared by ShakeBench policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np


class OracleInputError(ValueError):
    """An input or command violates the oracle contract."""


class OraclePolicy(ABC):
    """Return one validated action per call. The caller owns the environment."""

    action_shape = (7,)

    def __init__(self, env=None):
        if env is not None:
            self.env = env
        self._closed = False
        self.reset()

    def action(self, observation: Mapping[str, Any] | None = None, *, time_s: float | None = None) -> np.ndarray:
        """Compute and validate one action without advancing the environment."""
        self._require_open()
        self._prepare_action(observation, time_s=time_s)
        self.steps += 1
        action = self.validate_action(self._compute_action(observation, time_s=time_s))
        self.last_action = action.copy()
        return action

    @classmethod
    def validate_action(cls, action: Any) -> np.ndarray:
        """Reject malformed commands rather than silently clipping policy errors."""
        value = np.asarray(action)
        if value.shape != cls.action_shape or value.dtype.kind not in "fiu":
            raise OracleInputError(f"action must be a real numeric array of shape {cls.action_shape}")
        if not np.all(np.isfinite(value)):
            raise OracleInputError("controller produced a non-finite action")
        if np.any(np.abs(value.astype(float)) > 1.0 + 1.0e-10):
            raise OracleInputError("normalized action must lie in [-1, 1]")
        return value.copy()

    def reset(self) -> None:
        """Reset policy state after the caller resets the environment, if any."""
        self._require_open()
        self._close_task()
        self.steps = 0
        self.last_action = None
        self._reset_task()

    def close(self) -> None:
        """Release policy resources; never close the caller's environment."""
        if not self._closed:
            self._close_task()
            self._closed = True

    def diagnostics(self) -> dict[str, Any]:
        """Return a detached snapshot, without exposing mutable policy buffers."""
        return deepcopy(
            {
                "oracle": type(self).__name__,
                "steps": self.steps,
                "closed": self._closed,
                "last_action": self.last_action,
                **self._task_diagnostics(),
            }
        )

    def _require_open(self) -> None:
        if self._closed:
            raise OracleInputError("oracle is closed; construct a new instance")

    @abstractmethod
    def _reset_task(self):
        """Initialize episode state after releasing the previous episode."""

    @abstractmethod
    def _compute_action(self, observation, *, time_s):
        """Produce one task action."""

    @abstractmethod
    def _prepare_action(self, observation, *, time_s):
        """Read the current input before advancing the plan."""

    def _close_task(self):
        """Release resources owned by this policy."""

    @abstractmethod
    def _task_diagnostics(self):
        """Return task-specific execution state."""
