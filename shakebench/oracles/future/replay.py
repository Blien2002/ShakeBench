"""Task-independent accuracy checks for passive forecast replays."""

from dataclasses import replace

import numpy as np

REPLAY_POSITION_TOLERANCE_M = 1e-4
REPLAY_ROTATION_TOLERANCE_RAD = 1e-3
REPLAY_TIME_TOLERANCE_S = 1e-8


def pose_replay_error(first_position, first_rotation, second_position, second_rotation):
    """Measure unchanged pose accuracy budgets, without averaging trajectories."""
    position_error = float(np.max(np.abs(first_position - second_position), initial=0.0))
    difference = np.linalg.norm(first_rotation - second_rotation, axis=(-2, -1))
    angular = 2 * np.arcsin(np.clip(difference / (2 * np.sqrt(2)), 0, 1))
    return position_error, float(np.max(angular, initial=0.0))


def common_replay_prefix(
    first,
    second,
    position_tolerance_m=REPLAY_POSITION_TOLERANCE_M,
    rotation_tolerance_rad=REPLAY_ROTATION_TOLERANCE_RAD,
):
    """Keep only a contiguous, same-state prefix within the declared accuracy.

    Both replicas have exactly the same no-operation input. This never selects
    an action branch or synthesizes an averaged future pose.
    """
    if first.source_hash != second.source_hash or first.epoch != second.epoch:
        raise ValueError("cannot certify forecasts from different source states/epochs")
    count = min(len(first.times), len(second.times))
    if count < 1 or not np.allclose(first.times[:count], second.times[:count], atol=REPLAY_TIME_TOLERANCE_S, rtol=0):
        raise ValueError("forecast clocks do not align")
    valid, max_position, max_rotation, rejected = count, 0.0, 0.0, 0.0
    for index in range(count):
        arrays = (first.positions[index], first.rotations[index], second.positions[index], second.rotations[index])
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("nonfinite forecast cannot be certified")
        position, rotation = pose_replay_error(*arrays[:2], *arrays[2:])
        if position > position_tolerance_m or rotation > rotation_tolerance_rad:
            valid, rejected = index, position
            break
        max_position, max_rotation = max(max_position, position), max(max_rotation, rotation)
    if valid == 0:
        raise RuntimeError("restored current poses disagree before prediction")
    reason = first.stop_reason if valid == len(first.times) else "replay_divergence"
    arrays = [
        np.asarray(a[:valid]).view() for a in (first.times, first.positions, first.rotations, first.qpos, first.qvel)
    ]
    for a in arrays:
        a.setflags(write=False)
    return replace(
        first,
        times=arrays[0],
        positions=arrays[1],
        rotations=arrays[2],
        qpos=arrays[3],
        qvel=arrays[4],
        stop_reason=reason,
        replay_position_error_m=max_position,
        replay_rotation_error_rad=max_rotation,
        rejected_replay_position_error_m=max(rejected, first.rejected_replay_position_error_m),
    )
