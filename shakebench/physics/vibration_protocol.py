"""Explicit old-standard L1 adapter, preserving the original generator and clock.

``claude_v1`` protocol 3 delegates to ``scenario_lines_v1 / canonical_v2``.
The former screenshot protocol remains explicitly available as
``claude_screenshot_v2``; old protocol-2 datasets cannot silently resume as L1.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.physics import vibration_scenarios as legacy
from shakebench.physics.deck import (
    rotation_vector_to_spatial_angular_acceleration,
    rotation_vector_to_spatial_angular_velocity,
)

MODE = "claude_v1"
VERSION = "shakebench.legacy_l1_protocol.3"
SCREENSHOT_MODE = "claude_screenshot_v2"
SCREENSHOT_VERSION = "shakebench.screenshot_protocol.2"
CENTER_M = np.array([0.11, 0.0, 0.299])
G = 9.80665  # Standard gravity used by the original S4 generator; no physics change.
DT = 0.005


def resolved_l1_params(scenario):
    """Read original signature defaults and catalog overrides without drawing RNG."""
    if scenario not in legacy.REGISTRY:
        raise ValueError("claude_v1 requires scenario S1, S2, S3 or S4")
    spec = legacy.REGISTRY[scenario]
    result = {k: p.default for k, p in inspect.signature(spec.builder).parameters.items() if k != "seed"}
    result.update(spec.defaults)
    return result


def _hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def build_protocol(vibration):
    """Keep parsing, RNG order, phases and ramp in the original L1 implementation."""
    if vibration.get("mode") == SCREENSHOT_MODE:
        from shakebench.physics.vibration_screenshot_v2 import build_protocol as build_screenshot

        return build_screenshot(vibration)
    params = vibration.get("mode_params", {})
    if not isinstance(params, Mapping):
        raise ValueError("mode_params must be an object")
    params = dict(params)
    allowed = {
        "scenario",
        "level",
        "params",
        "latents",
        "scenario_catalog_version",
        "reference_level",
        "plain",
        "excitation_seed",
    }
    if set(params) - allowed:
        raise ValueError(
            f"Unknown L1 parameters: {sorted(set(params) - allowed)}; screenshot intensities require claude_screenshot_v2"
        )
    if params.get("reference_level", "L1") != "L1":
        raise ValueError("claude_v1 protocol 3 supports only the old standard L1")
    if isinstance(params.get("level", 1), bool) or params.get("level", 1) != 1:
        raise ValueError("old standard L1 requires level=1")
    gamma = vibration.get("gamma", 0.0)
    if isinstance(gamma, (bool, np.bool_)) or gamma not in (0.0, 1.0):
        raise ValueError("L1 gamma is only 0=paired Plain or 1=old standard L1")
    seed = vibration.get("seed", 0)
    if "excitation_seed" in params and (
        isinstance(params["excitation_seed"], (bool, np.bool_))
        or not isinstance(params["excitation_seed"], (int, np.integer))
        or params["excitation_seed"] != seed
    ):
        raise ValueError("excitation_seed must equal the state seed as an integer")
    plain = params.get("plain", gamma == 0)
    if not isinstance(plain, bool) or plain != (gamma == 0):
        raise ValueError("Conflicting Plain/gamma selection")
    raw = {
        k: v for k, v in params.items() if k in {"scenario", "level", "params", "latents", "scenario_catalog_version"}
    }
    from shakebench.physics.calibration import build_vibration_program

    # No waveform copy, additional RNG calls, Gamma calibration, pivot correction,
    # peak certificate or amplitude rescaling. The original parser is authoritative.
    base = build_vibration_program({**vibration, "mode": legacy.SCENARIO_MODE, "mode_params": raw})
    defaults = resolved_l1_params(raw["scenario"])
    if any(value != defaults[key] for key, value in raw.get("params", {}).items()):
        raise ValueError(f"Only old standard L1 parameters are allowed: {defaults}")
    if "latents" in raw and raw["latents"] != base.mode_params["latents"]:
        raise ValueError("Replay latents disagree with original seeded L1 generation")
    return ProtocolProgram(base, params, defaults)


class ProtocolProgram:
    """Thin trajectory adapter; every six-axis sample comes from the old program."""

    protocol_version = VERSION
    first_observation_s = 0.0
    mode = MODE

    def __init__(self, base, params, resolved):
        self.base, self.mode_params, self.resolved_params = base, dict(params), dict(resolved)
        self.seed, self.t0, self.plain = base.seed, base.t0, base.gamma_requested == 0
        self._clock, self._elapsed_override = lambda: 0.0, None

    def evaluate(self, time):
        return self.base.evaluate(time)

    sample = motion = __call__ = evaluate

    def evaluate_carrier(self, time):
        return self.base.evaluate_carrier(time)

    def bind_clock(self, clock):
        self._clock = clock

    def set_elapsed(self, time_s):
        if not np.isfinite(time_s) or time_s < 0:
            raise ValueError("episode elapsed time must be finite and nonnegative")
        self._elapsed_override = float(time_s)

    def to_dict(self):
        end = float(self._clock()) if self._elapsed_override is None else self._elapsed_override
        original = self.base.to_dict()
        timeline = {
            "ramp_type": original["ramp_type"],
            "ramp_duration_s": original["ramp_duration_s"],
            "additional_warmup_s": 0.0,
            "policy_start_s": 0.0,
            "first_observation_s": 0.0,
            "t0_semantics": "carrier phase offset only; ramp and episode clock remain at zero",
        }
        identity = {
            "protocol_version": VERSION,
            "mode": MODE,
            "reference_level": "L1",
            "scenario_catalog_version": legacy.SCENARIO_CATALOG_VERSION,
            "mode_params": self.mode_params,
            "resolved_params": self.resolved_params,
            "excitation_seed": self.seed,
            "t0_s": self.t0,
            "plain": self.plain,
            "gamma_definition": self.base.gamma_definition,
            "gamma_requested": self.base.gamma_requested,
            "timeline": timeline,
            "original_program": original,
        }
        rate = self.base.mode_params["latents"].get("stroke_hz")
        return {
            **identity,
            "original_program_hash": _hash(original),
            "program_hash": _hash(identity),
            "nominal_event_rate_hz": rate,
            "authored_event_rate_hz": 0.0 if self.plain else rate,
            "event_rate_method": "original seeded stroke frequency; not detected contacts",
            "s2_rms_semantics": "SI m/s^2 per-axis line-energy RMS; not exact finite-window RMS",
            "rho_h_definition": "original sampled horizontal vector carrier peak / vertical carrier peak",
            "gravity_unit_m_s2": G,
            "full_episode_descriptors": describe(self, 0.0, end),
            "policy_window_descriptors": describe(self, self.first_observation_s, end),
            "validation_scope": "commanded trajectory only; non-Plain task response remains unvalidated",
        }


def describe(program, start, end):
    """Sample commanded center motion with the existing SO(3) derivative mapping."""
    times = start + np.arange(max(1, int(np.floor((end - start) / DT + 1e-7)) + 1)) * DT
    m = program.evaluate(times)
    rot = Rotation.from_rotvec(m.q[:, 3:].copy())
    rp = rot.apply(np.tile(CENTER_M, (len(times), 1)))
    if np.any(m.q[:, 3:]) or np.any(m.qdot[:, 3:]) or np.any(m.qdd[:, 3:]):
        omega = np.array([rotation_vector_to_spatial_angular_velocity(q[3:], v[3:]) for q, v in zip(m.q, m.qdot)])
        alpha = np.array(
            [
                rotation_vector_to_spatial_angular_acceleration(q[3:], v[3:], a[3:])
                for q, v, a in zip(m.q, m.qdot, m.qdd)
            ]
        )
    else:
        omega = alpha = np.zeros((len(times), 3))
    velocity = m.qdot[:, :3] + np.cross(omega, rp)
    acceleration = m.qdd[:, :3] + np.cross(alpha, rp) + np.cross(omega, np.cross(omega, rp))
    dynamic = rot.inv().apply(acceleration)
    specific = rot.inv().apply(acceleration + [0, 0, G])
    horizontal = np.linalg.norm(specific[:, :2], axis=1) / G
    vertical = dynamic[:, 2] / G
    values = np.column_stack((specific[:, :2], dynamic[:, 2])) / G
    spectrum = np.sum(np.abs(np.fft.rfft(values - values.mean(axis=0), axis=0)) ** 2, axis=1)
    frequency = np.fft.rfftfreq(len(times), DT)
    dominant = (
        float(frequency[1 + np.argmax(spectrum[1:])]) if len(spectrum) > 1 and spectrum[1:].max() > 1e-24 else 0.0
    )
    return {
        "requested_window_s": [start, end],
        "sampled_window_s": [float(times[0]), float(times[-1])],
        "sample_count": len(times),
        "sample_rate_hz": 1 / DT,
        "center_deck_m": CENTER_M.tolist(),
        "horizontal_specific_peak_g": float(horizontal.max()),
        "horizontal_specific_rms_g": float(np.sqrt(np.mean(horizontal**2))),
        "vertical_dynamic_peak_g": float(np.abs(vertical).max()),
        "vertical_dynamic_rms_g": float(np.sqrt(np.mean(vertical**2))),
        "tilt_peak_rad": float(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)).max()),
        "center_displacement_peak_m": float(np.linalg.norm(m.q[:, :3] + rp - CENTER_M, axis=1).max()),
        "center_speed_peak_m_s": float(np.linalg.norm(velocity, axis=1).max()),
        "dominant_frequency_hz": dominant,
        "dominant_frequency_method": "demeaned_rfft_max_sum_power_of_horizontal_specific_xy_and_vertical_dynamic_z; DC excluded",
        "frequency_resolution_hz": 1 / (len(times) * DT),
        "scope": "commanded sampled peaks; horizontal includes gravity tilt; vertical excludes gravity; deck-origin rotation pivot",
    }


def protocol_version_for_mode(mode):
    return {MODE: VERSION, SCREENSHOT_MODE: SCREENSHOT_VERSION}.get(mode)


def is_protocol(program):
    return getattr(program, "protocol_version", None) in (VERSION, SCREENSHOT_VERSION)


def prepare_cpu_environment(env, program, *, defer_warmup=False):
    """Bind the actual clock; L1 starts immediately, as the original did."""
    if not is_protocol(program):
        return
    geometry = getattr(env, "geometry_profile", None)
    if geometry is not None and (
        geometry.get("worktable_mount") != "rigid"
        or not np.allclose(geometry["table_top_pos_m"], CENTER_M, rtol=0, atol=1e-12)
    ):
        raise ValueError("Explicit protocol requires the declared rigid-table workspace center")
    program.bind_clock(lambda: float(env.sim.data.time))
    program._elapsed_override = None
    if defer_warmup:
        return
    action = np.zeros(env.action_dim)
    action[-1] = -1
    for _ in range(int(round(program.first_observation_s * 20))):
        env.step(action)
    if not np.isclose(float(env.sim.data.time), program.first_observation_s, rtol=0, atol=1e-8):
        raise ValueError("Protocol first observation differs from its declared clock")
