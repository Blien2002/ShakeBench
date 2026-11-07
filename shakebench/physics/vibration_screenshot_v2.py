"""Explicit screenshot-aligned protocol; legacy modes and task rules stay intact.

Select ``mode=claude_screenshot_v2`` with a scenario and intensity in mode_params. Gamma is
only a switch: 0 is paired Plain, 1 enables the stated intensity. S2 intensity is
SI acceleration RMS PER HORIZONTAL AXIS, not the horizontal vector RMS.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from shakebench.physics.vibration_v1 import CENTER_M, FIRST_OBSERVATION_S, G, build_candidate, cosine_ramp

MODE = "claude_screenshot_v2"
VERSION = "shakebench.screenshot_protocol.2"
DT = 0.005


def _series(times, frequencies, amplitudes, phases, *, ramp):
    """Scalar vertical acceleration, with ramp derivatives and bounded memory."""
    result = []
    w = 2 * np.pi * frequencies
    for block in np.array_split(times, max(1, int(np.ceil(len(times) / 512)))):
        angle = block[:, None] * w + phases
        sine, cosine = np.sin(angle), np.cos(angle)
        if ramp:
            r, rd, rdd = cosine_ramp(block)
            # At the right boundary also include the ramp's left-limit
            # acceleration: the cosine amplitude ramp is C1, not C2.
            rdd = np.where(block == 0.5, -np.pi**2 / (2 * 0.5**2), rdd)
            value = ((r[:, None] - rdd[:, None] / w**2) * sine - 2 * rd[:, None] / w * cosine) @ amplitudes
        else:
            value = sine @ amplitudes
        result.extend(value)
    return np.asarray(result)


def certify_machinery(base):
    """Bound all-time vertical acceleration, including startup, by Lipschitz enclosure.

    A grid maximum plus derivative_bound * grid_spacing / 2 encloses every
    intersample value. The carrier is periodic with period 2/stroke_hz. This is
    waveform construction, not a physics timestep/refinement experiment.
    """
    active = base.amplitudes[2] != 0
    f, a, p = base.frequencies[2, active], base.amplitudes[2, active], base.phases[2, active]
    w = 2 * np.pi * f
    period = 2 / base.latents["stroke_hz"]
    spacing = 1 / (80 * 128)
    nr, ns = int(np.ceil(0.5 / spacing)), int(np.ceil(period / spacing))
    ramp_t = np.linspace(0, 0.5, nr + 1)
    steady_t = np.linspace(0.5, 0.5 + period, ns + 1)
    ramp_peak = float(np.max(np.abs(_series(ramp_t, f, a, p, ramp=True))))
    steady_peak = float(np.max(np.abs(_series(steady_t, f, a, p, ramp=False))))
    rd, rdd, rddd = np.pi, 2 * np.pi**2, 4 * np.pi**3
    ramp_lipschitz = float(np.sum(np.abs(a) * (w + 3 * rd + 3 * rdd / w + rddd / w**2)))
    steady_lipschitz = float(np.sum(np.abs(a) * w))
    bound = max(ramp_peak + ramp_lipschitz * 0.5 / nr / 2, steady_peak + steady_lipschitz * period / ns / 2)
    scale = min(1.0, base.intensity * G / (bound * (1 + 1e-10))) if bound else 1.0
    amplitudes = np.array(base.amplitudes * scale, copy=True)
    amplitudes.setflags(write=False)
    certificate = {
        "method": "grid_max_plus_global_derivative_bound_times_half_spacing",
        "ramp_window_s": [0, 0.5],
        "carrier_period_s": period,
        "maximum_grid_spacing_s": spacing,
        "both_ramp_boundary_limits_included": True,
        "vertical_all_time_upper_bound_g": bound * scale / G,
        "common_xyz_amplitude_scale": scale,
        "rho_h_definition": "horizontal_vector_carrier_peak / vertical_carrier_peak",
        "rho_h": 1.5,
        "gamma_peak_definition": "all-time vertical acceleration upper bound / g, including ramp",
    }
    return replace(base, amplitudes=amplitudes), certificate


def build_protocol(vibration):
    """Validate an explicit version selection before any environment is created."""
    params = dict(vibration.get("mode_params", {}))
    allowed = {
        "scenario",
        "intensity",
        "amp_deg",
        "h_rms_per_axis_m_s2",
        "Gamma",
        "gamma_peak",
        "plain",
        "excitation_seed",
    }
    if set(params) - allowed:
        raise ValueError(f"Unknown claude_v1 parameters: {sorted(set(params) - allowed)}")
    scenario = params.get("scenario")
    names = {"S1": "amp_deg", "S2": "h_rms_per_axis_m_s2", "S3": "Gamma", "S4": "gamma_peak"}
    if scenario not in names:
        raise ValueError("claude_v1 requires scenario S1, S2, S3 or S4")
    key = names[scenario]
    supplied = [k for k in names.values() if k in params]
    if any(k != key for k in supplied):
        raise ValueError("Intensity parameter belongs to another scenario")
    intensity = params.get(key, params.get("intensity"))
    if "intensity" in params and key in params and params[key] != params["intensity"]:
        raise ValueError("Conflicting intensity aliases")
    if (
        isinstance(intensity, (bool, np.bool_))
        or not isinstance(intensity, (int, float, np.number))
        or not np.isfinite(intensity)
        or intensity <= 0
    ):
        raise ValueError("A positive nominal intensity is required, including paired Plain")
    gamma = vibration.get("gamma", 0.0)
    if isinstance(gamma, (bool, np.bool_)) or gamma not in (0.0, 1.0):
        raise ValueError("claude_v1 gamma is only 0=Plain or 1=configured intensity")
    if vibration.get("t0_s", 0) != 0:
        raise ValueError("claude_v1 requires t0_s=0; legacy time offsets cannot silently migrate")
    if vibration.get("gamma_definition", "screenshot_intensity_v2") != "screenshot_intensity_v2":
        raise ValueError("Legacy Gamma definitions cannot be silently applied to claude_v1 intensities")
    seed = vibration.get("seed", 0)
    if "excitation_seed" in params and (
        isinstance(params["excitation_seed"], bool) or not isinstance(params["excitation_seed"], (int, np.integer))
    ):
        raise ValueError("excitation_seed must be an integer")
    if "excitation_seed" in params and params["excitation_seed"] != seed:
        raise ValueError("mode_params excitation_seed differs from the state excitation_seed")
    plain = params.get("plain", gamma == 0)
    if not isinstance(plain, bool) or gamma != int(not plain):
        raise ValueError("Conflicting Plain/gamma selection")
    base = build_candidate(scenario, intensity, seed=seed, plain=False)
    certificate = None
    if scenario == "S4":
        base, certificate = certify_machinery(base)
    return ProtocolProgram(replace(base, plain=plain), params, certificate)


class ProtocolProgram:
    """Trajectory duck type shared by DeckDriver and MJWarp's host pose upload."""

    protocol_version = VERSION
    first_observation_s = FIRST_OBSERVATION_S
    mode = MODE
    t0 = 0.0

    def __init__(self, base, params, certificate):
        self.base, self.mode_params, self.certificate = base, dict(params), certificate
        self.seed, self.plain = base.seed, base.plain
        self._clock, self._elapsed_override = lambda: 0.0, None

    def evaluate(self, time):
        return self.base.evaluate(time)

    def bind_clock(self, clock):
        self._clock = clock

    def set_elapsed(self, time_s):
        self._elapsed_override = float(time_s)

    def to_dict(self):
        nominal = replace(self.base, plain=False).record()
        end = float(self._clock()) if self._elapsed_override is None else self._elapsed_override
        effective = self.base.record()
        effective["nominal_acceleration_amplitudes"] = nominal["acceleration_amplitudes"]
        if self.plain:
            effective["acceleration_amplitudes"] = np.zeros_like(self.base.amplitudes).tolist()
        effective.pop("sha256")
        effective.update(
            protocol_version=VERSION,
            mode=MODE,
            excitation_seed=self.seed,
            gamma_definition="screenshot_intensity_v2",
            gamma_switch=0 if self.plain else 1,
            nominal_intensity=self.base.intensity,
            effective_intensity=0.0 if self.plain else self.base.intensity,
            intensity_semantics="S1 degrees; S2 SI RMS per horizontal axis; S3 Gamma; S4 all-time vertical peak bound/g",
            s2_horizontal_vector_rms_factor=np.sqrt(2),
            s2_vertical_to_each_horizontal_axis_rms=1.0,
            rho_h_definition="horizontal_vector_carrier_peak / vertical_carrier_peak",
            rho_h=1.5,
            nominal_event_rate_hz=self.base.latents.get("event_rate_hz"),
            authored_event_rate_hz=(0.0 if self.plain else self.base.latents.get("event_rate_hz")),
            event_rate_method="authored stroke frequency, not detected contact events",
            all_time_peak_certificate=self.certificate,
            full_episode_descriptors=describe(self, 0.0, end),
            policy_window_descriptors=describe(self, FIRST_OBSERVATION_S, max(FIRST_OBSERVATION_S, end)),
        )
        identity = {k: v for k, v in effective.items() if not k.endswith("_descriptors")}
        effective["program_hash"] = hashlib.sha256(
            json.dumps(identity, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return effective


def describe(program, start, end):
    """Statistics of commanded workspace-center motion over the actual episode window."""
    times = start + np.arange(max(1, int(np.floor((end - start) / DT + 1e-7)) + 1)) * DT
    horizontal, vertical, tilt, displacements, speeds, components = [], [], [], [], [], []
    for t in np.array_split(times, max(1, int(np.ceil(len(times) / 256)))):
        m = program.evaluate(t)
        rot = Rotation.from_rotvec(m.q[:, 3:].copy())
        rp = rot.apply(np.tile(CENTER_M, (len(t), 1)))
        velocity = m.qdot[:, :3] + np.cross(m.qdot[:, 3:], rp)
        acceleration = m.qdd[:, :3] + np.cross(m.qdd[:, 3:], rp) + np.cross(m.qdot[:, 3:], np.cross(m.qdot[:, 3:], rp))
        dynamic = rot.inv().apply(acceleration)
        specific = rot.inv().apply(acceleration + [0, 0, G])
        horizontal.extend(np.linalg.norm(specific[:, :2], axis=1) / G)
        vertical.extend(dynamic[:, 2] / G)
        tilt.extend(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)))
        displacements.extend(np.linalg.norm(m.q[:, :3] + rp - CENTER_M, axis=1))
        speeds.extend(np.linalg.norm(velocity, axis=1))
        components.extend(np.column_stack((specific[:, :2], dynamic[:, 2])) / G)
    values = np.asarray(components)
    spectrum = np.sum(np.abs(np.fft.rfft(values - values.mean(axis=0), axis=0)) ** 2, axis=1)
    frequency = np.fft.rfftfreq(len(times), DT)
    dominant = (
        float(frequency[1 + np.argmax(spectrum[1:])]) if len(spectrum) > 1 and spectrum[1:].max() > 1e-24 else 0.0
    )
    return {
        "requested_window_s": [start, end],
        "sampled_window_s": [float(times[0]), float(times[-1])],
        "sample_count": len(times),
        "sample_rate_hz": 200,
        "center_deck_m": CENTER_M.tolist(),
        "horizontal_specific_peak_g": float(np.max(horizontal)),
        "horizontal_specific_rms_g": float(np.sqrt(np.mean(np.square(horizontal)))),
        "vertical_dynamic_peak_g": float(np.max(np.abs(vertical))),
        "vertical_dynamic_rms_g": float(np.sqrt(np.mean(np.square(vertical)))),
        "tilt_peak_rad": float(np.max(tilt)),
        "center_displacement_peak_m": float(np.max(displacements)),
        "center_speed_peak_m_s": float(np.max(speeds)),
        "dominant_frequency_hz": dominant,
        "dominant_frequency_method": "demeaned_rfft_max_sum_power_of_horizontal_specific_xy_and_vertical_dynamic_z; DC excluded",
        "frequency_resolution_hz": 1 / (len(times) * DT),
        "scope": "commanded trajectory, sampled peaks; horizontal includes gravity tilt; vertical excludes gravity",
    }


def is_protocol(program):
    return getattr(program, "protocol_version", None) == VERSION


def prepare_cpu_environment(env, program, *, defer_warmup=False):
    """Keep warmup outside the policy budget and bind actual-window metadata."""
    if not is_protocol(program):
        return
    geometry = getattr(env, "geometry_profile", None)
    if geometry is not None and (
        geometry.get("worktable_mount") != "rigid"
        or not np.allclose(geometry["table_top_pos_m"], CENTER_M, rtol=0, atol=1e-12)
    ):
        raise ValueError("Screenshot protocol requires the declared rigid-table workspace center")
    program.bind_clock(lambda: float(env.sim.data.time))
    if defer_warmup:
        return
    action = np.zeros(env.action_dim)
    action[-1] = -1
    for _ in range(30):
        env.step(action)
    if not np.isclose(float(env.sim.data.time), FIRST_OBSERVATION_S, rtol=0, atol=1e-8):
        raise ValueError("Protocol first observation must be at 1.5s")
