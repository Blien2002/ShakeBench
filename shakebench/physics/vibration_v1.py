"""Opt-in Claude-v1 candidate trajectories, separate from the legacy line catalog.

This module freezes explicit construction rules, not verified benchmark numbers.
Only S3 has a general sliding calibration anchor; task-specific limits need E0/E1.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from shakebench.physics.excitation import MotionSample

VERSION = "shakebench.claude_v1.candidate.1"
SOURCE_URL = "https://c.zd878.club/chat/0f32f17a-9765-417e-a2eb-a23de345bb97"
G = 9.81
RAMP_S = 0.5
FIRST_OBSERVATION_S = 1.5
CENTER_M = np.array([0.11, 0.0, 0.299])
ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
NAMES = {"S1": "Rocking", "S2": "Bench", "S3": "Orbital", "S4": "Machinery"}


def cosine_ramp(t):
    """Cosine amplitude ramp and its derivatives, using right limits at zero."""
    t = np.asarray(t, dtype=float)
    u = np.clip(t / RAMP_S, 0, 1)
    inside = (t >= 0) & (t < RAMP_S)
    return (
        np.where(t < 0, 0, (1 - np.cos(np.pi * u)) / 2),
        np.where(inside, np.pi / (2 * RAMP_S) * np.sin(np.pi * u), 0),
        np.where(inside, np.pi**2 / (2 * RAMP_S**2) * np.cos(np.pi * u), 0),
    )


@dataclass(frozen=True)
class CandidateProgram:
    scenario: str
    intensity: float
    seed: int
    frequencies: np.ndarray
    amplitudes: np.ndarray
    phases: np.ndarray
    latents: dict
    plain: bool = False

    def evaluate(self, time):
        t = np.asarray(time, dtype=float)
        if not np.isfinite(t).all():
            raise ValueError("time must be finite")
        shape = t.shape
        tt = t.reshape(-1)
        w = 2 * np.pi * self.frequencies
        angle = tt[:, None, None] * w[None] + self.phases[None]
        carrier = -np.sum(self.amplitudes[None] / w[None] ** 2 * np.sin(angle), axis=-1)
        rate = -np.sum(self.amplitudes[None] / w[None] * np.cos(angle), axis=-1)
        accel = np.sum(self.amplitudes[None] * np.sin(angle), axis=-1)
        r, rd, rdd = cosine_ramp(tt)
        q = r[:, None] * carrier
        qd = r[:, None] * rate + rd[:, None] * carrier
        qdd = r[:, None] * accel + 2 * rd[:, None] * rate + rdd[:, None] * carrier
        if self.scenario == "S1":
            # A single fixed rotation axis commutes with its derivatives, so omega=qdot_rot exactly.
            rp = Rotation.from_rotvec(q[:, 3:]).apply(np.tile(CENTER_M, (len(tt), 1)))
            q[:, :3] = CENTER_M - rp
            qd[:, :3] = -np.cross(qd[:, 3:], rp)
            qdd[:, :3] = -np.cross(qdd[:, 3:], rp) - np.cross(qd[:, 3:], np.cross(qd[:, 3:], rp))
        if self.plain:
            q[:] = qd[:] = qdd[:] = 0
        return MotionSample(q.reshape((*shape, 6)), qd.reshape((*shape, 6)), qdd.reshape((*shape, 6)))

    def record(self):
        record = {
            "version": VERSION,
            "scenario": self.scenario,
            "name": NAMES[self.scenario],
            "intensity": self.intensity,
            "seed": self.seed,
            "plain": self.plain,
            "latents": self.latents,
            "frequencies_hz": self.frequencies.tolist(),
            "acceleration_amplitudes": self.amplitudes.tolist(),
            "phases_rad": self.phases.tolist(),
            "first_observation_s": FIRST_OBSERVATION_S,
            "scoreable": False,
        }
        record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return record


def build_candidate(scenario, intensity, *, seed=0, plain=False):
    """Build an explicit candidate. Intensity units: S1 deg, S2 m/s² per axis, S3/S4 g-normalized.

    Engineering choices: S2 uses 12 independently randomized narrowband tones per axis,
    relative half-bandwidth .1, kappa=1, and exact finite-window RMS over [1.5,61.5) s.
    S4 uses a damped periodic Fourier response (zeta=.1, rho_h=1.5) tapered at 70–80 Hz.
    These choices are implementation conventions, not quotations or validated limits.
    """
    if scenario not in NAMES:
        raise ValueError("unknown candidate scenario")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(intensity, (bool, np.bool_)) or not np.isfinite(intensity) or intensity < 0:
        raise ValueError("intensity must be finite and nonnegative")
    intensity = float(intensity)
    if scenario == "S1" and intensity > 8:
        raise ValueError("S1 amplitude exceeds 8 degrees")
    if scenario == "S2" and 3 * intensity > 0.8 * G:
        raise ValueError("S2 3*v_rms exceeds .8 g (fixed kappa=1)")
    if scenario == "S4" and intensity > 0.8:
        raise ValueError("S4 nominal vertical peak exceeds .8 g")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n = 1 if scenario in ("S1", "S3") else 12 if scenario == "S2" else 320
    f = np.ones((6, n))
    a = np.zeros((6, n))
    p = np.zeros((6, n))
    latents = {
        "intensity_unit": {
            "S1": "deg",
            "S2": "m/s^2 per horizontal axis",
            "S3": "Gamma=R*omega^2/g",
            "S4": "vertical carrier peak/g",
        }[scenario]
    }
    phase = rng.uniform(-np.pi, np.pi)
    if scenario == "S1":
        hz = np.exp(rng.uniform(np.log(0.2), np.log(2)))
        psi = rng.uniform(0, np.pi)
        f[:, 0] = hz
        p[:, 0] = phase
        a[3:5, 0] = np.deg2rad(intensity) * (2 * np.pi * hz) ** 2 * np.array([np.cos(psi), np.sin(psi)])
        latents.update(roll_hz=hz, axis_psi_rad=psi, pivot_deck_m=CENTER_M.tolist())
    elif scenario == "S3":
        lo = max(2.0, np.sqrt(intensity * G / 0.025) / (2 * np.pi))
        if lo > 5:
            raise ValueError("S3 Gamma has no feasible frequency in 2–5 Hz at R<=25 mm")
        hz = rng.uniform(lo, 5.0)
        direction = 1 if rng.uniform() < 0.5 else -1
        f[:, 0] = hz
        p[0, 0] = phase
        p[1, 0] = phase + direction * np.pi / 2
        a[:2, 0] = intensity * G
        latents.update(
            f0_hz=hz,
            radius_m=intensity * G / (2 * np.pi * hz) ** 2,
            direction="cw" if direction == 1 else "ccw",
            feasible_frequency_lower_hz=lo,
        )
    elif scenario == "S2":
        centers = np.exp(rng.uniform(np.log(5), np.log(30), 3))
        times = FIRST_OBSERVATION_S + np.arange(12000) * 0.005
        for axis in range(3):
            f[axis] = centers[axis] * rng.uniform(0.9, 1.1, n)
            p[axis] = rng.uniform(-np.pi, np.pi, n)
            rms = np.sqrt(np.mean(np.sum(np.sin(2 * np.pi * times[:, None] * f[axis] + p[axis]), axis=1) ** 2))
            a[axis] = intensity / rms
        latents.update(
            center_frequencies_hz=centers.tolist(),
            relative_half_bandwidth=0.1,
            kappa=1.0,
            rms_window_s=[1.5, 61.5],
            tones_per_axis=12,
        )
    else:
        fr = np.exp(rng.uniform(np.log(0.5), np.log(5)))
        fn = rng.uniform(20, 60)
        psi = rng.uniform(0, 2 * np.pi)
        times = np.arange(max(4096, int(np.ceil(2 / fr * 80 * 32))))
        times = times / len(times) * (2 / fr)
        for axes, harmonic, scale in [([2], np.arange(1, n + 1), 1.0), ([0, 1], np.arange(n) + 0.5, 1.5)]:
            freq = harmonic * fr
            keep = freq < 80
            freq = freq[keep]
            h = harmonic[keep]
            ratio = freq / fn
            response = ratio**2 / ((1 - ratio**2) + 2j * 0.1 * ratio)
            taper = np.cos(np.clip((freq - 70) / 10, 0, 1) * np.pi / 2) ** 2
            amp = np.abs(response) * taper
            ph = np.angle(response) + h * phase + np.pi / 2
            waveform = np.sum(amp[None] * np.sin(2 * np.pi * times[:, None] * freq + ph), axis=1)
            peaks = (
                np.where(
                    (np.abs(waveform[1:-1]) >= np.abs(waveform[:-2])) & (np.abs(waveform[1:-1]) >= np.abs(waveform[2:]))
                )[0]
                + 1
            )
            peak = float(np.abs(waveform).max())
            for index in peaks:
                fit = minimize_scalar(
                    lambda t: -abs(np.sum(amp * np.sin(2 * np.pi * t * freq + ph))),
                    bounds=(times[index - 1], times[index + 1]),
                    method="bounded",
                    options={"xatol": 1e-13},
                )
                peak = max(peak, -float(fit.fun))
            amp *= intensity * G * scale / (peak * (1 + 1e-12))
            for axis in axes:
                m = len(freq)
                f[axis, :m] = freq
                p[axis, :m] = ph
                a[axis, :m] = amp * (np.cos(psi) if axis == 0 else np.sin(psi) if axis == 1 else 1.0)
        latents.update(
            stroke_hz=fr, fn_hz=fn, psi_rad=psi, rho_h=1.5, zeta=0.1, event_rate_hz=fr, spectrum_cutoff_hz=80.0
        )
    for array in (f, a, p):
        array.setflags(write=False)
    return CandidateProgram(scenario, intensity, int(seed), f, a, p, latents, plain)


def intensity_descriptors(program, *, duration_s=12.0, sample_dt_s=0.001):
    """Describe steady-window motion at the declared workspace center, in SI and g."""
    t = FIRST_OBSERVATION_S + np.arange(int(round(duration_s / sample_dt_s)) + 1) * sample_dt_s
    m = program.evaluate(t)
    rot = Rotation.from_rotvec(m.q[:, 3:].copy())
    rp = rot.apply(np.tile(CENTER_M, (len(t), 1)))
    vel = m.qdot[:, :3] + np.cross(m.qdot[:, 3:], rp)
    accel = m.qdd[:, :3] + np.cross(m.qdd[:, 3:], rp) + np.cross(m.qdot[:, 3:], np.cross(m.qdot[:, 3:], rp))
    dynamic = rot.inv().apply(accel)
    specific = rot.inv().apply(accel + [0, 0, G])
    horizontal = np.linalg.norm(specific[:, :2], axis=1) / G
    vertical = dynamic[:, 2] / G
    excursion = m.q[:, :3] + rp - CENTER_M
    active = (np.abs(program.amplitudes) > 0) & (not program.plain)
    return {
        "center_deck_m": CENTER_M.tolist(),
        "window_s": [float(t[0]), float(t[-1])],
        "horizontal_including_gravity_tilt_peak_g": float(horizontal.max()),
        "horizontal_including_gravity_tilt_rms_g": float(np.sqrt(np.mean(horizontal**2))),
        "vertical_dynamic_peak_g": float(np.max(np.abs(vertical))),
        "vertical_dynamic_rms_g": float(np.sqrt(np.mean(vertical**2))),
        "normal_specific_force_min_g": float((specific[:, 2] / G).min()),
        "tilt_peak_rad": float(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)).max()),
        "center_displacement_peak_m": float(np.linalg.norm(excursion, axis=1).max()),
        "center_speed_peak_m_s": float(np.linalg.norm(vel, axis=1).max()),
        "active_line_max_hz": float(program.frequencies[active].max()) if active.any() else 0.0,
        "dominant_line_hz": (
            float(program.frequencies.flat[np.argmax(np.abs(program.amplitudes))]) if active.any() else 0.0
        ),
        "event_rate_hz": program.latents.get("event_rate_hz"),
        "sample_dt_s": sample_dt_s,
        "definition": "horizontal=norm of table-frame specific force xy; vertical=table-frame dynamic acceleration z",
    }


def plan_levels(critical, e0_upper=None, e1_upper=None, *, validated=(), operational_upper=None):
    """Plan six source multipliers using explicit evidence limits; never certify inserted points.

    ``operational_upper`` supports the user's nominal-task protocol after the
    high-precision reference gate was canceled. Historical callers can still
    supply their E0/E1 limits. These two limit conventions cannot be mixed.
    """
    if operational_upper is not None:
        if e0_upper is not None or e1_upper is not None:
            raise ValueError("operational and historical E0/E1 limits cannot be mixed")
        limits = (critical, operational_upper)
        upper = operational_upper
        basis = "nominal_task_evidence"
    else:
        limits = (critical, e0_upper, e1_upper)
        upper = min(e0_upper, e1_upper) if e0_upper is not None and e1_upper is not None else None
        basis = "historical_E0_E1_evidence"
    if not all(v is not None and np.isfinite(v) and v > 0 for v in limits):
        raise ValueError("critical and evidence limits must be finite and positive")
    values = [a * critical for a in ALPHAS if a * critical <= upper]
    if len(values) < 2:
        return {"status": "BLOCKED_NO_NONZERO_INTERVAL", "levels": []}
    while len(values) < 4:
        widths = np.diff(values)
        i = int(np.argmax(widths))
        values.insert(i + 1, (values[i] + values[i + 1]) / 2)
    return {
        "status": "PLANNED_REQUIRES_EVIDENCE",
        "limit_basis": basis,
        "levels": [
            {"intensity": v, "alpha": v / critical, "status": "VALIDATED" if v in validated else "NOT_TESTED"}
            for v in values
        ],
    }
