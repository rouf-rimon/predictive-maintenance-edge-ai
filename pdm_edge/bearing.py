"""Bearing kinematics + synthetic multi-sensor signal generation.

Reference machine (documented, changeable): 4-pole induction motor,
1480 rpm nominal, SKF 6205 deep-groove ball bearing on the drive end.
Geometry (SKF catalogue values for 6205): 9 balls, ball diameter
7.938 mm, pitch diameter 38.5 mm, contact angle ~0 deg.

Characteristic defect frequencies (fr = shaft frequency):
    BPFO = n/2 * fr * (1 - Bd/Pd)          outer-race pass
    BPFI = n/2 * fr * (1 + Bd/Pd)          inner-race pass
    BSF  = Pd/(2 Bd) * fr * (1 - (Bd/Pd)^2) ball spin
    FTF  = fr/2 * (1 - Bd/Pd)              cage / fundamental train

At 1480 rpm (fr = 24.67 Hz): BPFO 88.1 Hz, BPFI 133.9 Hz,
BSF 57.3 Hz, FTF 9.8 Hz. These are non-integer multiples of fr,
which is exactly why they stand out from 1x/2x shaft harmonics.

Signal model per 0.8 s window (fs = 5120 Hz, N = 4096):
  * radial (x) + axial (z) acceleration in g
  * one phase of motor current in A (CT-clamp channel)
  * bearing housing temperature in degC (slow channel, 1 value/window)

Fault physics encoded:
  * imbalance     -> large radial 1x, small axial, current sidebands 50+/-fr
  * misalignment  -> radial+axial 2x dominant, 1x present, 50+/-2fr sidebands
  * outer race    -> impulse train at BPFO, constant amplitude (fixed load
                     zone), each impact rings the housing resonance
  * inner race    -> impulse train at BPFI, amplitude-modulated at fr
                     (defect rotates through the load zone once per rev)
  * bearing slip  -> impulse timing jitter 1-2 % (real bearings slip;
                     without jitter the synthetic task is unrealistically easy)
  * current       -> 50 Hz fundamental + 3rd/5th harmonics + fault sidebands
                     (motor current signature analysis, MCSA)
  * temperature   -> ambient + load heating + fault heating, overlapping
                     ranges so temperature alone cannot classify
"""
from __future__ import annotations

import numpy as np

FS = 5120          # Hz, standard vibration-analyser rate, Nyquist 2560 Hz
N = 4096           # samples/window -> 0.8 s, df = 1.25 Hz
RPM_NOMINAL = 1480.0
MAINS_HZ = 50.0

CLASSES = ["healthy", "inner_race", "outer_race", "imbalance", "misalignment"]


class Bearing6205:
    n_balls = 9
    ball_d_mm = 7.938
    pitch_d_mm = 38.5
    contact_angle_deg = 0.0

    @classmethod
    def frequencies(cls, rpm: float) -> dict:
        fr = rpm / 60.0
        r = cls.ball_d_mm / cls.pitch_d_mm * np.cos(np.deg2rad(cls.contact_angle_deg))
        return {
            "fr": fr,
            "bpfo": cls.n_balls / 2 * fr * (1 - r),
            "bpfi": cls.n_balls / 2 * fr * (1 + r),
            "bsf": cls.pitch_d_mm / (2 * cls.ball_d_mm) * fr * (1 - r ** 2),
            "ftf": fr / 2 * (1 - r),
        }


def _impulse_train(rng, fault_hz, fr, severity, modulated, resonance_hz):
    """Decaying-resonance impulse train (one axis, in g)."""
    t = np.arange(N) / FS
    period = FS / fault_hz
    impulses = np.zeros(N)
    pos = rng.uniform(0, period)
    while pos < N:
        idx = int(round(pos))
        if idx < N:
            amp = severity * rng.uniform(0.55, 1.0)
            if modulated:  # inner race: load-zone modulation at shaft rate
                amp *= 0.55 + 0.45 * np.cos(2 * np.pi * fr * idx / FS)
            impulses[idx] = amp
        pos += period * rng.normal(1.0, 0.015)  # 1.5 % slip jitter
    # Housing resonance kernel: exponentially decaying sinusoid.
    kt = np.arange(0, int(0.012 * FS)) / FS          # 12 ms ring-down
    tau = rng.uniform(0.0006, 0.0012)
    kernel = np.exp(-kt / tau) * np.sin(2 * np.pi * resonance_hz * kt)
    return np.convolve(impulses, kernel)[:N] * 2.2


def generate_window(rng: np.random.Generator, label: str,
                    severity: float | None = None) -> dict:
    """One labelled multi-sensor window. Severity in [0, 1] for faults."""
    if label not in CLASSES:
        raise ValueError(label)
    sev = 0.0 if label == "healthy" else (
        0.08 + 0.92 * rng.beta(1.6, 2.2) if severity is None else float(severity))
    rpm = RPM_NOMINAL * rng.uniform(0.975, 1.025)     # speed variation
    load = rng.uniform(0.55, 1.0)                     # per-unit load
    f = Bearing6205.frequencies(rpm)
    fr = f["fr"]
    t = np.arange(N) / FS
    ph = rng.uniform(0, 2 * np.pi, size=4)
    resonance = rng.uniform(1500, 2100)               # mounting-dependent

    # --- shaft-order vibration (g) -------------------------------------
    # Amplitudes in g, scaled so healthy velocity RMS sits in ISO zone A
    # (<1.4 mm/s): 0.02 g at 24.7 Hz is already ~0.9 mm/s RMS.
    a1x = rng.uniform(0.010, 0.028) * (0.7 + 0.5 * load)
    a2x = rng.uniform(0.003, 0.012)
    a1z = rng.uniform(0.004, 0.014)
    a2z = rng.uniform(0.002, 0.008)
    # Nuisance variation: real machines carry secondary imperfections.
    # Healthy units sometimes show elevated 1x/2x; faulty units carry
    # random residual orders on top of their primary fault. This overlap
    # is what stops the synthetic task being trivially separable.
    if rng.random() < 0.30:
        a1x += rng.uniform(0.01, 0.05)
    if rng.random() < 0.25:
        a2x += rng.uniform(0.01, 0.045); a2z += rng.uniform(0.005, 0.03)
    if label == "imbalance":
        a1x += 0.04 + 0.20 * sev
        a1z += 0.015 * sev
    elif label == "misalignment":
        a1x += 0.025 + 0.07 * sev
        a2x += 0.04 + 0.15 * sev
        a1z += 0.02 + 0.06 * sev
        a2z += 0.035 + 0.13 * sev
    x = (a1x * np.sin(2 * np.pi * fr * t + ph[0])
         + a2x * np.sin(4 * np.pi * fr * t + ph[1])
         + 0.004 * np.sin(6 * np.pi * fr * t + ph[2]))
    z = (a1z * np.sin(2 * np.pi * fr * t + ph[3])
         + a2z * np.sin(4 * np.pi * fr * t + ph[1]))

    # --- bearing defect impulses ---------------------------------------
    if label == "outer_race":
        imp = _impulse_train(rng, f["bpfo"], fr, sev, False, resonance)
        x += imp; z += 0.35 * imp
    elif label == "inner_race":
        imp = _impulse_train(rng, f["bpfi"], fr, sev, True, resonance)
        x += imp; z += 0.35 * imp

    # --- noise: white sensor noise + low-frequency process noise -------
    noise = rng.uniform(0.008, 0.045)
    x += rng.normal(0, noise, N) + 0.008 * np.sin(2 * np.pi * 3.7 * t + ph[0])
    z += rng.normal(0, noise, N)
    x += rng.uniform(0, 0.012) * np.sin(2 * np.pi * 100 * t + ph[3])  # mains hum
    # Occasional weak interference line near a defect frequency
    # (neighbouring machine) — a classic false-alarm source.
    if rng.random() < 0.15:
        f_int = rng.choice([f["bpfo"], f["bpfi"]]) * rng.uniform(0.98, 1.02)
        x += rng.uniform(0.004, 0.016) * np.sin(2 * np.pi * f_int * t + ph[2])
    # Sensor mounting gain / axis cross-talk variation.
    gain_x, gain_z = rng.uniform(0.7, 1.35), rng.uniform(0.6, 1.3)
    x, z = gain_x * x + 0.08 * z, gain_z * z + 0.08 * x

    # --- motor current (A), one phase via CT clamp ----------------------
    i1 = 3.4 * load                                   # rated ~3.4 A phase
    cur = (i1 * np.sin(2 * np.pi * MAINS_HZ * t + ph[1])
           + 0.04 * i1 * np.sin(6 * np.pi * MAINS_HZ * t)
           + 0.025 * i1 * np.sin(10 * np.pi * MAINS_HZ * t))
    sb = {"imbalance": (fr, 0.055), "misalignment": (2 * fr, 0.05),
          "outer_race": (f["bpfo"], 0.022), "inner_race": (f["bpfi"], 0.022),
          "healthy": (fr, 0.012)}[label]
    sb_amp = sb[1] * sev * i1 if label != "healthy" else sb[1] * i1
    for sgn in (-1, +1):
        cur += sb_amp * np.sin(2 * np.pi * (MAINS_HZ + sgn * sb[0]) * t + ph[2])
    cur += rng.uniform(0, 0.02) * i1 * np.sin(2*np.pi*(MAINS_HZ-fr)*t+ph[0])  # load oscillation
    cur += rng.normal(0, 0.012 * i1, N)

    # --- temperature (degC): ambient + load + fault heating -------------
    fault_heat = {"healthy": 0, "imbalance": 3, "misalignment": 9,
                  "outer_race": 14, "inner_race": 16}[label] * sev
    temp = rng.uniform(24, 40) + 14 * load + fault_heat + rng.normal(0, 1.8)

    return {"label": label, "severity": sev, "rpm": rpm, "load": load,
            "x_g": x, "z_g": z, "current_a": cur, "temp_c": float(temp),
            "freqs": {k: v * rng.normal(1.0, 0.004) for k, v in f.items()},
            "freqs_true": f}
