"""Feature extraction: time domain, FFT orders, envelope spectrum, MCSA.

Envelope analysis (the key bearing technique): defect impacts are short
and broadband, so in the raw FFT they hide under shaft harmonics. The
standard remedy is to band-pass around a structural resonance
(1200-2400 Hz here), take the Hilbert envelope, and FFT the envelope:
the repetition rate of the impacts (BPFO/BPFI) then appears as a clean
spectral line. Implemented with numpy FFTs only, so the same algorithm
maps 1:1 onto CMSIS-DSP (arm_rfft_fast_f32 + Hilbert via FFT) on the MCU.

Feature groups (for the sensor-fusion ablation):
  vib_* / env_* / ord_*   vibration only
  cur_*                   + current (MCSA sidebands)
  tmp_*                   + temperature (incl. load-compensated excess)
"""
from __future__ import annotations

import numpy as np

from .bearing import FS, MAINS_HZ

G = 9.80665
BAND = (1200.0, 2400.0)   # resonance band for envelope analysis


def _hann(n):
    return np.hanning(n)


def amp_spectrum(sig, fs=FS):
    """Single-sided amplitude spectrum with Hann window correction."""
    n = len(sig)
    w = _hann(n)
    spec = np.fft.rfft((sig - sig.mean()) * w)
    amp = 2.0 * np.abs(spec) / w.sum()
    amp[0] /= 2.0
    return np.fft.rfftfreq(n, 1 / fs), amp


def peak_near(freqs, amp, target, tol_bins=2):
    df = freqs[1] - freqs[0]
    i = int(round(target / df))
    lo, hi = max(0, i - tol_bins), min(len(amp), i + tol_bins + 1)
    return float(amp[lo:hi].max()) if hi > lo else 0.0


def band_rms(freqs, amp, lo, hi):
    m = (freqs >= lo) & (freqs <= hi)
    return float(np.sqrt(np.sum(amp[m] ** 2) / 2.0)) if m.any() else 0.0


def envelope_spectrum(sig, fs=FS, band=BAND):
    """Band-pass -> Hilbert envelope -> amplitude spectrum of envelope."""
    n = len(sig)
    spec = np.fft.rfft(sig - sig.mean())
    freqs = np.fft.rfftfreq(n, 1 / fs)
    spec[(freqs < band[0]) | (freqs > band[1])] = 0.0
    bp = np.fft.irfft(spec, n)
    # Analytic signal via FFT (Hilbert): double positive frequencies.
    full = np.fft.fft(bp)
    h = np.zeros(n); h[0] = 1.0; h[1:n // 2] = 2.0; h[n // 2] = 1.0
    env = np.abs(np.fft.ifft(full * h))
    ef, ea = amp_spectrum(env, fs)
    return ef, ea, env


def velocity_rms_mm_s(sig_g, fs=FS):
    """Overall velocity RMS (ISO 20816 quantity) by spectral integration."""
    freqs, amp = amp_spectrum(sig_g * G, fs)     # m/s^2 amplitude spectrum
    m = freqs >= 10.0
    vel_amp = amp[m] / (2 * np.pi * freqs[m])    # m/s per component
    return float(np.sqrt(np.sum(vel_amp ** 2) / 2.0) * 1000.0)


def _kurtosis(v):
    v = v - v.mean()
    return float(np.mean(v ** 4) / (np.mean(v ** 2) ** 2 + 1e-12))


def extract(win: dict) -> tuple[np.ndarray, list[str]]:
    """Return (feature vector, names) for one generated window dict."""
    x, z, cur = win["x_g"], win["z_g"], win["current_a"]
    f = win["freqs"]; fr = f["fr"]
    fx, ax = amp_spectrum(x)
    fz, az = amp_spectrum(z)
    fc, ac = amp_spectrum(cur)
    ef, ea, env = envelope_spectrum(x)

    a1x = peak_near(fx, ax, fr); a2x = peak_near(fx, ax, 2 * fr)
    i1 = peak_near(fc, ac, MAINS_HZ)
    env_floor = float(np.median(ea[(ef > 20) & (ef < 500)]) + 1e-9)
    feats = {
        # vibration, time domain
        "vib_rms_g": float(np.sqrt(np.mean(x ** 2))),
        "vib_peak_g": float(np.max(np.abs(x))),
        "vib_crest": float(np.max(np.abs(x)) / (np.sqrt(np.mean(x ** 2)) + 1e-9)),
        "vib_kurtosis": _kurtosis(x),
        "vib_rms_z_g": float(np.sqrt(np.mean(z ** 2))),
        "vib_axial_ratio": float(np.sqrt(np.mean(z ** 2)) /
                                 (np.sqrt(np.mean(x ** 2)) + 1e-9)),
        "vib_velocity_mm_s": velocity_rms_mm_s(x),
        # shaft orders
        "ord_1x_g": a1x,
        "ord_2x_g": a2x,
        "ord_3x_g": peak_near(fx, ax, 3 * fr),
        "ord_2x_1x_ratio": a2x / (a1x + 1e-9),
        "ord_axial_2x_g": peak_near(fz, az, 2 * fr),
        "ord_axial_1x_g": peak_near(fz, az, fr),
        # envelope / bearing defect frequencies
        "env_rms_g": float(np.sqrt(np.mean(env ** 2))),
        "env_kurtosis": _kurtosis(env),
        "env_bpfo_g": peak_near(ef, ea, f["bpfo"]),
        "env_bpfo_2h_g": peak_near(ef, ea, 2 * f["bpfo"]),
        "env_bpfi_g": peak_near(ef, ea, f["bpfi"]),
        "env_bpfi_2h_g": peak_near(ef, ea, 2 * f["bpfi"]),
        "env_bpfo_snr": peak_near(ef, ea, f["bpfo"]) / env_floor,
        "env_bpfi_snr": peak_near(ef, ea, f["bpfi"]) / env_floor,
        "vib_hf_band_g": band_rms(fx, ax, *BAND),
        # motor current signature analysis
        "cur_rms_a": float(np.sqrt(np.mean(cur ** 2))),
        "cur_thd": float(np.hypot(peak_near(fc, ac, 3 * MAINS_HZ),
                                  peak_near(fc, ac, 5 * MAINS_HZ)) / (i1 + 1e-9)),
        "cur_sb_fr": (peak_near(fc, ac, MAINS_HZ - fr) +
                      peak_near(fc, ac, MAINS_HZ + fr)) / (i1 + 1e-9),
        "cur_sb_2fr": (peak_near(fc, ac, MAINS_HZ - 2 * fr) +
                       peak_near(fc, ac, MAINS_HZ + 2 * fr)) / (i1 + 1e-9),
        "cur_sb_bpfo": (peak_near(fc, ac, MAINS_HZ - f["bpfo"]) +
                        peak_near(fc, ac, MAINS_HZ + f["bpfo"])) / (i1 + 1e-9),
        "cur_sb_bpfi": (peak_near(fc, ac, MAINS_HZ - f["bpfi"]) +
                        peak_near(fc, ac, MAINS_HZ + f["bpfi"])) / (i1 + 1e-9),
        # temperature, incl. load-compensated excess (fusion feature:
        # expected housing temp from current draw, residual = fault heat)
        "tmp_c": float(win["temp_c"]),
        "tmp_excess_c": float(win["temp_c"] - (31.5 + 4.1 * np.sqrt(np.mean(cur ** 2)) * 1.414)),
    }
    names = list(feats.keys())
    return np.array([feats[k] for k in names], dtype=float), names


def feature_group(name: str) -> str:
    if name.startswith("cur_"):
        return "current"
    if name.startswith("tmp_"):
        return "temperature"
    return "vibration"
