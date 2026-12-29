"""Vibration feature extraction for edge predictive maintenance.

Pure-Python (no numpy) so it runs in CI and can be ported to an MCU.
"""
import math


def rms(samples):
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def crest_factor(samples):
    r = rms(samples)
    return max(abs(s) for s in samples) / r if r else 0.0


def kurtosis(samples):
    n = len(samples)
    mean = sum(samples) / n
    var = sum((s - mean) ** 2 for s in samples) / n
    return sum((s - mean) ** 4 for s in samples) / n / var ** 2 if var else 0.0


def health_alert(samples, rms_limit=2.5):
    return rms(samples) > rms_limit


if __name__ == "__main__":
    healthy = [0.1, -0.1, 0.2, -0.2] * 25
    faulty = [3.0, -3.0, 3.5, -3.5] * 25
    assert not health_alert(healthy) and health_alert(faulty)
    assert crest_factor(healthy) > 1
    print("features checks passed")
