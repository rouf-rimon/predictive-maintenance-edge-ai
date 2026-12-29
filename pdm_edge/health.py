"""Health index, anomaly thresholds, alarm state machine, RUL model, MQTT.

Alarm design (industrial practice, cf. ISO 20816 velocity zones):
  * two independent criteria must agree for ALARM: the ML classifier
    (fault probability) AND a physics threshold (velocity RMS zone or
    envelope defect SNR) — this is what keeps false alarms down when a
    single sensor drifts;
  * persistence: N consecutive windows before escalating, fewer to clear
    only after hysteresis band is crossed (debounce both ways);
  * states NORMAL -> WATCH -> ALARM -> CRITICAL, never skipping WATCH
    on the way up except for a hard velocity trip (machine protection).
"""
from __future__ import annotations

import json

import numpy as np

# ISO 20816-3, Group 2 (medium machines), rigid foundation, mm/s RMS.
ISO_ZONES = {"A_B": 1.4, "B_C": 2.8, "C_D": 4.5}


def iso_zone(velocity_mm_s: float) -> str:
    if velocity_mm_s < ISO_ZONES["A_B"]:
        return "A"
    if velocity_mm_s < ISO_ZONES["B_C"]:
        return "B"
    if velocity_mm_s < ISO_ZONES["C_D"]:
        return "C"
    return "D"


def health_index(feats: dict) -> float:
    """Scalar degradation indicator in [0, ~1.5]; 1.0 = failure threshold.

    Log-compressed envelope defect amplitude (bearing damage grows
    roughly exponentially, so log(HI) is near-linear in time — the RUL
    model exploits that) blended with velocity zone and temperature."""
    defect = max(feats["env_bpfo_g"], feats["env_bpfi_g"])
    hi_defect = np.log1p(defect / 0.015) / np.log1p(0.10 / 0.015)
    hi_vel = feats["vib_velocity_mm_s"] / ISO_ZONES["C_D"]
    hi_tmp = max(0.0, feats["tmp_excess_c"]) / 18.0
    return float(0.65 * hi_defect + 0.20 * hi_vel + 0.15 * hi_tmp)


class AlarmStateMachine:
    STATES = ["NORMAL", "WATCH", "ALARM", "CRITICAL"]

    def __init__(self, persist_up=3, persist_down=5):
        self.state = "NORMAL"
        self.persist_up = persist_up
        self.persist_down = persist_down
        self._up = 0; self._down = 0

    def _desired(self, fault_prob, velocity, defect_snr, hi):
        # ISO zone B is acceptable for long-term operation, so velocity
        # alone only raises WATCH from zone C (2.8 mm/s). Early bearing
        # faults barely move overall velocity at all (impacts are
        # high-frequency) — the envelope SNR criterion catches those.
        if velocity >= 7.1 or hi >= 1.0:         # hard trip / end of life
            return "CRITICAL"
        physics_bad = velocity >= ISO_ZONES["B_C"] or defect_snr >= 8.0
        if fault_prob >= 0.80 and physics_bad and hi >= 0.45:
            return "ALARM"
        if fault_prob >= 0.50 or velocity >= ISO_ZONES["B_C"] \
                or defect_snr >= 5.0:
            return "WATCH"
        return "NORMAL"

    def update(self, fault_prob, velocity_mm_s, defect_snr, hi=0.0) -> str:
        want = self._desired(fault_prob, velocity_mm_s, defect_snr, hi)
        cur_i, want_i = self.STATES.index(self.state), self.STATES.index(want)
        if want == "CRITICAL":                   # protection: no debounce
            self.state, self._up, self._down = want, 0, 0
        elif want_i > cur_i:
            self._up += 1; self._down = 0
            if self._up >= self.persist_up:
                self.state, self._up = self.STATES[cur_i + 1], 0
        elif want_i < cur_i:
            self._down += 1; self._up = 0
            if self._down >= self.persist_down:
                self.state, self._down = self.STATES[cur_i - 1], 0
        else:
            self._up = self._down = 0
        return self.state


# ---------------------------------------------------------------- RUL ----
def fit_rul(days, hi, threshold=1.0):
    """Exponential degradation fit: log(HI) = a + b*t (least squares).

    Returns dict with predicted failure day, RUL from last observation,
    and a residual-based 80 % interval on the crossing day. Bearing
    spall growth is commonly modelled exponential/Weibull; with sparse
    edge data the 2-parameter exponential is the defensible choice."""
    days = np.asarray(days, float); hi = np.asarray(hi, float)
    # Prognostics starts after detection: fit only the degrading segment
    # (HI above the healthy noise floor), else the flat healthy period
    # dilutes the growth rate and RUL is wildly overestimated.
    # Time-based segment selection (not value-based, which would bias
    # the fit): start at first crossing of the detection level and keep
    # every point after it.
    above = np.where(hi > 0.18)[0]
    start = int(above[0]) if len(above) else 0
    ok = np.zeros(len(hi), bool); ok[start:] = hi[start:] > 0.02
    if ok.sum() < 5:
        ok = hi > 0.02
    if ok.sum() < 5:
        return None
    t, y = days[ok], np.log(hi[ok])
    A = np.vstack([np.ones_like(t), t]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = coef
    if b <= 1e-6:
        return {"failure_day": float("inf"), "rul_days": float("inf"),
                "growth_per_day": float(b), "ci80": (float("inf"),) * 2}
    resid = y - A @ coef
    sigma = float(np.std(resid)) if len(resid) > 2 else 0.1
    t_fail = (np.log(threshold) - a) / b
    # 80 % interval from residual spread propagated through the crossing.
    dt = 1.28 * sigma / b
    return {"failure_day": float(t_fail),
            "rul_days": float(max(0.0, t_fail - days.max())),
            "growth_per_day": float(b),
            "ci80": (float(t_fail - dt), float(t_fail + dt)),
            "fit_sigma_log": sigma}


def simulate_degradation(rng, life_days=None, observe_frac=1.0):
    """One synthetic bearing life: HI trajectory with exponential growth,
    measurement noise and occasional load-driven bumps. Returns
    (days, hi, true_failure_day). Used to score the RUL estimator over
    many lives instead of cherry-picking one curve."""
    life = life_days or rng.uniform(45, 95)
    days = np.arange(0, int(life * observe_frac) + 1, dtype=float)
    # HI starts ~0.08-0.15 and reaches 1.0 at end of life.
    hi0 = rng.uniform(0.08, 0.15)
    b = np.log(1.0 / hi0) / life
    hi = hi0 * np.exp(b * days) * np.exp(rng.normal(0, 0.10, len(days)))
    bumps = (rng.random(len(days)) < 0.04) * rng.uniform(0.05, 0.2, len(days))
    return days, hi + bumps, float(life)


# --------------------------------------------------------------- MQTT ----
def mqtt_payload(device_id, ts_iso, label, fault_prob, feats, hi,
                 alarm_state, rul_days=None):
    """Alarm/telemetry payload for topic pdm/<device>/telemetry.

    Kept small (< 512 B) for constrained links; raw waveforms are NOT
    streamed — only features + verdict (that is the point of edge AI).
    A separate pdm/<device>/alarm message is published on state change
    with QoS 1 + retained flag; telemetry is QoS 0. See firmware spec."""
    payload = {
        "device": device_id, "ts": ts_iso, "schema": 1,
        "state": alarm_state, "fault": label,
        "fault_prob": round(float(fault_prob), 3),
        "health_index": round(float(hi), 3),
        "velocity_mm_s": round(float(feats["vib_velocity_mm_s"]), 2),
        "iso_zone": iso_zone(feats["vib_velocity_mm_s"]),
        "env_bpfo_g": round(float(feats["env_bpfo_g"]), 4),
        "env_bpfi_g": round(float(feats["env_bpfi_g"]), 4),
        "current_rms_a": round(float(feats["cur_rms_a"]), 2),
        "temp_c": round(float(feats["tmp_c"]), 1),
    }
    if rul_days is not None and np.isfinite(rul_days):
        payload["rul_days"] = round(float(rul_days), 1)
    return payload


def validate_payload(p: dict) -> bool:
    required = {"device", "ts", "schema", "state", "fault", "fault_prob",
                "health_index", "velocity_mm_s", "iso_zone"}
    if not required.issubset(p):
        return False
    if p["state"] not in AlarmStateMachine.STATES:
        return False
    if not (0.0 <= p["fault_prob"] <= 1.0):
        return False
    return len(json.dumps(p).encode()) < 512
