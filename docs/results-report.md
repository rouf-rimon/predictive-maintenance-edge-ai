# Results report (simulation)

All figures from `python3 run_all.py`, seed-fixed, stored in
`data/metrics.json`. **Synthetic data throughout — no hardware measured.**

## Classifier (held-out 750 windows, 150/class)
- Accuracy **99.47 %**; per-class F1: healthy 0.987, inner-race 1.000,
  outer-race 1.000, imbalance 0.987, misalignment 1.000.
- Only confusions: healthy ↔ imbalance (2+2) — residual-unbalance
  nuisance overlap, exactly where physics says the boundary is fuzzy.
- k-NN baseline 98.13 % (and it would need the full training set on
  the MCU — the forest is 9.4 KB quantised).
- Incipient faults only (severity 0.05–0.30): **94.67 %**.

## Why so high — and why not to over-claim it
Features are physics-matched to the fault models (envelope lines at the
exact defect frequencies), so synthetic classes are highly separable
even with nuisance variation (mounting gain, secondary orders,
interference lines, slip jitter, speed/load spread, tach error).
Real machines add transfer-path, mounting, lubrication and multi-fault
effects the simulator does not model. Treat 99.47 % as "pipeline
correctness", not field accuracy. The honest field-relevant numbers
are the severity sweep and the ablation below.

## Sensor-fusion ablation
| Sensors | Test acc | Incipient-fault acc |
|---|---|---|
| Vibration only | 99.33 % | 92.67 % |
| + Current (MCSA) | 99.47 % | **95.33 %** |
| + Temperature (full fusion) | 99.33 % | 95.33 % |

Current sidebands earn their place (+2.7 pts where it matters).
Temperature does not help classification — it stays for the health
index, RUL and sensor-redundancy, and that is stated plainly.

## Fault injection (bearing classes, 80 windows/point)
Detection (any-fault): 1 % @ severity 0, 33 % @0.05, 79 % @0.075,
**96 % @0.10**, 100 % @≥0.15. Minimum reliably detectable defect
≈ 0.10 on the simulation severity scale; below that the envelope line
sinks into the noise/interference floor.

## RUL
60 synthetic lives, prediction at 60 % of true life: **MAE 4.1 days,
bias +2.0 days, MAPE 5.7 %**. Showcase trajectory: RUL fit at day 50
predicted failure day 61 (80 % CI 52–70) vs true day 72 — early, inside
a wide interval; the interval is part of the answer, not decoration.

## Degradation showcase (76 days, outer-race)
Defect onset day 18 → **WATCH day 25 → ALARM day 43 → CRITICAL day 65
→ failure day 72**: 47 days of warning, 29 days at ALARM or above.
A day-10 healthy spike (velocity 4.95 mm/s, zone D, classifier said
imbalance) produced **no alarm** — persistence + dual criteria working
as designed. Overall velocity was still only ISO zone B at failure,
demonstrating why velocity-only monitoring misses bearing faults.

## Edge budget
40 trees, depth 8, 1,348 nodes → 16.2 KB float / **9.4 KB int8**,
quantisation accuracy delta 0.00 pts on synthetic test. Python predict
0.20 ms/window; MCU estimate 10–20 ms/window (assumptions in
firmware-spec). Uplink <512 B/min vs ~2.7 GB/day raw.
