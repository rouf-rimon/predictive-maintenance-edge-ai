# Learning notes — Predictive Maintenance Edge AI

Study notes for Rouf: the theory behind this project, in the order an
interviewer will probe it. Every claim here is exercised by code in
`pdm_edge/` and tests in `tests/`.

## 1. FFT essentials
- Sampling: fs must exceed 2× the highest frequency of interest
  (Nyquist). We use fs = 5120 Hz → Nyquist 2560 Hz, covering the
  ~1.8 kHz housing resonance. Anti-alias filter (fc ≈ 2 kHz) *before*
  the ADC — aliasing cannot be undone in software.
- Window length N = 4096 → frequency resolution Δf = fs/N = 1.25 Hz,
  window time 0.8 s. Trade-off: longer window = finer Δf but slower
  response and more sensitivity to speed drift during the window.
- Hann window reduces spectral leakage (a pure tone not exactly on a
  bin smears across neighbours); amplitude correction divides by the
  window sum. We use Hann everywhere and correct for it.
- Acceleration → velocity: divide each spectral component by 2πf
  (integration in frequency domain), ignore <10 Hz (1/f blow-up).
  Velocity RMS is the ISO 20816 severity quantity; acceleration is
  better for high-frequency bearing impacts. Know which to use when.

## 2. Bearing defect frequencies
For n balls, ball diameter Bd, pitch diameter Pd, contact angle θ,
shaft frequency fr:
- BPFO = n/2 · fr · (1 − Bd/Pd·cosθ) — outer-race defect
- BPFI = n/2 · fr · (1 + Bd/Pd·cosθ) — inner-race defect
- BSF = Pd/(2Bd) · fr · (1 − (Bd/Pd)²) — ball spin
- FTF = fr/2 · (1 − Bd/Pd) — cage
6205 @1480 rpm: fr 24.7, BPFO 88.1, BPFI 133.9, BSF 57.3, FTF 9.8 Hz.
Key facts: defect frequencies are **non-integer multiples of fr**
(that's how you distinguish them from shaft harmonics); BPFO+BPFI = n·fr;
real bearings slip 1–2 %, so lines are slightly smeared/shifted —
search a tolerance band, never one exact bin. Inner-race defects are
amplitude-modulated at fr (defect rotates through the load zone) →
sidebands at BPFI ± fr. Outer-race defects sit in a fixed load zone →
constant amplitude. That difference is visible in `data/signals.png`.

## 3. Envelope analysis (demodulation)
Defect impacts are short pulses: broadband, low energy, buried under
1×/2× in the raw FFT. But each impact rings a structural resonance.
Recipe: band-pass around the resonance (here 1200–2400 Hz) → Hilbert
transform → envelope magnitude → FFT of envelope. The impact
*repetition rate* (BPFO/BPFI) appears as a sharp line. This is the
single most important technique in bearing diagnostics — and the
reason sensor bandwidth/mounting matter: a magnet-mounted or
low-bandwidth MEMS sensor kills the resonance band. Kurtosis/crest
factor are cheap time-domain cousins (impulsiveness detectors).

## 4. Fault signatures summary
| Fault | Vibration | Current (MCSA) | Temperature |
|---|---|---|---|
| Imbalance | radial 1× large | 50±fr sidebands | slight |
| Misalignment | 2× radial+axial, 1× present | 50±2fr | moderate |
| Outer race | envelope BPFO + harmonics | 50±BPFO (weak) | rises late |
| Inner race | envelope BPFI ± fr sidebands | 50±BPFI (weak) | rises late |
MCSA: faults modulate air-gap flux → sidebands around the 50 Hz
fundamental. Weaker than vibration but the CT clamp is cheap, isolated
and retrofit-friendly — ablation showed +2.7 pts on incipient faults.

## 5. Edge ML choices
- Physics features + random forest vs raw-signal CNN: with ~10³
  labelled windows and a 9.4 KB model budget, trees win; they also
  explain themselves (feature importance ≈ physics ranking).
- Quantisation: tree thresholds → int8 per-feature scale. Splits sit
  between classes, so accuracy delta ≈ 0 (measured, not assumed).
  Neural nets need activation calibration; trees don't.
- Latency budget: FFTs dominate (~6×4096-pt), tree traversal is
  ≤320 comparisons. Always budget the whole chain, not just the model.
- Data reduction is the business case: <512 B/min verdict vs
  ~2.7 GB/day raw. Edge inference is a bandwidth/power decision first.
- Domain gap: synthetic ≠ real. Measure feature-distribution shift on
  healthy real data before quoting accuracy. This honesty is a
  differentiator in interviews — most student projects claim 99 %.

## 6. RUL / prognostics
- Health index first (scalar, monotonic-ish), then trend model.
  Bearing spall growth ≈ exponential → log(HI) linear in time →
  2-parameter fit, threshold crossing = failure estimate.
- Fit only after detection (flat healthy period dilutes growth rate).
- Always report an interval; a point RUL without uncertainty is a lie.
- Score prognostics over many lives (MAE/MAPE at a stated prediction
  horizon), never one curve. Ours: MAE 4.1 d at 60 % of life (sim).

## 7. Interview questions to be ready for
1. Why envelope analysis instead of just FFT? (§3)
2. BPFO vs BPFI — formulas, values for 6205, why non-integer orders? (§2)
3. Why fs = 5120 Hz and N = 4096? What breaks if fs = 1000 Hz? (§1)
4. Overall velocity was zone B at failure — is ISO 20816 useless?
   (No: velocity judges imbalance/misalignment severity; envelope
   detects early bearing faults. Different tools, both kept.)
5. Why random forest, not a neural net / SVM / k-NN? (§5; k-NN needs
   the training set on-device, SVM support vectors similar issue.)
6. Your accuracy is 99.5 % — do you believe it? (Pipeline correctness
   on physics-matched synthetic data; field number comes after TP-09
   domain-gap measurement. Incipient-fault and ablation numbers are
   the meaningful ones.)
7. How do you avoid false alarms? (Dual criteria ML+physics,
   persistence/hysteresis, ISO-zone semantics, showcase spike demo.)
8. Model size/latency/power on the MCU? (9.4 KB int8, est. 10–20 ms,
   duty-cycled; assumptions + verification tests stated.)
9. What does temperature add? (Nothing to classification — ablation;
   health index/RUL/redundancy. Saying so builds credibility.)
10. How would you validate on real hardware? (Test plan TP-01…TP-10,
    seeded faults, healthy-baseline shift measurement first.)
11. Variable-speed drive — what changes? (Order tracking / resampling
    by shaft angle; defect freqs scale with rpm; tach input needed.)
12. Why MQTT QoS1 retained for alarms, QoS0 telemetry? (Alarm must
    survive broker/client restart; telemetry is superseded next minute.)

## 8. German vocabulary (for Werkstudent interviews)
Zustandsüberwachung (condition monitoring) · vorausschauende
Instandhaltung (predictive maintenance) · Wälzlager (rolling bearing) ·
Außenring/Innenring (outer/inner race) · Unwucht (imbalance) ·
Fehlausrichtung (misalignment) · Hüllkurvenanalyse (envelope analysis) ·
Schwinggeschwindigkeit (vibration velocity) · Restlebensdauer
(remaining useful life) · Stromzange (CT clamp) · Abtastrate (sample
rate) · Grenzwert (threshold) · Fehlalarm (false alarm).
