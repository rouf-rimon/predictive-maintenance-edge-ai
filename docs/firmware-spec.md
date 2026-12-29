# Firmware & sensor specification (hardware-ready design)

> Status: design + simulation. Nothing here has been built or measured
> yet; every performance figure is an estimate with its assumptions
> stated, to be verified in bring-up (docs/test-plan.md).

## Why this is not "another vibration demo"
The earlier motor-condition portfolio project stops at FFT + threshold.
This node adds: **multi-sensor fusion** (vibration ×2 axes + motor
current + temperature), **physics-matched features** (envelope defect
lines, MCSA sidebands), a **trained classifier exported to the MCU**,
a **health index + RUL trend**, and an **edge budget** (model bytes,
latency, power) — the parts that decide whether PdM works in a plant.

## Sensor selection
| Channel | Choice (industrial tier) | Why | Low-cost tier |
|---|---|---|---|
| Vibration radial+axial | ADXL1002 analog MEMS, ±50 g, 11 kHz BW, stud/epoxy mount on bearing housing | flat response past the 1.5–2.1 kHz resonance band; analog out → MCU ADC, no ODR ceiling; survives impact peaks (healthy ~0.1 g, defect peaks >1 g) | ICM-42688-P (SPI, 8 kHz ODR) on ESP32-S3 — noisier, ±16 g |
| Current | SCT-013-030 split-core CT clamp, 30 A/1 V, burden + RC | galvanic isolation, retrofit without breaking the conductor; one phase is enough for sideband analysis | same (already cheap, ~€8) |
| Temperature | PT100 + MAX31865 (SPI), glued/bolted to housing | ±0.5 °C class, industrial standard | DS18B20 (±0.5 °C, slower) |
| Speed | VFD feedback / tachometer pulse, else nameplate rpm | defect frequencies scale with rpm; ±0.4 % tach error already modelled in simulation | nameplate only |
| MCU | STM32H723 (480 MHz Cortex-M7, 1 MB SRAM, FPU, CMSIS-DSP) | deterministic FFT, Ethernet option, industrial temp range | ESP32-S3 (WiFi built in, weaker ADC) |

Rejected: ADXL355/357 (excellent noise, but 4 kHz ODR caps Nyquist at
2 kHz — inside the resonance band we need); piezo IEPE (best practice
in plants, but needs IEPE excitation + charge amp, cost/complexity for
a prototype); MPU-6050-class IMUs (noise density and bandwidth too poor
for envelope analysis — the classic student-project trap).

## Sampling spec
- fs = 5120 Hz all fast channels, synchronised scan (x, z, current),
  4096 samples = 0.8 s window, Δf = 1.25 Hz (resolves BPFO 88.1 Hz
  from 3×fr = 74 Hz and from BPFI 133.9 Hz with wide margin).
- Anti-alias: 2-pole RC, fc ≈ 2 kHz per channel before ADC.
- Duty cycle: one window per 60 s (PdM trends are slow; continuous
  streaming buys nothing and costs power/bandwidth). Alarm latency
  worst case ≈ 3 windows persistence ≈ 3 min — acceptable for PdM,
  **not** a protection relay; hard trip path is separate.
- ADC: 16-bit (STM32H7) with oversampling off; accel scaled so ±10 g
  uses full range (defect peaks ≪ clipping, healthy signal still
  ≫ LSB: 0.01 g ≈ 33 LSB).

## Edge inference budget (estimates, assumptions stated)
| Item | Value | Basis |
|---|---|---|
| Model, float thresholds | 1,348 nodes × 12 B = **16.2 KB** flash | exported trees, measured in simulation |
| Model, int8-quantised thresholds | 1,348 × 7 B = **9.4 KB** | per-feature int8 scale; accuracy unchanged on synthetic test (99.47 % → 99.47 %) |
| Sample buffer | 4096 × 3 ch × 2 B = 24 KB SRAM | double-buffered ×2 = 48 KB |
| FFT working buffer | 4096 complex float = 32 KB | CMSIS-DSP in-place |
| Compute per window | ~6 × 4096-pt FFT + features + ≤320 tree comparisons | Python reference: predict 0.20 ms/window on desktop |
| MCU latency estimate | **~10–20 ms** per window @480 MHz | 49,152 butterflies/FFT, ~15 cycles/butterfly assumption; verify with DWT cycle counter in bring-up (TP-04) |
| Duty cycle | 0.8 s sample + ~0.02 s compute per 60 s | — |
| Average power estimate | ~15–30 mW node (sleep-dominated) | STM32H7 stop mode + sensor standby; measure in TP-05 |
| Uplink | <512 B JSON/window ≈ 0.7 MB/day | vs 3 ch × 5120 Hz × 2 B ≈ 2.7 GB/day raw — edge inference is a ~4000× data reduction |

Quantisation note: tree thresholds quantise gracefully because splits
sit in low-density regions between classes; the trainer re-scores the
quantised model so the delta is measured, not assumed. A neural net
would need TFLite Micro + int8 activation calibration for no proven
gain on 30 physics features — trees are the right edge model here.

## MQTT contract
- `pdm/<device>/telemetry` QoS 0, every window: features + verdict
  (schema in `pdm_edge/health.py:mqtt_payload`, example in
  `data/metrics.json`).
- `pdm/<device>/alarm` QoS 1, retained, on state change only.
- `pdm/<device>/status` LWT `offline`, retained `online` on connect.
- TLS 8883, per-device credentials; raw waveform upload only on
  explicit diagnostic request (separate topic, rate-limited).

## Safety / installation notes
- CT clamp is isolated; **never** open-circuit a CT secondary under
  load (SCT-013 has internal burden — still treat with respect).
- No mains wiring by the node: current via clamp, power via isolated
  24 V DC plant supply or PoE. Vibration sensor mounting must not
  disturb bearing seals; cable strain relief against fatigue.
- This node advises maintenance; it must not be wired as a safety
  interlock (no SIL claim).
