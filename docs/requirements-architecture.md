# Requirements & architecture

## Problem
Unplanned motor/bearing failure is a top cause of line stops. Route-based
vibration checks (monthly, handheld) miss fast-developing bearing spalls;
continuous raw streaming is bandwidth- and power-prohibitive. This node
does physics-based feature extraction + ML classification **on the edge**
and sends only a verdict + health trend.

## Functional requirements
| ID | Requirement | Verified by |
|---|---|---|
| R1 | Detect + classify: healthy, inner-race, outer-race, imbalance, misalignment | simulation eval (99.47 % synthetic test); hardware phase: seeded-fault rig |
| R2 | Incipient-fault sensitivity: ≥90 % detection at severity ≥0.10 (sim scale) | fault-injection sweep: 96 % @0.10 |
| R3 | No single-window false alarms (persistence + dual criteria) | unit test + showcase day-10 spike rejected |
| R4 | Health index + RUL estimate with uncertainty interval | 60 synthetic lives: MAE 4.1 d @60 % life |
| R5 | Edge budget: model <32 KB, inference <100 ms/window, <1 KB/min uplink | 9.4 KB quantised, est. 10–20 ms, <512 B |
| R6 | MQTT telemetry/alarm/status contract, TLS | payload schema test |
| R7 | Honest labelling: simulated vs measured never blurred | README + this doc |

## Non-goals
Safety interlock / protection relay; variable-speed order tracking
(assumes near-constant speed, ±2.5 % modelled); multi-bearing
localisation; cloud training pipeline (offline training, edge inference).

## Architecture
```mermaid
flowchart LR
  subgraph Node["Edge node (STM32H723)"]
    ACC[ADXL1002 x/z] --> ADC[ADC+DMA<br/>5120 Hz, 4096]
    CT[SCT-013 CT clamp] --> ADC
    PT[PT100] --> FE
    ADC --> FE[FFT + envelope<br/>30 physics features]
    FE --> RF[Random forest<br/>9.4 KB int8]
    RF --> AL[Alarm state machine<br/>+ health index/RUL]
  end
  AL -- "MQTT <512 B/min" --> BR[Broker]
  BR --> DASH[Dashboard]
  BR --> CMMS[Maintenance ticket]
```

## Key design decisions
1. **Physics features + trees, not raw-signal deep learning.** 30
   interpretable features (envelope BPFO/BPFI lines, 1x/2x orders,
   current sidebands, load-compensated temperature) train on hundreds
   of windows, export to 9.4 KB, and every split can be explained to a
   maintenance engineer. A CNN on raw waveforms would need orders of
   magnitude more (real, labelled) fault data that does not exist yet.
2. **Envelope analysis for bearings, velocity for ISO zones.** Overall
   velocity barely moves for early bearing faults (showcase: zone B at
   failure) — envelope SNR detects them weeks earlier. Both criteria
   are kept; neither alone is sufficient.
3. **Dual-criterion alarms.** ML probability AND a physics threshold,
   with persistence/hysteresis. Kills single-sensor-drift false alarms.
4. **Fusion where it pays.** Ablation: current sidebands add +2.7 pts
   on incipient faults; temperature adds nothing to classification
   (kept for health index/RUL and redundancy). Reported, not hidden.
5. **Prognostics after detection.** RUL fit starts at the detection
   crossing; fitting the flat healthy period dilutes growth rate and
   overestimates life — measured during development, fixed, documented.
