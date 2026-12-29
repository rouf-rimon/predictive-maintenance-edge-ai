# Predictive Maintenance Edge AI — Multi-Sensor Fusion, RUL & Edge Inference

Industrial-style condition-monitoring node for a 4-pole motor
(1480 rpm, SKF 6205 bearing): **2-axis vibration + motor current +
temperature fusion**, envelope-analysis bearing diagnostics, MCSA
current sidebands, a random-forest classifier exported to the MCU,
health-index/RUL trending, and dual-criterion MQTT alarms.

> **Status: simulation + hardware-ready design phase.**
> Signal models, feature extraction, ML, RUL, alarm logic, firmware
> concept, sensor selection and test plan are complete and tested in
> simulation. Physical hardware bring-up is the next phase — **no
> measurement claims are made until then.** Every number below is
> labelled simulated, and the limitations section says plainly why
> synthetic accuracy will not transfer 1:1 to a real machine.

![Signals](data/signals.png)
![Results](data/results.png)

## Simulated results
| Metric | Value (simulation) |
|---|---|
| Fault classification (5 classes, 750 held-out windows) | **99.47 %** accuracy |
| Incipient faults only (severity 0.05–0.30) | 94.67 % |
| Sensor fusion gain (current sidebands, incipient faults) | 92.67 % → **95.33 %** |
| Min. reliably detectable bearing defect | severity ≈ 0.10 (96 % detection) |
| RUL prediction @60 % of life (60 synthetic lives) | MAE **4.1 days**, MAPE 5.7 % |
| Degradation showcase | WATCH day 25 → ALARM 43 → failure 72 (47 d warning) |
| Edge model | 40 trees, **9.4 KB** int8-quantised, Δaccuracy 0.00 pts |
| Inference | 0.20 ms/window (Python); est. 10–20 ms on STM32H7 |
| Uplink | <512 B/min vs ~2.7 GB/day raw (≈4000× reduction) |

Full analysis: [docs/results-report.md](docs/results-report.md) ·
raw numbers: [data/metrics.json](data/metrics.json)

## How it works
Bearing defects repeat at kinematic frequencies that are *not* shaft
harmonics — for a 6205 at 1480 rpm: **BPFO 88.1 Hz** (outer race),
**BPFI 133.9 Hz** (inner race). Each defect impact rings the housing
resonance (~1.8 kHz); band-pass + Hilbert envelope + FFT turns that
into a clean spectral line at BPFO/BPFI. Imbalance shows as radial 1×,
misalignment as radial+axial 2×, and all faults modulate the motor
current at 50 ± fault-frequency (MCSA). Thirty such physics features
feed a random forest (hand-implemented in numpy — no sklearn — so the
edge export format and quantisation are explicit). A health index
blends defect amplitude, ISO 20816 velocity zone and load-compensated
temperature; an exponential fit to its trend gives RUL with an
uncertainty interval. Alarms need ML probability **and** a physics
threshold, sustained over consecutive windows — single spikes don't
alarm (demonstrated in the showcase).

```mermaid
flowchart LR
  subgraph Node["Edge node (STM32H723)"]
    ACC[ADXL1002 x/z] --> ADC[ADC+DMA 5120 Hz]
    CT[SCT-013 CT clamp] --> ADC
    PT[PT100] --> FE
    ADC --> FE[FFT + envelope<br/>30 features]
    FE --> RF[Random forest<br/>9.4 KB int8]
    RF --> AL[Alarm + HI/RUL]
  end
  AL -- MQTT <512 B/min --> DASH[Dashboard / CMMS]
```
Requirements & decisions: [docs/requirements-architecture.md](docs/requirements-architecture.md) ·
Sensors, sampling, edge budget, MQTT: [docs/firmware-spec.md](docs/firmware-spec.md) ·
Test plan: [docs/test-plan.md](docs/test-plan.md)

## Repository layout
```
pdm_edge/    bearing.py (kinematics + synthetic multi-sensor generator)
             features.py (FFT orders, envelope spectrum, MCSA, fusion)
             classifier.py (random forest + k-NN baseline, edge export)
             health.py (health index, alarm FSM, RUL, MQTT payload)
run_all.py   end-to-end pipeline -> metrics, charts, dashboard data
firmware/    STM32H7 firmware concept (sampling, inference, MQTT)
dashboard/   single-file HTML dashboard (embedded simulated data)
data/        metrics.json, dashboard.csv, signals/results/dashboard.png,
             model_export.json (trees for MCU)
tests/       16 unit tests (all passing)
docs/        requirements, firmware spec, test plan, results report
```

## Run the simulation (no hardware)
```bash
python3 run_all.py                     # ~30 s: train, evaluate, charts
python3 -m unittest discover -s tests -v
open dashboard/index.html
```
Requires Python 3.10+, numpy, matplotlib (charts only). No sklearn —
the classifier is implemented in `pdm_edge/classifier.py`.

## BOM (prototype node, approx.)
| Item | € |
|---|---|
| STM32H723 Nucleo / custom board | 25 |
| ADXL1002 accel ×2 (radial+axial) | 36 |
| SCT-013-030 CT clamp | 8 |
| PT100 + MAX31865 | 12 |
| Anti-alias / burden passives, connectors | 8 |
| Enclosure, cable, mounting studs | 15 |
| **Total** | **~104** |
Low-cost variant (ESP32-S3 + ICM-42688-P): ~€45, noisier — see spec.

## Limitations (honest)
- **Synthetic data.** Features are physics-matched to the fault models,
  so 99.47 % proves pipeline correctness, not field accuracy. Real
  transfer paths, mounting, lubrication, combined faults and
  variable-speed operation will degrade it; TP-09 in the test plan
  measures the domain gap on healthy real data before any real claim.
- Temperature does **not** improve classification in ablation (kept for
  health index/RUL/redundancy). Reported, not hidden.
- RUL assumes exponential degradation after detection; showcase
  prediction was 11 days early (inside its stated 80 % interval).
- Firmware is a design concept mirroring the tested Python reference;
  not yet compiled/flashed. Latency/power are estimates with stated
  assumptions, to be measured (TP-04/TP-05).
- Near-constant speed assumed (±2.5 % modelled); no order tracking.
- Advisory system only — not a safety interlock, no SIL claim.

## Roadmap
Hardware bring-up (TP-01…TP-10) → seeded-fault rig (unbalance mass,
shim misalignment, damaged bearing) → domain-gap recalibration →
7-day real-machine soak → Modbus/OPC-UA gateway variant for PLC/SCADA.
