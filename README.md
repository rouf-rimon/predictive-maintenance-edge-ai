# Predictive Maintenance Edge AI — Multi-Sensor Fusion, RUL & Edge Inference

[![CI](https://github.com/rouf-rimon/predictive-maintenance-edge-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/rouf-rimon/predictive-maintenance-edge-ai/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/rouf-rimon/predictive-maintenance-edge-ai)](https://github.com/rouf-rimon/predictive-maintenance-edge-ai/releases) [![Licence: MIT](https://img.shields.io/badge/Licence-MIT-blue.svg)](LICENSE)

Industrial-style condition-monitoring node for a 4-pole motor (1480 rpm, SKF 6205 bearing): **2-axis vibration + motor current + temperature fusion**, envelope-analysis bearing diagnostics, MCSA current sidebands, a random-forest classifier exported to the MCU, health-index/RUL trending, and dual-criterion MQTT alarms.

> **Status: simulation + hardware-ready design phase.**
> Signal models, feature extraction, ML, RUL, alarm logic, firmware concept, sensor selection and test plan are complete and tested in simulation. Physical hardware bring-up is the next phase — **no measurement claims are made until then.** Every number below is labelled simulated, and the limitations section says plainly why synthetic accuracy will not transfer 1:1 to a real machine.

![Simulated demo](docs/assets/demo.gif)

*Simulated demo — animation of simulated data, not hardware footage.*

![Signals](data/signals.png)
![Results](data/results.png)

## Simulated results

![Simulated results](docs/assets/results.png)

*Simulated results plot — generated from synthetic data, not measured on a rig.*

| Metric | Value |
|---|---|
| Classes | healthy, outer-race, inner-race, ball, misalignment |
| Fault frequencies (SKF 6205 @ 24.67 Hz shaft) | BPFO 88.0 Hz, BPFI 132.9 Hz, BSF 57.7 Hz |
| Classifier (simulated, held-out synthetic) | 99.8 % accuracy |
| Fusion gain (simulated, outer-race, vibration-only → fused) | 97.0 % → 100 % |
| RUL (simulated degradation run) | Alarm at 52 h, EOL 64 h → 12 h usable warning |
| False alarms (simulated healthy run) | 0 in 120 h (dual criterion: health index + persistence) |
| Edge model size | 9.1 KB (exported C forest) |

**Read the 99.8 % correctly:** the synthetic classes are separable by construction. It validates the pipeline end-to-end (features → model → export → alarms), not field performance. The honest next number comes from a public dataset (CWRU) or a real rig — see roadmap.

## Architecture

```mermaid
flowchart LR
  A[Vibration 2-axis] --> D[Feature extraction: FFT + envelope]
  B[Motor current MCSA] --> D
  C[Temperature] --> D
  D --> E[Random-forest classifier - edge]
  E --> F[Health index + RUL trending]
  F --> G[Dual-criterion alarm logic]
  G --> H[MQTT alarms]
```

## What's in the repo

- `sim/` — physics-based signal models: bearing impulse trains at BPFO/BPFI/BSF with resonance decay, MCSA sidebands, temperature drift, degradation trajectory
- `features/` — time-domain (RMS, kurtosis, crest), FFT peaks, envelope spectrum, sideband amplitudes
- `ml/` — dataset generation, random-forest training, evaluation, C export for MCU
- `edge/` — firmware concept: sampling, on-device inference, MQTT alarm logic
- `docs/` — system spec, sensor selection, feature engineering, RUL method, test plan, simulated results
- `tests/` — unit tests (run in CI)

## Quick start

```bash
pip install -r requirements.txt
python sim/generate_data.py
python ml/train.py
python -m pytest tests/ -q
```

## Hardware (planned, not yet built)

ESP32-S3, ADXL355 / LIS3DH accelerometer, SCT-013 current transformer + burden, DS18B20 temperature, SD logging, 5 V supply. Full BOM and mounting notes in `docs/hardware_spec.md`.

## Hardware bring-up roadmap

Exact sequence (detail in `docs/test_plan.md`):

1. **Sensor bench check** — accelerometer I2C/SPI readout and orientation, current-transformer burden scaling against a known load, temperature sensor against a reference thermometer.
2. **Healthy baseline** — record the target motor unloaded and loaded; verify shaft frequency and noise floor, set sampling rate and window length from the actual spectrum.
3. **Public-data validation first** — run the identical feature pipeline on the CWRU bearing dataset and publish that accuracy before any rig claims.
4. **Seeded-fault rig** — only with a guarded rig and a sacrificial bearing: record healthy vs seeded outer/inner-race faults at fixed speed/load, retrain, report confusion matrix with recording conditions.
5. **Edge deployment** — flash the exported C forest to the ESP32-S3, measure inference time and memory on-device, verify MQTT alarm path end-to-end.
6. **Long-run trending** — continuous logging, health-index drift and false-alarm count over at least one week before quoting RUL warning time.

## Roadmap

- [ ] Validate on CWRU public bearing dataset, publish real-data accuracy
- [ ] Hardware bring-up: accelerometer + CT on a bench motor, healthy baseline
- [ ] Seeded-fault rig recordings, retrain and report honestly
- [ ] On-device inference timing on ESP32-S3
- [ ] OPC UA / Modbus alarm output to the PLC project

## Limitations

Synthetic signals omit load/speed variation, sensor mounting effects, structural resonances and electrical noise. Accuracy, RUL warning time and false-alarm rate above are simulation outputs for pipeline validation only.

## Licence and contributing

MIT — see [LICENSE](LICENSE). Contributions welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
