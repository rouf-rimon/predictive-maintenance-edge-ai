# Test plan

## Done in simulation (this phase)
- 16 unit tests (`tests/test_pdm.py`, all passing): bearing kinematics
  vs hand calculation, envelope line at correct defect frequency,
  1x/2x order behaviour, MCSA sidebands, velocity scaling vs ISO zones,
  classifier held-out accuracy, confusion-matrix accounting, quantised
  model size/accuracy, health-index monotonicity, RUL recovery over
  synthetic lives, alarm persistence/hard-trip, MQTT schema/size.
- Held-out evaluation: 750 windows, seeds disjoint from training.
- Fault-injection severity sweep + sensor-fusion ablation.
- RUL scored over 60 synthetic lives (not one cherry-picked curve).

## Hardware bring-up (next phase, not yet done)
| ID | Test | Pass criterion |
|---|---|---|
| TP-01 | Sensor noise floor, motor off | accel RMS within datasheet noise density ±50 % |
| TP-02 | Shaker / phone-reference sine at 25/50/100 Hz | FFT peak frequency ±1 bin, amplitude ±10 % |
| TP-03 | CT clamp vs reference clamp meter, known load | current RMS ±3 % |
| TP-04 | DWT cycle counter around feature+inference | <100 ms/window (est. 10–20 ms) |
| TP-05 | Average current over 10 min duty cycle | within 2× of power estimate |
| TP-06 | Healthy motor run, 24 h | zero ALARM, WATCH rate logged |
| TP-07 | Seeded faults: added unbalance mass, shim misalignment, damaged bearing | correct class, detection latency logged |
| TP-08 | MQTT broker kill/restart, LWT, retained alarm | reconnect <60 s, no lost alarm |
| TP-09 | Domain-gap check: features on real healthy data vs simulation | distribution shift quantified; retrain/recalibrate thresholds before any accuracy claim |
| TP-10 | 7-day soak on a real machine | false-alarm count, HI stability |

TP-09 is the important one: synthetic accuracy (99.47 %) will **not**
transfer directly. The plan is to measure the shift on healthy real
data first, then seeded faults, and only then quote real numbers.
