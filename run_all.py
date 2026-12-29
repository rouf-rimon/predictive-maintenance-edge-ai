#!/usr/bin/env python3
"""End-to-end simulation pipeline (no hardware).

Generates synthetic multi-sensor data -> features -> classifier training
+ evaluation + sensor-fusion ablation + fault-injection severity sweep
-> RUL estimator scoring over many synthetic lives -> 76-day degradation
showcase for the dashboard -> edge deployment budget -> charts/CSV/JSON.

    python3 run_all.py
Outputs land in data/ and dashboard/. All numbers are SIMULATED.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

from pdm_edge.bearing import CLASSES, FS, Bearing6205, generate_window
from pdm_edge.classifier import KNNBaseline, RandomForest, classification_report
from pdm_edge.features import (amp_spectrum, envelope_spectrum, extract,
                               feature_group)
from pdm_edge.health import (AlarmStateMachine, fit_rul, health_index,
                             iso_zone, mqtt_payload, simulate_degradation,
                             validate_payload)

ROOT = Path(__file__).parent
DATA = ROOT / "data"; DATA.mkdir(exist_ok=True)
DASH = ROOT / "dashboard"; DASH.mkdir(exist_ok=True)


def build_dataset(rng, per_class, severity=None):
    X, y, meta = [], [], []
    names = None
    for ci, label in enumerate(CLASSES):
        for _ in range(per_class):
            win = generate_window(rng, label, severity=severity)
            vec, names = extract(win)
            X.append(vec); y.append(ci)
            meta.append({"label": label, "severity": win["severity"]})
    return np.array(X), np.array(y), names, meta


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    print("Generating train/test windows (synthetic)...")
    Xtr, ytr, names, _ = build_dataset(rng, 300)
    Xte, yte, _, _ = build_dataset(np.random.default_rng(1234), 150)
    print(f"  train {Xtr.shape}, test {Xte.shape}, {len(names)} features")

    groups = [feature_group(n) for n in names]
    idx = {"vibration": [i for i, g in enumerate(groups) if g == "vibration"],
           "vib+current": [i for i, g in enumerate(groups) if g != "temperature"],
           "all (fusion)": list(range(len(names)))}

    print("Training random forest (fusion) + ablation + k-NN baseline...")
    model = RandomForest(n_trees=40, max_depth=8, seed=7).fit(Xtr, ytr)
    t_pred = time.time()
    proba = model.predict_proba(Xte)
    py_latency_ms = (time.time() - t_pred) / len(Xte) * 1000
    pred = np.argmax(proba, axis=1)
    report = classification_report(yte, pred, CLASSES)
    knn = KNNBaseline(k=5).fit(Xtr, ytr)
    knn_acc = float(np.mean(knn.predict(Xte) == yte))

    print(f"  accuracy {report['accuracy']:.4f}  kNN {knn_acc:.4f}")

    # Hard case: incipient faults only (severity 0.05-0.30)
    Xlow, ylow, _, _ = build_dataset(np.random.default_rng(99), 60,
                                     severity=None)
    # regenerate low-severity faults explicitly for fault classes
    rng_low = np.random.default_rng(99); Xl, yl = [], []
    for ci, label in enumerate(CLASSES):
        for _ in range(60):
            sev = None if label == "healthy" else float(rng_low.uniform(0.05, 0.30))
            vec, _ = extract(generate_window(rng_low, label, severity=sev))
            Xl.append(vec); yl.append(ci)
    Xl, yl = np.array(Xl), np.array(yl)
    low_acc = float(np.mean(model.predict(Xl) == yl))
    ablation = {}
    for name, cols in idx.items():
        m = RandomForest(n_trees=24, max_depth=8, seed=11).fit(Xtr[:, cols], ytr)
        ablation[name] = {
            "test_accuracy": round(float(np.mean(m.predict(Xte[:, cols]) == yte)), 4),
            "low_severity_accuracy": round(float(np.mean(m.predict(Xl[:, cols]) == yl)), 4)}
    print(f"  ablation {ablation}")

    # Fault-injection severity sweep (bearing classes)
    print("Fault-injection severity sweep...")
    sweep = []
    for sev in [0.0, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]:
        rng_s = np.random.default_rng(int(sev * 1000) + 5)
        correct = detected = total = 0
        for label in ("outer_race", "inner_race"):
            for _ in range(40):
                vec, _ = extract(generate_window(rng_s, label, severity=sev))
                p = model.predict_proba(vec[None])[0]
                correct += int(CLASSES[int(np.argmax(p))] == label)
                detected += int(1 - p[0] > 0.5)
                total += 1
        sweep.append({"severity": sev, "correct_class_rate": correct / total,
                      "any_fault_detection_rate": detected / total})

    # RUL estimator scoring over 60 synthetic lives, predict at 60 % life
    print("Scoring RUL estimator over 60 synthetic lives...")
    rul_errors, rul_rel = [], []
    rng_r = np.random.default_rng(2026)
    for _ in range(60):
        days, hi, true_life = simulate_degradation(rng_r, observe_frac=0.6)
        est = fit_rul(days, hi)
        if est and np.isfinite(est["failure_day"]):
            rul_errors.append(est["failure_day"] - true_life)
            rul_rel.append(abs(est["failure_day"] - true_life) / true_life)
    rul_metrics = {
        "n_lives": len(rul_errors),
        "mae_days": round(float(np.mean(np.abs(rul_errors))), 2),
        "bias_days": round(float(np.mean(rul_errors)), 2),
        "mape_pct": round(float(np.mean(rul_rel) * 100), 1),
        "predicted_at": "60% of true life",
    }
    print(f"  RUL {rul_metrics}")

    # 76-day degradation showcase -> dashboard CSV (real generated windows)
    print("Building 76-day degradation showcase for dashboard...")
    rng_d = np.random.default_rng(555)
    alarm = AlarmStateMachine()
    rows = []
    fail_day_true = 72
    for day in range(76):
        if day < 18:
            win = generate_window(rng_d, "healthy")
        else:
            sev = float(np.clip(0.04 * np.exp((day - 18) / 16.5), 0, 1.0))
            win = generate_window(rng_d, "outer_race", severity=sev)
        vec, _ = extract(win)
        fd = dict(zip(names, vec))
        p = model.predict_proba(vec[None])[0]
        label = CLASSES[int(np.argmax(p))]
        hi = health_index(fd)
        state = alarm.update(1 - p[0], fd["vib_velocity_mm_s"],
                             max(fd["env_bpfo_snr"], fd["env_bpfi_snr"]), hi)
        rows.append({"day": day, "true_severity": round(win["severity"], 3),
                     "predicted_fault": label,
                     "fault_prob": round(float(1 - p[0]), 3),
                     "health_index": round(hi, 3),
                     "velocity_mm_s": round(fd["vib_velocity_mm_s"], 2),
                     "iso_zone": iso_zone(fd["vib_velocity_mm_s"]),
                     "env_bpfo_g": round(fd["env_bpfo_g"], 4),
                     "current_rms_a": round(fd["cur_rms_a"], 2),
                     "temp_c": round(fd["tmp_c"], 1),
                     "alarm_state": state})
    with open(DATA / "dashboard.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    days_arr = np.array([r["day"] for r in rows], float)
    hi_arr = np.array([r["health_index"] for r in rows])
    rul_at_50 = fit_rul(days_arr[:51], hi_arr[:51])
    first_alarm = next((r["day"] for r in rows
                        if r["alarm_state"] in ("ALARM", "CRITICAL")), None)
    first_watch = next((r["day"] for r in rows
                        if r["alarm_state"] != "NORMAL"), None)

    # Edge deployment budget
    nodes = model.n_nodes()
    qmodel = model.quantised_copy(Xtr)
    q_acc = float(np.mean(qmodel.predict(Xte) == yte))
    edge = {
        "trees": len(model.trees), "max_depth": model.max_depth,
        "total_nodes": nodes,
        "model_bytes_float32_thresholds": nodes * 12,
        "model_bytes_int8_quantised": nodes * 7,
        "accuracy_float": report["accuracy"],
        "accuracy_int8_quantised": round(q_acc, 4),
        "python_predict_ms_per_window": round(py_latency_ms, 3),
        "fft_4096_butterflies": 4096 * 12,
        "est_mcu_feature_plus_inference_ms": "~10-20 (estimate, see docs)",
        "sample_buffer_bytes": 4096 * 3 * 2,
        "fft_working_buffer_bytes": 4096 * 8,
    }
    with open(DATA / "model_export.json", "w") as fh:
        json.dump(model.export(), fh)

    # Example MQTT payload (from final showcase day)
    last = rows[-1]
    fd_last = {"vib_velocity_mm_s": last["velocity_mm_s"],
               "env_bpfo_g": last["env_bpfo_g"], "env_bpfi_g": 0.0,
               "cur_rms_a": last["current_rms_a"], "tmp_c": last["temp_c"]}
    payload = mqtt_payload("motor-01", "2026-12-29T09:00:00Z",
                           last["predicted_fault"], last["fault_prob"],
                           fd_last, last["health_index"], last["alarm_state"],
                           rul_days=max(0, fail_day_true - last["day"]))
    assert validate_payload(payload)

    metrics = {
        "note": "ALL NUMBERS SIMULATED - synthetic data, no hardware measured",
        "bearing_freqs_hz_at_1480rpm": {k: round(float(v), 1) for k, v in
                                        Bearing6205.frequencies(1480).items()},
        "dataset": {"train_windows": int(len(Xtr)), "test_windows": int(len(Xte)),
                    "features": names, "classes": CLASSES,
                    "fs_hz": FS, "window_samples": 4096},
        "classifier": report,
        "knn_baseline_accuracy": round(knn_acc, 4),
        "sensor_fusion_ablation_accuracy": ablation,
        "low_severity_accuracy_0.05_0.30": round(low_acc, 4),
        "severity_sweep": sweep,
        "feature_importance_top10": [
            {"feature": names[i], "importance": round(float(model.importance_[i]), 4)}
            for i in np.argsort(model.importance_)[::-1][:10]],
        "rul": rul_metrics,
        "showcase": {"true_failure_day": fail_day_true,
                     "first_watch_day": first_watch,
                     "first_alarm_day": first_alarm,
                     "rul_fit_at_day_50": {k: (round(v, 2) if isinstance(v, float)
                                               else [round(x, 1) for x in v])
                                           for k, v in (rul_at_50 or {}).items()}},
        "edge_budget": edge,
        "example_mqtt_payload": payload,
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(DATA / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    make_charts(model, names, report, sweep, rows, rul_at_50, fail_day_true)
    make_dashboard_html(rows)
    print(json.dumps({k: metrics[k] for k in
                      ("classifier", "sensor_fusion_ablation_accuracy",
                       "low_severity_accuracy_0.05_0.30", "rul", "showcase",
                       "edge_budget")}, indent=2)[:3000])
    print(f"Done in {time.time() - t0:.1f}s -> data/metrics.json, "
          f"data/dashboard.csv, data/*.png, dashboard/index.html")


def make_charts(model, names, report, sweep, rows, rul_at_50, fail_day):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Synthetic multi-sensor signals (simulation, not measured)")
    for ax, label in zip(axes[0], ("healthy", "outer_race")):
        win = generate_window(rng, label, severity=0.8)
        t = np.arange(len(win["x_g"])) / FS * 1000
        ax.plot(t[:1024], win["x_g"][:1024], lw=0.7)
        ax.set_title(f"Radial vibration — {label}"); ax.set_xlabel("ms")
        ax.set_ylabel("g"); ax.grid(alpha=0.3)
    ax = axes[1, 0]
    for label in ("outer_race", "inner_race"):
        win = generate_window(rng, label, severity=0.8)
        ef, ea, _ = envelope_spectrum(win["x_g"])
        m = ef <= 450
        ax.plot(ef[m], ea[m], lw=0.9, label=label)
    fr = Bearing6205.frequencies(1480)
    for k in ("bpfo", "bpfi"):
        ax.axvline(fr[k], color="k", ls="--", lw=0.8)
        ax.text(fr[k] + 4, ax.get_ylim()[1] * 0.85, k.upper(), fontsize=8)
    ax.set_title("Envelope spectrum — defect lines at BPFO/BPFI")
    ax.set_xlabel("Hz"); ax.set_ylabel("g"); ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1, 1]
    win = generate_window(rng, "imbalance", severity=0.8)
    fc, ac = amp_spectrum(win["current_a"])
    m = (fc >= 10) & (fc <= 110)
    ax.plot(fc[m], ac[m], lw=0.9)
    ax.set_yscale("log"); ax.set_title("Motor current spectrum — 50±fr sidebands (MCSA)")
    ax.set_xlabel("Hz"); ax.set_ylabel("A"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(DATA / "signals.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Evaluation on held-out synthetic windows (simulation)")
    ax = axes[0, 0]
    cm = np.array(report["confusion_matrix"], float)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="left", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_title(f"Confusion matrix (row-normalised), acc={report['accuracy']:.3f}")
    fig.colorbar(im, ax=ax, shrink=0.85)

    ax = axes[0, 1]
    top = np.argsort(model.importance_)[::-1][:10][::-1]
    ax.barh([names[i] for i in top], model.importance_[top])
    ax.set_title("Top-10 feature importance"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    sev = [s["severity"] for s in sweep]
    ax.plot(sev, [s["any_fault_detection_rate"] for s in sweep], "o-",
            label="any-fault detection")
    ax.plot(sev, [s["correct_class_rate"] for s in sweep], "s-",
            label="correct fault class")
    ax.axhline(0.9, color="k", ls="--", lw=0.8)
    ax.set_xlabel("injected fault severity"); ax.set_ylabel("rate")
    ax.set_title("Fault-injection severity sweep (bearing classes)")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    days = [r["day"] for r in rows]; hi = [r["health_index"] for r in rows]
    ax.plot(days, hi, "o-", ms=3, label="health index")
    ax.axhline(1.0, color="r", ls="--", label="failure threshold")
    ax.axvline(fail_day, color="r", ls=":", label="true failure (sim)")
    if rul_at_50 and np.isfinite(rul_at_50["failure_day"]):
        ax.axvline(rul_at_50["failure_day"], color="g", ls="--",
                   label=f"RUL fit @day50 -> day {rul_at_50['failure_day']:.0f}")
    ax.set_xlabel("day"); ax.set_ylabel("health index")
    ax.set_title("Degradation showcase + RUL prediction"); ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(DATA / "results.png", dpi=130)
    plt.close(fig)

    # Dashboard chart
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("Dashboard view — 76-day simulated bearing degradation")
    axes[0].plot(days, hi, "o-", ms=3); axes[0].axhline(1, color="r", ls="--")
    axes[0].set_ylabel("health index"); axes[0].grid(alpha=0.3)
    axes[1].plot(days, [r["velocity_mm_s"] for r in rows], "o-", ms=3, color="darkorange")
    for y, lab in ((1.4, "A/B"), (2.8, "B/C"), (4.5, "C/D")):
        axes[1].axhline(y, color="k", ls="--", lw=0.8)
        axes[1].text(1, y + 0.1, f"ISO {lab}", fontsize=8)
    axes[1].set_ylabel("velocity mm/s"); axes[1].grid(alpha=0.3)
    axes[2].plot(days, [r["temp_c"] for r in rows], "o-", ms=3, color="firebrick",
                 label="temp °C")
    ax2 = axes[2].twinx()
    ax2.plot(days, [r["fault_prob"] for r in rows], "o-", ms=3, color="navy",
             label="fault prob")
    axes[2].set_ylabel("temp °C"); ax2.set_ylabel("fault probability")
    axes[2].set_xlabel("day"); axes[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(DATA / "dashboard.png", dpi=130)
    plt.close(fig)


def make_dashboard_html(rows):
    data = json.dumps(rows)
    html = """<!doctype html><html><head><meta charset="utf-8">
<title>PdM Edge AI — dashboard (simulated data)</title>
<style>body{font-family:system-ui;margin:2rem;background:#0f1420;color:#e8ecf4}
.card{background:#1a2233;border-radius:12px;padding:1rem 1.2rem;margin:1rem 0}
table{border-collapse:collapse;font-size:13px}td,th{padding:3px 8px;border-bottom:1px solid #2c3850}
.ALARM,.CRITICAL{color:#ff6b6b;font-weight:700}.WATCH{color:#ffb84d;font-weight:700}
.NORMAL{color:#7dd87d}</style></head><body>
<h1>Predictive Maintenance Edge AI — dashboard</h1>
<p><b>Simulated data</b> (76-day synthetic bearing degradation). In deployment
this page is fed by MQTT telemetry <code>pdm/motor-01/telemetry</code>.</p>
<div class="card"><canvas id="c" width="1100" height="320"></canvas></div>
<div class="card" id="tbl"></div>
<script>
const rows = __DATA__;
const cv=document.getElementById('c'),x=cv.getContext('2d');
function line(key,color,max){x.strokeStyle=color;x.beginPath();
 rows.forEach((r,i)=>{const px=40+i/(rows.length-1)*1020,py=300-r[key]/max*270;
 i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke();
 x.fillStyle=color;x.fillText(key,44,18+14*line.n++);}
line.n=0; line('health_index','#7dd87d',1.4); line('fault_prob','#6bb8ff',1.4);
line('velocity_mm_s','#ffb84d',7);
x.strokeStyle='#ff6b6b';x.setLineDash([5,5]);x.beginPath();
const ty=300-1/1.4*270;x.moveTo(40,ty);x.lineTo(1060,ty);x.stroke();
x.fillStyle='#ff6b6b';x.fillText('failure threshold HI=1',900,ty-6);
let h='<table><tr><th>day</th><th>fault</th><th>p(fault)</th><th>HI</th>'+
'<th>mm/s</th><th>zone</th><th>temp</th><th>state</th></tr>';
rows.filter((_,i)=>i%3===0||rows[i].alarm_state!=='NORMAL').forEach(r=>{
 h+=`<tr><td>${r.day}</td><td>${r.predicted_fault}</td><td>${r.fault_prob}</td>`+
 `<td>${r.health_index}</td><td>${r.velocity_mm_s}</td><td>${r.iso_zone}</td>`+
 `<td>${r.temp_c}</td><td class="${r.alarm_state}">${r.alarm_state}</td></tr>`});
document.getElementById('tbl').innerHTML=h+'</table>';
</script></body></html>"""
    (DASH / "index.html").write_text(html.replace("__DATA__", data))


if __name__ == "__main__":
    main()
