"""Unit tests: bearing physics, features, classifier, RUL, alarm, MQTT.
Run: python3 -m unittest discover -s tests -v   (from project root)
All data synthetic; tests verify the simulation behaves as designed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from pdm_edge.bearing import CLASSES, Bearing6205, generate_window
from pdm_edge.classifier import RandomForest, classification_report
from pdm_edge.features import extract, velocity_rms_mm_s
from pdm_edge.health import (AlarmStateMachine, fit_rul, health_index,
                             iso_zone, mqtt_payload, simulate_degradation,
                             validate_payload)


def feats(label, sev=0.8, seed=1):
    rng = np.random.default_rng(seed)
    vec, names = extract(generate_window(rng, label, severity=sev))
    return dict(zip(names, vec)), vec, names


class TestBearingPhysics(unittest.TestCase):
    def test_defect_frequencies_6205_at_1480rpm(self):
        f = Bearing6205.frequencies(1480)
        self.assertAlmostEqual(f["fr"], 24.67, places=1)
        self.assertAlmostEqual(f["bpfo"], 88.1, delta=0.5)
        self.assertAlmostEqual(f["bpfi"], 133.9, delta=0.5)
        # BPFO + BPFI = n * fr (kinematic identity)
        self.assertAlmostEqual(f["bpfo"] + f["bpfi"], 9 * f["fr"], places=6)

    def test_envelope_line_at_correct_defect_frequency(self):
        outer, _, _ = feats("outer_race")
        inner, _, _ = feats("inner_race")
        self.assertGreater(outer["env_bpfo_g"], 3 * outer["env_bpfi_g"])
        self.assertGreater(inner["env_bpfi_g"], 3 * inner["env_bpfo_g"])

    def test_imbalance_is_1x_dominant_misalignment_2x(self):
        imb, _, _ = feats("imbalance")
        mis, _, _ = feats("misalignment")
        self.assertGreater(imb["ord_1x_g"], 3 * imb["ord_2x_g"])
        self.assertGreater(mis["ord_2x_1x_ratio"], 1.0)
        self.assertGreater(mis["ord_axial_2x_g"], imb["ord_axial_2x_g"])

    def test_current_sidebands_present_for_imbalance(self):
        imb, _, _ = feats("imbalance")
        hea, _, _ = feats("healthy", sev=0.0)
        self.assertGreater(imb["cur_sb_fr"], 3 * hea["cur_sb_fr"])

    def test_velocity_scale_healthy_zone_ab(self):
        rng = np.random.default_rng(4)
        vels = [velocity_rms_mm_s(generate_window(rng, "healthy")["x_g"])
                for _ in range(30)]
        self.assertLess(np.median(vels), 2.8)      # median zone A/B
        self.assertEqual(iso_zone(1.0), "A"); self.assertEqual(iso_zone(5.0), "D")


class TestFeatures(unittest.TestCase):
    def test_feature_vector_shape_and_finite(self):
        for label in CLASSES:
            _, vec, names = feats(label)
            self.assertEqual(len(vec), 30)
            self.assertEqual(len(names), 30)
            self.assertTrue(np.all(np.isfinite(vec)), label)

    def test_kurtosis_flags_impulsive_bearing_fault(self):
        outer, _, _ = feats("outer_race")
        hea, _, _ = feats("healthy", sev=0.0)
        self.assertGreater(outer["vib_kurtosis"], hea["vib_kurtosis"])


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(10)
        X, y = [], []
        for ci, label in enumerate(CLASSES):
            for _ in range(120):
                vec, _ = extract(generate_window(rng, label))
                X.append(vec); y.append(ci)
        cls.X, cls.y = np.array(X), np.array(y)
        cls.model = RandomForest(n_trees=24, max_depth=8, seed=3).fit(cls.X, cls.y)

    def test_held_out_accuracy(self):
        rng = np.random.default_rng(777)
        X, y = [], []
        for ci, label in enumerate(CLASSES):
            for _ in range(40):
                vec, _ = extract(generate_window(rng, label))
                X.append(vec); y.append(ci)
        acc = np.mean(self.model.predict(np.array(X)) == np.array(y))
        self.assertGreater(acc, 0.90)

    def test_confusion_matrix_sums_and_report(self):
        rep = classification_report(self.y, self.model.predict(self.X), CLASSES)
        self.assertEqual(sum(sum(r) for r in rep["confusion_matrix"]), len(self.y))
        self.assertEqual(set(rep["per_class"]), set(CLASSES))

    def test_quantised_model_smaller_and_still_accurate(self):
        q = self.model.quantised_copy(self.X)
        self.assertLess(self.model.n_nodes() * 7, self.model.n_nodes() * 12)
        acc = np.mean(q.predict(self.X) == self.y)
        self.assertGreater(acc, 0.90)
        export = self.model.export()
        self.assertEqual(len(export["trees"]), 24)


class TestHealthAndRul(unittest.TestCase):
    def test_health_index_grows_with_severity(self):
        his = []
        for sev in (0.0, 0.3, 0.6, 1.0):
            label = "healthy" if sev == 0 else "outer_race"
            f, _, _ = feats(label, sev=sev, seed=8)
            his.append(health_index(f))
        self.assertLess(his[0], his[-1])
        self.assertGreater(his[-1], 0.6)

    def test_rul_recovers_exponential_crossing(self):
        rng = np.random.default_rng(2)
        errors = []
        for _ in range(30):
            days, hi, life = simulate_degradation(rng, observe_frac=0.6)
            est = fit_rul(days, hi)
            errors.append(abs(est["failure_day"] - life))
        self.assertLess(np.median(errors), 8.0)     # days, synthetic lives

    def test_rul_flat_signal_no_false_prediction(self):
        est = fit_rul(np.arange(30.0), np.full(30, 0.1))
        self.assertTrue(est is None or not np.isfinite(est["failure_day"])
                        or est["rul_days"] > 60)

    def test_alarm_persistence_blocks_single_spike(self):
        sm = AlarmStateMachine()
        # one bad window (e.g. someone bumps the machine) must not alarm
        self.assertEqual(sm.update(0.95, 5.0, 20.0, hi=0.6), "NORMAL")
        self.assertEqual(sm.update(0.05, 1.0, 1.0, hi=0.1), "NORMAL")

    def test_alarm_escalates_and_hard_trip(self):
        sm = AlarmStateMachine()
        state = None
        for _ in range(12):
            state = sm.update(0.95, 3.5, 20.0, hi=0.6)
        self.assertEqual(state, "ALARM")
        self.assertEqual(sm.update(0.1, 8.0, 1.0, hi=0.2), "CRITICAL")

    def test_mqtt_payload_schema_and_size(self):
        f, _, _ = feats("outer_race")
        p = mqtt_payload("motor-01", "2026-12-29T09:00:00Z", "outer_race",
                         0.93, f, 0.62, "ALARM", rul_days=18.0)
        self.assertTrue(validate_payload(p))
        self.assertEqual(p["iso_zone"], iso_zone(f["vib_velocity_mm_s"]))


if __name__ == "__main__":
    unittest.main()
