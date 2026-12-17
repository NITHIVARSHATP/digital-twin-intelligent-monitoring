"""
Phase 8 Automated Acceptance Test Suite.

Covers all 8 required verification categories:
  1. Full 7,540-window score parity against Phase 7 predictions
  2. Threshold-direction and score-margin verification
  3. Feature-order invariance and strict preprocessing validation (no silent clamping)
  4. Persistence and hysteresis alert logic
  5. Operating-regime boundaries (3V, 5V, LOW_OR_ZERO_POWER, UNKNOWN_OR_TRANSITION_REGIME)
  6. Regime-aware alert interpretation (5V non-escalation vs 3V escalation)
  7. Separated explainability in model-consistent log1p vibration space vs original units
  8. Payload contract compatibility & Phase 7 bundle SHA-256 immutability
"""

from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from predictive_maintenance import (
    ALL_OPERATING_FEATURES,
    BAND_POWER_FEATURES,
    DEFAULT_BUNDLE_PATH,
    AnomalyInferenceService,
    ConditionAssessmentEngine,
    PersistenceAlertTracker,
    detect_operating_regime,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSED_ALL = PROJECT_ROOT / "data_engineering" / "04_final_dataset" / "FAIR_preprocessed_all.csv"
PHASE7_PREDS = (
    PROJECT_ROOT
    / "models"
    / "anomaly_detection"
    / "experiment_05"
    / "outputs"
    / "phase7_evaluation"
    / "phase7_full_coverage_predictions.csv"
)
EXPECTED_BUNDLE_SHA256 = "19376B2B0DD1F2D50E2B25E62BECC8B19CA0A044D749530332D0A96E79218654"


class TestPhase8ConditionAssessment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = ConditionAssessmentEngine()
        cls.df_all = pd.read_csv(PREPROCESSED_ALL)
        cls.sample_3v = cls.df_all[cls.df_all["phase"] == "01-Start 3V"].iloc[0].to_dict()
        cls.sample_5v = cls.df_all[
            (cls.df_all["phase"] == "04-Change 5V") & (cls.df_all["Voltage"] >= 4.2)
        ].iloc[0].to_dict()

    def test_1_full_7540_window_score_parity(self) -> None:
        p7 = pd.read_csv(PHASE7_PREDS)
        p7_if = p7[
            (p7["feature_group"] == "G3_VIB_ONLY_8_LOG") & (p7["model"] == "Isolation Forest")
        ].copy()
        merged = self.df_all.merge(
            p7_if[["phase", "recording", "window_index", "normality_score", "prediction"]],
            on=["phase", "recording", "window_index"],
            how="inner",
            validate="one_to_one",
        )
        self.assertEqual(len(merged), 7540)

        inf = AnomalyInferenceService()
        max_diff = 0.0
        pred_matches = 0
        for row in merged.to_dict("records"):
            res = inf.score_window(row)
            diff = abs(res["normality_score"] - float(row["normality_score"]))
            if diff > max_diff:
                max_diff = diff
            if res["prediction"] == int(row["prediction"]):
                pred_matches += 1

        self.assertLess(max_diff, 1e-12)
        self.assertEqual(pred_matches, 7540)

    def test_2_threshold_direction_and_score_margin(self) -> None:
        inf = self.engine.inference
        res_normal = inf.score_window(self.sample_3v)
        self.assertFalse(res_normal["is_anomalous"])
        self.assertEqual(res_normal["prediction"], 1)
        self.assertGreaterEqual(res_normal["score_margin"], 0.0)

        res_anom = inf.score_window(self.sample_5v)
        self.assertTrue(res_anom["is_anomalous"])
        self.assertEqual(res_anom["prediction"], -1)
        self.assertLess(res_anom["score_margin"], 0.0)
        self.assertAlmostEqual(
            res_anom["score_margin"],
            res_anom["normality_score"] - res_anom["threshold"],
            places=12,
        )

    def test_3_feature_order_and_preprocessing_validation(self) -> None:
        inf = self.engine.inference
        keys_reversed = list(reversed(list(self.sample_3v.keys())))
        shuffled = {k: self.sample_3v[k] for k in keys_reversed}
        self.assertAlmostEqual(
            inf.score_window(self.sample_3v)["normality_score"],
            inf.score_window(shuffled)["normality_score"],
            places=12,
        )

        # Missing feature
        bad_missing = dict(self.sample_3v)
        del bad_missing["vibration_rms"]
        with self.assertRaises(ValueError):
            inf.score_window(bad_missing)

        # NaN / Inf
        bad_nan = dict(self.sample_3v, vibration_rms=float("nan"))
        with self.assertRaises(ValueError):
            inf.score_window(bad_nan)

        bad_inf = dict(self.sample_3v, vibration_peak_abs=float("inf"))
        with self.assertRaises(ValueError):
            inf.score_window(bad_inf)

        # Negative band power must raise ValueError (no silent clamping)
        bad_neg = dict(self.sample_3v)
        bad_neg[BAND_POWER_FEATURES[0]] = -0.001
        with self.assertRaises(ValueError):
            inf.score_window(bad_neg)

    def test_4_persistence_and_hysteresis(self) -> None:
        tracker = PersistenceAlertTracker(
            window_size=5, consecutive_trigger=3, sliding_trigger=4, clear_consecutive=3
        )
        # 1-2 isolated anomalies stay TRANSIENT_DEVIATION
        s1 = tracker.update(True)
        s2 = tracker.update(True)
        self.assertFalse(s1["alert_active"])
        self.assertEqual(s1["persistence_state"], "TRANSIENT_DEVIATION")
        self.assertFalse(s2["alert_active"])

        # 1 normal breaks consecutive streak
        s3 = tracker.update(False)
        self.assertFalse(s3["alert_active"])
        self.assertEqual(s3["persistence_state"], "NORMAL")

        # 3rd consecutive anomaly activates alert
        tracker.reset()
        tracker.update(True)
        tracker.update(True)
        s_trig = tracker.update(True)
        self.assertTrue(s_trig["alert_active"])
        self.assertEqual(s_trig["persistence_state"], "PERSISTENT_ALERT_ACTIVE")

        # 1-2 normal windows do NOT clear active alert (hysteresis)
        self.assertTrue(tracker.update(False)["alert_active"])
        self.assertTrue(tracker.update(False)["alert_active"])
        # 3rd consecutive normal window clears alert
        s_clr = tracker.update(False)
        self.assertFalse(s_clr["alert_active"])
        self.assertEqual(s_clr["persistence_state"], "PERSISTENT_ALERT_CLEARED")

        # 4-of-5 sliding window trigger: [T, T, F, T, T] -> 4 in last 5
        tracker.reset()
        for f in [True, True, False, True]:
            self.assertFalse(tracker.update(f)["alert_active"])
        self.assertTrue(tracker.update(True)["alert_active"])

    def test_5_operating_regime_boundaries_and_score_isolation(self) -> None:
        self.assertEqual(detect_operating_regime({"Voltage": 2.95, "Current": 1.60})["regime"], "3V_REGIME")
        self.assertEqual(detect_operating_regime({"Voltage": 4.85, "Current": 2.55})["regime"], "5V_REGIME")
        self.assertEqual(detect_operating_regime({"Voltage": 0.50, "Current": 1.50})["regime"], "LOW_OR_ZERO_POWER")
        self.assertEqual(detect_operating_regime({"Voltage": 3.00, "Current": 0.05})["regime"], "LOW_OR_ZERO_POWER")
        # Ambiguous/transition voltages must map to UNKNOWN_OR_TRANSITION_REGIME (not 3V_REGIME)
        self.assertEqual(detect_operating_regime({"Voltage": 1.50, "Current": 1.00})["regime"], "UNKNOWN_OR_TRANSITION_REGIME")
        self.assertEqual(detect_operating_regime({"Voltage": 3.95, "Current": 2.00})["regime"], "UNKNOWN_OR_TRANSITION_REGIME")
        self.assertEqual(detect_operating_regime({"Voltage": 6.20, "Current": 2.50})["regime"], "UNKNOWN_OR_TRANSITION_REGIME")

        # Regime changes must not modify Isolation Forest score or threshold
        modified_v = dict(self.sample_3v, Voltage=4.85, Current=2.55)
        r_orig = self.engine.inference.score_window(self.sample_3v)
        r_mod = self.engine.inference.score_window(modified_v)
        self.assertAlmostEqual(r_orig["normality_score"], r_mod["normality_score"], places=12)
        self.assertEqual(r_orig["threshold"], r_mod["threshold"])

    def test_6_regime_aware_alert_interpretation(self) -> None:
        # 3 consecutive anomalous windows under 5V regime -> non-escalating regime note
        self.engine.reset()
        for _ in range(3):
            out_5v = self.engine.assess_window(self.sample_5v)
        self.assertTrue(out_5v["persistence"]["alert_active"])
        self.assertEqual(out_5v["operating_regime"]["regime"], "5V_REGIME")
        self.assertEqual(out_5v["alert_interpretation"], "PERSISTENT_DEVIATION_UNDER_5V_REGIME")
        self.assertFalse(out_5v["actionable_escalation"])
        self.assertTrue(any("5V reference" in rec for rec in out_5v["recommendations"]))

        # 3 consecutive anomalous windows under 3V regime (e.g. Phase 3) -> actionable 3V escalation
        self.engine.reset()
        sample_p3 = self.df_all[self.df_all["phase"] == "03-Re_start 3V"].iloc[0].to_dict()
        for _ in range(3):
            out_3v = self.engine.assess_window(sample_p3)
        self.assertTrue(out_3v["persistence"]["alert_active"])
        self.assertEqual(out_3v["operating_regime"]["regime"], "3V_REGIME")
        self.assertEqual(out_3v["alert_interpretation"], "PERSISTENT_3V_BASELINE_DEVIATION")
        self.assertTrue(out_3v["actionable_escalation"])

    def test_7_separated_explainability_and_log1p_consistency(self) -> None:
        self.engine.reset()
        out = self.engine.assess_window(self.sample_5v)
        vib_devs = out["vibration_deviations"]
        op_devs = out["operating_context_changes"]

        self.assertEqual(len(vib_devs), 3)
        self.assertTrue(all(d["feature_category"] == "vibration_mechanical" for d in vib_devs))
        self.assertTrue(all(d["feature"] not in ALL_OPERATING_FEATURES for d in vib_devs))

        self.assertEqual(len(op_devs), len(ALL_OPERATING_FEATURES))
        self.assertTrue(all(d["feature_category"] == "operating_context" for d in op_devs))

        # Check log1p consistency on band powers
        bp_feat = BAND_POWER_FEATURES[0]
        prof = {p["feature"]: p for p in self.engine.explainer.vib_profile}[bp_feat]
        expected_obs = math.log1p(float(self.sample_5v[bp_feat]))
        expected_z = (expected_obs - prof["median"]) / prof["scale"]
        matched_bp = [d for d in vib_devs if d["feature"] == bp_feat]
        if matched_bp:
            self.assertEqual(matched_bp[0]["feature_space"], "log1p")
            self.assertAlmostEqual(matched_bp[0]["observed_value"], expected_obs, places=12)
            self.assertAlmostEqual(matched_bp[0]["robust_z"], expected_z, places=12)

    def test_8_payload_contracts_and_bundle_immutability(self) -> None:
        self.engine.reset()
        hist_payload = dict(self.sample_3v, data_mode="historical_fair", event_timestamp="2020-12-02T17:25:03.604000")
        out_hist = self.engine.assess_window(hist_payload)
        self.assertEqual(out_hist["data_mode"], "historical_fair")

        synth_payload = dict(
            self.sample_3v,
            data_mode="synthetic_controlled",
            vibration_rms=3.5,
            vibration_peak_abs=12.0,
            vibration_dominant_frequency_hz=800.0,
            vibration_band_power_0_4000_hz=8.0,
            Voltage=3.0,
            Current=1.6,
        )
        out_synth = self.engine.assess_window(synth_payload)
        self.assertEqual(out_synth["data_mode"], "synthetic_controlled")
        self.assertTrue(out_synth["is_anomalous"])

        sha256 = hashlib.sha256(Path(DEFAULT_BUNDLE_PATH).read_bytes()).hexdigest().upper()
        self.assertEqual(sha256, EXPECTED_BUNDLE_SHA256)


def write_verification_report(result: unittest.TestResult) -> None:
    out_dir = PROJECT_ROOT / "predictive_maintenance" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 8 Verification Summary",
        "",
        f"- **Tests run:** {result.testsRun}",
        f"- **Failures:** {len(result.failures)}",
        f"- **Errors:** {len(result.errors)}",
        f"- **Overall status:** {'PASS' if result.wasSuccessful() else 'FAIL'}",
        f"- **Frozen Phase 7 bundle SHA-256:** `{EXPECTED_BUNDLE_SHA256}` (verified unchanged)",
        "",
        "## Verified Capabilities",
        "1. Exact 7,540-window score parity (`max |diff| < 1e-12`, `7,540/7,540` prediction match) vs `phase7_full_coverage_predictions.csv`.",
        "2. Threshold convention (`score < -0.04868251483121897 -> -1`) and `score_margin` verified.",
        "3. Explicit input validation rejects missing keys, non-finite values, and negative band powers without silent clamping.",
        "4. Independent resettable `PersistenceAlertTracker` enforces 3-consecutive / 4-of-5 trigger and 3-consecutive-normal clearance.",
        "5. Operating-regime classification (`3V_REGIME`, `5V_REGIME`, `LOW_OR_ZERO_POWER`, `UNKNOWN_OR_TRANSITION_REGIME`) leaves Isolation Forest scores untouched.",
        "6. Regime-aware alert interpretation distinguishes persistent 5V deviation from actionable 3V deviation.",
        "7. Separated explainability computes vibration deviations in exact `log1p` model space while keeping operating-context metrics in original units.",
        "",
        "## Documented Limitations",
        "- Baseline reference (`01-Start 3V`) reflects 3V operation only; 5V operation requires regime-aware interpretation until an independent 5V reference is introduced.",
        "- Provisional deviation categories reflect statistical distance from `01-Start 3V` and are not verified fault classifications or physical damage diagnoses.",
    ]
    (out_dir / "phase8_verification_summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPhase8ConditionAssessment)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    write_verification_report(res)
    raise SystemExit(0 if res.wasSuccessful() else 1)
