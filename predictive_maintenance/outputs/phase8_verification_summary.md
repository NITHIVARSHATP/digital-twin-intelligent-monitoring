# Phase 8 Verification Summary

- **Tests run:** 8
- **Failures:** 0
- **Errors:** 0
- **Overall status:** PASS
- **Frozen Phase 7 bundle SHA-256:** `19376B2B0DD1F2D50E2B25E62BECC8B19CA0A044D749530332D0A96E79218654` (verified unchanged)

## Verified Capabilities
1. Exact 7,540-window score parity (`max |diff| < 1e-12`, `7,540/7,540` prediction match) vs `phase7_full_coverage_predictions.csv`.
2. Threshold convention (`score < -0.04868251483121897 -> -1`) and `score_margin` verified.
3. Explicit input validation rejects missing keys, non-finite values, and negative band powers without silent clamping.
4. Independent resettable `PersistenceAlertTracker` enforces 3-consecutive / 4-of-5 trigger and 3-consecutive-normal clearance.
5. Operating-regime classification (`3V_REGIME`, `5V_REGIME`, `LOW_OR_ZERO_POWER`, `UNKNOWN_OR_TRANSITION_REGIME`) leaves Isolation Forest scores untouched.
6. Regime-aware alert interpretation distinguishes persistent 5V deviation from actionable 3V deviation.
7. Separated explainability computes vibration deviations in exact `log1p` model space while keeping operating-context metrics in original units.

## Documented Limitations
- Baseline reference (`01-Start 3V`) reflects 3V operation only; 5V operation requires regime-aware interpretation until an independent 5V reference is introduced.
- Provisional deviation categories reflect statistical distance from `01-Start 3V` and are not verified fault classifications or physical damage diagnoses.