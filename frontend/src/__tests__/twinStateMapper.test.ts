import { describe, expect, it } from "vitest";
import type { AssessmentResponse } from "../types/motorTwin";
import { mapAssessmentToVisualState, mapRpmToVisualDegPerSec } from "../utils/twinStateMapper";

function makeBaseAssessment(overrides: Partial<AssessmentResponse> = {}): AssessmentResponse {
  return {
    stream_id: "s1",
    data_mode: "historical_fair",
    phase: "01-Start 3V",
    recording: "MOTOR-DC_2020_12_02_17_25_04_Analogico.hdf5",
    window_index: 0,
    event_timestamp: "2020-12-02T17:25:03.604000",
    model_name: "Isolation Forest",
    feature_group: "G3_VIB_ONLY_8_LOG",
    normality_score: 0.06,
    threshold: -0.0487,
    calibration_min_anchor: -0.1016,
    score_margin: 0.1087,
    is_anomalous: false,
    prediction: 1,
    provisional_category: "PROVISIONAL_WITHIN_REF_BASELINE",
    alert_interpretation: "WITHIN_3V_REFERENCE_BASELINE",
    actionable_escalation: false,
    plain_english_summary: "Within baseline.",
    persistence: {
      persistence_state: "NORMAL",
      alert_active: false,
      consecutive_anomalous: 0,
      consecutive_normal: 1,
      recent_anomalous_count: 0,
      recent_window_count: 1,
      total_windows_seen: 1,
    },
    operating_regime: {
      regime: "3V_REGIME",
      voltage_v: 2.96,
      current_a: 1.61,
      speed_rpm: 7890,
      matches_3v_reference_regime: true,
      context_note: "Nominal 3V",
    },
    vibration_deviations: [],
    operating_context_changes: [],
    recommendations: ["Continue routine monitoring."],
    ...overrides,
  };
}

describe("twinStateMapper", () => {
  it("maps NORMAL, TRANSIENT_DEVIATION, PERSISTENT_ALERT_ACTIVE (3V & 5V), RECOVERY, and CLEARED", () => {
    expect(mapAssessmentToVisualState(makeBaseAssessment()).visualState).toBe("NORMAL");

    const transient = makeBaseAssessment({
      is_anomalous: true,
      persistence: {
        persistence_state: "TRANSIENT_DEVIATION",
        alert_active: false,
        consecutive_anomalous: 1,
        consecutive_normal: 0,
        recent_anomalous_count: 1,
        recent_window_count: 2,
        total_windows_seen: 2,
      },
    });
    expect(mapAssessmentToVisualState(transient).visualState).toBe("TRANSIENT_DEVIATION");

    const persistent3v = makeBaseAssessment({
      is_anomalous: true,
      alert_interpretation: "PERSISTENT_3V_BASELINE_DEVIATION",
      actionable_escalation: true,
      persistence: {
        persistence_state: "PERSISTENT_ALERT_ACTIVE",
        alert_active: true,
        consecutive_anomalous: 3,
        consecutive_normal: 0,
        recent_anomalous_count: 3,
        recent_window_count: 3,
        total_windows_seen: 3,
      },
    });
    const res3v = mapAssessmentToVisualState(persistent3v);
    expect(res3v.visualState).toBe("PERSISTENT_ALERT_ACTIVE");
    expect(res3v.isRegimeShifted5V).toBe(false);
    expect(res3v.accentColor).toBe("#EF4444");

    const persistent5v = makeBaseAssessment({
      is_anomalous: true,
      alert_interpretation: "PERSISTENT_DEVIATION_UNDER_5V_REGIME",
      actionable_escalation: false,
      operating_regime: {
        regime: "5V_REGIME",
        voltage_v: 4.85,
        current_a: 2.55,
        speed_rpm: 9700,
        matches_3v_reference_regime: false,
        context_note: "5V regime",
      },
      persistence: {
        persistence_state: "PERSISTENT_ALERT_ACTIVE",
        alert_active: true,
        consecutive_anomalous: 3,
        consecutive_normal: 0,
        recent_anomalous_count: 3,
        recent_window_count: 3,
        total_windows_seen: 3,
      },
    });
    const res5v = mapAssessmentToVisualState(persistent5v);
    expect(res5v.visualState).toBe("PERSISTENT_ALERT_ACTIVE");
    expect(res5v.isRegimeShifted5V).toBe(true);

    const recovery = makeBaseAssessment({
      persistence: {
        persistence_state: "PERSISTENT_ALERT_ACTIVE",
        alert_active: true,
        consecutive_anomalous: 0,
        consecutive_normal: 2,
        recent_anomalous_count: 3,
        recent_window_count: 5,
        total_windows_seen: 5,
      },
    });
    const resRec = mapAssessmentToVisualState(recovery);
    expect(resRec.visualState).toBe("RECOVERY");
    expect(resRec.recoveryProgressText).toContain("2 / 3");

    const cleared = makeBaseAssessment({
      persistence: {
        persistence_state: "PERSISTENT_ALERT_CLEARED",
        alert_active: false,
        consecutive_anomalous: 0,
        consecutive_normal: 3,
        recent_anomalous_count: 2,
        recent_window_count: 5,
        total_windows_seen: 6,
      },
    });
    expect(mapAssessmentToVisualState(cleared).visualState).toBe("PERSISTENT_ALERT_CLEARED");
  });

  it("maps RPM to perceptual angular velocity and stops at RPM=0 or paused", () => {
    expect(mapRpmToVisualDegPerSec(0, true)).toBe(0);
    expect(mapRpmToVisualDegPerSec(7890, false)).toBe(0);
    expect(mapRpmToVisualDegPerSec(7890, true)).toBeCloseTo(946.8, 1);
    expect(mapRpmToVisualDegPerSec(12000, true)).toBe(1080);
  });
});
