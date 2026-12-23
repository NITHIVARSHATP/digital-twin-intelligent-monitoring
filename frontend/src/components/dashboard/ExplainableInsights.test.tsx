import { act, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { defaultMotorApi } from "../../services/motorApi";
import type { AssessmentResponse } from "../../types/motorTwin";
import { ExplainableInsights } from "./ExplainableInsights";

vi.mock("../../services/motorApi", () => ({
  defaultMotorApi: { getMotorHistory: vi.fn() },
  MotorApiError: class MotorApiError extends Error {},
}));

const baseAssessment = {
  stream_id: "stream-review-7",
  data_mode: "historical_fair",
  phase: "01-Start 3V",
  recording: "recording-01",
  window_index: 7,
  event_timestamp: "2020-12-02T17:25:04.304000Z",
  model_name: "Isolation Forest",
  feature_group: "G3_VIB_ONLY_8_LOG",
  normality_score: -0.08,
  threshold: -0.04868251483121897,
  calibration_min_anchor: -0.15,
  score_margin: -0.03131748516878103,
  is_anomalous: true,
  prediction: -1,
  provisional_category: "PROVISIONAL_TRANSIENT_DEVIATION",
  alert_interpretation: "TRANSIENT_NON_PERSISTENT_DEVIATION",
  actionable_escalation: false,
  plain_english_summary: "Vibration observations differ statistically from the 3V reference; this is not a confirmed fault.",
  persistence: {
    persistence_state: "TRANSIENT_DEVIATION",
    alert_active: false,
    consecutive_anomalous: 1,
    consecutive_normal: 0,
    recent_anomalous_count: 1,
    recent_window_count: 1,
    total_windows_seen: 8,
  },
  operating_regime: {
    regime: "3V_REGIME",
    voltage_v: 2.95,
    current_a: 1.6,
    speed_rpm: 7900,
    matches_3v_reference_regime: true,
    context_note: "Operating within the observed 3V reference voltage range.",
  },
  vibration_deviations: [{
    feature: "vibration_rms",
    feature_category: "vibration_mechanical",
    feature_space: "original",
    observed_value: 1.2,
    reference_median: 0.8,
    robust_z: 2.2,
    abs_robust_z: 2.2,
    direction: "Above 3V reference",
  }],
  operating_context_changes: [{
    feature: "Voltage",
    feature_category: "operating_context",
    unit: "V",
    observed_value: 2.95,
    reference_median: 3.0,
    robust_z: -0.1,
    abs_robust_z: 0.1,
    direction: "At 3V reference median",
  }],
  recommendations: ["Continue observing subsequent windows before escalating."],
} as unknown as AssessmentResponse;

function assessmentWith(overrides: Partial<AssessmentResponse> = {}): AssessmentResponse {
  return {
    ...baseAssessment,
    ...overrides,
    persistence: { ...baseAssessment.persistence, ...overrides.persistence },
    operating_regime: { ...baseAssessment.operating_regime, ...overrides.operating_regime },
  } as AssessmentResponse;
}

async function renderAssessment(assessment: AssessmentResponse, technical = false) {
  await act(async () => {
    render(<ExplainableInsights streamId={assessment.stream_id} assessment={assessment} technical={technical} />);
    await Promise.resolve();
  });
}

describe("ExplainableInsights", () => {
  beforeEach(() => {
    vi.mocked(defaultMotorApi.getMotorHistory).mockResolvedValue({ stream_id: baseAssessment.stream_id, count: 0, items: [] });
  });

  it("explains a normal assessment and historical provenance", async () => {
    const normal = assessmentWith({
      normality_score: 0.08,
      score_margin: 0.12868251483121897,
      is_anomalous: false,
      prediction: 1,
      provisional_category: "PROVISIONAL_WITHIN_REF_BASELINE",
      alert_interpretation: "WITHIN_3V_REFERENCE_BASELINE",
      plain_english_summary: "No persistent vibration deviation relative to the reference.",
      persistence: { ...baseAssessment.persistence, persistence_state: "NORMAL", alert_active: false, consecutive_anomalous: 0, consecutive_normal: 1 },
      recommendations: ["Continue routine monitoring."],
    });
    await renderAssessment(normal);
    expect(screen.getAllByText("Within reference threshold").length).toBeGreaterThan(0);
    expect(screen.getByText("Historical motor data")).toBeInTheDocument();
    expect(screen.getByText("At or above selected reference")).toBeInTheDocument();
    expect(screen.getByText("Continue routine monitoring.")).toBeInTheDocument();
    expect(screen.getByText(/not the probability/i)).toBeInTheDocument();
  });

  it("distinguishes an instantaneous anomaly from a persistent alert", async () => {
    await renderAssessment(baseAssessment);
    expect(screen.getAllByText("Instantaneous deviation detected").length).toBeGreaterThan(0);
    expect(screen.getByText("Not active · instantaneous deviation")).toBeInTheDocument();
    expect(screen.getByText(/do not establish a cause/i)).toBeInTheDocument();
    expect(screen.queryByText("Isolation Forest")).not.toBeInTheDocument();
    expect(screen.queryByText("-0.080000000000")).not.toBeInTheDocument();
    expect(screen.queryByText("stream-review-7")).not.toBeInTheDocument();
  });

  it("uses actual persistent state and separates monitoring from acquisition recommendations", async () => {
    const persistent = assessmentWith({
      provisional_category: "PROVISIONAL_PERSISTENT_HIGH_DEVIATION",
      alert_interpretation: "PERSISTENT_3V_BASELINE_DEVIATION",
      actionable_escalation: true,
      persistence: { ...baseAssessment.persistence, persistence_state: "PERSISTENT_ALERT_ACTIVE", alert_active: true, consecutive_anomalous: 3, recent_anomalous_count: 3, recent_window_count: 3 },
      recommendations: ["Continue monitoring subsequent windows.", "Verify motor power supply and sensor/DAQ channel integrity."],
    });
    await renderAssessment(persistent);
    expect(screen.getAllByText("Persistent alert active").length).toBeGreaterThan(0);
    expect(screen.getByText(/three consecutive anomalous windows OR four anomalous windows in the latest five/i)).toBeInTheDocument();
    expect(screen.getByText(/Repeated below-threshold observations met the backend persistence criteria/i)).toBeInTheDocument();
    expect(screen.getByText("Continue monitoring")).toBeInTheDocument();
    expect(screen.getByText("Check sensor and acquisition conditions")).toBeInTheDocument();
    expect(screen.getByText("Verify motor power supply and sensor/DAQ channel integrity.")).toBeInTheDocument();
  });

  it("shows recovery only when the backend reports a cleared alert", async () => {
    const recovered = assessmentWith({
      is_anomalous: false,
      prediction: 1,
      provisional_category: "PROVISIONAL_TRANSIENT_DEVIATION",
      alert_interpretation: "TRANSIENT_NON_PERSISTENT_DEVIATION",
      persistence: { ...baseAssessment.persistence, persistence_state: "PERSISTENT_ALERT_CLEARED", alert_active: false, consecutive_anomalous: 0, consecutive_normal: 3 },
      recommendations: [],
    });
    await renderAssessment(recovered);
    expect(screen.getAllByText("Persistent alert cleared").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Observe recovery").length).toBeGreaterThan(0);
    expect(screen.getByText(/continue watching subsequent windows/i)).toBeInTheDocument();
  });

  it("explains a 5V reference-regime mismatch without diagnosing a fault", async () => {
    const fiveV = assessmentWith({
      operating_regime: { regime: "5V_REGIME", voltage_v: 4.9, current_a: 2.1, speed_rpm: 10000, matches_3v_reference_regime: false, context_note: "Operating in 5V higher-speed regime." },
      alert_interpretation: "PERSISTENT_DEVIATION_UNDER_5V_REGIME",
    });
    await renderAssessment(fiveV);
    expect(screen.getByText(/Vibration characteristics differ from the selected 3V reference baseline/i)).toBeInTheDocument();
    expect(screen.getAllByText(/does not independently confirm a motor fault/i).length).toBeGreaterThan(0);
    expect(screen.getByText("5V operating condition")).toBeInTheDocument();
  });

  it("keeps technical evidence and identifiers in Technical mode and labels synthetic data", async () => {
    const synthetic = assessmentWith({ data_mode: "synthetic_controlled", scenario_id: "synthetic_3v_vibration_ramp" });
    await renderAssessment(synthetic, true);
    expect(screen.getByText("Isolation Forest")).toBeInTheDocument();
    expect(screen.getByText("G3_VIB_ONLY_8_LOG")).toBeInTheDocument();
    expect(screen.getByText("stream-review-7")).toBeInTheDocument();
    expect(screen.getByText("-0.080000000000")).toBeInTheDocument();
    expect(screen.getByText("-0.04868251483121897")).toBeInTheDocument();
    expect(screen.getByText("Scenario ID").parentElement).toHaveTextContent("synthetic_3v_vibration_ramp");
    expect(screen.getByText("Backend state").parentElement).toHaveTextContent("TRANSIENT_DEVIATION");
    expect(screen.getByText("synthetic_controlled · synthetic scenario data")).toBeInTheDocument();
    expect(screen.getByText(/dataset has no independent ground-truth fault labels/i)).toBeInTheDocument();
  });
});
