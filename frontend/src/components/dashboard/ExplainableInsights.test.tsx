import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { AssessmentResponse } from "../../types/motorTwin";
import { ExplainableInsights } from "./ExplainableInsights";

const assessment = {
  stream_id: "stream-1",
  data_mode: "historical_fair",
  model_name: "Isolation Forest",
  feature_group: "G3_VIB_ONLY_8_LOG",
  normality_score: -0.08,
  threshold: -0.04868251483121897,
  calibration_min_anchor: -0.15,
  score_margin: -0.0313,
  is_anomalous: true,
  prediction: -1,
  provisional_category: "PROVISIONAL_TRANSIENT_DEVIATION",
  alert_interpretation: "TRANSIENT_NON_PERSISTENT_DEVIATION",
  actionable_escalation: false,
  plain_english_summary: "Vibration differs from the 3V reference; this is not a confirmed fault.",
  persistence: { persistence_state: "TRANSIENT_DEVIATION", alert_active: false, consecutive_anomalous: 1, consecutive_normal: 0, recent_anomalous_count: 1, recent_window_count: 1, total_windows_seen: 8 },
  operating_regime: { regime: "3V_REGIME", voltage_v: 2.95, current_a: 1.6, speed_rpm: 7900, matches_3v_reference_regime: true, context_note: "3V reference range" },
  telemetry: { Voltage: 2.95, speed_rpm: 7900 },
  vibration_deviations: [{ feature: "vibration_rms", feature_category: "vibration_mechanical", feature_space: "original", observed_value: 1.2, reference_median: 0.8, robust_z: 2.2, abs_robust_z: 2.2, direction: "Above 3V reference" }],
  operating_context_changes: [],
  recommendations: [],
} as unknown as AssessmentResponse;

describe("ExplainableInsights", () => {
  it("shows the backend explanation and actual shifted feature for an instantaneous deviation", () => {
    render(<ExplainableInsights streamId="stream-1" assessment={assessment} technical={false} />);
    expect(screen.getByRole("heading", { name: "Vibration Difference Observed" })).toBeInTheDocument();
    expect(screen.getByText(/looks different from the reference pattern/i)).toBeInTheDocument();
    expect(screen.getByText("Vibration RMS")).toBeInTheDocument();
    expect(screen.getByText("Above 3V reference")).toBeInTheDocument();
    expect(screen.getByText(/not identified causes/i)).toBeInTheDocument();
  });

  it("uses the backend persistent alert state and does not infer it from one anomaly", () => {
    const persistent = { ...assessment, persistence: { ...assessment.persistence, alert_active: true } } as AssessmentResponse;
    const { rerender } = render(<ExplainableInsights streamId="stream-1" assessment={assessment} technical={false} />);
    expect(screen.getByRole("heading", { name: "Vibration Difference Observed" })).toBeInTheDocument();
    rerender(<ExplainableInsights streamId="stream-1" assessment={persistent} technical={false} />);
    expect(screen.getByRole("heading", { name: "Persistent Anomaly Alert" })).toBeInTheDocument();
  });

  it("explains normal status and handles missing assessment", () => {
    const normal = { ...assessment, is_anomalous: false, persistence: { ...assessment.persistence, alert_active: false }, plain_english_summary: "No persistent vibration deviation relative to the reference." } as AssessmentResponse;
    const { rerender } = render(<ExplainableInsights streamId="stream-1" assessment={normal} technical={false} />);
    expect(screen.getByRole("heading", { name: "Normal Operation" })).toBeInTheDocument();
    expect(screen.getByText(/latest vibration reading is consistent with the reference pattern/i)).toBeInTheDocument();
    rerender(<ExplainableInsights streamId={null} assessment={null} technical={false} />);
    expect(screen.getByRole("heading", { name: "Waiting for Assessment" })).toBeInTheDocument();
  });

  it("keeps the backend wording available in Technical View", () => {
    render(<ExplainableInsights streamId="stream-1" assessment={assessment} technical />);
    expect(screen.getByText(assessment.plain_english_summary)).toBeInTheDocument();
  });
});
