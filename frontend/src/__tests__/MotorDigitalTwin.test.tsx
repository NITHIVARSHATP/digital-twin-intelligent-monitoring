import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MotorDigitalTwin } from "../components/digital-twin";
import type { AssessmentResponse, SessionStateResponse } from "../types/motorTwin";

const assessment = {
  stream_id: "hist_demo", data_mode: "historical_fair", phase: "01-Start 3V", recording: "recording.hdf5", window_index: 4,
  event_timestamp: "2020-12-02T17:25:04.004000", model_name: "Isolation Forest", feature_group: "G3_VIB_ONLY_8_LOG",
  normality_score: 0.0621, threshold: -0.0487, calibration_min_anchor: -0.1016, score_margin: 0.1108, is_anomalous: false,
  prediction: 1, provisional_category: "PROVISIONAL_WITHIN_REF_BASELINE", alert_interpretation: "WITHIN_3V_REFERENCE_BASELINE",
  actionable_escalation: false, plain_english_summary: "Vibration behaviour is within the 01-Start 3V reference baseline.",
  telemetry: { vibration_rms: 0.98, vibration_peak_abs: 3.45, vibration_crest_factor: 3.52, vibration_dominant_frequency_hz: 12225,
    vibration_band_power_0_4000_hz: 0.25, vibration_band_power_4000_8000_hz: 0.08, vibration_band_power_8000_16000_hz: 0.61,
    vibration_band_power_16000_25600_hz: 0.1, speed_rpm: 7919.4, Current: 1.61, Voltage: 2.97, temp_mot: 26.1, temp_amb: 21.7 },
  persistence: { persistence_state: "NORMAL", alert_active: false, consecutive_anomalous: 0, consecutive_normal: 5, recent_anomalous_count: 0, recent_window_count: 5, total_windows_seen: 5 },
  operating_regime: { regime: "3V_REGIME", voltage_v: 2.97, current_a: 1.61, speed_rpm: 7919.4, matches_3v_reference_regime: true, context_note: "Nominal 3V range" },
  vibration_deviations: [], operating_context_changes: [], recommendations: ["Continue routine monitoring."],
} as unknown as AssessmentResponse;

const stream = {
  stream_id: "hist_demo", data_mode: "historical_fair", status: "active", created_at: "2026-12-13T12:00:00+00:00",
  last_updated_at: "2026-12-13T12:00:05+00:00", windows_processed: 5, history_count: 5, alert_active: false, persistence_state: "NORMAL",
} as SessionStateResponse;

const renderTwin = (overrides: Partial<Parameters<typeof MotorDigitalTwin>[0]> = {}) => render(
  <MotorDigitalTwin lifecycleState="STREAM_ACTIVE_RECEIVING" selectedStream={stream} assessment={assessment} errorMessage={null}
    technical={true} visualAnimationPaused={false} onToggleVisualAnimation={vi.fn()} {...overrides} />,
);

describe("MotorDigitalTwin", () => {
  it("shows the motor schematic and current stream state without duplicating telemetry panels", () => {
    renderTwin();
    expect(screen.getByTestId("motor-schematic-svg")).toBeInTheDocument();
    expect(screen.getByTestId("visual-state-badge")).toHaveTextContent("WITHIN 3V REFERENCE");
    expect(screen.getByTestId("regime-badge")).toHaveTextContent("3V_REGIME");
    expect(screen.getByText("Stream: hist_demo · Windows: 5")).toBeInTheDocument();
    expect(screen.getByText("Illustrative schematic geometry; the drawing is not a calibrated physical model.")).toBeInTheDocument();
    expect(screen.queryByTestId("telemetry-grid")).not.toBeInTheDocument();
  });

  it("hides stream identifiers in Simple mode while preserving the visual and status", () => {
    renderTwin({ technical: false });
    expect(screen.getByTestId("motor-schematic-svg")).toBeInTheDocument();
    expect(screen.getByTestId("visual-state-badge")).toHaveTextContent("WITHIN 3V REFERENCE");
    expect(screen.getByText("Selected stream visualization")).toBeInTheDocument();
    expect(screen.queryByText(/Stream: hist_demo/)).not.toBeInTheDocument();
  });

  it("shows the reference caveat for 5V assessment and distinguishes stale telemetry", () => {
    const flagged5v = {
      ...assessment, is_anomalous: true,
      persistence: { ...assessment.persistence, persistence_state: "PERSISTENT_ALERT_ACTIVE", alert_active: true, consecutive_anomalous: 3 },
      operating_regime: { ...assessment.operating_regime, regime: "5V_REGIME", voltage_v: 4.88, matches_3v_reference_regime: false },
    } as AssessmentResponse;
    renderTwin({ lifecycleState: "STREAM_ACTIVE_STALE", assessment: flagged5v });
    expect(screen.getByTestId("regime-5v-banner")).toBeInTheDocument();
    expect(screen.getByTestId("lifecycle-badge")).toHaveTextContent("No New Telemetry (>3s)");
    expect(screen.getByTestId("visual-state-badge")).toBeInTheDocument();
  });
});
