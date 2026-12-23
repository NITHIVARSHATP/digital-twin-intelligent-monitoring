import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MotorDigitalTwin } from "../components/digital-twin";
import type { AssessmentResponse, SessionStateResponse } from "../types/motorTwin";

const SAMPLE_ASSESSMENT: AssessmentResponse = {
  stream_id: "hist_demo",
  data_mode: "historical_fair",
  phase: "01-Start 3V",
  recording: "MOTOR-DC_2020_12_02_17_25_04_Analogico.hdf5",
  window_index: 4,
  event_timestamp: "2020-12-02T17:25:04.004000",
  model_name: "Isolation Forest",
  feature_group: "G3_VIB_ONLY_8_LOG",
  normality_score: 0.0621,
  threshold: -0.0487,
  calibration_min_anchor: -0.1016,
  score_margin: 0.1108,
  is_anomalous: false,
  prediction: 1,
  provisional_category: "PROVISIONAL_WITHIN_REF_BASELINE",
  alert_interpretation: "WITHIN_3V_REFERENCE_BASELINE",
  actionable_escalation: false,
  plain_english_summary: "Vibration behaviour is within the 01-Start 3V reference baseline.",
  telemetry: {
    vibration_rms: 0.98,
    vibration_peak_abs: 3.45,
    vibration_crest_factor: 3.52,
    vibration_dominant_frequency_hz: 12225,
    vibration_band_power_0_4000_hz: 0.25,
    vibration_band_power_4000_8000_hz: 0.08,
    vibration_band_power_8000_16000_hz: 0.61,
    vibration_band_power_16000_25600_hz: 0.1,
    speed_rpm: 7919.4,
    Current: 1.61,
    Voltage: 2.97,
    temp_mot: 26.1,
    temp_amb: 21.7,
  },
  persistence: {
    persistence_state: "NORMAL",
    alert_active: false,
    consecutive_anomalous: 0,
    consecutive_normal: 5,
    recent_anomalous_count: 0,
    recent_window_count: 5,
    total_windows_seen: 5,
  },
  operating_regime: {
    regime: "3V_REGIME",
    voltage_v: 2.97,
    current_a: 1.61,
    speed_rpm: 7919.4,
    matches_3v_reference_regime: true,
    context_note: "Nominal 3V range",
  },
  vibration_deviations: [
    {
      feature: "vibration_rms",
      feature_category: "vibration_mechanical",
      feature_space: "original",
      observed_value: 0.98,
      reference_median: 1.03,
      robust_z: -0.45,
      abs_robust_z: 0.45,
      direction: "Below 3V reference",
    },
  ],
  operating_context_changes: [
    {
      feature: "Voltage",
      feature_category: "operating_context",
      unit: "V",
      observed_value: 2.97,
      reference_median: 2.96,
      robust_z: 0.1,
      abs_robust_z: 0.1,
      direction: "Above 3V reference",
    },
  ],
  recommendations: ["Continue routine monitoring."],
};

const SAMPLE_STREAM: SessionStateResponse = {
  stream_id: "hist_demo",
  data_mode: "historical_fair",
  status: "active",
  created_at: "2026-12-13T12:00:00+00:00",
  last_updated_at: "2026-12-13T12:00:05+00:00",
  windows_processed: 5,
  history_count: 5,
  alert_active: false,
  persistence_state: "NORMAL",
};

describe("MotorDigitalTwin", () => {
  it("renders inline SVG, all 13 telemetry cards, and historical provenance", () => {
    render(
      <MotorDigitalTwin
        lifecycleState="STREAM_ACTIVE_RECEIVING"
        selectedStream={SAMPLE_STREAM}
        assessment={SAMPLE_ASSESSMENT}
        errorMessage={null}
        technical={true}
        visualAnimationPaused={false}
        onToggleVisualAnimation={vi.fn()}
      />,
    );

    expect(screen.getByTestId("motor-schematic-svg")).toBeInTheDocument();
    expect(screen.getByTestId("provenance-badge")).toHaveTextContent("HISTORICAL MOTOR DATA");
    expect(screen.getByTestId("telemetry-grid").children).toHaveLength(13);
    expect(screen.getByTestId("twin-technical-telemetry")).toHaveTextContent("Normality Score (IF)");
    expect(screen.getByTestId("twin-technical-explanation")).toHaveTextContent("z = -0.45");
    expect(screen.getByTestId("visual-state-badge")).toHaveTextContent("WITHIN 3V REFERENCE");
    expect(screen.getByText("Illustrative schematic geometry; the drawing is not a calibrated physical model.")).toBeInTheDocument();
    expect(screen.getByText(/Stream: hist_demo/)).toBeInTheDocument();
  });

  it("keeps a concise status, key readings, plain-language summary and source in Simple View", () => {
    render(
      <MotorDigitalTwin
        lifecycleState="STREAM_ACTIVE_RECEIVING"
        selectedStream={SAMPLE_STREAM}
        assessment={SAMPLE_ASSESSMENT}
        errorMessage={null}
        technical={false}
        visualAnimationPaused={false}
        onToggleVisualAnimation={vi.fn()}
      />,
    );

    expect(screen.getByTestId("motor-schematic-svg")).toBeInTheDocument();
    expect(screen.getByTestId("provenance-badge")).toHaveTextContent("HISTORICAL MOTOR DATA");
    expect(screen.getByTestId("provenance-badge")).toHaveTextContent("Recorded motor telemetry");
    expect(screen.getByTestId("twin-simple-telemetry")).toHaveTextContent("Vibration RMS");
    expect(screen.getByTestId("twin-simple-telemetry")).not.toHaveTextContent("Normality Score (IF)");
    expect(screen.getByTestId("twin-simple-explanation")).toHaveTextContent(SAMPLE_ASSESSMENT.plain_english_summary);
    expect(screen.getByTestId("twin-simple-explanation")).not.toHaveTextContent("PROVISIONAL_WITHIN_REF_BASELINE");
    expect(screen.queryByText(SAMPLE_ASSESSMENT.recording!)).not.toBeInTheDocument();
    expect(screen.getByText("Illustrative schematic geometry; the drawing is not a calibrated physical model.")).toBeInTheDocument();
    expect(screen.queryByText(/Stream: hist_demo/)).not.toBeInTheDocument();
  });

  it("renders synthetic provenance, 5V regime banner, and stale telemetry state without false PAUSED", () => {
    const synth5v: AssessmentResponse = {
      ...SAMPLE_ASSESSMENT,
      data_mode: "synthetic_controlled",
      scenario_id: "synthetic_5v_nominal",
      alert_interpretation: "PERSISTENT_DEVIATION_UNDER_5V_REGIME",
      operating_regime: {
        regime: "5V_REGIME",
        voltage_v: 4.88,
        current_a: 2.65,
        speed_rpm: 9686,
        matches_3v_reference_regime: false,
        context_note: "5V regime",
      },
      persistence: {
        ...SAMPLE_ASSESSMENT.persistence,
        persistence_state: "PERSISTENT_ALERT_ACTIVE",
        alert_active: true,
        consecutive_anomalous: 3,
        consecutive_normal: 0,
      },
    };

    render(
      <MotorDigitalTwin
        lifecycleState="STREAM_ACTIVE_STALE"
        selectedStream={{ ...SAMPLE_STREAM, data_mode: "synthetic_controlled" }}
        assessment={synth5v}
        errorMessage={null}
        technical={false}
        visualAnimationPaused={false}
        onToggleVisualAnimation={vi.fn()}
      />,
    );

    expect(screen.getByTestId("provenance-badge")).toHaveTextContent("CONTROLLED SYNTHETIC SIMULATION");
    expect(screen.getByTestId("regime-5v-banner")).toBeInTheDocument();
    expect(screen.getByTestId("lifecycle-badge")).toHaveTextContent(
      "No New Telemetry (>3s) · Source May Be Idle, Paused, or Stalled",
    );
  });
});
