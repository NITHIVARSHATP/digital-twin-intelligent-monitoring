import { act, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { defaultMotorApi } from "../../services/motorApi";
import type { AssessmentResponse, ReadinessResponse } from "../../types/motorTwin";
import { AIIntelligence } from "./AIIntelligence";

vi.mock("../../services/motorApi", () => ({
  defaultMotorApi: { getReady: vi.fn(), getMotorHistory: vi.fn() },
  MotorApiError: class MotorApiError extends Error {},
}));

const threshold = -0.04868251483121897;
const assessment = {
  stream_id: "stream-technical-42",
  data_mode: "historical_fair",
  normality_score: -0.12,
  threshold,
  score_margin: -0.12 - threshold,
  is_anomalous: true,
  model_name: "Isolation Forest",
  feature_group: "G3_VIB_ONLY_8_LOG",
  recommendations: ["Compare readings with an appropriate operating reference."],
  persistence: {
    persistence_state: "PERSISTENT_ALERT_ACTIVE",
    alert_active: true,
    consecutive_anomalous: 3,
    consecutive_normal: 0,
    recent_anomalous_count: 3,
    recent_window_count: 3,
    total_windows_seen: 8,
  },
  operating_regime: {
    regime: "5V_REGIME",
    voltage_v: 4.9,
    current_a: 2.1,
    speed_rpm: 10000,
    matches_3v_reference_regime: false,
    context_note: "Operating in the 5V higher-speed regime.",
  },
  vibration_deviations: [],
  operating_context_changes: [],
} as unknown as AssessmentResponse;
const history = [
  { ...assessment, normality_score: 0.08, is_anomalous: false, persistence: { ...assessment.persistence, alert_active: false, persistence_state: "NORMAL" }, event_timestamp: "2020-12-02T17:25:03.604000Z" },
  { ...assessment, event_timestamp: "2020-12-02T17:25:03.704000Z" },
] as AssessmentResponse[];

describe("AIIntelligence presentation modes", () => {
  beforeEach(() => {
    vi.mocked(defaultMotorApi.getReady).mockResolvedValue({ ready: true, model_name: "Isolation Forest", feature_group: "G3_VIB_ONLY_8_LOG" } as ReadinessResponse);
    vi.mocked(defaultMotorApi.getMotorHistory).mockResolvedValue({ stream_id: assessment.stream_id, count: history.length, items: history });
  });

  it("explains the assessment and alert plainly in Simple mode without internal identifiers", async () => {
    await act(async () => {
      render(<AIIntelligence streamId={assessment.stream_id} assessment={assessment} technical={false} />);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(screen.getByRole("heading", { name: "Vibration pattern" })).toBeInTheDocument();
    expect(screen.getByText(/means the vibration differs from that reference/i)).toBeInTheDocument();
    expect(screen.getByText(/normal 5V operation can also differ/i)).toBeInTheDocument();
    expect(screen.getByText("Below the 3V reference")).toBeInTheDocument();
    expect(screen.getByText(/This is 5V operation compared with a 3V reference/i)).toBeInTheDocument();
    expect(screen.getAllByText("Persistent alert active").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Compare readings with an appropriate operating reference.").length).toBeGreaterThan(0);
    expect(screen.queryByText("G3_VIB_ONLY_8_LOG")).not.toBeInTheDocument();
    expect(screen.queryByText("Normality score", { exact: true })).not.toBeInTheDocument();
    expect(await screen.findByRole("img", { name: /Recorded Isolation Forest scores/i })).toBeInTheDocument();
  });

  it("retains exact model, threshold, inputs, persistence and context in Technical mode", async () => {
    await act(async () => {
      render(<AIIntelligence streamId={assessment.stream_id} assessment={assessment} technical />);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(await screen.findByText("G3_VIB_ONLY_8_LOG")).toBeInTheDocument();
    expect(screen.getByText("-0.04868251483121897")).toBeInTheDocument();
    expect(screen.getByText("5V_REGIME")).toBeInTheDocument();
    expect(screen.getByText("Consecutive anomalous").parentElement).toHaveTextContent("3");
    expect(screen.getByText("5 context features · not model inputs")).toBeInTheDocument();
    const modelInputs = screen.getByText("Eight model input features").parentElement;
    expect(modelInputs).not.toBeNull();
    expect(within(modelInputs as HTMLElement).getByText("vibration_band_power_16000_25600_hz")).toBeInTheDocument();
    expect(screen.getByText("speed_rpm")).toBeInTheDocument();
    expect(screen.getByText(/Decision rule: score </)).toBeInTheDocument();
    expect(screen.getByText(/This is 5V operation compared with a 3V reference/i)).toBeInTheDocument();
  });
});
