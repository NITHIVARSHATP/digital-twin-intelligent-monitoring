import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { TelemetryTrends } from "../components/dashboard/TelemetryTrends";
import { defaultMotorApi } from "../services/motorApi";
import type { AssessmentResponse, TelemetrySnapshot } from "../types/motorTwin";

const telemetry: TelemetrySnapshot = {
  vibration_rms: 1.25,
  vibration_peak_abs: 3.4,
  vibration_crest_factor: 2.72,
  vibration_dominant_frequency_hz: 1200,
  vibration_band_power_0_4000_hz: 0.12,
  vibration_band_power_4000_8000_hz: 0.08,
  vibration_band_power_8000_16000_hz: 0.05,
  vibration_band_power_16000_25600_hz: 0.02,
  speed_rpm: 8000,
  Current: 1.5,
  Voltage: 3,
  temp_mot: 27,
  temp_amb: 22,
};

const sample = { stream_id: "view-test-stream", telemetry } as AssessmentResponse;

afterEach(() => vi.restoreAllMocks());

describe("TelemetryTrends view modes", () => {
  it("shows key vibration readings in Simple and all channels/history controls in Technical", async () => {
    vi.spyOn(defaultMotorApi, "getMotorHistory").mockResolvedValue({
      stream_id: sample.stream_id,
      count: 2,
      items: [sample, sample],
    });

    const view = render(<TelemetryTrends streamId={sample.stream_id} dataMode="historical_fair" technical={false} />);
    expect(await screen.findByRole("heading", { name: "Key readings" })).toBeInTheDocument();
    expect(screen.getAllByText("Vibration RMS").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Vibration peak absolute").length).toBeGreaterThan(0);
    expect(screen.queryByText("Ambient temperature")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("HISTORY WINDOW")).not.toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Telemetry channel" }).querySelectorAll("option")).toHaveLength(2);

    view.rerender(<TelemetryTrends streamId={sample.stream_id} dataMode="historical_fair" technical={true} />);
    expect(await screen.findByRole("heading", { name: "All telemetry channels" })).toBeInTheDocument();
    expect(screen.getAllByText("Ambient temperature").length).toBeGreaterThan(0);
    expect(screen.getByLabelText("HISTORY WINDOW")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Telemetry channel" }).querySelectorAll("option")).toHaveLength(13);
    await waitFor(() => expect(defaultMotorApi.getMotorHistory).toHaveBeenCalledWith(sample.stream_id, 25));
  });
});
