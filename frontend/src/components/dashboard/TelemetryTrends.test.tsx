import { render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { defaultMotorApi } from "../../services/motorApi";
import type { AssessmentResponse } from "../../types/motorTwin";
import { TelemetryTrends } from "./TelemetryTrends";

vi.mock("../../services/motorApi", () => ({
  defaultMotorApi: { getMotorHistory: vi.fn() },
  MotorApiError: class MotorApiError extends Error {},
}));

const first = {
  event_timestamp: "2020-12-02T17:25:03.604000Z",
  telemetry: { vibration_rms: 0.8, vibration_peak_abs: 3.1, Voltage: 2.9 },
} as unknown as AssessmentResponse;
const second = {
  event_timestamp: "2020-12-02T17:25:03.704000Z",
  telemetry: { vibration_rms: 0.9, vibration_peak_abs: 3.3, Voltage: 3.0 },
} as unknown as AssessmentResponse;

describe("TelemetryTrends view modes", () => {
  beforeEach(() => {
    vi.mocked(defaultMotorApi.getMotorHistory).mockResolvedValue({ stream_id: "stream-1", count: 2, items: [first, second] });
  });

  it("keeps Simple mode to essential vibration channels and explains the chart context", async () => {
    render(<TelemetryTrends streamId="stream-1" dataMode="historical_fair" technical={false} />);
    const channel = await screen.findByRole("combobox", { name: "Telemetry channel" });
    await waitFor(() => expect(channel.querySelectorAll("option")).toHaveLength(2));
    expect(within(channel).getByRole("option", { name: "Vibration RMS" })).toBeInTheDocument();
    expect(within(channel).getByRole("option", { name: "Vibration peak absolute" })).toBeInTheDocument();
    expect(screen.getByText(/Historical motor dataset/i)).toBeInTheDocument();
    expect(screen.getByText(/normal 5V operation can also differ from that 3V baseline/i)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Vibration RMS from 0.8000 to 0.9000 raw/ })).toBeInTheDocument();
    expect(screen.queryByLabelText("HISTORY WINDOW")).not.toBeInTheDocument();
  });

  it("retains all channels and the history-window control in Technical mode", async () => {
    render(<TelemetryTrends streamId="stream-1" dataMode="synthetic_controlled" technical />);
    const channel = await screen.findByRole("combobox", { name: "Telemetry channel" });
    await waitFor(() => expect(channel.querySelectorAll("option")).toHaveLength(13));
    expect(screen.getByLabelText("HISTORY WINDOW")).toBeInTheDocument();
    expect(screen.getByText(/Synthetic stream · not physical measurements/i)).toBeInTheDocument();
    expect(within(channel).getByRole("option", { name: "Supply voltage" })).toBeInTheDocument();
  });
});
