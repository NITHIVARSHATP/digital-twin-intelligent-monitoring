import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { useMotorStream } from "../hooks/useMotorStream";

vi.mock("../hooks/useMotorStream", () => ({ useMotorStream: vi.fn() }));
vi.mock("../components/digital-twin", () => ({
  MotorDigitalTwin: ({ technical }: { technical: boolean }) => <div data-testid="twin-view-mode">{technical ? "Technical" : "Simple"}</div>,
}));
vi.mock("../components/dashboard/TelemetryTrends", () => ({
  TelemetryTrends: ({ technical }: { technical: boolean }) => <div data-testid="telemetry-view-mode">{technical ? "Technical" : "Simple"}</div>,
}));

describe("App global view mode", () => {
  beforeEach(() => {
    vi.mocked(useMotorStream).mockReturnValue({
      lifecycleState: "NO_STREAM_SELECTED",
      streams: [],
      selectedStream: null,
      assessment: null,
      errorMessage: null,
      lastUpdatedAtMs: null,
      visualAnimationPaused: false,
      setVisualAnimationPaused: vi.fn(),
      refreshNow: vi.fn(),
    });
  });

  it("forwards the selected mode to Telemetry and Digital Twin across navigation", () => {
    render(<App />);
    const navigation = within(screen.getByRole("navigation", { name: "Application sections" }));
    fireEvent.click(navigation.getByRole("button", { name: /Telemetry & Trends/ }));
    expect(screen.getByTestId("telemetry-view-mode")).toHaveTextContent("Simple");

    fireEvent.click(screen.getByRole("button", { name: "Technical" }));
    expect(screen.getByTestId("telemetry-view-mode")).toHaveTextContent("Technical");

    fireEvent.click(navigation.getByRole("button", { name: /Digital Twin/ }));
    expect(screen.getByTestId("twin-view-mode")).toHaveTextContent("Technical");

    fireEvent.click(screen.getByRole("button", { name: "Simple" }));
    expect(screen.getByTestId("twin-view-mode")).toHaveTextContent("Simple");
  });
});
