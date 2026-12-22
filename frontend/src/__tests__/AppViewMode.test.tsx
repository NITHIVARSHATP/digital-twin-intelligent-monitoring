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
vi.mock("../components/dashboard/AIIntelligence", () => ({ AIIntelligence: ({ technical }: { technical: boolean }) => <div data-testid="intelligence-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/ExplainableInsights", () => ({ ExplainableInsights: ({ technical }: { technical: boolean }) => <div data-testid="insights-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/ForecastingDashboard", () => ({ ForecastingDashboard: ({ technical }: { technical: boolean }) => <div data-testid="forecasting-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/SimulationLab", () => ({ SimulationLab: ({ technical }: { technical: boolean }) => <div data-testid="simulation-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/HistoricalReplay", () => ({ HistoricalReplay: ({ technical }: { technical: boolean }) => <div data-testid="replay-view-mode">{technical ? "Technical" : "Simple"}</div> }));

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

  it("forwards the global mode to all seven child destinations and preserves it across navigation", () => {
    render(<App />);
    const navigation = within(screen.getByRole("navigation", { name: "Application sections" }));
    fireEvent.click(screen.getByRole("button", { name: "Technical" }));
    const destinations = [
      ["Digital Twin", "twin-view-mode"], ["Telemetry & Trends", "telemetry-view-mode"],
      ["AI Intelligence", "intelligence-view-mode"], ["Explainable Insights", "insights-view-mode"],
      ["Forecasting", "forecasting-view-mode"], ["Simulation Lab", "simulation-view-mode"],
      ["Historical Replay", "replay-view-mode"],
    ] as const;
    for (const [label, testId] of destinations) {
      fireEvent.click(navigation.getByRole("button", { name: new RegExp(label) }));
      expect(screen.getByTestId(testId)).toHaveTextContent("Technical");
    }
    fireEvent.click(navigation.getByRole("button", { name: /Overview/ }));
    expect(screen.getByRole("button", { name: "Technical" })).toHaveClass("mode-selected");
    fireEvent.click(screen.getByRole("button", { name: "Simple" }));
    fireEvent.click(navigation.getByRole("button", { name: /Historical Replay/ }));
    expect(screen.getByTestId("replay-view-mode")).toHaveTextContent("Simple");
    fireEvent.click(navigation.getByRole("button", { name: /Overview/ }));
    expect(screen.getByRole("button", { name: "Simple" })).toHaveClass("mode-selected");
  });
});
