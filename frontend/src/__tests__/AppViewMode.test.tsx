import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { useMotorStream } from "../hooks/useMotorStream";

vi.mock("../hooks/useMotorStream", () => ({ useMotorStream: vi.fn() }));
vi.mock("../components/digital-twin", () => ({ MotorDigitalTwin: ({ technical }: { technical: boolean }) => <div data-testid="twin-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/TelemetryTrends", () => ({ TelemetryTrends: () => null }));
vi.mock("../components/dashboard/ForecastingDashboard", () => ({ ForecastingDashboard: () => null }));
vi.mock("../components/dashboard/ExplainableInsights", () => ({ ExplainableInsights: ({ technical }: { technical: boolean }) => <div data-testid="insights-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/SimulationLab", () => ({ SimulationLab: ({ technical }: { technical: boolean }) => <div data-testid="simulation-view-mode">{technical ? "Technical" : "Simple"}</div> }));
vi.mock("../components/dashboard/HistoricalReplay", () => ({ HistoricalReplay: ({ technical }: { technical: boolean }) => <div data-testid="replay-view-mode">{technical ? "Technical" : "Simple"}</div> }));

describe("App global view mode", () => {
  beforeEach(() => {
    vi.mocked(useMotorStream).mockReturnValue({
      lifecycleState: "NO_STREAM_SELECTED", streams: [], selectedStream: null, assessment: null,
      errorMessage: null, lastUpdatedAtMs: null, visualAnimationPaused: false,
      setVisualAnimationPaused: vi.fn(), refreshNow: vi.fn(),
    });
  });

  it("shows the five current destinations in the intended order", () => {
    render(<App />);
    const navigation = within(screen.getByRole("navigation", { name: "Application sections" }));
    expect(navigation.getAllByRole("button").map((button) => button.textContent?.replace(/[◇↗◎◷]/g, "").trim())).toEqual([
      "Digital Twin", "Explainable Insights", "Simulation Lab", "Historical Replay",
    ]);
    expect(navigation.queryByRole("button", { name: /Telemetry & Trends/ })).not.toBeInTheDocument();
    expect(navigation.queryByRole("button", { name: /Forecasting/ })).not.toBeInTheDocument();
    expect(navigation.queryByRole("button", { name: /AI Intelligence/ })).not.toBeInTheDocument();
  });

  it("does not claim the backend is connected before the first request completes", () => {
    vi.mocked(useMotorStream).mockReturnValue({
      lifecycleState: "INITIAL_LOADING", streams: [], selectedStream: null, assessment: null,
      errorMessage: null, lastUpdatedAtMs: null, visualAnimationPaused: false,
      setVisualAnimationPaused: vi.fn(), refreshNow: vi.fn(),
    });
    render(<App />);
    expect(screen.getByText("Connecting to backend")).toBeInTheDocument();
  });

  it("forwards the global mode to each destination and keeps it while navigating", () => {
    render(<App />);
    const navigation = within(screen.getByRole("navigation", { name: "Application sections" }));
    fireEvent.click(screen.getByRole("button", { name: "Technical" }));
    expect(screen.getByTestId("twin-view-mode")).toHaveTextContent("Technical");
    for (const [label, testId] of [["Explainable Insights", "insights-view-mode"], ["Simulation Lab", "simulation-view-mode"], ["Historical Replay", "replay-view-mode"]] as const) {
      fireEvent.click(navigation.getByRole("button", { name: new RegExp(label) }));
      expect(screen.getByTestId(testId)).toHaveTextContent("Technical");
    }
    fireEvent.click(navigation.getByRole("button", { name: /Digital Twin/ }));
    expect(screen.getByRole("button", { name: "Technical" })).toHaveClass("mode-selected");
    fireEvent.click(screen.getByRole("button", { name: "Simple" }));
    fireEvent.click(navigation.getByRole("button", { name: /Historical Replay/ }));
    expect(screen.getByTestId("replay-view-mode")).toHaveTextContent("Simple");
  });
});
