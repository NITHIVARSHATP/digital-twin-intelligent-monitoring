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
      streams: [{ stream_id: "overview-stream-42", data_mode: "historical_fair", status: "active", created_at: "2026-12-20T12:00:00Z", last_updated_at: "2026-12-20T12:00:01Z", closed_at: null, windows_processed: 12, history_count: 12, alert_active: false, persistence_state: "NORMAL" }],
      selectedStream: { stream_id: "overview-stream-42", data_mode: "historical_fair", status: "active", created_at: "2026-12-20T12:00:00Z", last_updated_at: "2026-12-20T12:00:01Z", closed_at: null, windows_processed: 12, history_count: 12, alert_active: false, persistence_state: "NORMAL" },
      assessment: null,
      errorMessage: null,
      lastUpdatedAtMs: null,
      visualAnimationPaused: false,
      setVisualAnimationPaused: vi.fn(),
      refreshNow: vi.fn(),
    });
  });

  it("keeps Overview provenance readable and reveals stream identifiers in Technical mode", () => {
    render(<App />);
    expect(screen.getByText("Digital Twin Motor Monitor")).toBeInTheDocument();
    expect(screen.getByText("INTELLIGENT MOTOR MONITORING")).toBeInTheDocument();
    expect(screen.getByText("See beyond the rotation.")).toBeInTheDocument();
    const provenance = within(document.querySelector(".overview-provenance") as HTMLElement);
    expect(provenance.getByText("HISTORICAL MOTOR DATA")).toBeInTheDocument();
    expect(provenance.getByText("Operating regime")).toBeInTheDocument();
    expect(provenance.queryByText("overview-stream-42")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Technical" }));
    expect(provenance.getByText("overview-stream-42")).toBeInTheDocument();
    expect(provenance.getByText("Event time")).toBeInTheDocument();
  });

  it("keeps essential status, measurements and diagnosis limitation visible on Overview", () => {
    render(<App />);
    expect(screen.getByRole("status")).toHaveTextContent("NO DATA");
    expect(document.querySelector('[aria-label="Key motor measurements"]')).toBeInTheDocument();
    expect(screen.getByText(/below-threshold score indicates statistical deviation from the 01-Start 3V reference, not a confirmed physical fault/i)).toBeInTheDocument();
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

  it("shows an accurate destination-specific introduction on every implemented page", () => {
    render(<App />);
    const navigation = within(screen.getByRole("navigation", { name: "Application sections" }));
    const descriptions = [
      [/Overview/, "Current condition, key measurements and data provenance"],
      [/Digital Twin/, "illustrative 2D motor view"],
      [/Telemetry & Trends/, "Review recorded vibration and operating measurements"],
      [/AI Intelligence/, "Compare Isolation Forest scores with the 01-Start 3V reference"],
      [/Explainable Insights/, "backend-provided assessment evidence"],
      [/Forecasting/, "short-horizon vibration trend estimates"],
      [/Simulation Lab/, "backend-controlled synthetic scenarios"],
      [/Historical Replay/, "Replay recorded motor feature windows in chronological order"],
    ] as const;
    for (const [page, expected] of descriptions) {
      fireEvent.click(navigation.getByRole("button", { name: page }));
      expect(document.querySelector(".page-intro p")).toHaveTextContent(expected);
    }
    expect(screen.queryByText("This workspace is reserved for its dedicated implementation stage.")).not.toBeInTheDocument();
  });
});
