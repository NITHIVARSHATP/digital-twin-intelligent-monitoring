import { useEffect, useState } from "react";
import { MotorDigitalTwin } from "./components/digital-twin";
import { useMotorStream } from "./hooks/useMotorStream";
import { defaultMotorApi } from "./services/motorApi";
import type { AssessmentResponse } from "./types/motorTwin";
import { TelemetryTrends } from "./components/dashboard/TelemetryTrends";
import { AIIntelligence } from "./components/dashboard/AIIntelligence";
import { ForecastingDashboard } from "./components/dashboard/ForecastingDashboard";
import { ExplainableInsights } from "./components/dashboard/ExplainableInsights";
import { SimulationLab } from "./components/dashboard/SimulationLab";
import { HistoricalReplay } from "./components/dashboard/HistoricalReplay";

const sections = [
  ["overview", "Overview", "◫"], ["digital-twin", "Digital Twin", "◇"],
  ["telemetry", "Telemetry & Trends", "⌁"], ["intelligence", "AI Intelligence", "✳"],
  ["insights", "Explainable Insights", "↗"], ["forecasting", "Forecasting", "⌁"], ["simulation", "Simulation Lab", "◎"],
  ["replay", "Historical Replay", "◷"],
] as const;
type ViewMode = "simple" | "technical";
function fmt(value: number | undefined, digits = 2) { return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits); }

function ConditionSummary({ assessment, mode }: { assessment: AssessmentResponse | null; mode: ViewMode }) {
  if (!assessment) return <div className="condition-empty"><span className="empty-mark">∿</span><div><strong>Waiting for a telemetry window</strong><p>Select a stream with incoming data to see its operating condition.</p></div></div>;
  const persistent = assessment.persistence.alert_active;
  const title = persistent ? "Persistent deviation observed" : assessment.is_anomalous ? "Transient deviation observed" : "Within reference baseline";
  return <div className="condition-summary"><div className="condition-heading"><span className={`condition-dot ${persistent ? "amber" : assessment.is_anomalous ? "blue" : "green"}`} /><div><strong>{mode === "simple" ? title : assessment.provisional_category.replace(/_/g, " ")}</strong><p>{assessment.plain_english_summary}</p></div></div>{mode === "technical" && <div className="technical-readout"><span>Normality score <b>{fmt(assessment.normality_score, 4)}</b></span><span>Threshold <b>{fmt(assessment.threshold, 4)}</b></span><span>Margin <b>{fmt(assessment.score_margin, 4)}</b></span></div>}<div className="recommendation"><span className="eyebrow">SUGGESTED ACTION</span><p>{assessment.recommendations[0] ?? "Continue routine monitoring."}</p></div></div>;
}
function Metric({ label, value, unit, note }: { label: string; value: string; unit: string; note: string }) { return <article className="metric-card"><span className="metric-label">{label}</span><div className="metric-value">{value}<small>{unit}</small></div><span className="metric-note">{note}</span></article>; }

export function App() {
  const [selectedStreamId, setSelectedStreamId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("simple");
  const [activeSection, setActiveSection] = useState("overview");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const { lifecycleState, streams, selectedStream, assessment, errorMessage, lastUpdatedAtMs, visualAnimationPaused, setVisualAnimationPaused } = useMotorStream(selectedStreamId, defaultMotorApi, 1000, 3000);
  useEffect(() => { if (!selectedStreamId && streams.length) setSelectedStreamId((streams.find((s) => s.status === "active") ?? streams[0]).stream_id); }, [selectedStreamId, streams]);
  const connected = !["BACKEND_UNAVAILABLE", "ASSESSMENT_ERROR", "INVALID_DATA"].includes(lifecycleState);
  const telemetry = assessment?.telemetry;
  const title = sections.find(([id]) => id === activeSection)?.[1] ?? "Overview";
  const freshness = lastUpdatedAtMs ? `${Math.max(0, Math.round((Date.now() - lastUpdatedAtMs) / 1000))}s ago` : "Awaiting data";
  const isOverview = activeSection === "overview";
  const isDigitalTwin = activeSection === "digital-twin";
  return <div className="platform-shell">
    {mobileNavOpen && <button className="nav-scrim" aria-label="Close navigation" onClick={() => setMobileNavOpen(false)} />}
    <aside className={`sidebar ${mobileNavOpen ? "sidebar-open" : ""}`}><div className="brand"><div className="brand-mark">F</div><div><strong>F.A.I.R.</strong><span>CONDITION MONITOR</span></div><button className="mobile-close" onClick={() => setMobileNavOpen(false)} aria-label="Close menu">×</button></div><div className="nav-caption">WORKSPACE</div><nav aria-label="Application sections">{sections.map(([id, label, icon], i) => <button key={id} className={`nav-item ${activeSection === id ? "nav-active" : ""}`} onClick={() => { setActiveSection(id); setMobileNavOpen(false); }}><span className="nav-icon">{icon}</span><span>{label}</span>{i === 0 && <i className="nav-live" />}</button>)}</nav><div className="sidebar-foot"><span className="foot-indicator" /><div><strong>SOFTWARE PROTOTYPE</strong><small>No live motor connection</small></div></div></aside>
    <div className="platform-main"><header className="global-header"><div className="header-title"><button className="menu-toggle" onClick={() => setMobileNavOpen(true)} aria-label="Open navigation">☰</button><div><span className="breadcrumb">MONITORING / <b>{title.toUpperCase()}</b></span><h1>{title === "Overview" ? "Machine overview" : title}</h1></div></div><div className="header-controls"><div className={`connection ${connected ? "connected" : "disconnected"}`}><i />{connected ? "Backend connected" : "Backend unavailable"}</div><label className="stream-control"><span>STREAM</span><select aria-label="Select stream" value={selectedStreamId ?? ""} onChange={(e) => setSelectedStreamId(e.target.value || null)}><option value="">No stream selected</option>{streams.map((s) => <option key={s.stream_id} value={s.stream_id}>{s.stream_id} · {s.data_mode} · {s.status}</option>)}</select></label><div className="mode-toggle" aria-label="View mode"><button className={viewMode === "simple" ? "mode-selected" : ""} onClick={() => setViewMode("simple")}>Simple</button><button className={viewMode === "technical" ? "mode-selected" : ""} onClick={() => setViewMode("technical")}>Technical</button></div></div></header>
      <main className="dashboard-content"><div className="page-intro"><div><div className="eyebrow">BRUSHED DC MOTOR <span>·</span> F.A.I.R. DATASET</div><h2>{isOverview ? "Condition at a glance" : isDigitalTwin ? "Motor digital twin" : title}</h2><p>{isOverview ? "Live assessment of the selected stream, with its data source clearly identified." : isDigitalTwin ? "A software representation driven by the selected stream assessment." : "This workspace is reserved for its dedicated implementation stage."}</p></div><div className="freshness"><span className="fresh-icon">◷</span><div><span>LAST TELEMETRY</span><strong>{freshness}</strong></div></div></div>
      {!isOverview && !isDigitalTwin && activeSection !== "telemetry" && activeSection !== "intelligence" && activeSection !== "forecasting" && activeSection !== "insights" && activeSection !== "simulation" && activeSection !== "replay" && <section className="placeholder-card"><span className="section-kicker">COMING IN A FOLLOWING STAGE</span><h3>{title}</h3><p>This section is not implemented yet. No charts or telemetry are shown until they are connected to verified project data.</p></section>}
      {activeSection === "telemetry" && <TelemetryTrends streamId={selectedStream?.stream_id ?? null} dataMode={assessment?.data_mode ?? selectedStream?.data_mode ?? null} technical={viewMode === "technical"} />}
      {activeSection === "intelligence" && <AIIntelligence streamId={selectedStream?.stream_id ?? null} assessment={assessment} technical={viewMode === "technical"} />}
      {activeSection === "forecasting" && <ForecastingDashboard streamId={selectedStream?.stream_id ?? null} technical={viewMode === "technical"} />}
      {activeSection === "insights" && <ExplainableInsights streamId={selectedStream?.stream_id ?? null} assessment={assessment} technical={viewMode === "technical"} />}
      {activeSection === "simulation" && <SimulationLab onStreamSelected={setSelectedStreamId} technical={viewMode === "technical"} />}
      {activeSection === "replay" && <HistoricalReplay onStreamSelected={setSelectedStreamId} technical={viewMode === "technical"} />}
      {isOverview && <>
      <section className="overview-grid"><div className="overview-main"><div className="section-heading"><div><span className="section-kicker">CURRENT OPERATING STATE</span><h3>Condition assessment</h3></div><span className={`state-chip ${assessment?.persistence.alert_active ? "state-watch" : assessment?.is_anomalous ? "state-observe" : "state-normal"}`}>{assessment?.persistence.alert_active ? "PERSISTENT" : assessment?.is_anomalous ? "TRANSIENT" : assessment ? "MONITORING" : "NO DATA"}</span></div><ConditionSummary assessment={assessment} mode={viewMode} /><div className="metric-grid"><Metric label="Vibration RMS" value={fmt(telemetry?.vibration_rms, 3)} unit="a.u." note="Uncalibrated dataset units" /><Metric label="Motor speed" value={fmt(telemetry?.speed_rpm, 0)} unit="rpm" note="Operating context" /><Metric label="Voltage" value={fmt(telemetry?.Voltage)} unit="V" note={assessment?.operating_regime.regime.replace(/_/g, " ") ?? "Operating regime pending"} /><Metric label="Motor temperature" value={fmt(telemetry?.temp_mot)} unit="°C" note="Dataset sensor channel" /></div></div>
      <aside className="context-card"><div className="context-top"><div><span className="section-kicker">STREAM CONTEXT</span><h3>Data provenance</h3></div><span className={`source-mark ${assessment?.data_mode === "synthetic_controlled" ? "source-synthetic" : ""}`}>●</span></div><div className="source-label">{assessment?.data_mode === "historical_fair" ? "HISTORICAL F.A.I.R. RECORDING" : assessment?.data_mode === "synthetic_controlled" ? "CONTROLLED SYNTHETIC SIMULATION" : assessment?.data_mode?.toUpperCase() ?? "NO DATA SOURCE"}</div><dl className="context-list"><div><dt>Stream</dt><dd>{selectedStream?.stream_id ?? "—"}</dd></div><div><dt>Operating regime</dt><dd>{assessment?.operating_regime.regime.replace(/_/g, " ") ?? "—"}</dd></div><div><dt>Windows received</dt><dd>{selectedStream?.windows_processed ?? 0}</dd></div><div><dt>Last event time</dt><dd>{assessment?.event_timestamp ?? "—"}</dd></div></dl><div className="provenance-note">{assessment?.data_mode === "synthetic_controlled" ? "Synthetic data for software evaluation. Not a physical measurement." : assessment?.data_mode === "historical_fair" ? `F.A.I.R. dataset · ${assessment.phase ?? "phase not reported"}${assessment.recording ? ` · ${assessment.recording}` : ""}` : "Source and timestamp appear when telemetry arrives."}</div></aside></section>
      <section className="quick-links" aria-label="Quick navigation">{sections.filter(([id]) => id !== "overview" && id !== "digital-twin").map(([id, label]) => <button key={id} onClick={() => setActiveSection(id)}><span>{label}</span><b>→</b></button>)}</section>
      </>}
      {(isOverview || isDigitalTwin) && <section className={`twin-section ${isDigitalTwin ? "twin-full" : ""}`}><div className="section-heading twin-section-heading"><div><span className="section-kicker">VISUAL ASSET MODEL</span><h3>Motor digital twin</h3></div><span className="model-note">2D schematic · software representation</span></div><MotorDigitalTwin lifecycleState={lifecycleState} selectedStream={selectedStream} assessment={assessment} errorMessage={errorMessage} technical={viewMode === "technical"} visualAnimationPaused={visualAnimationPaused} onToggleVisualAnimation={() => setVisualAnimationPaused(!visualAnimationPaused)} /></section>}<footer className="dashboard-footer"><span>F.A.I.R. DIGITAL TWIN <b>·</b> PROTOTYPE</span><span>Condition deviation is not a verified physical fault diagnosis.</span></footer></main></div>
  </div>;
}
export default App;
