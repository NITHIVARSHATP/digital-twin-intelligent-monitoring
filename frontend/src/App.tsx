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
  ["overview", "Digital Twin", "◇"],
  ["intelligence", "AI Intelligence", "✳"], ["insights", "Explainable Insights", "↗"],
  ["simulation", "Simulation Lab", "◎"], ["replay", "Historical Replay", "◷"],
] as const;
const allSections = [
  ...sections.slice(0, 2), ["telemetry", "Telemetry & Trends", "⌁"], ...sections.slice(2, 4),
  ["forecasting", "Forecasting", "⌁"], ...sections.slice(4),
] as const;

const pageDescriptions: Record<string, string> = {
  overview: "Current condition, key measurements and data provenance for the selected stream.",
  "digital-twin": "An illustrative 2D motor view linked to the selected stream’s telemetry and condition assessment.",
  telemetry: "Review recorded vibration and operating measurements over the selected stream’s recent history.",
  intelligence: "Compare Isolation Forest scores with the 01-Start 3V reference and review persistence and operating context.",
  insights: "Read backend-provided assessment evidence, operating context, alert changes and recommendations.",
  forecasting: "Explore short-horizon vibration trend estimates and their uncertainty for the selected stream.",
  simulation: "Run backend-controlled synthetic scenarios to inspect how generated telemetry flows through the dashboard.",
  replay: "Replay recorded motor feature windows in chronological order and follow their assessments across the dashboard.",
};
type ViewMode = "simple" | "technical";
function fmt(value: number | undefined, digits = 2) { return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits); }

function ConditionSummary({ assessment, mode }: { assessment: AssessmentResponse | null; mode: ViewMode }) {
  if (!assessment) return <div className="condition-empty"><span className="empty-mark">∿</span><div><strong>Waiting for a telemetry window</strong><p>Select a stream with incoming data to see its operating condition.</p></div></div>;
  const persistent = assessment.persistence.alert_active;
  const cleared = assessment.persistence.persistence_state === "PERSISTENT_ALERT_CLEARED";
  const anomalous = assessment.is_anomalous;
  const title = persistent ? "PERSISTENT ANOMALY ALERT" : anomalous ? "INSTANTANEOUS DEVIATION" : cleared ? "ALERT CLEARED · NORMAL OBSERVATIONS" : "NORMAL OPERATION";
  const description = persistent
    ? "Repeated anomalous observations have satisfied the backend persistence rule."
    : anomalous
      ? "This observation differs from the selected reference, but a persistent alert is not active."
      : "Motor observations remain within the expected reference behaviour.";
  return <div className={`condition-summary ${persistent ? "condition-persistent" : anomalous ? "condition-instantaneous" : "condition-normal"}`}>
    <div className="condition-hero" role="status" aria-live="polite">
      <span className="condition-hero-icon" aria-hidden="true">{persistent ? "!" : anomalous ? "△" : "✓"}</span>
      <div><span className="condition-hero-kicker">{persistent ? "ACTION REQUIRED" : anomalous ? "OBSERVATION" : cleared ? "RECOVERY DETECTED" : "CURRENT CONDITION"}</span>
        <h4>{title}</h4><p>{description}</p></div>
    </div>
    {persistent && <ul className="condition-alert-points"><li>Repeated vibration observations differed from the reference behaviour.</li><li>The backend persistence condition was satisfied.</li><li>The alert remains active until the required normal observations are detected.</li></ul>}
    {mode === "technical" && <div className="technical-readout"><span>Normality score <b>{fmt(assessment.normality_score, 4)}</b></span><span>Threshold <b>{fmt(assessment.threshold, 4)}</b></span><span>Margin <b>{fmt(assessment.score_margin, 4)}</b></span><span>Persistence <b>{assessment.persistence.persistence_state}</b></span></div>}
    <div className="recommendation"><span className="eyebrow">SUGGESTED ACTION</span><p>{assessment.recommendations[0] ?? "Continue routine monitoring."}</p></div>
  </div>;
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
  const dataMode = assessment?.data_mode ?? selectedStream?.data_mode ?? null;
  const title = allSections.find(([id]) => id === activeSection)?.[1] ?? "Overview";
  const freshness = lastUpdatedAtMs ? `${Math.max(0, Math.round((Date.now() - lastUpdatedAtMs) / 1000))}s ago` : "Awaiting data";
  const isOverview = activeSection === "overview";
  const isDigitalTwin = isOverview;
  return <div className="platform-shell">
    {mobileNavOpen && <button className="nav-scrim" aria-label="Close navigation" onClick={() => setMobileNavOpen(false)} />}
    <aside className={`sidebar ${mobileNavOpen ? "sidebar-open" : ""}`}><div className="brand"><div className="brand-mark" aria-hidden="true"><svg viewBox="0 0 40 40" role="img" aria-label="RotorIQ rotor mark"><circle cx="20" cy="20" r="15" fill="none" stroke="currentColor" strokeWidth="1.6"/><path d="M20 6v9M34 20h-9M20 34v-9M6 20h9" stroke="currentColor" strokeWidth="3" strokeLinecap="round"/><circle cx="20" cy="20" r="4.2" fill="var(--color-electric-lilac)"/><circle cx="20" cy="20" r="1.5" fill="var(--color-midnight-plum)"/></svg></div><div className="brand-copy"><strong>RotorIQ</strong><span>INTELLIGENT MOTOR MONITORING</span><small>See beyond the rotation.</small></div><button className="mobile-close" onClick={() => setMobileNavOpen(false)} aria-label="Close menu">×</button></div><div className="nav-caption">WORKSPACE</div><nav aria-label="Application sections">{sections.map(([id, label, icon], i) => <button key={id} className={`nav-item ${activeSection === id ? "nav-active" : ""}`} onClick={() => { setActiveSection(id); setMobileNavOpen(false); }}><span className="nav-icon">{icon}</span><span>{label}</span>{i === 0 && <i className="nav-live" />}</button>)}</nav><div className="sidebar-foot"><span className="foot-indicator" /><div><strong>ROTORIQ PROTOTYPE</strong><small>No live motor connection</small></div></div></aside>
    <div className="platform-main"><header className="global-header"><div className="header-title"><button className="menu-toggle" onClick={() => setMobileNavOpen(true)} aria-label="Open navigation">☰</button><div><span className="breadcrumb">MONITORING / <b>{title.toUpperCase()}</b></span><h1>{title === "Overview" ? "Machine overview" : title}</h1></div></div><div className="header-controls"><div className={`connection ${connected ? "connected" : "disconnected"}`}><i />{connected ? "Backend connected" : "Backend unavailable"}</div><label className="stream-control"><span>STREAM</span><select aria-label="Select stream" value={selectedStreamId ?? ""} onChange={(e) => setSelectedStreamId(e.target.value || null)}><option value="">No stream selected</option>{streams.map((s) => <option key={s.stream_id} value={s.stream_id}>{s.stream_id} · {s.data_mode} · {s.status}</option>)}</select></label><div className="mode-toggle" aria-label="View mode"><button className={viewMode === "simple" ? "mode-selected" : ""} onClick={() => setViewMode("simple")}>Simple</button><button className={viewMode === "technical" ? "mode-selected" : ""} onClick={() => setViewMode("technical")}>Technical</button></div></div></header>
      <main className={`dashboard-content ${isOverview ? "overview-page digital-twin-page" : ""}`}><div className="page-intro"><div><div className="eyebrow">BRUSHED DC MOTOR <span>·</span> CONDITION MONITORING</div><h2>{isOverview ? "Digital Twin" : title}</h2><p>{pageDescriptions[activeSection as (typeof allSections)[number][0]]}</p></div><div className="freshness"><span className="fresh-icon">◷</span><div><span>LAST TELEMETRY</span><strong>{freshness}</strong></div></div></div>
      {!isOverview && !isDigitalTwin && activeSection !== "telemetry" && activeSection !== "intelligence" && activeSection !== "forecasting" && activeSection !== "insights" && activeSection !== "simulation" && activeSection !== "replay" && <section className="placeholder-card"><span className="section-kicker">COMING IN A FOLLOWING STAGE</span><h3>{title}</h3><p>This section is not implemented yet. No charts or telemetry are shown until they are connected to verified project data.</p></section>}
      {activeSection === "telemetry" && <TelemetryTrends streamId={selectedStream?.stream_id ?? null} dataMode={assessment?.data_mode ?? selectedStream?.data_mode ?? null} technical={viewMode === "technical"} />}
      {activeSection === "intelligence" && <AIIntelligence streamId={selectedStream?.stream_id ?? null} assessment={assessment} technical={viewMode === "technical"} />}
      {activeSection === "forecasting" && <ForecastingDashboard streamId={selectedStream?.stream_id ?? null} technical={viewMode === "technical"} />}
      {activeSection === "insights" && <ExplainableInsights streamId={selectedStream?.stream_id ?? null} assessment={assessment} technical={viewMode === "technical"} />}
      {activeSection === "simulation" && <SimulationLab onStreamSelected={setSelectedStreamId} technical={viewMode === "technical"} />}
      {activeSection === "replay" && <HistoricalReplay onStreamSelected={setSelectedStreamId} technical={viewMode === "technical"} />}
      {isOverview && <>
      <section className="overview-grid"><div className="overview-main"><div className="section-heading"><div><span className="section-kicker">CURRENT OPERATING STATE</span><h3>Condition assessment</h3></div><span className={`state-chip ${assessment?.persistence.alert_active ? "state-watch" : assessment?.is_anomalous ? "state-observe" : assessment ? "state-normal" : "state-empty"}`} role="status">{assessment?.persistence.alert_active ? "PERSISTENT ALERT" : assessment?.is_anomalous ? "BELOW 3V REFERENCE" : assessment ? "WITHIN REFERENCE" : "NO DATA"}</span></div><ConditionSummary assessment={assessment} mode={viewMode} /><div className="metric-grid" aria-label="Key motor measurements"><Metric label="Vibration RMS" value={fmt(telemetry?.vibration_rms, 3)} unit="a.u." note="Uncalibrated dataset units" /><Metric label="Motor speed" value={fmt(telemetry?.speed_rpm, 0)} unit="rpm" note="Operating context" /><Metric label="Voltage" value={fmt(telemetry?.Voltage)} unit="V" note={assessment?.operating_regime.regime.replace(/_/g, " ") ?? "Operating regime pending"} /><Metric label="Motor temperature" value={fmt(telemetry?.temp_mot)} unit="°C" note="Dataset sensor channel" /></div><p className="overview-limitation">A below-threshold score indicates statistical deviation from the 01-Start 3V reference, not a confirmed physical fault. A normal 5V regime can also differ from this 3V reference.</p></div>
      <aside className="context-card overview-provenance"><div className="context-top"><div><span className="section-kicker">STREAM CONTEXT</span><h3>Data provenance</h3></div><span className={`source-mark ${dataMode === "synthetic_controlled" ? "source-synthetic" : ""}`} aria-hidden="true">●</span></div><div className="source-label">{dataMode === "historical_fair" ? "HISTORICAL MOTOR DATA" : dataMode === "synthetic_controlled" ? "CONTROLLED SYNTHETIC SIMULATION" : dataMode?.toUpperCase() ?? "NO DATA SOURCE"}</div><dl className="context-list"><div><dt>Operating regime</dt><dd>{assessment?.operating_regime.regime.replace(/_/g, " ") ?? "Awaiting assessment"}</dd></div><div><dt>Windows received</dt><dd>{selectedStream?.windows_processed ?? 0}</dd></div>{viewMode === "technical" && <><div><dt>Stream ID</dt><dd>{selectedStream?.stream_id ?? "—"}</dd></div><div><dt>Event time</dt><dd>{assessment?.event_timestamp ?? "—"}</dd></div></>}</dl><div className="provenance-note">{dataMode === "synthetic_controlled" ? "Synthetic data for software evaluation. Not a physical measurement." : dataMode === "historical_fair" ? `Recorded motor dataset${assessment?.phase ? ` · ${assessment.phase}` : ""}${viewMode === "technical" && assessment?.recording ? ` · ${assessment.recording}` : ""}` : "Source and timestamp appear when telemetry arrives."}</div><div className="possible-causes"><h4>Possible causes to investigate</h4><p>General operator checks only; these are not model diagnoses.</p><ul><li>Imbalance or unusual vibration</li><li>Misalignment or rubbing</li><li>Loose mounting or a changed load</li><li>Sensor mounting, cable or acquisition issues</li></ul></div></aside></section>
      </>}
      {(isOverview || isDigitalTwin) && <section className={`twin-section ${isDigitalTwin ? "twin-full" : "overview-twin-preview"}`}><div className="section-heading twin-section-heading"><div><span className="section-kicker">{isOverview ? "DIGITAL TWIN PREVIEW" : "VISUAL ASSET MODEL"}</span><h3>{isOverview ? "Motor at a glance" : "Brushed DC motor visualization"}</h3></div><span className="model-note">Illustrative 2D schematic · not calibrated geometry</span></div><MotorDigitalTwin lifecycleState={lifecycleState} selectedStream={selectedStream} assessment={assessment} errorMessage={errorMessage} technical={viewMode === "technical"} visualAnimationPaused={visualAnimationPaused} onToggleVisualAnimation={() => setVisualAnimationPaused(!visualAnimationPaused)} /></section>}{isOverview && <section className="overview-navigation"><div><span className="section-kicker">WORKSPACE</span><h3>Continue monitoring</h3></div><section className="quick-links" aria-label="Quick navigation">{allSections.filter(([id]) => id !== "overview").map(([id, label]) => <button key={id} onClick={() => setActiveSection(id)}><span>{label}</span><b>→</b></button>)}</section></section>}<footer className="dashboard-footer"><span>RotorIQ <b>·</b> Intelligent Motor Monitoring</span><span>Condition deviation is not a verified physical fault diagnosis.</span></footer></main></div>
  </div>;
}
export default App;
