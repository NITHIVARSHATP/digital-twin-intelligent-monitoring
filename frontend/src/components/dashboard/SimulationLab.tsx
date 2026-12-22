import { useCallback, useEffect, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { ProducerStatusResponse, ScenarioInfoResponse } from "../../types/motorTwin";

interface Props { onStreamSelected: (streamId: string) => void; technical: boolean; }
const activeStates = ["starting", "running", "paused"];

export function SimulationLab({ onStreamSelected, technical }: Props) {
  const [scenarios, setScenarios] = useState<ScenarioInfoResponse[]>([]);
  const [selectedScenario, setSelectedScenario] = useState("");
  const [producers, setProducers] = useState<ProducerStatusResponse[]>([]);
  const [selectedProducerId, setSelectedProducerId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const selectedProducer = producers.find((producer) => producer.producer_id === selectedProducerId) ?? null;
  const anyActive = producers.some((producer) => activeStates.includes(producer.producer_status));

  const refresh = useCallback(async () => {
    try {
      const [catalog, current] = await Promise.all([defaultMotorApi.listScenarios(), defaultMotorApi.listProducers()]);
      setScenarios(catalog);
      setSelectedScenario((previous) => previous || catalog[0]?.scenario_id || "");
      setProducers(current);
      setError(null);
    } catch (err) {
      setError(err instanceof MotorApiError ? err.message : "Unable to connect to orchestration service.");
    } finally { setLoading(false); }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => { void refresh(); }, 1200);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const acceptProducer = (producer: ProducerStatusResponse) => {
    setProducers((current) => [producer, ...current.filter((item) => item.producer_id !== producer.producer_id)]);
    setSelectedProducerId(producer.producer_id);
    if (producer.stream_id) onStreamSelected(producer.stream_id);
  };

  const start = async () => {
    if (!selectedScenario || anyActive || busy) return;
    setBusy(true); setError(null);
    try {
      const suffix = `${Date.now()}-${Math.floor(Math.random() * 10000)}`;
      const producer = await defaultMotorApi.startSimulation({ scenario: selectedScenario, producer_id: `sim-ui-${suffix}`, stream_id: `synth-ui-${suffix}`, seed: 42, speed: 2 });
      acceptProducer(producer);
      await refresh();
    } catch (err) { setError(err instanceof MotorApiError ? err.message : "Unable to start simulation."); }
    finally { setBusy(false); }
  };

  const action = async (name: "pause" | "resume" | "stop" | "reset") => {
    if (!selectedProducer || busy) return;
    setBusy(true); setError(null);
    try { acceptProducer(await defaultMotorApi.producerAction(selectedProducer.producer_id, name)); await refresh(); }
    catch (err) { setError(err instanceof MotorApiError ? err.message : `Unable to ${name} producer.`); }
    finally { setBusy(false); }
  };

  const scenario = scenarios.find((item) => item.scenario_id === selectedScenario);
  const producerOptions = producers.filter((item) => item.source_type === "synthetic_controlled");
  return <section className="simulation-workspace">
    <header className="simulation-banner"><div><span className="synthetic-warning-mark">!</span><div><strong>SYNTHETIC SIMULATION DATA</strong><p>All telemetry generated in this lab is controlled software simulation. It is not a physical motor measurement.</p></div></div></header>
    <div className="simulation-heading"><div><span className="section-kicker">PHASE 10 · CONTROLLED SCENARIOS</span><h3>Simulation Lab</h3><p>Start a backend producer and follow its stream through the existing dashboard.</p></div><span className="simulation-service">{loading ? "Checking service…" : error && !scenarios.length ? "Service unavailable" : "Orchestration service"}</span></div>
    {error && <div className="simulation-error" role="alert">{error}</div>}
    <div className="simulation-layout"><section className="simulation-control-card"><span className="section-kicker">SCENARIO</span><label className="simulation-select-label">Choose a scenario<select value={selectedScenario} onChange={(event) => setSelectedScenario(event.target.value)} disabled={loading || busy || anyActive}>{scenarios.map((item) => <option value={item.scenario_id} key={item.scenario_id}>{item.name}</option>)}</select></label>{scenario ? <><p className="scenario-description">{scenario.description}</p><div className="scenario-id">{scenario.scenario_id}</div></> : <div className="trend-empty">Scenario catalog is unavailable.</div>}
      {anyActive && !selectedProducer && <p className="simulation-guard">An active producer already exists. Select it below before starting another producer.</p>}
      <div className="simulation-actions"><button className="simulation-primary" onClick={start} disabled={loading || busy || !scenario || anyActive}>{busy ? "Working…" : anyActive ? "Producer already active" : "Start simulation"}</button>{selectedProducer?.producer_status === "running" && <button onClick={() => void action("pause")} disabled={busy}>Pause</button>}{selectedProducer?.producer_status === "paused" && <button onClick={() => void action("resume")} disabled={busy}>Resume</button>}{selectedProducer && !["stopped", "completed", "error"].includes(selectedProducer.producer_status) && <button className="simulation-stop" onClick={() => void action("stop")} disabled={busy}>Stop</button>}{selectedProducer && <button onClick={() => void action("reset")} disabled={busy}>Reset</button>}</div>
      <label className="simulation-select-label producer-picker">Producer history<select value={selectedProducerId ?? ""} onChange={(event) => { setSelectedProducerId(event.target.value || null); const producer = producers.find((item) => item.producer_id === event.target.value); if (producer?.stream_id) onStreamSelected(producer.stream_id); }}><option value="">Select a simulation producer</option>{producerOptions.map((item) => <option key={item.producer_id} value={item.producer_id}>{technical ? `${item.producer_id} · ` : `${scenarios.find((scenarioItem) => scenarioItem.scenario_id === item.scenario_id)?.name ?? item.scenario_id} · `}{item.producer_status}</option>)}</select></label>
    </section>
    <section className="simulation-status-card"><div className="section-heading"><div><span className="section-kicker">PRODUCER AND STREAM</span><h3>Status</h3></div><button className="simulation-refresh" onClick={() => void refresh()} disabled={loading || busy}>Refresh</button></div>{selectedProducer ? <><div className="status-duo"><div><span>Producer status</span><strong className={`producer-state state-${selectedProducer.producer_status}`}>{selectedProducer.producer_status}</strong></div><div><span>Stream status</span><strong>{selectedProducer.stream_status ?? "unknown"}</strong></div></div><dl className="simulation-details"><div><dt>Scenario</dt><dd>{scenarios.find((item) => item.scenario_id === selectedProducer.scenario_id)?.name ?? selectedProducer.scenario_id ?? "—"}</dd></div>{technical && <><div><dt>Producer ID</dt><dd>{selectedProducer.producer_id}</dd></div><div><dt>Bound stream ID</dt><dd>{selectedProducer.stream_id ?? "Not assigned"}</dd></div></>}<div><dt>Windows submitted</dt><dd>{selectedProducer.windows_submitted}</dd></div>{technical && <><div><dt>Windows enqueued</dt><dd>{selectedProducer.windows_enqueued}</dd></div><div><dt>Seed / speed</dt><dd>{selectedProducer.seed ?? "—"} / {selectedProducer.speed}×</dd></div><div><dt>Started</dt><dd>{selectedProducer.started_at ?? "Not started"}</dd></div></>}{selectedProducer.last_error && <div><dt>Producer error</dt><dd className="simulation-error-text">{technical ? selectedProducer.last_error : "The producer reported an error. Switch to Technical View for backend details."}</dd></div>}</dl>{selectedProducer.stream_id && <button className="follow-stream-button" onClick={() => onStreamSelected(selectedProducer.stream_id!)}>Follow this stream in dashboard</button>}</> : <div className="simulation-empty">No simulation producer selected. Start one of the backend scenarios to create a synthetic stream.</div>}</section></div>
    {producerOptions.length > 0 && <section className="simulation-history"><div className="section-heading"><div><span className="section-kicker">BACKEND REGISTRY</span><h3>Simulation producers</h3></div>{technical && <span className="model-note">{producerOptions.length} available records</span>}</div><div className="producer-list">{producerOptions.map((item) => <button key={item.producer_id} className={selectedProducerId === item.producer_id ? "producer-row producer-row-selected" : "producer-row"} onClick={() => { setSelectedProducerId(item.producer_id); if (item.stream_id) onStreamSelected(item.stream_id); }}><span><strong>{scenarios.find((scenarioItem) => scenarioItem.scenario_id === item.scenario_id)?.name ?? item.scenario_id}</strong>{technical && <small>{item.producer_id} · {item.stream_id ?? "No stream ID"}</small>}</span><b className={`producer-state state-${item.producer_status}`}>{item.producer_status}</b></button>)}</div></section>}
  </section>;
}
