import { useCallback, useEffect, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { ProducerStatusResponse, ScenarioInfoResponse } from "../../types/motorTwin";

interface Props { onStreamSelected: (streamId: string) => void; onFollowStream: (streamId: string) => void; technical: boolean; }
const activeStates = ["starting", "running", "paused"];

const scenarioGuides: Record<string, { label: string; happens: string; watch: string }> = {
  synthetic_3v_nominal: { label: "Normal running · 3 V", happens: "Readings vary slightly around the usual 3 V operating condition.", watch: "Look for steady readings and the current condition on Digital Twin." },
  synthetic_5v_nominal: { label: "Normal running · 5 V", happens: "The motor readings represent steady operation at a higher supply voltage.", watch: "The model uses a 3 V reference, so it may flag differences at 5 V even during normal operation." },
  synthetic_3v_vibration_ramp: { label: "Vibration gradually increases", happens: "The simulated vibration grows over time while the supply stays near 3 V.", watch: "Watch the vibration readings rise and see whether a persistent alert appears." },
  synthetic_3v_transient_impulse: { label: "A brief vibration spike", happens: "A short increase in vibration is followed by readings near the 3 V baseline.", watch: "A brief deviation may be flagged without triggering a persistent alert." },
  synthetic_3v_to_5v_step: { label: "Voltage changes from 3 V to 5 V", happens: "The simulated supply moves from 3 V to 5 V, changing the operating condition.", watch: "Watch voltage and speed change. A difference from the 3 V reference does not confirm a fault." },
  synthetic_low_power_dropout: { label: "Power drops very low", happens: "The simulated voltage and current drop, with speed and vibration falling toward zero.", watch: "Check the operating readings to see how the dashboard responds to low power." },
};

export function SimulationLab({ onStreamSelected, onFollowStream, technical }: Props) {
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
      setSelectedProducerId((previous) => previous || current.find((item) => item.source_type === "synthetic_controlled" && activeStates.includes(item.producer_status))?.producer_id || null);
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
    <div className="simulation-heading"><div><span className="section-kicker">PHASE 10 · CONTROLLED SCENARIOS</span><h3>Simulation Lab</h3><p>Run a software-generated motor scenario and follow its readings through the dashboard. These are synthetic examples, not measurements from a physical motor.</p></div><span className="simulation-service">{loading ? "Checking service…" : error && !scenarios.length ? "Service unavailable" : "Orchestration service"}</span></div>
    {error && <div className="simulation-error" role="alert">{error}</div>}
    <section className="simulation-control-card"><span className="section-kicker">SCENARIO</span><label className="simulation-select-label">Choose what to simulate<select value={selectedScenario} onChange={(event) => setSelectedScenario(event.target.value)} disabled={loading || busy || anyActive}>{scenarios.map((item) => <option value={item.scenario_id} key={item.scenario_id}>{scenarioGuides[item.scenario_id]?.label ?? item.name}</option>)}</select></label>{scenario ? technical && <div className="scenario-id">{scenario.scenario_id} · {scenario.name}</div> : <div className="trend-empty">Scenario catalog is unavailable.</div>}
      {anyActive && !selectedProducer && <p className="simulation-guard">An active producer already exists. Select it below before starting another producer.</p>}
      <div className="simulation-actions"><button className="simulation-primary" onClick={start} disabled={loading || busy || !scenario || anyActive}>{busy ? "Working…" : anyActive ? "Producer already active" : "Start simulation"}</button>{selectedProducer?.producer_status === "running" && <button onClick={() => void action("pause")} disabled={busy}>Pause</button>}{selectedProducer?.producer_status === "paused" && <button onClick={() => void action("resume")} disabled={busy}>Resume</button>}{selectedProducer && !["stopped", "completed", "error"].includes(selectedProducer.producer_status) && <button className="simulation-stop" onClick={() => void action("stop")} disabled={busy}>Stop</button>}{selectedProducer && <button onClick={() => void action("reset")} disabled={busy}>Reset</button>}</div>
      {selectedProducer && <div className="simulation-run-context" aria-live="polite">
        <div className="simulation-run-status"><span>Simulation status</span><strong className={`producer-state state-${selectedProducer.producer_status}`}>{selectedProducer.producer_status}</strong><span>Stream: {selectedProducer.stream_status ?? "unknown"}</span></div>
        {selectedProducer.last_error && <p className="simulation-error-text" role="alert">{technical ? selectedProducer.last_error : "The simulation reported an error. Switch to Technical View for details."}</p>}
        {technical && <dl className="simulation-details"><div><dt>Producer ID</dt><dd>{selectedProducer.producer_id}</dd></div><div><dt>Stream ID</dt><dd>{selectedProducer.stream_id ?? "Not assigned"}</dd></div><div><dt>Windows submitted / enqueued</dt><dd>{selectedProducer.windows_submitted} / {selectedProducer.windows_enqueued}</dd></div><div><dt>Seed / speed</dt><dd>{selectedProducer.seed ?? "—"} / {selectedProducer.speed}×</dd></div><div><dt>Started</dt><dd>{selectedProducer.started_at ?? "Not started"}</dd></div></dl>}
        {selectedProducer.stream_id && <button className="follow-stream-button" onClick={() => onFollowStream(selectedProducer.stream_id!)}>Follow this stream in dashboard</button>}
      </div>}
    </section>
    {producerOptions.length > 0 && <section className="simulation-history"><div className="section-heading"><div><span className="section-kicker">BACKEND REGISTRY</span><h3>Simulation producers</h3></div>{technical && <span className="model-note">{producerOptions.length} available records</span>}</div><div className="producer-list">{producerOptions.map((item) => <button key={item.producer_id} className={selectedProducerId === item.producer_id ? "producer-row producer-row-selected" : "producer-row"} onClick={() => { setSelectedProducerId(item.producer_id); if (item.stream_id) onStreamSelected(item.stream_id); }}><span><strong>{scenarios.find((scenarioItem) => scenarioItem.scenario_id === item.scenario_id)?.name ?? item.scenario_id}</strong>{technical && <small>{item.producer_id} · {item.stream_id ?? "No stream ID"}</small>}</span><b className={`producer-state state-${item.producer_status}`}>{item.producer_status}</b></button>)}</div></section>}
  </section>;
}
