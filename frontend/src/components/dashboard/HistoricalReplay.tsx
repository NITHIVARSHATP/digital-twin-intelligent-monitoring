import { useCallback, useEffect, useMemo, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { ProducerStatusResponse, ReplayCatalogResponse } from "../../types/motorTwin";

interface Props { onStreamSelected: (streamId: string) => void; technical: boolean; }
const activeStates = ["starting", "running", "paused"];

export function HistoricalReplay({ onStreamSelected, technical }: Props) {
  const [catalog, setCatalog] = useState<ReplayCatalogResponse | null>(null);
  const [producers, setProducers] = useState<ProducerStatusResponse[]>([]);
  const [selectedProducerId, setSelectedProducerId] = useState<string | null>(null);
  const [speedText, setSpeedText] = useState("2");
  const [maxWindowsText, setMaxWindowsText] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const replayProducers = useMemo(() => producers.filter((item) => item.source_type === "historical_fair"), [producers]);
  const selectedProducer = replayProducers.find((item) => item.producer_id === selectedProducerId) ?? null;
  const anyActive = producers.some((item) => activeStates.includes(item.producer_status));
  const speed = Number(speedText);
  const maxWindows = maxWindowsText.trim() === "" ? undefined : Number(maxWindowsText);
  const speedValid = Number.isFinite(speed) && speed >= 0.5 && speed <= 20;
  const maxWindowsValid = maxWindows === undefined || (Number.isInteger(maxWindows) && maxWindows >= 1 && maxWindows <= 7540);

  const refresh = useCallback(async () => {
    try {
      const [nextCatalog, listed] = await Promise.all([defaultMotorApi.getReplayCatalog(), defaultMotorApi.listProducers()]);
      let nextReplay = listed.filter((item) => item.source_type === "historical_fair");
      if (selectedProducerId) {
        try {
          const current = await defaultMotorApi.getProducer(selectedProducerId);
          if (current.source_type === "historical_fair") nextReplay = [current, ...nextReplay.filter((item) => item.producer_id !== current.producer_id)];
        } catch {
          // Keep the registry result if a selected producer has already expired.
        }
      }
      setCatalog(nextCatalog);
      setProducers([...listed.filter((item) => item.source_type !== "historical_fair"), ...nextReplay]);
      setSelectedProducerId((previous) => previous && nextReplay.some((item) => item.producer_id === previous) ? previous : nextReplay[0]?.producer_id ?? null);
      setCatalogError(null);
      setError(null);
    } catch (err) {
      const message = err instanceof MotorApiError ? err.message : "Unable to connect to the replay service.";
      setCatalogError(message);
      setError(message);
    } finally { setLoading(false); }
  }, [selectedProducerId]);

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
    if (!catalog || !speedValid || !maxWindowsValid || anyActive || busy) return;
    setBusy(true); setError(null);
    try {
      acceptProducer(await defaultMotorApi.startReplay({ speed, ...(maxWindows === undefined ? {} : { max_windows: maxWindows }) }));
      await refresh();
    } catch (err) { setError(err instanceof MotorApiError ? err.message : "Unable to start historical replay."); }
    finally { setBusy(false); }
  };

  const action = async (name: "pause" | "resume" | "stop" | "reset") => {
    if (!selectedProducer || busy) return;
    setBusy(true); setError(null);
    try { acceptProducer(await defaultMotorApi.producerAction(selectedProducer.producer_id, name)); await refresh(); }
    catch (err) { setError(err instanceof MotorApiError ? err.message : `Unable to ${name} replay producer.`); }
    finally { setBusy(false); }
  };

  return <section className="replay-workspace">
    <header className="replay-provenance"><span className="replay-source-mark">◷</span><div><strong>HISTORICAL F.A.I.R. REPLAY DATA</strong><p>Recorded dataset windows replayed by the backend. This is historical data, not a synthetic simulation or live sensor feed.</p></div></header>
    <div className="replay-heading"><div><span className="section-kicker">PHASE 12 · STAGE E2</span><h3>Historical Replay</h3><p>Replay the available F.A.I.R. feature-window dataset into the shared assessment stream.</p></div><span className="simulation-service">{loading ? "Loading catalog…" : catalog ? "Replay service available" : "Replay service unavailable"}</span></div>
    {error && <div className="simulation-error" role="alert">{error}</div>}
    <div className="replay-layout">
      <section className="replay-card">
        <div className="section-heading"><div><span className="section-kicker">DATASET CATALOG</span><h3>Available historical data</h3></div><button className="simulation-refresh" onClick={() => void refresh()} disabled={loading || busy}>Refresh</button></div>
        {catalog ? <><div className="replay-dataset"><strong>{catalog.dataset_name}</strong><span>{catalog.total_recordings} recordings · {catalog.total_windows.toLocaleString()} windows</span></div><div className="replay-phase-list">{catalog.phases.map((phase) => <article className="replay-phase" key={phase.phase}><strong>{phase.phase}</strong><span>{phase.recordings} recordings</span><span>{phase.windows.toLocaleString()} windows</span></article>)}</div><p className="replay-note">{catalog.note}</p><p className="replay-note">The backend replays the dataset chronologically. Individual phase or recording selection is not available.</p></> : loading ? <div className="simulation-empty">Loading replay catalog…</div> : <div className="simulation-empty">{catalogError ?? "The replay catalog is unavailable."}</div>}
      </section>
      <section className="replay-card replay-controls-card">
        <span className="section-kicker">PLAYBACK CONFIGURATION</span><h3>Replay controls</h3>
        <label className="simulation-select-label">Playback speed<input type="number" min="0.5" max="20" step="0.5" value={speedText} onChange={(event) => setSpeedText(event.target.value)} disabled={busy || anyActive} aria-invalid={!speedValid}/><small>0.5× to 20× · default 2×</small></label>
        <label className="simulation-select-label">Maximum windows <span className="replay-optional">Optional</span><input type="number" min="1" max="7540" step="1" placeholder="Replay full dataset" value={maxWindowsText} onChange={(event) => setMaxWindowsText(event.target.value)} disabled={busy || anyActive} aria-invalid={!maxWindowsValid}/><small>Enter 1–7,540, or leave blank for the full dataset.</small></label>
        {!speedValid && <p className="replay-validation" role="alert">Enter a playback speed from 0.5× through 20×.</p>}
        {!maxWindowsValid && <p className="replay-validation" role="alert">Maximum windows must be a whole number from 1 through 7,540.</p>}
        {anyActive && !selectedProducer && <p className="simulation-guard">A producer is already active. Select an existing producer or wait until it stops before starting replay.</p>}
        <div className="simulation-actions"><button className="simulation-primary" onClick={() => void start()} disabled={loading || busy || !catalog || !speedValid || !maxWindowsValid || anyActive}>{busy ? "Working…" : anyActive ? "Producer already active" : "Start replay"}</button>{selectedProducer?.producer_status === "running" && <button onClick={() => void action("pause")} disabled={busy}>Pause</button>}{selectedProducer?.producer_status === "paused" && <button onClick={() => void action("resume")} disabled={busy}>Resume</button>}{selectedProducer && ["starting", "running", "paused"].includes(selectedProducer.producer_status) && <button className="simulation-stop" onClick={() => void action("stop")} disabled={busy}>Stop</button>}{selectedProducer && <button onClick={() => void action("reset")} disabled={busy}>Reset</button>}</div>
        <label className="simulation-select-label producer-picker">Replay history<select value={selectedProducerId ?? ""} onChange={(event) => { const id = event.target.value || null; setSelectedProducerId(id); const producer = replayProducers.find((item) => item.producer_id === id); if (producer?.stream_id) onStreamSelected(producer.stream_id); }}><option value="">No replay producer</option>{replayProducers.map((item) => <option key={item.producer_id} value={item.producer_id}>{technical ? `${item.producer_id} · ` : "Historical replay · "}{item.producer_status}</option>)}</select></label>
      </section>
    </div>
    <section className="replay-card replay-status-card"><div className="section-heading"><div><span className="section-kicker">PRODUCER AND STREAM</span><h3>Replay status</h3></div></div>
      {selectedProducer ? <><div className="status-duo"><div><span>Producer status</span><strong className={`producer-state state-${selectedProducer.producer_status}`}>{selectedProducer.producer_status}</strong></div><div><span>Stream status</span><strong>{selectedProducer.stream_status ?? "unknown"}</strong></div></div><dl className="simulation-details">{technical && <><div><dt>Producer ID</dt><dd>{selectedProducer.producer_id}</dd></div><div><dt>Stream ID</dt><dd>{selectedProducer.stream_id ?? "Not assigned"}</dd></div></>}<div><dt>Playback speed</dt><dd>{selectedProducer.speed}×</dd></div><div><dt>Windows submitted</dt><dd>{selectedProducer.windows_submitted}</dd></div>{technical && <><div><dt>Window limit</dt><dd>{selectedProducer.max_windows ?? catalog?.total_windows ?? "—"}</dd></div><div><dt>Windows enqueued</dt><dd>{selectedProducer.windows_enqueued}</dd></div><div><dt>Started</dt><dd>{selectedProducer.started_at ?? "Not started"}</dd></div><div><dt>Last updated</dt><dd>{selectedProducer.updated_at}</dd></div></>}{selectedProducer.last_error && <div><dt>Replay error</dt><dd className="simulation-error-text">{technical ? selectedProducer.last_error : "The replay reported an error. Switch to Technical View for backend details."}</dd></div>}</dl>{selectedProducer.stream_id && <button className="follow-stream-button" onClick={() => onStreamSelected(selectedProducer.stream_id!)}>Follow this stream across the dashboard</button>}{selectedProducer.producer_status === "completed" && <p className="replay-note">Replay completed. The stream remains available in the backend stream list.</p>}{selectedProducer.producer_status === "stopped" && <p className="replay-note">Replay stopped. Reset to prepare the producer for another run.</p>}</> : <div className="simulation-empty">No replay producer selected. Start a replay to create a historical F.A.I.R. stream.</div>}
    </section>
    <section className="replay-disclaimer"><span className="section-kicker">SHARED STREAM</span><p>When replay starts, its returned stream ID becomes the dashboard selection. Overview, Digital Twin, Telemetry &amp; Trends, AI Intelligence, Forecasting and Explainable Insights then read that same stream.</p></section>
  </section>;
}
