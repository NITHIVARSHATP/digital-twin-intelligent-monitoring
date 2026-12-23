import { useEffect, useMemo, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { AssessmentResponse, TelemetrySnapshot } from "../../types/motorTwin";

const channels: { key: keyof TelemetrySnapshot; label: string; unit: string; digits: number }[] = [
  { key: "vibration_rms", label: "Vibration RMS", unit: "raw (uncalibrated)", digits: 4 },
  { key: "vibration_peak_abs", label: "Vibration peak absolute", unit: "raw (uncalibrated)", digits: 4 },
  { key: "vibration_crest_factor", label: "Vibration crest factor", unit: "ratio", digits: 3 },
  { key: "vibration_dominant_frequency_hz", label: "Dominant frequency", unit: "Hz", digits: 1 },
  { key: "vibration_band_power_0_4000_hz", label: "Band power 0–4 kHz", unit: "raw² (uncalibrated)", digits: 4 },
  { key: "vibration_band_power_4000_8000_hz", label: "Band power 4–8 kHz", unit: "raw² (uncalibrated)", digits: 4 },
  { key: "vibration_band_power_8000_16000_hz", label: "Band power 8–16 kHz", unit: "raw² (uncalibrated)", digits: 4 },
  { key: "vibration_band_power_16000_25600_hz", label: "Band power 16–25.6 kHz", unit: "raw² (uncalibrated)", digits: 4 },
  { key: "speed_rpm", label: "Shaft speed", unit: "rpm", digits: 1 },
  { key: "Current", label: "Motor current", unit: "A", digits: 3 },
  { key: "Voltage", label: "Supply voltage", unit: "V", digits: 3 },
  { key: "temp_mot", label: "Motor temperature", unit: "°C", digits: 2 },
  { key: "temp_amb", label: "Ambient temperature", unit: "°C", digits: 2 },
];

interface Props { streamId: string | null; dataMode: string | null; technical: boolean; }

const simpleChannelKeys: (keyof TelemetrySnapshot)[] = ["vibration_rms", "vibration_peak_abs"];

export function TelemetryTrends({ streamId, dataMode, technical }: Props) {
  const [range, setRange] = useState(25);
  const [feature, setFeature] = useState<keyof TelemetrySnapshot>("vibration_rms");
  const [history, setHistory] = useState<AssessmentResponse[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    if (!streamId) { setHistory([]); setError(null); return; }
    setLoading(true); setError(null);
    defaultMotorApi.getMotorHistory(streamId, range).then((result) => {
      if (!cancelled) setHistory(result.items.filter((item) => item.telemetry));
    }).catch((err: unknown) => {
      if (!cancelled) setError(err instanceof MotorApiError ? err.message : "Unable to load stream history.");
    }).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [streamId, range]);

  useEffect(() => {
    if (!technical && !simpleChannelKeys.includes(feature)) setFeature("vibration_rms");
  }, [feature, technical]);

  const selected = channels.find((channel) => channel.key === feature)!;
  const visibleChannels = technical ? channels : channels.filter((channel) => simpleChannelKeys.includes(channel.key));
  const values = useMemo(() => history.map((item) => item.telemetry?.[feature]).filter((value): value is number => typeof value === "number" && Number.isFinite(value)), [history, feature]);
  const points = useMemo(() => {
    if (values.length < 2) return "";
    const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
    return values.map((value, index) => `${76 + index * 500 / (values.length - 1)},${156 - (value - min) * 130 / span}`).join(" ");
  }, [values]);
  const latest = history[history.length - 1]?.telemetry;
  const valueMin = values.length ? Math.min(...values) : null;
  const valueMax = values.length ? Math.max(...values) : null;
  const valueLatest = values.length ? values[values.length - 1] : null;
  const source = dataMode === "synthetic_controlled" ? "Synthetic stream · not physical measurements" : dataMode === "historical_fair" ? "Historical motor dataset" : dataMode ? dataMode : "Stream provenance unavailable";
  const timeLabel = (timestamp?: string | null) => timestamp ? timestamp.replace("T", " ").replace(/Z$/, " UTC") : "Time unavailable";

  return <section className="trend-workspace">
    <div className="trend-heading"><div><span className="section-kicker">SAME-STREAM HISTORY · {source.toUpperCase()}</span><h3>Telemetry &amp; Trends</h3><p>Recorded 100 ms feature windows from the selected stream; this page does not generate observations.</p></div>{technical && <label className="range-control">HISTORY WINDOW<select value={range} onChange={(event) => setRange(Number(event.target.value))}>{[25, 50, 100, 250].map((count) => <option key={count} value={count}>{count} windows</option>)}</select></label>}</div>
    {!streamId ? <div className="trend-empty">Select a stream to inspect its recorded telemetry history.</div> : loading ? <div className="trend-empty">Loading recorded windows…</div> : error ? <div className="trend-empty trend-error">History unavailable: {error}</div> : !history.length ? <div className="trend-empty">No telemetry history is available for this stream yet.</div> : <>
      <div className="trend-chart-card"><div className="trend-chart-head"><div><span className="section-kicker">RECORDED WINDOW HISTORY</span><h4>{selected.label}</h4><small>{selected.unit} · stored values · {history.length} of {range} requested windows</small></div><label>CHANNEL<select aria-label="Telemetry channel" value={feature} onChange={(event) => setFeature(event.target.value as keyof TelemetrySnapshot)}>{visibleChannels.map((channel) => <option key={channel.key} value={channel.key}>{channel.label}</option>)}</select></label></div>
        {values.length >= 2 ? <><div className="trend-value-summary" aria-label="Selected channel summary"><div><span>Lowest shown</span><strong>{valueMin?.toFixed(selected.digits)} <small>{selected.unit}</small></strong></div><div><span>Latest shown</span><strong>{valueLatest?.toFixed(selected.digits)} <small>{selected.unit}</small></strong></div><div><span>Highest shown</span><strong>{valueMax?.toFixed(selected.digits)} <small>{selected.unit}</small></strong></div></div><div className="trend-chart-wrap"><svg className="trend-chart" viewBox="0 0 600 190" role="img" aria-label={`${selected.label} from ${valueMin?.toFixed(selected.digits)} to ${valueMax?.toFixed(selected.digits)} ${selected.unit}, across ${values.length} recorded windows`}><line x1="70" y1="26" x2="580" y2="26"/><line x1="70" y1="91" x2="580" y2="91"/><line x1="70" y1="156" x2="580" y2="156"/><text x="8" y="30">{valueMax?.toFixed(selected.digits)}</text><text x="8" y="95">{((valueMin! + valueMax!) / 2).toFixed(selected.digits)}</text><text x="8" y="160">{valueMin?.toFixed(selected.digits)}</text><polyline points={points}/></svg><div className="trend-chart-legend"><span><i aria-hidden="true"/> Recorded {selected.label}</span><span>One point per returned assessment window</span></div><div className="trend-axis"><span>{timeLabel(history[0]?.event_timestamp)}</span><span>{values.length} windows · oldest to newest</span><span>{timeLabel(history[history.length - 1]?.event_timestamp)}</span></div></div></> : <div className="trend-empty">At least two recorded values are required to draw a trend.</div>}
      </div>
      <div className="trend-table-card"><div className="section-heading"><div><span className="section-kicker">LATEST RECORDED WINDOW</span><h3>{technical ? "All telemetry channels" : "Key readings"}</h3></div>{technical && <span className="model-note">{history.length} / {range} windows returned</span>}</div><div className="trend-metric-grid">{visibleChannels.map((channel) => { const value = latest?.[channel.key]; return <article className="trend-metric" key={channel.key}><span>{channel.label}</span><strong>{typeof value === "number" ? value.toFixed(channel.digits) : "—"}</strong><small>{channel.unit}</small></article>; })}</div>{!technical && <p className="trend-simple-note">Vibration readings use the stored uncalibrated dataset scale.</p>}</div>
      <aside className="trend-reference-note"><strong>How to read a deviation</strong><p>A below-threshold Isolation Forest score means the vibration differs statistically from the active <b>01-Start 3V</b> reference. Normal 5V operation can also differ from that 3V baseline. This is not a confirmed motor fault; operating-regime changes are shown separately from vibration evidence.</p></aside>
    </>}
  </section>;
}
