import { useEffect, useMemo, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { AssessmentResponse, ReadinessResponse } from "../../types/motorTwin";

interface Props { streamId: string | null; assessment: AssessmentResponse | null; technical: boolean; }

export function AIIntelligence({ streamId, assessment, technical }: Props) {
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [scores, setScores] = useState<AssessmentResponse[]>([]);
  const [historyMessage, setHistoryMessage] = useState<string | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(false);
  useEffect(() => { let cancelled = false; defaultMotorApi.getReady().then((result) => { if (!cancelled) setReadiness(result); }).catch(() => { if (!cancelled) setReadiness(null); }); return () => { cancelled = true; }; }, []);
  useEffect(() => {
    let cancelled = false;
    if (!streamId) { setScores([]); setHistoryMessage("Select a stream to view its recorded assessment scores."); return; }
    setLoadingHistory(true); setHistoryMessage(null);
    defaultMotorApi.getMotorHistory(streamId, 250).then((result) => {
      if (cancelled) return;
      const items = result.items.filter((item) => Number.isFinite(item.normality_score) && Number.isFinite(item.threshold));
      setScores(items);
      if (!items.length) setHistoryMessage("No historical assessment scores are available for this stream.");
    }).catch((error: unknown) => { if (!cancelled) { setScores([]); setHistoryMessage(error instanceof MotorApiError ? error.message : "Score history is unavailable."); } }).finally(() => { if (!cancelled) setLoadingHistory(false); });
    return () => { cancelled = true; };
  }, [streamId]);

  const chart = useMemo(() => {
    if (scores.length < 2) return null;
    const values = scores.flatMap((item) => [item.normality_score, item.threshold]);
    const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
    const x = (index: number) => 30 + index * 540 / (scores.length - 1);
    const y = (value: number) => 164 - (value - min) * 132 / span;
    return { line: scores.map((item, index) => `${x(index)},${y(item.normality_score)}`).join(" "), threshold: y(scores[scores.length - 1].threshold), markers: scores.map((item, index) => item.is_anomalous ? `${x(index)},${y(item.normality_score)}` : null).filter((point): point is string => point !== null) };
  }, [scores]);
  const score = assessment?.normality_score;
  const threshold = assessment?.threshold;
  const margin = assessment?.score_margin;
  const scaleMin = score != null && threshold != null ? Math.min(score, threshold, -0.1) : -0.1;
  const scaleMax = score != null && threshold != null ? Math.max(score, threshold, 0.1) : 0.1;
  const position = (value: number) => `${Math.max(0, Math.min(100, (value - scaleMin) / (scaleMax - scaleMin) * 100))}%`;
  const p = assessment?.persistence;
  const regime = assessment?.operating_regime.regime;

  return <section className="ai-workspace">
    <header className="ai-intro"><div><span className="section-kicker">PHASE 7 MODEL · PHASE 8 ASSESSMENT</span><h3>AI Intelligence</h3><p>Statistical deviation from the 01-Start 3V reference. Higher scores indicate more normal observations.</p></div><span className="model-status">{readiness?.ready ? "MODEL READY" : "MODEL STATUS UNAVAILABLE"}</span></header>
    <div className="ai-model-grid"><article className="ai-card model-card"><span className="section-kicker">ACTIVE MODEL</span><h4>{readiness?.model_name ?? assessment?.model_name ?? "Isolation Forest"}</h4>{technical ? <><dl><div><dt>Configuration</dt><dd>{readiness?.feature_group ?? assessment?.feature_group ?? "G3_VIB_ONLY_8_LOG"}</dd></div><div><dt>Reference</dt><dd>01-Start 3V</dd></div><div><dt>Model inputs</dt><dd>8 vibration features</dd></div><div><dt>Score direction</dt><dd>Higher = more normal</dd></div></dl><p className="ai-footnote">Production Phase 7 bundle · frozen model</p></> : <p className="ai-footnote">This model compares vibration observations with the reference condition. Higher scores indicate more normal observations.</p>}</article>
      <article className="ai-card score-card"><div className="ai-card-heading"><div><span className="section-kicker">CURRENT ASSESSMENT</span><h4>Isolation Forest Normality Score</h4></div><span className={`ai-flag ${assessment?.is_anomalous ? "flag-anomaly" : assessment ? "flag-normal" : ""}`}>{assessment ? assessment.is_anomalous ? "ANOMALOUS" : "IN REFERENCE" : "NO ASSESSMENT"}</span></div>
        {assessment && score != null && threshold != null && margin != null ? <>{technical ? <div className="score-numbers"><div><span>Score</span><strong>{score.toFixed(5)}</strong></div><div><span>Threshold</span><strong>{threshold.toFixed(5)}</strong></div><div><span>Margin</span><strong>{margin >= 0 ? "+" : ""}{margin.toFixed(5)}</strong></div></div> : <p className="ai-footnote">{assessment.is_anomalous ? "This observation is below the model's normal reference threshold." : "This observation is at or above the model's normal reference threshold."}</p>}<div className="score-scale"><div className="score-track"><span className="threshold-marker" style={{ left: position(threshold) }} /><span className={`score-marker ${assessment.is_anomalous ? "marker-anomaly" : ""}`} style={{ left: position(score) }} /></div><div className="score-scale-label"><span>Lower score · less normal</span><span>Higher score · more normal</span></div><div className="marker-legend"><span><i className="score-dot" /> Current score</span><span><i className="threshold-dot" /> Threshold</span></div></div></> : <div className="trend-empty">A current assessment is unavailable. Select a stream with received windows.</div>}
      </article>
    </div>
    <div className="ai-state-grid"><article className="ai-card"><span className="section-kicker">PHASE 8 PERSISTENCE</span><h4>{p?.alert_active ? "Persistent alert active" : p?.persistence_state === "PERSISTENT_ALERT_CLEARED" ? "Alert cleared" : p?.persistence_state === "TRANSIENT_DEVIATION" ? "Transient deviation" : p ? "No persistent alert" : "No persistence state"}</h4><div className="ai-state-list"><div><span>Anomaly flag</span><b>{assessment ? assessment.is_anomalous ? "Anomalous" : "Not anomalous" : "—"}</b></div><div><span>Persistence state</span><b>{p?.persistence_state ?? "—"}</b></div>{technical && <><div><span>Consecutive anomalous</span><b>{p?.consecutive_anomalous ?? "—"}</b></div><div><span>Consecutive normal</span><b>{p?.consecutive_normal ?? "—"}</b></div><div><span>Recent anomalous windows</span><b>{p ? `${p.recent_anomalous_count} / ${p.recent_window_count}` : "—"}</b></div></>}</div></article>
      <article className="ai-card"><span className="section-kicker">OPERATING CONTEXT</span><h4>{regime ? regime.replace(/_/g, " ") : "Awaiting regime assessment"}</h4><p className="ai-context-text">{assessment?.operating_regime.context_note ?? "Operating regime will be shown when an assessment is available."}</p>{assessment && <div className="regime-values"><span>Voltage <b>{assessment.operating_regime.voltage_v.toFixed(2)} V</b></span><span>Current <b>{assessment.operating_regime.current_a.toFixed(2)} A</b></span></div>}</article></div>
    <article className="ai-card ai-history"><div className="ai-card-heading"><div><span className="section-kicker">BACKEND ASSESSMENT HISTORY</span><h4>Score history</h4></div>{technical && <span className="model-note">{scores.length} recorded scores</span>}</div>{loadingHistory ? <div className="trend-empty">Loading score history…</div> : chart ? <><svg className="score-history-chart" viewBox="0 0 600 190" role="img" aria-label="Historical Isolation Forest scores with threshold and anomaly markers"><line x1="30" y1={chart.threshold} x2="570" y2={chart.threshold} className="history-threshold-line"/><polyline points={chart.line}/>{chart.markers.map((point, index) => { const [cx, cy] = point.split(","); return <circle key={index} cx={cx} cy={cy} r="3.3" className="history-anomaly-marker"/>; })}</svg><div className="history-legend"><span><i className="history-score-key"/> Normality score</span><span><i className="history-threshold-key"/> Threshold</span><span><i className="history-anomaly-key"/> Anomalous windows</span></div></> : <div className="trend-empty">{historyMessage ?? "At least two recorded score observations are required for a trend."}</div>}</article>
    <div className="ai-deviations-grid"><article className="ai-card"><div className="ai-card-heading"><div><span className="section-kicker">MODEL INPUT SPACE</span><h4>Vibration feature deviations</h4></div>{technical ? <span className="model-note">8 model inputs · log1p bands</span> : <span className="model-note">Vibration evidence used by the model</span>}</div>{assessment?.vibration_deviations.length ? <DeviationList items={assessment.vibration_deviations} technical={technical}/> : <div className="trend-empty">No vibration deviations are available.</div>}</article><article className="ai-card"><div className="ai-card-heading"><div><span className="section-kicker">OPERATING CONTEXT</span><h4>Context changes</h4></div>{technical ? <span className="model-note">5 features · excluded from model</span> : <span className="model-note">Context shown separately from model inputs</span>}</div>{assessment?.operating_context_changes.length ? <DeviationList items={assessment.operating_context_changes} technical={technical}/> : <div className="trend-empty">No operating-context changes are available.</div>}</article></div>
    <article className="ai-card ai-recommendations"><span className="section-kicker">SUGGESTED NEXT STEPS · BACKEND</span>{assessment?.recommendations.length ? <ul>{assessment.recommendations.map((item, index) => <li key={index}>{item}</li>)}</ul> : <p>Select a stream with an assessment to see backend recommendations.</p>}</article>
  </section>;
}

function DeviationList({ items, technical }: { items: AssessmentResponse["vibration_deviations"] | AssessmentResponse["operating_context_changes"]; technical: boolean }) {
  return <div className="deviation-table">{items.map((item) => <div className="deviation-row" key={item.feature}><div><strong>{technical ? item.feature : item.feature.replace(/_/g, " ")}</strong><small>{item.direction}{technical ? ("feature_space" in item ? ` · ${item.feature_space}` : ` · ${item.unit}`) : ""}</small></div><span>{technical ? `z ${item.robust_z >= 0 ? "+" : ""}${item.robust_z.toFixed(2)}` : Math.abs(item.robust_z) >= 2 ? "Notable shift" : "Small shift"}</span></div>)}</div>;
}
