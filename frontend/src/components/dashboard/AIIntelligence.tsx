import { useEffect, useMemo, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { AssessmentResponse, ReadinessResponse } from "../../types/motorTwin";

interface Props { streamId: string | null; assessment: AssessmentResponse | null; technical: boolean; }

const PRODUCTION_THRESHOLD = -0.04868251483121897;
const MODEL_INPUTS = [
  "vibration_rms",
  "vibration_peak_abs",
  "vibration_crest_factor",
  "vibration_dominant_frequency_hz",
  "vibration_band_power_0_4000_hz",
  "vibration_band_power_4000_8000_hz",
  "vibration_band_power_8000_16000_hz",
  "vibration_band_power_16000_25600_hz",
];
const CONTEXT_INPUTS = ["speed_rpm", "Current", "Voltage", "temp_mot", "temp_amb"];

export function AIIntelligence({ streamId, assessment, technical }: Props) {
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [scores, setScores] = useState<AssessmentResponse[]>([]);
  const [historyMessage, setHistoryMessage] = useState<string | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(false);

  useEffect(() => {
    let cancelled = false;
    defaultMotorApi.getReady().then((result) => { if (!cancelled) setReadiness(result); })
      .catch(() => { if (!cancelled) setReadiness(null); });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    if (!streamId) {
      setScores([]);
      setHistoryMessage("Select a stream to view its recorded assessment scores.");
      return;
    }
    setLoadingHistory(true);
    setHistoryMessage(null);
    defaultMotorApi.getMotorHistory(streamId, 250).then((result) => {
      if (cancelled) return;
      const items = result.items.filter((item) => Number.isFinite(item.normality_score) && Number.isFinite(item.threshold));
      setScores(items);
      if (!items.length) setHistoryMessage("No historical assessment scores are available for this stream.");
    }).catch((error: unknown) => {
      if (!cancelled) {
        setScores([]);
        setHistoryMessage(error instanceof MotorApiError ? error.message : "Score history is unavailable.");
      }
    }).finally(() => { if (!cancelled) setLoadingHistory(false); });
    return () => { cancelled = true; };
  }, [streamId]);

  const threshold = assessment?.threshold ?? PRODUCTION_THRESHOLD;
  const chart = useMemo(() => {
    if (scores.length < 2) return null;
    const values = scores.flatMap((item) => [item.normality_score, item.threshold]);
    const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
    const x = (index: number) => 62 + index * 508 / (scores.length - 1);
    const y = (value: number) => 153 - (value - min) * 122 / span;
    const timeLabel = (value?: string | null) => value ? value.replace("T", " ").replace(/Z$/, " UTC") : "Time not supplied";
    return {
      line: scores.map((item, index) => `${x(index)},${y(item.normality_score)}`).join(" "),
      threshold: y(scores[scores.length - 1].threshold),
      markers: scores.map((item, index) => item.is_anomalous ? `${x(index)},${y(item.normality_score)}` : null).filter((point): point is string => point !== null),
      min: min.toFixed(5), max: max.toFixed(5), midpoint: ((min + max) / 2).toFixed(5),
      oldest: timeLabel(scores[0].event_timestamp), newest: timeLabel(scores[scores.length - 1].event_timestamp),
    };
  }, [scores]);

  const score = assessment?.normality_score;
  const margin = assessment?.score_margin;
  const scaleMin = score != null ? Math.min(score, threshold, -0.1) : Math.min(threshold, -0.1);
  const scaleMax = score != null ? Math.max(score, threshold, 0.1) : Math.max(threshold, 0.1);
  const position = (value: number) => `${Math.max(0, Math.min(100, (value - scaleMin) / (scaleMax - scaleMin) * 100))}%`;
  const persistence = assessment?.persistence;
  const regime = assessment?.operating_regime.regime;
  const regimeLabel = regime ? ({
    "3V_REGIME": "3V operating condition",
    "5V_REGIME": "5V operating condition",
    LOW_OR_ZERO_POWER: "Low or no power",
    UNKNOWN_OR_TRANSITION_REGIME: "Transition or unclassified condition",
  }[regime] ?? regime.replace(/_/g, " ")) : "Awaiting operating context";
  const alertLabel = persistence?.alert_active
    ? "Persistent alert active"
    : persistence?.persistence_state === "PERSISTENT_ALERT_CLEARED"
      ? "Persistent alert cleared"
      : persistence?.persistence_state === "TRANSIENT_DEVIATION"
        ? "Brief deviation · no persistent alert"
        : persistence ? "No persistent alert" : "No alert status available";
  const displayHistoryMessage = technical
    ? historyMessage ?? "At least two recorded score observations are required for a trend."
    : historyMessage?.startsWith("Select a stream")
      ? "Select a stream to view its recorded comparison history."
      : historyMessage?.startsWith("No historical")
        ? "No recorded comparison history is available for this stream yet."
        : "Recorded comparison history is temporarily unavailable.";

  return <section className={`ai-workspace ${technical ? "ai-technical" : "ai-simple"}`}>
    <header className="ai-intro">
      <div>
        <span className="section-kicker">{technical ? "PHASE 7 MODEL · PHASE 8 ASSESSMENT" : "VIBRATION MONITORING · SELECTED STREAM"}</span>
        <h3>AI Intelligence</h3>
        <p>{technical
          ? "The Isolation Forest compares eight vibration inputs with the 01-Start 3V reference. A score below threshold is flagged; higher scores indicate more normal observations. This is statistical deviation evidence, not a physical fault diagnosis."
          : "RotorIQ checks vibration readings against a 3V reference condition. A below-threshold result means the vibration differs from that reference; it does not confirm motor damage. Normal 5V operation can also differ from the 3V reference."}</p>
      </div>
      {technical && <span className={`model-status ${readiness?.ready ? "" : "model-status-unavailable"}`}>{readiness?.ready ? "MODEL READY" : "MODEL STATUS UNAVAILABLE"}</span>}
    </header>

    <section className="ai-current-grid" aria-label="Current assessment summary">
      <article className="ai-card ai-result-card">
        <span className="section-kicker">CURRENT ASSESSMENT</span>
        <h4>{assessment ? assessment.is_anomalous ? "Below the 3V reference" : "At or above the 3V reference" : "No current assessment"}</h4>
        <p>{assessment
          ? assessment.is_anomalous
            ? "The observed vibration is statistically different from the selected reference. This result alone does not identify a physical fault."
            : "The observed vibration is not below the selected reference threshold in this window."
          : "Select a stream with received telemetry windows to view its current assessment."}</p>
        {assessment && regime === "5V_REGIME" && <p className="ai-context-callout">This is 5V operation compared with a 3V reference. The validation run flagged normal 5V operation; interpret this as a reference mismatch, not a confirmed fault.</p>}
        <div className="ai-current-statuses">
          <div><span>Persistent alert</span><strong className={persistence?.alert_active ? "ai-status-active" : ""}>{alertLabel}</strong></div>
          <div><span>Operating condition</span><strong>{technical ? (regime ?? "Not supplied") : regimeLabel}</strong></div>
        </div>
        {assessment?.recommendations?.length ? <div className="ai-next-step"><span>Suggested next step</span><p>{assessment.recommendations[0]}</p></div> : null}
      </article>

      <article className="ai-card score-card">
        <div className="ai-card-heading"><div><span className="section-kicker">SCORE AGAINST REFERENCE</span><h4>{technical ? "Isolation Forest normality score" : "How the comparison looks"}</h4></div>
          <span className={`ai-flag ${assessment?.is_anomalous ? "flag-anomaly" : assessment ? "flag-normal" : ""}`}>{assessment ? assessment.is_anomalous ? "BELOW REFERENCE" : "AT / ABOVE REFERENCE" : "NO ASSESSMENT"}</span>
        </div>
        {assessment && score != null && margin != null ? <>
          {technical && <div className="score-numbers"><div><span>Normality score</span><strong>{score.toFixed(12)}</strong></div><div><span>Threshold</span><strong>{threshold.toFixed(17)}</strong></div><div><span>Score margin</span><strong>{margin >= 0 ? "+" : ""}{margin.toFixed(12)}</strong></div></div>}
          <div className="score-scale" role="img" aria-label={`Current score ${score.toFixed(5)} is ${assessment.is_anomalous ? "below" : "at or above"} threshold ${threshold.toFixed(5)}. Higher scores indicate more normal observations.`}>
            <div className="score-track"><span className="threshold-marker" style={{ left: position(threshold) }} /><span className={`score-marker ${assessment.is_anomalous ? "marker-anomaly" : ""}`} style={{ left: position(score) }} /></div>
            <div className="score-scale-label"><span>Lower · more deviation</span><span>Higher · more normal</span></div>
            <div className="marker-legend"><span><i className="score-dot" /> Current observation</span><span><i className="threshold-dot" /> Decision threshold</span></div>
          </div>
        </> : <div className="trend-empty">A score comparison appears when an assessment is available.</div>}
        {technical && <p className="ai-footnote">Decision rule: score &lt; {threshold.toFixed(17)} is flagged. The score is not a probability or health percentage.</p>}
      </article>
    </section>

    <section className="ai-details-grid">
      <article className="ai-card model-card">
        <span className="section-kicker">{technical ? "ACTIVE MODEL DETAILS" : "WHAT THE MODEL MONITORS"}</span>
        <h4>{technical ? (readiness?.model_name ?? assessment?.model_name ?? "Isolation Forest") : "Vibration pattern"}</h4>
        {technical ? <>
          <dl className="ai-metadata-list">
            <div><dt>Configuration</dt><dd>{readiness?.feature_group ?? assessment?.feature_group ?? "G3_VIB_ONLY_8_LOG"}</dd></div>
            <div><dt>Reference baseline</dt><dd>01-Start 3V</dd></div>
            <div><dt>Score direction</dt><dd>Higher scores indicate more normal observations</dd></div>
            <div><dt>Band-power transform</dt><dd>log1p on four band-power inputs</dd></div>
          </dl>
          <h5 className="ai-list-title">Eight model input features</h5>
          <ul className="ai-feature-list">{MODEL_INPUTS.map((feature) => <li key={feature}>{feature}</li>)}</ul>
        </> : <p className="ai-explanation">The model looks for unusual patterns across vibration level, peak, crest factor, dominant frequency and frequency-band power. It compares them with the 01-Start 3V reference. Higher scores indicate observations that look more normal relative to that learned baseline; the score is not motor health.</p>}
      </article>

      <article className="ai-card ai-persistence-card">
        <span className="section-kicker">{technical ? "PHASE 8 PERSISTENCE" : "ALERT STATUS"}</span>
        <h4>{alertLabel}</h4>
        <p>{persistence?.alert_active
          ? "The backend persistence monitor has activated an alert after repeated below-threshold observations."
          : persistence?.persistence_state === "PERSISTENT_ALERT_CLEARED"
            ? "The backend reports that the persistent alert has cleared after normal observations returned."
            : persistence?.persistence_state === "TRANSIENT_DEVIATION"
              ? "A brief below-threshold observation has occurred, but the persistent-alert rule has not been met."
              : persistence ? "The backend has not activated a persistent alert for the current stream." : "Persistence information is not available without a current assessment."}</p>
        {technical && <dl className="ai-metadata-list ai-persistence-details">
          <div><dt>Persistence state</dt><dd>{persistence?.persistence_state ?? "Not supplied"}</dd></div>
          <div><dt>Consecutive anomalous</dt><dd>{persistence?.consecutive_anomalous ?? "—"}</dd></div>
          <div><dt>Consecutive normal</dt><dd>{persistence?.consecutive_normal ?? "—"}</dd></div>
          <div><dt>Recent anomalous windows</dt><dd>{persistence ? `${persistence.recent_anomalous_count} / ${persistence.recent_window_count}` : "—"}</dd></div>
        </dl>}
      </article>
    </section>

    <article className="ai-card ai-history">
      <div className="ai-card-heading"><div><span className="section-kicker">SAME-STREAM ASSESSMENT HISTORY</span><h4>{technical ? "Recorded score history" : "Recent comparison history"}</h4></div>{technical && <span className="model-note">{scores.length} recorded scores · maximum 250 requested</span>}</div>
      {loadingHistory ? <div className="trend-empty">Loading recorded score history…</div> : chart ? <>
        <svg className="score-history-chart" viewBox="0 0 600 190" role="img" aria-label="Recorded Isolation Forest scores with the decision threshold and below-threshold markers"><line x1="62" y1="25" x2="570" y2="25"/><line x1="62" y1="89" x2="570" y2="89"/><line x1="62" y1="153" x2="570" y2="153"/><text x="2" y="29">{chart.max}</text><text x="2" y="93">{chart.midpoint}</text><text x="2" y="157">{chart.min}</text><line x1="62" y1={chart.threshold} x2="570" y2={chart.threshold} className="history-threshold-line"/><polyline points={chart.line}/>{chart.markers.map((point, index) => { const [cx, cy] = point.split(","); return <circle key={index} cx={cx} cy={cy} r="3.3" className="history-anomaly-marker"/>; })}</svg>
        <div className="history-legend"><span><i className="history-score-key"/> Recorded score</span><span><i className="history-threshold-key"/> Threshold</span><span><i className="history-anomaly-key"/> Below-threshold observation</span></div>
        <div className="ai-history-axis"><span>{chart.oldest}</span><span>{scores.length} recorded windows · oldest to newest</span><span>{chart.newest}</span></div>
      </> : <div className="trend-empty">{displayHistoryMessage}</div>}
    </article>

    <section className="ai-evidence-grid">
      <article className="ai-card"><div className="ai-card-heading"><div><span className="section-kicker">MODEL INPUT SPACE</span><h4>Vibration deviations</h4></div>{technical ? <span className="model-note">8 vibration inputs</span> : <span className="model-note">Evidence used in the score</span>}</div>
        <p className="ai-evidence-intro">{technical ? "Backend-reported statistical differences in the vibration input space; these are not feature importance or causal explanations." : "These are vibration readings that differ from the reference. A difference does not identify its physical cause."}</p>
        {assessment?.vibration_deviations.length ? <DeviationList items={assessment.vibration_deviations} technical={technical}/> : <div className="trend-empty">No vibration deviations are available for this assessment.</div>}
      </article>
      <article className="ai-card"><div className="ai-card-heading"><div><span className="section-kicker">SEPARATE OPERATING CONTEXT</span><h4>Operating conditions</h4></div>{technical ? <span className="model-note">5 context features · not model inputs</span> : <span className="model-note">Shown separately from vibration evidence</span>}</div>
        {technical && <ul className="ai-context-feature-list">{CONTEXT_INPUTS.map((feature) => <li key={feature}>{feature}</li>)}</ul>}
        <p className="ai-evidence-intro">{assessment?.operating_regime.context_note ?? "Operating condition appears when an assessment is available."}</p>
        {assessment?.operating_context_changes.length ? <DeviationList items={assessment.operating_context_changes} technical={technical}/> : <div className="trend-empty">No operating-context changes are available.</div>}
      </article>
    </section>

    <article className="ai-card ai-recommendations"><span className="section-kicker">SUGGESTED NEXT STEPS · BACKEND</span>{assessment?.recommendations.length ? <ul>{assessment.recommendations.map((item, index) => <li key={index}>{item}</li>)}</ul> : <p>Select a stream with an assessment to see backend recommendations.</p>}</article>
  </section>;
}

function DeviationList({ items, technical }: { items: AssessmentResponse["vibration_deviations"] | AssessmentResponse["operating_context_changes"]; technical: boolean }) {
  return <div className="deviation-table">{items.map((item) => <div className="deviation-row" key={item.feature}><div><strong>{technical ? item.feature : item.feature.replace(/_/g, " ")}</strong><small>{item.direction}{technical ? ("feature_space" in item ? ` · ${item.feature_space}` : ` · ${item.unit}`) : ""}</small></div><span>{technical ? `z ${item.robust_z >= 0 ? "+" : ""}${item.robust_z.toFixed(2)}` : Math.abs(item.robust_z) >= 2 ? "Notable shift" : "Small shift"}</span></div>)}</div>;
}
