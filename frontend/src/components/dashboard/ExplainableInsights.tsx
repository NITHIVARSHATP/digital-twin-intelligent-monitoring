import { useEffect, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { AssessmentResponse } from "../../types/motorTwin";

interface Props { streamId: string | null; assessment: AssessmentResponse | null; technical: boolean; }

export function ExplainableInsights({ streamId, assessment, technical }: Props) {
  const [recent, setRecent] = useState<AssessmentResponse[]>([]);
  const [eventError, setEventError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    if (!streamId) { setRecent([]); setEventError(null); return; }
    defaultMotorApi.getMotorHistory(streamId, 25).then((result) => {
      if (!cancelled) { setRecent(result.items); setEventError(null); }
    }).catch((error: unknown) => {
      if (!cancelled) { setRecent([]); setEventError(error instanceof MotorApiError ? error.message : "Recent assessment history is unavailable."); }
    });
    return () => { cancelled = true; };
  }, [streamId]);

  const events = recent.filter((item, index) => {
    const previous = recent[index - 1];
    return item.persistence.persistence_state === "PERSISTENT_ALERT_CLEARED" ||
      item.persistence.alert_active !== previous?.persistence.alert_active ||
      item.operating_regime.regime !== previous?.operating_regime.regime ||
      item.is_anomalous !== previous?.is_anomalous;
  }).slice(-8).reverse();
  const p = assessment?.persistence;

  return <section className="insights-workspace">
    <header className="insights-intro"><div><span className="section-kicker">BACKEND-GENERATED EVIDENCE · SELECTED STREAM</span><h3>Explainable Insights</h3><p>Assessment explanations and recommendations are provided by the existing Phase 8 condition assessment.</p></div>{assessment && <span className={`insight-state ${p?.alert_active ? "insight-alert" : assessment.is_anomalous ? "insight-watch" : "insight-normal"}`}>{p?.alert_active ? "PERSISTENT ALERT" : assessment.is_anomalous ? "INSTANTANEOUS ANOMALY" : "WITHIN REFERENCE"}</span>}</header>
    {!assessment ? <div className="trend-empty">Select a stream with a received assessment window to view its evidence and recommendations.</div> : <>
      <section className="insight-section"><div className="insight-section-title"><span className="insight-index">01</span><div><span className="section-kicker">OBSERVED STATE</span><h4>What happened?</h4></div></div><div className="insight-state-grid"><article className="insight-state-card"><span className="section-kicker">CURRENT WINDOW</span><strong>{assessment.is_anomalous ? "Anomalous observation" : "Observation within reference"}</strong><p>{assessment.plain_english_summary}</p></article><article className="insight-state-card"><span className="section-kicker">PERSISTENCE</span><strong>{p?.alert_active ? "Persistent alert active" : p?.persistence_state === "PERSISTENT_ALERT_CLEARED" ? "Persistent alert cleared" : assessment.is_anomalous ? "Instantaneous anomaly · no persistent alert" : "No persistent alert"}</strong><p>{technical ? `${p?.persistence_state ?? "Unavailable"} · ${p?.consecutive_anomalous ?? "—"} consecutive anomalous · ${p?.consecutive_normal ?? "—"} consecutive normal` : p?.alert_active ? "The backend persistence monitor has activated an alert." : "The backend has not activated a persistent alert for this stream."}</p></article></div><div className="insight-context-line"><span>Operating regime <b>{assessment.operating_regime.regime.replace(/_/g, " ")}</b></span>{technical && <><span>Stream <b>{assessment.stream_id}</b></span><span>Window <b>{assessment.window_index == null ? "Not supplied" : `#${assessment.window_index}`}</b></span><span>Event time <b>{assessment.event_timestamp ?? "Not supplied"}</b></span></>}</div><div className="insight-events"><div className="section-heading"><div><span className="section-kicker">RECORDED ASSESSMENT CHANGES</span><h4>Recent events</h4></div></div>{eventError ? <p className="insight-muted">{technical ? `Event history unavailable: ${eventError}` : "Recent assessment changes are temporarily unavailable."}</p> : !events.length ? <p className="insight-muted">No anomaly, alert, or operating-regime changes are present in the returned history.</p> : <ul>{events.map((event, index) => <li key={`${event.window_index ?? index}-${index}`}><span className="event-dot"/><div><strong>{event.persistence.persistence_state === "PERSISTENT_ALERT_CLEARED" ? "Persistent alert cleared" : event.persistence.alert_active ? "Persistent alert active" : event.is_anomalous ? "Anomalous observation" : "Returned within reference"}</strong><small>{event.operating_regime.regime.replace(/_/g, " ")}{technical ? ` · ${event.window_index == null ? "window unavailable" : `window #${event.window_index}`} · ${event.event_timestamp ?? "time unavailable"}` : ""}</small></div></li>)}</ul>}</div></section>

      <section className="insight-section"><div className="insight-section-title"><span className="insight-index">02</span><div><span className="section-kicker">ASSESSMENT EVIDENCE</span><h4>Why did it happen?</h4></div></div>{technical ? <div className="insight-model-summary"><div><span className="section-kicker">MODEL</span><strong>{assessment.model_name}</strong></div><div><span className="section-kicker">CONFIGURATION</span><strong>{assessment.feature_group}</strong></div><div><span className="section-kicker">REFERENCE</span><strong>01-Start 3V</strong></div></div> : <p className="backend-explanation">The backend compared this observation with the 01-Start 3V reference and returned the evidence below. These differences describe the data; they do not establish a physical cause.</p>}<p className="backend-explanation">{assessment.alert_interpretation.replace(/_/g, " ")}</p>{technical && <div className="insight-score-row"><span>Isolation Forest Normality Score <b>{assessment.normality_score.toFixed(6)}</b></span><span>Threshold <b>{assessment.threshold.toFixed(6)}</b></span><span>Score margin <b>{assessment.score_margin >= 0 ? "+" : ""}{assessment.score_margin.toFixed(6)}</b></span></div>}
        <div className="insight-evidence-grid"><EvidenceList title="Vibration deviations · model input space" note="Eight vibration features are Isolation Forest inputs. Band-power deviations are reported in transformed log1p space where marked." items={assessment.vibration_deviations} technical={technical}/><EvidenceList title="Operating-context changes · separate from model inputs" note="These five operating features describe context and are not Isolation Forest inputs." items={assessment.operating_context_changes} technical={technical}/></div><p className="insight-limit">These are statistical deviations relative to the 01-Start 3V reference, not feature importance, causal explanations, or confirmed physical fault diagnoses.</p></section>

      <section className="insight-section"><div className="insight-section-title"><span className="insight-index">03</span><div><span className="section-kicker">BACKEND RECOMMENDATIONS</span><h4>What should be done?</h4></div></div><ul className="recommendation-list">{assessment.recommendations.map((recommendation, index) => <li key={index}><span>{String(index + 1).padStart(2, "0")}</span><p>{recommendation}</p></li>)}</ul>{p?.persistence_state === "PERSISTENT_ALERT_CLEARED" && <p className="recovery-note">The backend reports that the persistent alert has cleared. Continue monitoring according to the recommendations above.</p>}<p className="insight-limit">This prototype assesses deviation from a dataset reference. It cannot confirm a physical fault or determine remaining useful life.</p></section>
    </>}
  </section>;
}

function EvidenceList({ title, note, items, technical }: { title: string; note: string; items: AssessmentResponse["vibration_deviations"] | AssessmentResponse["operating_context_changes"]; technical: boolean }) {
  return <article className="evidence-card"><h5>{title}</h5><p>{technical ? note : title.startsWith("Vibration") ? "Differences found among the vibration measurements used by the model. These are statistical comparisons, not causes." : "Changes in operating conditions are shown separately and are not model inputs."}</p>{items.length ? <ul>{items.map((item) => <li key={item.feature}><div><strong>{technical ? item.feature : item.feature.replace(/_/g, " ")}</strong><small>{technical ? `${item.direction}${"feature_space" in item ? ` · ${item.feature_space}` : ` · ${item.unit}`}` : item.direction}</small></div>{technical && <span>z = {item.robust_z >= 0 ? "+" : ""}{item.robust_z.toFixed(3)}</span>}</li>)}</ul> : <p className="insight-muted">No deviations returned for this assessment.</p>}</article>;
}
