import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { AssessmentResponse } from "../../types/motorTwin";

interface Props { streamId: string | null; assessment: AssessmentResponse | null; technical: boolean; }
type RecommendationGroup = "monitor" | "conditions" | "acquisition" | "recovery" | "other";

const recommendationGroups: { id: RecommendationGroup; title: string; explanation: string }[] = [
  { id: "monitor", title: "Continue monitoring", explanation: "Watch subsequent backend assessment windows." },
  { id: "conditions", title: "Inspect operating conditions", explanation: "Review the reported voltage, current and operating regime." },
  { id: "acquisition", title: "Check sensor and acquisition conditions", explanation: "Review the power supply, sensor and data-acquisition path where relevant." },
  { id: "recovery", title: "Observe recovery", explanation: "Watch subsequent windows after the backend reports a cleared alert." },
  { id: "other", title: "Other backend guidance", explanation: "Additional recommendation returned by the assessment." },
];

function recommendationGroup(text: string): RecommendationGroup {
  if (/recover|cleared|return to normal/i.test(text)) return "recovery";
  if (/sensor|daq|acquisition|channel integrity|power supply|coast.down|electrical input/i.test(text)) return "acquisition";
  if (/monitor|observ|subsequent window|routine/i.test(text)) return "monitor";
  if (/operat|regime|reference|voltage|current|setpoint|transition|compare/i.test(text)) return "conditions";
  return "other";
}

function provenanceLabel(dataMode: string, technical: boolean) {
  if (dataMode === "historical_fair") return technical ? "historical_fair · recorded motor data" : "Historical motor data";
  if (dataMode === "synthetic_controlled") return technical ? "synthetic_controlled · synthetic scenario data" : "Synthetic simulation data · not physical measurements";
  return technical ? dataMode : "Data source reported by backend";
}

export function ExplainableInsights({ streamId, assessment, technical }: Props) {
  const [recent, setRecent] = useState<AssessmentResponse[]>([]);
  const [eventError, setEventError] = useState<string | null>(null);
  const [historyLoading, setHistoryLoading] = useState(false);
  useEffect(() => {
    let cancelled = false;
    if (!streamId) { setRecent([]); setEventError(null); setHistoryLoading(false); return; }
    setHistoryLoading(true);
    defaultMotorApi.getMotorHistory(streamId, 25).then((result) => {
      if (!cancelled) { setRecent(result.items); setEventError(null); }
    }).catch((error: unknown) => {
      if (!cancelled) { setRecent([]); setEventError(error instanceof MotorApiError ? error.message : "Recent assessment history is unavailable."); }
    }).finally(() => { if (!cancelled) setHistoryLoading(false); });
    return () => { cancelled = true; };
  }, [streamId]);

  const events = useMemo(() => recent.filter((item, index) => {
    const previous = recent[index - 1];
    return item.persistence.persistence_state === "PERSISTENT_ALERT_CLEARED" ||
      item.persistence.alert_active !== previous?.persistence.alert_active ||
      item.operating_regime.regime !== previous?.operating_regime.regime ||
      item.is_anomalous !== previous?.is_anomalous;
  }).slice(-8).reverse(), [recent]);

  const persistence = assessment?.persistence;
  const activeAlert = persistence?.alert_active ?? false;
  const cleared = persistence?.persistence_state === "PERSISTENT_ALERT_CLEARED";
  const instantaneous = !!assessment?.is_anomalous && !activeAlert;
  const anomalous = assessment?.is_anomalous ?? false;
  const regime = assessment?.operating_regime.regime ?? null;
  const regimeMismatch = anomalous && regime === "5V_REGIME";
  const statusLabel = !assessment ? "Assessment unavailable" : activeAlert ? "Persistent alert active" : cleared ? "Persistent alert cleared" : anomalous ? "Instantaneous deviation detected" : "Within reference threshold";
  const groupedRecommendations = useMemo(() => {
    const groups = new Map<RecommendationGroup, string[]>();
    for (const recommendation of assessment?.recommendations ?? []) {
      const group = recommendationGroup(recommendation);
      groups.set(group, [...(groups.get(group) ?? []), recommendation]);
    }
    return groups;
  }, [assessment?.recommendations]);
  const historyError = eventError && !technical ? "Recent assessment events are temporarily unavailable." : eventError;

  return <section className={`insights-workspace ${technical ? "insights-technical" : "insights-simple"}`}>
    <header className="insights-intro">
      <div><span className="section-kicker">{technical ? "BACKEND CONDITION ASSESSMENT · SELECTED STREAM" : "MOTOR CONDITION · SELECTED STREAM"}</span><h3>Explainable Insights</h3>
        <p>{technical ? "A below-threshold Isolation Forest score indicates statistical deviation from the selected 01-Start 3V reference. Assessment evidence and recommendations below are supplied by the backend; they do not confirm a physical fault." : "See what the current assessment found, how it compares with the 3V reference, and what the backend recommends next."}</p>
      </div>
      <span className={`insight-state ${activeAlert ? "insight-alert" : anomalous ? "insight-watch" : assessment ? "insight-normal" : ""}`} role="status">{statusLabel}</span>
    </header>

    <ExplainSection index="01" title="What happened?" kicker="CURRENT ASSESSMENT">
      {!assessment ? <div className="trend-empty">Select a stream with a received assessment window to view its current condition.</div> : <>
        <div className="insight-overview">
          <div className={`insight-assessment-mark ${activeAlert ? "mark-alert" : anomalous ? "mark-deviation" : "mark-normal"}`} aria-hidden="true">{activeAlert ? "!" : anomalous ? "Δ" : "✓"}</div>
          <div className="insight-overview-copy"><h4>{statusLabel}</h4><p>{assessment.plain_english_summary}</p></div>
        </div>
        <dl className="insight-facts">
          <div><dt>Assessment result</dt><dd>{anomalous ? "Below selected reference" : "At or above selected reference"}</dd></div>
          <div><dt>Persistent alert</dt><dd>{activeAlert ? "Active" : cleared ? "Cleared" : instantaneous ? "Not active · instantaneous deviation" : "Not active"}</dd></div>
          <div><dt>Operating regime</dt><dd>{technical ? regime : friendlyRegime(regime)}</dd></div>
          <div><dt>Data source</dt><dd>{provenanceLabel(assessment.data_mode, technical)}</dd></div>
          {technical && <><div><dt>Stream ID</dt><dd>{assessment.stream_id}</dd></div><div><dt>Window / event time</dt><dd>{assessment.window_index == null ? "Not supplied" : `#${assessment.window_index}`} · {assessment.event_timestamp ?? "Not supplied"}</dd></div>{assessment.phase && <div><dt>Recorded phase</dt><dd>{assessment.phase}</dd></div>}{assessment.recording && <div><dt>Recording</dt><dd>{assessment.recording}</dd></div>}{assessment.scenario_id && <div><dt>Scenario ID</dt><dd>{assessment.scenario_id}</dd></div>}</>}
        </dl>
        {regimeMismatch && <p className="insight-caution">This observation is in a 5V regime, while the active reference is 01-Start 3V. The result may reflect an operating-regime difference; it does not independently confirm a motor fault.</p>}
        {technical && <div className="insight-event-log"><div className="insight-subheading"><h5>Recent backend assessment events</h5><span>Up to 25 returned windows</span></div>{historyLoading ? <p className="insight-muted">Loading recent assessment events…</p> : historyError ? <p className="insight-muted">Event history unavailable: {historyError}</p> : !events.length ? <p className="insight-muted">No assessment, persistence or operating-regime changes in the returned history.</p> : <ol>{events.map((event, index) => <li key={`${event.window_index ?? index}-${index}`}><span className="event-dot" aria-hidden="true"/><div><strong>{event.persistence.persistence_state === "PERSISTENT_ALERT_CLEARED" ? "Persistent alert cleared" : event.persistence.alert_active ? "Persistent alert active" : event.is_anomalous ? "Below reference threshold" : "At or above reference threshold"}</strong><small>{event.operating_regime.regime}{event.window_index == null ? "" : ` · window #${event.window_index}`} · {event.event_timestamp ?? "time not supplied"}</small></div></li>)}</ol>}</div>}
      </>}
    </ExplainSection>

    <ExplainSection index="02" title="Why was it flagged?" kicker="OBSERVED EVIDENCE">
      {!assessment ? <p className="insight-muted">Evidence appears after a backend assessment is available.</p> : <>
        <p className="insight-explanation">{regimeMismatch
          ? "Vibration characteristics differ from the selected 3V reference baseline. This may be associated with a change in operating conditions. The result does not independently confirm a motor fault."
          : anomalous
            ? "The backend marked this vibration window below the selected reference threshold and returned the feature shifts below as supporting statistical evidence. These shifts do not establish a cause."
            : "The backend did not flag this vibration window below the selected reference threshold. The returned feature comparisons describe the observed data, not a physical diagnosis."}</p>
        {technical && <div className="insight-model-summary"><div><span className="section-kicker">MODEL</span><strong>{assessment.model_name}</strong></div><div><span className="section-kicker">CONFIGURATION</span><strong>{assessment.feature_group}</strong></div><div><span className="section-kicker">REFERENCE BASELINE</span><strong>01-Start 3V</strong></div></div>}
        <div className="insight-evidence-grid">
          <EvidenceList title="Vibration evidence · model inputs" note={technical ? "Eight vibration inputs; these are backend-reported statistical deviations, not feature importance or causes." : "These vibration readings differ from the reference. The differences do not identify a physical cause."} items={assessment.vibration_deviations} technical={technical}/>
          <EvidenceList title="Operating context · separate from model inputs" note={technical ? "Five context features describe the operating condition and are not Isolation Forest inputs." : "Operating conditions are shown separately; they are not the vibration inputs used for the score."} items={assessment.operating_context_changes} technical={technical}/>
        </div>
      </>}
    </ExplainSection>

    <ExplainSection index="03" title="What does the model score mean?" kicker="SCORE AND DECISION THRESHOLD">
      <p className="insight-explanation">The score summarizes how the vibration observation compares with the learned reference pattern. A lower score indicates a more unusual observation. It is a statistical model score, not the probability of a fault.</p>
      {assessment ? <div className="insight-score-panel">
        <div className="insight-score-direction"><span>Lower score</span><strong>More deviation</strong><span>Higher score</span><strong>More normal</strong></div>
        {technical ? <div className="insight-score-row"><span>Isolation Forest score <b>{assessment.normality_score.toFixed(12)}</b></span><span>Threshold <b>{assessment.threshold.toFixed(17)}</b></span><span>Margin <b>{assessment.score_margin >= 0 ? "+" : ""}{assessment.score_margin.toFixed(12)}</b></span></div> : <p className="insight-threshold-simple">The backend flags a window when its score falls below the decision threshold. The current result is <b>{assessment.is_anomalous ? "below" : "at or above"}</b> that threshold.</p>}
        {technical && <p className="insight-technical-rule">Decision rule: score &lt; threshold is flagged. The score is not a probability, confidence value or health percentage.</p>}
      </div> : <p className="insight-muted">Score details appear when an assessment is available.</p>}
    </ExplainSection>

    <ExplainSection index="04" title="Is the alert persistent?" kicker="BACKEND PERSISTENCE STATE">
      <p className="insight-explanation">An instantaneous below-threshold observation is different from a persistent alert. The backend activates persistence after <b>three consecutive anomalous windows OR four anomalous windows in the latest five</b>. It clears an active alert after <b>three consecutive normal windows</b>.</p>
      <div className={`insight-persistence-banner ${activeAlert ? "persistence-active" : cleared ? "persistence-cleared" : ""}`} role="status"><span className="insight-assessment-mark" aria-hidden="true">{activeAlert ? "!" : cleared ? "✓" : instantaneous ? "Δ" : "·"}</span><div><strong>{statusLabel}</strong><p>{activeAlert ? "Repeated below-threshold observations met the backend persistence criteria." : cleared ? "The backend reports that the persistent alert has cleared after normal observations returned." : instantaneous ? "A deviation was detected, but the backend has not activated a persistent alert." : "No persistent alert is active for the current assessment."}</p></div></div>
      {technical && persistence && <div className="insight-persistence-details"><span>Backend state <b>{persistence.persistence_state}</b></span><span>Consecutive anomalous <b>{persistence.consecutive_anomalous}</b></span><span>Consecutive normal <b>{persistence.consecutive_normal}</b></span><span>Recent anomalies <b>{persistence.recent_anomalous_count} / {persistence.recent_window_count}</b></span></div>}
    </ExplainSection>

    <ExplainSection index="05" title="What should be done next?" kicker="BACKEND-GENERATED RECOMMENDATIONS">
      {!assessment ? <p className="insight-muted">Backend recommendations appear when an assessment is available.</p> : <div className="insight-recommendation-groups">{recommendationGroups.map((group) => {
        const items = groupedRecommendations.get(group.id) ?? [];
        const recovery = group.id === "recovery" && cleared;
        if (!items.length && !recovery) return null;
        return <article className="insight-recommendation-group" key={group.id}><div><span className="recommendation-index">{String(recommendationGroups.indexOf(group) + 1).padStart(2, "0")}</span><div><h5>{group.title}</h5><p>{recovery ? "The backend has reported a cleared alert." : group.explanation}</p></div></div>{recovery && <p className="insight-recovery-copy">Continue watching subsequent windows for stable readings.</p>}<ul>{items.map((item, index) => <li key={`${group.id}-${index}`}>{item}</li>)}</ul></article>;
      })}{assessment.recommendations.length === 0 && <p className="insight-muted">No recommendations were returned by the backend for this assessment.</p>}</div>}
    </ExplainSection>

    <ExplainSection index="06" title="What are the limitations?" kicker="INTERPRETATION BOUNDARIES">
      <ul className="insight-limit-list">
        <li>A statistical deviation is not a confirmed physical motor fault or component diagnosis.</li>
        <li>The selected model reference is <b>01-Start 3V</b>; normal 5V operation was flagged in validation because it differs from that 3V reference.</li>
        <li>Synthetic simulation scenarios demonstrate software behavior. They are not physically validated motor faults.</li>
        <li>The dataset has no independent ground-truth fault labels, so classification accuracy claims such as precision or recall are not established.</li>
      </ul>
      {technical && assessment && <p className="insight-technical-limit">Assessment category: {assessment.provisional_category} · interpretation: {assessment.alert_interpretation} · escalation: {assessment.actionable_escalation ? "backend marked actionable" : "backend did not mark actionable"}</p>}
    </ExplainSection>
  </section>;
}

function friendlyRegime(regime: string | null) {
  if (regime === "3V_REGIME") return "3V operating condition";
  if (regime === "5V_REGIME") return "5V operating condition";
  if (regime === "LOW_OR_ZERO_POWER") return "Low or no power";
  if (regime === "UNKNOWN_OR_TRANSITION_REGIME") return "Transition or unclassified condition";
  return regime ?? "Not supplied";
}

function ExplainSection({ index, title, kicker, children }: { index: string; title: string; kicker: string; children: ReactNode }) {
  return <section className="insight-section"><header className="insight-section-title"><span className="insight-index" aria-hidden="true">{index}</span><div><span className="section-kicker">{kicker}</span><h4>{title}</h4></div></header>{children}</section>;
}

function EvidenceList({ title, note, items, technical }: { title: string; note: string; items: AssessmentResponse["vibration_deviations"] | AssessmentResponse["operating_context_changes"]; technical: boolean }) {
  return <article className="evidence-card"><h5>{title}</h5><p>{note}</p>{items.length ? <ul>{items.map((item) => <li key={item.feature}><div><strong>{technical ? item.feature : item.feature.replace(/_/g, " ")}</strong><small>{technical ? `${item.direction}${"feature_space" in item ? ` · ${item.feature_space}` : ` · ${item.unit}`}` : item.direction}</small></div>{technical && <span>z = {item.robust_z >= 0 ? "+" : ""}{item.robust_z.toFixed(3)}</span>}</li>)}</ul> : <p className="insight-muted">No deviations returned for this assessment.</p>}</article>;
}
