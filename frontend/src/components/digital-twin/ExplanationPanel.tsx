import type { AssessmentResponse } from "../../types/motorTwin";

interface ExplanationPanelProps {
  assessment: AssessmentResponse;
}

export function ExplanationPanel({ assessment }: ExplanationPanelProps) {
  return (
    <section className="panel-card" aria-label="Condition Explanations and Recommendations">
      <div className="panel-header">
        <h3>Condition Assessment &amp; Explainability</h3>
        <span className="panel-sub">
          Statistical deviations from 01-Start 3V reference (not confirmed fault diagnoses or RUL)
        </span>
      </div>

      <div className="summary-box">
        <div className="summary-badges">
          <span className="tag-pill">{assessment.provisional_category}</span>
          <span className="tag-pill">{assessment.alert_interpretation}</span>
          <span className="tag-pill">
            Escalation: {assessment.actionable_escalation ? "ACTIONABLE (3V)" : "NON-ESCALATING"}
          </span>
        </div>
        <p className="summary-text">{assessment.plain_english_summary}</p>
      </div>

      <div className="explanation-columns">
        <div>
          <h4 className="sub-heading">Top Vibration Deviations (Model log1p Space)</h4>
          <ul className="dev-list">
            {assessment.vibration_deviations.map((d) => (
              <li key={d.feature} className="dev-item">
                <div>
                  <span className="mono dev-feat">{d.feature}</span>
                  <span className="dev-dir">
                    {d.direction} ({d.feature_space})
                  </span>
                </div>
                <span className="mono dev-z">z = {d.robust_z.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <h4 className="sub-heading">Operating Context Changes (Original Units)</h4>
          <ul className="dev-list">
            {assessment.operating_context_changes.map((c) => (
              <li key={c.feature} className="dev-item">
                <div>
                  <span className="mono dev-feat">{c.feature}</span>
                  <span className="dev-dir">
                    {c.observed_value.toFixed(2)} {c.unit} ({c.direction})
                  </span>
                </div>
                <span className="mono dev-z">z = {c.robust_z.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="rec-box">
        <h4 className="sub-heading">Cautious Operational Recommendations</h4>
        <ul className="rec-list">
          {assessment.recommendations.map((rec, idx) => (
            <li key={idx}>{rec}</li>
          ))}
        </ul>
      </div>
    </section>
  );
}
