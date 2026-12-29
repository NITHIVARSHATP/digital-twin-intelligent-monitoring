import type { AssessmentResponse } from "../../types/motorTwin";

interface Props { streamId: string | null; assessment: AssessmentResponse | null; technical: boolean; }

const featureLabels: Record<string, string> = {
  vibration_rms: "Vibration RMS",
  vibration_peak_abs: "Peak vibration",
  crest_factor: "Crest factor",
  dominant_frequency_hz: "Dominant frequency",
  band_power_0_4khz: "0–4 kHz band power",
  band_power_4_8khz: "4–8 kHz band power",
  band_power_8_16khz: "8–16 kHz band power",
  band_power_16_25_6khz: "16–25.6 kHz band power",
};

export function ExplainableInsights({ assessment, technical }: Props) {
  const persistent = assessment?.persistence.alert_active ?? false;
  const anomalous = assessment?.is_anomalous ?? false;
  const explanation = !assessment
    ? "Waiting for a backend assessment from the selected stream."
    : persistent
      ? "Several vibration readings have looked different from the reference pattern. The alert was raised because the backend saw a repeated pattern, not just one unusual reading."
      : anomalous
        ? "This vibration reading looks different from the reference pattern. One unusual reading alone has not activated a persistent alert."
        : "The latest vibration reading is consistent with the reference pattern learned by the system. No persistent alert is active.";
  const shiftedFeatures = assessment?.vibration_deviations ?? [];
  const voltage = assessment?.telemetry?.Voltage;
  const speed = assessment?.telemetry?.speed_rpm;

  return <section className="insights-workspace minimal-insights">
    <section className="insight-section current-condition-section" aria-labelledby="current-condition-title">
      <header className="insight-section-title"><div><span className="section-kicker">LATEST BACKEND ASSESSMENT</span><h3 id="current-condition-title">Current Condition</h3></div></header>
      <div className={`current-condition-live ${persistent ? "current-condition-alert" : anomalous ? "current-condition-deviation" : "current-condition-normal"}`} role="status" aria-live="polite">
        <span className="current-condition-icon" aria-hidden="true">{persistent ? "!" : anomalous ? "△" : assessment ? "✓" : "·"}</span>
        <div><h4>{persistent ? "Persistent Anomaly Alert" : anomalous ? "Vibration Difference Observed" : assessment ? "Normal Operation" : "Waiting for Assessment"}</h4><p>{explanation}</p></div>
      </div>
      {technical && assessment?.plain_english_summary && <p className="current-condition-backend-detail"><strong>Backend assessment:</strong> {assessment.plain_english_summary}</p>}
      {assessment && anomalous && shiftedFeatures.length > 0 && <div className="insight-evidence-summary">
        <h4>Observed vibration differences</h4>
        <p>These are measurements the backend reports as shifted from the reference; they are evidence of statistical deviation, not identified causes.</p>
        <ul>{shiftedFeatures.slice(0, 4).map((item) => <li key={item.feature}>
          <span>{featureLabels[item.feature] ?? item.feature.replace(/_/g, " ")}</span>
          <span>{item.direction}</span>
        </li>)}</ul>
      </div>}
      {(voltage != null || speed != null) && <p className="current-condition-context">{voltage != null ? `Voltage ${voltage.toFixed(2)} V` : ""}{voltage != null && speed != null ? " · " : ""}{speed != null ? `Speed ${speed.toFixed(0)} rpm` : ""}</p>}
      <p className="current-condition-limit">A deviation from the learned reference does not independently confirm a physical motor fault.</p>
    </section>
  </section>;
}
