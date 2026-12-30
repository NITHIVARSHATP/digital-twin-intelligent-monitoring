import type { AssessmentResponse } from "../../types/motorTwin";

interface Props {
  streamId: string | null;
  assessment: AssessmentResponse | null;
  technical: boolean;
  onOpenSimulation?: () => void;
}

const featureLabels: Record<string, string> = {
  vibration_rms: "Overall vibration",
  vibration_peak_abs: "Largest vibration peaks",
  vibration_crest_factor: "Peak size compared with overall vibration",
  vibration_dominant_frequency_hz: "Main vibration frequency",
  vibration_band_power_0_4000_hz: "Vibration in the 0–4 kHz range",
  vibration_band_power_4000_8000_hz: "Vibration in the 4–8 kHz range",
  vibration_band_power_8000_16000_hz: "Vibration in the 8–16 kHz range",
  vibration_band_power_16000_25600_hz: "Vibration in the 16–25.6 kHz range",
};

export function ExplainableInsights({ assessment, technical, onOpenSimulation }: Props) {
  const persistent = assessment?.persistence.alert_active ?? false;
  const anomalous = assessment?.is_anomalous ?? false;
  const differences = assessment?.vibration_deviations ?? [];
  const status = !assessment ? "No reading available" : persistent ? "Repeated deviation" : anomalous ? "Current deviation" : "Within reference";
  const explanation = !assessment
    ? "An explanation appears when a stream sends a new assessment."
    : persistent
      ? "The system saw unusual vibration readings repeatedly. This met the rule for keeping an alert active."
      : anomalous
        ? "The latest reading differs from the reference. The system has not activated a persistent alert."
        : "The latest reading is within the model’s reference behaviour. No persistent alert is active.";

  return <section className="insight-story" aria-label="Explanation of the current assessment">
    <header className="insight-story-header">
      <div><span className="section-kicker">ASSESSMENT EXPLAINER</span><h3>Understanding the result</h3><p>Follow the reasoning behind the latest assessment.</p></div>
      <span className={`insight-result ${!assessment ? "insight-result-empty" : persistent ? "insight-result-alert" : anomalous ? "insight-result-watch" : "insight-result-normal"}`}>{status}</span>
    </header>
    {!assessment ? <div className="insight-story-empty"><h4>Start with a reading</h4><p>Select an active stream above or start a simulation to see how the system explains it.</p>{onOpenSimulation && <button className="insight-start-button" onClick={onOpenSimulation}>Open Simulation Lab →</button>}</div> : <>
      <ol className="insight-story-steps">
        <li><span className="insight-step-number" aria-hidden="true">01</span><div><h4>What did the system notice?</h4><p>{explanation}</p></div></li>
        <li><span className="insight-step-number" aria-hidden="true">02</span><div><h4>What was compared?</h4><p>The model compares vibration patterns with its 3 V reference. A change in operating voltage can also change the readings.</p>
          {(anomalous || persistent) && differences.length > 0 && <ul className="insight-story-evidence">{differences.slice(0, technical ? 4 : 2).map((item) => <li key={item.feature}>
            <span>{featureLabels[item.feature] ?? (technical ? item.feature : "Vibration measurement")}</span>
            <strong>{technical ? item.direction : item.direction.startsWith("Above") ? "Higher than reference" : item.direction.startsWith("Below") ? "Lower than reference" : "At reference level"}</strong>
          </li>)}</ul>}
        </div></li>
        <li><span className="insight-step-number" aria-hidden="true">03</span><div><h4>What does it mean?</h4><p>{persistent || anomalous ? "The readings deserve attention. Check whether speed, supply voltage or load has changed. If the difference continues, follow your site’s safe inspection procedure or contact maintenance." : "Continue routine monitoring. The current assessment does not call for an anomaly-based alert."}</p></div></li>
      </ol>
      <div className="insight-story-note"><strong>Keep in mind</strong><p>An unusual vibration pattern does not identify a broken motor part.</p>
        {assessment.data_mode === "synthetic_controlled" && <p>This stream is a software simulation, not a physical motor measurement.</p>}
        {assessment.data_mode === "historical_fair" && <p>These readings come from a recorded motor dataset.</p>}
      </div>
      {technical && <div className="insight-story-technical"><h4>Assessment details</h4><p>{assessment.plain_english_summary}</p><dl><div><dt>Decision score</dt><dd>{assessment.normality_score}</dd></div><div><dt>Threshold</dt><dd>{assessment.threshold}</dd></div><div><dt>Persistence state</dt><dd>{assessment.persistence.persistence_state}</dd></div><div><dt>Stream</dt><dd>{assessment.stream_id}</dd></div></dl></div>}
    </>}
  </section>;
}
