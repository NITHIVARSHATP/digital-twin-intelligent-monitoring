import type { AssessmentResponse, TelemetrySnapshot } from "../../types/motorTwin";

interface TelemetryCardsProps {
  assessment: AssessmentResponse;
  technical: boolean;
}

interface ChannelDef {
  key: keyof TelemetrySnapshot;
  label: string;
  unit: string;
  unverified?: boolean;
  granularity: "100 ms window" | "Recording-level";
  digits: number;
}

const CHANNELS: ChannelDef[] = [
  { key: "speed_rpm", label: "Shaft Speed", unit: "RPM", granularity: "Recording-level", digits: 1 },
  { key: "Voltage", label: "Supply Voltage", unit: "V", granularity: "Recording-level", digits: 3 },
  { key: "Current", label: "Motor Current", unit: "A", granularity: "Recording-level", digits: 3 },
  { key: "temp_mot", label: "Motor Surface Temp", unit: "°C", granularity: "Recording-level", digits: 2 },
  { key: "temp_amb", label: "Ambient Temp", unit: "°C", granularity: "Recording-level", digits: 2 },
  { key: "vibration_rms", label: "Vibration RMS", unit: "raw (uncalibrated)", unverified: true, granularity: "100 ms window", digits: 4 },
  { key: "vibration_peak_abs", label: "Vibration Peak Abs", unit: "raw (uncalibrated)", unverified: true, granularity: "100 ms window", digits: 4 },
  { key: "vibration_crest_factor", label: "Crest Factor", unit: "ratio", granularity: "100 ms window", digits: 3 },
  { key: "vibration_dominant_frequency_hz", label: "Dominant Frequency", unit: "Hz", granularity: "100 ms window", digits: 1 },
  { key: "vibration_band_power_0_4000_hz", label: "Band Power 0–4 kHz", unit: "raw² (uncalibrated)", unverified: true, granularity: "100 ms window", digits: 4 },
  { key: "vibration_band_power_4000_8000_hz", label: "Band Power 4–8 kHz", unit: "raw² (uncalibrated)", unverified: true, granularity: "100 ms window", digits: 4 },
  { key: "vibration_band_power_8000_16000_hz", label: "Band Power 8–16 kHz", unit: "raw² (uncalibrated)", unverified: true, granularity: "100 ms window", digits: 4 },
  { key: "vibration_band_power_16000_25600_hz", label: "Band Power 16–25.6 kHz", unit: "raw² (uncalibrated)", unverified: true, granularity: "100 ms window", digits: 4 },
];

const SIMPLE_CHANNELS = CHANNELS.filter((channel) => ["speed_rpm", "Voltage", "vibration_rms", "vibration_peak_abs"].includes(channel.key));

export function TelemetryCards({ assessment, technical }: TelemetryCardsProps) {
  const t = assessment.telemetry;

  if (!technical) {
    return (
      <section className="panel-card" aria-label="Key telemetry readings" data-testid="twin-simple-telemetry">
        <div className="panel-header">
          <h3>Key telemetry</h3>
          <span className="panel-sub">Vibration values use stored, uncalibrated dataset units</span>
        </div>
        {!t ? <p className="muted-note">Telemetry snapshot unavailable for this record.</p> : (
          <div className="telemetry-grid twin-simple-grid">
            {SIMPLE_CHANNELS.map((channel) => (
              <div key={channel.key} className="telemetry-card">
                <div className="telemetry-card-top"><span className="telemetry-label">{channel.label}</span></div>
                <div className="telemetry-value mono">{t[channel.key].toFixed(channel.digits)}</div>
                <div className={`telemetry-unit ${channel.unverified ? "unit-unverified" : ""}`}>{channel.unit}</div>
              </div>
            ))}
          </div>
        )}
        <p className="twin-assessment-status">{assessment.persistence.alert_active ? "Persistent alert active" : assessment.is_anomalous ? "Transient deviation observed" : "Within reference baseline"}</p>
      </section>
    );
  }

  return (
    <section className="panel-card" aria-label="13-Feature Telemetry Panel" data-testid="twin-technical-telemetry">
      <div className="panel-header">
        <h3>13-Channel Motor Telemetry</h3>
        <span className="panel-sub">
          Vibration amplitude &amp; band powers remain in stored uncalibrated scale
        </span>
      </div>

      <div className="score-strip">
        <div className="score-pill">
          <span className="score-label">Normality Score (IF)</span>
          <span className="mono score-val">{assessment.normality_score.toFixed(4)}</span>
        </div>
        <div className="score-pill">
          <span className="score-label">3V Threshold (5th pct)</span>
          <span className="mono score-val">{assessment.threshold.toFixed(4)}</span>
        </div>
        <div className="score-pill">
          <span className="score-label">Score Margin</span>
          <span className="mono score-val" style={{ color: assessment.score_margin < 0 ? "#F87171" : "#34D399" }}>
            {assessment.score_margin >= 0 ? "+" : ""}
            {assessment.score_margin.toFixed(4)}
          </span>
        </div>
        <div className="score-pill">
          <span className="score-label">Statistical Flag</span>
          <span className="mono score-val">{assessment.is_anomalous ? "ANOMALOUS (-1)" : "IN-BASELINE (1)"}</span>
        </div>
      </div>

      {!t ? (
        <p className="muted-note">Telemetry snapshot unavailable for this record.</p>
      ) : (
        <div className="telemetry-grid" data-testid="telemetry-grid">
          {CHANNELS.map((ch) => (
            <div key={ch.key} className="telemetry-card">
              <div className="telemetry-card-top">
                <span className="telemetry-label">{ch.label}</span>
                <span className="telemetry-granularity">{ch.granularity}</span>
              </div>
              <div className="telemetry-value mono">
                {t[ch.key].toFixed(ch.digits)}
              </div>
              <div className={`telemetry-unit ${ch.unverified ? "unit-unverified" : ""}`}>
                {ch.unit}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
