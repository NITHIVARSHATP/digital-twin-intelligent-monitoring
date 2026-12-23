import { mapAssessmentToVisualState } from "../../utils/twinStateMapper";
import type { AssessmentResponse, SessionStateResponse, StreamLifecycleState } from "../../types/motorTwin";
import { ExplanationPanel } from "./ExplanationPanel";
import { MotorSchematicSVG } from "./MotorSchematicSVG";
import { ProvenanceBadge } from "./ProvenanceBadge";
import { TelemetryCards } from "./TelemetryCards";

interface MotorDigitalTwinProps {
  lifecycleState: StreamLifecycleState;
  selectedStream: SessionStateResponse | null;
  assessment: AssessmentResponse | null;
  errorMessage: string | null;
  technical: boolean;
  visualAnimationPaused: boolean;
  onToggleVisualAnimation: () => void;
}

const LIFECYCLE_LABELS: Record<StreamLifecycleState, { text: string; tone: string }> = {
  INITIAL_LOADING: { text: "Connecting to backend...", tone: "badge-muted" },
  BACKEND_UNAVAILABLE: { text: "Backend Unavailable", tone: "badge-danger" },
  NO_STREAM_SELECTED: { text: "No Stream Selected", tone: "badge-muted" },
  STREAM_EMPTY: { text: "Stream Active · Awaiting First Window", tone: "badge-warn" },
  STREAM_ACTIVE_RECEIVING: { text: "Stream Active · Receiving Windows", tone: "badge-ok" },
  STREAM_ACTIVE_STALE: {
    text: "No New Telemetry (>3s) · Source May Be Idle, Paused, or Stalled",
    tone: "badge-warn",
  },
  STREAM_CLOSED: { text: "Backend Stream Closed", tone: "badge-muted" },
  STREAM_RESET: { text: "Stream Reset · Awaiting New Windows", tone: "badge-warn" },
  INVALID_DATA: { text: "Invalid Telemetry Payload (422)", tone: "badge-danger" },
  ASSESSMENT_ERROR: { text: "Backend Assessment Error", tone: "badge-danger" },
};

export function MotorDigitalTwin({
  lifecycleState,
  selectedStream,
  assessment,
  errorMessage,
  technical,
  visualAnimationPaused,
  onToggleVisualAnimation,
}: MotorDigitalTwinProps) {
  const lifecycleBadge = LIFECYCLE_LABELS[lifecycleState];
  const visual = assessment ? mapAssessmentToVisualState(assessment) : null;

  const shouldAnimate =
    lifecycleState === "STREAM_ACTIVE_RECEIVING" || lifecycleState === "STREAM_CLOSED";
  const isStale = lifecycleState === "STREAM_ACTIVE_STALE";

  const rpm = assessment?.telemetry?.speed_rpm ?? assessment?.operating_regime.speed_rpm ?? 0;
  const voltage = assessment?.telemetry?.Voltage ?? assessment?.operating_regime.voltage_v ?? null;
  const current = assessment?.telemetry?.Current ?? assessment?.operating_regime.current_a ?? null;
  const tempMot = assessment?.telemetry?.temp_mot ?? null;
  const vibRms = assessment?.telemetry?.vibration_rms ?? null;

  return (
    <div className="twin-container" data-testid="motor-digital-twin">
      {/* Top Status Strip */}
      <div className="twin-status-bar">
        <div className="twin-status-left">
          <span className={`lifecycle-pill ${lifecycleBadge.tone}`} data-testid="lifecycle-badge">
            {lifecycleBadge.text}
          </span>
          {visual && (
            <span
              className="visual-state-pill"
              style={{
                color: visual.accentColor,
                backgroundColor: visual.badgeBg,
                borderColor: visual.badgeBorder,
              }}
              data-testid="visual-state-badge"
            >
              {visual.label}
            </span>
          )}
          {assessment && (
            <span className="regime-pill" data-testid="regime-badge">
              {technical
                ? `Regime: ${assessment.operating_regime.regime}`
                : `Operating condition: ${assessment.operating_regime.regime.replace(/_/g, " ").toLowerCase()}`}
            </span>
          )}
        </div>

        <div className="twin-status-right">
          <button
            type="button"
            className="btn-secondary"
            onClick={onToggleVisualAnimation}
            data-testid="toggle-local-anim-btn"
            aria-label={visualAnimationPaused ? "Resume motor illustration animation" : "Pause motor illustration animation"}
          >
            {visualAnimationPaused ? "Resume animation" : "Pause animation"}
          </button>
        </div>
      </div>

      {visualAnimationPaused && (
        <div className="banner banner-info" role="status">
          Visual Animation Paused (Local UI Only) — backend stream state is unaffected.
        </div>
      )}

      {visual?.recoveryProgressText && (
        <div className="banner banner-info" role="status" data-testid="recovery-banner">
          Recovery in progress: {visual.recoveryProgressText}
        </div>
      )}

      {visual?.isRegimeShifted5V && (
        <div className="banner banner-regime" role="status" data-testid="regime-5v-banner">
          5V Operating Regime Active: statistical deviation is measured against the 01-Start 3V baseline
          and does not confirm motor damage. Compare against a 5V reference before maintenance escalation.
        </div>
      )}

      {errorMessage && (
        <div className="banner banner-error" role="alert" data-testid="error-banner">
          {errorMessage}
        </div>
      )}

      {/* Centerpiece Virtual Motor */}
      <section className="panel-card motor-centerpiece">
        <div className="panel-header">
          <h2>Motor visualization</h2>
          <span className="panel-sub mono">
            {selectedStream && technical
              ? `Stream: ${selectedStream.stream_id} · Windows: ${selectedStream.windows_processed}`
              : selectedStream ? "Selected stream visualization" : "Select or start a data stream"}
          </span>
        </div>

        <MotorSchematicSVG
          rpm={rpm}
          voltage={voltage}
          current={current}
          tempMot={tempMot}
          vibrationRms={vibRms}
          regime={assessment?.operating_regime.regime ?? "NO_DATA"}
          accentColor={visual?.accentColor ?? "#64748B"}
          visualStateLabel={visual?.label ?? lifecycleBadge.text}
          shouldAnimate={shouldAnimate && lifecycleState !== "STREAM_CLOSED"}
          isStale={isStale}
          localPaused={visualAnimationPaused}
        />
        <p className="motor-calibration-note">Illustrative schematic geometry; the drawing is not a calibrated physical model.</p>
      </section>

      {assessment && (
        <>
          <ProvenanceBadge assessment={assessment} technical={technical} />
          <TelemetryCards assessment={assessment} technical={technical} />
          <ExplanationPanel assessment={assessment} technical={technical} />
        </>
      )}
    </div>
  );
}
