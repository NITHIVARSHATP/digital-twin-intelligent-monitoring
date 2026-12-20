import type { AssessmentResponse } from "../../types/motorTwin";

interface ProvenanceBadgeProps {
  assessment: AssessmentResponse;
  technical: boolean;
}

export function ProvenanceBadge({ assessment, technical }: ProvenanceBadgeProps) {
  const isHistorical = assessment.data_mode === "historical_fair";
  const isSynthetic = assessment.data_mode === "synthetic_controlled";

  const badgeClass = isHistorical
    ? "provenance-badge provenance-historical"
    : isSynthetic
      ? "provenance-badge provenance-synthetic"
      : "provenance-badge provenance-other";

  const title = isHistorical
    ? "HISTORICAL F.A.I.R. RECORDING"
    : isSynthetic
      ? "CONTROLLED SYNTHETIC SIMULATION"
      : `DATA MODE: ${assessment.data_mode.toUpperCase()}`;

  return (
    <div className={badgeClass} data-testid="provenance-badge">
      <div className="provenance-header">
        <span className="provenance-title">{title}</span>
        {technical && assessment.event_timestamp && (
          <span className="mono provenance-ts">{assessment.event_timestamp}</span>
        )}
      </div>
      <div className="provenance-meta">
        {isHistorical && technical && (
          <>
            <span>Phase: <strong>{assessment.phase ?? "N/A"}</strong></span>
            <span>Recording: <strong className="mono">{assessment.recording ?? "N/A"}</strong></span>
            <span>Window: <strong className="mono">#{assessment.window_index ?? "-"}</strong></span>
          </>
        )}
        {isSynthetic && technical && (
          <>
            <span>Scenario: <strong className="mono">{assessment.scenario_id ?? "synthetic"}</strong></span>
            <span>Step: <strong className="mono">#{assessment.window_index ?? "-"}</strong></span>
            <span className="provenance-note">Synthetic deviation profile (not a verified physical fault)</span>
          </>
        )}
        {isHistorical && !technical && <span>Recorded F.A.I.R. data</span>}
        {isSynthetic && !technical && <span className="provenance-note">Synthetic software data; not a physical measurement</span>}
      </div>
    </div>
  );
}
