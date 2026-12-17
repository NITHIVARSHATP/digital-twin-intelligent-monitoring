/**
 * Pure presentation mapping from Phase 8/9 backend assessment fields
 * to Digital Twin visual state, colors, and perceptual RPM rotation.
 *
 * Does NOT implement any independent anomaly detection or fault classification.
 */

import type { AssessmentResponse, TwinVisualState } from "../types/motorTwin";

export interface VisualStatePresentation {
  visualState: TwinVisualState;
  label: string;
  accentColor: string;
  badgeBg: string;
  badgeBorder: string;
  isRegimeShifted5V: boolean;
  recoveryProgressText: string | null;
}

export function mapAssessmentToVisualState(
  assessment: AssessmentResponse,
): VisualStatePresentation {
  const { persistence, alert_interpretation, operating_regime } = assessment;

  // Derive RECOVERY strictly from persistence.alert_active && consecutive_normal > 0
  if (persistence.alert_active && persistence.consecutive_normal > 0) {
    return {
      visualState: "RECOVERY",
      label: "RECOVERY TOWARD CLEARANCE",
      accentColor: "#0EA5E9",
      badgeBg: "rgba(14, 165, 233, 0.14)",
      badgeBorder: "rgba(14, 165, 233, 0.45)",
      isRegimeShifted5V: operating_regime.regime === "5V_REGIME",
      recoveryProgressText: `${persistence.consecutive_normal} / 3 normal windows toward clearance`,
    };
  }

  if (persistence.persistence_state === "PERSISTENT_ALERT_ACTIVE" || persistence.alert_active) {
    if (alert_interpretation === "PERSISTENT_DEVIATION_UNDER_5V_REGIME") {
      return {
        visualState: "PERSISTENT_ALERT_ACTIVE",
        label: "5V REGIME SHIFT VS 3V BASELINE",
        accentColor: "#38BDF8",
        badgeBg: "rgba(56, 189, 248, 0.14)",
        badgeBorder: "rgba(56, 189, 248, 0.5)",
        isRegimeShifted5V: true,
        recoveryProgressText: null,
      };
    }
    if (
      alert_interpretation === "LOW_POWER_OR_ACQUISITION_CHECK" ||
      operating_regime.regime === "LOW_OR_ZERO_POWER"
    ) {
      return {
        visualState: "PERSISTENT_ALERT_ACTIVE",
        label: "LOW / ZERO POWER CHECK",
        accentColor: "#94A3B8",
        badgeBg: "rgba(148, 163, 184, 0.15)",
        badgeBorder: "rgba(148, 163, 184, 0.45)",
        isRegimeShifted5V: false,
        recoveryProgressText: null,
      };
    }
    return {
      visualState: "PERSISTENT_ALERT_ACTIVE",
      label: "PERSISTENT DEVIATION ALERT",
      accentColor: "#EF4444",
      badgeBg: "rgba(239, 68, 68, 0.16)",
      badgeBorder: "rgba(239, 68, 68, 0.55)",
      isRegimeShifted5V: false,
      recoveryProgressText: null,
    };
  }

  if (persistence.persistence_state === "PERSISTENT_ALERT_CLEARED") {
    return {
      visualState: "PERSISTENT_ALERT_CLEARED",
      label: "PERSISTENT ALERT CLEARED",
      accentColor: "#14B8A6",
      badgeBg: "rgba(20, 184, 166, 0.14)",
      badgeBorder: "rgba(20, 184, 166, 0.45)",
      isRegimeShifted5V: operating_regime.regime === "5V_REGIME",
      recoveryProgressText: null,
    };
  }

  if (persistence.persistence_state === "TRANSIENT_DEVIATION") {
    return {
      visualState: "TRANSIENT_DEVIATION",
      label: "TRANSIENT DEVIATION",
      accentColor: "#F59E0B",
      badgeBg: "rgba(245, 158, 11, 0.15)",
      badgeBorder: "rgba(245, 158, 11, 0.5)",
      isRegimeShifted5V: operating_regime.regime === "5V_REGIME",
      recoveryProgressText: null,
    };
  }

  return {
    visualState: "NORMAL",
    label: "WITHIN 3V REFERENCE",
    accentColor: "#10B981",
    badgeBg: "rgba(16, 185, 129, 0.14)",
    badgeBorder: "rgba(16, 185, 129, 0.45)",
    isRegimeShifted5V: operating_regime.regime === "5V_REGIME",
    recoveryProgressText: null,
  };
}

/**
 * Maps motor RPM to perceptual angular velocity (deg/s) capped below
 * 60 Hz display aliasing (~1,080 deg/s = 3 rev/s), while preserving RPM=0 stop.
 */
export function mapRpmToVisualDegPerSec(
  rpm: number | null | undefined,
  shouldAnimate: boolean,
): number {
  if (!shouldAnimate || rpm == null || !Number.isFinite(rpm) || rpm <= 0) {
    return 0;
  }
  return Math.min(rpm * 0.12, 1080);
}
