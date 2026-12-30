/**
 * Interactive 2D Brushed DC Motor Schematic (Inline SVG).
 *
 * Component accuracy note:
 *  - Shaft rotation, rotor/armature motion, commutator + brush assembly,
 *    housing thermal indicator (temp_mot), and vibration overlay represent
 *    the brushed DC motor telemetry available in the recorded research dataset.
 *  - Stator field blocks, commutator segment count, and brush geometry are
 *    illustrative schematic representations (exact internal winding/pole
 *    geometry is not specified in the dataset documentation).
 */

import { useEffect, useRef, useState } from "react";
import { mapRpmToVisualDegPerSec } from "../../utils/twinStateMapper";

interface MotorSchematicSVGProps {
  rpm: number | null | undefined;
  voltage: number | null | undefined;
  current: number | null | undefined;
  tempMot: number | null | undefined;
  vibrationRms: number | null | undefined;
  regime: string;
  accentColor: string;
  persistentAlert?: boolean;
  tone?: "alert" | "watch" | "normal" | "neutral";
  visualStateLabel: string;
  shouldAnimate: boolean;
  isStale: boolean;
  localPaused: boolean;
}

export function MotorSchematicSVG({
  rpm,
  voltage,
  current,
  tempMot,
  vibrationRms,
  regime,
  accentColor,
  persistentAlert = false,
  tone = "neutral",
  visualStateLabel,
  shouldAnimate,
  isStale,
  localPaused,
}: MotorSchematicSVGProps) {
  const rotorGroupRef = useRef<SVGGElement | null>(null);
  const endShaftMarkerRef = useRef<SVGGElement | null>(null);
  const angleRef = useRef<number>(0);
  const [hoveredPart, setHoveredPart] = useState<string | null>(null);

  const degPerSec = mapRpmToVisualDegPerSec(rpm, shouldAnimate && !isStale && !localPaused);
  const degPerSecRef = useRef<number>(degPerSec);
  degPerSecRef.current = degPerSec;

  useEffect(() => {
    let rafId = 0;
    let lastTs: number | null = null;

    const tick = (ts: number) => {
      if (lastTs !== null) {
        const dt = Math.min((ts - lastTs) / 1000, 0.1);
        if (degPerSecRef.current > 0) {
          angleRef.current = (angleRef.current + degPerSecRef.current * dt) % 360;
          if (rotorGroupRef.current) {
            rotorGroupRef.current.setAttribute(
              "transform",
              `rotate(${angleRef.current.toFixed(2)} 250 135)`,
            );
          }
          if (endShaftMarkerRef.current) {
            endShaftMarkerRef.current.setAttribute(
              "transform",
              `rotate(${angleRef.current.toFixed(2)} 475 135)`,
            );
          }
        }
      }
      lastTs = ts;
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, []);

  const isLowPower = regime === "LOW_OR_ZERO_POWER";
  const statorStroke = isLowPower ? "#475569" : accentColor;
  const vibVal = vibrationRms ?? 0;
  const showVibWaves = shouldAnimate && !isStale && vibVal > 1.5;

  const partDescriptions: Record<string, string> = {
    housing: `Motor Housing — Surface temp: ${tempMot != null ? tempMot.toFixed(1) + " °C" : "N/A"}`,
    stator: "Illustrative Stator Field Representation (internal winding geometry is not specified in the dataset documentation)",
    armature: `Rotor / Armature Core — Speed: ${rpm != null ? rpm.toFixed(0) + " RPM" : "N/A"}`,
    commutator: "Illustrative Segmented Commutator & Carbon Brushes (brushed DC architecture)",
    shaft: `Drive Shaft & End-View Rotation Indicator (${degPerSec > 0 ? "Rotating" : "Stationary"})`,
  };

  return (
    <div className={`schematic-wrapper${persistentAlert ? " schematic-alert" : ""}`}>
      {persistentAlert && <div className="schematic-alert-label" role="status"><span aria-hidden="true">⚠</span> Persistent deviation active</div>}
      <svg
        viewBox="0 0 560 280"
        className={`motor-svg motor-svg-${tone}`}
        role="img"
        aria-label={`2D Brushed DC Motor Digital Twin: ${visualStateLabel}`}
        data-testid="motor-schematic-svg"
      >
        <defs>
          <linearGradient id="housingGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#1E293B" />
            <stop offset="50%" stopColor="#0F172A" />
            <stop offset="100%" stopColor="#1E293B" />
          </linearGradient>
          <linearGradient id="shaftGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#94A3B8" />
            <stop offset="50%" stopColor="#E2E8F0" />
            <stop offset="100%" stopColor="#64748B" />
          </linearGradient>
          <linearGradient id="copperGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#B45309" />
            <stop offset="50%" stopColor="#F59E0B" />
            <stop offset="100%" stopColor="#B45309" />
          </linearGradient>
        </defs>

        {/* Mounting Base */}
        <rect x="75" y="218" width="290" height="16" rx="4" fill="#334155" stroke="#475569" strokeWidth="1.5" />
        <rect x="95" y="226" width="26" height="10" rx="2" fill="#1E293B" />
        <rect x="319" y="226" width="26" height="10" rx="2" fill="#1E293B" />

        {/* Motor Housing / Body */}
        <g
          onMouseEnter={() => setHoveredPart("housing")}
          onMouseLeave={() => setHoveredPart(null)}
          style={{ cursor: "pointer" }}
        >
          <rect
            x="80"
            y="52"
            width="280"
            height="166"
            rx="20"
            fill="url(#housingGrad)"
            stroke={accentColor}
            strokeWidth="2.5"
          />
          {/* Cooling fins */}
          {[110, 138, 166, 194, 222, 250, 278, 306].map((fx) => (
            <line key={fx} x1={fx} y1="52" x2={fx} y2="38" stroke="#475569" strokeWidth="3" strokeLinecap="round" />
          ))}
          <text x="140" y="72" fill="#94A3B8" fontSize="9" fontWeight="700">
            HOUSING · {tempMot != null ? `${tempMot.toFixed(1)} °C` : "-- °C"}
          </text>
        </g>

        {/* Illustrative Stator Field Representation */}
        <g
          onMouseEnter={() => setHoveredPart("stator")}
          onMouseLeave={() => setHoveredPart(null)}
          style={{ cursor: "pointer" }}
        >
          <rect
            x="145"
            y="78"
            width="150"
            height="20"
            rx="5"
            fill="rgba(30, 41, 59, 0.9)"
            stroke={statorStroke}
            strokeWidth="1.8"
            strokeDasharray="4 2"
          />
          <rect
            x="145"
            y="172"
            width="150"
            height="20"
            rx="5"
            fill="rgba(30, 41, 59, 0.9)"
            stroke={statorStroke}
            strokeWidth="1.8"
            strokeDasharray="4 2"
          />
          <text x="220" y="91" fill="#CBD5E1" fontSize="8" fontWeight="700" textAnchor="middle">
            STATOR FIELD (ILLUSTRATIVE)
          </text>
        </g>

        {/* Drive Shaft */}
        <g
          onMouseEnter={() => setHoveredPart("shaft")}
          onMouseLeave={() => setHoveredPart(null)}
          style={{ cursor: "pointer" }}
        >
          <rect x="42" y="127" width="380" height="16" rx="3" fill="url(#shaftGrad)" stroke="#475569" strokeWidth="1.2" />
          {/* Shaft bearings */}
          <circle cx="105" cy="135" r="14" fill="#0F172A" stroke="#64748B" strokeWidth="2.5" />
          <circle cx="105" cy="135" r="5" fill="#94A3B8" />
          <circle cx="335" cy="135" r="14" fill="#0F172A" stroke="#64748B" strokeWidth="2.5" />
          <circle cx="335" cy="135" r="5" fill="#94A3B8" />
        </g>

        {/* Rotating Rotor / Armature + Commutator Cross-Section Indicator */}
        <g
          onMouseEnter={() => setHoveredPart("armature")}
          onMouseLeave={() => setHoveredPart(null)}
          style={{ cursor: "pointer" }}
        >
          <rect x="155" y="106" width="120" height="58" rx="8" fill="#1E293B" stroke="#38BDF8" strokeWidth="2" />
          <g ref={rotorGroupRef} transform="rotate(0 250 135)">
            <circle cx="250" cy="135" r="24" fill="#0F172A" stroke={accentColor} strokeWidth="2" />
            <line x1="250" y1="112" x2="250" y2="158" stroke="#38BDF8" strokeWidth="2.8" strokeLinecap="round" />
            <line x1="227" y1="135" x2="273" y2="135" stroke="#94A3B8" strokeWidth="2" strokeLinecap="round" />
            <circle cx="250" cy="117" r="3.5" fill={accentColor} />
          </g>
          <text x="190" y="138" fill="#E2E8F0" fontSize="8" fontWeight="700" textAnchor="middle">
            ARMATURE
          </text>
        </g>

        {/* Segmented Commutator & Brushes (Illustrative) */}
        <g
          onMouseEnter={() => setHoveredPart("commutator")}
          onMouseLeave={() => setHoveredPart(null)}
          style={{ cursor: "pointer" }}
        >
          <rect x="282" y="116" width="32" height="38" rx="4" fill="url(#copperGrad)" stroke="#D97706" strokeWidth="1.5" />
          <line x1="282" y1="128" x2="314" y2="128" stroke="#78350F" strokeWidth="1.2" />
          <line x1="282" y1="142" x2="314" y2="142" stroke="#78350F" strokeWidth="1.2" />
          {/* Top & Bottom Carbon Brushes */}
          <rect x="291" y="102" width="14" height="14" rx="2" fill="#475569" stroke="#CBD5E1" strokeWidth="1" />
          <rect x="291" y="154" width="14" height="14" rx="2" fill="#475569" stroke="#CBD5E1" strokeWidth="1" />
          <text x="298" y="182" fill="#CBD5E1" fontSize="7.5" fontWeight="700" textAnchor="middle">
            COMMUTATOR &amp; BRUSHES
          </text>
        </g>

        {/* End-View Shaft Rotation Indicator */}
        <g
          onMouseEnter={() => setHoveredPart("shaft")}
          onMouseLeave={() => setHoveredPart(null)}
          style={{ cursor: "pointer" }}
        >
          <circle cx="475" cy="135" r="46" fill="#0F172A" stroke="#334155" strokeWidth="2" />
          <circle cx="475" cy="135" r="38" fill="none" stroke={accentColor} strokeWidth="2" strokeDasharray="6 4" />
          <g ref={endShaftMarkerRef} transform="rotate(0 475 135)">
            <circle cx="475" cy="135" r="18" fill="#1E293B" stroke="#94A3B8" strokeWidth="2" />
            <line x1="475" y1="135" x2="475" y2="101" stroke={accentColor} strokeWidth="3.5" strokeLinecap="round" />
            <circle cx="475" cy="101" r="4.5" fill={accentColor} />
          </g>
          <text x="475" y="198" fill="#E2E8F0" fontSize="10" fontWeight="800" textAnchor="middle" className="mono">
            {rpm != null ? `${rpm.toFixed(0)} RPM` : "-- RPM"}
          </text>
          <text x="475" y="211" fill="#94A3B8" fontSize="7.5" textAnchor="middle">
            {degPerSec > 0 ? "SHAFT ROTATING (SCALED)" : localPaused ? "LOCAL VIEW PAUSED" : isStale ? "STALE TELEMETRY" : "SHAFT STOPPED"}
          </text>
        </g>

        {/* Subtle Vibration Indicator Waves */}
        {showVibWaves && (
          <g stroke={accentColor} fill="none" strokeWidth="1.5" opacity="0.75">
            <path d="M 65 110 Q 57 135 65 160" />
            <path d="M 55 102 Q 45 135 55 168" />
          </g>
        )}

        {/* Electrical Input Summary Footer */}
        <text x="220" y="260" fill="#94A3B8" fontSize="9" textAnchor="middle" className="mono">
          INPUT: {voltage != null ? `${voltage.toFixed(2)} V` : "-- V"} · {current != null ? `${current.toFixed(2)} A` : "-- A"} · REGIME: {regime}
        </text>
      </svg>

      <div className="schematic-caption">
        <span>
          {hoveredPart
            ? partDescriptions[hoveredPart]
            : "Hover over housing, stator, armature, commutator, or shaft to inspect component mapping."}
        </span>
        <span className="schematic-disclaimer">
          Stator poles &amp; commutator geometry are illustrative; rotation speed is perceptually scaled to prevent display aliasing.
        </span>
      </div>
    </div>
  );
}
