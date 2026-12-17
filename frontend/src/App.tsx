import { useEffect, useState } from "react";
import { MotorDigitalTwin } from "./components/digital-twin";
import { useMotorStream } from "./hooks/useMotorStream";
import { defaultMotorApi } from "./services/motorApi";

export function App() {
  const [selectedStreamId, setSelectedStreamId] = useState<string | null>(null);
  const {
    lifecycleState,
    streams,
    selectedStream,
    assessment,
    errorMessage,
    visualAnimationPaused,
    setVisualAnimationPaused,
    refreshNow,
  } = useMotorStream(selectedStreamId, defaultMotorApi, 250, 3000);

  // Auto-select the first active stream when none is chosen yet
  useEffect(() => {
    if (!selectedStreamId && streams.length > 0) {
      const active = streams.find((s) => s.status === "active") ?? streams[0];
      setSelectedStreamId(active.stream_id);
    }
  }, [selectedStreamId, streams]);

  const handleResetStream = async () => {
    if (!selectedStreamId) return;
    try {
      await defaultMotorApi.resetStream(selectedStreamId);
      await refreshNow();
    } catch {
      await refreshNow();
    }
  };

  const handleCloseStream = async () => {
    if (!selectedStreamId) return;
    try {
      await defaultMotorApi.closeStream(selectedStreamId);
      await refreshNow();
    } catch {
      await refreshNow();
    }
  };

  return (
    <div className="app-shell">
      <header className="top-header">
        <div>
          <h1>F.A.I.R. Brushed DC Motor · Digital Twin Prototype</h1>
          <p className="header-sub">
            Phase 11 Reusable Digital Twin Verification Host · Software-Only Condition Monitoring
          </p>
        </div>

        <div className="stream-toolbar">
          <label htmlFor="stream-select" className="toolbar-label">
            Active Stream
          </label>
          <select
            id="stream-select"
            className="stream-select"
            value={selectedStreamId ?? ""}
            onChange={(e) => setSelectedStreamId(e.target.value || null)}
          >
            <option value="">-- Select Stream --</option>
            {streams.map((s) => (
              <option key={s.stream_id} value={s.stream_id}>
                {s.stream_id} ({s.data_mode} · {s.status} · {s.windows_processed}w)
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn-secondary"
            onClick={handleResetStream}
            disabled={!selectedStreamId || selectedStream?.status === "closed"}
          >
            Reset Stream
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={handleCloseStream}
            disabled={!selectedStreamId || selectedStream?.status === "closed"}
          >
            Close Stream
          </button>
        </div>
      </header>

      <main className="main-workspace">
        <MotorDigitalTwin
          lifecycleState={lifecycleState}
          selectedStream={selectedStream}
          assessment={assessment}
          errorMessage={errorMessage}
          visualAnimationPaused={visualAnimationPaused}
          onToggleVisualAnimation={() => setVisualAnimationPaused(!visualAnimationPaused)}
        />
      </main>
    </div>
  );
}

export default App;
