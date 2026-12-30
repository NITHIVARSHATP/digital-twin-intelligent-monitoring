/**
 * Polls the Phase 9 FastAPI backend for stream discovery, lifecycle, and
 * latest assessment without inferring PAUSED from unchanged telemetry.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { MotorApiClient, MotorApiError, defaultMotorApi } from "../services/motorApi";
import type {
  AssessmentResponse,
  SessionStateResponse,
  StreamLifecycleState,
} from "../types/motorTwin";

export interface UseMotorStreamResult {
  lifecycleState: StreamLifecycleState;
  streams: SessionStateResponse[];
  selectedStream: SessionStateResponse | null;
  assessment: AssessmentResponse | null;
  errorMessage: string | null;
  lastUpdatedAtMs: number | null;
  visualAnimationPaused: boolean;
  setVisualAnimationPaused: (paused: boolean) => void;
  refreshNow: () => Promise<void>;
}

export function useMotorStream(
  streamId: string | null,
  apiClient: MotorApiClient = defaultMotorApi,
  pollIntervalMs = 250,
  staleThresholdMs = 3000,
): UseMotorStreamResult {
  const [lifecycleState, setLifecycleState] = useState<StreamLifecycleState>("INITIAL_LOADING");
  const [streams, setStreams] = useState<SessionStateResponse[]>([]);
  const [selectedStream, setSelectedStream] = useState<SessionStateResponse | null>(null);
  const [assessment, setAssessment] = useState<AssessmentResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastUpdatedAtMs, setLastUpdatedAtMs] = useState<number | null>(null);
  const [visualAnimationPaused, setVisualAnimationPaused] = useState<boolean>(false);

  const lastWindowCountRef = useRef<number>(0);
  const lastAdvanceAtRef = useRef<number>(Date.now());
  const hadNonZeroWindowsRef = useRef<boolean>(false);
  const pollGenerationRef = useRef<number>(0);

  const poll = useCallback(async (generation: number) => {
    const isCurrent = () => generation === pollGenerationRef.current;
    try {
      const readiness = await apiClient.getReady();
      if (!isCurrent()) return;
      if (!readiness.ready) {
        setLifecycleState("BACKEND_UNAVAILABLE");
        setErrorMessage(readiness.detail || "Assessment model is not ready.");
        return;
      }

      const streamList = await apiClient.listStreams();
      if (!isCurrent()) return;
      setStreams(streamList);

      if (!streamId) {
        setSelectedStream(null);
        setAssessment(null);
        setErrorMessage(null);
        setLifecycleState("NO_STREAM_SELECTED");
        return;
      }

      const streamMeta = await apiClient.getStream(streamId);
      if (!isCurrent()) return;
      setSelectedStream(streamMeta);

      // A closed stream has no current telemetry. Do not present its final
      // assessment as a live condition after the producer has stopped.
      if (streamMeta.status === "closed") {
        setAssessment(null);
        setLastUpdatedAtMs(null);
        setErrorMessage(null);
        setLifecycleState("STREAM_CLOSED");
        return;
      }

      if (streamMeta.windows_processed > 0) {
        hadNonZeroWindowsRef.current = true;
      }

      if (streamMeta.windows_processed === 0) {
        setAssessment(null);
        setErrorMessage(null);
        setLifecycleState(
          hadNonZeroWindowsRef.current
              ? "STREAM_RESET"
              : "STREAM_EMPTY",
        );
        lastWindowCountRef.current = 0;
        return;
      }

      const statusRes = await apiClient.getMotorStatus(streamId);
      if (!isCurrent()) return;
      if (statusRes.stream_status === "closed") {
        setAssessment(null);
        setLastUpdatedAtMs(null);
        setErrorMessage(null);
        setLifecycleState("STREAM_CLOSED");
        return;
      }
      setAssessment(statusRes.assessment);
      setErrorMessage(null);

      const now = Date.now();
      if (streamMeta.windows_processed !== lastWindowCountRef.current) {
        lastWindowCountRef.current = streamMeta.windows_processed;
        lastAdvanceAtRef.current = now;
        setLastUpdatedAtMs(now);
      }

      if (now - lastAdvanceAtRef.current > staleThresholdMs) {
        setLifecycleState("STREAM_ACTIVE_STALE");
      } else {
        setLifecycleState("STREAM_ACTIVE_RECEIVING");
      }
    } catch (err) {
      if (!isCurrent()) return;
      if (err instanceof MotorApiError) {
        if (err.statusCode === null || err.statusCode === 503) {
          setLifecycleState("BACKEND_UNAVAILABLE");
        } else if (err.statusCode === 422) {
          setLifecycleState("INVALID_DATA");
        } else if (err.statusCode === 404) {
          setLifecycleState(streamId ? "STREAM_EMPTY" : "NO_STREAM_SELECTED");
        } else {
          setLifecycleState("ASSESSMENT_ERROR");
        }
        setErrorMessage(err.message);
      } else {
        setLifecycleState("BACKEND_UNAVAILABLE");
        setErrorMessage("Unexpected error polling backend.");
      }
    }
  }, [apiClient, staleThresholdMs, streamId]);

  useEffect(() => {
    const generation = ++pollGenerationRef.current;
    lastWindowCountRef.current = 0;
    lastAdvanceAtRef.current = Date.now();
    hadNonZeroWindowsRef.current = false;
    setSelectedStream(null);
    setAssessment(null);
    setErrorMessage(null);
    setLastUpdatedAtMs(null);
    setLifecycleState("INITIAL_LOADING");
    void poll(generation);
    const timer = window.setInterval(() => {
      void poll(generation);
    }, pollIntervalMs);
    return () => {
      window.clearInterval(timer);
      if (pollGenerationRef.current === generation) pollGenerationRef.current += 1;
    };
  }, [poll, pollIntervalMs]);

  const refreshNow = useCallback(() => poll(pollGenerationRef.current), [poll]);
  const currentSelectedStream = selectedStream?.stream_id === streamId ? selectedStream : null;
  const currentAssessment = assessment?.stream_id === streamId ? assessment : null;

  return {
    lifecycleState,
    streams,
    selectedStream: currentSelectedStream,
    assessment: currentAssessment,
    errorMessage,
    lastUpdatedAtMs,
    visualAnimationPaused,
    setVisualAnimationPaused,
    refreshNow,
  };
}
