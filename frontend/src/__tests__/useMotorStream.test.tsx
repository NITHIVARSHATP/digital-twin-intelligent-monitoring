import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useMotorStream } from "../hooks/useMotorStream";
import type { MotorApiClient } from "../services/motorApi";
import type { AssessmentResponse, SessionStateResponse } from "../types/motorTwin";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function stream(streamId: string): SessionStateResponse {
  return {
    stream_id: streamId,
    data_mode: "historical_fair",
    status: "active",
    created_at: "2026-12-20T00:00:00Z",
    last_updated_at: "2026-12-20T00:00:01Z",
    windows_processed: 1,
    history_count: 1,
    alert_active: false,
    persistence_state: "NORMAL",
  };
}

function assessment(streamId: string): AssessmentResponse {
  return { stream_id: streamId } as AssessmentResponse;
}

function apiWithStreamRequest(
  getStream: (streamId: string) => Promise<SessionStateResponse>,
) {
  return {
    getReady: vi.fn().mockResolvedValue({ ready: true, environment: {}, detail: "ready" }),
    listStreams: vi.fn().mockResolvedValue([]),
    getStream: vi.fn(getStream),
    getMotorStatus: vi.fn(async (streamId: string) => ({ stream_id: streamId, stream_status: "active", assessment: assessment(streamId) })),
  } as unknown as MotorApiClient;
}

afterEach(() => vi.restoreAllMocks());

describe("useMotorStream stream switching", () => {
  it("ignores Stream A when its request resolves after Stream B", async () => {
    const streamA = deferred<SessionStateResponse>();
    const streamB = deferred<SessionStateResponse>();
    const api = apiWithStreamRequest((streamId) => streamId === "A" ? streamA.promise : streamB.promise);
    const { result, rerender } = renderHook(
      ({ streamId }) => useMotorStream(streamId, api, 60_000),
      { initialProps: { streamId: "A" } },
    );

    await waitFor(() => expect(api.getStream).toHaveBeenCalledWith("A"));
    rerender({ streamId: "B" });
    await waitFor(() => expect(api.getStream).toHaveBeenCalledWith("B"));

    await act(async () => { streamB.resolve(stream("B")); });
    await waitFor(() => expect(result.current.assessment?.stream_id).toBe("B"));
    expect(result.current.selectedStream?.stream_id).toBe("B");

    await act(async () => { streamA.resolve(stream("A")); });
    await act(async () => { await Promise.resolve(); });
    expect(result.current.selectedStream?.stream_id).toBe("B");
    expect(result.current.assessment?.stream_id).toBe("B");
    expect(api.getMotorStatus).toHaveBeenCalledTimes(1);
    expect(api.getMotorStatus).toHaveBeenCalledWith("B");
  });

  it("invalidates an in-flight request and clears polling on unmount", async () => {
    const pendingStream = deferred<SessionStateResponse>();
    const api = apiWithStreamRequest(() => pendingStream.promise);
    const clearIntervalSpy = vi.spyOn(window, "clearInterval");
    const { unmount } = renderHook(() => useMotorStream("A", api, 15));

    await waitFor(() => expect(api.getStream).toHaveBeenCalledWith("A"));
    const readinessCallsAtUnmount = vi.mocked(api.getReady).mock.calls.length;
    unmount();
    expect(clearIntervalSpy).toHaveBeenCalled();

    await act(async () => { pendingStream.resolve(stream("A")); });
    await new Promise((resolve) => window.setTimeout(resolve, 25));
    expect(api.getReady).toHaveBeenCalledTimes(readinessCallsAtUnmount);
    expect(api.getMotorStatus).not.toHaveBeenCalled();
  });
});
