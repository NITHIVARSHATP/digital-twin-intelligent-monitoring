/** Typed HTTP client communicating exclusively with the Phase 9 FastAPI backend. */

import type {
  HealthResponse,
  HistoryResponse,
  MotorStatusResponse,
  ReadinessResponse,
  SessionStateResponse,
} from "../types/motorTwin";

export class MotorApiError extends Error {
  statusCode: number | null;

  constructor(message: string, statusCode: number | null = null) {
    super(message);
    this.name = "MotorApiError";
    this.statusCode = statusCode;
  }
}

export class MotorApiClient {
  private readonly baseUrl: string;

  constructor(baseUrl: string = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  private async requestJson<T>(path: string, init?: RequestInit): Promise<T> {
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        headers: { "Content-Type": "application/json" },
        ...init,
      });
    } catch (err) {
      throw new MotorApiError(
        err instanceof Error ? err.message : "Unable to reach backend server.",
        null,
      );
    }

    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = (await response.json()) as { detail?: string };
        if (body.detail) detail = body.detail;
      } catch {
        // Keep statusText fallback
      }
      throw new MotorApiError(detail, response.status);
    }

    return (await response.json()) as T;
  }

  getHealth(): Promise<HealthResponse> {
    return this.requestJson<HealthResponse>("/health");
  }

  getReady(): Promise<ReadinessResponse> {
    return this.requestJson<ReadinessResponse>("/ready");
  }

  listStreams(): Promise<SessionStateResponse[]> {
    return this.requestJson<SessionStateResponse[]>("/api/v1/streams");
  }

  getStream(streamId: string): Promise<SessionStateResponse> {
    return this.requestJson<SessionStateResponse>(`/api/v1/streams/${encodeURIComponent(streamId)}`);
  }

  getMotorStatus(streamId: string): Promise<MotorStatusResponse> {
    return this.requestJson<MotorStatusResponse>(
      `/api/v1/streams/${encodeURIComponent(streamId)}/status`,
    );
  }

  getMotorHistory(streamId: string, limit = 50): Promise<HistoryResponse> {
    return this.requestJson<HistoryResponse>(
      `/api/v1/streams/${encodeURIComponent(streamId)}/history?limit=${limit}`,
    );
  }

  resetStream(streamId: string): Promise<SessionStateResponse> {
    return this.requestJson<SessionStateResponse>(
      `/api/v1/streams/${encodeURIComponent(streamId)}/reset`,
      { method: "POST" },
    );
  }

  closeStream(streamId: string): Promise<SessionStateResponse> {
    return this.requestJson<SessionStateResponse>(
      `/api/v1/streams/${encodeURIComponent(streamId)}/close`,
      { method: "POST" },
    );
  }
}

export const defaultMotorApi = new MotorApiClient();
