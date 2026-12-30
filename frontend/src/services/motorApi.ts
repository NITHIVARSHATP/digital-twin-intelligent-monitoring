/** Typed HTTP client communicating exclusively with the Phase 9 FastAPI backend. */

import type {
  HealthResponse,
  HistoryResponse,
  ForecastResponse,
  ProducerStatusResponse,
  ReplayCatalogResponse,
  ScenarioInfoResponse,
  StartReplayRequest,
  StartSimulationRequest,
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
    } catch {
      throw new MotorApiError(
        `Could not reach the backend at ${this.baseUrl}. Check that FastAPI is running and allows this frontend address in CORS.`,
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

  getStreamForecast(streamId: string, feature: ForecastResponse["feature"]): Promise<ForecastResponse> {
    return this.requestJson<ForecastResponse>(
      `/api/v1/streams/${encodeURIComponent(streamId)}/forecast?feature=${encodeURIComponent(feature)}`,
    );
  }

  getForecastInfo(): Promise<Record<string, unknown>> {
    return this.requestJson<Record<string, unknown>>("/api/v1/forecast/info");
  }

  listScenarios(): Promise<ScenarioInfoResponse[]> {
    return this.requestJson<ScenarioInfoResponse[]>("/api/v1/orchestration/scenarios");
  }

  listProducers(): Promise<ProducerStatusResponse[]> {
    return this.requestJson<ProducerStatusResponse[]>("/api/v1/orchestration/producers");
  }

  getProducer(producerId: string): Promise<ProducerStatusResponse> {
    return this.requestJson<ProducerStatusResponse>(`/api/v1/orchestration/producers/${encodeURIComponent(producerId)}`);
  }

  getReplayCatalog(): Promise<ReplayCatalogResponse> {
    return this.requestJson<ReplayCatalogResponse>("/api/v1/orchestration/replay/catalog");
  }

  startReplay(body: StartReplayRequest): Promise<ProducerStatusResponse> {
    return this.requestJson<ProducerStatusResponse>("/api/v1/orchestration/replay/start", { method: "POST", body: JSON.stringify(body) });
  }

  startSimulation(body: StartSimulationRequest): Promise<ProducerStatusResponse> {
    return this.requestJson<ProducerStatusResponse>("/api/v1/orchestration/simulation/start", { method: "POST", body: JSON.stringify(body) });
  }

  producerAction(producerId: string, action: "pause" | "resume" | "stop" | "reset"): Promise<ProducerStatusResponse> {
    return this.requestJson<ProducerStatusResponse>(`/api/v1/orchestration/producers/${encodeURIComponent(producerId)}/${action}`, { method: "POST" });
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
