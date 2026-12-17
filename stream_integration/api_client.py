"""
Typed httpx client for the Phase 9 FastAPI backend.

Enforces both per-phase httpx.Timeout AND a hard overall wall-clock request
deadline so stalled sockets cannot block shutdown indefinitely. Never blindly
retries POST /assess when server mutation outcome is uncertain.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Optional

import httpx


class BackendApiError(RuntimeError):
    """Raised on non-2xx API responses, timeouts, or network failures."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class BackendApiClient:
    """Thin HTTP client wrapper targeting Phase 9 /api/v1/streams endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        client: Optional[httpx.Client] = None,
        request_deadline_seconds: float = 6.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_deadline_seconds = float(request_deadline_seconds)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=2.0, read=5.0, write=2.0, pool=2.0),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request_with_deadline(self, fn: Callable[[], httpx.Response]) -> dict[str, Any]:
        """Execute an HTTP call bounded by a hard wall-clock deadline."""
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(fn)
            try:
                resp = future.result(timeout=self.request_deadline_seconds)
            except FuturesTimeoutError as exc:
                raise BackendApiError(
                    f"Request exceeded hard deadline ({self.request_deadline_seconds}s)."
                ) from exc
            except httpx.TimeoutException as exc:
                raise BackendApiError(f"HTTP timeout: {exc}") from exc
            except httpx.RequestError as exc:
                raise BackendApiError(f"HTTP request error: {exc}") from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise BackendApiError(
                f"API returned HTTP {resp.status_code}: {detail}",
                status_code=resp.status_code,
            )

        return resp.json()

    def create_stream(
        self,
        stream_id: Optional[str] = None,
        data_mode: str = "unspecified",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"data_mode": data_mode}
        if stream_id is not None:
            payload["stream_id"] = stream_id
        return self._request_with_deadline(lambda: self._client.post("/api/v1/streams", json=payload))

    def assess_window(self, stream_id: str, window_payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_with_deadline(
            lambda: self._client.post(f"/api/v1/streams/{stream_id}/assess", json=window_payload)
        )

    def get_status(self, stream_id: str) -> dict[str, Any]:
        return self._request_with_deadline(
            lambda: self._client.get(f"/api/v1/streams/{stream_id}/status")
        )

    def get_history(self, stream_id: str, limit: int = 50) -> dict[str, Any]:
        return self._request_with_deadline(
            lambda: self._client.get(f"/api/v1/streams/{stream_id}/history", params={"limit": limit})
        )

    def reset_stream(self, stream_id: str) -> dict[str, Any]:
        return self._request_with_deadline(
            lambda: self._client.post(f"/api/v1/streams/{stream_id}/reset")
        )

    def close_stream(self, stream_id: str) -> dict[str, Any]:
        return self._request_with_deadline(
            lambda: self._client.post(f"/api/v1/streams/{stream_id}/close")
        )
