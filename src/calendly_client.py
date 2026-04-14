"""Calendly API client with retries/backoff.

We keep this layer small and testable. The LangGraph agent uses higher-level
helpers in src/tools.py.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx


CALENDLY_API_BASE = "https://api.calendly.com"


class CalendlyError(RuntimeError):
    pass


@dataclass
class CalendlyClient:
    token: str
    base_url: str = CALENDLY_API_BASE
    timeout_s: float = 20.0
    max_retries: int = 3

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
    ) -> Any:
        url = self.base_url + path
        last_exc: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    r = client.request(method, url, headers=self._headers(), params=params, json=json)

                # Retry on transient 5xx
                if 500 <= r.status_code < 600 and attempt < self.max_retries - 1:
                    time.sleep(0.6 * (2**attempt))
                    continue

                if r.status_code >= 400:
                    raise CalendlyError(f"Calendly API error {r.status_code}: {r.text}")
                return r.json()

            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_exc = e
                if attempt < self.max_retries - 1:
                    time.sleep(0.6 * (2**attempt))
                    continue
                raise CalendlyError(f"Calendly request failed after retries: {e}") from e
            except Exception as e:  # noqa: BLE001
                last_exc = e
                raise

        raise CalendlyError(f"Calendly request failed: {last_exc}")

    def get_me(self) -> dict[str, Any]:
        return self._request("GET", "/users/me")

    def list_event_types_for_user(self, user_uri: str) -> list[dict[str, Any]]:
        data = self._request("GET", "/event_types", params={"user": user_uri})
        return data.get("collection", [])

    def get_event_type_available_times(
        self,
        *,
        event_type_uri: str,
        start_time_utc: str,
        end_time_utc: str,
    ) -> list[dict[str, Any]]:
        data = self._request(
            "GET",
            "/event_type_available_times",
            params={
                "event_type": event_type_uri,
                "start_time": start_time_utc,
                "end_time": end_time_utc,
            },
        )
        return data.get("collection", [])

    def create_invitee(
        self,
        *,
        event_type_uri: str,
        start_time_utc: str,
        name: str,
        email: str,
        timezone_str: str,
        location: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
        payload = {
            "event_type": event_type_uri,
            "start_time": start_time_utc,
            "invitee": {"name": name, "email": email, "timezone": timezone_str},
        }
        if location:
            payload["location"] = location

        return self._request("POST", "/invitees", json=payload)

    def get_event_type(self, *, event_type_uuid: str) -> dict[str, Any]:
        return self._request("GET", f"/event_types/{event_type_uuid}")

    def list_scheduled_events(
        self,
        *,
        organization_uri: str,
        min_start_time_utc: str | None = None,
        max_start_time_utc: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"organization": organization_uri}
        if min_start_time_utc:
            params["min_start_time"] = min_start_time_utc
        if max_start_time_utc:
            params["max_start_time"] = max_start_time_utc

        data = self._request("GET", "/scheduled_events", params=params)
        return data.get("collection", [])

    def list_event_invitees(self, *, scheduled_event_uuid: str) -> list[dict[str, Any]]:
        data = self._request("GET", f"/scheduled_events/{scheduled_event_uuid}/invitees")
        return data.get("collection", [])

    def cancel_scheduled_event(self, *, scheduled_event_uuid: str, canceled_by: str, reason: str) -> dict[str, Any]:
        payload = {"canceled_by": canceled_by, "reason": reason}
        return self._request("POST", f"/scheduled_events/{scheduled_event_uuid}/cancellation", json=payload)


def get_calendly_client_from_env() -> CalendlyClient:
    token = os.getenv("CALENDLY_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing CALENDLY_API_TOKEN in environment (.env)")
    return CalendlyClient(token=token)
