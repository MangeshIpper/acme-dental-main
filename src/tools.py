"""Deterministic tools that wrap CalendlyClient.

We keep Calendly specifics out of the LangGraph nodes.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any

from dateutil import parser as dtparser

from src.calendly_client import CalendlyClient

SERVICE_KEYWORDS = {"checkup", "check-up", "check up", "dental", "teeth", "cleaning"}


def _to_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _parse_date(date_str: str) -> datetime:
    # Accept "2026-03-02" or "March 2" etc.
    dt = dtparser.parse(date_str, default=datetime.now()).replace(tzinfo=timezone.utc)
    return dt


def _extract_location_defaults(event_type_resource: dict[str, Any]) -> tuple[str | None, str | None]:
    """
    Extract a default (kind, value) from an event type resource.

    Your debug output shows:
      "locations": [{"kind":"physical","location":"Acme Dental Lane"}]
    """
    locs = event_type_resource.get("locations")
    if isinstance(locs, list) and locs:
        first = locs[0]
        if isinstance(first, dict):
            kind = first.get("kind")
            value = first.get("location") or first.get("additional_info")
            if isinstance(kind, str):
                return kind, value if isinstance(value, str) else None
    return None, None


class CalendlyTools:
    """Thin wrapper around CalendlyClient with helper logic."""

    def __init__(self, client: CalendlyClient, *, calendly_url: str):
        self.client = client
        self.calendly_url = calendly_url.rstrip("/")

        me = self.client.get_me()
        self.user_uri: str = me["resource"]["uri"]
        self.organization_uri: str = me["resource"]["current_organization"]

        ets = self.client.list_event_types_for_user(self.user_uri)

        chosen = None
        for et in ets:
            name = (et.get("name") or "").lower()
            if any(k in name for k in SERVICE_KEYWORDS):
                chosen = et
                break
        chosen = chosen or (ets[0] if ets else None)
        if not chosen:
            raise RuntimeError("No Calendly event types found for the provided token.")

        self.event_type_uri: str = chosen["uri"]
        self.event_type_name: str = chosen.get("name", "Dental Check-up")
        self.duration_minutes: int = int(chosen.get("duration", 30))

        # --- Location handling ---
        # Allow override via env vars.
        env_kind = (os.getenv("CALENDLY_LOCATION_KIND") or "").strip() or None
        env_value = (os.getenv("CALENDLY_LOCATION_VALUE") or "").strip() or None

        self.location_kind: str | None = env_kind
        self.location_value: str | None = env_value

        # If not provided, auto-detect from event type details.
        if not self.location_kind:
            try:
                uuid = self.event_type_uri.rstrip("/").rsplit("/", 1)[-1]
                et_full = self.client.get_event_type(event_type_uuid=uuid)
                resource = et_full.get("resource", et_full)
                kind, value = _extract_location_defaults(resource)
                self.location_kind = kind
                self.location_value = value
            except Exception:
                self.location_kind = None
                self.location_value = None

    def get_availability(self, start_date: str, end_date: str) -> dict[str, Any]:
        start_dt = _parse_date(start_date)
        end_dt = _parse_date(end_date) + timedelta(days=1)  # include entire end day

        slots = self.client.get_event_type_available_times(
            event_type_uri=self.event_type_uri,
            start_time_utc=_to_utc_iso(start_dt),
            end_time_utc=_to_utc_iso(end_dt),
        )
        return {
            "event_type_uri": self.event_type_uri,
            "event_type_name": self.event_type_name,
            "duration_minutes": self.duration_minutes,
            "slots": slots,
        }

    def book(self, slot_start_time_utc: str, full_name: str, email: str, timezone_str: str) -> dict[str, Any]:
        """
        Create a booking via POST /invitees.

        Calendly requires location.kind to match the event type's configured location.
        For your event type, this should be:
          kind=physical, location=Acme Dental Lane
        """
        location = None
        if self.location_kind:
            location = {"kind": self.location_kind}
            # For physical locations Calendly expects a "location" value.
            if self.location_value:
                location["location"] = self.location_value

        return self.client.create_invitee(
            event_type_uri=self.event_type_uri,
            start_time_utc=slot_start_time_utc,
            name=full_name,
            email=email,
            timezone_str=timezone_str,
            location=location,
        )

    def find_booking_by_email(
        self,
        email: str,
        *,
        look_ahead_days: int = 180,
        look_back_days: int = 30,
    ) -> dict[str, Any] | None:
        """
        Find an existing scheduled event by matching invitee email.
        Returns dict with scheduled_event_uuid, start_time, end_time.
        """
        now = datetime.now(timezone.utc).replace(microsecond=0)
        min_t = now - timedelta(days=look_back_days)
        max_t = now + timedelta(days=look_ahead_days)

        events = self.client.list_scheduled_events(
            organization_uri=self.organization_uri,
            min_start_time_utc=_to_utc_iso(min_t),
            max_start_time_utc=_to_utc_iso(max_t),
        )

        target = email.strip().lower()

        for ev in events:
            uri = ev.get("uri", "")
            uuid = uri.rsplit("/", 1)[-1] if uri else ev.get("uuid")
            if not uuid:
                continue

            invitees = self.client.list_event_invitees(scheduled_event_uuid=uuid)
            for inv in invitees:
                inv_email = (inv.get("email") or "").strip().lower()
                if inv_email == target:
                    return {
                        "scheduled_event_uuid": uuid,
                        "event": ev,
                        "invitee": inv,
                        "start_time": ev.get("start_time"),
                        "end_time": ev.get("end_time"),
                    }

        return None

    def cancel(self, scheduled_event_uuid: str, canceled_by: str, reason: str) -> dict[str, Any]:
        return self.client.cancel_scheduled_event(
            scheduled_event_uuid=scheduled_event_uuid,
            canceled_by=canceled_by,
            reason=reason,
        )