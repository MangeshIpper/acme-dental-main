"""Shared state for the Acme Dental LangGraph workflow.

NOTE: We use a Pydantic v2 BaseModel because LangGraph reliably supports
Pydantic models as state containers (attribute access + validation).
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


Intent = Literal["book", "reschedule", "cancel", "faq", "unknown"]
TimePref = Literal["morning", "afternoon", "evening", "any"]


class AgentState(BaseModel):
    """Conversation + workflow state passed between LangGraph nodes."""

    # Full chat history
    messages: list[BaseMessage] = Field(default_factory=list)

    # Route
    intent: Intent = "unknown"

    # Patient details
    full_name: str | None = None
    email: str | None = None
    timezone: str | None = None

    # Date preferences
    preferred_start_date: str | None = None  # e.g. 2026-03-10
    preferred_end_date: str | None = None
    preferred_time_of_day: TimePref | None = None

    # Availability / selection
    candidate_slots: list[dict[str, Any]] = Field(default_factory=list)
    selected_slot_start_time: str | None = None  # ISO UTC

    # Existing booking
    existing_event_uuid: str | None = None
    existing_event_start_time: str | None = None  # ISO UTC
    existing_event_end_time: str | None = None

    # Diagnostics
    last_result: dict[str, Any] | None = None
    error: str | None = None

    # Confirmation intent
    user_confirmed: bool | None = None
