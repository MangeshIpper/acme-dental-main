import os

import pytest
from langchain_core.messages import HumanMessage


class FakeTools:
    duration_minutes = 30

    def __init__(self, *_args, **_kwargs):
        self._slots = [
            {"start_time": "2026-03-10T10:00:00Z", "end_time": "2026-03-10T10:30:00Z"},
            {"start_time": "2026-03-10T11:00:00Z", "end_time": "2026-03-10T11:30:00Z"},
        ]

    def get_availability(self, *_args, **_kwargs):
        return {"slots": list(self._slots)}

    def book(self, *_, **__):
        return {"resource": {"uri": "invitee://abc"}}

    def find_booking_by_email(self, email: str, *_args, **_kwargs):
        if email.lower() != "a@b.com":
            return None
        return {
            "scheduled_event_uuid": "evt_123",
            "start_time": "2026-03-10T10:00:00Z",
            "end_time": "2026-03-10T10:30:00Z",
            "event": {"start_time": "2026-03-10T10:00:00Z", "end_time": "2026-03-10T10:30:00Z"},
            "invitee": {"email": "a@b.com"},
        }

    def cancel(self, *_, **__):
        return {"resource": {"canceled": True}}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("DISABLE_LLM_NLU", "1")
    monkeypatch.setenv("CALENDLY_API_TOKEN", "dummy")
    monkeypatch.setenv("CALENDLY_URL", "https://calendly.com/acme-dental-18")


def test_booking_flow(monkeypatch):
    import src.agent as agent_mod
    from src.state import AgentState

    monkeypatch.setattr(agent_mod, "CalendlyTools", FakeTools)
    monkeypatch.setattr(agent_mod, "get_calendly_client_from_env", lambda: object())

    step = agent_mod.create_acme_dental_agent()
    state = AgentState()

    state = step(state)
    assert "book" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="I want to book an appointment"))
    state = step(state)
    assert "timezone" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="Europe/London"))
    state = step(state)
    assert "date range" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="2026-03-10 to 2026-03-11"))
    state = step(state)
    assert "prefer" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="morning"))
    state = step(state)
    assert "available slots" in state.messages[-1].content.lower() or "reply with the number" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="1"))
    state = step(state)
    assert "full name" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="Mangesh Test"))
    state = step(state)
    assert "email" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="m@test.com"))
    state = step(state)
    assert "please confirm" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="yes"))
    state = step(state)
    assert "confirmed" in state.messages[-1].content.lower()


def test_cancel_shows_existing_details(monkeypatch):
    import src.agent as agent_mod
    from src.state import AgentState

    monkeypatch.setattr(agent_mod, "CalendlyTools", FakeTools)
    monkeypatch.setattr(agent_mod, "get_calendly_client_from_env", lambda: object())

    step = agent_mod.create_acme_dental_agent()
    state = AgentState()
    state = step(state)

    state.messages.append(HumanMessage(content="Please cancel my appointment"))
    state = step(state)
    assert "email" in state.messages[-1].content.lower()

    state.messages.append(HumanMessage(content="a@b.com"))
    state = step(state)
    msg = state.messages[-1].content.lower()
    assert "found" in msg and "confirm" in msg
