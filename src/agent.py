"""Acme Dental AI Agent implemented with LangGraph.

Meets requirements:
- Book a 30-minute dental check-up via Calendly
- Reschedule (book new slot then cancel old)
- Cancel
- Answer FAQs from KNOWLEDGE_BASE.md
- CLI demo via src/main.py
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, StateGraph

from src.calendly_client import CalendlyError, get_calendly_client_from_env
from src.kb import KnowledgeBase
from src.nlu import NLU
from src.state import AgentState
from src.tools import CalendlyTools


def _get_llm() -> Runnable:
    """Choose an LLM.

    This project is configured for Groq (ChatGroq). For tests/offline runs,
    you can disable LLM-based NLU by setting DISABLE_LLM_NLU=1.
    """

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        # Allow running tests without network keys
        return None  # type: ignore[return-value]

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        api_key=api_key,
        temperature=0.2,
    )


def _append_ai(state: AgentState, text: str) -> dict[str, Any]:
    return {"messages": state.messages + [AIMessage(content=text)]}


def _looks_like_question(text: str) -> bool:
    t = (text or "").strip().lower()
    if "?" in t:
        return True
    return t.startswith(("how ", "how do", "what ", "where ", "when ", "can i", "do you", "is it", "are you"))


def _fmt_time(iso_utc: str | None, timezone_str: str | None) -> str:
    if not iso_utc:
        return "(unknown time)"
    try:
        dt = datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
        if timezone_str:
            dt = dt.astimezone(ZoneInfo(timezone_str))
            return f"{dt:%a %d %b %Y, %H:%M} ({timezone_str})"
        return dt.isoformat()
    except Exception:
        return iso_utc


def _filter_slots_by_time_of_day(slots: list[dict[str, Any]], timezone_str: str | None, tod: str | None) -> list[dict[str, Any]]:
    if not tod or tod == "any" or not timezone_str:
        return slots
    try:
        tz = ZoneInfo(timezone_str)
    except Exception:
        return slots

    def ok(slot: dict[str, Any]) -> bool:
        start = slot.get("start_time")
        if not start:
            return True
        try:
            local = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(tz)
            hour = local.hour
            if tod == "morning":
                return 8 <= hour < 12
            if tod == "afternoon":
                return 12 <= hour < 17
            if tod == "evening":
                return 17 <= hour < 20
        except Exception:
            return True
        return True

    return [s for s in slots if ok(s)]


def _slots_message(slots: list[dict[str, Any]], timezone_str: str | None, *, limit: int = 5) -> str:
    lines: list[str] = []
    for i, s in enumerate(slots[:limit]):
        start = s.get("start_time")
        end = s.get("end_time")
        start_s = _fmt_time(start, timezone_str)
        if end and timezone_str:
            try:
                end_dt = datetime.fromisoformat(end.replace("Z", "+00:00")).astimezone(ZoneInfo(timezone_str))
                end_s = f"{end_dt:%H:%M}"
                lines.append(f"{i+1}. {start_s} – {end_s}")
                continue
            except Exception:
                pass
        lines.append(f"{i+1}. {start_s}")
    return "\n".join(lines)


def create_acme_dental_agent() -> Callable[[AgentState], AgentState]:
    """Return a callable that advances the LangGraph workflow given AgentState."""

    llm = _get_llm()
    nlu = NLU(llm)

    calendly_url = os.getenv("CALENDLY_URL", "").strip() or "https://calendly.com/acme-dental-18"
    tools = CalendlyTools(get_calendly_client_from_env(), calendly_url=calendly_url)

    kb_path = os.path.join(os.path.dirname(__file__), "..", "KNOWLEDGE_BASE.md")
    kb = KnowledgeBase.from_markdown(kb_path)

    # ---------------- Nodes ----------------

    def node_nlu(state: AgentState) -> dict[str, Any]:
        user_text = state.messages[-1].content if state.messages else ""
        parsed = nlu.parse(user_text)

        updates: dict[str, Any] = {}

        # ---- Determine what the assistant last asked (for deterministic slot-filling) ----
        last_ai_text = ""
        for m in reversed(state.messages[:-1]):  # look back, excluding current Human message
            if isinstance(m, AIMessage):
                last_ai_text = (m.content or "").lower()
                break

        # ---- Intent handling ----
        # Preserve existing intent if the user replies with "yes/no" etc.
        if parsed.intent != "unknown":
            updates["intent"] = parsed.intent
        elif state.intent and state.intent != "unknown":
            updates["intent"] = state.intent

        # ---- Fill parsed fields if present ----
        for k in [
            "full_name",
            "email",
            "timezone",
            "preferred_start_date",
            "preferred_end_date",
            "preferred_time_of_day",
        ]:
            v = getattr(parsed, k, None)
            if v:
                updates[k] = v

        # ---- Deterministic fallbacks (fix repeated "full name?" prompt) ----
        if ("full name" in last_ai_text and not updates.get("full_name") and not state.full_name):
            t = user_text.strip()
            if "@" not in t and len(t.split()) >= 2:
                updates["full_name"] = t

        if ("email address" in last_ai_text and not updates.get("email") and not state.email):
            t = user_text.strip()
            if "@" in t and "." in t:
                updates["email"] = t

        if ("reply yes/no" in last_ai_text or "please confirm" in last_ai_text) and updates.get("user_confirmed") is None:
            t = user_text.strip().lower()
            if t in {"yes", "y", "yeah", "yep", "confirm", "confirmed"}:
                updates["user_confirmed"] = True
            elif t in {"no", "n", "nope", "nah", "cancel"}:
                updates["user_confirmed"] = False

        # ---- Slot choice + date-range changes ----
        if getattr(parsed, "preferred_start_date", None) or getattr(parsed, "preferred_end_date", None) or getattr(parsed, "preferred_time_of_day", None):
            updates.setdefault("candidate_slots", [])
            updates.setdefault("selected_slot_start_time", None)
            updates.setdefault("user_confirmed", None)

        if getattr(parsed, "slot_choice", None) is not None and state.candidate_slots and 1 <= parsed.slot_choice <= len(state.candidate_slots):
            updates["selected_slot_start_time"] = state.candidate_slots[parsed.slot_choice - 1].get("start_time")
            updates["user_confirmed"] = None

        if getattr(parsed, "confirmed", None) is not None:
            updates["user_confirmed"] = parsed.confirmed

        return updates

    # ----- FAQ -----
    def node_faq(state: AgentState) -> dict[str, Any]:
        user_text = state.messages[-1].content
        entry = kb.search(user_text)
        if not entry:
            return _append_ai(
                state,
                "I couldn't find that in Acme Dental's FAQ. You can ask about hours, location, pricing, insurance, or policies — or say you'd like to book/reschedule/cancel.",
            )
        return _append_ai(state, f"**{entry.title}**\n\n{entry.body}")

    # ----- Booking -----
    def node_book_collect(state: AgentState) -> dict[str, Any]:
        if not state.timezone:
            return _append_ai(state, "What timezone are you in? (e.g., Europe/London)")
        if not state.preferred_start_date or not state.preferred_end_date:
            return _append_ai(state, "What date range works? (e.g., 2026-03-10 to 2026-03-14)")
        if not state.preferred_time_of_day:
            return _append_ai(state, "Do you prefer **morning**, **afternoon**, **evening**, or **any** time?")
        return {}

    def node_book_availability(state: AgentState) -> dict[str, Any]:
        try:
            data = tools.get_availability(state.preferred_start_date, state.preferred_end_date)  # type: ignore[arg-type]
            slots = data.get("slots", [])
            slots = _filter_slots_by_time_of_day(slots, state.timezone, state.preferred_time_of_day)
            return {"candidate_slots": slots, "last_result": data, "error": None}
        except CalendlyError as e:
            return {"error": str(e)}

    def node_book_present_slots(state: AgentState) -> dict[str, Any]:
        if state.error:
            return _append_ai(state, f"I hit a Calendly issue while checking availability: {state.error}\n\nCould you try again or provide a different date range?")
        if not state.candidate_slots:
            return _append_ai(state, "No available slots in that range. Could you share a wider date range?")
        options = _slots_message(state.candidate_slots, state.timezone, limit=5)
        return _append_ai(state, f"Here are the next available slots. Reply with the number you want:\n\n{options}")

    def node_book_collect_contact(state: AgentState) -> dict[str, Any]:
        if not state.selected_slot_start_time:
            return {}
        if not state.full_name:
            return _append_ai(state, "Great — what's your full name?")
        if not state.email:
            return _append_ai(state, "Thanks. What's your email address?")

        if state.user_confirmed is True:
            return {}
        if state.user_confirmed is False:
            return _append_ai(state, "No problem — I won't book anything. If you'd like, tell me another date range.")

        when = _fmt_time(state.selected_slot_start_time, state.timezone)
        if state.intent == "reschedule" and state.existing_event_start_time:
            old_when = _fmt_time(state.existing_event_start_time, state.timezone)
            return _append_ai(
                state,
                f"Please confirm: reschedule from **{old_when}** to **{when}** for **{state.full_name}** ({state.email})? Reply yes/no.",
            )
        return _append_ai(state, f"Please confirm: book **{when}** for **{state.full_name}** ({state.email})? Reply yes/no.")

    def node_book_execute(state: AgentState) -> dict[str, Any]:
        if state.user_confirmed is False:
            return _append_ai(state, "No problem — I won't book anything. If you'd like, tell me another date range.")
        if state.user_confirmed is not True:
            return {}
        try:
            booking = tools.book(
                slot_start_time_utc=state.selected_slot_start_time,  # type: ignore[arg-type]
                full_name=state.full_name,  # type: ignore[arg-type]
                email=state.email,  # type: ignore[arg-type]
                timezone_str=state.timezone,  # type: ignore[arg-type]
            )
            return {"last_result": booking, "error": None}
        except CalendlyError as e:
            return {"error": str(e)}

    def node_book_confirm(state: AgentState) -> dict[str, Any]:
        if state.error:
            return _append_ai(state, f"Sorry — I couldn't complete the booking. {state.error}")
        when = _fmt_time(state.selected_slot_start_time, state.timezone)
        return _append_ai(
            state,
            "✅ Confirmed!\n\n"
            f"- **Service**: Dental Check-up\n"
            f"- **When**: {when}\n"
            f"- **Duration**: {tools.duration_minutes} minutes\n"
            f"- **Name**: {state.full_name}\n"
            f"- **Email**: {state.email}\n\n"
            "If you need to reschedule or cancel later, just tell me here.",
        )

    # ----- Cancel -----
    def node_cancel_find(state: AgentState) -> dict[str, Any]:
        if not state.email:
            return _append_ai(state, "Sure — what's the email address used for the booking you want to cancel?")
        found = tools.find_booking_by_email(state.email)
        if not found:
            return _append_ai(state, "I couldn't find an existing booking for that email. Could you double-check the email address?")

        start = found.get("start_time")
        end = found.get("end_time")
        details = _fmt_time(start, state.timezone)
        if end and state.timezone:
            try:
                end_dt = datetime.fromisoformat(end.replace("Z", "+00:00")).astimezone(ZoneInfo(state.timezone))
                details = f"{details} – {end_dt:%H:%M} ({state.timezone})"
            except Exception:
                pass

        return {
            "existing_event_uuid": found["scheduled_event_uuid"],
            "existing_event_start_time": start,
            "existing_event_end_time": end,
            "last_result": found,
            "error": None,
            "messages": state.messages
            + [
                AIMessage(
                    content=(
                        f"I found your appointment scheduled for **{details}**.\n\n"
                        "Please confirm: reply **yes** to cancel this appointment (or **no** to keep it)."
                    )
                )
            ],
        }

    def node_cancel_execute(state: AgentState) -> dict[str, Any]:
        if state.user_confirmed is False:
            return _append_ai(state, "Got it — I won’t cancel anything.")
        if state.user_confirmed is not True:
            return {}
        if not state.full_name:
            return _append_ai(state, "Before I cancel it, what's your full name?")
        try:
            result = tools.cancel(
                scheduled_event_uuid=state.existing_event_uuid,  # type: ignore[arg-type]
                canceled_by=state.full_name,
                reason="Canceled by patient",
            )
            return {"last_result": result, "error": None}
        except CalendlyError as e:
            return {"error": str(e)}

    def node_cancel_done(state: AgentState) -> dict[str, Any]:
        if state.error:
            return _append_ai(state, f"Sorry — I couldn't cancel it. {state.error}")
        return _append_ai(state, "✅ Canceled. Your Acme Dental appointment has been canceled.")

    # ----- Reschedule (book new then cancel old) -----
    def node_res_find(state: AgentState) -> dict[str, Any]:
        if not state.email:
            return _append_ai(state, "Sure — what's the email address used for the booking you want to reschedule?")
        found = tools.find_booking_by_email(state.email)
        if not found:
            return _append_ai(state, "I couldn't find an existing booking for that email. Could you double-check the email address?")

        start = found.get("start_time")
        details = _fmt_time(start, state.timezone)
        return {
            "existing_event_uuid": found["scheduled_event_uuid"],
            "existing_event_start_time": start,
            "existing_event_end_time": found.get("end_time"),
            "last_result": found,
            "error": None,
            "messages": state.messages
            + [
                AIMessage(
                    content=(
                        f"I found your current appointment for **{details}**.\n\n"
                        "What new date range would you like? (e.g., 2026-03-20 to 2026-03-24)"
                    )
                )
            ],
        }

    def node_res_collect(state: AgentState) -> dict[str, Any]:
        if not state.timezone:
            return _append_ai(state, "What timezone are you in? (e.g., Europe/London)")
        if not state.preferred_start_date or not state.preferred_end_date:
            return _append_ai(state, "What new date range would you like? (e.g., 2026-03-20 to 2026-03-24)")
        if not state.preferred_time_of_day:
            return _append_ai(state, "Do you prefer **morning**, **afternoon**, **evening**, or **any** time?")
        return {}

    def node_res_execute(state: AgentState) -> dict[str, Any]:
        if state.user_confirmed is False:
            return _append_ai(state, "No worries — I won’t change anything.")
        if state.user_confirmed is not True:
            return {}
        if not state.full_name:
            return _append_ai(state, "Before I reschedule, what's your full name?")

        try:
            new_booking = tools.book(
                slot_start_time_utc=state.selected_slot_start_time,  # type: ignore[arg-type]
                full_name=state.full_name,
                email=state.email,  # type: ignore[arg-type]
                timezone_str=state.timezone,  # type: ignore[arg-type]
            )
        except CalendlyError as e:
            return {"error": f"Booking the new slot failed: {e}"}

        try:
            tools.cancel(
                scheduled_event_uuid=state.existing_event_uuid,  # type: ignore[arg-type]
                canceled_by=state.full_name,
                reason="Rescheduled",
            )
            return {"last_result": {"new_booking": new_booking}, "error": None}
        except CalendlyError as e:
            return {"last_result": {"new_booking": new_booking}, "error": f"New slot booked, but couldn't cancel old one: {e}"}

    # ---------------- Graph wiring (per user turn) ----------------

    def route_after_nlu(state: AgentState) -> str:
        # ✅ FAQ-first for question-like inputs if KB has an answer
        user_text = state.messages[-1].content if state.messages else ""
        if _looks_like_question(user_text):
            hit = kb.search(user_text)
            if hit:
                return "faq"

        if state.intent == "faq":
            return "faq"
        if state.intent == "cancel":
            return "cancel_find" if not state.existing_event_uuid else "cancel_exec"
        if state.intent == "reschedule":
            return "res_find" if not state.existing_event_uuid else "res_collect"
        if state.intent == "book":
            return "book_collect"
        return "faq"

    per_turn = StateGraph(AgentState)
    per_turn.add_node("nlu", node_nlu)
    per_turn.add_node("route", lambda s: {})
    per_turn.add_node("faq", node_faq)

    per_turn.add_node("book_collect", node_book_collect)
    per_turn.add_node("book_avail", node_book_availability)
    per_turn.add_node("book_slots", node_book_present_slots)
    per_turn.add_node("book_contact", node_book_collect_contact)
    per_turn.add_node("book_exec", node_book_execute)
    per_turn.add_node("book_done", node_book_confirm)

    per_turn.add_node("cancel_find", node_cancel_find)
    per_turn.add_node("cancel_exec", node_cancel_execute)
    per_turn.add_node("cancel_done", node_cancel_done)

    per_turn.add_node("res_find", node_res_find)
    per_turn.add_node("res_collect", node_res_collect)
    per_turn.add_node("res_avail", node_book_availability)
    per_turn.add_node("res_slots", node_book_present_slots)
    per_turn.add_node("res_contact", node_book_collect_contact)
    per_turn.add_node("res_exec", node_res_execute)
    per_turn.add_node("res_done", node_book_confirm)

    per_turn.set_entry_point("nlu")
    per_turn.add_conditional_edges("nlu", route_after_nlu, {
        "faq": "faq",
        "cancel_find": "cancel_find",
        "cancel_exec": "cancel_exec",
        "res_find": "res_find",
        "res_collect": "res_collect",
        "book_collect": "book_collect",
    })

    # Booking flow
    def after_book_collect(state: AgentState) -> str:
        if not state.timezone or not state.preferred_start_date or not state.preferred_end_date or not state.preferred_time_of_day:
            return END
        if state.candidate_slots and not state.selected_slot_start_time:
            return "book_slots"
        if not state.candidate_slots and not state.selected_slot_start_time:
            return "book_avail"
        if state.selected_slot_start_time:
            return "book_contact"
        return END

    per_turn.add_conditional_edges("book_collect", after_book_collect, {
        "book_avail": "book_avail",
        "book_slots": "book_slots",
        "book_contact": "book_contact",
        END: END,
    })
    per_turn.add_edge("book_avail", "book_slots")
    per_turn.add_edge("book_slots", END)

    def after_book_contact(state: AgentState) -> str:
        if not state.selected_slot_start_time:
            return END
        if not state.full_name or not state.email:
            return END
        if state.user_confirmed is False:
            return END
        if state.user_confirmed is True:
            return "book_exec"
        return END

    per_turn.add_conditional_edges("book_contact", after_book_contact, {"book_exec": "book_exec", END: END})
    per_turn.add_edge("book_exec", "book_done")
    per_turn.add_edge("book_done", END)

    per_turn.add_conditional_edges("cancel_find", lambda s: END, {END: END})
    per_turn.add_conditional_edges("cancel_exec", lambda s: "cancel_done" if s.last_result or s.error else END, {"cancel_done": "cancel_done", END: END})
    per_turn.add_edge("cancel_done", END)

    def after_res_collect(state: AgentState) -> str:
        if not state.timezone or not state.preferred_start_date or not state.preferred_end_date or not state.preferred_time_of_day:
            return END
        if state.candidate_slots and not state.selected_slot_start_time:
            return "res_slots"
        if not state.candidate_slots and not state.selected_slot_start_time:
            return "res_avail"
        if state.selected_slot_start_time:
            return "res_contact"
        return END

    per_turn.add_conditional_edges("res_collect", after_res_collect, {"res_avail": "res_avail", "res_slots": "res_slots", "res_contact": "res_contact", END: END})
    per_turn.add_edge("res_avail", "res_slots")
    per_turn.add_edge("res_slots", END)

    def after_res_contact(state: AgentState) -> str:
        if not state.full_name or not state.email or not state.selected_slot_start_time:
            return END
        if state.user_confirmed is False:
            return END
        if state.user_confirmed is True:
            return "res_exec"
        return END

    per_turn.add_conditional_edges("res_contact", after_res_contact, {"res_exec": "res_exec", END: END})
    per_turn.add_edge("res_exec", "res_done")
    per_turn.add_edge("res_done", END)

    per_turn.add_edge("faq", END)
    per_turn.add_edge("cancel_exec", END)
    per_turn.add_edge("res_find", END)

    app = per_turn.compile()

    def step(state: AgentState) -> AgentState:
        if not state.messages:
            state.messages.append(
                AIMessage(
                    content=(
                        "Hi! I’m the Acme Dental assistant. I can help you **book**, **reschedule**, or **cancel** "
                        "a 30-minute dental check-up, or answer clinic FAQs. What would you like to do?"
                    )
                )
            )
            return state
        out = app.invoke(state)
        if isinstance(out, dict):
            return AgentState.model_validate(out)
        return out

    return step