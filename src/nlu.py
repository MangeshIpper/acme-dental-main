"""Natural language understanding (NLU) for routing + slot filling.

To satisfy the "natural language" requirement robustly, we use the selected
LLM to parse the user's latest message into a small structured schema.

For tests/offline runs, set DISABLE_LLM_NLU=1 to use a deterministic heuristic
parser.
"""

from __future__ import annotations

import os
import re
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field


Intent = Literal["book", "reschedule", "cancel", "faq", "unknown"]
TimeOfDay = Literal["morning", "afternoon", "evening", "any"]


class NLUResult(BaseModel):
    intent: Intent = "unknown"

    full_name: str | None = None
    email: str | None = None
    timezone: str | None = None

    preferred_start_date: str | None = Field(default=None, description="Date like 2026-03-10")
    preferred_end_date: str | None = Field(default=None, description="Date like 2026-03-12")
    preferred_time_of_day: TimeOfDay | None = None

    slot_choice: int | None = Field(default=None, description="If user picked option number e.g. 1")
    confirmed: bool | None = Field(default=None, description="True if user clearly confirms yes")


SYSTEM_PROMPT = """You are an assistant that extracts scheduling intent and fields for a dental clinic.

Return ONLY a JSON object that matches the provided schema.

Rules:
- intent must be one of: book, reschedule, cancel, faq, unknown
- If the user asks a question about the clinic (hours, location, insurance, pricing, policies), intent=faq
- If the user wants to book/schedule/check-up, intent=book
- If the user wants to cancel, intent=cancel
- If the user wants to reschedule/move/change an existing booking, intent=reschedule
- preferred_start_date/preferred_end_date must be ISO dates (YYYY-MM-DD) if provided.
- slot_choice is an integer only if the user chooses an option number.
- confirmed=true only if the user clearly agrees (yes/confirm/yep).
"""


class NLU:
    def __init__(self, llm: BaseChatModel | None):
        self.llm = llm

    def parse(self, text: str) -> NLUResult:
        if os.getenv("DISABLE_LLM_NLU", "").strip() == "1" or self.llm is None:
            return self._heuristic_parse(text)

        # Structured output makes this reliable.
        model = self.llm.with_structured_output(NLUResult)
        result = model.invoke([SystemMessage(content=SYSTEM_PROMPT), ("human", text)])
        if isinstance(result, NLUResult):
            return result
        return NLUResult.model_validate(result)

    @staticmethod
    def _heuristic_parse(text: str) -> NLUResult:
        t = text.lower().strip()

        intent: Intent = "unknown"
        if any(k in t for k in ["cancel", "cancellation", "call off"]):
            intent = "cancel"
        elif any(k in t for k in ["reschedule", "move", "change my appointment", "change appointment"]):
            intent = "reschedule"
        elif any(k in t for k in ["book", "appointment", "schedule", "checkup", "check-up", "check up"]):
            intent = "book"
        elif "?" in t or any(k in t for k in ["hours", "open", "close", "address", "insurance", "price", "cost", "parking"]):
            intent = "faq"

        email = None
        m = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", text, re.IGNORECASE)
        if m:
            email = m.group(0)

        slot_choice = None
        m = re.search(r"\b(\d{1,2})\b", t)
        if m:
            try:
                slot_choice = int(m.group(1))
            except ValueError:
                slot_choice = None

        confirmed = None
        if t in {"yes", "y", "yep", "yeah", "confirm", "ok", "okay"} or t.startswith("yes "):
            confirmed = True
        elif t in {"no", "n", "nope"} or t.startswith("no "):
            confirmed = False

        # date range: YYYY-MM-DD to YYYY-MM-DD
        preferred_start_date = None
        preferred_end_date = None
        m = re.search(r"(\d{4}-\d{2}-\d{2})\s*(?:to|-|–)\s*(\d{4}-\d{2}-\d{2})", t)
        if m:
            preferred_start_date = m.group(1)
            preferred_end_date = m.group(2)

        tod: TimeOfDay | None = None
        if "morning" in t:
            tod = "morning"
        elif "afternoon" in t:
            tod = "afternoon"
        elif "evening" in t:
            tod = "evening"
        elif any(k in t for k in ["any time", "anytime", "whenever"]):
            tod = "any"

        # naive timezone capture
        tz = None
        if "/" in text and len(text) <= 64:
            tz = text.strip()

        return NLUResult(
            intent=intent,
            email=email,
            slot_choice=slot_choice,
            confirmed=confirmed,
            preferred_start_date=preferred_start_date,
            preferred_end_date=preferred_end_date,
            preferred_time_of_day=tod,
            timezone=tz,
        )
