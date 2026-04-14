"""Knowledge Base search for FAQs.

Robust retrieval (deterministic, no extra deps):
- Parse FAQ entries from Markdown "###" headings
- Intent prefiltering (hours/location/insurance/etc.)
- BM25 scoring with title-weighting

This avoids common failure modes where generic "booking/account" entries
overwhelm more specific questions like "opening hours" or "where located".
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_WORD_RE = re.compile(r"[a-zA-Z0-9']+")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "is", "are", "do", "does", "did", "we", "you", "your", "our", "us",
    "what", "when", "where", "how", "can", "i", "my", "at", "as", "it",
    "be", "this", "that", "from", "by", "about", "please", "help",
}

# Canonicalize common variants
_SYNONYMS = {
    "opening": "hours",
    "open": "hours",
    "closing": "hours",
    "close": "hours",
    "time": "hours",
    "times": "hours",
    "address": "location",
    "located": "location",
    "directions": "location",
    "map": "location",
    "coverage": "insurance",
    "insurer": "insurance",
    "refund": "cancellation",
    "cancel": "cancellation",
    "reschedule": "cancellation",
    "walkins": "walk-in",
    "walkin": "walk-in",
}

# Intent keyword buckets to prefilter candidates.
# If a query matches one of these, we only search entries containing these hints.
_INTENT_HINTS: dict[str, set[str]] = {
    "hours": {"hours", "opening", "open", "closing", "close"},
    "location": {"location", "address", "located", "parking", "directions"},
    "insurance": {"insurance", "claim", "receipt", "provider"},
    "cancellation": {"cancellation", "cancel", "reschedule", "late", "fee"},
    "pricing": {"price", "cost", "fee", "pricing", "charges"},
}


def _norm(t: str) -> str:
    t = t.lower()
    t = _SYNONYMS.get(t, t)
    return t


def _tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for raw in _WORD_RE.findall(text):
        t = _norm(raw)
        if t and t not in _STOPWORDS:
            toks.append(t)
    return toks


def _as_set(xs: Iterable[str]) -> set[str]:
    return set(xs)


@dataclass
class KBEntry:
    title: str
    body: str
    title_tokens: list[str]
    body_tokens: list[str]
    all_token_set: set[str]  # for quick filtering


class KnowledgeBase:
    def __init__(self, entries: list[KBEntry]):
        self.entries = entries
        self._bm25_ready = False
        self._avgdl = 0.0
        self._df: dict[str, int] = {}
        self._N = 0

    @classmethod
    def from_markdown(cls, path: str | Path) -> "KnowledgeBase":
        md = Path(path).read_text(encoding="utf-8")

        # Questions are expected under "### " headings
        parts = re.split(r"\n(?=###\s+)", "\n" + md)

        entries: list[KBEntry] = []
        for part in parts:
            part = part.strip()
            if not part.startswith("### "):
                continue
            lines = part.splitlines()
            title = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()

            t_toks = _tokenize(title)
            b_toks = _tokenize(body)
            all_set = _as_set(t_toks + b_toks)

            if title and body:
                entries.append(
                    KBEntry(
                        title=title,
                        body=body,
                        title_tokens=t_toks,
                        body_tokens=b_toks,
                        all_token_set=all_set,
                    )
                )

        kb = cls(entries)
        kb._build_bm25_index()
        return kb

    def _build_bm25_index(self) -> None:
        # BM25 statistics over "documents"
        # We treat title tokens as repeated to increase their weight.
        self._df.clear()
        self._N = len(self.entries)
        if self._N == 0:
            self._bm25_ready = True
            self._avgdl = 0.0
            return

        total_len = 0
        for e in self.entries:
            doc_tokens = (e.title_tokens * 3) + e.body_tokens  # title weighting
            total_len += len(doc_tokens)
            seen = set(doc_tokens)
            for term in seen:
                self._df[term] = self._df.get(term, 0) + 1

        self._avgdl = total_len / self._N
        self._bm25_ready = True

    def _detect_intent_bucket(self, qset: set[str]) -> str | None:
        for bucket, hints in _INTENT_HINTS.items():
            # If query has any hint, treat it as that bucket
            if qset & {_norm(h) for h in hints}:
                return bucket
        return None

    def _prefilter(self, qset: set[str]) -> list[KBEntry]:
        bucket = self._detect_intent_bucket(qset)
        if not bucket:
            return self.entries

        hints = {_norm(h) for h in _INTENT_HINTS[bucket]}

        # ✅ Strong preference: match hints in the TITLE for intent buckets like hours/location/etc.
        title_filtered = [
            e for e in self.entries
            if (set(e.title_tokens) & hints)
        ]
        if title_filtered:
            return title_filtered

        # Fallback: match anywhere (title+body) if no title match exists
        any_filtered = [
            e for e in self.entries
            if (e.all_token_set & hints)
        ]
        return any_filtered or self.entries

    def _bm25(self, query_tokens: list[str], entry: KBEntry, *, k1: float = 1.4, b: float = 0.75) -> float:
        # BM25 score for entry using weighted doc tokens
        doc = (entry.title_tokens * 3) + entry.body_tokens
        dl = len(doc)
        if dl == 0 or self._N == 0:
            return 0.0

        tf: dict[str, int] = {}
        for t in doc:
            tf[t] = tf.get(t, 0) + 1

        score = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            df = self._df.get(t, 0)
            # idf with +0.5 smoothing
            idf = math.log(1 + (self._N - df + 0.5) / (df + 0.5))
            freq = tf[t]
            denom = freq + k1 * (1 - b + b * (dl / self._avgdl))
            score += idf * ((freq * (k1 + 1)) / denom)
        return score

    def search(self, query: str, *, min_score: float = 1.1) -> KBEntry | None:
        if not self._bm25_ready:
            self._build_bm25_index()

        q_tokens = _tokenize(query)
        qset = _as_set(q_tokens)
        if not q_tokens:
            return None

        candidates = self._prefilter(qset)

        best: KBEntry | None = None
        best_score = 0.0

        for e in candidates:
            s = self._bm25(q_tokens, e)
            if s > best_score:
                best_score = s
                best = e

        if best and best_score >= min_score:
            return best
        return None