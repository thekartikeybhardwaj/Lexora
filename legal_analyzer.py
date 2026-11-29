"""
legal_analyzer.py — Step 4 of 4 in the Lexora / "Judicial Backlog Brain" pipeline (Gemini Call 2).

Consumes OcrExtractionResult + CaseIntakeResult + VectorSearchResult in memory, runs ONE
structured Gemini call, deterministically verifies every filing and corpus citation in Python,
enforces strict Open vs. Closed case rules and the <= 300 character summary limit, and returns
a LegalAnalysisReport directly consumable by FastAPI (main.py) and the Jetpack Compose frontend.

CLI:
  python legal_analyzer.py <sample_filing.pdf>
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from case_intake import CaseIntakeError, CaseIntakeResult, run_case_intake
from gemini_key_pool import execute_with_key_rotation, get_api_keys
from ocr_pipeline import OcrExtractionResult, OcrProcessingError, process_pdf_ocr
from vector_search import VectorSearchError, VectorSearchResult, search_legal_corpus

load_dotenv()

logger = logging.getLogger("lexora.legal_analyzer")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_FILING_CHARS = 150_000
MAX_SUMMARY_CHARS = 300
JUDICIAL_DISCLAIMER = (
    "AI-assisted judicial decision-support brief grounded strictly in the uploaded filing "
    "and verified statutory/precedent corpus. Final adjudication rests solely with the presiding Judge."
)

# Post-processing caps (bounds are enforced in Python, never in the Gemini schema).
_CAPS = {
    "past_hearings": 25,
    "future_hearings": 15,
    "legal_issues": 10,
    "relevant_precedents": 6,
    "arguments_in_favour": 10,
    "counter_arguments": 10,
    "suggested_next_steps": 10,
    "landmark_statements": 10,
    "extracted_deadlines": 10,
}

_CASE_TYPE_MAP: dict[str, Literal["Criminal", "Cyber", "Constitutional", "Civil & Property"]] = {
    "criminal": "Criminal",
    "cyber": "Cyber",
    "constitutional": "Constitutional",
    "civil & property": "Civil & Property",
    "civil and property": "Civil & Property",
    "civil": "Civil & Property",
    "property": "Civil & Property",
}


class LegalAnalysisError(Exception):
    """Raised on missing configuration or persistent Gemini API / schema failures."""


# --------------------------------------------------------------------------- #
# Models (LLM-schema-safe: flat, no dict fields, no array bounds, no recursion)
# --------------------------------------------------------------------------- #


class HearingRecord(BaseModel):
    date_text: str | None = None
    date_iso: str | None = None
    summary: str
    order_or_outcome: str | None = None
    source: Literal["filing", "reminder_service"] = "filing"
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class LegalIssueItem(BaseModel):
    issue_number: int
    issue_title: str
    description: str
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class RelevantPrecedent(BaseModel):
    case_name: str
    corpus_citation_id: str
    legal_principle: str
    how_it_supports_current_case: str
    filing_citations: list[str] = Field(default_factory=list)


class GroundedArgument(BaseModel):
    point: str
    supporting_basis: str
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class SuggestedNextStep(BaseModel):
    step: str
    basis_type: Literal["past_data", "today_data", "future_prediction", "combined"] = "combined"
    rationale: str
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class LandmarkStatement(BaseModel):
    statement: str
    legal_significance: str
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class CaseOutcome(BaseModel):
    outcome: Literal["WIN", "LOSE", "PARTIALLY_ALLOWED", "DISPOSED"] | None = None
    winning_party: str | None = None
    losing_party: str | None = None
    disposition_summary: str
    operative_relief: str | None = None
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class LegalDeadlineItem(BaseModel):
    deadline_type: Literal[
        "HEARING_DATE", "LIMITATION_EXPIRY", "BAIL_OR_REMAND_DATE", "COMPLIANCE_OR_REPLY_DATE", "OTHER"
    ]
    title: str
    due_date_iso: str | None = None
    relative_rule_text: str | None = None
    urgency_note: str
    filing_citations: list[str] = Field(default_factory=list)
    corpus_citations: list[str] = Field(default_factory=list)


class _LlmLegalAnalysis(BaseModel):
    """Flat schema passed to Gemini response_schema (no dict fields, no bounds, no recursion)."""

    case_name: str | None
    case_status: Literal["OPEN", "CLOSED"] | None
    case_type: Literal["Criminal", "Cyber", "Constitutional", "Civil & Property"] | None
    past_hearings: list[HearingRecord]
    future_hearings: list[HearingRecord]
    case_summary: str | None
    legal_issues: list[LegalIssueItem]
    relevant_precedents: list[RelevantPrecedent]
    arguments_in_favour: list[GroundedArgument]
    counter_arguments: list[GroundedArgument]
    suggested_next_steps: list[SuggestedNextStep]
    landmark_statements: list[LandmarkStatement]
    case_outcome: CaseOutcome | None
    extracted_deadlines: list[LegalDeadlineItem]


class CitationLookupEntry(BaseModel):
    citation_id: str
    source_type: Literal["filing", "corpus"]
    display_title: str
    act_or_document: str
    corpus: str
    page_start: int
    page_end: int
    line_number: int | None = None
    text: str


class LegalAnalysisReport(BaseModel):
    filename: str
    file_hash: str
    analysis_status: Literal["completed", "partial_ocr_completed", "rejected_unreadable"]
    can_render_report: bool
    rejection_reason: str | None = None
    quality_warnings: list[str] = Field(default_factory=list)

    # Required Frontend Output JSON Contract
    case_name: str | None = None
    case_status: Literal["OPEN", "CLOSED"] | None = None
    case_type: Literal["Criminal", "Cyber", "Constitutional", "Civil & Property"] | None = None
    past_hearings: list[HearingRecord] = Field(default_factory=list)
    future_hearings: list[HearingRecord] = Field(default_factory=list)
    case_summary: str | None = None
    legal_issues: list[LegalIssueItem] = Field(default_factory=list)
    relevant_precedents: list[RelevantPrecedent] = Field(default_factory=list)
    arguments_in_favour: list[GroundedArgument] = Field(default_factory=list)
    counter_arguments: list[GroundedArgument] = Field(default_factory=list)
    suggested_next_steps: list[SuggestedNextStep] = Field(default_factory=list)
    landmark_statements: list[LandmarkStatement] = Field(default_factory=list)
    case_outcome: CaseOutcome | None = None

    # Grounding, Deadlines, and Offline Citation Resolution
    extracted_deadlines: list[LegalDeadlineItem] = Field(default_factory=list)
    crosswalk_bridges_used: list[dict] = Field(default_factory=list)
    citation_lookup: dict[str, CitationLookupEntry] = Field(default_factory=dict)
    unverified_citations_flagged: list[str] = Field(default_factory=list)
    judicial_disclaimer: str = JUDICIAL_DISCLAIMER
    model_used: str


# --------------------------------------------------------------------------- #
# Deterministic citation verification
# --------------------------------------------------------------------------- #

_BRACKET = re.compile(r"\[([^\[\]]{1,300})\]")
_FILING_LIKE = re.compile(r"^Filing\b", re.IGNORECASE)
_FILING_EXACT = re.compile(r"^Filing\s+P(\d+):L(\d+)$", re.IGNORECASE)
_FILING_RANGE = re.compile(r"^Filing\s+P(\d+):L(\d+)\s*[-\u2013]\s*L?(\d+)$", re.IGNORECASE)
_BARE_FILING = re.compile(r"^P\d+:L\d+$", re.IGNORECASE)
_CORPUS_LIKE = re.compile(
    r"^(?:CONST|BNSS|BNS|BSA|LIMITATION|IT|DPDP|CGST|TPA|SRA|ICA|IPC|CRPC|CrPC|IEA|CPC|XWALK|PREC)"
    r"-[A-Za-z0-9][\w\-.()]*$"
)
_FILING_LIST_KEYS = {"filing_citations", "supporting_filing_citations"}
_CORPUS_LIST_KEYS = {"corpus_citations"}


class _CitationVerifier:
    """Validates [Filing ...] and corpus-ID tags in text and list fields against real sources."""

    def __init__(self, filing_keys: set[str], corpus_ids: set[str]) -> None:
        self.filing_keys = filing_keys
        self.corpus_ids = corpus_ids
        self._corpus_upper = {c.upper(): c for c in corpus_ids}
        self.flagged: list[str] = []
        self.used_filing: list[str] = []
        self.used_corpus: list[str] = []

    # -- helpers ----------------------------------------------------------- #
    def _flag(self, key: str) -> None:
        if key and key not in self.flagged:
            self.flagged.append(key)

    def _mark(self, kind: str, key: str) -> None:
        bucket = self.used_filing if kind == "filing" else self.used_corpus
        if key not in bucket:
            bucket.append(key)

    @staticmethod
    def _prep(part: str) -> str:
        p = re.sub(r"\s+", " ", part.strip())
        if _BARE_FILING.match(p):
            p = "Filing " + p
        return p

    @staticmethod
    def _kind(part: str) -> str | None:
        if _FILING_LIKE.match(part):
            return "filing"
        if _CORPUS_LIKE.match(part):
            return "corpus"
        return None

    def _resolve_filing(self, p: str) -> list[str]:
        m = _FILING_EXACT.match(p)
        if m:
            key = f"Filing P{int(m.group(1))}:L{int(m.group(2))}"
            return [key] if key in self.filing_keys else []
        m = _FILING_RANGE.match(p)
        if m:
            page, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if b < a or b - a > 40:
                return []
            keys = [f"Filing P{page}:L{n}" for n in range(a, b + 1)]
            return [k for k in keys if k in self.filing_keys]
        return []

    def _resolve_corpus(self, p: str) -> list[str]:
        if p in self.corpus_ids:
            return [p]
        original = self._corpus_upper.get(p.upper())
        return [original] if original else []

    def _resolve(self, p: str, kind: str) -> list[str]:
        keys = self._resolve_filing(p) if kind == "filing" else self._resolve_corpus(p)
        for k in keys:
            self._mark(kind, k)
        if not keys:
            self._flag(p)
        return keys

    # -- public ------------------------------------------------------------ #
    def clean_text(self, text: str) -> str:
        def repl(match: re.Match[str]) -> str:
            parts = [self._prep(p) for p in re.split(r"[;,]", match.group(1)) if p.strip()]
            kinds = [self._kind(p) for p in parts]
            if not any(kinds):
                return match.group(0)  # not a citation tag (e.g. quoted statutory text)
            out: list[str] = []
            for p, k in zip(parts, kinds):
                if k is None:
                    continue
                out.extend(self._resolve(p, k))
            return "".join(f"[{k}]" for k in out)

        cleaned = _BRACKET.sub(repl, text)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
        return cleaned.strip()

    def clean_list(self, items: Any, expected: str) -> list[str]:
        out: list[str] = []
        for item in items or []:
            s = str(item).strip().strip("[]").strip()
            for raw in re.split(r"[;,]", s):
                p = self._prep(raw)
                if not p:
                    continue
                kind = self._kind(p)
                if kind != expected:
                    self._flag(p)
                    continue
                for k in self._resolve(p, kind):
                    if k not in out:
                        out.append(k)
        return out

    def walk(self, value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {k: self.walk(v, k) for k, v in value.items()}
        if isinstance(value, list):
            if key in _FILING_LIST_KEYS:
                return self.clean_list(value, "filing")
            if key in _CORPUS_LIST_KEYS:
                return self.clean_list(value, "corpus")
            return [self.walk(v, key) for v in value]
        if isinstance(value, str):
            if key in ("corpus_citation_id", "case_status", "case_type", "outcome", "source", "basis_type"):
                return value
            return self.clean_text(value)
        return value


# --------------------------------------------------------------------------- #
# Summary length & date helpers
# --------------------------------------------------------------------------- #

_ANY_VALID_TAG_RE = re.compile(r"\[(?:Filing P\d+:L\d+|[A-Za-z]+-[A-Za-z0-9][\w\-.()]*)\]")


def _truncate_summary_safely(summary: str | None, max_len: int = MAX_SUMMARY_CHARS) -> str | None:
    """
    Guarantee len(summary) <= max_len without breaking valid citation tags or truncating mid-word.
    """
    if summary is None:
        return None
    text = re.sub(r"\s+", " ", summary).strip()
    if not text:
        return None
    if len(text) <= max_len:
        return text

    # Collect trailing citation tags (or first surviving tag) so we preserve citation grounding.
    trailing_match = re.search(r"(?:\s*\[(?:Filing P\d+:L\d+|[A-Za-z]+-[A-Za-z0-9][\w\-.()]*)\])+\s*$", text)
    if trailing_match:
        tags_raw = _ANY_VALID_TAG_RE.findall(trailing_match.group(0))
        prose = text[: trailing_match.start()].strip()
    else:
        tags_raw = _ANY_VALID_TAG_RE.findall(text)[:2]
        prose = _ANY_VALID_TAG_RE.sub("", text)
        prose = re.sub(r"\s+", " ", prose).strip()

    # Keep as many tags as fit while reserving room for meaningful prose.
    chosen_tags: list[str] = []
    for tag in tags_raw:
        candidate = "".join(chosen_tags + [tag])
        if len(candidate) + 40 <= max_len:
            chosen_tags.append(tag)
        else:
            break
    tag_suffix = (" " + "".join(chosen_tags)) if chosen_tags else ""

    # Remove any inline bracket tags inside prose so slicing cannot cut a tag in half.
    clean_prose = _ANY_VALID_TAG_RE.sub("", prose)
    clean_prose = re.sub(r"\s+", " ", clean_prose).strip()

    budget = max_len - len(tag_suffix)
    if len(clean_prose) <= budget:
        return (clean_prose + tag_suffix).strip()[:max_len]

    ellipsis = "..."
    cut_budget = max(1, budget - len(ellipsis))
    prefix = clean_prose[:cut_budget]
    # Trim back to last word boundary so we never cut mid-word.
    if " " in prefix:
        prefix = prefix.rsplit(" ", 1)[0]
    prefix = prefix.rstrip(" ,;:-([")
    result = f"{prefix}{ellipsis}{tag_suffix}".strip()
    # Final hard safety guard (guaranteed <= max_len with intact brackets).
    if len(result) > max_len:
        result = result[:max_len].rstrip()
    return result


def _validate_iso_date(raw: Any, label: str, warnings: list[str]) -> str | None:
    iso = str(raw or "").strip()
    if not iso:
        return None
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso):
            raise ValueError("not YYYY-MM-DD")
        return date.fromisoformat(iso).isoformat()
    except ValueError:
        warnings.append(f"{label}: invalid ISO date '{iso}' removed.")
        return None


# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #

_SYSTEM_INSTRUCTION = """You are a strict closed-world judicial decision-support analyst for Indian courts (Lexora / "Judicial Backlog Brain").
You analyze ONE uploaded court filing together with retrieved statutory, constitutional, crosswalk, and precedent passages from Qdrant Cloud.

CRITICAL ZERO-HALLUCINATION & CLOSED-WORLD RAG RULES:
1. ONLY TWO SOURCES OF TRUTH EXIST:
   (a) The uploaded FILING TEXT (each line tagged as [Filing P#:L#]).
   (b) The RETRIEVED CORPUS passages (each tagged with an ID from VALID CORPUS CITATION IDS).
   NEVER invent, extrapolate, or rely on pre-trained legal memory for case names, dates, parties, section equivalents, holdings, or outcomes.
2. NULL IS ACCEPTABLE; GUESSING IS FORBIDDEN:
   If any field (case_name, case_status, case_type, hearing dates, outcome, etc.) is not explicitly supported by the filing or retrieved corpus, return null (or [] for lists).
3. 100% MANDATORY CITATIONS:
   - Every factual claim from the filing MUST include inline [Filing P#:L#] tags that exist verbatim in FILING TEXT, and repeat bare keys (e.g. "Filing P1:L4") in `filing_citations`.
   - Every statutory, constitutional, crosswalk, or precedent claim MUST include inline corpus tags (e.g. [BNSS-483], [BNS-318(4)], [CONST-ART-21], [XWALK-...], [PREC-...]) from VALID CORPUS CITATION IDS, and repeat bare IDs in `corpus_citations`.
   - Put each tag in its own square brackets. Never merge or invent tags.

REQUIRED OUTPUT FIELDS:
1. `case_name`: Official case title / parties from the filing (or null if not stated).
2. `case_status`: Strictly "OPEN" or "CLOSED" based ONLY on the filing's procedural posture/order (e.g. pending bail/writ/trial application = "OPEN"; final judgment/disposed/allowed/dismissed final order = "CLOSED"; null if genuinely indeterminate).
3. `case_type`: Strictly one of "Criminal", "Cyber", "Constitutional", "Civil & Property" (or null if not determinable).
4. `past_hearings`: Chronological list of past hearings, dates, orders, and procedural history explicitly recorded in the uploaded PDF (each cited to [Filing P#:L#]; [] if none appear).
5. `future_hearings`: Scheduled upcoming hearing dates/listings explicitly present in the filing (MUST be [] if case_status is "CLOSED").
6. `case_summary`: Concise summary STRICTLY <= 300 characters INCLUDING spaces and citation tags, grounded in the filing with [Filing P#:L#] citations. Aim for 200-270 characters so it never exceeds 300.
7. `legal_issues`: Target 5 to 10 distinct legal issues / problem points arising from the filing (numbered 1..N). If the filing genuinely contains fewer than 5 distinct legal issues, return ONLY those actually supported by the text—NEVER pad with invented issues.
8. `relevant_precedents`: Past similar judgments retrieved from Qdrant (`PREC-*` chunks ONLY). `corpus_citation_id` MUST be an exact retrieved `PREC-*` ID. Explain clearly how each precedent supports or applies to the current case, citing both [PREC-...] and [Filing P#:L#]. If ZERO `PREC-*` chunks were retrieved, return [].
9. `arguments_in_favour`: Arguments supporting the petitioner/applicant/prosecution derived strictly from the current uploaded filing ([Filing P#:L#]) and backed by retrieved statutory/precedent chunks.
10. `counter_arguments`: Predicted / respondent / State / defence counter-arguments grounded strictly in the filing's facts ([Filing P#:L#]) and retrieved statutes, crosswalks, and precedents—never invented from outside memory.
11. STRICT OPEN VS. CLOSED CONDITIONAL LOGIC (MANDATORY):
   - When `case_status == "OPEN"`:
     * Populate `suggested_next_steps`: Actionable procedural and judicial next steps synthesized strictly from past hearing/order data in the filing + today's current filing posture + future prediction grounded in retrieved statutes/precedents.
     * Set `landmark_statements` to [] and `case_outcome` to null.
   - When `case_status == "CLOSED"`:
     * Set `future_hearings` to [], `suggested_next_steps` to [], and `extracted_deadlines` to [].
     * Populate `landmark_statements`: Key landmark observations, ratio decidendi, and binding legal statements from the closed judgment/order (cited to [Filing P#:L#] and supporting corpus IDs).
     * Populate `case_outcome`: Final disposition / win-or-lose outcome data (`outcome` in {"WIN","LOSE","PARTIALLY_ALLOWED","DISPOSED"}, `winning_party`, `losing_party`, `disposition_summary`, `operative_relief`, cited strictly to [Filing P#:L#]).
12. `extracted_deadlines`: For OPEN cases only, list hearing dates, bail/remand dates, compliance/reply dates, and limitation expiries with explicit "YYYY-MM-DD" `due_date_iso` (or null + `relative_rule_text`). Return [] for CLOSED cases or if none exist.

Output valid JSON only, matching the provided schema."""


def _intake_payload_text(intake: CaseIntakeResult) -> str:
    try:
        payload: Any = intake.build_call2_payload()
    except Exception:  # noqa: BLE001
        payload = intake.model_dump()
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump()
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, default=str, indent=1)


def _build_prompt(
    ocr: OcrExtractionResult,
    intake: CaseIntakeResult,
    search: VectorSearchResult,
    warnings: list[str],
) -> str:
    filing_text = ocr.tagged_text or ""
    if len(filing_text) > MAX_FILING_CHARS:
        filing_text = filing_text[:MAX_FILING_CHARS]
        warnings.append(f"Filing text truncated to {MAX_FILING_CHARS} characters for analysis.")
    precedent_ids = [c.citation_id for c in search.chunks if c.corpus == "precedent" or c.citation_id.startswith("PREC-")]
    valid_ids = sorted(search.get_valid_citation_ids())
    precedent_note = (
        f"{len(precedent_ids)} precedent chunk(s) retrieved: {', '.join(precedent_ids)}"
        if precedent_ids
        else "ZERO precedent chunks retrieved -> relevant_precedents MUST be []."
    )
    return (
        "=== CASE INTAKE SUMMARY (from Call 1) ===\n"
        f"{_intake_payload_text(intake)}\n\n"
        "=== FILING TEXT (each line carries its [Filing P#:L#] tag) ===\n"
        f"{filing_text}\n\n"
        "=== RETRIEVED CORPUS ===\n"
        f"{search.build_call2_context() or '(no corpus chunks retrieved)'}\n\n"
        "=== VALID CORPUS CITATION IDS ===\n"
        f"{', '.join(valid_ids) if valid_ids else '(none)'}\n\n"
        "=== PRECEDENT STATUS ===\n"
        f"{precedent_note}\n\n"
        "Produce the strictly grounded Lexora JSON analysis now."
    )


# --------------------------------------------------------------------------- #
# Gemini call
# --------------------------------------------------------------------------- #


def _is_retryable(exc: Exception) -> bool:
    code = str(getattr(exc, "code", "") or getattr(exc, "status_code", "") or "")
    if code in ("429", "503"):
        return True
    msg = str(exc).upper()
    return any(t in msg for t in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED"))


def _call_gemini(model: str, prompt: str) -> _LlmLegalAnalysis:
    if not get_api_keys():
        raise LegalAnalysisError("Missing required environment variable: GEMINI_API_KEY or GEMINI_API_KEYS")
    delays = (3.0, 6.0)

    for attempt in range(len(delays) + 1):
        try:
            response = execute_with_key_rotation(
                lambda c: c.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=_SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=_LlmLegalAnalysis,
                        max_output_tokens=8192,
                    ),
                ),
                label="LegalAnalyzer",
            )
        except Exception as exc:  # noqa: BLE001
            if _is_retryable(exc) and attempt < len(delays):
                logger.warning("Gemini call failed (%s); retrying in %.0fs", exc, delays[attempt])
                time.sleep(delays[attempt])
                continue
            raise LegalAnalysisError(f"Gemini analysis call failed: {exc}") from exc

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, _LlmLegalAnalysis):
            return parsed

        finish = ""
        try:
            finish = str(response.candidates[0].finish_reason)
        except Exception:  # noqa: BLE001
            pass
        try:
            text = (response.text or "").strip()
        except Exception as exc:  # noqa: BLE001
            raise LegalAnalysisError(f"Gemini returned no readable text (finish_reason={finish}): {exc}") from exc
        if not text:
            raise LegalAnalysisError(f"Gemini returned an empty response (finish_reason={finish}).")
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
        try:
            return _LlmLegalAnalysis.model_validate(json.loads(text))
        except ValueError as exc:  # JSONDecodeError and pydantic ValidationError
            raise LegalAnalysisError(
                f"Gemini output failed schema validation (finish_reason={finish}): {exc}"
            ) from exc

    raise LegalAnalysisError("Gemini analysis call failed after retries.")  # pragma: no cover


# --------------------------------------------------------------------------- #
# Deterministic post-processing & schema enforcement
# --------------------------------------------------------------------------- #


def _normalize_case_status(raw: Any) -> Literal["OPEN", "CLOSED"] | None:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if s in ("OPEN", "PENDING"):
        return "OPEN"
    if s in ("CLOSED", "CLOSE", "DISPOSED"):
        return "CLOSED"
    return None


def _normalize_case_type(raw: Any) -> Literal["Criminal", "Cyber", "Constitutional", "Civil & Property"] | None:
    if raw is None:
        return None
    return _CASE_TYPE_MAP.get(str(raw).strip().lower())


def _clean_hearings(
    items: list[dict[str, Any]],
    *,
    cap: int,
    label_prefix: str,
    warnings: list[str],
) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for idx, h in enumerate(items or [], start=1):
        summary = str(h.get("summary") or "").strip()
        if not summary:
            continue
        h["summary"] = summary
        h["date_text"] = str(h.get("date_text") or "").strip() or None
        h["date_iso"] = _validate_iso_date(h.get("date_iso"), f"{label_prefix}[{idx}]", warnings)
        h["order_or_outcome"] = str(h.get("order_or_outcome") or "").strip() or None
        h["source"] = "reminder_service" if h.get("source") == "reminder_service" else "filing"
        cleaned.append(h)
    return cleaned[:cap]


def _postprocess(
    llm: _LlmLegalAnalysis,
    ocr: OcrExtractionResult,
    search: VectorSearchResult,
    verifier: _CitationVerifier,
    warnings: list[str],
) -> dict[str, Any]:
    data = verifier.walk(llm.model_dump())

    chunk_by_id = {c.citation_id: c for c in search.chunks}
    precedent_ids = {
        cid for cid, c in chunk_by_id.items() if c.corpus == "precedent" or cid.startswith("PREC-")
    }

    # 1. Core metadata normalization.
    data["case_name"] = str(data.get("case_name") or "").strip() or None
    case_status = _normalize_case_status(data.get("case_status"))
    data["case_status"] = case_status
    data["case_type"] = _normalize_case_type(data.get("case_type"))

    # 2. Enforce case_summary <= 300 characters without breaking citation tags or cutting mid-word.
    raw_summary = data.get("case_summary")
    if isinstance(raw_summary, str) and len(raw_summary.strip()) > MAX_SUMMARY_CHARS:
        warnings.append(
            f"case_summary exceeded {MAX_SUMMARY_CHARS} characters ({len(raw_summary.strip())}) "
            "and was deterministically trimmed while preserving valid citations."
        )
    data["case_summary"] = _truncate_summary_safely(raw_summary, MAX_SUMMARY_CHARS)

    # 3. Past hearings.
    data["past_hearings"] = _clean_hearings(
        data.get("past_hearings", []),
        cap=_CAPS["past_hearings"],
        label_prefix="past_hearings",
        warnings=warnings,
    )

    # 4. Legal issues (renumber cleanly 1..N, keep only non-empty).
    issues: list[dict[str, Any]] = []
    for item in data.get("legal_issues", []):
        title = str(item.get("issue_title") or "").strip()
        desc = str(item.get("description") or "").strip()
        if not title and not desc:
            continue
        issues.append(
            {
                "issue_number": len(issues) + 1,
                "issue_title": title or f"Legal Issue {len(issues) + 1}",
                "description": desc or title,
                "filing_citations": item.get("filing_citations", []),
                "corpus_citations": item.get("corpus_citations", []),
            }
        )
        if len(issues) >= _CAPS["legal_issues"]:
            break
    data["legal_issues"] = issues

    # 5. Relevant precedents: hard anti-hallucination gate (PREC-* retrieved chunks only).
    precedents: list[dict[str, Any]] = []
    if precedent_ids:
        for pa in data.get("relevant_precedents", []):
            raw_id = str(pa.get("corpus_citation_id", "")).strip().strip("[]").strip()
            resolved = verifier._resolve_corpus(raw_id)  # noqa: SLF001
            if not resolved or resolved[0] not in precedent_ids:
                verifier._flag(raw_id)  # noqa: SLF001
                continue
            cid = resolved[0]
            verifier._mark("corpus", cid)  # noqa: SLF001
            pa["corpus_citation_id"] = cid
            if chunk_by_id[cid].case_name:
                pa["case_name"] = chunk_by_id[cid].case_name
            if not str(pa.get("how_it_supports_current_case") or "").strip():
                continue
            precedents.append(pa)
    elif data.get("relevant_precedents"):
        warnings.append("Model returned relevant_precedents although no PREC-* chunks were retrieved; discarded.")
    data["relevant_precedents"] = precedents[: _CAPS["relevant_precedents"]]

    # 6. Arguments in favour & counter arguments.
    data["arguments_in_favour"] = [
        a for a in data.get("arguments_in_favour", []) if str(a.get("point") or "").strip()
    ][: _CAPS["arguments_in_favour"]]

    data["counter_arguments"] = [
        a for a in data.get("counter_arguments", []) if str(a.get("point") or "").strip()
    ][: _CAPS["counter_arguments"]]

    # 7. Deadlines validation.
    deadlines: list[dict[str, Any]] = []
    for d in data.get("extracted_deadlines", []):
        title = str(d.get("title", "")).strip()
        if not title:
            continue
        iso = _validate_iso_date(d.get("due_date_iso"), f"Deadline '{title}'", warnings)
        if iso and not (d.get("filing_citations") or d.get("corpus_citations")):
            warnings.append(f"Deadline '{title}' date removed: no verified citation supports it.")
            iso = None
        d["due_date_iso"] = iso
        d["relative_rule_text"] = str(d.get("relative_rule_text") or "").strip() or None
        deadlines.append(d)
    data["extracted_deadlines"] = deadlines[: _CAPS["extracted_deadlines"]]

    # 8. Strict Open vs. Closed mutual exclusion enforcement.
    if case_status == "CLOSED":
        # Suppress ALL future predictions, future hearings, next steps, and active deadlines.
        if data.get("future_hearings") or data.get("suggested_next_steps") or data.get("extracted_deadlines"):
            warnings.append(
                "CLOSED case rule enforced: future_hearings, suggested_next_steps, and active deadlines suppressed."
            )
        data["future_hearings"] = []
        data["suggested_next_steps"] = []
        data["extracted_deadlines"] = []

        data["landmark_statements"] = [
            ls for ls in data.get("landmark_statements", []) if str(ls.get("statement") or "").strip()
        ][: _CAPS["landmark_statements"]]

        outcome = data.get("case_outcome")
        if isinstance(outcome, dict) and str(outcome.get("disposition_summary") or "").strip():
            raw_out = str(outcome.get("outcome") or "").strip().upper()
            if raw_out not in ("WIN", "LOSE", "PARTIALLY_ALLOWED", "DISPOSED"):
                outcome["outcome"] = None
            else:
                outcome["outcome"] = raw_out
            data["case_outcome"] = outcome
        else:
            data["case_outcome"] = None

    elif case_status == "OPEN":
        # Suppress closed-only fields (landmark_statements & win/lose case_outcome).
        if data.get("landmark_statements") or data.get("case_outcome"):
            warnings.append(
                "OPEN case rule enforced: landmark_statements and case_outcome suppressed (valid only for CLOSED cases)."
            )
        data["landmark_statements"] = []
        data["case_outcome"] = None

        data["future_hearings"] = _clean_hearings(
            data.get("future_hearings", []),
            cap=_CAPS["future_hearings"],
            label_prefix="future_hearings",
            warnings=warnings,
        )
        data["suggested_next_steps"] = [
            s for s in data.get("suggested_next_steps", []) if str(s.get("step") or "").strip()
        ][: _CAPS["suggested_next_steps"]]

    else:
        # Indeterminate case_status: win/lose outcome is strictly valid ONLY for CLOSED cases.
        data["landmark_statements"] = []
        data["case_outcome"] = None
        data["future_hearings"] = _clean_hearings(
            data.get("future_hearings", []),
            cap=_CAPS["future_hearings"],
            label_prefix="future_hearings",
            warnings=warnings,
        )
        data["suggested_next_steps"] = [
            s for s in data.get("suggested_next_steps", []) if str(s.get("step") or "").strip()
        ][: _CAPS["suggested_next_steps"]]

    return data


def _build_citation_lookup(
    verifier: _CitationVerifier,
    ocr: OcrExtractionResult,
    search: VectorSearchResult,
    extra_corpus_ids: list[str],
) -> dict[str, CitationLookupEntry]:
    lookup: dict[str, CitationLookupEntry] = {}
    for key in verifier.used_filing:
        m = re.match(r"^Filing P(\d+):L(\d+)$", key)
        page, line = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        lookup[key] = CitationLookupEntry(
            citation_id=key,
            source_type="filing",
            display_title=f"Uploaded Filing \u2014 Page {page}, Line {line}",
            act_or_document=ocr.filename,
            corpus="filing",
            page_start=page,
            page_end=page,
            line_number=line if line > 0 else None,
            text=ocr.citation_map.get(key, ""),
        )
    corpus_meta = search.build_citation_lookup()
    for cid in list(verifier.used_corpus) + extra_corpus_ids:
        meta = corpus_meta.get(cid)
        if not meta or cid in lookup:
            continue
        lookup[cid] = CitationLookupEntry(
            citation_id=cid,
            source_type="corpus",
            display_title=meta["display_title"],
            act_or_document=meta["act_name"],
            corpus=meta["corpus"],
            page_start=meta["page_start"],
            page_end=meta["page_end"],
            line_number=None,
            text=meta["text"],
        )
    return lookup


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


def analyze_case(
    ocr_result: OcrExtractionResult,
    intake_result: CaseIntakeResult,
    search_result: VectorSearchResult,
    model_name: str | None = None,
) -> LegalAnalysisReport:
    model = (model_name or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL

    # Zero-quota early rejection.
    if not intake_result.can_proceed_downstream or intake_result.document_status == "unreadable":
        reason = (
            getattr(intake_result, "overall_quality_note", None)
            or "Document is unreadable or not a valid legal filing."
        )
        return LegalAnalysisReport(
            filename=ocr_result.filename,
            file_hash=ocr_result.file_hash,
            analysis_status="rejected_unreadable",
            can_render_report=False,
            rejection_reason=reason,
            quality_warnings=list(ocr_result.warnings or []),
            model_used=model,
        )

    warnings: list[str] = list(ocr_result.warnings or [])
    note = getattr(intake_result, "overall_quality_note", None)
    if intake_result.document_status == "partial" and note:
        warnings.append(str(note))
    warnings.extend(search_result.warnings or [])
    if not search_result.chunks:
        warnings.append("No statutory or precedent corpus chunks were retrieved; analysis rests on the filing alone.")

    prompt = _build_prompt(ocr_result, intake_result, search_result, warnings)
    llm = _call_gemini(model, prompt)

    verifier = _CitationVerifier(
        filing_keys=set(ocr_result.citation_map.keys()),
        corpus_ids=set(search_result.get_valid_citation_ids()),
    )
    data = _postprocess(llm, ocr_result, search_result, verifier, warnings)

    bridges = [b.model_dump() for b in search_result.crosswalk_bridges]
    bridge_ids = [
        b["crosswalk_citation_id"]
        for b in bridges
        if b.get("crosswalk_citation_id") in verifier.corpus_ids
    ]
    lookup = _build_citation_lookup(verifier, ocr_result, search_result, bridge_ids)

    if not verifier.used_filing:
        warnings.append("No verifiable filing citations were produced; treat the analysis with caution.")
    if verifier.flagged:
        warnings.append(f"{len(verifier.flagged)} unverifiable citation(s) were removed from the report.")

    return LegalAnalysisReport(
        filename=ocr_result.filename,
        file_hash=ocr_result.file_hash,
        analysis_status="partial_ocr_completed" if intake_result.document_status == "partial" else "completed",
        can_render_report=True,
        quality_warnings=list(dict.fromkeys(w for w in warnings if w)),
        case_name=data["case_name"],
        case_status=data["case_status"],
        case_type=data["case_type"],
        past_hearings=[HearingRecord.model_validate(h) for h in data["past_hearings"]],
        future_hearings=[HearingRecord.model_validate(h) for h in data["future_hearings"]],
        case_summary=data["case_summary"],
        legal_issues=[LegalIssueItem.model_validate(i) for i in data["legal_issues"]],
        relevant_precedents=[RelevantPrecedent.model_validate(p) for p in data["relevant_precedents"]],
        arguments_in_favour=[GroundedArgument.model_validate(a) for a in data["arguments_in_favour"]],
        counter_arguments=[GroundedArgument.model_validate(a) for a in data["counter_arguments"]],
        suggested_next_steps=[SuggestedNextStep.model_validate(s) for s in data["suggested_next_steps"]],
        landmark_statements=[LandmarkStatement.model_validate(ls) for ls in data["landmark_statements"]],
        case_outcome=CaseOutcome.model_validate(data["case_outcome"]) if data.get("case_outcome") else None,
        extracted_deadlines=[LegalDeadlineItem.model_validate(d) for d in data["extracted_deadlines"]],
        crosswalk_bridges_used=bridges,
        citation_lookup=lookup,
        unverified_citations_flagged=list(verifier.flagged),
        model_used=model,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] in ("-h", "--help"):
        print("Usage: python legal_analyzer.py <sample_filing.pdf>", file=sys.stderr)
        return 2
    pdf_path = Path(argv[1])
    if not pdf_path.is_file():
        print(f"File not found: {pdf_path}", file=sys.stderr)
        return 2

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        ocr_result = process_pdf_ocr(filename=pdf_path.name, pdf_bytes=pdf_path.read_bytes())
        intake_result = run_case_intake(ocr_result)
        search_result = search_legal_corpus(intake_result)
        report = analyze_case(ocr_result, intake_result, search_result)
    except (OcrProcessingError, CaseIntakeError, LegalAnalysisError, VectorSearchError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
