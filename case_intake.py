"""
case_intake.py - Judicial Backlog Brain / Lexora (Indian Legal AI backend)

Gemini Call 1 of the 2-call pipeline. ONE Gemini call produces:
    1. Seven self-contained legal sections (citation-grounded).
    2. `extracted_provisions`: statutes/articles explicitly written in the filing,
       tagged for BNS/BNSS/BSA <-> IPC/CrPC/IEA crosswalk lookup in Qdrant.
    3. `rag_search_queries`: multi-tier (exact / focused / broad) queries for
       the statute, constitution, precedent, procedure and crosswalk corpora.
    4. `final_analysis_query`: master instruction for Call 2 (legal_analyzer.py).

Guarantees (all enforced in Python, not just in the prompt):
    * Local pre-check rejects empty/corrupted OCR before any API quota is used.
    * Every citation key is verified against `ocr_result.citation_map`.
    * Provisions must be traceable to the OCR text; crosswalk flags are recomputed locally.
    * Queries citing section/article numbers that are not in the filing are dropped.
    * A crosswalk "exact" query is guaranteed whenever crosswalk provisions exist.

CLI test:
    python case_intake.py sample.pdf
"""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, model_validator

from gemini_key_pool import execute_with_key_rotation, get_api_keys
from ocr_pipeline import OcrExtractionResult, OcrProcessingError, process_pdf_ocr

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
RETRY_DELAYS_SECONDS = (3, 6)  # max 2 retries, exponential backoff
MAX_OUTPUT_TOKENS = 8192

MIN_ALNUM_CHARS = 30
MAX_NOISE_RATIO = 0.45

MIN_QUERIES = 4
MAX_QUERIES = 8
MIN_QUERY_WORDS = 5   # anything shorter is discarded as junk
MAX_QUERY_WORDS = 24  # longer queries are truncated

NOT_PRESENT_REASON = "Not mentioned in the uploaded filing"

CROSSWALK_ACT_CODES: frozenset[str] = frozenset({"BNS", "BNSS", "BSA", "IPC", "CrPC", "IEA"})

SECTION_TITLES: dict[str, str] = {
    "case_background_and_facts": "Case Background & Facts",
    "legal_issues_and_questions": "Legal Issues & Questions",
    "applicable_laws_and_provisions": "Applicable Laws & Provisions",
    "judicial_precedents_and_interpretations": "Judicial Precedents & Interpretations",
    "arguments_and_counterarguments": "Arguments & Counterarguments",
    "evidence_and_documentation": "Evidence & Documentation",
    "procedural_and_limitation_considerations": "Procedural & Limitation Considerations",
}
SECTION_FIELDS: tuple[str, ...] = tuple(SECTION_TITLES.keys())


class CaseIntakeError(Exception):
    """Raised when case intake cannot be completed (config error or API failure)."""


# --------------------------------------------------------------------------- #
# Pydantic models (LLM-schema-safe: flat, no dict fields, no array bounds)
# --------------------------------------------------------------------------- #
class LegalSectionChunk(BaseModel):
    section_title: str
    status: Literal["complete", "partial", "not_present", "not_readable"]
    is_usable_for_downstream: bool
    summary: str | None
    key_points: list[str] | None
    citations: list[str]
    status_reason: str | None


class SevenLegalSections(BaseModel):
    case_background_and_facts: LegalSectionChunk
    legal_issues_and_questions: LegalSectionChunk
    applicable_laws_and_provisions: LegalSectionChunk
    judicial_precedents_and_interpretations: LegalSectionChunk
    arguments_and_counterarguments: LegalSectionChunk
    evidence_and_documentation: LegalSectionChunk
    procedural_and_limitation_considerations: LegalSectionChunk


class ExtractedProvision(BaseModel):
    raw_reference: str
    act_code: Literal["BNS", "BNSS", "BSA", "IPC", "CrPC", "IEA", "CONST", "LIMITATION", "OTHER"]
    section_or_article: str
    needs_crosswalk: bool
    supporting_citations: list[str]


class LegalSearchQuery(BaseModel):
    query_text: str
    target_corpus: Literal["statute", "constitution", "precedent", "procedure", "crosswalk"]
    search_scope: Literal["exact", "focused", "broad"]
    source_section: str
    supporting_citations: list[str]


class _LlmIntakeResponse(BaseModel):
    document_status: Literal["valid", "partial", "unreadable"]
    can_proceed_downstream: bool
    overall_quality_note: str | None
    sections: SevenLegalSections | None
    extracted_provisions: list[ExtractedProvision]
    rag_search_queries: list[LegalSearchQuery]
    final_analysis_query: str | None


class CaseIntakeResult(BaseModel):
    filename: str
    file_hash: str
    document_status: Literal["valid", "partial", "unreadable"]
    can_proceed_downstream: bool
    overall_quality_note: str | None = None
    sections: SevenLegalSections | None = None
    extracted_provisions: list[ExtractedProvision] = Field(default_factory=list)
    rag_search_queries: list[LegalSearchQuery] = Field(default_factory=list)
    final_analysis_query: str | None = None
    unverified_citations_flagged: list[str] = Field(default_factory=list)
    model_used: str

    @model_validator(mode="after")
    def _enforce_unreadable_invariants(self) -> "CaseIntakeResult":
        """Safety post-check: an unusable document can never carry downstream data."""
        if self.document_status == "unreadable" or not self.can_proceed_downstream:
            self.document_status = "unreadable"
            self.can_proceed_downstream = False
            self.sections = None
            self.extracted_provisions = []
            self.rag_search_queries = []
            self.final_analysis_query = None
        return self

    def get_usable_sections(self) -> dict[str, LegalSectionChunk]:
        """Return only sections with is_usable_for_downstream == True."""
        if self.sections is None:
            return {}
        usable: dict[str, LegalSectionChunk] = {}
        for name in SECTION_FIELDS:
            chunk: LegalSectionChunk = getattr(self.sections, name)
            if chunk.is_usable_for_downstream:
                usable[name] = chunk
        return usable

    def get_crosswalk_provisions(self) -> list[ExtractedProvision]:
        """Provisions needing BNS/BNSS/BSA <-> IPC/CrPC/IEA crosswalk lookup."""
        return [p for p in self.extracted_provisions if p.needs_crosswalk]

    def get_queries_by_scope(self, scope: str | None = None) -> list[LegalSearchQuery]:
        """All queries, or only those with search_scope 'exact', 'focused' or 'broad'."""
        if scope is None:
            return list(self.rag_search_queries)
        if scope not in ("exact", "focused", "broad"):
            raise ValueError("scope must be one of 'exact', 'focused', 'broad' or None")
        return [q for q in self.rag_search_queries if q.search_scope == scope]

    def build_vector_search_request(self) -> dict | None:
        """Compact request for vector_search.py, or None if the filing is not usable."""
        if not self.can_proceed_downstream:
            return None
        return {
            "extracted_provisions": [p.model_dump() for p in self.extracted_provisions],
            "rag_search_queries": [q.model_dump() for q in self.rag_search_queries],
            "final_analysis_query": self.final_analysis_query,
        }

    def build_call2_payload(self) -> dict | None:
        """Compact payload for legal_analyzer.py, or None if the filing is not usable."""
        if not self.can_proceed_downstream:
            return None
        return {
            "final_analysis_query": self.final_analysis_query,
            "extracted_provisions": [p.model_dump() for p in self.extracted_provisions],
            "usable_sections": {
                name: chunk.model_dump() for name, chunk in self.get_usable_sections().items()
            },
        }


# --------------------------------------------------------------------------- #
# Local pre-check (zero API quota)
# --------------------------------------------------------------------------- #
_LINE_TAG_RE = re.compile(r"\[\s*Filing\s*P\s*\d+\s*:\s*L\s*\d+\s*\]", re.IGNORECASE)
_ALLOWED_PUNCTUATION = set(".,;:()[]/\\-'\"&%?!\u20b9\u2018\u2019\u201c\u201d\u2013\u2014")


def _local_precheck(tagged_text: str) -> str | None:
    """Return a human-readable reason if the OCR text is unusable, else None."""
    if not tagged_text or not tagged_text.strip():
        return "The OCR output is empty; no text could be extracted from the uploaded PDF."

    body = _LINE_TAG_RE.sub("", tagged_text)
    alnum_count = sum(1 for ch in body if ch.isascii() and ch.isalnum())
    if alnum_count < MIN_ALNUM_CHARS:
        return (
            f"The OCR output contains only {alnum_count} alphanumeric characters "
            f"(minimum {MIN_ALNUM_CHARS}); the document appears blank or unreadable."
        )

    non_space = [ch for ch in body if not ch.isspace()]
    if not non_space:
        return "The OCR output contains no visible characters."
    noise = sum(
        1
        for ch in non_space
        if not (ch.isascii() and ch.isalnum()) and ch not in _ALLOWED_PUNCTUATION
    )
    ratio = noise / len(non_space)
    if ratio > MAX_NOISE_RATIO:
        return (
            f"Severe OCR corruption: {ratio:.0%} of the characters are non-ASCII or "
            f"symbol noise (limit {MAX_NOISE_RATIO:.0%}); the scan is not legible."
        )
    return None


# --------------------------------------------------------------------------- #
# Citation verification helpers
# --------------------------------------------------------------------------- #
_KEY_RE = re.compile(r"Filing\s*P\s*(\d+)\s*:\s*L\s*(\d+)", re.IGNORECASE)
_BRACKET_TAG_RE = re.compile(r"\[[^\[\]]*Filing[^\[\]]*\]", re.IGNORECASE)


def _canonical_key(page: str, line: str) -> str:
    return f"Filing P{int(page)}:L{int(line)}"


def _normalize_key(raw: str) -> str | None:
    """Convert '[Filing P1:L4]' / 'filing p1 : l4' into 'Filing P1:L4', else None."""
    if not isinstance(raw, str):
        return None
    candidate = raw.strip().strip("[]").strip()
    match = _KEY_RE.fullmatch(candidate)
    if not match:
        return None
    return _canonical_key(match.group(1), match.group(2))


def _flag(flagged: list[str], value: str) -> None:
    value = value.strip()
    if value and value not in flagged:
        flagged.append(value)


def _verify_key_point(
    text: str, citation_map: dict[str, str], flagged: list[str]
) -> tuple[str | None, list[str]]:
    """
    Strip hallucinated [Filing ...] tags from a key point and re-append the valid
    tags at the end. Returns (None, []) if no verified tag remains.
    """
    if not isinstance(text, str):
        return None, []

    valid_keys: list[str] = []
    for tag in _BRACKET_TAG_RE.findall(text):
        for match in _KEY_RE.finditer(tag):
            key = _canonical_key(match.group(1), match.group(2))
            if key in citation_map:
                if key not in valid_keys:
                    valid_keys.append(key)
            else:
                _flag(flagged, key)

    body = _BRACKET_TAG_RE.sub("", text)
    body = re.sub(r"\s+", " ", body).strip()
    if not body or not valid_keys:
        return None, []

    tags = "".join(f"[{k}]" for k in valid_keys)
    return f"{body} {tags}", valid_keys


def _verify_citation_list(
    raw_citations: list[str], citation_map: dict[str, str], flagged: list[str]
) -> list[str]:
    verified: list[str] = []
    for raw in raw_citations or []:
        key = _normalize_key(raw)
        if key is not None and key in citation_map:
            if key not in verified:
                verified.append(key)
        else:
            _flag(flagged, key if key is not None else str(raw))
    return verified


# --------------------------------------------------------------------------- #
# Section post-processing
# --------------------------------------------------------------------------- #
def _empty_chunk(title: str, status: str, reason: str) -> LegalSectionChunk:
    return LegalSectionChunk(
        section_title=title,
        status=status,  # type: ignore[arg-type]
        is_usable_for_downstream=False,
        summary=None,
        key_points=None,
        citations=[],
        status_reason=reason,
    )


def _verify_section(
    name: str,
    chunk: LegalSectionChunk,
    citation_map: dict[str, str],
    flagged: list[str],
    notes: list[str],
) -> LegalSectionChunk:
    title = (chunk.section_title or "").strip() or SECTION_TITLES[name]

    if chunk.status == "not_present":
        return _empty_chunk(title, "not_present", NOT_PRESENT_REASON)

    if chunk.status == "not_readable":
        reason = (chunk.status_reason or "").strip() or (
            "The OCR source text for this section is garbled, missing, or cut off"
        )
        return _empty_chunk(title, "not_readable", reason)

    # status is "complete" or "partial": keep only citation-verified content.
    verified_points: list[str] = []
    tag_keys: list[str] = []
    for point in chunk.key_points or []:
        fixed, keys = _verify_key_point(point, citation_map, flagged)
        if fixed:
            verified_points.append(fixed)
            for key in keys:
                if key not in tag_keys:
                    tag_keys.append(key)

    if not verified_points:
        notes.append(
            f"Section '{title}' was downgraded because none of its key points "
            "could be verified against the OCR text."
        )
        return _empty_chunk(
            title,
            "not_readable",
            "No citation-verified content remained after verification against the OCR text",
        )

    citations = _verify_citation_list(chunk.citations, citation_map, flagged)
    for key in tag_keys:
        if key not in citations:
            citations.append(key)

    return LegalSectionChunk(
        section_title=title,
        status=chunk.status,
        is_usable_for_downstream=True,
        summary=(chunk.summary or "").strip() or None,
        key_points=verified_points,
        citations=citations,
        status_reason=(chunk.status_reason or "").strip() or None,
    )


# --------------------------------------------------------------------------- #
# Provision post-processing
# --------------------------------------------------------------------------- #
_SECTION_PREFIX_RE = re.compile(r"(?i)^\s*(?:sections?|sec\.?|s\.|articles?|art\.?)\s*")
_SECTION_BASE_RE = re.compile(r"\d+[A-Za-z]?")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _normalize_section(raw: str) -> str | None:
    """'Section 318 (4)' -> '318(4)'. Returns None if no digit is present."""
    if not isinstance(raw, str):
        return None
    cleaned = _SECTION_PREFIX_RE.sub("", raw)
    cleaned = re.sub(r"\s+", "", cleaned).strip(".,;:")
    if not cleaned or not any(ch.isdigit() for ch in cleaned):
        return None
    return cleaned


def _number_in_text(number: str, haystack: str) -> bool:
    return re.search(rf"(?<!\d){re.escape(number.lower())}(?!\d)", haystack) is not None


def _verify_provisions(
    provisions: list[ExtractedProvision],
    citation_map: dict[str, str],
    body: str,
    flagged: list[str],
    notes: list[str],
) -> list[ExtractedProvision]:
    """
    Keep only provisions that are traceable to the OCR text. `needs_crosswalk` is
    recomputed deterministically from `act_code`; no equivalents are ever guessed.
    """
    merged: dict[tuple[str, str], ExtractedProvision] = {}
    dropped = 0

    for prov in provisions or []:
        raw = " ".join((prov.raw_reference or "").split())
        section = _normalize_section(prov.section_or_article)
        if not raw or section is None:
            dropped += 1
            continue

        keys = _verify_citation_list(prov.supporting_citations, citation_map, flagged)
        if not keys:
            dropped += 1
            continue

        base_match = _SECTION_BASE_RE.match(section)
        if base_match is None:
            dropped += 1
            continue
        base = base_match.group(0)

        cited_text = _squash(" ".join(citation_map[k] for k in keys))
        raw_found = _squash(raw) in body
        number_in_cited = _number_in_text(base, cited_text)
        number_in_raw = _number_in_text(base, _squash(raw))

        # The number must be consistent with the quoted reference/cited lines, and the
        # reference must really occur in the OCR text.
        if not (number_in_raw or number_in_cited) or not (raw_found or number_in_cited):
            dropped += 1
            continue

        dedupe_key = (prov.act_code, section.lower())
        if dedupe_key in merged:
            existing = merged[dedupe_key]
            for key in keys:
                if key not in existing.supporting_citations:
                    existing.supporting_citations.append(key)
            continue

        merged[dedupe_key] = ExtractedProvision(
            raw_reference=raw,
            act_code=prov.act_code,
            section_or_article=section,
            needs_crosswalk=prov.act_code in CROSSWALK_ACT_CODES,
            supporting_citations=keys,
        )

    if dropped:
        notes.append(
            f"{dropped} extracted provision(s) were dropped because they could not be "
            "verified against the OCR text."
        )
    return list(merged.values())


# --------------------------------------------------------------------------- #
# Query post-processing
# --------------------------------------------------------------------------- #
_QUERY_REF_RE = re.compile(r"(?i)\b(?:sections?|sec\.?|article|art\.?)\s*(\d+[A-Za-z]?)")


def _has_unsupported_reference(text: str, body: str) -> bool:
    """True if text cites a Section/Article number that never appears in the filing."""
    for number in _QUERY_REF_RE.findall(text):
        if not _number_in_text(number, body):
            return True
    return False


def _resolve_section_name(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None
    lowered = raw.strip().lower()
    for name, title in SECTION_TITLES.items():
        if lowered == name or lowered == title.lower():
            return name
    slug = re.sub(r"[^a-z]+", "_", lowered).strip("_")
    return slug if slug in SECTION_TITLES else None


def _verify_queries(
    queries: list[LegalSearchQuery],
    usable_names: set[str],
    crosswalk_provisions: list[ExtractedProvision],
    citation_map: dict[str, str],
    body: str,
    flagged: list[str],
    notes: list[str],
) -> list[LegalSearchQuery]:
    verified: list[LegalSearchQuery] = []
    seen: set[str] = set()
    unsupported = 0

    for query in queries or []:
        text = " ".join((query.query_text or "").split())
        words = text.split(" ") if text else []
        if len(words) < MIN_QUERY_WORDS:
            continue
        if len(words) > MAX_QUERY_WORDS:
            text = " ".join(words[:MAX_QUERY_WORDS])

        # Crosswalk queries only make sense when the filing cites BNS/BNSS/BSA/IPC/CrPC/IEA.
        if query.target_corpus == "crosswalk" and not crosswalk_provisions:
            continue

        source = _resolve_section_name(query.source_section)
        if source is None or source not in usable_names:
            continue  # never query from not_readable / not_present sections

        if _has_unsupported_reference(text, body):
            unsupported += 1
            continue

        keys = _verify_citation_list(query.supporting_citations, citation_map, flagged)
        if not keys:
            continue

        signature = re.sub(r"\W+", " ", text.lower()).strip()
        if signature in seen:
            continue
        seen.add(signature)

        verified.append(
            LegalSearchQuery(
                query_text=text,
                target_corpus=query.target_corpus,
                search_scope=query.search_scope,
                source_section=source,
                supporting_citations=keys,
            )
        )
        if len(verified) >= MAX_QUERIES:
            break

    if unsupported:
        notes.append(
            f"{unsupported} query(ies) were dropped because they cited section/article "
            "numbers that do not appear in the filing."
        )
    return verified


def _ensure_crosswalk_query(
    queries: list[LegalSearchQuery],
    crosswalk_provisions: list[ExtractedProvision],
    usable_names: set[str],
    notes: list[str],
) -> list[LegalSearchQuery]:
    """Guarantee one exact crosswalk query when crosswalk provisions exist."""
    if not crosswalk_provisions:
        return queries
    if any(q.target_corpus == "crosswalk" and q.search_scope == "exact" for q in queries):
        return queries

    chosen = crosswalk_provisions[:4]
    refs = " ".join(f"{p.act_code} Section {p.section_or_article}" for p in chosen)
    text = f"{refs} corresponding old new law section comparison official crosswalk"

    citations: list[str] = []
    for prov in chosen:
        for key in prov.supporting_citations:
            if key not in citations:
                citations.append(key)

    if "applicable_laws_and_provisions" in usable_names:
        source = "applicable_laws_and_provisions"
    else:
        source = next(n for n in SECTION_FIELDS if n in usable_names)

    synthesized = LegalSearchQuery(
        query_text=text,
        target_corpus="crosswalk",
        search_scope="exact",
        source_section=source,
        supporting_citations=citations[:6],
    )
    notes.append(
        "A crosswalk lookup query was added locally from the provisions written in the filing."
    )
    if len(queries) >= MAX_QUERIES:
        queries = queries[: MAX_QUERIES - 1]
    return queries + [synthesized]


def _fallback_final_query(sections: SevenLegalSections) -> str | None:
    """Build a master query from verified section summaries if Gemini omitted one."""
    for name in (
        "legal_issues_and_questions",
        "case_background_and_facts",
        "applicable_laws_and_provisions",
    ):
        chunk: LegalSectionChunk = getattr(sections, name)
        if chunk.is_usable_for_downstream and chunk.summary:
            return (
                "Analyse the uploaded filing and the retrieved legal passages on the "
                f"following: {chunk.summary} Provide a citation-backed legal analysis "
                "grounded only in the filing text and the supplied authorities."
            )
    return None


def _join_notes(*parts: str | None) -> str | None:
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return " ".join(cleaned) if cleaned else None


def _unreadable_result(
    ocr_result: OcrExtractionResult,
    note: str,
    model_used: str,
    flagged: list[str] | None = None,
) -> CaseIntakeResult:
    return CaseIntakeResult(
        filename=ocr_result.filename,
        file_hash=ocr_result.file_hash,
        document_status="unreadable",
        can_proceed_downstream=False,
        overall_quality_note=note,
        sections=None,
        extracted_provisions=[],
        rag_search_queries=[],
        final_analysis_query=None,
        unverified_citations_flagged=list(flagged or []),
        model_used=model_used,
    )


def _finalize(
    ocr_result: OcrExtractionResult, llm: _LlmIntakeResponse, model_used: str
) -> CaseIntakeResult:
    citation_map = ocr_result.citation_map
    body = _squash(_LINE_TAG_RE.sub("", ocr_result.tagged_text))
    flagged: list[str] = []
    notes: list[str] = []

    # Whole-document failure reported (or implied) by the model.
    if llm.document_status == "unreadable" or not llm.can_proceed_downstream:
        return _unreadable_result(
            ocr_result,
            llm.overall_quality_note
            or "The document was judged unreadable or not a legal/court filing.",
            model_used,
        )
    if llm.sections is None:
        return _unreadable_result(
            ocr_result,
            "The model returned no extracted sections for this document.",
            model_used,
        )

    verified_chunks: dict[str, LegalSectionChunk] = {}
    for name in SECTION_FIELDS:
        verified_chunks[name] = _verify_section(
            name, getattr(llm.sections, name), citation_map, flagged, notes
        )
    sections = SevenLegalSections(**verified_chunks)

    usable_names = {n for n, c in verified_chunks.items() if c.is_usable_for_downstream}
    if not usable_names:
        return _unreadable_result(
            ocr_result,
            _join_notes(
                "No section contained citation-verified content.",
                llm.overall_quality_note,
                *notes,
            )
            or "No usable content.",
            model_used,
            flagged,
        )

    provisions = _verify_provisions(
        llm.extracted_provisions, citation_map, body, flagged, notes
    )
    crosswalk_provisions = [p for p in provisions if p.needs_crosswalk]

    queries = _verify_queries(
        llm.rag_search_queries,
        usable_names,
        crosswalk_provisions,
        citation_map,
        body,
        flagged,
        notes,
    )
    queries = _ensure_crosswalk_query(queries, crosswalk_provisions, usable_names, notes)
    if len(queries) < MIN_QUERIES:
        notes.append(
            f"Only {len(queries)} citation-verified retrieval queries remained "
            f"(target {MIN_QUERIES}-{MAX_QUERIES})."
        )

    final_query = (llm.final_analysis_query or "").strip()
    if final_query and _has_unsupported_reference(final_query, body):
        notes.append(
            "The model's master query cited section/article numbers not found in the "
            "filing and was replaced with a locally built query."
        )
        final_query = ""
    if not final_query:
        final_query = _fallback_final_query(sections) or ""
    if not final_query:
        return _unreadable_result(
            ocr_result,
            _join_notes(
                "No master analysis query could be formed from the usable content.",
                llm.overall_quality_note,
                *notes,
            )
            or "No master query.",
            model_used,
            flagged,
        )

    # Keep the overall status consistent with the verified sections.
    status = llm.document_status
    if status == "valid" and any(c.status == "not_readable" for c in verified_chunks.values()):
        status = "partial"

    return CaseIntakeResult(
        filename=ocr_result.filename,
        file_hash=ocr_result.file_hash,
        document_status=status,
        can_proceed_downstream=True,
        overall_quality_note=_join_notes(llm.overall_quality_note, *notes),
        sections=sections,
        extracted_provisions=provisions,
        rag_search_queries=queries,
        final_analysis_query=final_query,
        unverified_citations_flagged=flagged,
        model_used=model_used,
    )


# --------------------------------------------------------------------------- #
# Prompting and Gemini call
# --------------------------------------------------------------------------- #
_SYSTEM_INSTRUCTION = """You are a senior Indian legal analyst performing case intake on OCR text \
of a court filing for the Lexora / "Judicial Backlog Brain" system. In ONE response you must: \
(A) extract seven self-contained legal sections, (B) extract the statutory provisions written in \
the filing, and (C) generate retrieval queries and a master analysis query.

Every line of the OCR text starts with a tag such as [Filing P1:L4] (page 1, line 4).

ABSOLUTE RULES
1. Use ONLY facts, statutes, cases and relief that appear in the OCR text. Never invent or \
"complete" statutes, case names, dates, numbers or queries from outside knowledge.
2. If the OCR text is gibberish, severely broken, or NOT a legal/court document (e.g. an exam paper, \
invoice or random article), return document_status="unreadable", can_proceed_downstream=false, \
sections=null, extracted_provisions=[], rag_search_queries=[], final_analysis_query=null, and explain \
in overall_quality_note.
3. Otherwise set can_proceed_downstream=true and document_status="partial" if some parts of the OCR \
are garbled/cut off, or "valid" if the OCR is clean (sections may still be absent).
4. For each of the seven sections choose a status:
   - "complete": fully supported by readable text.
   - "partial": only partly supported by readable text (explain in status_reason).
   - "not_readable": the relevant OCR source is garbled, missing or cut off. Set \
is_usable_for_downstream=false, summary=null, key_points=null, citations=[], and explain in status_reason.
   - "not_present": the filing genuinely does not contain this content (e.g. no case law in a bail \
petition). Set is_usable_for_downstream=false, summary=null, key_points=null, citations=[], and \
status_reason="Not mentioned in the uploaded filing".
   For "complete"/"partial": is_usable_for_downstream=true, a concise self-contained summary, and \
key_points where EVERY key point ends with the exact source tag(s), e.g. "Accused has been in custody \
since 2 March 2026. [Filing P1:L4]". Use only tags that exist in the OCR text. citations lists the exact \
keys without brackets, e.g. "Filing P1:L4".
5. Each section must stand completely on its own (never write "see above").
6. Preserve statutory references exactly as written (e.g. Sec. 483 BNSS, Article 21, FIR No. 312/2026).

EXTRACTED PROVISIONS (extracted_provisions)
- List every statute section or constitutional article EXPLICITLY WRITTEN in the usable parts of the \
filing. raw_reference is the exact wording from the filing (e.g. "Section 483 of BNSS, 2023").
- act_code: BNS, BNSS, BSA, IPC, CrPC, IEA, CONST (Constitution of India), LIMITATION (Limitation Act, \
1963) or OTHER. section_or_article is only the normalized number/sub-section, e.g. "483", "318(4)", "21".
- needs_crosswalk=true ONLY for BNS, BNSS, BSA, IPC, CrPC and IEA; false for everything else.
- CRITICAL: do NOT guess, infer or state old/new section equivalents (for example, never work out from \
memory which IPC section matches a BNS section). Extract only what is written. A downstream system will \
look up the official MHA BPR&D crosswalk tables.
- supporting_citations: exact keys such as "Filing P1:L4" where the provision is written.

RETRIEVAL QUERIES (rag_search_queries), only when can_proceed_downstream=true
- Generate 4 to 8 deduplicated, keyword-dense queries of 8 to 24 words each, derived ONLY from sections \
with is_usable_for_downstream=true. Never from "not_readable" or "not_present" sections.
- Fields: query_text; target_corpus in {"statute","constitution","precedent","procedure","crosswalk"}; \
search_scope in {"exact","focused","broad"}; source_section = exact field name of the triggering section \
(case_background_and_facts, legal_issues_and_questions, applicable_laws_and_provisions, \
judicial_precedents_and_interpretations, arguments_and_counterarguments, evidence_and_documentation, \
procedural_and_limitation_considerations); supporting_citations = exact keys such as "Filing P1:L6".
- "exact": direct bare-act or crosswalk lookup, e.g. "Section 483 BNSS bail High Court Sessions Court" \
or "BNS Section 318(4) corresponding IPC section comparison".
- "focused": issue-specific statute/constitution/precedent lookup tied tightly to the filing's facts.
- "broad": wider legal-principle query WITHOUT rigid section numbers, so landmark pre-2024 Supreme Court \
precedents on the underlying doctrine can be found, e.g. "interim medical bail serious cardiac illness \
Article 21 right to life prolonged custody".
- If any extracted provision has needs_crosswalk=true, include at least one query with \
target_corpus="crosswalk" and search_scope="exact" naming those exact sections. Also make the "precedent" \
queries describe the core legal doctrine clearly (not only new 2023 section numbers) so that both \
pre-2024 and post-2024 precedents are retrievable.
- Never put a section or article number in any query unless that number is written in the filing.

MASTER QUERY (final_analysis_query)
- ONE clear, self-contained instruction of 2 to 4 sentences stating the exact legal questions, relief \
sought, and statutory/procedural checks that the next model call must evaluate once retrieved passages \
are attached. Use only section numbers written in the filing.

Return only JSON that matches the provided schema."""


def _build_user_prompt(ocr_result: OcrExtractionResult) -> str:
    warnings_block = (
        "\n".join(f"- {w}" for w in ocr_result.warnings) if ocr_result.warnings else "None"
    )
    return (
        f"FILENAME: {ocr_result.filename}\n"
        f"OCR PIPELINE WARNINGS (e.g. truncated pages, failed pages):\n{warnings_block}\n\n"
        "OCR TEXT (each line starts with its citation tag):\n"
        "<<<BEGIN_OCR_TEXT>>>\n"
        f"{ocr_result.tagged_text}\n"
        "<<<END_OCR_TEXT>>>"
    )


def _is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 503):
        return True
    text = f"{type(exc).__name__} {exc}".upper()
    return any(
        marker in text
        for marker in ("RESOURCE_EXHAUSTED", "429", "503", "UNAVAILABLE", "OVERLOADED")
    )


def _call_gemini(model: str, prompt: str):
    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=_LlmIntakeResponse,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    total_attempts = len(RETRY_DELAYS_SECONDS) + 1
    for attempt in range(total_attempts):
        try:
            return execute_with_key_rotation(
                lambda c: c.models.generate_content(model=model, contents=prompt, config=config),
                label="CaseIntake",
            )
        except Exception as exc:  # SDK raises various APIError subclasses
            if _is_retryable(exc) and attempt < len(RETRY_DELAYS_SECONDS):
                delay = RETRY_DELAYS_SECONDS[attempt]
                logger.warning(
                    "Gemini transient/rate-limit error (%s). Retry %d/%d in %ds.",
                    exc,
                    attempt + 1,
                    len(RETRY_DELAYS_SECONDS),
                    delay,
                )
                time.sleep(delay)
                continue
            if _is_retryable(exc):
                raise CaseIntakeError(
                    f"Gemini free-tier quota/availability error persisted after "
                    f"{len(RETRY_DELAYS_SECONDS)} retries: {exc}"
                ) from exc
            raise CaseIntakeError(f"Gemini API call failed: {exc}") from exc
    raise CaseIntakeError("Gemini API call failed for an unknown reason.")  # pragma: no cover


def _parse_response(response) -> _LlmIntakeResponse:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, _LlmIntakeResponse):
        return parsed

    text = getattr(response, "text", None)
    if not text or not text.strip():
        raise CaseIntakeError(
            "Gemini returned an empty response (possibly blocked or truncated)."
        )
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return _LlmIntakeResponse.model_validate_json(cleaned)
    except (ValidationError, json.JSONDecodeError, ValueError) as exc:
        raise CaseIntakeError(
            f"Gemini returned JSON that does not match the expected schema: {exc}"
        ) from exc


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #
def run_case_intake(
    ocr_result: OcrExtractionResult, model_name: str | None = None
) -> CaseIntakeResult:
    """
    Gemini Call 1: local pre-check, ONE Gemini call for sections + provisions +
    queries, then deterministic verification of everything Gemini returned.
    """
    model = (model_name or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL

    # 1. Local pre-check: no API quota used for empty or corrupted OCR.
    reason = _local_precheck(ocr_result.tagged_text)
    if reason is not None:
        logger.info("Local pre-check rejected '%s': %s", ocr_result.filename, reason)
        return _unreadable_result(
            ocr_result, reason, f"{model} (not called: local pre-check)"
        )

    # 2. API key(s).
    if not get_api_keys():
        raise CaseIntakeError(
            "GEMINI_API_KEY / GEMINI_API_KEYS is missing. Add at least one key to your .env file."
        )

    # 3. Single Gemini call (with automatic multi-key rotation on 429).
    response = _call_gemini(model, _build_user_prompt(ocr_result))
    llm_result = _parse_response(response)

    # 4. Deterministic verification and assembly.
    return _finalize(ocr_result, llm_result, model)


# --------------------------------------------------------------------------- #
# CLI:  python case_intake.py <file.pdf>
# --------------------------------------------------------------------------- #
def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print("Usage: python case_intake.py <file.pdf>")
        return 0 if argv and argv[0] in ("-h", "--help") else 2

    pdf_path = Path(argv[0])
    if not pdf_path.is_file():
        print(f"Error: file not found: {pdf_path}")
        return 1

    try:
        ocr_result = process_pdf_ocr(
            filename=pdf_path.name,
            pdf_bytes=pdf_path.read_bytes(),
        )
        result = run_case_intake(ocr_result)
    except OcrProcessingError as exc:
        print(f"OCR failed: {exc}")
        return 1
    except CaseIntakeError as exc:
        print(f"Case intake failed: {exc}")
        return 1

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
