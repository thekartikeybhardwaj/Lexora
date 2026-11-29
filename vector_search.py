"""
vector_search.py — Step 3 of 4 in the Lexora / "Judicial Backlog Brain" pipeline.

Consumes a CaseIntakeResult (in memory) and returns a VectorSearchResult (in memory)
using Qdrant Cloud + gemini-embedding-001 only (no local models, no numpy/torch/langchain).

Stages:
  1. Deterministic metadata lookup (qdrant.scroll, zero embedding quota)
  2. Single-batch query embedding + scope-aware vector search (qdrant.query_points)
  3. Crosswalk-to-precedent bridge (counterpart sections parsed from official MHA crosswalk text)
  4. Deduplication, balanced capping and multi-part section ordering

CLI:
  python vector_search.py <sample_filing.pdf> [--json]
  python vector_search.py --citation BNSS-483
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from typing import Any, Callable, Iterable, NamedTuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from case_intake import CaseIntakeResult, ExtractedProvision, LegalSearchQuery
from gemini_key_pool import execute_with_key_rotation

load_dotenv()

logger = logging.getLogger("lexora.vector_search")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_COLLECTION = "lexora_legal_corpus"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
MAX_EMBED_TEXTS = 50
MAX_PROVISIONS = 25

# scope -> (limit, score_threshold)
_SCOPE_PARAMS: dict[str, tuple[int, float]] = {
    "exact": (4, 0.52),
    "focused": (5, 0.45),
    "broad": (6, 0.38),
}

# retrieval_method -> priority tier (lower = better)
_TIER: dict[str, int] = {
    "exact_metadata": 0,
    "crosswalk_metadata": 1,
    "crosswalk_precedent_bridge": 2,
    "vector_exact": 3,
    "vector_focused": 4,
    "vector_broad": 5,
}

# Balanced category caps
_CATEGORY_CAPS: dict[str, int] = {
    "statute": 5,
    "constitution": 3,
    "crosswalk": 3,
    "precedent": 4,
}

_LEGACY_ACTS = {"IPC", "CrPC", "IEA"}

# --------------------------------------------------------------------------- #
# Errors & models
# --------------------------------------------------------------------------- #


class VectorSearchError(Exception):
    """Raised on missing configuration or persistent Gemini / Qdrant failures."""


class RetrievedLegalChunk(BaseModel):
    citation_id: str
    display_title: str
    corpus: str
    act_code: str
    legacy_act_code: str | None = None
    act_name: str
    section_or_article: str | None = None
    chapter_or_part: str | None = None
    source_file: str
    page_start: int
    page_end: int
    year: int | None = None
    case_name: str | None = None
    text: str
    relevance_score: float
    retrieval_method: str
    matched_by: list[str] = Field(default_factory=list)


class CrosswalkBridgeNote(BaseModel):
    source_provision: str
    crosswalk_citation_id: str
    mapped_act_code: str | None = None
    candidate_counterpart_sections: list[str] = Field(default_factory=list)
    excerpt: str


class VectorSearchResult(BaseModel):
    filename: str
    file_hash: str
    collection_name: str
    total_queries_executed: int
    crosswalk_bridges: list[CrosswalkBridgeNote] = Field(default_factory=list)
    chunks: list[RetrievedLegalChunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def get_valid_citation_ids(self) -> set[str]:
        """All citation_ids retrieved — used for deterministic citation verification."""
        return {c.citation_id for c in self.chunks}

    def build_call2_context(self) -> str:
        """Format every retrieved chunk for Gemini Call 2."""
        blocks: list[str] = []
        if self.crosswalk_bridges:
            lines = ["OFFICIAL CROSSWALK MAPPINGS (from retrieved MHA crosswalk text):"]
            for b in self.crosswalk_bridges:
                counterparts = ", ".join(b.candidate_counterpart_sections) or "n/a"
                lines.append(
                    f"- {b.source_provision} -> {b.mapped_act_code or 'counterpart'} "
                    f"{counterparts} [{b.crosswalk_citation_id}]"
                )
            blocks.append("\n".join(lines))
        for c in self.chunks:
            pages = (
                f"{c.page_start}"
                if c.page_start == c.page_end
                else f"{c.page_start}-{c.page_end}"
            )
            reason = f"{c.retrieval_method} (score {c.relevance_score:.2f})"
            if c.matched_by:
                reason += " | matched by: " + "; ".join(c.matched_by)
            blocks.append(
                f"[{c.citation_id}]\n"
                f"Title: {c.display_title}\n"
                f"Act/Source: {c.act_name} | Corpus: {c.corpus} | Pages: {pages}\n"
                f"Retrieved via: {reason}\n"
                f"Text:\n{c.text}"
            )
        return "\n\n---\n\n".join(blocks)

    def build_citation_lookup(self) -> dict[str, dict]:
        """citation_id -> payload for offline tap-to-read chips in the Android app."""
        return {
            c.citation_id: {
                "citation_id": c.citation_id,
                "display_title": c.display_title,
                "act_name": c.act_name,
                "corpus": c.corpus,
                "source_file": c.source_file,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "text": c.text,
            }
            for c in self.chunks
        }


class _Query(NamedTuple):
    text: str
    corpus: str
    scope: str
    label: str


# --------------------------------------------------------------------------- #
# Clients / environment
# --------------------------------------------------------------------------- #

_gemini_client: genai.Client | None = None
_qdrant_client: QdrantClient | None = None


def _require_env(name: str) -> str:
    value = (os.getenv(name) or "").strip()
    if not value:
        raise VectorSearchError(f"Missing required environment variable: {name}")
    return value


def _collection_name() -> str:
    return (os.getenv("QDRANT_COLLECTION") or DEFAULT_COLLECTION).strip() or DEFAULT_COLLECTION


def _get_gemini() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=_require_env("GEMINI_API_KEY"))
    return _gemini_client


def _get_qdrant() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(
            url=_require_env("QDRANT_URL"),
            api_key=_require_env("QDRANT_API_KEY"),
            timeout=30,
        )
    return _qdrant_client


def _is_retryable(exc: Exception) -> bool:
    code = str(getattr(exc, "code", "") or getattr(exc, "status_code", "") or "")
    if code in ("429", "503"):
        return True
    msg = str(exc).upper()
    return any(t in msg for t in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


def _qdrant_retry(fn: Callable[[], Any], label: str) -> Any:
    delays = (1.0, 2.0)
    for attempt in range(len(delays) + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surface as VectorSearchError
            if attempt < len(delays):
                logger.warning("Qdrant %s failed (%s); retrying in %.0fs", label, exc, delays[attempt])
                time.sleep(delays[attempt])
                continue
            raise VectorSearchError(f"Qdrant {label} failed: {exc}") from exc
    raise VectorSearchError(f"Qdrant {label} failed")  # pragma: no cover


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_opt_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _kw(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _any_of(conds: list[models.Condition]) -> models.Filter:
    return models.Filter(should=conds)


def _normalize_section(raw: str) -> tuple[str, str]:
    """Return (full normalized section, base section). '318(4)' -> ('318(4)', '318'); '498-A' -> ('498A', '498A')."""
    s = (raw or "").strip()
    s = re.sub(r"(?i)^\s*(sections?|sec\.?|s\.|articles?|art\.?)\s*", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(
        r"^(\d+)-([A-Za-z]{1,2})(?![A-Za-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        s,
    )
    s = re.sub(
        r"^(\d+)([a-z]{1,2})(?=\(|$)",
        lambda m: m.group(1) + m.group(2).upper(),
        s,
    )
    m = re.match(r"\d+[A-Z]{0,2}", s)
    base = m.group(0) if m else s
    return s, base


def _payload_to_chunk(
    payload: dict[str, Any] | None,
    *,
    score: float,
    method: str,
    matched_by: list[str],
) -> RetrievedLegalChunk | None:
    p = payload or {}
    cid = str(p.get("citation_id") or "").strip()
    if not cid:
        return None
    return RetrievedLegalChunk(
        citation_id=cid,
        display_title=str(p.get("display_title") or cid),
        corpus=str(p.get("corpus") or p.get("doc_type") or ""),
        act_code=str(p.get("act_code") or "OTHER"),
        legacy_act_code=(str(p["legacy_act_code"]) if p.get("legacy_act_code") else None),
        act_name=str(p.get("act_name") or ""),
        section_or_article=(
            str(p["section_or_article"]) if p.get("section_or_article") is not None else None
        ),
        chapter_or_part=(str(p["chapter_or_part"]) if p.get("chapter_or_part") else None),
        source_file=str(p.get("source_file") or ""),
        page_start=_to_int(p.get("page_start")),
        page_end=_to_int(p.get("page_end"), _to_int(p.get("page_start"))),
        year=_to_opt_int(p.get("year")),
        case_name=(str(p["case_name"]) if p.get("case_name") else None),
        text=str(p.get("text") or ""),
        relevance_score=round(float(score), 4),
        retrieval_method=method,
        matched_by=list(matched_by),
    )


def _rank(c: RetrievedLegalChunk) -> tuple[int, float]:
    return (_TIER.get(c.retrieval_method, 9), -c.relevance_score)


def _merge_candidate(
    store: dict[str, RetrievedLegalChunk],
    payloads: dict[str, dict[str, Any]],
    chunk: RetrievedLegalChunk,
    payload: dict[str, Any],
) -> None:
    existing = store.get(chunk.citation_id)
    if existing is None:
        store[chunk.citation_id] = chunk
        payloads[chunk.citation_id] = payload
        return
    merged = _unique(existing.matched_by + chunk.matched_by)
    if _rank(chunk) < _rank(existing):
        chunk.matched_by = merged
        store[chunk.citation_id] = chunk
        payloads[chunk.citation_id] = payload
    else:
        existing.matched_by = merged


class _Stats:
    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0


def _scroll(
    client: QdrantClient,
    collection: str,
    flt: models.Filter,
    limit: int,
    stats: _Stats,
    warnings: list[str],
    label: str,
) -> list[Any]:
    stats.calls += 1
    try:
        points, _ = _qdrant_retry(
            lambda: client.scroll(
                collection_name=collection,
                scroll_filter=flt,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            ),
            f"scroll[{label}]",
        )
        return list(points)
    except VectorSearchError as exc:
        stats.errors += 1
        warnings.append(str(exc))
        return []


# --------------------------------------------------------------------------- #
# Stage 1 — deterministic metadata lookup
# --------------------------------------------------------------------------- #


def _stage1_metadata(
    client: QdrantClient,
    collection: str,
    provisions: list[ExtractedProvision],
    store: dict[str, RetrievedLegalChunk],
    payloads: dict[str, dict[str, Any]],
    stats: _Stats,
    warnings: list[str],
) -> None:
    for prov in provisions:
        norm, base = _normalize_section(prov.section_or_article)
        if not norm:
            continue
        sec_conds = _unique([norm, base])

        if prov.act_code != "OTHER":
            flt = models.Filter(
                must=[
                    _kw("act_code", prov.act_code),
                    _any_of(
                        [
                            _kw("section_or_article", base),
                            _kw("mentioned_sections", norm),
                            _kw("mentioned_sections", base),
                        ]
                    ),
                ]
            )
            for pt in _scroll(client, collection, flt, 4, stats, warnings, f"exact:{prov.raw_reference}"):
                chunk = _payload_to_chunk(
                    pt.payload, score=1.0, method="exact_metadata", matched_by=[prov.raw_reference]
                )
                if chunk:
                    _merge_candidate(store, payloads, chunk, pt.payload or {})

        if prov.needs_crosswalk:
            flt = models.Filter(
                must=[
                    _kw("corpus", "crosswalk"),
                    _any_of([_kw("act_code", prov.act_code), _kw("legacy_act_code", prov.act_code)]),
                    _any_of([_kw("mentioned_sections", s) for s in sec_conds]),
                ]
            )
            for pt in _scroll(client, collection, flt, 3, stats, warnings, f"crosswalk:{prov.raw_reference}"):
                chunk = _payload_to_chunk(
                    pt.payload, score=0.98, method="crosswalk_metadata", matched_by=[prov.raw_reference]
                )
                if chunk:
                    _merge_candidate(store, payloads, chunk, pt.payload or {})


# --------------------------------------------------------------------------- #
# Stage 2 — batch embedding + vector search
# --------------------------------------------------------------------------- #


def _collect_queries(intake: CaseIntakeResult) -> list[_Query]:
    out: list[_Query] = []
    seen: set[tuple[str, str, str]] = set()

    def add(q: _Query) -> None:
        key = (q.text, q.corpus, q.scope)
        if q.text and key not in seen:
            seen.add(key)
            out.append(q)

    rag_queries: list[LegalSearchQuery] = list(intake.rag_search_queries or [])
    for q in rag_queries:
        scope = q.search_scope if q.search_scope in _SCOPE_PARAMS else "focused"
        add(_Query((q.query_text or "").strip(), q.target_corpus, scope, q.source_section or ""))

    if not out and intake.final_analysis_query and intake.final_analysis_query.strip():
        text = intake.final_analysis_query.strip()
        for corpus in ("precedent", "statute"):
            add(_Query(text, corpus, "broad", "final_analysis_query"))
    return out


def _embed_queries(texts: list[str]) -> list[list[float]]:
    delays = (2.0, 4.0)
    last_exc: Exception | None = None
    for attempt in range(len(delays) + 1):
        try:
            response = execute_with_key_rotation(
                lambda c: c.models.embed_content(
                    model=EMBED_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_QUERY",
                        output_dimensionality=EMBED_DIM,
                    ),
                ),
                label="Embedding",
            )
            vectors = [list(e.values) for e in (response.embeddings or [])]
            if len(vectors) != len(texts):
                raise VectorSearchError(
                    f"Embedding count mismatch: expected {len(texts)}, got {len(vectors)}"
                )
            return vectors
        except VectorSearchError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_retryable(exc) and attempt < len(delays):
                logger.warning("Embedding call failed (%s); retrying in %.0fs", exc, delays[attempt])
                time.sleep(delays[attempt])
                continue
            break
    raise VectorSearchError(f"Gemini embedding failed: {last_exc}") from last_exc


def _stage2_vector(
    client: QdrantClient,
    collection: str,
    queries: list[_Query],
    store: dict[str, RetrievedLegalChunk],
    payloads: dict[str, dict[str, Any]],
    stats: _Stats,
    warnings: list[str],
) -> int:
    texts = _unique(q.text for q in queries)
    if len(texts) > MAX_EMBED_TEXTS:
        warnings.append(f"Query count capped at {MAX_EMBED_TEXTS} unique texts for embedding.")
        texts = texts[:MAX_EMBED_TEXTS]
    allowed = set(texts)
    queries = [q for q in queries if q.text in allowed]

    try:
        vectors = _embed_queries(texts)
    except VectorSearchError as exc:
        stats.calls += 1
        stats.errors += 1
        warnings.append(str(exc))
        return 0
    vec_by_text = dict(zip(texts, vectors))

    executed = 0
    for q in queries:
        limit, threshold = _SCOPE_PARAMS[q.scope]
        flt = models.Filter(must=[_kw("corpora", q.corpus)])
        vec = vec_by_text[q.text]
        stats.calls += 1
        try:
            resp = _qdrant_retry(
                lambda vec=vec, flt=flt, limit=limit, threshold=threshold: client.query_points(
                    collection_name=collection,
                    query=vec,
                    query_filter=flt,
                    limit=limit,
                    score_threshold=threshold,
                    with_payload=True,
                    with_vectors=False,
                ),
                f"query_points[{q.corpus}/{q.scope}]",
            )
        except VectorSearchError as exc:
            stats.errors += 1
            warnings.append(str(exc))
            continue
        executed += 1
        matched_by = [f"query[{q.corpus}/{q.scope}]: {q.label or q.text[:100]}"]
        for pt in resp.points:
            chunk = _payload_to_chunk(
                pt.payload,
                score=float(pt.score),
                method=f"vector_{q.scope}",
                matched_by=matched_by,
            )
            if chunk:
                _merge_candidate(store, payloads, chunk, pt.payload or {})
    return executed


# --------------------------------------------------------------------------- #
# Stage 3 — crosswalk-to-precedent bridge
# --------------------------------------------------------------------------- #

_SEC_TOKEN = re.compile(r"(?<![\w.])(\d{1,3}(?:-?[A-Za-z]{1,2})?(?:\s?\([A-Za-z0-9]{1,4}\))*)(?![\w])")
_CELL_SPLIT = re.compile(r"\s*(?:\||\t|\s{2,}|→|->)\s*")
_CELL_PREFIX = re.compile(r"(?i)\b(sections?|sec\.?|s\.|clauses?)\s*")


def _cell_tokens(cell: str) -> list[str]:
    cleaned = _CELL_PREFIX.sub("", cell)
    return [_normalize_section(t)[0] for t in _SEC_TOKEN.findall(cleaned)]


def _is_section_cell(cell: str) -> bool:
    cleaned = _CELL_PREFIX.sub("", cell)
    tokens = _SEC_TOKEN.findall(cleaned)
    if not tokens:
        return False
    rest = _SEC_TOKEN.sub("", cleaned)
    rest = re.sub(r"(?i)\band\b", "", rest)
    return not re.search(r"[A-Za-z0-9]", rest)


def _extract_counterparts(text: str, cited_norm: str, cited_base: str) -> tuple[list[str], str]:
    """Parse crosswalk rows mentioning the cited section; return (counterpart sections, excerpt)."""
    counterparts: list[str] = []
    excerpt_lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        cells = [c.strip() for c in _CELL_SPLIT.split(line) if c.strip()]
        if len(cells) < 2:
            continue
        matching = [
            i
            for i, c in enumerate(cells)
            if _is_section_cell(c) and (cited_norm in _cell_tokens(c) or cited_base in _cell_tokens(c))
        ]
        if not matching:
            continue
        for i, c in enumerate(cells):
            if i in matching or not _is_section_cell(c):
                continue
            # Skip a leading serial-number column (bare integer in column 0).
            if i == 0 and re.fullmatch(r"\d{1,3}", c) and min(matching) > 0:
                continue
            counterparts.extend(_cell_tokens(c))
        excerpt_lines.append(line)
    excerpt = " / ".join(excerpt_lines)[:500]
    return _unique(counterparts), excerpt


def _stage3_bridge(
    client: QdrantClient,
    collection: str,
    provisions: list[ExtractedProvision],
    store: dict[str, RetrievedLegalChunk],
    payloads: dict[str, dict[str, Any]],
    stats: _Stats,
    warnings: list[str],
) -> list[CrosswalkBridgeNote]:
    crosswalks = [c for c in list(store.values()) if c.corpus == "crosswalk"]
    notes: list[CrosswalkBridgeNote] = []
    seen_notes: set[tuple[str, str]] = set()
    # (provision label, raw_reference, mapped act) -> counterpart sections
    targets: dict[tuple[str, str, str | None], list[str]] = {}

    for prov in provisions:
        if not prov.needs_crosswalk:
            continue
        norm, base = _normalize_section(prov.section_or_article)
        if not norm:
            continue
        label = f"{prov.act_code} {prov.section_or_article}"

        # Legacy-law citations: precedents interpret the cited section directly.
        if prov.act_code in _LEGACY_ACTS:
            key = (label, prov.raw_reference, prov.act_code)
            targets.setdefault(key, [])
            targets[key] = _unique(targets[key] + [norm, base])

        for cw in crosswalks:
            if prov.act_code not in (cw.act_code, cw.legacy_act_code):
                continue
            counterparts, excerpt = _extract_counterparts(cw.text, norm, base)
            if not counterparts:
                continue
            mapped_act = cw.legacy_act_code if cw.act_code == prov.act_code else cw.act_code
            if mapped_act == prov.act_code:
                mapped_act = None
            nkey = (label, cw.citation_id)
            if nkey not in seen_notes:
                seen_notes.add(nkey)
                notes.append(
                    CrosswalkBridgeNote(
                        source_provision=label,
                        crosswalk_citation_id=cw.citation_id,
                        mapped_act_code=mapped_act,
                        candidate_counterpart_sections=counterparts,
                        excerpt=excerpt or cw.text[:400],
                    )
                )
            # Precedents predate 2024, so only legacy counterparts are worth bridging.
            if mapped_act is None or mapped_act in _LEGACY_ACTS:
                key = (label, prov.raw_reference, mapped_act)
                secs = list(counterparts)
                for s in counterparts:
                    secs.append(_normalize_section(s)[1])
                targets[key] = _unique(targets.get(key, []) + secs)

    for (label, raw_ref, mapped_act), secs in targets.items():
        if not secs:
            continue
        sec_filter = _any_of([_kw("mentioned_sections", s) for s in secs])
        base_must: list[models.Condition] = [_kw("corpus", "precedent"), sec_filter]
        points: list[Any] = []
        if mapped_act:
            points = _scroll(
                client,
                collection,
                models.Filter(must=base_must + [_any_of([_kw("mentioned_acts", mapped_act)])]),
                3,
                stats,
                warnings,
                f"bridge:{label}->{mapped_act}",
            )
        if not points:
            points = _scroll(
                client,
                collection,
                models.Filter(must=base_must),
                3,
                stats,
                warnings,
                f"bridge-fallback:{label}",
            )
        reason = f"crosswalk bridge: {raw_ref} -> {mapped_act or 'counterpart'} {', '.join(secs[:6])}"
        for pt in points:
            chunk = _payload_to_chunk(
                pt.payload,
                score=0.88,
                method="crosswalk_precedent_bridge",
                matched_by=[reason],
            )
            if chunk:
                _merge_candidate(store, payloads, chunk, pt.payload or {})
    return notes


# --------------------------------------------------------------------------- #
# Stage 4 — dedupe, balanced cap, multi-part ordering
# --------------------------------------------------------------------------- #


def _category(c: RetrievedLegalChunk) -> str:
    if c.corpus in ("statute", "procedure"):
        return "statute"
    if c.corpus in _CATEGORY_CAPS:
        return c.corpus
    return "statute"


def _group_key(c: RetrievedLegalChunk) -> tuple[str, ...]:
    if c.corpus == "precedent":
        return ("prec", re.sub(r"-P\d+-C\d+$", "", c.citation_id))
    if c.corpus == "crosswalk":
        return ("xw", re.sub(r"-C\d+$", "", c.citation_id))
    return ("law", c.source_file, c.act_code, c.section_or_article or c.citation_id)


def _stage4_finalize(
    store: dict[str, RetrievedLegalChunk],
    payloads: dict[str, dict[str, Any]],
    max_total: int,
) -> list[RetrievedLegalChunk]:
    ranked = sorted(store.values(), key=lambda c: (_rank(c), c.citation_id))

    selected: list[RetrievedLegalChunk] = []
    chosen: set[str] = set()
    counts = {k: 0 for k in _CATEGORY_CAPS}

    for c in ranked:
        if len(selected) >= max_total:
            break
        cat = _category(c)
        if counts[cat] < _CATEGORY_CAPS[cat]:
            counts[cat] += 1
            selected.append(c)
            chosen.add(c.citation_id)
    for c in ranked:  # fill remaining slots by top score
        if len(selected) >= max_total:
            break
        if c.citation_id not in chosen:
            selected.append(c)
            chosen.add(c.citation_id)

    # Keep multi-part chunks (-P1, -P2, ...) in natural order within the slots they occupy.
    groups: dict[tuple[str, ...], list[int]] = {}
    for idx, c in enumerate(selected):
        groups.setdefault(_group_key(c), []).append(idx)
    for positions in groups.values():
        if len(positions) < 2:
            continue
        items = sorted(
            (selected[i] for i in positions),
            key=lambda c: (
                c.page_start,
                _to_int(payloads.get(c.citation_id, {}).get("chunk_index")),
                c.citation_id,
            ),
        )
        for pos, item in zip(positions, items):
            selected[pos] = item
    return selected


# --------------------------------------------------------------------------- #
# Public entrypoints
# --------------------------------------------------------------------------- #


def search_legal_corpus(intake_result: CaseIntakeResult, max_total_chunks: int = 14) -> VectorSearchResult:
    collection = _collection_name()
    result = VectorSearchResult(
        filename=intake_result.filename,
        file_hash=intake_result.file_hash,
        collection_name=collection,
        total_queries_executed=0,
    )

    # Guard check — no Gemini or Qdrant calls.
    if not intake_result.can_proceed_downstream or intake_result.document_status == "unreadable":
        result.warnings.append("Vector search skipped: document is unreadable or not cleared for downstream processing.")
        return result

    max_total_chunks = max(1, int(max_total_chunks))
    client = _get_qdrant()
    store: dict[str, RetrievedLegalChunk] = {}
    payloads: dict[str, dict[str, Any]] = {}
    stats = _Stats()
    warnings: list[str] = []

    # Deduplicate provisions and cap their number.
    provisions: list[ExtractedProvision] = []
    seen_prov: set[tuple[str, str]] = set()
    for prov in intake_result.extracted_provisions or []:
        key = (prov.act_code, _normalize_section(prov.section_or_article)[0])
        if key[1] and key not in seen_prov:
            seen_prov.add(key)
            provisions.append(prov)
    if len(provisions) > MAX_PROVISIONS:
        warnings.append(f"Provision lookups capped at {MAX_PROVISIONS} of {len(provisions)}.")
        provisions = provisions[:MAX_PROVISIONS]

    # Stage 1
    _stage1_metadata(client, collection, provisions, store, payloads, stats, warnings)

    # Stage 2
    queries = _collect_queries(intake_result)
    if queries:
        result.total_queries_executed = _stage2_vector(
            client, collection, queries, store, payloads, stats, warnings
        )

    # Stage 3
    bridges = _stage3_bridge(client, collection, provisions, store, payloads, stats, warnings)

    # Stage 4
    chunks = _stage4_finalize(store, payloads, max_total_chunks)

    if not chunks and stats.calls > 0 and stats.errors >= stats.calls:
        raise VectorSearchError("All Qdrant/Gemini calls failed: " + " | ".join(warnings[:3]))
    if not chunks:
        warnings.append("No legal chunks retrieved for this filing.")

    result.crosswalk_bridges = bridges
    result.chunks = chunks
    result.warnings = _unique(warnings)
    return result


def fetch_citation_by_id(citation_id: str) -> RetrievedLegalChunk | None:
    """Direct Qdrant payload lookup by citation_id (click-to-read endpoint)."""
    cid = (citation_id or "").strip()
    if not cid:
        return None
    client = _get_qdrant()
    collection = _collection_name()
    flt = models.Filter(must=[_kw("citation_id", cid)])
    points, _ = _qdrant_retry(
        lambda: client.scroll(
            collection_name=collection,
            scroll_filter=flt,
            limit=1,
            with_payload=True,
            with_vectors=False,
        ),
        f"citation lookup[{cid}]",
    )
    if not points:
        return None
    return _payload_to_chunk(
        points[0].payload, score=1.0, method="citation_lookup", matched_by=[cid]
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _print_summary(result: VectorSearchResult) -> None:
    print(f"\nFile: {result.filename} ({result.file_hash[:12]}...)")
    print(f"Collection: {result.collection_name} | vector queries executed: {result.total_queries_executed}")
    print(f"\n=== Crosswalk bridges ({len(result.crosswalk_bridges)}) ===")
    for b in result.crosswalk_bridges:
        print(
            f"  {b.source_provision} -> {b.mapped_act_code or '?'} "
            f"{', '.join(b.candidate_counterpart_sections)}  [{b.crosswalk_citation_id}]"
        )
        print(f"    excerpt: {b.excerpt[:160]}")
    print(f"\n=== Retrieved chunks ({len(result.chunks)}) ===")
    for c in result.chunks:
        print(f"  {c.relevance_score:5.2f}  {c.retrieval_method:<26} {c.citation_id}")
        print(f"         {c.display_title[:110]}")
    if result.warnings:
        print("\n=== Warnings ===")
        for w in result.warnings:
            print(f"  - {w}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lexora vector search (Step 3).")
    parser.add_argument("pdf", nargs="?", help="Sample filing PDF to run through OCR -> intake -> search")
    parser.add_argument("--citation", help="Look up a single citation_id, e.g. BNSS-483")
    parser.add_argument("--json", action="store_true", help="Dump full VectorSearchResult as JSON")
    parser.add_argument("--max-chunks", type=int, default=14, help="max_total_chunks (default 14)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        if args.citation:
            chunk = fetch_citation_by_id(args.citation)
            if chunk is None:
                print(f"No chunk found for citation_id '{args.citation}'.")
                return 1
            if args.json:
                print(chunk.model_dump_json(indent=2))
            else:
                print(f"[{chunk.citation_id}] {chunk.display_title}")
                print(f"{chunk.act_name} | pages {chunk.page_start}-{chunk.page_end} | {chunk.source_file}\n")
                print(chunk.text)
            return 0

        if not args.pdf:
            parser.error("provide a PDF path or --citation <citation_id>")

        from ocr_pipeline import process_pdf_ocr
        from case_intake import run_case_intake

        from pathlib import Path
        pdf_path = Path(args.pdf)
        ocr_result = process_pdf_ocr(filename=pdf_path.name, pdf_bytes=pdf_path.read_bytes())
        intake = run_case_intake(ocr_result)
        result = search_legal_corpus(intake, max_total_chunks=args.max_chunks)

        if args.json:
            print(result.model_dump_json(indent=2))
        else:
            _print_summary(result)
        return 0
    except VectorSearchError as exc:
        print(f"VectorSearchError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
