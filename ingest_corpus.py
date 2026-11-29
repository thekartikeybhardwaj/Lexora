#!/usr/bin/env python3
"""
ingest_corpus.py - Judicial Backlog Brain / Lexora offline corpus ingestion.

Standalone CLI (never imported by main.py). Reads the PDFs under ./legal_corpus,
chunks them with legal-aware parsers, embeds them with Gemini
(gemini-embedding-001, 768 dims, RETRIEVAL_DOCUMENT) and upserts vectors plus the
full readable text into Qdrant Cloud.

    legal_corpus/
      constitution/Constitution_of_India.pdf
      statutes/BNS_2023.pdf, BNSS_2023.pdf, BSA_2023.pdf, Limitation_Act_1963.pdf,
               Crosswalk_BNS_IPC.pdf, Crosswalk_BNSS_CrPC.pdf, Crosswalk_BSA_IEA.pdf
      precedents/Case_Short_Name_Year.pdf

Usage:
    python ingest_corpus.py --dry-run --preview 3     # parse + chunk only (no API calls)
    python ingest_corpus.py                           # ingest everything (resumable)
    python ingest_corpus.py --only BNSS               # only files whose path contains "BNSS"
    python ingest_corpus.py --force --only Antil      # re-ingest one file from scratch
    python ingest_corpus.py --recreate --yes          # drop + recreate the collection first

Crash-resume / idempotency:
    Point IDs are deterministic (source file + SHA-256 + parser version + citation_id).
    On every run each file is chunked locally, the IDs already stored in Qdrant are
    fetched, and only the missing chunks are embedded. Points left over from an older
    version of a PDF (different hash) or an older parser version are deleted first.

Requires: pip install pypdf google-genai qdrant-client python-dotenv
.env:     GEMINI_API_KEY, QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION (optional)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import logging
import os
import re
import sys
import time
import unicodedata
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

load_dotenv()
logging.getLogger("pypdf").setLevel(logging.ERROR)
log = logging.getLogger("ingest_corpus")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
CORPUS_DIR = Path(__file__).resolve().parent / "legal_corpus"
DEFAULT_COLLECTION = "lexora_legal_corpus"
PARSER_VERSION = "1.0"

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
MAX_EMBED_CHARS = 3200  # keeps every embedding input far below the 2,048-token limit
EMBED_MAX_RETRIES = 6
EMBED_RETRY_DELAYS = (10, 20, 40, 60, 90, 120)

MAX_CHUNK_CHARS = 2400          # statutes / constitution
CHUNK_OVERLAP = 200
SCHEDULE_TARGET = 1800
CROSSWALK_TARGET, CROSSWALK_MAX, CROSSWALK_OVERLAP = 1400, 2200, 200
PRECEDENT_TARGET, PRECEDENT_MAX, PRECEDENT_OVERLAP = 1600, 2200, 250

MIN_SECTIONS = 5                # fewer sections than this on a long PDF => fallback
MIN_PAGES_FOR_SECTION_CHECK = 10
MIN_PDF_ALNUM = 100             # fewer alphanumerics than this => scanned PDF
MIN_CHUNK_ALNUM = 15
MAX_SECTION_JUMP = 10
SLUG_MAX = 32

INDEX_FIELDS = (
    "corpus",
    "corpora",
    "act_code",
    "legacy_act_code",
    "section_or_article",
    "citation_id",
    "source_file",
    "mentioned_sections",
    # extra keyword indexes (needed for resume/cleanup and for 3-tier filtering)
    "file_hash",
    "parser_version",
    "doc_type",
    "mentioned_acts",
)

# filename -> (act_code, id_prefix, corpus, corpora, act_name, short_label, year)
BARE_ACTS: dict[str, tuple] = {
    "bns_2023.pdf": ("BNS", "BNS", "statute", ["statute"],
                     "Bharatiya Nyaya Sanhita, 2023", "BNS 2023", 2023),
    "bnss_2023.pdf": ("BNSS", "BNSS", "statute", ["statute", "procedure"],
                      "Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS 2023", 2023),
    "bsa_2023.pdf": ("BSA", "BSA", "statute", ["statute", "procedure"],
                     "Bharatiya Sakshya Adhiniyam, 2023", "BSA 2023", 2023),
    "limitation_act_1963.pdf": ("LIMITATION", "LIMITATION", "procedure", ["statute", "procedure"],
                                "Limitation Act, 1963", "Limitation Act 1963", 1963),
    "ipc_1860.pdf": ("IPC", "IPC", "statute", ["statute"],
                     "Indian Penal Code, 1860", "IPC 1860", 1860),
    "crpc_1973.pdf": ("CrPC", "CRPC", "statute", ["statute", "procedure"],
                      "Code of Criminal Procedure, 1973", "CrPC 1973", 1973),
    "iea_1872.pdf": ("IEA", "IEA", "statute", ["statute", "procedure"],
                     "Indian Evidence Act, 1872", "IEA 1872", 1872),
    "cpc_1908.pdf": ("OTHER", "CPC", "statute", ["statute", "procedure"],
                     "Code of Civil Procedure, 1908", "CPC 1908", 1908),
}

CROSSWALKS: dict[str, tuple[str, str, str]] = {
    "crosswalk_bns_ipc.pdf": ("BNS", "IPC", "MHA BPR&D Crosswalk: BNS 2023 vs IPC 1860"),
    "crosswalk_bnss_crpc.pdf": ("BNSS", "CrPC", "MHA BPR&D Crosswalk: BNSS 2023 vs CrPC 1973"),
    "crosswalk_bsa_iea.pdf": ("BSA", "IEA", "MHA BPR&D Crosswalk: BSA 2023 vs IEA 1872"),
}
CROSSWALK_CODES = {"bns": "BNS", "bnss": "BNSS", "bsa": "BSA",
                   "ipc": "IPC", "crpc": "CrPC", "iea": "IEA"}

Line = tuple[str, int]        # (text, 1-based pdf page)
Unit = tuple[str, int, int]   # (text, page_start, page_end)


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class DocMeta:
    path: Path
    source_file: str
    doc_type: str            # constitution | statute | crosswalk | precedent
    corpus: str
    corpora: list[str]
    act_code: str
    legacy_act_code: str | None
    act_name: str
    short_label: str
    year: int | None
    id_prefix: str
    case_name: str | None = None
    case_slug: str | None = None


@dataclass
class RawChunk:
    citation_id: str
    display_title: str
    section_or_article: str | None
    mentioned_sections: list[str]
    mentioned_acts: list[str]
    chapter_or_part: str | None
    page_start: int
    page_end: int
    text: str
    chunk_index: int = 0


@dataclass
class FileReport:
    source_file: str
    status: str = "pending"   # ingested | resumed | skipped | failed | dry-run
    chunks: int = 0
    embedded: int = 0
    already_present: int = 0
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Classification (folder + filename)
# --------------------------------------------------------------------------- #
def _file_year(stem: str) -> int | None:
    m = re.search(r"(?:^|[_\s-])((?:18|19|20)\d{2})$", stem)
    return int(m.group(1)) if m else None


def parse_case_filename(stem: str) -> tuple[str, int | None]:
    """'Satender_Kumar_Antil_v_CBI_2022' -> ('Satender Kumar Antil v CBI', 2022)."""
    name = " " + stem.replace("_", " ").strip()
    year = None
    m = re.search(r"[\s(\-]((?:19|20)\d{2})\)?\s*$", name)
    if m:
        year = int(m.group(1))
        name = name[: m.start()]
    name = name.strip(" -(")
    name = re.sub(r"\s+(?:vs?\.?|versus)\s+", " v ", name, flags=re.I)
    name = re.sub(r"\s+", " ", name).strip()
    return (name or stem), year


def _slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").upper()


def _make_slug(name_part: str, year: int | None) -> str:
    suffix = f"-{year}" if year else ""
    base = _slugify(name_part) or "CASE"
    room = SLUG_MAX - len(suffix)
    if len(base) > room:
        cut = base.rfind("-", 0, room + 1)
        base = base[:cut] if cut > 3 else base[:room]
    return f"{base}{suffix}".strip("-")


def assign_case_slugs(metas: list[DocMeta]) -> None:
    """
    Slug = petitioner name + year (<= 32 chars), e.g. SATENDER-KUMAR-ANTIL-2022.
    If two cases share the same slug, the full case name is used; any remaining
    collision gets a numeric suffix (ordered by file path, so it is deterministic).
    """
    prec = [m for m in metas if m.doc_type == "precedent"]
    short: dict[str, str] = {}
    full: dict[str, str] = {}
    for m in prec:
        name = m.case_name or m.path.stem
        first_party = re.split(r"\s+v\s+", name, maxsplit=1)[0]
        short[m.source_file] = _make_slug(first_party, m.year)
        full[m.source_file] = _make_slug(name, m.year)
    short_counts = Counter(short.values())
    seen: Counter = Counter()
    for m in sorted(prec, key=lambda x: x.source_file):
        slug = short[m.source_file] if short_counts[short[m.source_file]] == 1 else full[m.source_file]
        seen[slug] += 1
        if seen[slug] > 1:
            n = seen[slug]
            slug = f"{slug[: SLUG_MAX - len(str(n)) - 1]}-{n}"
        m.case_slug = slug


def _crosswalk_meta(path: Path, source_file: str, name: str, stem: str) -> DocMeta | None:
    info = CROSSWALKS.get(name)
    if info is None:
        parts = stem.split("_")[1:]
        if len(parts) == 2 and parts[0].lower() in CROSSWALK_CODES and parts[1].lower() in CROSSWALK_CODES:
            new, old = CROSSWALK_CODES[parts[0].lower()], CROSSWALK_CODES[parts[1].lower()]
            info = (new, old, f"MHA BPR&D Crosswalk: {new} vs {old}")
        else:
            return None
    new, old, act_name = info
    return DocMeta(
        path=path, source_file=source_file, doc_type="crosswalk", corpus="crosswalk",
        corpora=["crosswalk"], act_code=new, legacy_act_code=old, act_name=act_name,
        short_label=f"MHA Crosswalk ({new} <-> {old})", year=2023, id_prefix=new,
    )


def _statute_meta(path: Path, source_file: str, name: str, stem: str) -> DocMeta:
    info = BARE_ACTS.get(name)
    if info is not None:
        code, prefix, corpus, corpora, act_name, label, year = info
    else:  # unknown statute: OTHER / ["statute"]
        year = _file_year(stem)
        base = re.sub(r"[_\s-]*(?:18|19|20)\d{2}$", "", stem)
        code, corpus, corpora = "OTHER", "statute", ["statute"]
        prefix = _slugify(base)[:12] or "ACT"
        act_name = base.replace("_", " ").strip() + (f", {year}" if year else "")
        label = base.replace("_", " ").strip() + (f" {year}" if year else "")
    return DocMeta(
        path=path, source_file=source_file, doc_type="statute", corpus=corpus,
        corpora=list(corpora), act_code=code, legacy_act_code=None, act_name=act_name,
        short_label=label, year=year, id_prefix=prefix,
    )


def _precedent_meta(path: Path, source_file: str, stem: str) -> DocMeta:
    case_name, year = parse_case_filename(stem)
    return DocMeta(
        path=path, source_file=source_file, doc_type="precedent", corpus="precedent",
        corpora=["precedent"], act_code="OTHER", legacy_act_code=None,
        act_name=f"{case_name} ({year})" if year else case_name,
        short_label=case_name, year=year, id_prefix="PREC", case_name=case_name,
    )


def classify_file(root: Path, path: Path) -> DocMeta | None:
    rel = path.relative_to(root)
    top = rel.parts[0].lower() if len(rel.parts) > 1 else ""
    source_file = rel.as_posix()
    name = path.name.lower()
    stem = path.stem

    if top == "constitution":
        return DocMeta(
            path=path, source_file=source_file, doc_type="constitution", corpus="constitution",
            corpora=["constitution"], act_code="CONST", legacy_act_code=None,
            act_name="Constitution of India", short_label="Constitution of India",
            year=1950, id_prefix="CONST",
        )
    if top == "statutes":
        if name.startswith("crosswalk_"):
            return _crosswalk_meta(path, source_file, name, stem)
        return _statute_meta(path, source_file, name, stem)
    if top == "precedents":
        return _precedent_meta(path, source_file, stem)
    return None


def discover_files(root: Path) -> list[DocMeta]:
    metas: list[DocMeta] = []
    for sub in ("constitution", "statutes", "precedents"):
        folder = root / sub
        if not folder.is_dir():
            log.warning("Folder not found (skipped): %s", folder)
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() == ".pdf":
                meta = classify_file(root, p)
                if meta is None:
                    log.warning("Unrecognised file (skipped): %s", p)
                else:
                    metas.append(meta)
    return metas


# --------------------------------------------------------------------------- #
# PDF reading and text cleaning
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _alnum_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _extract_page(page, layout: bool) -> str:
    if layout:
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            text = ""
        if _alnum_count(text) >= 20 and text.count("\ufffd") <= max(2, len(text) // 50):
            return text
    return page.extract_text() or ""


def read_pdf_pages(path: Path, layout: bool) -> list[str]:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise RuntimeError(f"PDF is encrypted and could not be opened: {exc}") from exc
    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            pages.append(_extract_page(page, layout))
        except Exception as exc:
            log.warning("  page %d: text extraction failed (%s)", number, exc)
            pages.append("")
    return pages


_ZERO_WIDTH_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]+)-[ \t]*\n[ \t]*([a-z]+)")
_COMPOUND_PREFIXES = frozenset({
    "sub", "non", "co", "ex", "pre", "re", "inter", "self", "quasi", "semi",
    "vice", "cross", "anti", "counter", "multi", "by",
})


def _join_hyphen(m: re.Match) -> str:
    left, right = m.group(1), m.group(2)
    return f"{left}-{right}" if left.lower() in _COMPOUND_PREFIXES else f"{left}{right}"


def clean_page_text(raw: str, collapse_spaces: bool = True) -> str:
    text = unicodedata.normalize("NFKC", raw or "")
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = _HYPHEN_BREAK_RE.sub(_join_hyphen, text)
    lines = []
    for line in text.split("\n"):
        line = line.replace("\t", " ")
        if collapse_spaces:
            line = re.sub(r" {2,}", " ", line)
        lines.append(line.rstrip())
    return "\n".join(lines)


def _squeeze_blanks(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if not line.strip():
            if out and out[-1] != "":
                out.append("")
        else:
            out.append(line)
    while out and out[-1] == "":
        out.pop()
    return out


_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+)?[-\u2013\u2014\[(]?\s*\d{1,4}\s*[-\u2013\u2014\])]?\s*(?:of\s+\d{1,4})?\s*$", re.I)
_PAGE_OF_RE = re.compile(r"^\s*page\s+\d+(?:\s+of\s+\d+)?\s*$", re.I)
_JUDGMENT_NOISE_RE = re.compile(
    r"^\s*(?:(?:NON-)?REPORTABLE|IN THE SUPREME COURT OF INDIA|Digitally signed by.*|"
    r"Digitally Signed By.*|Signature Not Verified.*)\s*$", re.I)


def _norm_header(line: str) -> str:
    s = re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.strip().lower()))
    return s if (len(s) <= 100 and sum(c.isalpha() for c in s) >= 3) else ""


def strip_page_furniture(pages_lines: list[list[str]], judgment: bool) -> list[list[str]]:
    """Remove repeating running headers/footers and bare page numbers (page edges only)."""
    n = len(pages_lines)
    edges: list[set[int]] = []
    counts: Counter = Counter()
    for lines in pages_lines:
        idx = [i for i, l in enumerate(lines) if l.strip()]
        edge = set(idx[:3] + idx[-3:])
        edges.append(edge)
        counts.update({h for h in (_norm_header(lines[i]) for i in edge) if h})
    threshold = max(3, int(0.3 * n))
    repeated = {k for k, v in counts.items() if v >= threshold}

    out: list[list[str]] = []
    for lines, edge in zip(pages_lines, edges):
        idx = [i for i, l in enumerate(lines) if l.strip()]
        inner_edge = set(idx[:2] + idx[-2:])
        kept: list[str] = []
        for i, line in enumerate(lines):
            s = line.strip()
            if s:
                if i in edge and _norm_header(line) in repeated:
                    continue
                if i in inner_edge and _PAGE_NUM_RE.match(s):
                    continue
                if _PAGE_OF_RE.match(s):
                    continue
                if judgment and _JUDGMENT_NOISE_RE.match(s):
                    continue
            kept.append(line)
        out.append(kept)
    return out


def prepare_pages(meta: DocMeta, raw_pages: list[str]) -> list[list[str]]:
    if meta.doc_type == "crosswalk":
        pages: list[list[str]] = []
        for raw in raw_pages:
            text = clean_page_text(raw, collapse_spaces=False)
            lines: list[str] = []
            for line in text.split("\n"):
                s = line.strip()
                if not s or _PAGE_OF_RE.match(s):
                    lines.append("")
                else:
                    lines.append(re.sub(r"\s{2,}", " | ", s))
            pages.append(_squeeze_blanks(lines))
        return pages
    pages_lines = [clean_page_text(raw).split("\n") for raw in raw_pages]
    pages_lines = strip_page_furniture(pages_lines, judgment=(meta.doc_type == "precedent"))
    return [_squeeze_blanks(p) for p in pages_lines]


# --------------------------------------------------------------------------- #
# Reflow, splitting and packing
# --------------------------------------------------------------------------- #
_CLAUSE_RE = re.compile(r"^\(\s*(?:\d{1,3}[A-Za-z]?|[a-z]{1,3}|[ivxlc]{1,6}|[A-Z])\s*\)\s")
_PARA_WORD_RE = re.compile(r"^(?:Explanation|Illustrations?|Provided|Exceptions?|Note|Comment)\b")
_NUMBERED_PARA_RE = re.compile(r"^\d{1,3}\.\s+\S")
_SENT_SPLIT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\u201c\"\[])")


def _is_caps_heading(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and len(s) <= 140 and sum(c.isupper() for c in letters) / len(letters) >= 0.8


def reflow(lines: list[Line], numbered_paras: bool = False) -> list[Unit]:
    """Join hard-wrapped PDF lines into paragraphs; returns (text, page_start, page_end)."""
    units: list[Unit] = []
    cur: list[str] = []
    p0 = p1 = 0
    prev = ""

    def flush() -> None:
        if cur:
            units.append((" ".join(cur).strip(), p0, p1))
            cur.clear()

    for raw, page in lines:
        t = raw.strip()
        if not t:
            flush()
            prev = ""
            continue
        if cur:
            brk = False
            if _CLAUSE_RE.match(t) or _PARA_WORD_RE.match(t):
                brk = True
            elif numbered_paras and _NUMBERED_PARA_RE.match(t):
                brk = True
            elif _is_caps_heading(t) or _is_caps_heading(prev):
                brk = True
            elif prev[-1:] in (".", ":", ";", "\u2014") and len(prev) <= 75 and (
                    t[0].isupper() or t[0] in "\u201c\"[("):
                brk = True
            if brk:
                flush()
        if not cur:
            p0 = page
        cur.append(t)
        p1 = page
        prev = t
    flush()
    return [u for u in units if u[0]]


def explode(unit: Unit, limit: int) -> list[Unit]:
    """Split an oversized paragraph on sentence boundaries (hard-split as a last resort)."""
    text, a, b = unit
    if len(text) <= limit:
        return [unit]
    out: list[Unit] = []
    buf = ""
    for part in _SENT_SPLIT_RE.split(text):
        part = part.strip()
        while len(part) > limit:
            cut = part.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            if buf:
                out.append((buf, a, b))
                buf = ""
            out.append((part[:cut].strip(), a, b))
            part = part[cut:].strip()
        if not part:
            continue
        if buf and len(buf) + 1 + len(part) > limit:
            out.append((buf, a, b))
            buf = part
        else:
            buf = f"{buf} {part}" if buf else part
    if buf:
        out.append((buf, a, b))
    return out


def _tail(body: str, n: int) -> str:
    if n <= 0 or len(body) <= 2 * n:
        return ""
    tail = body[-n:]
    cut = tail.find(" ")
    return tail[cut + 1:].strip() if cut != -1 else tail.strip()


def pack_units(units: list[Unit], target: int, max_chars: int, overlap: int,
               header: str = "") -> list[Unit]:
    """
    Greedy paragraph packing. Every piece is <= max_chars. Pieces after the first carry
    `header` (e.g. the article/section heading) plus ~`overlap` chars of the previous piece.
    """
    hdr_len = len(header) + 1 if header else 0
    unit_limit = max(300, max_chars - overlap - hdr_len - 2)
    flat: list[Unit] = []
    for u in units:
        flat.extend(explode(u, unit_limit))

    pieces: list[Unit] = []
    buf: list[str] = []
    buf_len = 0
    p0 = p1 = 0
    carry = ""

    def prefix() -> str:
        parts = []
        if pieces and header:
            parts.append(header)
        if carry:
            parts.append(carry)
        return "\n".join(parts)

    def flush() -> None:
        nonlocal buf_len, carry
        body = "\n".join(buf)
        pre = prefix()
        pieces.append((f"{pre}\n{body}" if pre else body, p0, p1))
        carry = _tail(body, overlap)
        buf.clear()
        buf_len = 0

    for text, a, b in flat:
        pre = prefix()
        pre_len = len(pre) + 1 if pre else 0
        if buf and (buf_len + len(text) + 1 + pre_len > max_chars or buf_len + pre_len >= target):
            flush()
        if not buf:
            p0 = a
        buf.append(text)
        buf_len += len(text) + 1
        p1 = b
    if buf:
        flush()
    return pieces


def pack_rows(rows: list[Unit], target: int, max_chars: int, overlap: int) -> list[Unit]:
    """Pack table rows without splitting mid-row; overlap is made of whole trailing rows."""
    flat: list[Unit] = []
    for r in rows:
        flat.extend(explode(r, max_chars - overlap - 2))

    groups: list[list[Unit]] = []
    cur: list[Unit] = []
    cur_len = 0
    new_rows = 0
    for row in flat:
        rlen = len(row[0]) + 1
        if new_rows and (cur_len + rlen > max_chars or cur_len >= target):
            groups.append(list(cur))
            carry: list[Unit] = []
            total = 0
            for r in reversed(cur):
                if total + len(r[0]) + 1 > overlap:
                    break
                carry.insert(0, r)
                total += len(r[0]) + 1
            cur, cur_len, new_rows = carry, total, 0
            if cur_len + rlen > max_chars:
                cur, cur_len = [], 0
        cur.append(row)
        cur_len += rlen
        new_rows += 1
    if new_rows:
        groups.append(cur)
    return [("\n".join(r[0] for r in g), min(r[1] for r in g), max(r[2] for r in g)) for g in groups]


# --------------------------------------------------------------------------- #
# Reference extraction (sections / articles / acts)
# --------------------------------------------------------------------------- #
_NUM = r"\d{1,3}(?:-?[A-Z]{1,2}(?![A-Za-z]))?(?:\s?\(\s?[0-9A-Za-z]{1,4}\s?\))*"
_NUM_RE = re.compile(_NUM)
_REF_HEAD = (r"(?:\b[Ss]ections?|\b[Ss]ecs?\.|\b[Ss]s\.|\b[Aa]rticles?|\b[Aa]rts?\.|\b[Uu]/[Ss]\.?)")
_REF_RE = re.compile(
    rf"{_REF_HEAD}\s*((?:{_NUM})(?:\s*(?:,|/|&|and|or|to|r/w|read with)\s*(?:{_NUM}))*)")
_SECTION_CELL_RE = re.compile(
    rf"^(?:Sec(?:tion)?s?\.?\s*)?(?:{_NUM})(?:\s*(?:,|/|&|and|to|-|\u2013)\s*(?:{_NUM}))*$")
_SUBSEC_RE = re.compile(
    r"(?:^|(?<=[\u2014\u2013]))\s*\(\s*(\d{1,3}[A-Z]{0,2})\s*\)\s+(?=\S)", re.M)


def _norm_ref(tok: str) -> str:
    tok = re.sub(r"\s+", "", tok)
    return re.sub(r"^(\d{1,3})-([A-Z]{1,2})", r"\1\2", tok)


def _tokens_to_refs(tokens: list[str], out: list[str], seen: set[str]) -> None:
    for raw in tokens:
        tok = _norm_ref(raw)
        m = re.match(r"(\d{1,3}(?:[A-Z]{1,2})?)((?:\([^)]*\))*)$", tok)
        if not m or int(re.match(r"\d+", tok).group()) == 0:
            continue
        base, rest = m.group(1), re.findall(r"\([^)]*\)", m.group(2))
        variants = [base]
        if rest:
            variants.append(base + rest[0])
            if len(rest) > 1:
                variants.append(base + "".join(rest))
        for v in variants:
            if v not in seen:
                seen.add(v)
                out.append(v)


def extract_refs(text: str, cap: int = 60) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _REF_RE.finditer(text):
        _tokens_to_refs(_NUM_RE.findall(m.group(1)), out, seen)
    return out[:cap]


def crosswalk_mentions(text: str, cap: int = 80) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for row in text.split("\n"):
        for cell in row.split("|"):
            c = cell.strip()
            if 0 < len(c) <= 40 and _SECTION_CELL_RE.match(c):
                _tokens_to_refs(_NUM_RE.findall(c), out, seen)
    for ref in extract_refs(text, cap):
        if ref not in seen:
            seen.add(ref)
            out.append(ref)
    return out[:cap]


def _statute_mentions(number: str, text: str) -> list[str]:
    body = _SECTION_START_RE.sub("", text, count=1)
    subs: list[str] = []
    for m in _SUBSEC_RE.finditer(body):
        entry = f"{number}({m.group(1)})"
        if entry not in subs:
            subs.append(entry)
    return [number] + subs[:40]


_ACT_PATTERNS = {
    "IPC": re.compile(r"(?<![A-Za-z])(?:I\.\s?P\.\s?C\.?|IPC|Indian\s+Penal\s+Code)(?![A-Za-z])"),
    "CrPC": re.compile(r"(?<![A-Za-z])(?:Cr\.\s?P\.\s?C\.?|CrPC|Code\s+of\s+Criminal\s+Procedure)(?![A-Za-z])"),
    "IEA": re.compile(r"(?<![A-Za-z])(?:Indian\s+Evidence\s+Act|Evidence\s+Act|IEA)(?![A-Za-z])"),
    "BNS": re.compile(r"(?<![A-Za-z])(?:BNS|B\.N\.S\.|Bharatiya\s+Nyaya\s+Sanhita)(?![A-Za-z])"),
    "BNSS": re.compile(r"(?<![A-Za-z])(?:BNSS|B\.N\.S\.S\.|Bharatiya\s+Nagarik\s+Suraksha\s+Sanhita)(?![A-Za-z])"),
    "BSA": re.compile(r"(?<![A-Za-z])(?:BSA|B\.S\.A\.|Bharatiya\s+Sakshya\s+Adhiniyam)(?![A-Za-z])"),
    "LIMITATION": re.compile(r"Limitation\s+Act"),
    "CONST": re.compile(r"Constitution\s+of\s+India|(?<![A-Za-z])Articles?\s+\d"),
}


def detect_acts(text: str) -> list[str]:
    return [code for code, rx in _ACT_PATTERNS.items() if rx.search(text)]


# --------------------------------------------------------------------------- #
# Table-of-contents detection (Constitution & bare acts)
# --------------------------------------------------------------------------- #
_NUMBERED_RE = re.compile(r"^\s*\d{1,3}(?:-?[A-Z]{1,3})?\.\s+\S")
_TOC_HEADING_RE = re.compile(
    r"^\s*(?:ARRANGEMENT\s+OF\s+(?:SECTIONS|ARTICLES)|CONTENTS|TABLE\s+OF\s+CONTENTS|INDEX|ARTICLES|SECTIONS)\s*$")
_BODY_MARKER_RE = re.compile(
    r"BE\s+it\s+enacted\s+by\s+Parliament|WE,\s+THE\s+PEOPLE\s+OF\s+INDIA|"
    r"^\s*PREAMBLE\s*$|^\s*CHAPTER\s+I\s*$|^\s*PART\s+I\s*$", re.M | re.I)


def _is_toc_page(lines: list[str]) -> bool:
    ne = [l for l in lines if l.strip()]
    if len(ne) < 4:
        return False
    # Body pages carry "Title.—Text" headings and "(1)" clauses; TOC pages never do.
    body_marks = sum(1 for l in ne if re.search(r"\.\s*[\u2014\u2013]\s*\S", l))
    clauses = sum(1 for l in ne if _CLAUSE_RE.match(l.strip()))
    if body_marks >= 3 or clauses >= 3:
        return False
    heading = any(_TOC_HEADING_RE.match(l) for l in ne[:6])
    numbered = sum(1 for l in ne if _NUMBERED_RE.match(l) and len(l) <= 130)
    dotted = sum(1 for l in ne if re.search(r"\.{3,}\s*\d+\s*$", l))
    prose = sum(1 for l in ne if len(l) >= 100 and not _NUMBERED_RE.match(l))
    if heading and prose <= 3:
        return True
    if dotted >= 5:
        return True
    return numbered >= 8 and numbered / len(ne) >= 0.4 and prose <= 2


def find_body_start(pages_lines: list[list[str]]) -> int:
    """0-based index of the first page of the real statutory body (TOC pages precede it)."""
    n = len(pages_lines)
    window = min(n, max(8, min(n // 3, 60)))
    flags = [_is_toc_page(pages_lines[i]) for i in range(window)]
    last_toc, gap, seen = -1, 0, False
    for i, flagged in enumerate(flags):
        if flagged:
            last_toc, seen, gap = i, True, 0
        elif seen:
            gap += 1
            if gap >= 3:
                break
    if last_toc < 0:
        return 0
    start = last_toc + 1
    for i in range(last_toc + 1, min(window, last_toc + 5)):
        if _BODY_MARKER_RE.search("\n".join(pages_lines[i])):
            start = i
            break
    return start if start < n else 0


# --------------------------------------------------------------------------- #
# Structured parser: Constitution articles and bare-act sections
# --------------------------------------------------------------------------- #
_SECTION_START_RE = re.compile(r"^(?P<base>\d{1,3})(?:-?(?P<suf>[A-Z]{1,3}))?\.\s+(?=\S)")
_PART_RE = re.compile(r"^PART\s+(?P<id>[IVXLC]+[A-Z]{0,2}|\d{1,2}[A-Z]?)\b[\s.:\-\u2014\u2013]*(?P<rest>.*)$")
_CHAPTER_RE = re.compile(r"^CHAPTER\s+(?P<id>[IVXLC]+[A-Z]{0,2}|\d{1,3}[A-Z]?)\b[\s.:\-\u2014\u2013]*(?P<rest>.*)$")
_ORDINALS = {"FIRST": 1, "SECOND": 2, "THIRD": 3, "FOURTH": 4, "FIFTH": 5, "SIXTH": 6, "SEVENTH": 7,
             "EIGHTH": 8, "NINTH": 9, "TENTH": 10, "ELEVENTH": 11, "TWELFTH": 12}
_SCHEDULE_RE = re.compile(
    r"^(?:THE\s+)?(?:(?P<ord>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+)?"
    r"SCHEDULE\s*[.\-\u2014\u2013]*\s*(?:[\[(].*)?$")
_APPENDIX_RE = re.compile(r"^APPENDIX\b")
_FOOTNOTE_RE = re.compile(
    r"^(?:Ins\.|Subs\.|Omitted|Rep\.|Added|Substituted|Inserted|Amended|Re-?numbered|Cl\.|w\.e\.f|See\b|"
    r"Vide\b|The words|The figures|Clause|Sub-section)", re.I)


@dataclass
class _Section:
    number: str
    lines: list[Line]
    context: str | None


def _chapter_context(part: str | None, chapter: str | None) -> str | None:
    return " / ".join(x for x in (part, chapter) if x) or None


def _read_heading_title(lines: list[Line], i: int, rest: str) -> tuple[str, int]:
    title = rest.strip(" .-\u2014\u2013:")
    n = len(lines)
    for _ in range(2):
        k = i
        if k < n and not lines[k][0].strip():
            k += 1
        if k >= n:
            break
        nxt = lines[k][0].strip()
        if (not nxt or len(nxt) > 140 or _SECTION_START_RE.match(nxt) or _PART_RE.match(nxt)
                or _CHAPTER_RE.match(nxt) or _SCHEDULE_RE.match(nxt) or not _is_caps_heading(nxt)):
            break
        title = f"{title} {nxt}".strip()
        i = k + 1
        if len(title) > 160:
            break
    return title, i


def _is_real_section_start(base: int, suf: str, rest: str, last_base: int, last_suf: str,
                           const: bool, allow_jump: bool = False) -> bool:
    if not rest or base == 0 or _FOOTNOTE_RE.match(rest):
        return False
    if not (rest[0].isupper() or rest[0] in "([\u201c\""):
        return False
    if base > (395 if const else 999):
        return False
    if base == last_base:
        return bool(suf) and (len(suf), suf) > (len(last_suf), last_suf)
    if allow_jump:
        return base > last_base
    return last_base < base <= last_base + MAX_SECTION_JUMP


def _next_section_follows(lines: list[Line], i: int, base: int) -> bool:
    """A large numbering jump is accepted only if section base+1 follows shortly after."""
    for j in range(i, min(len(lines), i + 150)):
        m = _SECTION_START_RE.match(lines[j][0].strip())
        if m:
            b = int(m.group("base"))
            if b == base + 1 or (b == base and m.group("suf")):
                return True
    return False


def _parse_sections(body_lines: list[Line], const: bool):
    sections: list[_Section] = []
    schedules: list[tuple[int, list[Line]]] = []
    preface: list[Line] = []
    part: str | None = None
    chapter: str | None = None
    cur: _Section | None = None
    sched_no: int | None = None
    sched_lines: list[Line] = []
    last_base, last_suf = 0, ""

    def close_section() -> None:
        nonlocal cur
        if cur is not None:
            sections.append(cur)
            cur = None

    def close_schedule() -> None:
        nonlocal sched_no, sched_lines
        if sched_no is not None:
            schedules.append((sched_no, sched_lines))
        sched_no, sched_lines = None, []

    n = len(body_lines)
    i = 0
    while i < n:
        raw, page = body_lines[i]
        i += 1
        s = raw.strip()
        if not s:
            if sched_no is not None:
                sched_lines.append(("", page))
            elif cur is not None:
                cur.lines.append(("", page))
            continue

        if const and last_base >= 300 and _APPENDIX_RE.match(s):
            close_section()
            close_schedule()
            log.info("  stopped at appendix (not indexed)")
            break

        sm = _SCHEDULE_RE.match(s)
        if sm and last_base >= (300 if const else 1):
            no = _ORDINALS.get(sm.group("ord") or "", 1)
            if sched_no == no:
                continue
            close_section()
            close_schedule()
            sched_no = no
            continue
        if sched_no is not None:
            sched_lines.append((s, page))
            continue

        pm = _PART_RE.match(s)
        cm = None if pm else _CHAPTER_RE.match(s)
        if pm or cm:
            close_section()
            m = pm or cm
            title, i = _read_heading_title(body_lines, i, m.group("rest"))
            label = f"{'PART' if pm else 'CHAPTER'} {m.group('id')}"
            full = f"{label} - {title}" if title else label
            if pm:
                part, chapter = full, None
            else:
                chapter = full
            continue

        sm = _SECTION_START_RE.match(s)
        if sm:
            base = int(sm.group("base"))
            suf = sm.group("suf") or ""
            rest_text = s[sm.end():]
            ok = _is_real_section_start(base, suf, rest_text, last_base, last_suf, const)
            if not ok and base > last_base + MAX_SECTION_JUMP and _next_section_follows(body_lines, i, base):
                ok = _is_real_section_start(base, suf, rest_text, last_base, last_suf, const, True)
            if ok:
                close_section()
                cur = _Section(f"{base}{suf}", [(s, page)], _chapter_context(part, chapter))
                last_base, last_suf = base, suf
                continue
        if cur is not None:
            cur.lines.append((s, page))
        elif not sections:
            preface.append((s, page))

    close_section()
    close_schedule()
    return sections, schedules, preface


def _section_title(lines: list[Line]) -> str:
    head = " ".join(t for t, _ in lines[:5] if t.strip())
    rest = _SECTION_START_RE.sub("", head, count=1).strip()
    if not rest or rest[0] in "([":
        return ""
    m = re.match(r"^(?P<t>.{3,200}?)\.?\s*[\u2014\u2013]\s*", rest) or \
        re.match(r"^(?P<t>.{3,200}?)\.\s*-\s*(?=\()", rest)
    if m:
        title = m.group("t").strip(" .,;:")
        if title and "(1)" not in title and "(a)" not in title and len(title.split()) <= 30:
            return title
    first = _SECTION_START_RE.sub("", lines[0][0], count=1).strip()
    if first.endswith(".") and 3 <= len(first) <= 160 and not first.startswith("(") \
            and "\u2014" not in first:
        return first.rstrip(". ")
    return ""


def build_structured_chunks(meta: DocMeta, pages_lines: list[list[str]]) -> tuple[list[RawChunk], dict]:
    const = meta.doc_type == "constitution"
    start = find_body_start(pages_lines)
    body_lines: list[Line] = [
        (l, pno) for pno, lines in enumerate(pages_lines, 1) if pno - 1 >= start for l in lines]
    sections, schedules, preface = _parse_sections(body_lines, const)
    info = {"toc_pages_skipped": start, "sections": len(sections), "schedules": len(schedules),
            "fallback": False}
    log.info("  skipped %d front-matter/TOC page(s); found %d %s(s), %d schedule(s)",
             start, len(sections), "article" if const else "section", len(schedules))

    if len(sections) < MIN_SECTIONS and len(pages_lines) > MIN_PAGES_FOR_SECTION_CHECK:
        log.warning("  WARNING: only %d %s(s) detected in a %d-page PDF; "
                    "falling back to paragraph-aware chunking.",
                    len(sections), "article" if const else "section", len(pages_lines))
        info["fallback"] = True
        return build_paragraph_chunks(meta, body_lines), info

    noun = "Article" if const else "Section"
    chunks: list[RawChunk] = []

    if const:  # Preamble
        idx = next((i for i, (t, _) in enumerate(preface) if re.search(r"WE,?\s+THE\s+PEOPLE", t)), None)
        if idx is not None:
            units = reflow(preface[idx:])
            for k, (text, p0, p1) in enumerate(pack_units(units, MAX_CHUNK_CHARS, MAX_CHUNK_CHARS,
                                                          CHUNK_OVERLAP, "Preamble (continued)"), 1):
                if _alnum_count(text) >= MIN_CHUNK_ALNUM:
                    chunks.append(RawChunk(
                        citation_id="CONST-PREAMBLE" if k == 1 else f"CONST-PREAMBLE-P{k}",
                        display_title="Constitution of India — Preamble", section_or_article="Preamble",
                        mentioned_sections=["Preamble"], mentioned_acts=["CONST"], chapter_or_part=None,
                        page_start=p0, page_end=p1, text=text))

    for sec in sections:
        title = _section_title(sec.lines)
        header = f"{noun} {sec.number}" + (f" — {title}" if title else "") + " (continued)"
        pieces = pack_units(reflow(sec.lines), MAX_CHUNK_CHARS, MAX_CHUNK_CHARS, CHUNK_OVERLAP, header)
        base_id = f"CONST-ART-{sec.number}" if const else f"{meta.id_prefix}-{sec.number}"
        for k, (text, p0, p1) in enumerate(pieces, 1):
            if _alnum_count(text) < MIN_CHUNK_ALNUM:
                continue
            display = (f"{meta.short_label} — {noun} {sec.number}" + (f": {title}" if title else "")
                       + (f" (part {k}/{len(pieces)})" if len(pieces) > 1 else ""))
            chunks.append(RawChunk(
                citation_id=base_id if len(pieces) == 1 else f"{base_id}-P{k}",
                display_title=display, section_or_article=sec.number,
                mentioned_sections=_statute_mentions(sec.number, text),
                mentioned_acts=[meta.act_code], chapter_or_part=sec.context,
                page_start=p0, page_end=p1, text=text))

    for no, lines in schedules:
        header = f"{meta.short_label} — Schedule {no} (continued)"
        pieces = pack_units(reflow(lines, numbered_paras=True), SCHEDULE_TARGET, MAX_CHUNK_CHARS,
                            CHUNK_OVERLAP, header)
        for k, (text, p0, p1) in enumerate(pieces, 1):
            if _alnum_count(text) < MIN_CHUNK_ALNUM:
                continue
            refs = extract_refs(text)
            if not const:  # e.g. Limitation Act Schedule: "54. For specific performance ..."
                for m in re.finditer(r"^\s*(\d{1,3})\.\s", text, re.M):
                    if m.group(1) not in refs:
                        refs.append(m.group(1))
            chunks.append(RawChunk(
                citation_id=f"{meta.id_prefix}-SCH-{no}-C{k}",
                display_title=f"{meta.short_label} — Schedule {no}" + (f" (part {k})" if len(pieces) > 1 else ""),
                section_or_article=f"SCH{no}", mentioned_sections=refs[:80],
                mentioned_acts=[meta.act_code], chapter_or_part=f"SCHEDULE {no}",
                page_start=p0, page_end=p1, text=text))
    return chunks, info


def build_paragraph_chunks(meta: DocMeta, body_lines: list[Line]) -> list[RawChunk]:
    """Generic fallback: clean paragraph-aware chunking."""
    pieces = pack_units(reflow(body_lines), 1800, MAX_CHUNK_CHARS, CHUNK_OVERLAP)
    chunks: list[RawChunk] = []
    for text, p0, p1 in pieces:
        if _alnum_count(text) < MIN_CHUNK_ALNUM:
            continue
        idx = len(chunks)
        chunks.append(RawChunk(
            citation_id=f"{meta.id_prefix}-PARA-P{p0}-C{idx}",
            display_title=f"{meta.short_label} — pp. {p0}\u2013{p1}" if p1 != p0 else f"{meta.short_label} — p. {p0}",
            section_or_article=None, mentioned_sections=extract_refs(text),
            mentioned_acts=[meta.act_code], chapter_or_part=None,
            page_start=p0, page_end=p1, text=text))
    return chunks


# --------------------------------------------------------------------------- #
# Crosswalk parser (MHA BPR&D comparison tables)
# --------------------------------------------------------------------------- #
_ROW_START_RE = re.compile(
    r"^\|?\s*(?:Sec(?:tion)?s?\.?\s*)?\d{1,3}(?:-?[A-Z]{1,2}(?![A-Za-z]))?(?:\s?\([0-9A-Za-z]{1,4}\))*(?=\s|\||$|,|\.)")


def _join_row(parts: list[str]) -> str:
    out = parts[0]
    prev = parts[0]
    for part in parts[1:]:
        out += (" | " if len(prev) <= 30 and "|" not in prev else " ") + part
        prev = part
    return out


def build_crosswalk_chunks(meta: DocMeta, pages_lines: list[list[str]]) -> list[RawChunk]:
    rows: list[Unit] = []
    cur: list[str] = []
    p0 = p1 = 0
    cur_page = 0

    def flush() -> None:
        if cur:
            rows.append((_join_row(cur), p0, p1))
            cur.clear()

    for pno, lines in enumerate(pages_lines, 1):
        for line in lines:
            s = line.strip()
            if not s:
                continue
            if cur and (_ROW_START_RE.match(s) or pno != cur_page):
                flush()
            if not cur:
                p0 = pno
            cur.append(s)
            p1 = cur_page = pno
    flush()

    chunks: list[RawChunk] = []
    legacy = meta.legacy_act_code or ""
    for text, a, b in pack_rows(rows, CROSSWALK_TARGET, CROSSWALK_MAX, CROSSWALK_OVERLAP):
        if _alnum_count(text) < MIN_CHUNK_ALNUM:
            continue
        idx = len(chunks)
        chunks.append(RawChunk(
            citation_id=f"XWALK-{meta.act_code}-{legacy}-P{a}-C{idx}",
            display_title=f"MHA Crosswalk ({meta.act_code} <-> {legacy}) — Page {a}"
                          + (f"\u2013{b}" if b != a else ""),
            section_or_article=None, mentioned_sections=crosswalk_mentions(text),
            mentioned_acts=[c for c in (meta.act_code, legacy) if c], chapter_or_part=None,
            page_start=a, page_end=b, text=text))
    return chunks


# --------------------------------------------------------------------------- #
# Precedent parser
# --------------------------------------------------------------------------- #
def build_precedent_chunks(meta: DocMeta, pages_lines: list[list[str]]) -> list[RawChunk]:
    lines: list[Line] = [(l, pno) for pno, ls in enumerate(pages_lines, 1) for l in ls]
    pieces = pack_units(reflow(lines, numbered_paras=True), PRECEDENT_TARGET, PRECEDENT_MAX,
                        PRECEDENT_OVERLAP)
    slug = meta.case_slug or _make_slug(meta.case_name or meta.path.stem, meta.year)
    title_base = f"{meta.case_name}" + (f" ({meta.year})" if meta.year else "")
    chunks: list[RawChunk] = []
    for text, a, b in pieces:
        if _alnum_count(text) < MIN_CHUNK_ALNUM:
            continue
        idx = len(chunks)
        pages = f"p. {a}" if a == b else f"pp. {a}\u2013{b}"
        chunks.append(RawChunk(
            citation_id=f"PREC-{slug}-P{a}-C{idx}", display_title=f"{title_base} — {pages}",
            section_or_article=None, mentioned_sections=extract_refs(text),
            mentioned_acts=detect_acts(text), chapter_or_part=None,
            page_start=a, page_end=b, text=text))
    return chunks


# --------------------------------------------------------------------------- #
# Chunk assembly and payloads
# --------------------------------------------------------------------------- #
def build_chunks(meta: DocMeta, pages_lines: list[list[str]]) -> tuple[list[RawChunk], dict]:
    if meta.doc_type in ("constitution", "statute"):
        chunks, info = build_structured_chunks(meta, pages_lines)
    elif meta.doc_type == "crosswalk":
        chunks, info = build_crosswalk_chunks(meta, pages_lines), {}
    else:
        chunks, info = build_precedent_chunks(meta, pages_lines), {}

    seen: Counter = Counter()
    for i, rc in enumerate(chunks):
        rc.chunk_index = i
        seen[rc.citation_id] += 1
        if seen[rc.citation_id] > 1:  # duplicate section numbers inside one file
            rc.citation_id = f"{rc.citation_id}-D{seen[rc.citation_id]}"
    return chunks, info


def build_payload(meta: DocMeta, file_hash: str, rc: RawChunk) -> dict:
    return {
        "citation_id": rc.citation_id,
        "display_title": rc.display_title,
        "corpus": meta.corpus,
        "corpora": list(meta.corpora),
        "act_code": meta.act_code,
        "legacy_act_code": meta.legacy_act_code,
        "act_name": meta.act_name,
        "section_or_article": rc.section_or_article,
        "mentioned_sections": rc.mentioned_sections,
        "chapter_or_part": rc.chapter_or_part,
        "source_file": meta.source_file,
        "file_hash": file_hash,
        "page_start": rc.page_start,
        "page_end": rc.page_end,
        "chunk_index": rc.chunk_index,
        "year": meta.year,
        "text": rc.text,
        # extras used by the 3-tier retrieval and by resume/cleanup
        "doc_type": meta.doc_type,
        "case_name": meta.case_name,
        "mentioned_acts": rc.mentioned_acts,
        "parser_version": PARSER_VERSION,
    }


def build_embedding_text(meta: DocMeta, rc: RawChunk) -> str:
    head = f"[{meta.act_name} | {rc.display_title} | {rc.citation_id}]\n"
    body = rc.text
    room = MAX_EMBED_CHARS - len(head)
    if len(body) > room:
        body = body[:room].rstrip()
    return head + body


def point_id(source_file: str, file_hash: str, citation_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL,
                          f"lexora|{source_file}|{file_hash}|{PARSER_VERSION}|{citation_id}"))


# --------------------------------------------------------------------------- #
# Gemini embeddings
# --------------------------------------------------------------------------- #
class Embedder:
    def __init__(self, api_key: str, tpm: int, delay: float) -> None:
        self.client = genai.Client(api_key=api_key)
        self.tpm = tpm
        self.delay = delay
        self._window: deque[tuple[float, int]] = deque()

    def _throttle(self, est_tokens: int) -> None:
        if self.tpm <= 0:
            return
        while True:
            now = time.time()
            while self._window and now - self._window[0][0] >= 60:
                self._window.popleft()
            used = sum(t for _, t in self._window)
            if not self._window or used + est_tokens <= self.tpm:
                break
            wait = 60 - (now - self._window[0][0]) + 0.5
            log.info("  throttling %.0fs to respect --tpm %d", wait, self.tpm)
            time.sleep(max(wait, 1))
        self._window.append((time.time(), est_tokens))

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        if getattr(exc, "code", None) in (429, 500, 503):
            return True
        text = f"{type(exc).__name__} {exc}".upper()
        return any(m in text for m in ("RESOURCE_EXHAUSTED", "429", "503", "UNAVAILABLE", "OVERLOADED", "TIMEOUT"))

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._throttle(sum(len(t) for t in texts) // 3)
        for attempt in range(EMBED_MAX_RETRIES + 1):
            try:
                resp = self.client.models.embed_content(
                    model=EMBED_MODEL, contents=texts,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT",
                                                    output_dimensionality=EMBED_DIM))
                vectors = [list(e.values) for e in (resp.embeddings or [])]
                if len(vectors) != len(texts) or any(len(v) != EMBED_DIM for v in vectors):
                    raise RuntimeError(
                        f"Unexpected embedding response: {len(vectors)} vectors for {len(texts)} inputs")
                if self.delay > 0:
                    time.sleep(self.delay)
                return vectors
            except Exception as exc:
                if self._retryable(exc) and attempt < EMBED_MAX_RETRIES:
                    wait = EMBED_RETRY_DELAYS[min(attempt, len(EMBED_RETRY_DELAYS) - 1)]
                    m = re.search(r"retry(?:\s+in|delay\W+)\s*([\d.]+)\s*s", str(exc), re.I)
                    if m:
                        wait = max(wait, float(m.group(1)) + 1)
                    log.warning("  embedding rate-limit/transient error (%s). Retry %d/%d in %.0fs",
                                str(exc)[:120], attempt + 1, EMBED_MAX_RETRIES, wait)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Gemini embedding failed: {exc}") from exc
        raise RuntimeError("Gemini embedding failed")  # pragma: no cover


# --------------------------------------------------------------------------- #
# Qdrant helpers
# --------------------------------------------------------------------------- #
def _retry(fn, what: str, attempts: int = 4, base_delay: float = 2.0):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            log.warning("  %s failed (%s). Retry %d/%d in %.0fs", what, str(exc)[:120],
                        attempt, attempts - 1, delay)
            time.sleep(delay)


def _collection_exists(client: QdrantClient, name: str) -> bool:
    try:
        return bool(client.collection_exists(collection_name=name))
    except AttributeError:
        return name in {c.name for c in client.get_collections().collections}


def ensure_collection(client: QdrantClient, name: str, recreate: bool) -> None:
    if recreate and _collection_exists(client, name):
        log.warning("Deleting collection '%s' (--recreate)", name)
        client.delete_collection(collection_name=name)
    if not _collection_exists(client, name):
        log.info("Creating collection '%s' (%d dims, cosine)", name, EMBED_DIM)
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE))
    info = client.get_collection(collection_name=name)
    vectors = info.config.params.vectors
    size = getattr(vectors, "size", None)
    if size is not None and size != EMBED_DIM:
        raise RuntimeError(f"Collection '{name}' has vector size {size}, expected {EMBED_DIM}. "
                           "Use a different QDRANT_COLLECTION or pass --recreate.")
    existing = set((info.payload_schema or {}).keys())
    for fld in INDEX_FIELDS:
        if fld not in existing:
            log.info("Creating keyword payload index on '%s'", fld)
            client.create_payload_index(collection_name=name, field_name=fld,
                                        field_schema=models.PayloadSchemaType.KEYWORD)


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def existing_point_ids(client: QdrantClient, coll: str, source_file: str, file_hash: str) -> set[str]:
    flt = models.Filter(must=[_match("source_file", source_file), _match("file_hash", file_hash),
                              _match("parser_version", PARSER_VERSION)])
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(collection_name=coll, scroll_filter=flt, limit=512,
                                       offset=offset, with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in points)
        if offset is None:
            return ids


def delete_stale_points(client: QdrantClient, coll: str, source_file: str, file_hash: str) -> None:
    """Remove points of this file that came from another PDF version or parser version."""
    for stale in (models.Filter(must=[_match("source_file", source_file)],
                                must_not=[_match("file_hash", file_hash)]),
                  models.Filter(must=[_match("source_file", source_file)],
                                must_not=[_match("parser_version", PARSER_VERSION)])):
        client.delete(collection_name=coll, points_selector=models.FilterSelector(filter=stale), wait=True)


def delete_file_points(client: QdrantClient, coll: str, source_file: str) -> None:
    client.delete(collection_name=coll, wait=True,
                  points_selector=models.FilterSelector(
                      filter=models.Filter(must=[_match("source_file", source_file)])))


@dataclass
class Runtime:
    client: QdrantClient
    embedder: Embedder
    collection: str
    batch_size: int
    force: bool


def sync_file(meta: DocMeta, file_hash: str, chunks: list[RawChunk], rt: Runtime, rep: FileReport) -> None:
    src = meta.source_file
    if rt.force:
        _retry(lambda: delete_file_points(rt.client, rt.collection, src), "delete (force)")
        existing: set[str] = set()
    else:
        _retry(lambda: delete_stale_points(rt.client, rt.collection, src, file_hash), "stale cleanup")
        existing = _retry(lambda: existing_point_ids(rt.client, rt.collection, src, file_hash),
                          "scroll existing ids")

    todo = [(point_id(src, file_hash, rc.citation_id), rc) for rc in chunks]
    todo = [(pid, rc) for pid, rc in todo if pid not in existing]
    rep.already_present = len(chunks) - len(todo)
    if not todo:
        rep.status = "resumed"
        log.info("  already fully ingested (%d chunks present) - nothing to do", len(chunks))
        return
    if rep.already_present:
        log.info("  resuming: %d chunks already stored, %d to embed", rep.already_present, len(todo))

    for start in range(0, len(todo), rt.batch_size):
        batch = todo[start:start + rt.batch_size]
        vectors = rt.embedder.embed([build_embedding_text(meta, rc) for _, rc in batch])
        points = [models.PointStruct(id=pid, vector=vec, payload=build_payload(meta, file_hash, rc))
                  for (pid, rc), vec in zip(batch, vectors)]
        _retry(lambda: rt.client.upsert(collection_name=rt.collection, points=points, wait=True), "upsert")
        rep.embedded += len(batch)
        log.info("  embedded + stored %d/%d", rep.embedded, len(todo))
    rep.status = "ingested"


# --------------------------------------------------------------------------- #
# Per-file pipeline
# --------------------------------------------------------------------------- #
def process_file(meta: DocMeta, args: argparse.Namespace, rt: Runtime | None) -> FileReport:
    rep = FileReport(meta.source_file)
    try:
        file_hash = sha256_file(meta.path)
        raw_pages = read_pdf_pages(meta.path, layout=(meta.doc_type == "crosswalk"))
        total_alnum = sum(_alnum_count(p) for p in raw_pages)
        log.info("  %d page(s), %d alphanumeric chars, sha256 %s", len(raw_pages), total_alnum, file_hash[:12])
        if total_alnum < MIN_PDF_ALNUM:
            rep.status = "skipped"
            rep.notes.append("appears to be a scanned image PDF; requires selectable digital text")
            log.warning("  SKIPPED: %s appears to be a scanned image PDF; requires selectable digital text",
                        meta.source_file)
            return rep

        pages_lines = prepare_pages(meta, raw_pages)
        del raw_pages
        chunks, info = build_chunks(meta, pages_lines)
        del pages_lines
        rep.chunks = len(chunks)
        if info.get("fallback"):
            rep.notes.append("section parser fell back to paragraph chunking")
        if not chunks:
            rep.status = "failed"
            rep.notes.append("no chunks produced")
            log.error("  no chunks produced")
            return rep
        avg = sum(len(c.text) for c in chunks) // len(chunks)
        log.info("  %d chunk(s), avg %d chars", len(chunks), avg)

        for rc in chunks[: args.preview]:
            print(f"\n--- {rc.citation_id} | {rc.display_title} | pp.{rc.page_start}-{rc.page_end}\n"
                  f"    chapter_or_part={rc.chapter_or_part} section={rc.section_or_article} "
                  f"mentions={rc.mentioned_sections[:10]} acts={rc.mentioned_acts}\n"
                  f"{rc.text[:500]}{'...' if len(rc.text) > 500 else ''}")

        if args.dry_run or rt is None:
            rep.status = "dry-run"
            return rep
        sync_file(meta, file_hash, chunks, rt, rep)
    except Exception as exc:
        rep.status = "failed"
        rep.notes.append(str(exc))
        log.exception("  FAILED: %s", meta.source_file)
    finally:
        gc.collect()
    return rep


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest the Lexora legal corpus into Qdrant Cloud.")
    p.add_argument("--corpus-dir", default=str(CORPUS_DIR), help="folder containing constitution/, statutes/, precedents/")
    p.add_argument("--only", help="only process files whose relative path contains this text (case-insensitive)")
    p.add_argument("--dry-run", action="store_true", help="parse and chunk only; no Gemini/Qdrant calls")
    p.add_argument("--preview", type=int, default=0, metavar="N", help="print the first N chunks of every file")
    p.add_argument("--force", action="store_true", help="delete and re-ingest the selected files")
    p.add_argument("--recreate", action="store_true", help="drop and recreate the whole collection first")
    p.add_argument("--yes", action="store_true", help="skip the --recreate confirmation prompt")
    p.add_argument("--batch-size", type=int, default=16, help="chunks per embedding request (default 16)")
    p.add_argument("--embed-delay", type=float, default=1.0, help="seconds to pause after each embedding request")
    p.add_argument("--tpm", type=int, default=0, help="optional tokens-per-minute budget for embeddings (0 = off)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def build_runtime(args: argparse.Namespace) -> Runtime:
    missing = [k for k in ("GEMINI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Missing environment variable(s) in .env: {', '.join(missing)}")
    collection = os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)
    if args.recreate and not args.yes:
        answer = input(f"This will DELETE the whole collection '{collection}'. Type YES to continue: ")
        if answer.strip() != "YES":
            raise SystemExit("Aborted.")
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=120)
    ensure_collection(client, collection, args.recreate)
    embedder = Embedder(os.environ["GEMINI_API_KEY"], tpm=args.tpm, delay=args.embed_delay)
    return Runtime(client=client, embedder=embedder, collection=collection,
                   batch_size=max(1, min(args.batch_size, 100)), force=args.force)


def print_summary(reports: list[FileReport], elapsed: float) -> None:
    print("\n" + "=" * 78)
    print(f"{'FILE':44} {'STATUS':9} {'CHUNKS':>6} {'NEW':>5} {'HAD':>5}")
    print("-" * 78)
    for r in reports:
        print(f"{r.source_file[:44]:44} {r.status:9} {r.chunks:>6} {r.embedded:>5} {r.already_present:>5}")
        for note in r.notes:
            print(f"    ! {note[:90]}")
    print("-" * 78)
    print(f"{len(reports)} file(s), {sum(r.chunks for r in reports)} chunk(s), "
          f"{sum(r.embedded for r in reports)} embedded this run, {elapsed:.0f}s")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    root = Path(args.corpus_dir).resolve()
    if not root.is_dir():
        log.error("Corpus directory not found: %s", root)
        return 2

    metas = discover_files(root)
    assign_case_slugs(metas)  # before filtering, so citation IDs never depend on --only
    if args.only:
        metas = [m for m in metas if args.only.lower() in m.source_file.lower()]
    if not metas:
        log.error("No PDFs to process under %s", root)
        return 2

    rt = None if args.dry_run else build_runtime(args)
    reports: list[FileReport] = []
    started = time.time()
    try:
        for i, meta in enumerate(metas, 1):
            log.info("[%d/%d] %s  (%s, act=%s, corpus=%s)", i, len(metas), meta.source_file,
                     meta.doc_type, meta.act_code, meta.corpus)
            reports.append(process_file(meta, args, rt))
    except KeyboardInterrupt:
        log.warning("Interrupted. Re-run the same command to resume where it stopped.")
    print_summary(reports, time.time() - started)
    return 1 if any(r.status == "failed" for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
