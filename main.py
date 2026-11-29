"""
main.py — FastAPI entrypoint for Lexora / "Judicial Backlog Brain".

Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
  POST   /api/analyze                      PDF -> OCR -> intake -> vector search -> analysis (all in RAM)
  GET    /citation/{citation_id}           click-to-read corpus passage (primary alias)
  GET    /api/citations/{citation_id}      click-to-read corpus passage (API-prefixed alias)
  POST   /api/reminders                    create reminder (201; rejects CLOSED cases)
  GET    /api/reminders                    list (?file_hash=&status=)
  POST   /api/reminders/sync               Android app sends its email/SMS reminder plan
  GET    /api/reminders/sweep              send due reminders now (for a cron pinger)
  POST   /api/reminders/{id}/test-send     immediate delivery (demo)
  DELETE /api/reminders/{id}               cancel
  GET    /api/health                       service health check
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from case_intake import CaseIntakeError, run_case_intake
from legal_analyzer import HearingRecord, LegalAnalysisError, LegalAnalysisReport, analyze_case
from ocr_pipeline import OcrProcessingError, process_pdf_ocr
from reminder_service import (
    ReminderNotFoundError,
    ReminderValidationError,
    cancel_reminder,
    cancel_reminders_for_file,
    create_reminder,
    init_db,
    list_active_future_hearings,
    list_reminders,
    process_due_reminders,
    send_instant_confirmation,
    send_reminder_now,
    sync_app_plan,
)
from vector_search import RetrievedLegalChunk, VectorSearchError, fetch_citation_by_id, search_legal_corpus

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("lexora.main")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
SWEEP_INTERVAL_SECONDS = int(os.getenv("REMINDER_SWEEP_SECONDS") or "3600")


# --------------------------------------------------------------------------- #
# Lifespan: hourly reminder sweep
# --------------------------------------------------------------------------- #


async def _reminder_loop() -> None:
    while True:
        try:
            count = await run_in_threadpool(process_due_reminders)
            logger.info("Reminder sweep complete: %d processed", count)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Reminder sweep failed")
        await asyncio.sleep(SWEEP_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(init_db)
    task = asyncio.create_task(_reminder_loop(), name="lexora-reminder-loop")
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="Lexora — Judicial Backlog Brain", version="2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Analysis pipeline (100% in-RAM PDF handoff + reminder integration)
# --------------------------------------------------------------------------- #


def _integrate_reminders_with_report(report: LegalAnalysisReport) -> LegalAnalysisReport:
    """
    - CLOSED cases: cancel any previously scheduled active reminders for this file_hash and
      guarantee future_hearings == [], suggested_next_steps == [], extracted_deadlines == [].
    - OPEN cases: merge any tracked active future hearing reminders from reminder_service.py
      into report.future_hearings (deduplicated by date_iso + title).
    """
    if not report.can_render_report:
        return report

    if report.case_status == "CLOSED":
        cancelled = cancel_reminders_for_file(report.file_hash)
        if cancelled:
            logger.info("Cancelled %d active reminder(s) for CLOSED case %s", cancelled, report.file_hash[:12])
        report.future_hearings = []
        report.suggested_next_steps = []
        report.extracted_deadlines = []
        return report

    if report.case_status == "OPEN":
        tracked = list_active_future_hearings(report.file_hash)
        existing_keys = {
            (h.date_iso or "", h.summary.lower().strip()) for h in report.future_hearings
        }
        for rec in tracked:
            key = (rec["due_date_iso"], rec["title"].lower().strip())
            if key in existing_keys:
                continue
            existing_keys.add(key)
            report.future_hearings.append(
                HearingRecord(
                    date_text=rec["due_date_iso"],
                    date_iso=rec["due_date_iso"],
                    summary=rec["title"],
                    order_or_outcome=rec.get("notes"),
                    source="reminder_service",
                    filing_citations=[],
                    corpus_citations=[],
                )
            )
    return report


def _run_pipeline(pdf_bytes: bytes, filename: str) -> LegalAnalysisReport:
    safe_name = re.sub(r"[^\w.\- ]", "_", Path(filename).name) or "filing.pdf"
    ocr_result = process_pdf_ocr(filename=safe_name, pdf_bytes=pdf_bytes)
    intake_result = run_case_intake(ocr_result)
    search_result = search_legal_corpus(intake_result)
    report = analyze_case(ocr_result, intake_result, search_result)
    return _integrate_reminders_with_report(report)


@app.post("/api/analyze", response_model=LegalAnalysisReport)
async def analyze(file: UploadFile = File(...)) -> LegalAnalysisReport:
    name = file.filename or "filing.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF filings are supported.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 25 MB limit.")
    try:
        return await run_in_threadpool(_run_pipeline, data, name)
    except OcrProcessingError as exc:
        logger.warning("OCR failure for %s: %s", name, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (CaseIntakeError, VectorSearchError, LegalAnalysisError) as exc:
        logger.error("Pipeline failure: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected pipeline failure")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc


async def _lookup_citation(citation_id: str) -> RetrievedLegalChunk:
    try:
        chunk = await run_in_threadpool(fetch_citation_by_id, citation_id)
    except VectorSearchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if chunk is None:
        raise HTTPException(status_code=404, detail=f"Citation not found: {citation_id}")
    return chunk


@app.get("/citation/{citation_id}", response_model=RetrievedLegalChunk)
async def get_citation_root(citation_id: str) -> RetrievedLegalChunk:
    return await _lookup_citation(citation_id)


@app.get("/api/citations/{citation_id}", response_model=RetrievedLegalChunk)
async def get_citation_api(citation_id: str) -> RetrievedLegalChunk:
    return await _lookup_citation(citation_id)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip(),
        "collection": (os.getenv("QDRANT_COLLECTION") or "lexora_legal_corpus").strip(),
    }


# --------------------------------------------------------------------------- #
# Reminders
# --------------------------------------------------------------------------- #


class ReminderCreateRequest(BaseModel):
    file_hash: str | None = None
    case_title: str
    case_status: str | None = None
    deadline_type: str
    title: str
    due_date_iso: str
    remind_days_before: int = 1
    recipient_email: str | None = None
    recipient_mobile: str | None = None
    notes: str | None = None
    send_confirmation_now: bool = True


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ReminderNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


@app.post("/api/reminders", status_code=201)
async def create_reminder_endpoint(
    body: ReminderCreateRequest, background_tasks: BackgroundTasks
) -> dict[str, Any]:
    try:
        reminder = await run_in_threadpool(
            lambda: create_reminder(
                case_title=body.case_title,
                deadline_type=body.deadline_type,
                title=body.title,
                due_date_iso=body.due_date_iso,
                file_hash=body.file_hash,
                case_status=body.case_status,
                remind_days_before=body.remind_days_before,
                recipient_email=body.recipient_email,
                recipient_mobile=body.recipient_mobile,
                notes=body.notes,
            )
        )
    except ReminderValidationError as exc:
        raise _http_error(exc) from exc
    if body.send_confirmation_now:
        background_tasks.add_task(send_instant_confirmation, reminder["id"])
    return reminder


@app.get("/api/reminders")
async def list_reminders_endpoint(
    file_hash: str | None = None, status: str | None = None
) -> list[dict[str, Any]]:
    try:
        return await run_in_threadpool(list_reminders, file_hash, status)
    except ReminderValidationError as exc:
        raise _http_error(exc) from exc


# --- Reminder plan from the Android app (email + SMS) ----------------------- #


class AppReminder(BaseModel):
    hearingId: str
    caseId: str
    caseTitle: str = ""
    caseType: str = ""
    court: str = ""
    hearingAt: str  # ISO local date-time, e.g. 2026-12-04T10:30
    remindAt: str   # ISO local date-time


class AppReminderPlan(BaseModel):
    deviceId: str
    email: str | None = None   # null = no email
    phone: str | None = None   # null = no SMS
    timeZone: str = "Asia/Kolkata"
    hideDetails: bool = False
    reminders: list[AppReminder] = []


@app.post("/api/reminders/sync")
async def sync_reminders_endpoint(
    body: AppReminderPlan, background_tasks: BackgroundTasks
) -> dict[str, int]:
    try:
        result = await run_in_threadpool(
            lambda: sync_app_plan(
                device_id=body.deviceId,
                email=body.email,
                mobile=body.phone,
                reminders=[r.model_dump() for r in body.reminders],
                hide_details=body.hideDetails,
            )
        )
    except ReminderValidationError as exc:
        raise _http_error(exc) from exc
    # Send anything already due right now (the free server may be asleep during the hourly sweep)
    background_tasks.add_task(process_due_reminders)
    return result


@app.api_route("/api/reminders/sweep", methods=["GET", "POST"])
async def sweep_reminders_endpoint() -> dict[str, int]:
    """Send every reminder that is due now. A free cron service can call this every 10 minutes."""
    count = await run_in_threadpool(process_due_reminders)
    return {"processed": count}


@app.post("/api/reminders/{reminder_id}/test-send")
async def test_send_reminder(reminder_id: str) -> dict[str, Any]:
    try:
        return await run_in_threadpool(send_reminder_now, reminder_id)
    except (ReminderNotFoundError, ReminderValidationError) as exc:
        raise _http_error(exc) from exc


@app.delete("/api/reminders/{reminder_id}")
async def delete_reminder(reminder_id: str) -> dict[str, str]:
    try:
        await run_in_threadpool(cancel_reminder, reminder_id)
    except ReminderNotFoundError as exc:
        raise _http_error(exc) from exc
    return {"status": "cancelled", "reminder_id": reminder_id}
