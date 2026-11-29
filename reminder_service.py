"""
reminder_service.py — Hearing & Limitation Deadline Reminder System for Lexora.

Stdlib only: sqlite3 persistence, smtplib email, urllib (Twilio REST or generic webhook) for SMS/WhatsApp.
Delivery is env-driven; with REMINDER_DRY_RUN=true (or unset credentials) every payload is logged
with a [DRY-RUN NOTIFICATION] marker and treated as delivered, so demos never crash.

Closed-case safety:
- Creating an active reminder for a CLOSED case is strictly rejected (ReminderValidationError).
- `cancel_reminders_for_file(file_hash)` cancels any previously scheduled reminders if a case is
  subsequently determined to be CLOSED.
- `list_active_future_hearings(file_hash)` returns active SCHEDULED hearing reminders on or after
  today (IST) so `main.py` can merge tracked hearings into `future_hearings` for OPEN cases.
"""

from __future__ import annotations

import base64
import html
import json
import logging
import os
import re
import smtplib
import sqlite3
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("lexora.reminders")

IST = timezone(timedelta(hours=5, minutes=30))  # Asia/Kolkata, no tzdata dependency
VALID_DEADLINE_TYPES = {
    "HEARING_DATE",
    "LIMITATION_EXPIRY",
    "BAIL_OR_REMAND_DATE",
    "COMPLIANCE_OR_REPLY_DATE",
    "OTHER",
}
VALID_STATUSES = {"SCHEDULED", "SENT", "PARTIAL_FAILED", "CANCELLED"}
_TYPE_LABELS = {
    "HEARING_DATE": "Hearing date",
    "LIMITATION_EXPIRY": "Limitation expiry",
    "BAIL_OR_REMAND_DATE": "Bail/remand date",
    "COMPLIANCE_OR_REPLY_DATE": "Compliance/reply date",
    "OTHER": "Deadline",
}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DB_LOCK = threading.Lock()
_SWEEP_LOCK = threading.Lock()


class ReminderValidationError(ValueError):
    """Invalid reminder input or invalid state transition."""


class ReminderNotFoundError(LookupError):
    """No reminder with the given id."""


# --------------------------------------------------------------------------- #
# Time & env helpers
# --------------------------------------------------------------------------- #


def _today_ist() -> date:
    return datetime.now(IST).date()


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _db_path() -> str:
    return os.getenv("REMINDER_DB_PATH") or str(Path(__file__).resolve().parent / "lexora_reminders.db")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _DB_LOCK, _connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                file_hash TEXT,
                case_title TEXT NOT NULL,
                deadline_type TEXT NOT NULL,
                title TEXT NOT NULL,
                due_date_iso TEXT NOT NULL,
                remind_days_before INTEGER NOT NULL DEFAULT 1,
                recipient_email TEXT,
                recipient_mobile TEXT,
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'SCHEDULED'
                    CHECK (status IN ('SCHEDULED','SENT','PARTIAL_FAILED','CANCELLED')),
                last_error TEXT,
                created_at_utc TEXT NOT NULL,
                sent_at_utc TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reminders_status_due ON reminders(status, due_date_iso)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reminders_file_hash ON reminders(file_hash)")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def normalize_mobile(raw: str | None) -> str | None:
    """Normalize to E.164. Bare 10-digit Indian mobiles (6-9 start) get +91."""
    if raw is None or not str(raw).strip():
        return None
    s = re.sub(r"[\s\-().]", "", str(raw).strip())
    if s.startswith("00"):
        s = "+" + s[2:]
    if s.startswith("+"):
        digits = s[1:]
    else:
        digits = s
        if re.fullmatch(r"[6-9]\d{9}", digits):
            digits = "91" + digits
        elif re.fullmatch(r"0[6-9]\d{9}", digits):
            digits = "91" + digits[1:]
    if not re.fullmatch(r"[1-9]\d{7,14}", digits):
        raise ReminderValidationError(f"Invalid mobile number: {raw!r} (use E.164, e.g. +9198XXXXXXXX)")
    return "+" + digits


def _validate_due_date(value: str) -> str:
    v = (value or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        raise ReminderValidationError("due_date_iso must be in YYYY-MM-DD format")
    try:
        return date.fromisoformat(v).isoformat()
    except ValueError as exc:
        raise ReminderValidationError(f"due_date_iso is not a valid calendar date: {v}") from exc


def _normalize_case_status(raw: str | None) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().upper()
    if val in ("CLOSED", "CLOSE", "DISPOSED"):
        return "CLOSED"
    if val in ("OPEN", "PENDING"):
        return "OPEN"
    return None


# --------------------------------------------------------------------------- #
# CRUD
# --------------------------------------------------------------------------- #


def create_reminder(
    *,
    case_title: str,
    deadline_type: str,
    title: str,
    due_date_iso: str,
    file_hash: str | None = None,
    case_status: str | None = None,
    remind_days_before: int = 1,
    recipient_email: str | None = None,
    recipient_mobile: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    if _normalize_case_status(case_status) == "CLOSED":
        raise ReminderValidationError(
            "Cannot create an active future hearing or deadline reminder for a CLOSED case."
        )

    case_title = (case_title or "").strip()
    title = (title or "").strip()
    if not case_title or not title:
        raise ReminderValidationError("case_title and title are required")
    dtype = (deadline_type or "").strip().upper()
    if dtype not in VALID_DEADLINE_TYPES:
        raise ReminderValidationError(f"deadline_type must be one of {sorted(VALID_DEADLINE_TYPES)}")
    due = _validate_due_date(due_date_iso)
    try:
        days_before = int(remind_days_before)
    except (TypeError, ValueError) as exc:
        raise ReminderValidationError("remind_days_before must be an integer") from exc
    if not 0 <= days_before <= 365:
        raise ReminderValidationError("remind_days_before must be between 0 and 365")
    email = (recipient_email or "").strip() or None
    if email and not _EMAIL_RE.match(email):
        raise ReminderValidationError(f"Invalid recipient_email: {email}")
    mobile = normalize_mobile(recipient_mobile)
    if not email and not mobile:
        raise ReminderValidationError("At least one of recipient_email or recipient_mobile is required")

    reminder_id = str(uuid.uuid4())
    init_db()
    with _DB_LOCK, _connect() as conn:
        conn.execute(
            """
            INSERT INTO reminders (id, file_hash, case_title, deadline_type, title, due_date_iso,
                remind_days_before, recipient_email, recipient_mobile, notes, status, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SCHEDULED', ?)
            """,
            (
                reminder_id,
                (file_hash or "").strip() or None,
                case_title,
                dtype,
                title,
                due,
                days_before,
                email,
                mobile,
                (notes or "").strip() or None,
                _now_utc(),
            ),
        )
    return get_reminder(reminder_id)


def get_reminder(reminder_id: str) -> dict[str, Any]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
    if row is None:
        raise ReminderNotFoundError(f"Reminder not found: {reminder_id}")
    return dict(row)


def list_reminders(file_hash: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if file_hash:
        clauses.append("file_hash = ?")
        params.append(file_hash)
    if status:
        st = status.strip().upper()
        if st not in VALID_STATUSES:
            raise ReminderValidationError(f"status must be one of {sorted(VALID_STATUSES)}")
        clauses.append("status = ?")
        params.append(st)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM reminders {where} ORDER BY due_date_iso ASC, created_at_utc ASC", params
        ).fetchall()
    return [dict(r) for r in rows]


def list_active_future_hearings(file_hash: str) -> list[dict[str, Any]]:
    """Return active SCHEDULED reminders for `file_hash` with due_date_iso >= today (IST)."""
    fh = (file_hash or "").strip()
    if not fh:
        return []
    today_iso = _today_ist().isoformat()
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM reminders
            WHERE file_hash = ? AND status = 'SCHEDULED' AND due_date_iso >= ?
            ORDER BY due_date_iso ASC, created_at_utc ASC
            """,
            (fh, today_iso),
        ).fetchall()
    return [dict(r) for r in rows]


def cancel_reminder(reminder_id: str) -> dict[str, Any]:
    get_reminder(reminder_id)
    with _DB_LOCK, _connect() as conn:
        conn.execute("UPDATE reminders SET status = 'CANCELLED' WHERE id = ?", (reminder_id,))
    return get_reminder(reminder_id)


def cancel_reminders_for_file(file_hash: str) -> int:
    """Cancel all active SCHEDULED reminders tied to a file_hash (e.g. when case is CLOSED)."""
    fh = (file_hash or "").strip()
    if not fh:
        return 0
    init_db()
    with _DB_LOCK, _connect() as conn:
        cur = conn.execute(
            "UPDATE reminders SET status = 'CANCELLED' WHERE file_hash = ? AND status = 'SCHEDULED'",
            (fh,),
        )
        return int(cur.rowcount or 0)


# --------------------------------------------------------------------------- #
# App reminder plan sync (Android app -> backend)
# --------------------------------------------------------------------------- #


def sync_app_plan(
    *,
    device_id: str,
    email: str | None,
    mobile: str | None,
    reminders: list[dict[str, Any]],
    hide_details: bool = False,
) -> dict[str, int]:
    """
    Replace one phone's scheduled email/SMS reminders with a new plan from the app.

    - Every phone has its own namespace: file_hash = "app:<device_id>".
    - Old SCHEDULED rows for that phone are cancelled, then the new plan is inserted.
    - A reminder that was already SENT is not created again, so re-syncing never double-sends.
    - An empty plan (no email, no phone, or no reminders) just cancels everything.
    - Hearing times are treated as IST. The sweep works by date, so the time of day is not exact.
    """
    device = re.sub(r"[^\w\-]", "", (device_id or "").strip())[:64]
    if not device:
        raise ReminderValidationError("deviceId is required")
    namespace = f"app:{device}"

    email = (email or "").strip() or None
    if email and not _EMAIL_RE.match(email):
        raise ReminderValidationError(f"Invalid email: {email}")
    mobile = normalize_mobile(mobile)  # raises ReminderValidationError if invalid

    init_db()
    with _connect() as conn:
        sent_rows = conn.execute(
            """
            SELECT case_title, title, due_date_iso, remind_days_before FROM reminders
            WHERE file_hash = ? AND status IN ('SENT', 'PARTIAL_FAILED')
            """,
            (namespace,),
        ).fetchall()
    already_sent = {
        (r["case_title"], r["title"], r["due_date_iso"], int(r["remind_days_before"]))
        for r in sent_rows
    }

    cancelled = cancel_reminders_for_file(namespace)
    created = 0
    skipped = 0

    if email or mobile:
        now_ist = datetime.now(IST).replace(tzinfo=None)
        for item in reminders:
            try:
                hearing_at = datetime.fromisoformat(str(item["hearingAt"]))
                remind_on = datetime.fromisoformat(str(item["remindAt"])).date()
            except (KeyError, ValueError):
                logger.warning("Skipping reminder with bad dates: %r", item)
                continue
            if hearing_at <= now_ist:
                continue

            # remindAt in the past -> days_before is larger than the time left,
            # so the next sweep sends it straight away (once).
            days_before = max(0, min(365, (hearing_at.date() - remind_on).days))
            time_text = hearing_at.strftime("%H:%M")
            if hide_details:
                case_title = f"Case {str(item.get('caseId') or '').strip()}".strip()
                title = "Upcoming hearing"
                notes = "Open the Lexora app to see the details."
            else:
                case_title = str(item.get("caseTitle") or "").strip() or "Case"
                court = str(item.get("court") or "").strip()
                title = f"Hearing at {time_text}" + (f", {court}" if court else "")
                case_type = str(item.get("caseType") or "").strip()
                notes = f"Case type: {case_type}" if case_type else None

            due_iso = hearing_at.date().isoformat()
            if (case_title, title, due_iso, days_before) in already_sent:
                skipped += 1
                continue

            create_reminder(
                case_title=case_title,
                deadline_type="HEARING_DATE",
                title=title,
                due_date_iso=due_iso,
                file_hash=namespace,
                case_status="OPEN",
                remind_days_before=days_before,
                recipient_email=email,
                recipient_mobile=mobile,
                notes=notes,
            )
            created += 1

    logger.info(
        "Plan sync for %s: %d created, %d already sent, %d old cancelled",
        namespace, created, skipped, cancelled,
    )
    return {"scheduled": created, "already_sent": skipped, "cancelled_previous": cancelled}


def _update_outcome(reminder_id: str, status: str, last_error: str | None, sent_at: str | None) -> None:
    with _DB_LOCK, _connect() as conn:
        if sent_at is not None:
            conn.execute(
                "UPDATE reminders SET status = ?, last_error = ?, sent_at_utc = ? WHERE id = ?",
                (status, last_error, sent_at, reminder_id),
            )
        else:
            conn.execute(
                "UPDATE reminders SET status = ?, last_error = ? WHERE id = ?",
                (status, last_error, reminder_id),
            )


# --------------------------------------------------------------------------- #
# Message composition
# --------------------------------------------------------------------------- #


def _days_phrase(due: date) -> str:
    n = (due - _today_ist()).days
    if n > 1:
        return f"due in {n} days"
    if n == 1:
        return "due tomorrow"
    if n == 0:
        return "due today"
    return f"overdue by {-n} day(s)"


def _compose(rec: dict[str, Any], kind: str) -> dict[str, str]:
    due = date.fromisoformat(rec["due_date_iso"])
    due_text = due.strftime("%d-%b-%Y")
    label = _TYPE_LABELS.get(rec["deadline_type"], "Deadline")
    phrase = _days_phrase(due)
    confirm = kind == "confirmation"
    heading = "Reminder scheduled" if confirm else "Upcoming legal deadline"

    subject = f"[Lexora] {heading}: {rec['title']} ({due_text})"
    lines = [
        f"{heading}",
        "",
        f"Case: {rec['case_title']}",
        f"Type: {label}",
        f"Deadline: {rec['title']}",
        f"Due date: {due_text} ({phrase})",
    ]
    if confirm:
        lines.append(f"You will be reminded {rec['remind_days_before']} day(s) before the due date.")
    if rec.get("notes"):
        lines.append(f"Notes: {rec['notes']}")
    lines += [
        "",
        "AI-assisted decision-support reminder from Lexora. Verify all dates against the original court record.",
    ]
    text = "\n".join(lines)

    rows = [
        ("Case", rec["case_title"]),
        ("Type", label),
        ("Deadline", rec["title"]),
        ("Due date", f"{due_text} ({phrase})"),
    ]
    if confirm:
        rows.append(("Reminder", f"{rec['remind_days_before']} day(s) before the due date"))
    if rec.get("notes"):
        rows.append(("Notes", rec["notes"]))
    body_rows = "".join(
        f"<tr><td style='padding:6px 12px;color:#555'><b>{html.escape(k)}</b></td>"
        f"<td style='padding:6px 12px'>{html.escape(str(v))}</td></tr>"
        for k, v in rows
    )
    html_body = (
        "<html><body style='font-family:Arial,sans-serif;color:#222'>"
        f"<h2 style='color:#1a3c6e'>{html.escape(heading)}</h2>"
        f"<table style='border-collapse:collapse;border:1px solid #ddd'>{body_rows}</table>"
        "<p style='font-size:12px;color:#777'>AI-assisted decision-support reminder from Lexora. "
        "Verify all dates against the original court record.</p></body></html>"
    )

    prefix = "Lexora: reminder set" if confirm else "Lexora reminder"
    sms = f"{prefix} - {rec['case_title'][:40]} | {label}: {rec['title'][:50]} | {due_text} ({phrase})"
    return {"subject": subject, "text": text, "html": html_body, "sms": sms[:320]}


# --------------------------------------------------------------------------- #
# Dispatchers
# --------------------------------------------------------------------------- #


def _brevo_configured() -> bool:
    """HTTPS email API (works on hosts that block SMTP ports, e.g. Render free tier)."""
    return bool(os.getenv("BREVO_API_KEY") and (os.getenv("EMAIL_FROM") or os.getenv("SMTP_FROM")))


def _email_configured() -> bool:
    return _brevo_configured() or bool(
        os.getenv("SMTP_HOST") and (os.getenv("SMTP_FROM") or os.getenv("SMTP_USER"))
    )


def _sms_mode() -> str | None:
    if os.getenv("TWILIO_ACCOUNT_SID") and os.getenv("TWILIO_AUTH_TOKEN") and os.getenv("TWILIO_FROM_NUMBER"):
        return "twilio"
    if os.getenv("SMS_WEBHOOK_URL"):
        return "webhook"
    return None


def _send_email_brevo(to: str, msg_parts: dict[str, str]) -> None:
    from email.utils import parseaddr

    name, address = parseaddr(os.getenv("EMAIL_FROM") or os.getenv("SMTP_FROM") or "")
    payload = {
        "sender": {"email": address, "name": name or "Lexora"},
        "to": [{"email": to}],
        "subject": msg_parts["subject"],
        "htmlContent": msg_parts["html"],
        "textContent": msg_parts["text"],
    }
    _http_post(
        "https://api.brevo.com/v3/smtp/email",
        json.dumps(payload).encode("utf-8"),
        {
            "api-key": os.environ["BREVO_API_KEY"].strip(),
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Lexora/2.0",
        },
    )


def _send_email(to: str, msg_parts: dict[str, str]) -> None:
    if _brevo_configured():
        _send_email_brevo(to, msg_parts)
        return
    host = os.environ["SMTP_HOST"]
    port = int(os.getenv("SMTP_PORT") or "587")
    user = os.getenv("SMTP_USER") or ""
    password = os.getenv("SMTP_PASSWORD") or ""
    sender = os.getenv("SMTP_FROM") or user

    msg = EmailMessage()
    msg["Subject"] = msg_parts["subject"]
    msg["From"] = sender
    msg["To"] = to
    msg.set_content(msg_parts["text"])
    msg.add_alternative(msg_parts["html"], subtype="html")

    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=20, context=ctx) as server:
            if user:
                server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.ehlo()
            if _env_bool("SMTP_STARTTLS", True):
                server.starttls(context=ctx)
                server.ehlo()
            if user:
                server.login(user, password)
            server.send_message(msg)


def _http_post(url: str, data: bytes, headers: dict[str, str]) -> None:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"HTTP {resp.status}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def _send_sms(to: str, body: str) -> None:
    mode = _sms_mode()
    if mode == "twilio":
        sid = os.environ["TWILIO_ACCOUNT_SID"]
        token = os.environ["TWILIO_AUTH_TOKEN"]
        from_number = os.environ["TWILIO_FROM_NUMBER"].strip()
        to_number = f"whatsapp:{to}" if from_number.startswith("whatsapp:") else to
        data = urllib.parse.urlencode({"To": to_number, "From": from_number, "Body": body}).encode()
        auth = base64.b64encode(f"{sid}:{token}".encode()).decode()
        _http_post(
            f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
            data,
            {"Authorization": f"Basic {auth}", "Content-Type": "application/x-www-form-urlencoded"},
        )
    elif mode == "webhook":
        headers = {"Content-Type": "application/json"}
        token = os.getenv("SMS_WEBHOOK_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        _http_post(
            os.environ["SMS_WEBHOOK_URL"],
            json.dumps({"to": to, "message": body}).encode("utf-8"),
            headers,
        )
    else:
        raise RuntimeError("No SMS gateway configured")


def _dispatch(rec: dict[str, Any], kind: str) -> tuple[list[str], list[str]]:
    """Return (delivered_channels, errors). Dry-run counts as delivered."""
    parts = _compose(rec, kind)
    force_dry = _env_bool("REMINDER_DRY_RUN", False)
    delivered: list[str] = []
    errors: list[str] = []

    if rec.get("recipient_email"):
        try:
            if force_dry or not _email_configured():
                logger.info(
                    "[DRY-RUN NOTIFICATION] EMAIL to=%s subject=%r\n%s",
                    rec["recipient_email"],
                    parts["subject"],
                    parts["text"],
                )
            else:
                _send_email(rec["recipient_email"], parts)
            delivered.append("email")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"email: {exc}")

    if rec.get("recipient_mobile"):
        try:
            if force_dry or _sms_mode() is None:
                logger.info(
                    "[DRY-RUN NOTIFICATION] SMS to=%s\n%s", rec["recipient_mobile"], parts["sms"]
                )
            else:
                _send_sms(rec["recipient_mobile"], parts["sms"])
            delivered.append("sms")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"sms: {exc}")
    return delivered, errors


def _deliver_and_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Send the due reminder and persist the outcome.

    - all channels ok            -> SENT
    - some ok, some failed       -> PARTIAL_FAILED
    - all failed, still before due date -> stays SCHEDULED (retried by next sweep)
    - all failed, due date passed -> PARTIAL_FAILED (final)
    """
    delivered, errors = _dispatch(rec, "reminder")
    err_text = "; ".join(errors)[:500] or None
    if not errors:
        _update_outcome(rec["id"], "SENT", None, _now_utc())
    elif delivered:
        _update_outcome(rec["id"], "PARTIAL_FAILED", err_text, _now_utc())
    elif date.fromisoformat(rec["due_date_iso"]) < _today_ist():
        _update_outcome(rec["id"], "PARTIAL_FAILED", err_text, None)
    else:
        _update_outcome(rec["id"], "SCHEDULED", err_text, None)
    return get_reminder(rec["id"])


# --------------------------------------------------------------------------- #
# Public operations
# --------------------------------------------------------------------------- #


def process_due_reminders() -> int:
    """Sweep SCHEDULED reminders whose (due_date - remind_days_before) has arrived (IST). Returns count processed."""
    init_db()
    processed = 0
    with _SWEEP_LOCK:
        today = _today_ist()
        for rec in list_reminders(status="SCHEDULED"):
            try:
                trigger = date.fromisoformat(rec["due_date_iso"]) - timedelta(days=int(rec["remind_days_before"]))
            except ValueError:
                logger.error("Reminder %s has an invalid due date; skipping", rec["id"])
                continue
            if today >= trigger:
                try:
                    _deliver_and_record(rec)
                    processed += 1
                except Exception:  # noqa: BLE001
                    logger.exception("Failed processing reminder %s", rec["id"])
    if processed:
        logger.info("Processed %d due reminder(s)", processed)
    return processed


def send_reminder_now(reminder_id: str) -> dict[str, Any]:
    """Immediate delivery of one reminder (live demo / test-send). Returns the updated reminder."""
    rec = get_reminder(reminder_id)
    if rec["status"] == "CANCELLED":
        raise ReminderValidationError("Reminder is cancelled and cannot be sent")
    return _deliver_and_record(rec)


def send_instant_confirmation(reminder_id: str) -> bool:
    """Send a 'reminder scheduled' confirmation. Never raises (safe for BackgroundTasks); status is unchanged."""
    try:
        rec = get_reminder(reminder_id)
        if rec["status"] == "CANCELLED":
            return False
        delivered, errors = _dispatch(rec, "confirmation")
        if errors:
            with _DB_LOCK, _connect() as conn:
                conn.execute(
                    "UPDATE reminders SET last_error = ? WHERE id = ?",
                    (("confirmation failed - " + "; ".join(errors))[:500], reminder_id),
                )
        return bool(delivered) and not errors
    except Exception:  # noqa: BLE001
        logger.exception("Confirmation failed for reminder %s", reminder_id)
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()
    print(f"Processed {process_due_reminders()} due reminder(s).")
