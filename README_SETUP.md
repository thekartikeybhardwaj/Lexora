# Lexora ("Judicial Backlog Brain") — Refactored Backend Setup & Verification

## 1. Compatibility Audit Summary

1. **Critical `process_pdf_ocr()` Signature Mismatch (`TypeError`):** `ocr_pipeline.py` defines `process_pdf_ocr(filename: str, pdf_bytes: bytes, ...)`, whereas `equiv_codes/main.py`, `equiv_codes/legal_analyzer.py`, root `legal_analyzer.py`, and `vector_search.py` CLI all called `process_pdf_ocr(str(path))` with only one argument. Fixed across all modules; `main.py` now passes `pdf_bytes` directly in RAM without temp files.
2. **Frontend JSON Schema Alignment:** Replaced the legacy `LegalAnalysisReport` schema with the exact frontend contract: `case_name`, `case_status` (`"OPEN"` / `"CLOSED"` / `null`), `case_type` (`"Criminal"` / `"Cyber"` / `"Constitutional"` / `"Civil & Property"` / `null`), `past_hearings`, `future_hearings`, `case_summary` (`<= 300` chars enforced without breaking citation tags or words), `legal_issues` (target 5–10, never padded), `relevant_precedents` (`PREC-*` only), `arguments_in_favour`, `counter_arguments`, `suggested_next_steps`, `landmark_statements`, `case_outcome`, and offline `citation_lookup`.
3. **Open vs. Closed Mutual Exclusion:** Enforced deterministically in `legal_analyzer.py`, `main.py`, and `reminder_service.py`:
   - `OPEN` cases: `suggested_next_steps` and `future_hearings` populated (merged with active tracked reminders); `landmark_statements = []`, `case_outcome = null`.
   - `CLOSED` cases: `future_hearings = []`, `suggested_next_steps = []`, `extracted_deadlines = []`, active reminders cancelled/blocked; `landmark_statements` and `case_outcome` (win/lose disposition) populated.
4. **Citation Verifier Prefix Coverage:** Expanded `_CORPUS_LIKE` in `_CitationVerifier` to accept all 18 prefixes: `CONST`, `BNSS`, `BNS`, `BSA`, `LIMITATION`, `IT`, `DPDP`, `CGST`, `TPA`, `SRA`, `ICA`, `IPC`, `CRPC`, `CrPC`, `IEA`, `CPC`, `XWALK`, `PREC`.
5. **FastAPI Routing, Error Mapping & Env Fallbacks:** Exposed both `GET /citation/{citation_id}` and `GET /api/citations/{citation_id}`, added `CORSMiddleware`, mapped `OcrProcessingError` (422) and `CaseIntakeError` (502), and hardened `GEMINI_MODEL` empty-string fallback in `case_intake.py`.
6. **Clean Root Layout:** Moved refactored `legal_analyzer.py`, `main.py`, and `reminder_service.py` to root and removed temporary/cache artifacts (`Indian_Contract_Act_1872.pdf~`, `__pycache__/`, `.vscode/`, `ocr_images/`).

## 2. Windows PowerShell A-to-Z Verification (`D:\Lexora`)

```powershell
cd D:\Lexora
.\.venv\Scripts\Activate.ps1

# 1. Verify all root imports & env defaults
python -c "import ocr_pipeline, case_intake, vector_search, legal_analyzer, reminder_service, main; print('ALL IMPORTS OK')"

# 2. Run mock_bail.pdf end-to-end through the CLI pipeline
python legal_analyzer.py mock_bail.pdf

# 3. Start the FastAPI server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

In a second PowerShell terminal (with server running):

```powershell
# 4. Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -Method Get

# 5. Upload mock_bail.pdf to /api/analyze
curl.exe -X POST "http://127.0.0.1:8000/api/analyze" -F "file=@D:\Lexora\mock_bail.pdf"

# 6. Test click-to-read citation endpoint
Invoke-RestMethod -Uri "http://127.0.0.1:8000/citation/BNSS-483" -Method Get
```
