"""
ocr_pipeline.py - Judicial Backlog Brain (Indian Legal AI backend)

Memory-safe OCR for scanned court filings on a 4 GB RAM machine.

Workflow:
    1. PDF bytes -> one grayscale JPEG per page (pdf2image, one page at a time,
       written straight to disk with paths_only=True).
    2. Each JPEG -> English Tesseract OCR, one page at a time, with the image
       closed and gc.collect() called after every page.
    3. Legal-text cleanup and line-level citation stamping:
       [Filing P{page}:L{line}] {text}

CLI test:
    python ocr_pipeline.py sample.pdf --save
    python ocr_pipeline.py sample.pdf --save --max-pages 3 --output-dir my_images
"""

import gc
import hashlib
import logging
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pytesseract
from pdf2image import convert_from_bytes, pdfinfo_from_bytes
from pdf2image.exceptions import (
    PDFInfoNotInstalledError,
    PDFPageCountError,
    PDFPopplerTimeoutError,
    PDFSyntaxError,
)
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
RENDER_DPI = 150
OCR_TIMEOUT_SECONDS = 15
OCR_CONFIG = "--oem 3 --psm 6"
MIN_ALNUM_PER_LINE = 2


class OcrProcessingError(Exception):
    """Raised when the PDF cannot be validated, rasterised, or OCR'd at all."""


class OcrExtractionResult(BaseModel):
    filename: str
    file_hash: str = Field(description="SHA-256 hex digest of the PDF bytes")
    total_pages: int
    pages_processed: int
    truncated: bool
    saved_image_paths: list[str] = Field(default_factory=list)
    total_lines: int
    warnings: list[str] = Field(default_factory=list)
    tagged_text: str
    citation_map: dict[str, str] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _check_binaries() -> None:
    """Ensure poppler and tesseract executables are installed and on PATH."""
    missing_poppler = [b for b in ("pdfinfo", "pdftoppm") if shutil.which(b) is None]
    if missing_poppler:
        raise OcrProcessingError(
            "Poppler utilities not found on PATH (" + ", ".join(missing_poppler) + "). "
            "Install with: sudo apt install poppler-utils"
        )
    if shutil.which("tesseract") is None:
        raise OcrProcessingError(
            "Tesseract binary not found on PATH. "
            "Install with: sudo apt install tesseract-ocr tesseract-ocr-eng"
        )
    try:
        languages = pytesseract.get_languages(config="")
    except Exception as exc:  # pragma: no cover - environment dependent
        raise OcrProcessingError(f"Tesseract is installed but not usable: {exc}") from exc
    if "eng" not in languages:
        raise OcrProcessingError(
            "Tesseract English language data missing. "
            "Install with: sudo apt install tesseract-ocr-eng"
        )


def _validate_input(filename: str, pdf_bytes: bytes, max_pages: int) -> None:
    if not isinstance(filename, str) or not filename.strip():
        raise OcrProcessingError("A non-empty filename is required.")
    if not isinstance(pdf_bytes, (bytes, bytearray)):
        raise OcrProcessingError("pdf_bytes must be raw bytes.")
    if len(pdf_bytes) == 0:
        raise OcrProcessingError("Uploaded file is empty.")
    if not bytes(pdf_bytes[:5]) == PDF_MAGIC:
        raise OcrProcessingError(
            "File is not a valid PDF (missing '%PDF-' header)."
        )
    if not isinstance(max_pages, int) or max_pages < 1:
        raise OcrProcessingError("max_pages must be an integer >= 1.")


# --------------------------------------------------------------------------- #
# Text cleanup
# --------------------------------------------------------------------------- #
_HYPHEN_BREAK_RE = re.compile(r"(?<=[A-Za-z])-[ \t]*\r?\n[ \t]*(?=[a-z])")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\u00a0\f\v]+")


def _clean_page_text(raw_text: str) -> list[str]:
    """
    Clean OCR output for one page and return the surviving lines.

    - Joins words split by a hyphen at a line break (word-\\nnext -> wordnext).
    - Collapses runs of spaces/tabs without touching punctuation, so references
      like 'Sec. 483 BNSS' or 'FIR No. 312/2026' stay intact.
    - Drops scanner-noise lines with fewer than 2 alphanumeric characters.
    """
    if not raw_text:
        return []

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub("", text)

    cleaned: list[str] = []
    for line in text.split("\n"):
        line = _HORIZONTAL_WS_RE.sub(" ", line).strip()
        if not line:
            continue
        if sum(1 for ch in line if ch.isalnum()) < MIN_ALNUM_PER_LINE:
            continue
        cleaned.append(line)
    return cleaned


# --------------------------------------------------------------------------- #
# Pipeline steps
# --------------------------------------------------------------------------- #
def _render_pages(
    pdf_bytes: bytes,
    pages_to_process: int,
    work_dir: Path,
    warnings: list[str],
) -> list[tuple[int, str]]:
    """Step 1: render pages strictly one at a time, straight to disk."""
    rendered: list[tuple[int, str]] = []
    for page_num in range(1, pages_to_process + 1):
        try:
            page_paths = convert_from_bytes(
                pdf_bytes,
                dpi=RENDER_DPI,
                grayscale=True,
                fmt="jpeg",
                thread_count=1,
                first_page=page_num,
                last_page=page_num,
                output_folder=str(work_dir),
                output_file=f"page_{page_num}",
                paths_only=True,
            )
        except PDFInfoNotInstalledError as exc:
            raise OcrProcessingError(
                "Poppler utilities not found. Install with: sudo apt install poppler-utils"
            ) from exc
        except (PDFPopplerTimeoutError, PDFPageCountError, PDFSyntaxError) as exc:
            msg = f"Page {page_num}: could not be rendered to an image ({exc})."
            logger.warning(msg)
            warnings.append(msg)
            continue
        except Exception as exc:
            msg = f"Page {page_num}: unexpected rendering failure ({exc})."
            logger.warning(msg)
            warnings.append(msg)
            continue
        finally:
            gc.collect()

        if not page_paths:
            msg = f"Page {page_num}: renderer produced no image."
            logger.warning(msg)
            warnings.append(msg)
            continue

        rendered.append((page_num, str(page_paths[0])))
    return rendered


def _ocr_single_image(img_path: str) -> str:
    """Step 2 helper: OCR one image file; always closes the image handles."""
    img = Image.open(img_path)
    try:
        enhanced = ImageOps.autocontrast(img)
        try:
            return pytesseract.image_to_string(
                enhanced,
                lang="eng",
                config=OCR_CONFIG,
                timeout=OCR_TIMEOUT_SECONDS,
            )
        finally:
            enhanced.close()
    finally:
        img.close()


def _ocr_pages(
    rendered: list[tuple[int, str]],
    warnings: list[str],
) -> tuple[list[str], dict[str, str]]:
    """Step 2: OCR each saved image one at a time and build citation output."""
    tagged_lines: list[str] = []
    citation_map: dict[str, str] = {}

    for page_num, img_path in rendered:
        raw_text = ""
        try:
            raw_text = _ocr_single_image(img_path)
        except pytesseract.TesseractNotFoundError as exc:
            raise OcrProcessingError(
                "Tesseract binary not found. Install with: sudo apt install tesseract-ocr"
            ) from exc
        except RuntimeError as exc:
            # pytesseract raises RuntimeError('Tesseract process timeout') on timeout.
            msg = f"Page {page_num}: OCR timed out or failed ({exc})."
            logger.warning(msg)
            warnings.append(msg)
        except Exception as exc:
            msg = f"Page {page_num}: OCR failed ({exc})."
            logger.warning(msg)
            warnings.append(msg)
        finally:
            gc.collect()

        lines = _clean_page_text(raw_text)
        del raw_text

        if not lines:
            msg = f"Page {page_num}: no readable text extracted."
            logger.warning(msg)
            warnings.append(msg)
            continue

        for line_num, line_text in enumerate(lines, start=1):
            key = f"Filing P{page_num}:L{line_num}"
            tagged_lines.append(f"[{key}] {line_text}")
            citation_map[key] = line_text

        del lines
        gc.collect()

    return tagged_lines, citation_map


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #
def process_pdf_ocr(
    filename: str,
    pdf_bytes: bytes,
    max_pages: int = 5,
    save_images: bool = False,
    output_dir: str = "ocr_images",
) -> OcrExtractionResult:
    """
    Convert an uploaded PDF to line-indexed English OCR text.

    Raises OcrProcessingError for invalid input, missing system binaries,
    unreadable PDFs, or when no text could be extracted from any page.
    Single-page failures are recorded in `warnings` and do not abort the job.
    """
    _validate_input(filename, pdf_bytes, max_pages)
    _check_binaries()

    pdf_bytes = bytes(pdf_bytes)
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    warnings: list[str] = []

    try:
        info = pdfinfo_from_bytes(pdf_bytes)
        total_pages = int(info["Pages"])
    except PDFInfoNotInstalledError as exc:
        raise OcrProcessingError(
            "Poppler utilities not found. Install with: sudo apt install poppler-utils"
        ) from exc
    except (PDFPageCountError, PDFSyntaxError, KeyError, ValueError) as exc:
        raise OcrProcessingError(f"Could not read PDF page count: {exc}") from exc
    except Exception as exc:
        raise OcrProcessingError(f"Could not inspect PDF: {exc}") from exc

    if total_pages < 1:
        raise OcrProcessingError("PDF contains no pages.")

    pages_to_process = min(total_pages, max_pages)
    truncated = total_pages > max_pages
    if truncated:
        msg = (
            f"PDF has {total_pages} pages; only the first {pages_to_process} "
            f"were processed (max_pages={max_pages})."
        )
        logger.warning(msg)
        warnings.append(msg)

    # Choose working folder.
    if save_images:
        work_dir = Path(output_dir) / file_hash[:12]
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OcrProcessingError(
                f"Cannot create output directory '{work_dir}': {exc}"
            ) from exc
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="ocr_"))

    try:
        rendered = _render_pages(pdf_bytes, pages_to_process, work_dir, warnings)
        if not rendered:
            raise OcrProcessingError(
                "No pages could be converted to images. " + " ".join(warnings)
            )

        tagged_lines, citation_map = _ocr_pages(rendered, warnings)
        if not tagged_lines:
            raise OcrProcessingError(
                "OCR produced no readable text from any page. " + " ".join(warnings)
            )

        saved_image_paths = [path for _, path in rendered] if save_images else []

        return OcrExtractionResult(
            filename=filename,
            file_hash=file_hash,
            total_pages=total_pages,
            pages_processed=len(rendered),
            truncated=truncated,
            saved_image_paths=saved_image_paths,
            total_lines=len(tagged_lines),
            warnings=warnings,
            tagged_text="\n".join(tagged_lines),
            citation_map=citation_map,
        )
    finally:
        if not save_images:
            shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()


# --------------------------------------------------------------------------- #
# CLI:  python ocr_pipeline.py sample.pdf --save [--max-pages N] [--output-dir DIR]
# --------------------------------------------------------------------------- #
def _print_usage() -> None:
    print(
        "Usage: python ocr_pipeline.py <file.pdf> [--save] "
        "[--max-pages N] [--output-dir DIR]"
    )


def _main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    pdf_arg: str | None = None
    save = False
    max_pages = 5
    output_dir = "ocr_images"

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            _print_usage()
            return 0
        if arg == "--save":
            save = True
        elif arg == "--max-pages":
            i += 1
            if i >= len(argv) or not argv[i].isdigit() or int(argv[i]) < 1:
                print("Error: --max-pages needs a positive integer.")
                return 2
            max_pages = int(argv[i])
        elif arg == "--output-dir":
            i += 1
            if i >= len(argv):
                print("Error: --output-dir needs a directory path.")
                return 2
            output_dir = argv[i]
        elif arg.startswith("--"):
            print(f"Error: unknown option '{arg}'.")
            _print_usage()
            return 2
        elif pdf_arg is None:
            pdf_arg = arg
        else:
            print("Error: only one PDF path may be given.")
            _print_usage()
            return 2
        i += 1

    if pdf_arg is None:
        _print_usage()
        return 2

    pdf_path = Path(pdf_arg)
    if not pdf_path.is_file():
        print(f"Error: file not found: {pdf_path}")
        return 1

    try:
        result = process_pdf_ocr(
            filename=pdf_path.name,
            pdf_bytes=pdf_path.read_bytes(),
            max_pages=max_pages,
            save_images=save,
            output_dir=output_dir,
        )
    except OcrProcessingError as exc:
        print(f"OCR failed: {exc}")
        return 1

    print("=" * 70)
    print(f"File           : {result.filename}")
    print(f"SHA-256        : {result.file_hash}")
    print(f"Pages          : {result.pages_processed}/{result.total_pages}"
          f" (truncated={result.truncated})")
    print(f"Total lines    : {result.total_lines}")
    if result.saved_image_paths:
        print("Saved images   :")
        for path in result.saved_image_paths:
            print(f"  - {path}")
    if result.warnings:
        print("Warnings       :")
        for warning in result.warnings:
            print(f"  ! {warning}")
    print("=" * 70)
    print(result.tagged_text)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
