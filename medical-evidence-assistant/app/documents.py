"""
Document extraction — turning files on disk into text we can chunk and index.

Supported formats: PDF (via PyMuPDF), Markdown, and plain text.

Each document can have an optional JSON sidecar file that supplies provenance
metadata (title, organization, issued date, etc.).  The sidecar must have the
same filename as the document with ".meta.json" appended, e.g.:

    leader-trial-2016.md
    leader-trial-2016.md.meta.json

Author: Ravikumar Buragapu
"""

import hashlib
import io
import json
import re
from dataclasses import replace
from pathlib import Path

from app.models import PageText, SourceMetadata

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf"}


def _clean_text(text: str) -> str:
    """Remove null bytes, collapse trailing whitespace, and trim blank lines."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sha256(path: Path) -> str:
    """Stream-compute the SHA-256 digest of a file without loading it all into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_metadata(path: Path) -> SourceMetadata:
    """Build a SourceMetadata object from the file path and its sidecar (if present).

    If no sidecar exists the title is derived from the filename and all other
    optional fields are left at their defaults.
    """
    sidecar = Path(str(path) + ".meta.json")
    details: dict[str, str] = {}

    if sidecar.exists():
        try:
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read metadata sidecar {sidecar}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Metadata sidecar must be a JSON object: {sidecar}")
        details = {str(k): str(v) for k, v in raw.items()}

    digest = _sha256(path)
    # Build a safe default source_id from the filename stem
    default_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", path.stem).strip("-")
    source_id = details.get("source_id", f"{default_id}-{digest[:12]}")

    if not re.fullmatch(r"[a-zA-Z0-9._-]+", source_id):
        raise ValueError(
            f"source_id may only contain letters, digits, '.', '_', and '-': {source_id!r}"
        )

    title = details.get(
        "title",
        path.stem.replace("-", " ").replace("_", " ").title(),
    )

    # Pull through any recognised optional fields from the sidecar
    optional_fields = {
        "organization", "source_url", "issued_date",
        "condition", "specialty", "study_type",
        "language", "document_type", "status",
        "validity_end", "license_note",
    }

    return SourceMetadata(
        source_id=source_id,
        filename=path.name,
        title=title,
        **{k: details[k] for k in optional_fields if k in details},
        file_sha256=digest,
        extraction_method=(
            "PyMuPDF text extraction" if path.suffix.lower() == ".pdf"
            else "UTF-8 text read"
        ),
    )


def extract_document(path: Path, ocr: bool = False) -> tuple[SourceMetadata, list[PageText]]:
    """Extract text from a supported document file.

    Returns the source metadata and a list of PageText objects — one per page
    for PDFs, or a single entry for plain text and Markdown files (which don't
    have a page concept).

    Set ocr=True to run Tesseract on PDF pages that contain no selectable text
    (scanned pages).  Requires the OCR optional dependencies and a system
    Tesseract install.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    metadata = _load_metadata(path)

    # --- Plain text / Markdown ---
    if path.suffix.lower() in {".md", ".markdown", ".txt"}:
        text = _clean_text(path.read_text(encoding="utf-8"))
        warnings = []
        if not text:
            warnings.append("File contains no extractable text.")
        return metadata, [PageText(None, text, tuple(warnings))]

    # --- PDF ---
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PDF extraction requires PyMuPDF.  Run: pip install pymupdf"
        ) from exc

    pages: list[PageText] = []
    ocr_was_used = False

    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = _clean_text(page.get_text("text"))

            if len(text) < 20 and ocr:
                # Probably a scanned page — try OCR
                ocr_was_used = True
                try:
                    import pytesseract
                    from PIL import Image
                except ImportError as exc:
                    raise RuntimeError(
                        "OCR requires pytesseract and Pillow.  "
                        "Install with: pip install pytesseract Pillow"
                    ) from exc
                img_bytes = page.get_pixmap(dpi=200).tobytes("png")
                text = _clean_text(
                    pytesseract.image_to_string(Image.open(io.BytesIO(img_bytes)))
                )

            warnings: list[str] = []
            if len(text) < 20:
                warnings.append(
                    "Page may be scanned or image-only; no text was extracted."
                    if not ocr
                    else "Page remained empty even after OCR."
                )
            if "|" in text or any(line.count("\t") >= 2 for line in text.splitlines()):
                warnings.append(
                    "Page contains a table — column relationships may not survive extraction."
                )

            pages.append(PageText(page_num, text, tuple(warnings)))

    if ocr_was_used:
        metadata = replace(metadata, extraction_method="PyMuPDF with Tesseract OCR")

    return metadata, pages
