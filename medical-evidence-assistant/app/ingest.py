"""
Document ingestion pipeline — reads files from disk and loads them into the
vector store so they can be retrieved later.

Usage (from the project root):

    python -m app.ingest                  # ingest data/demo/
    python -m app.ingest --rebuild        # clear index first, then ingest
    python -m app.ingest --input my_docs/ # ingest a custom directory
    python -m app.ingest --ocr            # run Tesseract on scanned PDFs

The script writes an ingestion-manifest.json file that records what was
processed, any warnings, and chunk counts.  It is safe to run multiple times
on the same directory — existing chunks are upserted, not duplicated.

Author: Ravikumar Buragapu
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.chunking import chunk_pages
from app.config import Config, load_config
from app.documents import SUPPORTED_EXTENSIONS, extract_document
from app.store import ChromaStore

logger = logging.getLogger(__name__)

SKIP_FILENAMES = {"readme.md"}


def build_store(cfg: Config) -> ChromaStore:
    """Create and return the ChromaStore described by cfg."""
    cfg.chroma_path.mkdir(parents=True, exist_ok=True)
    return ChromaStore(
        path=cfg.chroma_path,
        collection=cfg.collection,
        embedding_model=cfg.embedding_model,
        embedding_device=cfg.embedding_device,
    )


def ingest(
    inputs: list[Path],
    store: ChromaStore,
    manifest_path: Path,
    rebuild: bool = False,
    ocr:     bool = False,
) -> dict:
    """Ingest documents from one or more files or directories.

    Returns a summary dict that is also written to manifest_path as JSON.
    """
    # Collect all supported files from the given paths
    missing = [p for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Input paths not found: " + ", ".join(str(p) for p in missing)
        )

    files = sorted({
        f
        for root in inputs
        for f in (root.rglob("*") if root.is_dir() else [root])
        if (
            f.is_file()
            and f.suffix.lower() in SUPPORTED_EXTENSIONS
            and f.name.lower() not in SKIP_FILENAMES
            # skip the .meta.json sidecars — they are not documents
            and not f.name.endswith(".meta.json")
        )
    })

    if not files:
        raise FileNotFoundError(
            "No supported documents found in: " + ", ".join(str(p) for p in inputs)
        )

    logger.info("Found %d document(s) to ingest.", len(files))

    if rebuild:
        logger.info("--rebuild: clearing existing index.")
        store.clear()

    all_chunks  = []
    documents   = []
    failed      = []
    seen_ids:   set[str] = set()

    for path in files:
        try:
            metadata, pages = extract_document(path, ocr=ocr)
            if metadata.source_id in seen_ids:
                raise ValueError(
                    f"Duplicate source_id {metadata.source_id!r} — source IDs must be unique."
                )
            seen_ids.add(metadata.source_id)

            doc_chunks = chunk_pages(metadata, pages)
            all_chunks.extend(doc_chunks)
            documents.append({
                "filename":   path.name,
                "source_id":  metadata.source_id,
                "title":      metadata.title,
                "organization": metadata.organization,
                "issued_date":  metadata.issued_date,
                "pages":      len(pages),
                "chunks":     len(doc_chunks),
                "status":     metadata.status,
                "warnings": [
                    {"page": p.page_number, "messages": list(p.warnings)}
                    for p in pages if p.warnings
                ],
            })
            logger.info(
                "  %s → %d page(s), %d chunk(s)", path.name, len(pages), len(doc_chunks)
            )
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("  SKIP %s: %s", path.name, exc)
            failed.append({"filename": path.name, "error": str(exc)})

    if all_chunks:
        logger.info("Upserting %d chunks into the vector store...", len(all_chunks))
        store.upsert(all_chunks)

    manifest = {
        "generated_at":   datetime.now(timezone.utc).isoformat(),
        "document_count": len(documents),
        "chunk_count":    len(all_chunks),
        "failed_count":   len(failed),
        "documents":      documents,
        "failed":         failed,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Manifest written to %s", manifest_path)
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Ingest medical evidence documents into the vector store."
    )
    parser.add_argument(
        "--input", action="append", type=Path,
        help="File or directory to ingest; repeat for multiple paths.",
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Clear the index before ingesting.",
    )
    parser.add_argument(
        "--ocr", action="store_true",
        help="Run Tesseract OCR on empty PDF pages.",
    )
    args   = parser.parse_args()
    cfg    = load_config()
    inputs = args.input or [cfg.demo_dir]
    store  = build_store(cfg)

    report = ingest(inputs, store, cfg.manifest, args.rebuild, args.ocr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
