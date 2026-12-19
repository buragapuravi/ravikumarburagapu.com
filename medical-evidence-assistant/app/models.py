"""
Data models for the Medical Evidence Assistant.

Using plain Python dataclasses keeps things lightweight and avoids pulling in
Pydantic just for internal data transport.

Author: Ravikumar Buragapu
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceMetadata:
    """Everything we know about where a document came from.

    Fields map directly to the JSON keys in the .meta.json sidecar files that
    sit alongside each source document in data/demo/.
    """
    source_id:        str   # unique identifier used in citations, e.g. "leader-trial-2016"
    filename:         str
    title:            str
    organization:     str = "Unknown"
    source_url:       str = ""
    issued_date:      str = ""    # ISO-8601, e.g. "2023-08-01"
    condition:        str = ""    # medical condition, e.g. "type-2-diabetes"
    specialty:        str = ""    # clinical specialty, e.g. "endocrinology"
    study_type:       str = ""    # e.g. "rct", "guideline", "systematic-review"
    language:         str = "English"
    document_type:    str = "research note"
    status:           str = "synthetic teaching document"
    validity_end:     str = ""    # ISO-8601 — used to check if a guideline has expired
    license_note:     str = ""
    file_sha256:      str = ""
    extraction_method: str = ""


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single page of a document."""
    page_number: int | None   # None for plain-text files that have no page concept
    text:        str
    warnings:    tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    """A single retrievable text passage from a document."""
    chunk_id:    str             # deterministic SHA-256 hash
    text:        str
    metadata:    SourceMetadata
    page_number: int | None
    chunk_index: int             # position within the page, starting at 0


@dataclass
class RetrievedChunk:
    """A chunk plus the scores it received during retrieval."""
    chunk:         Chunk
    dense_score:   float = 0.0   # cosine similarity from the vector search
    lexical_score: float = 0.0   # BM25 score from the keyword search
    fusion_score:  float = 0.0   # combined RRF score used for final ranking


@dataclass(frozen=True)
class GateDecision:
    """Result of the evidence quality gate that runs before answer generation."""
    passed:   bool
    reason:   str
    score:    float    # best retrieval score seen
    coverage: float    # fraction of query terms found in retrieved text


@dataclass
class AnswerResult:
    """Everything the engine returns to the UI for a single query."""
    answer:           str
    abstained:        bool
    abstention_reason: str
    citations:        list[str]      = field(default_factory=list)
    source_ids:       list[str]      = field(default_factory=list)
    evidence:         list[RetrievedChunk] = field(default_factory=list)
    gate:             GateDecision | None  = None
    provider_state:   str            = "not configured"
    diagnostics:      dict[str, Any] = field(default_factory=dict)
