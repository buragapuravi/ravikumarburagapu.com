"""
Hybrid retrieval — combining dense vector search with BM25 keyword matching.

The two rankings are fused using Reciprocal Rank Fusion (RRF), which is a
parameter-free method that works well in practice without needing to tune
per-query weights.

After fusion we optionally run an evidence quality gate that decides whether
the retrieved set is good enough to pass to the answer generator.

Author: Ravikumar Buragapu
"""

import re
from collections import defaultdict
from datetime import date, datetime

from app.models import Chunk, GateDecision, RetrievedChunk
from app.store import ChromaStore

# ---------------------------------------------------------------------------
# Tokenisation helpers
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "do", "for", "how", "i", "in", "is",
    "me", "my", "of", "on", "or", "the", "to", "what", "when", "with",
}


def _tokenise(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text) if t.lower() not in _STOPWORDS]


# ---------------------------------------------------------------------------
# Domain-specific query expansion
# ---------------------------------------------------------------------------
# When a query touches one of these topic pairs we append extra clinical terms
# to the retrieval query.  This bridges the vocabulary gap between how a
# clinician phrases a question and how the source document describes the same
# concept (e.g. a patient asking about "stress stomach" and a paper discussing
# "gut-brain axis dysregulation").

_EXPANSIONS: list[tuple[re.Pattern, re.Pattern, str]] = [
    (
        re.compile(r"\b(?:stress|anxiety|psychological)\b", re.IGNORECASE),
        re.compile(r"\b(?:stomach|gut|bowel|intestin\w*|digestion|gastrointestinal)\b", re.IGNORECASE),
        "gut-brain axis HPA cortisol IBS microbiome intestinal permeability",
    ),
    (
        re.compile(r"\bmetformin\b", re.IGNORECASE),
        re.compile(r"\bmonitor\w*|check|follow|test|measure\b", re.IGNORECASE),
        "eGFR renal function creatinine vitamin B12 HbA1c kidney",
    ),
    (
        re.compile(r"\b(?:antidepressant|ssri|snri|depression)\b", re.IGNORECASE),
        re.compile(r"\b(?:elderly|older|cardiac|cardiovascular|heart|geriatric)\b", re.IGNORECASE),
        "QTc prolongation falls risk drug interaction CYP450 serotonin",
    ),
    (
        re.compile(r"\baspirin\b", re.IGNORECASE),
        re.compile(r"\bprevention|cardiovascular|primary|risk\b", re.IGNORECASE),
        "NNT number needed to treat MACE bleeding risk antiplatelet",
    ),
]


def _expand_query(query: str) -> str:
    extra: list[str] = []
    for primary, secondary, terms in _EXPANSIONS:
        if primary.search(query) and secondary.search(query):
            extra.append(terms)
    return f"{query} {' '.join(extra)}" if extra else query


# ---------------------------------------------------------------------------
# BM25 keyword ranking
# ---------------------------------------------------------------------------

_bm25_cache: dict[tuple[str, ...], object] = {}


def _bm25_index(chunk_ids: tuple[str, ...], texts: tuple[str, ...]):
    """Build (and cache) a BM25 index keyed on chunk IDs.

    We key on IDs only because building a cache key from the full text corpus
    would be expensive.  The corpus is stable within a session so IDs uniquely
    identify it.
    """
    cached = _bm25_cache.get(chunk_ids)
    if cached is not None:
        return cached

    # Evict the oldest entry if the cache would grow too large
    if len(_bm25_cache) >= 4:
        _bm25_cache.pop(next(iter(_bm25_cache)))

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        _bm25_cache[chunk_ids] = None
        return None

    corpus = [_tokenise(t) for t in texts]
    if not any(corpus):
        _bm25_cache[chunk_ids] = None
        return None

    index = BM25Okapi(corpus)
    _bm25_cache[chunk_ids] = index
    return index


def _lexical_rank(
    query: str,
    chunks: list[Chunk],
    limit: int,
) -> list[tuple[str, float]]:
    ids   = tuple(c.chunk_id for c in chunks)
    texts = tuple(c.text     for c in chunks)
    bm25  = _bm25_index(ids, texts)

    if bm25 is None:
        # Fallback to simple term-overlap when rank_bm25 is unavailable
        q_terms = set(_tokenise(query))
        scored = [
            (c.chunk_id, len(q_terms & set(_tokenise(c.text))) / max(1, len(q_terms)))
            for c in chunks
        ]
    else:
        raw = bm25.get_scores(_tokenise(query))
        maximum = max(raw, default=0.0)
        scored = [
            (c.chunk_id, float(s / maximum) if maximum > 0 else 0.0)
            for c, s in zip(chunks, raw)
        ]

    return sorted(
        [(cid, s) for cid, s in scored if s > 0],
        key=lambda x: (-x[1], x[0]),
    )[:limit]


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def _rrf(
    dense:   list[tuple[str, float]],
    lexical: list[tuple[str, float]],
    k: int = 60,
    lexical_weight: float = 2.0,
) -> dict[str, float]:
    """Merge two ranked lists using RRF.

    k=60 is the standard constant from Cormack et al. (2009).
    We down-weight dense slightly and up-weight lexical because BM25 tends to
    be more precise for the exact clinical term matches that matter here.
    """
    scores: defaultdict[str, float] = defaultdict(float)
    for rank, (cid, _) in enumerate(dense,   start=1):
        scores[cid] += 1.0 / (k + rank)
    for rank, (cid, _) in enumerate(lexical, start=1):
        scores[cid] += lexical_weight / (k + rank)
    return dict(scores)


# ---------------------------------------------------------------------------
# Guideline validity helpers (used by the evidence gate)
# ---------------------------------------------------------------------------

def _guideline_is_current(meta, max_age_days: int, today: date | None = None) -> bool:
    """Return True if the source is an official guideline issued within max_age_days."""
    if meta.status.casefold() not in {"official", "official source", "official guideline"}:
        return False
    if not meta.issued_date:
        return False
    try:
        issued = datetime.fromisoformat(meta.issued_date[:10]).date()
    except ValueError:
        return False
    ref = today or date.today()
    return 0 <= (ref - issued).days <= max_age_days


# ---------------------------------------------------------------------------
# Main retrieval function
# ---------------------------------------------------------------------------

def hybrid_retrieve(
    store: ChromaStore,
    query: str,
    dense_limit:   int = 12,
    lexical_limit: int = 12,
    final_limit:   int = 6,
) -> tuple[list[RetrievedChunk], dict]:
    """Run hybrid retrieval and return the top-k fused results.

    Returns (results, diagnostics) where diagnostics contains the intermediate
    scores for the debug panel in the UI.
    """
    all_chunks = store.all_chunks()
    if not all_chunks:
        return [], {"note": "Index is empty.  Run 'make ingest' first."}

    retrieval_query = _expand_query(query)
    expanded = retrieval_query != query

    # Dense search
    raw_dense = store.search(retrieval_query, dense_limit * 4)
    allowed   = {c.chunk_id for c in all_chunks}
    dense     = [(cid, s) for cid, s in raw_dense if cid in allowed][:dense_limit]

    # Lexical search
    lexical = _lexical_rank(retrieval_query, all_chunks, lexical_limit)

    # Fuse
    fusion  = _rrf(dense, lexical)
    id_map  = {c.chunk_id: c for c in all_chunks}
    ordered = sorted(fusion, key=lambda cid: (-fusion[cid], cid))

    results = [
        RetrievedChunk(
            chunk=id_map[cid],
            dense_score=next((s for c, s in dense   if c == cid), 0.0),
            lexical_score=next((s for c, s in lexical if c == cid), 0.0),
            fusion_score=fusion[cid],
        )
        for cid in ordered[:final_limit]
        if cid in id_map
    ]

    diagnostics = {
        "query_expanded": expanded,
        "expansion_terms": retrieval_query[len(query):].strip() if expanded else "",
        "dense_hits":   len(dense),
        "lexical_hits": len(lexical),
        "fusion_scores": {cid: round(s, 5) for cid, s in list(fusion.items())[:20]},
    }
    return results, diagnostics


# ---------------------------------------------------------------------------
# Evidence quality gate
# ---------------------------------------------------------------------------

_CLINICAL_ADVICE = re.compile(
    r"\b(?:should\s+(?:i|we|patient|patients?)|what\s+should|how\s+should|"
    r"how\s+to|how\s+do\s+i|when\s+should|can\s+i|is\s+it\s+safe|safe\s+to)\b",
    re.IGNORECASE,
)
_DOSING_TERMS = re.compile(
    r"\b(?:drug\s+dose|dosing|how\s+much|prescribe|starting\s+dose|maximum\s+dose)\b",
    re.IGNORECASE,
)
_ACTION_TERMS = {
    "take", "prescribe", "administer", "dose", "drug", "medication",
    "treat", "therapy", "treatment", "manage", "start", "stop",
}


def _asks_clinical_advice(query: str) -> bool:
    if not _CLINICAL_ADVICE.search(query):
        return False
    return bool(_ACTION_TERMS & set(_tokenise(query)))


def evidence_gate(
    query: str,
    evidence: list[RetrievedChunk],
    min_score: float,
    min_coverage: float,
    max_guideline_age_days: int = 365,
) -> GateDecision:
    """Decide whether the retrieved evidence is good enough to answer the query.

    This is a deterministic check that runs before any LLM call.  Its job is
    to prevent the system from fabricating an answer when retrieval came up
    empty or below a minimum quality bar.

    Returns GateDecision.passed=False for:
    - Empty evidence set
    - Best score below min_score
    - Query term coverage below min_coverage
    - Drug dosing questions without a current official guideline source
    - Conflicting clinical recommendations across sources
    """
    if not evidence:
        return GateDecision(False, "No documents matched the query.", 0.0, 0.0)

    best_score = max(
        max(r.dense_score, r.lexical_score) for r in evidence
    )
    q_terms    = set(_tokenise(query))
    ev_text    = " ".join(r.chunk.text for r in evidence[:4])
    coverage   = len(q_terms & set(_tokenise(ev_text))) / max(1, len(q_terms))

    # Drug dosing requires a current official source
    if _DOSING_TERMS.search(query):
        official = [
            r for r in evidence
            if _guideline_is_current(r.chunk.metadata, max_guideline_age_days)
        ]
        if not official:
            return GateDecision(
                False,
                "Drug dosing guidance requires a current official guideline — none found in the retrieved set.",
                best_score,
                coverage,
            )

    # Basic quality thresholds
    if coverage < min_coverage:
        return GateDecision(
            False,
            "Retrieved passages do not cover enough of the question terms.",
            best_score,
            coverage,
        )
    if best_score < min_score:
        return GateDecision(
            False,
            "Best retrieval score is below the minimum threshold.",
            best_score,
            coverage,
        )

    # Conflict check: flag if sources give opposing recommendations for the same condition
    if _asks_clinical_advice(query):
        conditions = {r.chunk.metadata.condition.casefold() for r in evidence if r.chunk.metadata.condition}
        for condition in conditions:
            cond_texts = [
                r.chunk.text.casefold()
                for r in evidence[:6]
                if r.chunk.metadata.condition.casefold() == condition
            ]
            if len(cond_texts) >= 2:
                pro  = {"recommend", "initiate", "start", "prescribe", "indicated", "use"}
                con  = {"not recommend", "avoid", "contraindicated", "do not", "discontinue"}
                has_pro = [any(t in txt for t in pro) for txt in cond_texts]
                has_con = [any(t in txt for t in con) for txt in cond_texts]
                if any(a and b for a, b in zip(has_pro, has_con)):
                    return GateDecision(
                        False,
                        "Retrieved sources contain conflicting clinical recommendations — review sources manually.",
                        best_score,
                        coverage,
                    )

    return GateDecision(
        True,
        "Evidence passed quality and coverage checks.",
        best_score,
        coverage,
    )
