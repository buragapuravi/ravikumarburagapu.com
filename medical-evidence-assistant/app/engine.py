"""
Query engine — the main entry point for running a question through the system.

Two modes are available:

  Simple RAG
      1. Hybrid retrieval (dense + BM25 + RRF)
      2. Evidence gate
      3. Answer generation

  Agentic RAG
      1. LLM decomposes the question into 1-2 focused sub-queries
      2. Each sub-query runs through hybrid retrieval independently
      3. All retrieved passages are merged using RRF
      4. Evidence gate + answer generation on the merged set

Both modes go through the same evidence gate and citation-validation logic,
so the safety guarantees are identical regardless of which mode is used.

Author: Ravikumar Buragapu
"""

import json
from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache

from app.answer import _call_llm, answer
from app.config import Config
from app.models import AnswerResult, RetrievedChunk
from app.retrieval import hybrid_retrieve
from app.store import ChromaStore


# ---------------------------------------------------------------------------
# Store factory (cached so we reuse the same connection across requests)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_store(cfg: Config) -> ChromaStore:
    """Return (or create) the shared ChromaStore for this configuration."""
    cfg.chroma_path.mkdir(parents=True, exist_ok=True)
    return ChromaStore(
        path=cfg.chroma_path,
        collection=cfg.collection,
        embedding_model=cfg.embedding_model,
        embedding_device=cfg.embedding_device,
    )


# ---------------------------------------------------------------------------
# Simple RAG
# ---------------------------------------------------------------------------

def ask(
    question: str,
    cfg: Config,
    status: Callable[[str], None] | None = None,
) -> AnswerResult:
    """Single-pass retrieval + evidence gate + answer generation."""
    if not question.strip():
        raise ValueError("Please enter a question.")

    store = get_store(cfg)

    if status:
        status("Running hybrid retrieval (dense + BM25)...")
    evidence, diagnostics = hybrid_retrieve(
        store,
        question,
        dense_limit=cfg.dense_top_k,
        lexical_limit=cfg.lexical_top_k,
        final_limit=cfg.final_top_k,
    )

    result = answer(question, evidence, cfg, status=status)
    result.diagnostics.update({"mode": "simple", **diagnostics})
    return result


# ---------------------------------------------------------------------------
# Agentic RAG
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM = (
    "You are a research planning assistant for a clinical evidence system. "
    "Your only job is to decompose a research question into at most two short, "
    "independent search queries that will help retrieve relevant medical evidence. "
    "Return JSON only.  Do not answer the question or add commentary."
)

_PLANNER_TEMPLATE = (
    "Decompose this medical research question into at most two focused evidence "
    "search queries.  Include the original question only if it needs to be split. "
    'Return JSON: {{"queries": ["query one", "query two"]}}\n\n'
    "Question: {question}"
)

_MAX_QUERY_LEN    = 220
_MAX_EXTRA_QUERIES = 2


def _plan_queries(question: str, cfg: Config) -> list[str]:
    """Ask the LLM to decompose the question, then validate and deduplicate."""
    prompt = _PLANNER_TEMPLATE.format(question=question)
    raw    = _call_llm(cfg, prompt, system_prompt=_PLANNER_SYSTEM)

    try:
        cleaned_raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        payload     = json.loads(cleaned_raw)
        queries     = payload.get("queries", []) if isinstance(payload, dict) else []
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Query planner returned invalid JSON: {exc}") from exc

    if not isinstance(queries, list):
        raise RuntimeError("Query planner 'queries' field must be a list.")

    result: list[str] = [question.strip()]
    seen   = {question.strip().casefold()}

    for q in queries[:_MAX_EXTRA_QUERIES]:
        if not isinstance(q, str) or not q.strip():
            continue
        q = q.strip()
        if len(q) > _MAX_QUERY_LEN:
            raise RuntimeError(
                f"Planner returned a query longer than {_MAX_QUERY_LEN} characters."
            )
        if q.casefold() not in seen:
            result.append(q)
            seen.add(q.casefold())

    return result


def _merge_evidence(
    rankings: list[list[RetrievedChunk]],
    limit: int,
) -> list[RetrievedChunk]:
    """Merge multiple ranked lists using RRF, then take the top-k."""
    aggregate: defaultdict[str, float] = defaultdict(float)
    best: dict[str, RetrievedChunk]    = {}

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            cid = item.chunk.chunk_id
            aggregate[cid] += 1.0 / (60 + rank)
            if cid not in best:
                best[cid] = item
            else:
                prev = best[cid]
                prev.dense_score   = max(prev.dense_score,   item.dense_score)
                prev.lexical_score = max(prev.lexical_score, item.lexical_score)

    merged = [
        RetrievedChunk(
            chunk=item.chunk,
            dense_score=item.dense_score,
            lexical_score=item.lexical_score,
            fusion_score=aggregate[item.chunk.chunk_id],
        )
        for item in best.values()
    ]
    return sorted(merged, key=lambda r: -r.fusion_score)[:limit]


def ask_agentic(
    question: str,
    cfg: Config,
    status: Callable[[str], None] | None = None,
) -> AnswerResult:
    """Multi-step agentic RAG: plan → multi-search → merge → answer."""
    if not question.strip():
        raise ValueError("Please enter a question.")
    if cfg.llm_provider == "none":
        raise ValueError(
            "Agentic mode requires a configured LLM.  "
            "Set LLM_PROVIDER=ollama (or openai-compatible) in your .env file."
        )

    if status:
        status(f"Planning search queries with {cfg.llm_model}...")

    queries = _plan_queries(question, cfg)

    extra = len(queries) - 1
    if status:
        status(
            f"Plan: {extra} additional {'query' if extra == 1 else 'queries'} "
            f"generated — {len(queries)} total search steps."
        )

    store    = get_store(cfg)
    rankings: list[list[RetrievedChunk]] = []
    steps:    list[dict] = []

    for i, q in enumerate(queries, start=1):
        label = q if len(q) <= 60 else q[:57] + "..."
        if status:
            status(f"Search step {i}/{len(queries)}: \"{label}\"")

        evidence, diag = hybrid_retrieve(
            store, q,
            dense_limit=cfg.dense_top_k,
            lexical_limit=cfg.lexical_top_k,
            final_limit=cfg.final_top_k,
        )
        rankings.append(evidence)
        steps.append({
            "query":          q,
            "hits":           len(evidence),
            "query_expanded": diag.get("query_expanded", False),
        })

    total = sum(len(r) for r in rankings)
    if status:
        status(
            f"Merging {total} passages from {len(rankings)} steps "
            f"-> top {cfg.final_top_k} selected..."
        )

    merged = _merge_evidence(rankings, cfg.final_top_k)
    result = answer(question, merged, cfg, status=status)
    result.diagnostics.update({
        "mode":    "agentic",
        "steps":   steps,
        "queries": queries,
    })
    result.provider_state = (
        f"Agentic RAG — {len(queries)} search steps, "
        f"{cfg.llm_provider}/{cfg.llm_model}"
    )
    return result
