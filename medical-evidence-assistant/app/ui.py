"""
Streamlit web interface for the Medical Evidence Assistant.

Run with:
    streamlit run streamlit_app.py

or via the Makefile:
    make run

Author: Ravikumar Buragapu
"""

import sys

import streamlit as st

# Check that the project dependencies are installed before importing anything
# that would fail silently mid-query.
_missing = []
for pkg, imp in [
    ("chromadb",             "chromadb"),
    ("sentence-transformers","sentence_transformers"),
    ("rank-bm25",            "rank_bm25"),
]:
    try:
        __import__(imp)
    except ImportError:
        _missing.append(pkg)

if _missing:
    st.error(
        "**Missing dependencies — wrong Python environment.**\n\n"
        f"Not found: `{'`, `'.join(_missing)}`\n\n"
        "Make sure you installed the project first:\n"
        "```\npip install -e .\n```\n"
        "or\n"
        "```\nmake install && make run\n```\n\n"
        f"Active Python: `{sys.executable}`"
    )
    st.stop()

from app.config import load_config
from app.engine import ask, ask_agentic, get_store
from app.ingest import build_store, ingest

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Medical Evidence Assistant",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Medical Evidence Assistant")
st.caption(
    "A source-grounded RAG system for clinical evidence retrieval.  "
    "Every answer is cited directly from the indexed literature."
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []
if "status_log" not in st.session_state:
    st.session_state.status_log: list[str] = []

# ---------------------------------------------------------------------------
# Sidebar — settings and index management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")

    mode = st.radio(
        "Query mode",
        ["Simple RAG", "Agentic RAG"],
        help=(
            "**Simple RAG**: single-pass hybrid retrieval + answer generation.\n\n"
            "**Agentic RAG**: the LLM first decomposes your question into focused "
            "sub-queries, runs them separately, then synthesises from the merged evidence. "
            "Requires LLM_PROVIDER=ollama (or openai-compatible) in .env."
        ),
    )

    st.divider()
    st.subheader("Index")

    cfg = load_config()
    store = build_store(cfg)
    chunk_count = store.count()
    st.metric("Indexed chunks", chunk_count)

    if chunk_count == 0:
        st.warning("Index is empty.  Run **make ingest** to load the demo documents.")

    if st.button("Re-ingest demo documents", use_container_width=True):
        with st.spinner("Ingesting..."):
            report = ingest([cfg.demo_dir], store, cfg.manifest, rebuild=True)
        st.success(
            f"Done — {report['document_count']} documents, "
            f"{report['chunk_count']} chunks."
        )
        st.rerun()

    st.divider()
    st.subheader("LLM")
    st.code(
        f"Provider : {cfg.llm_provider}\n"
        f"Model    : {cfg.llm_model}\n"
        f"Endpoint : {cfg.llm_base_url}",
        language="text",
    )
    if cfg.llm_provider == "none":
        st.info(
            "Running in **extractive mode** — no LLM configured.  "
            "Set `LLM_PROVIDER=ollama` in `.env` to enable generative answers."
        )

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.status_log = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main — query form
# ---------------------------------------------------------------------------
with st.form("query_form", clear_on_submit=True):
    question = st.text_area(
        "Ask a clinical question",
        placeholder=(
            "e.g. What were the cardiovascular outcomes in the LEADER trial?\n"
            "e.g. What does NICE recommend for anticoagulation in atrial fibrillation?"
        ),
        height=100,
    )
    submitted = st.form_submit_button("Search evidence", use_container_width=True)

if submitted and question.strip():
    status_placeholder = st.empty()
    status_log: list[str] = []

    def push_status(msg: str) -> None:
        status_log.append(msg)
        status_placeholder.info(f"**{msg}**")

    with st.spinner("Retrieving evidence..."):
        try:
            if mode == "Agentic RAG":
                result = ask_agentic(question.strip(), cfg, status=push_status)
            else:
                result = ask(question.strip(), cfg, status=push_status)
        except Exception as exc:
            st.error(f"Error: {exc}")
            st.stop()

    status_placeholder.empty()
    st.session_state.history.append({
        "question":   question.strip(),
        "result":     result,
        "mode":       mode,
        "status_log": list(status_log),
    })

# ---------------------------------------------------------------------------
# Display conversation history (most recent first)
# ---------------------------------------------------------------------------
for entry in reversed(st.session_state.history):
    result   = entry["result"]
    question = entry["question"]

    st.divider()
    st.markdown(f"**Q:** {question}")

    if result.abstained:
        st.warning(f"**Could not answer:** {result.abstention_reason}")
    else:
        st.success(result.answer)

    # Evidence expander
    if result.evidence:
        with st.expander(f"Evidence ({len(result.evidence)} passage(s))", expanded=False):
            for i, item in enumerate(result.evidence, start=1):
                m    = item.chunk.metadata
                page = f"p. {item.chunk.page_number}" if item.chunk.page_number else "n.p."
                st.markdown(
                    f"**{i}. {m.title}** — {m.organization}  \n"
                    f"`{m.source_id}` | {page} | issued: {m.issued_date or 'unknown'} | "
                    f"status: {m.status}  \n"
                    f"Dense: `{item.dense_score:.3f}` &nbsp; "
                    f"Lexical: `{item.lexical_score:.3f}` &nbsp; "
                    f"Fusion: `{item.fusion_score:.4f}`"
                )
                st.markdown(f"> {item.chunk.text[:500]}{'...' if len(item.chunk.text) > 500 else ''}")
                if m.source_url:
                    st.markdown(f"[Source]({m.source_url})")
                st.divider()

    # Diagnostic / debug expander
    with st.expander("Diagnostics", expanded=False):
        gate = result.gate
        if gate:
            gate_color = "green" if gate.passed else "red"
            st.markdown(
                f"**Gate**: :{gate_color}[{'passed' if gate.passed else 'failed'}]  \n"
                f"Reason: {gate.reason}  \n"
                f"Score: `{gate.score:.4f}` | Coverage: `{gate.coverage:.2%}`"
            )
        st.markdown(f"**Provider**: {result.provider_state}")
        if entry.get("status_log"):
            st.markdown("**Pipeline steps:**")
            for step in entry["status_log"]:
                st.markdown(f"- {step}")
        diag = result.diagnostics
        if diag.get("mode") == "agentic" and diag.get("queries"):
            st.markdown("**Planner queries:**")
            for q in diag["queries"]:
                st.markdown(f"- {q}")
        if diag.get("query_expanded"):
            st.markdown(f"**Query expansion:** `{diag.get('expansion_terms', '')}`")
