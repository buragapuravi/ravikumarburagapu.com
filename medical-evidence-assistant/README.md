# Medical Evidence Assistant

A local, source-grounded RAG (Retrieval-Augmented Generation) prototype for clinical evidence retrieval.  Every answer is cited directly from indexed medical literature — the system will not answer if the evidence isn't there.

**Author:** Ravikumar Buragapu

---

## What it does

You load a collection of medical documents (clinical trial summaries, guidelines, systematic reviews) into a local vector index, then ask clinical questions in a web UI.  The system retrieves the most relevant passages and either returns them verbatim (extractive mode) or uses a local LLM to synthesise an answer with inline citations.

A deterministic evidence gate runs before any LLM call.  It checks retrieval quality, term coverage, guideline currency for drug-dosing questions, and conflicting guidance across sources.  If the gate fails, the system says so rather than fabricating an answer.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Streamlit Web UI  (app/ui.py)           │
│                                                          │
│   Question input  ──►  Mode selector (Simple / Agentic) │
│   Answer display  ◄──  Evidence expander + diagnostics  │
└──────────────────────────┬──────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                  Engine  (app/engine.py)                 │
│                                                          │
│  Simple RAG                  Agentic RAG                 │
│  ───────────                 ─────────────────────────── │
│  1. hybrid_retrieve()        1. LLM plans sub-queries    │
│  2. evidence_gate()          2. hybrid_retrieve() × N   │
│  3. answer()                 3. RRF-merge evidence       │
│                              4. evidence_gate()          │
│                              5. answer()                 │
└──────────┬────────────────────────────┬─────────────────┘
           │                            │
           ▼                            ▼
┌─────────────────────┐    ┌────────────────────────────┐
│  Retrieval          │    │  Answer Generation          │
│  (app/retrieval.py) │    │  (app/answer.py)            │
│                     │    │                             │
│  Dense search       │    │  evidence_gate()            │
│  (cosine / HNSW)    │    │  ├─ score threshold         │
│       +             │    │  ├─ term coverage            │
│  BM25 keyword       │    │  ├─ guideline currency       │
│       =             │    │  └─ conflict detection       │
│  RRF fusion         │    │                             │
│       +             │    │  _call_llm()  (optional)    │
│  Query expansion    │    │  _validate_citations()       │
└──────────┬──────────┘    │  _dates_grounded()           │
           │               └────────────────────────────┘
           ▼
┌─────────────────────┐
│  Vector Store       │
│  (app/store.py)     │
│                     │
│  ChromaDB           │
│  (cosine HNSW)      │
│       +             │
│  SentenceTransformers│
│  all-MiniLM-L6-v2   │
└──────────▲──────────┘
           │  upsert
┌─────────────────────┐
│  Ingestion Pipeline │
│  (app/ingest.py)    │
│                     │
│  documents.py       │  ← PDF / Markdown / TXT extraction
│  chunking.py        │  ← paragraph-aware splitting
└──────────▲──────────┘
           │
┌─────────────────────┐
│  Demo Data          │
│  data/demo/         │
│                     │
│  *.md               │  document text
│  *.md.meta.json     │  provenance metadata sidecar
└─────────────────────┘
```

### Key design decisions

| Decision | Rationale |
|---|---|
| Hybrid search (dense + BM25 + RRF) | Dense search handles semantic similarity; BM25 catches exact clinical term matches.  RRF merges them without tuning per-query weights. |
| Deterministic evidence gate | Prevents the LLM from fabricating an answer when retrieval quality is poor.  Runs before any LLM call. |
| Citation validation | Every claim the LLM makes must carry a `[source_id|p. N]` token that maps back to retrieved evidence.  If any citation is invalid the answer is rejected. |
| Extractive fallback | With `LLM_PROVIDER=none` the system returns the top passage verbatim.  Zero hallucination risk, works offline. |
| Agentic decomposition | For complex questions the LLM breaks the question into 1-2 focused sub-queries, runs them independently, then synthesises from the merged evidence pool. |
| Local-first | Embeddings are cached by HuggingFace Hub.  Set `HF_HUB_OFFLINE=1` after the first run to prevent network calls. |

---

## Project structure

```
medical-evidence-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py        # Configuration — reads .env, provides Config dataclass
│   ├── models.py        # Data classes: SourceMetadata, Chunk, RetrievedChunk, etc.
│   ├── documents.py     # PDF / Markdown / TXT text extraction
│   ├── chunking.py      # Paragraph-aware text splitting with stable chunk IDs
│   ├── store.py         # ChromaDB wrapper (upsert, search, all_chunks)
│   ├── retrieval.py     # Hybrid search (dense + BM25 + RRF) + evidence gate
│   ├── answer.py        # Answer generation with citation validation
│   ├── engine.py        # Coordinates simple and agentic query flows
│   ├── ingest.py        # CLI ingestion pipeline
│   └── ui.py            # Streamlit web interface
├── data/
│   ├── demo/            # Pre-written demo documents (18 × .md + .meta.json)
│   ├── index/           # Generated — ChromaDB index + ingestion manifest
│   └── raw/             # Drop your own documents here (optional)
├── .streamlit/
│   └── config.toml      # Disables Streamlit's file watcher (avoids PyTorch conflicts)
├── .env                 # Your local settings (not committed — copy from .env.example)
├── .env.example         # Configuration template
├── pyproject.toml       # Package metadata and dependencies
├── Makefile             # Shortcut commands
└── streamlit_app.py     # Entry point (calls app/ui.py)
```

---

## Demo documents

The `data/demo/` directory contains 18 curator-written summaries of published clinical evidence:

| File | Topic |
|---|---|
| `leader-trial-liraglutide-2016.md` | LEADER RCT — liraglutide cardiovascular outcomes |
| `sustain6-trial-semaglutide-2016.md` | SUSTAIN-6 RCT — semaglutide cardiovascular outcomes |
| `select-trial-semaglutide-2023.md` | SELECT RCT — semaglutide in non-diabetic cardiovascular disease |
| `arrive-trial-aspirin-summary.md` | ARRIVE RCT — aspirin in primary prevention |
| `rely-trial-dabigatran-2009-historical.md` | RE-LY RCT — dabigatran vs warfarin in AF |
| `nice-af-ng196-2021.md` | NICE NG196 — atrial fibrillation guideline |
| `esc-af-guidelines-2020.md` | ESC 2020 AF guidelines |
| `acc-aha-af-2023-update.md` | ACC/AHA 2023 AF guideline update |
| `ada-diabetes-monitoring-guidelines.md` | ADA diabetes monitoring standards |
| `aspirin-prevention-aha-2019.md` | AHA 2019 aspirin in primary prevention |
| `aspirin-prevention-uspstf-2022.md` | USPSTF 2022 aspirin recommendation |
| `antidepressant-renal-dosing.md` | Antidepressant dosing in renal impairment |
| `ssri-elderly-cardiovascular.md` | SSRI safety in elderly patients with cardiovascular disease |
| `nice-depression-chronic-physical-health-cg91.md` | NICE CG91 — depression with chronic physical health problems |
| `esc-heart-failure-2021-psychotropic-safety.md` | ESC 2021 HF — psychotropic drug safety |
| `stopp-start-criteria-v3-2023.md` | STOPP/START v3 — inappropriate prescribing criteria |
| `stress-gut-health-overview.md` | Stress and gut health — gut-brain axis overview |
| `grade-evidence-framework.md` | GRADE framework — evidence grading methodology |

Each document has a `.meta.json` sidecar with provenance fields:
`source_id`, `title`, `organization`, `issued_date`, `condition`, `specialty`,
`study_type`, `document_type`, `status`, `validity_end`, `license_note`.

---

## Setup

### Prerequisites

- Python 3.11, 3.12, or 3.13
- `git` and `make`
- (Optional) [Ollama](https://ollama.com) for generative answers

### Steps

```bash
# 1. Clone the repository
git clone <repo-url>
cd medical-evidence-assistant

# 2. Create a virtual environment and install dependencies
make install

# 3. Copy the environment template
cp .env.example .env
# Edit .env if you want to enable an LLM or change any defaults

# 4. Ingest the demo documents
make ingest

# 5. Launch the app
make run
```

The app opens at **http://localhost:8501**.

### Enabling generative answers (optional)

Install Ollama from https://ollama.com, pull a model, then update `.env`:

```bash
ollama pull llama3.1:8b

# In .env:
LLM_PROVIDER=ollama
LLM_MODEL=llama3.1:8b
LLM_BASE_URL=http://localhost:11434
```

Any OpenAI-compatible API (LM Studio, vLLM, etc.) works too:

```bash
# In .env:
LLM_PROVIDER=openai-compatible
LLM_MODEL=your-model-name
LLM_BASE_URL=http://localhost:1234
LLM_API_KEY=your-key-if-required
```

### Indexing your own documents

Drop PDF, Markdown, or TXT files into `data/raw/`, then:

```bash
make ingest
# or, to clear and rebuild from scratch:
make ingest-rebuild
```

Each document can have an optional `.meta.json` sidecar.  Copy an existing
one from `data/demo/` as a template.  At minimum, set `source_id` and `title`.

---

## Running the ingestion manually

```bash
# Ingest the demo folder (default)
python -m app.ingest

# Ingest a custom directory
python -m app.ingest --input path/to/my-docs/

# Ingest multiple paths
python -m app.ingest --input data/demo/ --input data/raw/

# Clear the index first
python -m app.ingest --rebuild

# Enable OCR for scanned PDFs (requires pytesseract + system Tesseract)
python -m app.ingest --ocr
```

---

## Configuration reference

All settings live in `.env`.  See `.env.example` for the full list with comments.

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `none` | `none`, `ollama`, or `openai-compatible` |
| `LLM_MODEL` | `llama3.1:8b` | Model name for the LLM |
| `LLM_BASE_URL` | `http://localhost:11434` | LLM API base URL |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `EMBEDDING_DEVICE` | `cpu` | `cpu`, `cuda`, or `mps` |
| `DENSE_TOP_K` | `12` | Number of dense retrieval candidates |
| `LEXICAL_TOP_K` | `12` | Number of BM25 candidates |
| `FINAL_TOP_K` | `6` | Final evidence passages after RRF fusion |
| `MIN_SCORE` | `0.08` | Minimum retrieval score to pass the evidence gate |
| `MIN_COVERAGE` | `0.15` | Minimum query term coverage to pass the gate |
| `MAX_GUIDELINE_AGE_DAYS` | `365` | Max age for official guidelines used in drug-dosing answers |

---

## What to share with students

Include everything **except** the generated index and your personal `.env`:

```
medical-evidence-assistant/
├── app/                   ✅ share
├── data/demo/             ✅ share
├── data/raw/              ✅ share (empty directory)
├── .streamlit/config.toml ✅ share
├── .env.example           ✅ share
├── pyproject.toml         ✅ share
├── Makefile               ✅ share
├── streamlit_app.py       ✅ share
├── README.md              ✅ share
│
├── data/index/            ❌ do not share (students build this themselves)
└── .env                   ❌ do not share (contains local settings / API keys)
```

Students run `make install && make ingest && make run` to get started.

---

## Makefile reference

| Command | What it does |
|---|---|
| `make install` | Create `.venv` and install dependencies |
| `make ingest` | Ingest documents into the vector index |
| `make ingest-rebuild` | Clear the index first, then ingest |
| `make run` | Launch the Streamlit app |
| `make clean-index` | Delete the generated index |
| `make test` | Run the test suite |
| `make clean` | Delete index + virtual environment |
