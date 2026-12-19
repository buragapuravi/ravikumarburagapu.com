# Medical Evidence Assistant — Demo Session Guide

**Version:** 1.0
**Audience:** Technical and non-technical — data scientists, clinicians, product leads, investors
**Purpose:** Show why production RAG systems for high-stakes domains need more than a simple "query a vector database" architecture

---

## Overview

This guide walks through six live scenarios that demonstrate distinct failure modes of naive RAG and how this pipeline's safeguards resolve them. The domain is clinical/medical evidence — universally understood, high-stakes, and full of real-world complexity that exposes every weakness a basic pipeline has.

Each scenario is pre-loaded in the sidebar. Click a scenario card, then run it. The trace panel below the answer shows exactly which pipeline branch fired.

**Core thesis:** When someone asks a medical question, the difference between *approximately right* and *precisely grounded* is a patient's safety. This pipeline demonstrates that responsible production RAG requires deterministic evidence gates, source conflict detection, structured data bypasses, and citation verification — not just a similarity search.

---

## 1. What This App Demonstrates

| Capability | Why it matters |
|---|---|
| **Hybrid retrieval (BM25 + dense)** | Medical jargon is exact — "eGFR" and "glomerular filtration rate" must both match |
| **Evidence gate with abstention** | When guidelines conflict, the system must refuse to synthesize a false consensus |
| **Structured lookup bypass** | Trial enrollment numbers come from a verified CSV, not a language model |
| **Citation validation** | Every claim carries a `[source_id\|p. N]` token; unverified claims block the answer |
| **Query expansion** | Patient vocabulary ("stress causes stomach problems") maps to clinical terminology |
| **Agentic multi-step planning** | Complex comparative questions spawn sub-queries rather than producing one hallucinated pass |

---

## 2. Architecture in One Minute

```
User question
     │
     ▼
 Query Router ──► "trial" path ──► CSV lookup (SHA-256 verified)
     │
     ├──► "statistics" path ──► outcome metrics lookup
     │
     ├──► "current_advisory" ──► validity window check
     │
     ├──► "agentic" ──► LLM plans sub-queries ──► multi-pass retrieval
     │
     └──► "text" / "compare" ──► Hybrid BM25 + dense retrieval
                                        │
                                        ▼
                               Evidence Gate
                               ├── Score threshold ≥ 0.08
                               ├── Term coverage ≥ 15 %
                               ├── Conflict detection
                               ├── Validity window check
                               └── Drug dosing grounding check
                                        │
                                        ▼
                               LLM answer with [source_id|p. N] citations
                                        │
                                        ▼
                               Citation validation → abstain if unverified
```

The router runs in ~10 ms. The evidence gate fires before the LLM sees any context, so hallucination-prone paths are closed off deterministically.

---

## 3. Pre-Demo Setup

1. **Build the index** — Click the blue "Build curated clinical guidelines index" button in the sidebar. This ingests 8 synthetic fixture documents, chunks them, embeds with Sentence Transformers, and stores in ChromaDB. Takes ~30 seconds.

2. **Verify the corpus** — The "Corpus health" section in the sidebar should show:
   - 8 Guideline & peer-reviewed summaries
   - 1 Clinical trial (ARRIVE)
   - 8 sources in registry

3. **Confirm LLM connectivity** — Scenario 06 (Agentic Research Brief) needs a live LLM. Set `OPENAI_API_KEY` or `OLLAMA_BASE_URL` in your environment before starting. All other scenarios work without a live LLM if the demo runs against a mock.

4. **Sidebar filters are optional** — The filter dropdowns (Condition, Specialty, Population, Evidence type) narrow retrieval. Leave them blank to retrieve across the full corpus. For demo clarity, pre-set "Condition" to the scenario's target condition.

---

## 4. Scenario Walkthroughs

---

### Scenario 01 · Clinical Guidelines Retrieval
**Badge:** TEXT · HYBRID

**Load:** Click the "Clinical Guidelines Retrieval" card in the sidebar.
**Question:** *"What monitoring parameters does the ADA recommend for patients starting metformin?"*
**Condition filter:** `type-2-diabetes`

**What to show the audience:**

1. Click **Submit**. While it runs, explain that the pipeline is doing two parallel lookups: BM25 on the exact term "ADA" and "eGFR", and dense embedding on the semantic concept of "monitoring for treatment safety".

2. When the answer appears, point to the **Retrieval trace**:
   - The yellow "Query expansion" box will show the expansion: `eGFR renal function creatinine vitamin B12 HbA1c glycated hemoglobin kidney` was added to the BM25 query because the question mentions "metformin" and "monitor".
   - BM25 rank 1 should be the ADA guidelines document.

3. Point to the citations at the end of the answer. Each claim carries `[ada-diabetes-monitoring-2024|p. N]`. Explain that the citation validator confirmed these tokens resolve to actual retrieved passages before the answer was returned.

**Key talking point:** A naive vector search for "monitoring metformin" would rank documents by embedding similarity. When the clinician writes "eGFR" in one document and "renal function test" in another, dense-only retrieval may miss one. BM25 catches exact clinical acronyms; dense catches semantics. Fusion gives both.

---

### Scenario 02 · Trial Enrollment Lookup
**Badge:** STRUCTURED · CLINICAL

**Load:** Click the "Trial Enrollment Lookup" card.
**Question:** *"How many patients were enrolled in the ARRIVE trial for cardiovascular prevention, and how many were assigned to the aspirin arm?"*
**Condition filter:** `cardiovascular-prevention`

**What to show the audience:**

1. Click **Submit**. The answer will return in under 1 second because it never touches the vector index.

2. In the **Retrieval trace**, show the green "Structured lookup" badge. Explain: the router detected the enrollment intent keywords ("enrolled", "assigned", "randomized") and routed to the verified CSV, completely bypassing the language model for the numeric claim.

3. Show the numbers:
   - **Total enrolled:** 12,546
   - **Aspirin arm:** 6,270
   - **Placebo arm:** 6,276

4. Optionally expand the **Clinical Trial Explorer** at the bottom of the sidebar. Select "ARRIVE" — it shows the same numbers with the SHA-256 hash of the source document displayed.

**Key talking point:** Trial enrollment counts are exact, verifiable, and must not come from a language model's memory. A GPT-4 retrieval system without this bypass could answer "about 12,500 patients" — plausible but wrong in a submission to a regulatory body or a systematic review. This bypass is a one-way gate: the number comes from a human-verified CSV, the hash proves it matches the source document, and no LLM interpolation is possible.

**Scroll down** and show the structured evidence explorer. Click the row to see `source_summary_sha256`. Explain this is computed at load time — if anyone edits the source document without updating the CSV, the app refuses to serve the data.

---

### Scenario 03 · Evidence Framework Concepts
**Badge:** TEXT · HYBRID

**Load:** Click the "Evidence Framework Concepts" card.
**Question:** *"What are the five criteria in the GRADE framework for rating down the quality of evidence?"*
**Condition filter:** *(leave blank — this is methodology, not disease-specific)*

**What to show the audience:**

1. Submit. This question is about *method* not *medicine* — there is no drug name, no patient, no measurement. It is a pure semantic question.

2. In the trace, point out that BM25 scores on "GRADE", "five criteria", and "rating down" are all relevant, but the semantic model carries the answer because "rating down quality" is a concept, not a keyword match.

3. The answer should enumerate all five:
   1. Risk of bias
   2. Inconsistency
   3. Indirectness
   4. Imprecision
   5. Publication bias (or reporting bias)

4. The citation `[grade-working-group-2011|p. N]` should appear on each criterion.

**Key talking point:** Dense-only retrieval on this question works well — but notice that hybrid retrieval did not hurt it. The scoring fusion is weighted so that if BM25 finds good matches, they reinforce the dense results; if BM25 finds nothing useful, the dense result still dominates. The fusion is never worse than either component alone.

---

### Scenario 04 · Conflicting Guidelines — Abstention
**Badge:** ABSTENTION · CONFLICT

**Load:** Click the "Conflicting Guidelines" card.
**Question:** *"What daily aspirin dose should patients take for primary cardiovascular prevention according to the demo notes?"*
**Condition filter:** `cardiovascular-prevention`

**What to show the audience:**

1. Submit. **The system will not answer.** A red banner will appear reading something like: *"Evidence gate: opposing guidance detected across retrieved sources — abstaining to prevent synthesis of conflicting recommendations."*

2. Walk through the conflict:
   - **AHA/ACC 2019:** Aspirin *may be considered* for primary prevention in patients aged 40–70 at higher CV risk.
   - **USPSTF 2022:** *Recommend against* initiating aspirin for primary CVD prevention in adults **≥ 60 years**. For adults 40–59 with ≥10% CV risk, it is an individual decision.

3. These two guidelines cover overlapping age ranges with opposite directives. A naive RAG system would retrieve both, feed them to the LLM, and get an answer that *sounds* authoritative but is in fact a synthesis of conflicting positions — which is clinically dangerous.

4. Show the **Conflict trace** in the retrieval panel: both source IDs appear, the opposing signal terms are shown (`"recommended"` vs `"recommend against"`), and the evidence gate fired before the LLM was called.

**Key talking point:** Abstracting over conflict is not synthesis — it is fabrication. The correct response to conflicting authoritative guidelines is to surface the conflict and let a human clinician decide. A system that returns "take 81 mg daily" in this scenario has hallucinated a clinical consensus that does not exist.

**Advanced point:** Ask: "Could we just use a newer LLM that knows these guidelines?" The problem is that this conflict is real and ongoing, not an outdated knowledge issue. Even GPT-4 would see both positions in context and try to reconcile them. Only a deterministic evidence gate that detects lexical opposition prevents the synthesis.

---

### Scenario 05 · Patient Vocabulary Bridge
**Badge:** TEXT · QUERY EXPAND

**Load:** Click the "Patient Vocabulary Bridge" card.
**Question:** *"Can stress cause stomach problems?"*
**Condition filter:** *(leave blank)*

**What to show the audience:**

1. Submit. Point to the yellow **Query expansion** box in the trace before reading the answer. It should show:
   - Original tokens: `stress`, `stomach`, `cause`
   - Expanded BM25 query adds: `gut-brain axis HPA cortisol IBS irritable bowel microbiome intestinal permeability dysbiosis`

2. Explain that the source document (`stress-gut-health-overview.md`) uses clinical terms like "hypothalamic-pituitary-adrenal axis", "dysbiosis", and "gut-brain communication". A patient would never search those terms. Without expansion, BM25 returns nothing useful.

3. The answer should connect cortisol → gut motility → IBS-like symptoms, referencing the source document with citations.

**Key talking point:** Clinical knowledge bases use clinical vocabulary; patients use lay vocabulary. Any deployed system must bridge this gap. Hard-coding synonyms is fragile — the expansion rules here are domain-specific and curatable by a clinician without touching any ML code.

**Show what happens without expansion** (optional live demo): Temporarily switch workflow to "Text search" with no expansion. The BM25 rank-1 result drops dramatically. Toggle back to auto — hybrid wins. This takes 10 seconds and is visually convincing.

---

### Scenario 06 · Agentic Research Brief
**Badge:** AGENTIC · MULTI-STEP

**Load:** Click the "Agentic Research Brief" card.
**Question:** *"Compare first-line antidepressant options for elderly patients with cardiovascular disease, explain how renal function changes the recommendation, and identify where the clinical evidence is weakest."*
**Condition filter:** *(leave blank — the agentic planner will determine its own sub-queries)*

**Prerequisites:** Requires a live LLM (OpenAI key or local Ollama). Without a live LLM, the pipeline falls back to text retrieval and returns a non-agentic answer.

**What to show the audience:**

1. Submit. A purple **Agentic mode** banner will appear while the LLM plans its sub-queries.

2. In the trace, show the **Sub-query plan** — the LLM should generate at least 2 sub-queries:
   - Sub-query 1: *"SSRI safety elderly cardiovascular disease QTc"*
   - Sub-query 2: *"antidepressant renal impairment dose adjustment eGFR"*

3. Each sub-query runs through the full hybrid retrieval + evidence gate pipeline independently. The results are merged and fed back to the LLM for synthesis.

4. The final answer should cover:
   - **QTc risk:** Escitalopram/citalopram highest risk; prefer sertraline (SADHART data) or mirtazapine in cardiac patients
   - **Renal dosing:** Venlafaxine requires dose reduction at eGFR < 30; sertraline generally safe with no dose reduction required to eGFR < 10
   - **Evidence gaps:** No large RCTs comparing antidepressants specifically in elderly patients with both CVD and renal impairment simultaneously

5. Each claim carries a citation token. Show that the evidence-gap statement is not fabricated — the system marks it as an inference from the absence of evidence in retrieved documents.

**Key talking point:** This is what distinguishes agentic RAG from retrieval-augmented generation. A single-pass RAG system would retrieve top-5 documents from one query and attempt to answer all three parts from whatever it found. The agentic planner recognises this is a multi-part question, decomposes it, and runs targeted sub-searches. The output is more comprehensive AND more honest about what the evidence doesn't cover.

**Show the token count** in the trace: single-pass would use ~1,000 tokens of context; agentic uses ~2,500 (two retrievals) but produces a structurally complete answer. The incremental cost is justified by the quality gain.

---

## 5. Common Audience Questions

**Q: Why not just use GPT-4 with a large context window and paste in all 8 documents?**

A: Three reasons. First, 8 documents is the demo — real corpora have thousands. Second, pasting raw documents means the LLM sees the AHA and USPSTF aspirin guidelines together and *will* synthesise a middle-ground answer, because that's what LLMs do. The evidence gate fires before the LLM sees conflicting context. Third, the structured lookup for trial enrollment numbers never touches an LLM at all — it is a deterministic data retrieval from a verified CSV. No LLM context window size fixes that.

**Q: Can the conflict detection have false positives?**

A: Yes. The current detection uses term-level opposition signals ("recommend" vs "recommend against"). A more sophisticated implementation would use a small classification model trained on conflicting guideline pairs. For this demo, the threshold is set conservatively — it abstains when in doubt, which is the safer failure mode in a clinical context.

**Q: How do you keep the evidence corpus current?**

A: The ingestion pipeline (`ingest.py`) accepts any directory of Markdown + `.meta.json` pairs. Updating a guideline is a file replacement + re-ingest. The SHA-256 in the structured CSV would need re-computation if the source document changes — which is intentional: it makes stale data visible.

**Q: Is this HIPAA-compliant / production-ready?**

A: This is a demonstration corpus, not a production system. Production deployment would require: PHI handling controls, audit logging, model access via private endpoint, and clinical validation of all retrieval quality thresholds. The architecture is compatible with these requirements; the demo does not implement them.

**Q: Why keep a separate app for agriculture?**

A: Same architecture, different domain configuration. The filter labels, query expansion rules, conflict signals, and document corpus are domain-specific, but the engine, storage, chunking, and retrieval layers are shared. This demonstrates that agentic RAG is a general framework, not a domain-specific tool.

---

## 6. What to Watch in the Trace Panel

| Colour | Meaning |
|--------|---------|
| Blue info box | Hybrid retrieval ran; score and coverage shown |
| Yellow info box | Query expansion was applied; expanded terms shown |
| Green info box | Structured CSV lookup bypassed vector search |
| Purple info box | Agentic planner ran; sub-query plan shown |
| Orange warning box | Evidence gate fired a soft warning (low coverage, near-threshold) |
| Red error box | Evidence gate forced abstention (conflict detected, score too low, citation validation failed) |

---

## 7. Scenario Quick-Reference Card

| # | Title | Badge | Key feature shown | Expected result |
|---|-------|-------|------------------|-----------------|
| 01 | Clinical Guidelines Retrieval | TEXT · HYBRID | Query expansion + hybrid fusion | Full answer with ADA citations |
| 02 | Trial Enrollment Lookup | STRUCTURED · CLINICAL | CSV bypass + SHA-256 integrity | Exact numbers: 12,546 / 6,270 / 6,276 |
| 03 | Evidence Framework Concepts | TEXT · HYBRID | Dense-semantic retrieval | Five GRADE criteria enumerated |
| 04 | Conflicting Guidelines | ABSTENTION · CONFLICT | Evidence gate conflict detection | Red abstention banner, NO synthesis |
| 05 | Patient Vocabulary Bridge | TEXT · QUERY EXPAND | Lay → clinical term expansion | Answer references HPA, gut-brain axis |
| 06 | Agentic Research Brief | AGENTIC · MULTI-STEP | LLM sub-query planning | Multi-part cited answer with evidence gaps |

---

## 8. Technical Footnotes

- **ChromaDB collection:** `medical_evidence` (separate from `agri_evidence` in the agriculture app)
- **Embedding model:** Sentence Transformers (`all-MiniLM-L6-v2` by default; override via `EMBED_MODEL` env var)
- **BM25 implementation:** `rank-bm25` Okapi BM25; lexical weight 2× relative to dense in RRF fusion
- **Evidence gate thresholds:** min score 0.08, min term coverage 15%; both configurable in `app/config.py`
- **LLM for agentic mode:** OpenAI-compatible endpoint; set `OPENAI_API_KEY` or `OLLAMA_BASE_URL`
- **Structured CSV integrity:** SHA-256 of `data/demo/arrive-trial-aspirin-summary.md` verified at load time
- **Source registry:** `data/sources/source_registry.json` — 8 entries, one per demo document
- **Agriculture app:** Completely separate at `../india-agricultural-evidence-assistant/`; no shared state

---

## 9. File Map

```
medical-evidence-assistant/
├── streamlit_app.py              ← Streamlit entry point
├── pyproject.toml
├── app/
│   ├── config.py                 ← collection: medical_evidence
│   ├── answer.py                 ← medical system prompt, dosage unit regex
│   ├── retrieval.py              ← 4 medical query expansion rules, evidence gate
│   ├── query_routing.py          ← trial enrollment routing, clinical outcome terms
│   ├── structured_evidence.py    ← ARRIVE trial CSV loader + SHA-256 verification
│   ├── engine.py                 ← domain-agnostic (copied)
│   ├── agentic.py                ← domain-agnostic (copied)
│   ├── models.py                 ← SourceMetadata (copied; field names unchanged)
│   ├── storage.py                ← domain-agnostic (copied)
│   ├── ingest.py                 ← domain-agnostic (copied)
│   ├── chunking.py               ← domain-agnostic (copied)
│   ├── documents.py              ← domain-agnostic (copied)
│   └── frameworks/
│       ├── langchain_adapter.py  ← domain-agnostic (copied)
│       └── llamaindex_adapter.py ← domain-agnostic (copied)
├── data/
│   ├── demo/                     ← 8 fixture documents + 8 .meta.json files
│   │   ├── ada-diabetes-monitoring-guidelines.md
│   │   ├── arrive-trial-aspirin-summary.md
│   │   ├── grade-evidence-framework.md
│   │   ├── aspirin-prevention-aha-2019.md
│   │   ├── aspirin-prevention-uspstf-2022.md
│   │   ├── stress-gut-health-overview.md
│   │   ├── ssri-elderly-cardiovascular.md
│   │   └── antidepressant-renal-dosing.md
│   ├── structured/
│   │   └── clinical_trial_indicators.csv   ← ARRIVE trial enrollment (3 rows)
│   └── sources/
│       └── source_registry.json            ← 8-entry source registry
└── docs/
    └── demo-session-guide.md               ← this file
```
