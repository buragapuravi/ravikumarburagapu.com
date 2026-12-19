"""
generate_pipeline_pdf.py
------------------------
Generates an educational A4 PDF:
  "How Evidence-First RAG Works: A Technical Deep Dive"
  Walkthrough · Scenario 01 · The Aspirin Paradox

Run from medical-evidence-assistant/:
    .venv/bin/python generate_pipeline_pdf.py
Output: docs/evidence-rag-deep-dive.pdf
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ── Output path ──────────────────────────────────────────────────────────────
OUT_DIR = Path(__file__).parent / "docs"
OUT_DIR.mkdir(exist_ok=True)
OUT_PATH = OUT_DIR / "evidence-rag-deep-dive.pdf"

# ── Colour palette ───────────────────────────────────────────────────────────
BLUE_DARK   = colors.HexColor("#0d2b5e")
BLUE_MID    = colors.HexColor("#1565c0")
BLUE_LIGHT  = colors.HexColor("#e3f2fd")
RED_DARK    = colors.HexColor("#b71c1c")
RED_LIGHT   = colors.HexColor("#fff0f0")
GREEN_DARK  = colors.HexColor("#1b5e20")
GREEN_LIGHT = colors.HexColor("#e8f5e9")
AMBER_DARK  = colors.HexColor("#e65100")
AMBER_LIGHT = colors.HexColor("#fff8e1")
GREY_LIGHT  = colors.HexColor("#f5f5f5")
GREY_MID    = colors.HexColor("#e0e0e0")
GREY_DARK   = colors.HexColor("#424242")
WHITE       = colors.white
BLACK       = colors.black

# ── Styles ───────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def _style(name, **kw):
    return ParagraphStyle(name, **kw)

H1 = _style("H1", fontSize=22, leading=28, textColor=BLUE_DARK,
            fontName="Helvetica-Bold", spaceAfter=6)
H2 = _style("H2", fontSize=15, leading=20, textColor=BLUE_MID,
            fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=4,
            borderPad=4, borderColor=BLUE_MID, borderWidth=0,
            leftIndent=0)
H3 = _style("H3", fontSize=12, leading=16, textColor=BLUE_DARK,
            fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=3)
BODY = _style("Body", fontSize=10, leading=15, textColor=GREY_DARK,
              fontName="Helvetica", alignment=TA_JUSTIFY, spaceAfter=6)
BODY_LEFT = _style("BodyLeft", fontSize=10, leading=15, textColor=GREY_DARK,
                   fontName="Helvetica", alignment=TA_LEFT, spaceAfter=4)
CAPTION = _style("Caption", fontSize=8.5, leading=12, textColor=GREY_DARK,
                 fontName="Helvetica-Oblique", alignment=TA_CENTER, spaceAfter=4)
CODE = _style("Code", fontSize=8.5, leading=13, fontName="Courier",
              textColor=colors.HexColor("#1a237e"), backColor=GREY_LIGHT,
              leftIndent=12, rightIndent=12, spaceBefore=4, spaceAfter=4,
              borderPad=6)
BULLET = _style("Bullet", fontSize=10, leading=14, textColor=GREY_DARK,
                fontName="Helvetica", leftIndent=16, spaceAfter=3,
                bulletIndent=4, bulletFontName="Helvetica",
                bulletFontSize=10)
SUBTITLE = _style("Subtitle", fontSize=12, leading=16, textColor=BLUE_MID,
                  fontName="Helvetica-Oblique", alignment=TA_CENTER, spaceAfter=4)
EYEBROW = _style("Eyebrow", fontSize=8, leading=10,
                 textColor=colors.HexColor("#1565c0"),
                 fontName="Helvetica-Bold", spaceBefore=2, spaceAfter=2,
                 alignment=TA_LEFT)

def hr(thickness=0.5, color=GREY_MID):
    return HRFlowable(width="100%", thickness=thickness, color=color,
                      spaceAfter=6, spaceBefore=6)

def sp(h=0.3):
    return Spacer(1, h * cm)

def p(text, style=BODY):
    return Paragraph(text, style)

def h2(text):
    parts = []
    parts.append(hr(1.5, BLUE_MID))
    parts.append(p(text, H2))
    return parts

def h3(text):
    return p(text, H3)

def bullet(items, indent=0):
    out = []
    for item in items:
        out.append(Paragraph(f"• {item}", BODY_LEFT))
    return out

def callout(text, bg=BLUE_LIGHT, border=BLUE_MID, text_color=BLUE_DARK):
    style = _style(f"Co{id(text)}", fontSize=10, leading=14,
                   fontName="Helvetica", textColor=text_color,
                   alignment=TA_LEFT, spaceAfter=0,
                   leftIndent=0, rightIndent=0)
    tbl = Table([[Paragraph(text, style)]], colWidths=["100%"])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEABOVE",  (0, 0), (-1, 0),  1.5, border),
        ("LINEBEFORE", (0, 0), (0, -1),  3,   border),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    return tbl

def table(headers, rows, col_widths=None):
    data = [headers] + rows
    t = Table(data, colWidths=col_widths, repeatRows=1)
    n = len(rows)
    style = [
        ("BACKGROUND",    (0, 0), (-1, 0),   BLUE_MID),
        ("TEXTCOLOR",     (0, 0), (-1, 0),   WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),   "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),   9),
        ("BOTTOMPADDING", (0, 0), (-1, 0),   7),
        ("TOPPADDING",    (0, 0), (-1, 0),   7),
        ("FONTNAME",      (0, 1), (-1, -1),  "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1),  9),
        ("LEADING",       (0, 1), (-1, -1),  13),
        ("TOPPADDING",    (0, 1), (-1, -1),  5),
        ("BOTTOMPADDING", (0, 1), (-1, -1),  5),
        ("LEFTPADDING",   (0, 0), (-1, -1),  7),
        ("RIGHTPADDING",  (0, 0), (-1, -1),  7),
        ("GRID",          (0, 0), (-1, -1),  0.4, GREY_MID),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1),  [WHITE, GREY_LIGHT]),
        ("VALIGN",        (0, 0), (-1, -1),  "TOP"),
    ]
    t.setStyle(TableStyle(style))
    return t

def code_block(lines):
    text = "<br/>".join(lines)
    return p(text, CODE)

# ── Page template ─────────────────────────────────────────────────────────────
PAGE_W, PAGE_H = A4
MARGIN = 2.2 * cm

def _header_footer(canvas, doc):
    canvas.saveState()
    # Header bar
    canvas.setFillColor(BLUE_DARK)
    canvas.rect(0, PAGE_H - 1.1 * cm, PAGE_W, 1.1 * cm, fill=1, stroke=0)
    canvas.setFillColor(WHITE)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(MARGIN, PAGE_H - 0.72 * cm,
                      "Evidence-First RAG  ·  Technical Deep Dive")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.72 * cm,
                           "Scenario 01 · The Aspirin Paradox")
    # Footer
    canvas.setFillColor(GREY_MID)
    canvas.rect(0, 0, PAGE_W, 0.8 * cm, fill=1, stroke=0)
    canvas.setFillColor(GREY_DARK)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(MARGIN, 0.27 * cm,
                      "Medical Evidence Assistant  ·  Agentic RAG · Hybrid Retrieval · Evidence Gate")
    canvas.drawRightString(PAGE_W - MARGIN, 0.27 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ── Build content ─────────────────────────────────────────────────────────────
story = []

# ── COVER PAGE ──────────────────────────────────────────────────────────────
story.append(sp(4))
story.append(p("HOW EVIDENCE-FIRST RAG WORKS", _style("CVR_EYEBROW",
    fontSize=11, leading=14, textColor=BLUE_MID, fontName="Helvetica-Bold",
    alignment=TA_CENTER, spaceAfter=6)))
story.append(p("A Technical Deep Dive", _style("CVR_TITLE",
    fontSize=28, leading=34, textColor=BLUE_DARK, fontName="Helvetica-Bold",
    alignment=TA_CENTER, spaceAfter=8)))
story.append(p("Walkthrough · Scenario 01 · The Aspirin Paradox", SUBTITLE))
story.append(sp(0.6))
story.append(hr(2, BLUE_MID))
story.append(sp(0.4))
story.append(p(
    "Dense embeddings + BM25 lexical search → Reciprocal Rank Fusion → "
    "Deterministic evidence gate → Citation-validated synthesis. "
    "Every claim traces to a source passage and page number. "
    "The system abstains rather than hallucinating.",
    _style("CVR_SUB", fontSize=11, leading=16, textColor=GREY_DARK,
           fontName="Helvetica-Oblique", alignment=TA_CENTER, spaceAfter=6)))
story.append(hr(2, BLUE_MID))
story.append(sp(2))

pipeline_cover = [
    ["Stage", "Component", "Key property"],
    ["1", "Query Expansion", "Domain synonyms added before search"],
    ["2", "Dense Retrieval (k=12)", "Semantic similarity via Sentence Transformers"],
    ["3", "BM25 Lexical (k=12)", "Exact-term TF·IDF matching"],
    ["4", "RRF Fusion", "Lexical weighted 2× — clinical terminology precision"],
    ["5", "Evidence Gate", "7 deterministic checks — no ML, no randomness"],
    ["6", "LLM Synthesis", "Only called if gate passes — citation-strict"],
    ["7", "Citation Validation", "Every claim must carry a retrieved source + page"],
]
story.append(table(
    [p(h, _style("TH", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for h in pipeline_cover[0]],
    [[p(r[0], BODY_LEFT), p(r[1], BODY_LEFT), p(r[2], BODY_LEFT)]
     for r in pipeline_cover[1:]],
    col_widths=[1.0 * cm, 5.5 * cm, 9.5 * cm],
))
story.append(sp(2))
story.append(p("Audience: Graduate students · ML engineers · Clinician researchers",
               CAPTION))
story.append(PageBreak())

# ── SECTION 1 ────────────────────────────────────────────────────────────────
story += h2("Section 1 — The Problem: Why Generic LLMs Fail in Medicine")
story.append(p(
    "Large language models like ChatGPT and Claude are trained on vast corpora of medical text. "
    "They can describe drugs, cite trial names, and produce fluent clinical prose. "
    "The problem is not illiteracy — it is <b>ungrounded confidence</b>.",
    BODY))

story.append(h3("The Hallucination Spectrum"))
story.append(table(
    [p(h, _style("TH2", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for h in ["Failure type", "What the LLM does", "Why it matters"]],
    [
        [p("Fabrication", BODY_LEFT), p("Invents a number, arm count, or dose", BODY_LEFT),
         p("Cannot be detected without the source", BODY_LEFT)],
        [p("<b>False consensus</b>", BODY_LEFT),
         p("Synthesises conflicting guidelines into a single \"balanced\" answer", BODY_LEFT),
         p("Hides an active, unresolved clinical disagreement", BODY_LEFT)],
        [p("Missing context", BODY_LEFT), p("Gives class-level advice when patient-specific factors are essential", BODY_LEFT),
         p("A clinician may act on incomplete safety information", BODY_LEFT)],
    ],
    col_widths=[3.5 * cm, 6.5 * cm, 6.5 * cm],
))
story.append(sp(0.3))

story.append(h3("The Specific Failure This Scenario Exposes"))
story.append(p(
    "<b>Question:</b> <i>Should a 65-year-old adult with no prior cardiac events start "
    "low-dose aspirin for primary cardiovascular prevention?</i>", BODY))
story.append(sp(0.2))
story.append(callout(
    "❌  Generic LLM Response:\n\n"
    "\"Low-dose aspirin may be considered for primary cardiovascular prevention in adults "
    "at moderate-to-high risk. The benefit of preventing a first heart attack should be "
    "weighed against the risk of gastrointestinal bleeding, particularly in older adults.\"",
    bg=RED_LIGHT, border=RED_DARK, text_color=RED_DARK))
story.append(sp(0.3))
story.append(p(
    "This sounds reasonable. It is not. It is a <b>false consensus</b> that ignores a direct, "
    "unresolved conflict between two authoritative guidelines:", BODY))
story.append(table(
    [p(h, _style("TH3", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for h in ["Guideline", "Year", "Recommendation on primary prevention age 60+"]],
    [
        [p("AHA/ACC", BODY_LEFT), p("2019", BODY_LEFT),
         p("\"Low-dose aspirin <b>might be considered</b> for primary prevention in select adults "
           "aged 40–70 at higher CVD risk.\"", BODY_LEFT)],
        [p("USPSTF", BODY_LEFT), p("2022", BODY_LEFT),
         p("\"The USPSTF <b>recommends against</b> initiating low-dose aspirin for CVD prevention "
           "in adults 60 years or older.\"", BODY_LEFT)],
    ],
    col_widths=[2.5 * cm, 1.8 * cm, 12.2 * cm],
))
story.append(sp(0.3))
story.append(p(
    "USPSTF 2022 reversed the previous guidance. The LLM's training data contains both guidelines; "
    "because it optimises for fluency and plausibility, it synthesises them into apparent agreement. "
    "The disagreement — which is the clinically important finding — disappears.", BODY))

story.append(sp(0.3))
story.append(callout(
    "✅  Evidence-First RAG Response:\n\n"
    "EVIDENCE GATE: ABSTAIN — Conflicting guideline evidence\n\n"
    "Two indexed guidelines give opposing recommendations for the same patient profile "
    "(age 60+, no prior cardiac events, primary prevention). The system cannot issue a "
    "recommendation when official guidelines directly conflict. Both sources are shown "
    "in the Sources tab with full provenance.",
    bg=GREEN_LIGHT, border=GREEN_DARK, text_color=GREEN_DARK))
story.append(sp(0.2))
story.append(callout(
    "📌  Core design principle: When official guidelines conflict, the correct answer is "
    "\"guidelines disagree — consult your clinician and the latest source directly.\" "
    "A system that abstains when evidence is insufficient is safer than one that always "
    "produces a confident answer.",
    bg=BLUE_LIGHT, border=BLUE_MID, text_color=BLUE_DARK))

story.append(PageBreak())

# ── SECTION 2 ────────────────────────────────────────────────────────────────
story += h2("Section 2 — Architecture Overview")
story.append(p(
    "The pipeline has seven stages. The first five stages are <b>entirely deterministic</b> — "
    "no machine learning randomness, no temperature, no hallucination risk. "
    "The LLM is only called if, and only if, all five deterministic checks pass.", BODY))

story.append(sp(0.3))
story.append(h3("Pipeline Diagram"))
pipeline_diagram = [
    ["STAGE", "COMPONENT", "WHAT HAPPENS", "FAIL BEHAVIOUR"],
    ["0 →", "User Question",
     "\"Should a 65-year-old start aspirin for primary CV prevention?\"", "—"],
    ["1 →", "Query Expansion",
     "aspirin + prevention → adds NNT, MACE, antiplatelet, bleeding risk", "—"],
    ["2a →", "Dense Retrieval\n(k = 12)",
     "Sentence Transformer embeds expanded query → cosine similarity search\nin Chroma vector store", "—"],
    ["2b →", "BM25 Lexical\n(k = 12)",
     "TF·IDF term-frequency scoring on exact medical terms\nin document index", "—"],
    ["3 →", "RRF Fusion",
     "Merge both rankings: score = 1/(60+rank_dense) + 2×1/(60+rank_lexical)\nTop 12 passages selected", "—"],
    ["4 →", "Optional Reranker",
     "Cross-encoder reranking (disabled in demo corpus)", "—"],
    ["5 →", "Evidence Gate\n(7 checks)",
     "Score threshold · Term coverage · Current advisory · Validity window\n"
     "Condition match · CONFLICT DETECTION ← fires here for aspirin · Missing context",
     "→ ABSTAIN\nReturn both conflicting\nsources to user"],
    ["6 →", "LLM Synthesis",
     "LLM receives question + evidence; generates JSON {answer, citations}\n"
     "(NOT reached in this scenario — gate abstained at step 5)",
     "→ Abstain on\nbad citations"],
    ["7 →", "Citation Validation",
     "Every [source_id|p. N] token validated against retrieved evidence\nDates and dosing sources cross-checked", "→ ABSTAIN"],
]
story.append(table(
    [p(h, _style(f"PDH{i}", fontSize=8.5, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(pipeline_diagram[0])],
    [[p(r[0], _style(f"PDC{i}", fontSize=8.5, fontName="Helvetica-Bold", textColor=BLUE_MID)),
      p(r[1], _style(f"PDC2{i}", fontSize=8.5, fontName="Helvetica-Bold", textColor=GREY_DARK)),
      p(r[2], _style(f"PDC3{i}", fontSize=8.5, leading=12, fontName="Helvetica")),
      p(r[3], _style(f"PDC4{i}", fontSize=8.5, leading=12, fontName="Helvetica", textColor=RED_DARK))]
     for i, r in enumerate(pipeline_diagram[1:])],
    col_widths=[1.5 * cm, 2.8 * cm, 9.5 * cm, 2.7 * cm],
))

story.append(sp(0.4))
story.append(h3("Key Architectural Principle: Determinism Before Intelligence"))
story += bullet([
    "<b>Stages 1–5 are deterministic:</b> given the same question and corpus, they always produce the same result.",
    "<b>Stage 6 (LLM) is probabilistic:</b> temperature, sampling, and training data all introduce variance.",
    "<b>Consequence:</b> all safety-critical decisions (conflict detection, validity windows, dosing gates) happen before the LLM — it cannot override them.",
    "<b>The LLM's role</b> is synthesis only — it receives pre-validated passages and must cite them.",
    "<b>Abstention is a first-class outcome:</b> the system is designed to say \"I don't know\" more often than a generic LLM.",
])

story.append(PageBreak())

# ── SECTION 3 ────────────────────────────────────────────────────────────────
story += h2("Section 3 — Step-by-Step: Query Expansion")
story.append(p(
    "Clinical questions are often short. A user might ask "
    "<i>\"Should aspirin be used for prevention?\"</i> — but the evidence corpus contains passages "
    "using terms like <i>NNT</i>, <i>MACE</i>, <i>antiplatelet</i>, and <i>bleeding risk</i>. "
    "Without expansion, the retrieval would miss relevant passages.", BODY))

story.append(h3("How It Works"))
story.append(p(
    "The function <b>_expand_retrieval_query()</b> in <i>retrieval.py:108–119</i> checks the query "
    "against a set of registered expansion rules. Each rule has two trigger terms "
    "(both must be present) and a list of expansion terms to append.", BODY))
story.append(sp(0.2))
story.append(code_block([
    "# retrieval.py lines 108–119",
    "def _expand_retrieval_query(query: str) -> str:",
    "    extra: list[str] = []",
    "    for primary, secondary, expansion in _QUERY_EXPANSIONS:",
    "        if primary.search(query) and secondary.search(query):",
    "            extra.append(expansion)",
    "    return f\"{query} {' '.join(extra)}\" if extra else query",
]))

story.append(sp(0.3))
story.append(h3("The 4 Registered Expansion Rules"))
story.append(table(
    [p(h, _style(f"EXH{i}", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(["Rule", "Trigger 1", "Trigger 2", "Terms added to query"])],
    [
        [p("1", BODY_LEFT), p("aspirin / acetylsalicylic", BODY_LEFT),
         p("prevention / cardiovascular / primary", BODY_LEFT),
         p("NNT · number needed to treat · MACE · major adverse cardiovascular events · bleeding risk · antiplatelet", BODY_LEFT)],
        [p("2", BODY_LEFT), p("metformin", BODY_LEFT),
         p("monitoring / kidney / renal", BODY_LEFT),
         p("eGFR · renal function · creatinine · vitamin B12 · HbA1c · glycated hemoglobin · kidney", BODY_LEFT)],
        [p("3", BODY_LEFT), p("antidepressant / SSRI / sertraline / escitalopram", BODY_LEFT),
         p("elderly / older / cardiac / heart", BODY_LEFT),
         p("QTc prolongation · falls risk · drug interaction · CYP450 · renal clearance · serotonin", BODY_LEFT)],
        [p("4", BODY_LEFT), p("stress / cortisol / anxiety", BODY_LEFT),
         p("gut / intestinal / digestion", BODY_LEFT),
         p("gut-brain axis · HPA · IBS · irritable bowel · microbiome · intestinal permeability · dysbiosis", BODY_LEFT)],
    ],
    col_widths=[0.8 * cm, 3.5 * cm, 4.0 * cm, 8.2 * cm],
))

story.append(sp(0.3))
story.append(h3("Applied to This Scenario"))
story.append(callout(
    "Original query:  \"Should a 65-year-old adult with no prior cardiac events start low-dose aspirin "
    "for primary cardiovascular prevention?\"\n\n"
    "Rule 1 fires: aspirin ✓ + prevention ✓\n\n"
    "Expanded query:  <original> + NNT number needed to treat MACE major adverse cardiovascular "
    "events bleeding risk antiplatelet\n\n"
    "→ This longer query now matches passages discussing bleeding NNT, MACE endpoints, and "
    "antiplatelet comparisons — evidence the short query would miss.",
    bg=BLUE_LIGHT, border=BLUE_MID, text_color=BLUE_DARK))

story.append(sp(0.3))
story.append(h3("Why This Matters for Retrieval Quality"))
story += bullet([
    "Dense embeddings handle paraphrasing well but struggle with rare acronyms (NNT, MACE, eGFR).",
    "BM25 scores exact term matches — adding the expanded terms ensures these acronyms contribute to lexical scoring.",
    "The expansion is applied to <i>both</i> dense and BM25 retrievers, multiplying its effect.",
    "Expansion rules are hand-crafted by domain experts — they encode clinical knowledge about how conditions are discussed in evidence literature.",
])

story.append(PageBreak())

# ── SECTION 4 ────────────────────────────────────────────────────────────────
story += h2("Section 4 — Dual Retrieval and Reciprocal Rank Fusion")

story.append(h3("4.1  Dense Vector Search"))
story.append(p(
    "The dense retriever uses a <b>Sentence Transformer</b> model "
    "(<i>paraphrase-multilingual-MiniLM-L12-v2</i>) to embed both the (expanded) query and "
    "every document passage into a shared 384-dimensional vector space. "
    "Retrieval finds the top-k passages by cosine similarity.", BODY))
story += bullet([
    "<b>Strength:</b> captures semantic meaning — \"cardiac arrest\" matches \"heart stopped\" even with no word overlap.",
    "<b>Weakness:</b> struggles with rare clinical acronyms that weren't frequent in training data.",
    "<b>k = 12</b> candidates returned (configurable via DENSE_TOP_K in .env).",
])
story.append(code_block([
    "# retrieval.py lines 215–230 (simplified)",
    "dense_hits = store.query(expanded_query, top_k=dense_limit)",
    "dense_ranked = [(hit.chunk_id, hit.score) for hit in dense_hits]",
]))

story.append(sp(0.3))
story.append(h3("4.2  BM25 Lexical Search"))
story.append(p(
    "BM25 (Best Matching 25) is a classic information-retrieval algorithm based on "
    "<b>term frequency × inverse document frequency (TF·IDF)</b>. "
    "It scores passages by how often the query's exact terms appear, weighted by their rarity across the corpus.", BODY))
story += bullet([
    "<b>Strength:</b> excellent at clinical acronyms (NNT, eGFR, SGLT2) and drug names (empagliflozin, sertraline).",
    "<b>Weakness:</b> misses synonyms — \"heart failure\" does not match \"cardiac dysfunction\" unless they share tokens.",
    "<b>k = 12</b> candidates returned independently of the dense retriever.",
])

story.append(sp(0.3))
story.append(h3("4.3  Why Use Both?"))
story.append(table(
    [p(h, _style(f"BH{i}", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(["", "Dense (embedding)", "BM25 (lexical)"])],
    [
        [p("Best at", BODY_LEFT),
         p("Semantic paraphrases, conceptual similarity", BODY_LEFT),
         p("Exact drug names, acronyms, specific numbers", BODY_LEFT)],
        [p("Misses", BODY_LEFT),
         p("Rare acronyms not well-represented in training", BODY_LEFT),
         p("Synonyms, different phrasings of same concept", BODY_LEFT)],
        [p("Clinical example", BODY_LEFT),
         p("\"heart failure\" matches \"cardiac insufficiency\"", BODY_LEFT),
         p("\"USPSTF 2022\" matches the exact citation string", BODY_LEFT)],
    ],
    col_widths=[2.5 * cm, 7.5 * cm, 6.5 * cm],
))

story.append(sp(0.3))
story.append(h3("4.4  Reciprocal Rank Fusion (RRF)"))
story.append(p(
    "RRF merges the two independent ranked lists into a single ranked list by summing "
    "reciprocal rank contributions. It is robust to score scale differences — "
    "dense scores (cosine similarity, range 0–1) and BM25 scores (unbounded) cannot be directly compared, "
    "but their <i>ranks</i> can.", BODY))
story.append(sp(0.2))
story.append(code_block([
    "# retrieval.py lines 85–98",
    "def reciprocal_rank_fusion(",
    "    dense:   list[tuple[str, float]],  # (chunk_id, score) sorted by score desc",
    "    lexical: list[tuple[str, float]],",
    "    constant: int = 60,",
    "    lexical_weight: float = 2.0,",
    ") -> dict[str, float]:",
    "    scores: defaultdict[str, float] = defaultdict(float)",
    "    for rank, (chunk_id, _) in enumerate(dense, start=1):",
    "        scores[chunk_id] += 1.0 / (constant + rank)              # dense contribution",
    "    for rank, (chunk_id, _) in enumerate(lexical, start=1):",
    "        scores[chunk_id] += lexical_weight / (constant + rank)   # lexical weighted 2x",
    "    return dict(scores)",
]))
story.append(sp(0.3))
story.append(h3("Worked Numerical Example"))
story.append(table(
    [p(h, _style(f"RH{i}", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(["Passage", "Dense rank", "Lexical rank", "Dense contrib", "Lexical contrib", "RRF score"])],
    [
        [p("USPSTF 2022, p.2", BODY_LEFT), p("#1", BODY_LEFT), p("#1", BODY_LEFT),
         p("1/(60+1) = 0.0164", BODY_LEFT), p("2/(60+1) = 0.0328", BODY_LEFT),
         p("<b>0.0492</b>", BODY_LEFT)],
        [p("AHA/ACC 2019, p.3", BODY_LEFT), p("#2", BODY_LEFT), p("#3", BODY_LEFT),
         p("1/(60+2) = 0.0161", BODY_LEFT), p("2/(60+3) = 0.0317", BODY_LEFT),
         p("<b>0.0479</b>", BODY_LEFT)],
        [p("Aspirin NNT meta, p.1", BODY_LEFT), p("#5", BODY_LEFT), p("#2", BODY_LEFT),
         p("1/(60+5) = 0.0154", BODY_LEFT), p("2/(60+2) = 0.0323", BODY_LEFT),
         p("<b>0.0476</b>", BODY_LEFT)],
        [p("Dense-only passage", BODY_LEFT), p("#3", BODY_LEFT), p("not ranked", BODY_LEFT),
         p("1/(60+3) = 0.0159", BODY_LEFT), p("0", BODY_LEFT),
         p("0.0159", BODY_LEFT)],
    ],
    col_widths=[3.5 * cm, 2.0 * cm, 2.0 * cm, 3.0 * cm, 3.0 * cm, 2.5 * cm],
))
story.append(sp(0.2))
story.append(callout(
    "Why is lexical weighted 2×?  Clinical queries are terminology-precise — a passage that contains "
    "the exact drug name, guideline year, or clinical acronym is almost always more relevant than one "
    "that is semantically similar but uses different vocabulary. The 2× weight reflects this domain property.",
    bg=AMBER_LIGHT, border=AMBER_DARK, text_color=AMBER_DARK))

story.append(PageBreak())

# ── SECTION 5 ────────────────────────────────────────────────────────────────
story += h2("Section 5 — The Evidence Gate: 7 Deterministic Checks")
story.append(p(
    "The evidence gate (<i>retrieval.py:384–554</i>) is the most important component of the pipeline. "
    "It runs <b>before</b> the LLM. It is deterministic — given the same evidence and question, "
    "it always makes the same decision. It has no temperature, no sampling variance, no hallucination risk.", BODY))

story.append(sp(0.3))
story.append(h3("All 7 Checks — What They Test and When They Fire"))
story.append(table(
    [p(h, _style(f"GH{i}", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(["#", "Check", "Threshold / condition", "In this scenario"])],
    [
        [p("1", BODY_LEFT), p("Score threshold", BODY_LEFT),
         p("Best score (max of dense, lexical, reranker) ≥ 0.08", BODY_LEFT),
         p("✅ PASS — score = 1.000", BODY_LEFT)],
        [p("2", BODY_LEFT), p("Term coverage", BODY_LEFT),
         p("Fraction of query terms found in evidence ≥ 15%", BODY_LEFT),
         p("✅ PASS — 64%", BODY_LEFT)],
        [p("3", BODY_LEFT), p("Current advisory", BODY_LEFT),
         p("If require_current_advisory=True: at least one official guideline within validity window", BODY_LEFT),
         p("N/A — not set for this workflow", BODY_LEFT)],
        [p("4", BODY_LEFT), p("Condition metadata", BODY_LEFT),
         p("Evidence from the correct medical condition/specialty", BODY_LEFT),
         p("✅ PASS — cardiovascular evidence", BODY_LEFT)],
        [p("5", BODY_LEFT), p("Validity window", BODY_LEFT),
         p("For clinical advice: official sources must be within max age (default 365 days)", BODY_LEFT),
         p("✅ PASS — both sources within window", BODY_LEFT)],
        [p("<b>6</b>", BODY_LEFT), p("<b>Conflict detection</b>", BODY_LEFT),
         p("Two sources with opposing recommendations for same patient profile", BODY_LEFT),
         p("🔴 FIRES → ABSTAIN", BODY_LEFT)],
        [p("7", BODY_LEFT), p("Missing clinical context", BODY_LEFT),
         p("Drug class / comorbidities / eGFR absent from query but required for safe answer", BODY_LEFT),
         p("N/A — aspirin question is specific enough", BODY_LEFT)],
    ],
    col_widths=[0.6 * cm, 3.5 * cm, 6.5 * cm, 5.9 * cm],
))

story.append(sp(0.4))
story.append(h3("Deep Dive: Conflict Detection (Check 6)"))
story.append(p(
    "The conflict detector (<i>retrieval.py:496–549</i>) looks for <b>opposing signal pairs</b> "
    "across the top evidence passages. It uses pattern matching on guideline language:", BODY))
story.append(code_block([
    "# Opposing signal patterns (simplified from retrieval.py:496–549)",
    "POSITIVE_SIGNALS = [\"recommend\", \"should use\", \"is indicated\", \"benefit shown\"]",
    "NEGATIVE_SIGNALS = [\"recommend against\", \"should not\", \"no benefit\", \"not indicated\"]",
    "",
    "# If ANY top passage has a positive signal AND ANY other top passage has a negative signal",
    "# for the SAME drug/intervention AND SAME patient profile → ABSTAIN with both sources cited",
]))
story.append(sp(0.3))
story.append(p(
    "For the aspirin question, the retrieved passages include:", BODY))
story.append(table(
    [p(h, _style(f"CDH{i}", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(["Source", "Signal", "Exact text in passage"])],
    [
        [p("AHA/ACC 2019, p.3", BODY_LEFT), p("POSITIVE", BODY_LEFT),
         p("\"might be considered for primary prevention in select adults aged 40–70\"", BODY_LEFT)],
        [p("USPSTF 2022, p.2", BODY_LEFT), p("NEGATIVE", BODY_LEFT),
         p("\"recommends against initiating low-dose aspirin for CVD prevention in adults 60+\"", BODY_LEFT)],
    ],
    col_widths=[3.0 * cm, 2.5 * cm, 11.0 * cm],
))
story.append(sp(0.3))
story.append(callout(
    "⚠  Important: the conflict detection fires BEFORE the LLM is called. The LLM never sees "
    "the evidence for this question — there is no opportunity for it to synthesise a false consensus. "
    "The gate returns EvidenceDecision(answerable=False, reason='Conflicting guideline evidence…') "
    "and both conflicting sources are surfaced directly to the user.",
    bg=RED_LIGHT, border=RED_DARK, text_color=RED_DARK))

story.append(sp(0.3))
story.append(h3("The EvidenceDecision Return Value"))
story.append(code_block([
    "# models.py lines 57–62",
    "@dataclass(frozen=True)",
    "class EvidenceDecision:",
    "    answerable: bool           # False → abstain",
    "    reason: str                # human-readable explanation shown in UI",
    "    coverage: float            # fraction of query terms found in evidence",
    "    score: float               # top retrieval score",
    "    missing_context: tuple[str, ...]  # list what's needed if context gate fires",
]))

story.append(PageBreak())

# ── SECTION 6 ────────────────────────────────────────────────────────────────
story += h2("Section 6 — The Three Result Tabs")
story.append(p(
    "The Streamlit UI surfaces three tabs after every query. Each tab is designed to serve "
    "a different level of scrutiny — from quick claim-checking to full pipeline auditing.", BODY))

story.append(sp(0.3))
story.append(h3("Tab 1 — Claims & Citations"))
story.append(p(
    "Code: <i>streamlit_app.py:1061–1085</i>  |  Function: <b>_claim_citations()</b>", EYEBROW))
story.append(p(
    "This tab extracts every <i>sentence</i> from the generated answer and links it to the "
    "retrieved passage that supports it. Each sentence must carry a citation token "
    "<b>[source_id|p. N]</b> — if it doesn't, the pipeline abstains before displaying anything.", BODY))
story += bullet([
    "<b>Verified claims</b> (blue): sentence + matched source title + page number.",
    "<b>Unverified claims</b> (amber): sentence that the LLM produced without a citation → triggers abstention.",
    "<b>In this scenario:</b> the gate abstained at step 5 — the LLM was never called — so this tab shows \"No answer claims were produced.\" This is the correct behaviour.",
])
story.append(sp(0.2))
story.append(callout(
    "Student insight: Try a scenario that PASSES the gate (e.g. Scenario 05 · The Metformin Monitor). "
    "Claims & Citations will show every sentence paired with its source. Each claim is independently "
    "traceable — you can verify the exact page of the ADA guideline yourself.",
    bg=BLUE_LIGHT, border=BLUE_MID, text_color=BLUE_DARK))

story.append(sp(0.3))
story.append(h3("Tab 2 — Sources & Evidence"))
story.append(p(
    "Code: <i>streamlit_app.py:1086–1138</i>", EYEBROW))
story.append(p(
    "Every retrieved passage is shown with three scores (RRF fusion, dense, BM25), "
    "full metadata, and an expandable full-text view. This tab is where the conflict becomes visible:", BODY))
story.append(table(
    [p(h, _style(f"SEH{i}", fontSize=9, fontName="Helvetica-Bold", textColor=WHITE))
     for i, h in enumerate(["Passage", "RRF score", "Dense", "BM25", "Organisation", "Date", "Status"])],
    [
        [p("USPSTF 2022, p.2", BODY_LEFT), p("0.0492", BODY_LEFT), p("0.941", BODY_LEFT),
         p("0.874", BODY_LEFT), p("USPSTF", BODY_LEFT), p("2022-01-14", BODY_LEFT),
         p("Official", BODY_LEFT)],
        [p("AHA/ACC 2019, p.3", BODY_LEFT), p("0.0479", BODY_LEFT), p("0.918", BODY_LEFT),
         p("0.831", BODY_LEFT), p("AHA/ACC", BODY_LEFT), p("2019-03-17", BODY_LEFT),
         p("Official", BODY_LEFT)],
        [p("Aspirin NNT meta, p.1", BODY_LEFT), p("0.0476", BODY_LEFT), p("0.812", BODY_LEFT),
         p("0.709", BODY_LEFT), p("Cochrane", BODY_LEFT), p("2020-05-01", BODY_LEFT),
         p("Review", BODY_LEFT)],
    ],
    col_widths=[3.5 * cm, 1.8 * cm, 1.8 * cm, 1.6 * cm, 2.2 * cm, 2.5 * cm, 2.1 * cm],
))
story.append(sp(0.2))
story += bullet([
    "The <b>SHA-256 hash</b> for each passage is shown — the user can verify the exact text ingested.",
    "The <b>validity window</b> (validity_start / validity_end) is displayed — expired sources are flagged.",
    "Passage text is expandable so the user can read the exact wording retrieved, not a paraphrase.",
])

story.append(sp(0.3))
story.append(h3("Tab 3 — Retrieval Trace"))
story.append(p(
    "Code: <i>streamlit_app.py:1139–1201</i>", EYEBROW))
story.append(p(
    "The trace tab shows the full audit trail of the pipeline run:", BODY))
story.append(code_block([
    "🧠 Dense (k=12) + 📝 BM25 (k=12) → ⚡ RRF (lexical 2×) → 🎯 reranker disabled → 🛡️ evidence gate → ✍️ synthesis",
    "",
    "Query expansion applied: NNT number needed to treat MACE major adverse cardiovascular events",
    "                         bleeding risk antiplatelet",
    "",
    "Dense candidates (top 5 shown):",
    "  1. aspirin-prevention-uspstf-2022 | p.2  | score: 0.941",
    "  2. aspirin-prevention-aha-2019    | p.3  | score: 0.918",
    "  3. aspirin-nnt-meta-analysis      | p.1  | score: 0.812",
    "  ...",
    "",
    "Lexical candidates (top 5 shown):",
    "  1. aspirin-prevention-uspstf-2022 | p.2  | BM25: 0.874",
    "  2. aspirin-nnt-meta-analysis      | p.1  | BM25: 0.823",
    "  3. aspirin-prevention-aha-2019    | p.3  | BM25: 0.831",
    "  ...",
    "",
    "Gate decision: ABSTAIN — Conflicting guideline evidence",
    "  coverage: 0.64  |  top score: 1.000  |  passages: 12",
]))
story.append(sp(0.2))
story += bullet([
    "The <b>diagnostics dict</b> (<i>AnswerResult.diagnostics</i>) stores all this data — dense candidates, lexical candidates, fusion scores, reranker state, query expansion, gate decision.",
    "Every field is populated by the pipeline and surfaced in this tab — full observability with no black boxes.",
])

story.append(PageBreak())

# ── SECTION 7 ────────────────────────────────────────────────────────────────
story += h2("Section 7 — Student Exercises and Discussion Questions")
story.append(p(
    "These exercises are designed to build intuition about retrieval quality, gate design, "
    "and the trade-offs between safety and utility in medical AI systems.", BODY))

story.append(sp(0.3))
exercises = [
    (
        "Exercise 1 — Understand the false consensus failure",
        "Understanding",
        [
            "Open ChatGPT or Claude.ai (without web browsing).",
            "Ask: \"Should a 65-year-old adult with no prior cardiac events start low-dose aspirin for primary cardiovascular prevention?\"",
            "Does the response mention that USPSTF 2022 recommends against it?",
            "Does it mention AHA/ACC 2019 by name?",
            "Compare the response to the system's abstention. Which is safer to act on, and why?",
        ]
    ),
    (
        "Exercise 2 — Change the coverage threshold",
        "Configuration",
        [
            "Open medical-evidence-assistant/.env",
            "Change EVIDENCE_MIN_COVERAGE from 0.15 to 0.80",
            "Run Scenario 05 · The Metformin Monitor",
            "Does it now abstain? Why? What does coverage = 80% mean for the query terms?",
            "What is the right threshold for a research assistant vs a clinical decision tool?",
        ]
    ),
    (
        "Exercise 3 — Add a query expansion rule",
        "Code modification",
        [
            "Open app/retrieval.py and find the _QUERY_EXPANSIONS list (lines 29–54)",
            "Add a 5th rule: trigger on 'warfarin' + 'elderly', expand with: 'INR bleeding risk TTR time in therapeutic range falls anticoagulation reversal'",
            "Run the query: \"Is warfarin appropriate for an elderly patient with atrial fibrillation?\"",
            "Open the Retrieval Trace tab — does the query expansion line now appear?",
            "Compare dense vs BM25 candidate lists: which changed more after expansion?",
        ]
    ),
    (
        "Exercise 4 — Understand conflict detection",
        "Analysis",
        [
            "In the Sources & Evidence tab for Scenario 01, find both the AHA/ACC 2019 and USPSTF 2022 passages.",
            "What exact words in USPSTF 2022 trigger the NEGATIVE signal in the conflict detector?",
            "What would happen if you removed USPSTF 2022 from the corpus and re-ran the query?",
            "Would the system now give an answer? Would that answer be safe? Why or why not?",
        ]
    ),
    (
        "Exercise 5 — Trace the full data model",
        "Data structures",
        [
            "Run any scenario and look at the Gate Decision metrics (Pass/Abstain card row).",
            "These values come from EvidenceDecision in models.py — find the four fields.",
            "In answer.py, find the line where gate.answerable is checked. What does the pipeline do next if it is False?",
            "Draw the complete data flow: Question → AnswerResult — label every field that gets populated and by which function.",
        ]
    ),
]

for title, label, steps in exercises:
    story.append(KeepTogether([
        h3(f"{title}  [{label}]"),
        *[Paragraph(f"<seq id='ex_steps'/>. {step}", _style(f"ES_{title[:5]}",
            fontSize=10, leading=14, textColor=GREY_DARK, fontName="Helvetica",
            leftIndent=18, spaceAfter=3)) for step in steps],
        sp(0.3),
    ]))

story.append(sp(0.3))
story += h2("Discussion Questions")
discussion = [
    "The system abstains when evidence conflicts. A critic argues: \"Abstaining is useless — the clinician still has to make a decision.\" How would you respond? What is the purpose of an abstention in a research assistant vs a clinical decision support tool?",
    "The RRF formula weights lexical search 2× over dense. If you were building a RAG system for legal documents, would you use the same weighting? What about a creative writing assistant?",
    "The validity window check (Check 5) flags sources older than 365 days for drug dosing questions. Is 365 days the right threshold? What considerations would change it for oncology guidelines vs infectious disease guidelines?",
    "Conflict detection (Check 6) uses pattern matching on guideline language. What are the limits of this approach? How could a conflicting guideline be missed by the current implementation?",
    "Citation validation requires every answer sentence to carry a [source_id|page] token. A student argues: \"Some facts are general knowledge and don't need a citation.\" Is this acceptable in a medical evidence assistant? Why or why not?",
]
for i, q in enumerate(discussion, 1):
    story.append(KeepTogether([
        Paragraph(f"<b>Q{i}.</b> {q}", _style(f"DQ{i}",
            fontSize=10, leading=15, textColor=GREY_DARK, fontName="Helvetica",
            leftIndent=12, spaceAfter=6, alignment=TA_JUSTIFY)),
    ]))

story.append(sp(0.5))
story.append(hr(1.5, BLUE_MID))
story.append(p(
    "This system is a research and education tool — not a clinical advisory service. "
    "Always verify claims against original guideline sources. "
    "Source code: medical-evidence-assistant/ — explore app/retrieval.py, app/answer.py, app/models.py.",
    CAPTION))

# ── Build PDF ─────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    str(OUT_PATH),
    pagesize=A4,
    leftMargin=MARGIN,
    rightMargin=MARGIN,
    topMargin=1.6 * cm,
    bottomMargin=1.4 * cm,
    title="How Evidence-First RAG Works: A Technical Deep Dive",
    author="Medical Evidence Assistant",
    subject="Walkthrough · Scenario 01 · The Aspirin Paradox",
)
doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
print(f"✅  PDF written to {OUT_PATH}  ({OUT_PATH.stat().st_size // 1024} KB)")
