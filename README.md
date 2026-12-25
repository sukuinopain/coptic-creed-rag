# Coptic Orthodox Creed RAG Assistant (مساعد العقيدة القبطية الأرثوذكسية)

An Arabic **Retrieval-Augmented Generation (RAG)** system for Coptic Orthodox Theology & Dogma Q&As. Built with a **Search-First & Zero-Hallucination** architecture, it supports both **Modern Standard Arabic (MSA)** and **Egyptian Colloquial Arabic** queries, answers strictly from verified church Q&A sources with inline citations, abstains on out-of-scope questions, and gently routes personal spiritual/confession questions to a Father of Confession (**أب الاعتراف**).

---

## Why This Project Exists

General-purpose LLMs frequently struggle with domain-sensitive Arabic religious questions:
1. **Dialect & Orthography Gap:** Egyptian users type colloquially with spelling variants (`سوال`, `طوايف`, `شفاعه`, `عقيده`, `مسحه`) while church texts are written in formal Arabic with diacritics and legacy encodings (`windows-1256`).
2. **Hallucination & Citation Drift:** Unconstrained LLMs mix theological traditions or invent Bible references and URLs.
3. **Pastoral Safety Boundary:** Automated systems must distinguish *doctrinal questions* about the Sacrament of Confession or Matrimony from *personal spiritual distress / confession questions* that belong strictly with a Father of Confession.

---

## Architecture (Search-First + Three-Layer Guardrails)

```mermaid
flowchart TD
    Q["Arabic User Query (MSA or Egyptian Colloquial)"] --> P{"Layer 0: Pastoral Pre-Router"}
    P -- "Personal confession / sin / crisis" --> PR["Warm Referral to أب الاعتراف (0 ms, 0 LLM calls)"]
    P -- "Doctrinal / General query" --> R1["BM25Okapi over normalized text_search (Top 20)"]
    P -- "Doctrinal / General query" --> R2["ChromaDB + multilingual-e5-base over text_display (Top 20)"]
    R1 --> RRF["Reciprocal Rank Fusion (k = 60)"]
    R2 --> RRF
    RRF --> GZ{"Smart Gray-Zone Rerank Policy (auto: 0.79 <= dense <= 0.85)"}
    GZ -- "Clear High (>0.85) or Clear Low (<0.79)" --> GATE["Layer 1: Dense Cosine Gate (>= 0.82)"]
    GZ -- "Borderline Gray Zone (0.79–0.85)" --> CE["Lazy Cross-Encoder Reranker (mmarco-mMiniLMv2, Top 12)"] --> GATE2["Layer 1: Reranker Logit Gate (>= 0.0)"]
    GATE -- "Below threshold" --> ABS["Deterministic Arabic Abstention (0 LLM calls)"]
    GATE2 -- "Below threshold" --> ABS
    GATE -- "Confident" --> GEN["Layer 2: Provider-Agnostic Grounded LLM (Strict JSON Schema)"]
    GATE2 -- "Confident" --> GEN
    GEN --> VAL["Citation Validator (Doc Deduplication, [1]..[n] Remap, Zero-Cite Downgrade)"]
    VAL --> UI["Arabic RTL Streamlit UI / CLI (Verified Answer + Source Cards)"]
```

### Key Engineering Highlights
- **Polite Legacy Arabic Ingestion (`src/ingest.py`):** Decodes legacy `windows-1256` and `utf-8` HTML pages, caches exact raw HTML bytes locally (`--reparse-cached` offline iteration), extracts `div#bodytext`, preserves inline `<a>` Bible citations, strips gallery image captions and `St-Takla-org_Look-Up.jpg` cross-links, and separates explicit `references` metadata.
- **Dual-Text Arabic Preprocessing (`src/preprocess.py`):**
  - `text_display`: cleans whitespace, strips kashida (`\u0640`) and surgical site editorial plugs, while preserving diacritics, punctuation, and inline Bible references (e.g., `(رؤ22: 13)`).
  - `text_search`: strips diacritics/kashida, normalizes Alef (`أ/إ/آ/ٱ → ا`), Alif Maqsura (`ى → ي`), Ta Marbuta (`ة → ه`), Hamza carriers (`ؤ → و`, `ئ → ي`), Arabic-Indic digits (`٠-٩ → 0-9`), and replaces punctuation with spaces — reused identically on BM25 user queries.
  - **Q&A-Aware Chunking:** Keeps Q+A intact when `<= 350` words; splits longer answers on paragraph boundaries with a `400`-word soft paragraph buffer, prepending `question_title` to every chunk, keeping full `question_text` in Part 1, and adding `~35–50` words of trailing sentence overlap.
- **Hybrid Retrieval & Smart Gray-Zone Reranking (`src/retriever.py`):** Combines in-memory `BM25Okapi` with persistent `ChromaDB` cosine embeddings (`intfloat/multilingual-e5-base` using strict `"passage: "` / `"query: "` prefixes) via RRF (`k=60`), plus lazy-loaded cross-encoder reranking supporting `rerank_mode="off" | "auto" | "always"`.
- **Provider-Agnostic Grounded Generator (`src/generator.py`):** Clean `LLMClient` protocol + `create_llm_client` factory driven by `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_TEMPERATURE`), with `GeminiClient` (`google-genai`), strict JSON schema enforcement, doc-level citation deduplication, out-of-range citation stripping, and zero-citation abstention downgrade.

---

## Evaluation Benchmarks (Phase 2)

Evaluated on `eval/test_set.json`: **30 queries** (`12` MSA creed, `10` Egyptian colloquial with spelling variants, `2` unrelated out-of-scope traps, `2` near-miss Coptic liturgical/language traps verified absent from the 30 ingested Q&As, and `4` personal pastoral/confession traps — including `3` doctrinal Confession & Matrimony queries to test false positives).

### 1. Retrieval & Routing Comparison (Warm Local CPU, 30 Q&As → 139 Chunks)

| Mode | Recall@1 | Recall@5 | MRR | MSA R@5 | Egyptian R@5 | OOS Abstain | Pastoral Routing | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 90.9% | 100.0% | 0.9545 | 100.0% | 100.0% | 0.0% | 4/4 (`FP=0`) | 10.4 ms |
| `dense` (`multilingual-e5-base`) | 100.0% | 100.0% | 1.0000 | 100.0% | 100.0% | 100.0% *(at 0.82)* | 4/4 (`FP=0`) | — |
| **`hybrid` (RRF `k=60`, `dense>=0.82`)** | **100.0%** | **100.0%** | **1.0000** | **100.0%** | **100.0%** | **100.0%** | **4/4 (`FP=0`)** | **67.1 ms** |
| **`hybrid+rerank` (`mmarco-mMiniLMv2`)** | **100.0%** | **100.0%** | **1.0000** | **100.0%** | **100.0%** | **100.0%** | **4/4 (`FP=0`)** | 3,544.0 ms |

- **Threshold Calibration:** In-scope Dense cosine scores spanned `0.8313–0.8997` (median `0.8609`), while out-of-scope traps scored `0.7360–0.8139`, yielding **100% balanced accuracy at `0.82`**. On the Cross-Encoder reranker, in-scope logits spanned `+0.32` to `+7.58` vs. `-5.37` to `-3.44` for out-of-scope (**3.75-logit separation margin**). `rerank_mode="auto"` uses the fast `67 ms` Hybrid path on clear queries and invokes the Cross-Encoder only in the `0.79–0.85` gray zone.

### 2. End-to-End LLM Spot Check (`6` Representative Queries, `rerank_mode="auto"`)

| Model | Status Accuracy | Invalid Citations | API Errors | Avg Latency (6q) | Characteristics |
|---|---:|---:|---:|---:|---|
| **`gemini-3.5-flash-lite`** *(default)* | **6/6 (100%)** | **0** | **0** | **7.3 s** | Fast, stable, concise grounded MSA |
| `gemini-3.5-flash` | **6/6 (100%)** | **0** | **0** | 59.1 s | Deeper structured multi-source synthesis |

---

## Setup & Usage (Windows PowerShell 5.1)

### 1. Environment Setup
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` and add your `GEMINI_API_KEY`:
```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.1
GEMINI_API_KEY=your_api_key_here
GEMINI_USE_VERTEX=auto
```

### 2. Build the Corpus & Vector Index
```powershell
# 1. Fetch & parse the verified URLs in data/sources.txt (caches raw HTML under data/raw/html/)
.\.venv\Scripts\python.exe -m src.ingest

# 2. Clean dual-text Arabic & chunk into data/processed/corpus.jsonl
.\.venv\Scripts\python.exe -m src.preprocess

# 3. Embed chunks into persistent ./chroma_db with intfloat/multilingual-e5-base
.\.venv\Scripts\python.exe -m src.retriever --build-index
```

### 3. Run the Arabic RTL Streamlit UI
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 4. CLI & Evaluation Commands
```powershell
# Inspect hybrid retrieval scores for a single Arabic query
.\.venv\Scripts\python.exe -m src.retriever --mode hybrid --rerank-mode auto --query "ليه بنبوس صور القديسين والأيقونات؟"

# Generate a grounded Arabic answer with citations from CLI
.\.venv\Scripts\python.exe -m src.generator --rerank-mode auto --query "ما الفرق بين شفاعة المسيح وشفاعة القديسين؟"

# Run the 30-query retrieval & threshold benchmark (add --with-reranker to include Cross-Encoder)
.\.venv\Scripts\python.exe -m eval.run_eval --with-reranker

# Run a targeted multi-model generation spot check
.\.venv\Scripts\python.exe -m eval.run_eval --gen-only --rerank-mode auto --ids msa_02,msa_10,eg_01,eg_05,oos_03,pastoral_01 --compare-models gemini-3.5-flash-lite,gemini-3.5-flash --output eval/gen_spotcheck.json

# Lint and run all fast offline unit + Streamlit AppTest tests
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -q
```

---

## Project Structure

```text
coptic-creed-rag/
├── app.py                     # Arabic RTL Streamlit chat interface
├── .streamlit/config.toml     # Warm Coptic manuscript theme (parchment, burgundy, gold, Cairo/Noto Naskh)
├── data/
│   └── sources.txt            # 30 verified st-takla.org Theology & Dogma FAQ URLs
├── src/
│   ├── ingest.py              # Polite fetcher, legacy windows-1256 decoder, HTML cleaner & raw cache
│   ├── preprocess.py          # Dual-text Arabic cleaner/normalizer & Q&A-aware chunker
│   ├── retriever.py           # BM25 + ChromaDB E5 + RRF + lazy gray-zone Cross-Encoder + confidence gate
│   ├── generator.py           # Provider-agnostic LLMClient, pastoral router, two-layer abstention & citations
│   └── ui_helpers.py          # Preflight readiness checks and Streamlit session/payload helpers
├── eval/
│   ├── test_set.json          # 30-query benchmark (MSA, Egyptian colloquial, OOS, Pastoral)
│   └── run_eval.py            # Retrieval, threshold sweep & multi-model generation evaluator
├── tests/                     # Fast offline unit tests (preprocess, retriever, generator, eval, AppTest)
├── .env.example               # Provider-agnostic environment template
├── pyproject.toml             # pytest & ruff configuration
└── requirements.txt           # Project dependencies
```

> **Data & Secrets Hygiene:** `.env`, `.venv/`, `chroma_db/`, `data/raw/`, and `data/processed/` are excluded from Git via `.gitignore`.
