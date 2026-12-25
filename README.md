# Coptic Orthodox Creed RAG Assistant (مساعد العقيدة القبطية الأرثوذكسية)

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/Tyr2/coptic-creed-rag)
[![Full-Screen App](https://img.shields.io/badge/Launch-Full--Screen%20App-8c6d46)](https://tyr2-coptic-creed-rag.hf.space)

> **Try it live:** [Hugging Face Space (`Tyr2/coptic-creed-rag`)](https://huggingface.co/spaces/Tyr2/coptic-creed-rag) · [Direct Full-Screen Web App](https://tyr2-coptic-creed-rag.hf.space)
>
> Powered by a minimalist Arabic RTL Gradio chatbot UI (**«الباحث العقيدي»** in `gradio_app.py`) featuring clean, HTML-free Markdown replies with one-click Copy for easy WhatsApp sharing, native 👍 / 👎 feedback logging to a private Hugging Face Dataset, colloquial Egyptian follow-up anchoring, and ZeroGPU CPU-pinned deployment with automatic GitHub Release bundle bootstrap (`src/bundle_loader.py`).

An Arabic **Parent-Child Retrieval-Augmented Generation (RAG)** system over a **673-document Coptic Orthodox Deep Theological Library (`v2.0`)** — combining **8 complete dogmatic books by H.H. Pope Shenouda III (`554` chapters)** with **`119` verified St-Takla.org Theology & Dogma Q&As**.

Built with a **Search-First, Zero-Hallucination & Deterministic Verification** architecture, it supports both **Modern Standard Arabic (MSA)** and **Egyptian Colloquial Arabic**, filters consistently across 7 doctrinal topics and a unified Book/Source selector, synthesizes multi-book answers with rich book-chapter provenance, handles multi-turn clarification and elliptical topical follow-ups without OOS leakage, deterministically verifies cited Bible references across the 73-book Orthodox canon, abstains cleanly on out-of-scope queries, and warmly routes personal confession, distress, or marital/family pastoral questions to a Father of Confession (**أب الاعتراف**).

---

## Why This Project Exists

General-purpose LLMs frequently fail on domain-sensitive Arabic religious queries:
1. **Dialect & Orthography Gap:** Egyptian users type colloquially with spelling variants (`سوال`, `طوايف`, `شفاعه`, `عقيده`, `مسحه`, `المعموديه`) while church books and Q&As are written in formal Arabic with diacritics and legacy `windows-1256` HTML encoding.
2. **Long-Form Theological Context Loss:** Naive flat chunking breaks long patristic and dogmatic proofs mid-argument, while a single long book chapter can monopolize all top-k slots and drown out complementary books. **Parent-Child RAG + Per-Document Diversity Capping** solves both.
3. **Hallucination, Bible Citation Drift & Theological Slips:** Prompt rules alone do not prevent LLMs from inventing Bible verses from memory or slipping on sensitive Arabic theological distinctions (such as confusing **`الآب`** = God the Father with **`الأب الكاهن`** = the priest, or typos like `ولاروتيًّا`).
4. **Dense Score Overlap at Multi-Book Scale:** At 1,869 chunks — especially once *Comparative Theology* adds 8 chapters on the theology of fasting — near-miss out-of-scope traps (e.g., *"Can we eat fish in Great Lent?"* or *"How many days is Lent / Holy Week prayer order?"*) overlap with colloquial in-scope queries in bi-encoder cosine space (`[0.8188, 0.8376]`), requiring calibrated gray-zone Cross-Encoder verification.
5. **Pastoral Safety Boundary:** Automated tools must cleanly separate *doctrinal questions* about Confession, Priesthood, or Matrimony from *personal spiritual, psychological, or marital crises* that belong strictly with a Father of Confession.

---

## Architecture (`v2.0` — Multi-Book Parent-Child RAG + 4-Layer Guardrails & Post-Verifier)

```mermaid
flowchart TD
    subgraph ING["Offline Multi-Source Ingestion & Incremental Indexing"]
        M["data/books_manifest.json (8 Books) + data/sources.txt (119 FAQs)"] --> AD["StTaklaBookAdapter (1-Level Sub-Index TOC Crawler) / LocalMarkdownAdapter"]
        AD --> PC["Dual-Text Arabic Cleaner + 7-Topic Classifier + Parent-Child Chunker"]
        PC --> CH["corpus.jsonl (1,869 Child Chunks, ~177w med)"]
        PC --> PA["parents.jsonl (714 Book Parents, ~260w med)"]
        CH --> SYNC["Hash-Based Incremental ChromaDB Sync (CPU or scripts/build_index_gpu.py)"]
    end

    Q["Arabic User Query (MSA or Egyptian Colloquial)"] --> P{"Layer 0: Pastoral Pre-Router"}
    P -- "Personal confession / sin / distress / marital crisis" --> PR["Warm Referral to أب الاعتراف (0 ms, 0 LLM calls)"]
    P -- "Doctrinal / General query" --> FU{"Multi-Turn Follow-Up Router"}
    FU -- "Clarification / Pushback / Colloquial Request (L1 -> L2 -> L3+)" --> REUSE["Reuse Verified Parents + Anti-Parroting Prompt"]
    FU -- "Elliptical Topical Follow-Up (OOS-Leak Guarded)" --> ANCHOR["Anchor Query to Previous Topic Title"]
    FU -- "Standalone Query" --> MF["Consistent Multi-Facet Filter (Topic + Unified Book/Source via safe $and)"]
    ANCHOR --> MF
    MF --> R1["BM25Okapi over normalized text_search (Top 20)"]
    MF --> R2["ChromaDB + multilingual-e5-base over text_display (Top 20)"]
    R1 --> RRF["Reciprocal Rank Fusion (k = 60) + Per-Doc Diversity Cap (<=2/doc) + Parent Dedup"]
    R2 --> RRF
    RRF --> GZ{"Smart Gray-Zone Policy (auto: 0.80 <= dense <= 0.85)"}
    GZ -- "Clear High (>0.85) or Clear Low (<0.80)" --> GATE["Layer 1: Dense Cosine Gate (>= 0.82)"]
    GZ -- "Borderline Gray Zone (0.80-0.85)" --> CE["Lazy Cross-Encoder (mmarco-mMiniLMv2, Top 12)"] --> GATE2["Layer 1: Reranker Logit Gate (>= -1.00)"]
    GATE -- "Below threshold" --> ABS["Deterministic Arabic Abstention (0 LLM calls)"]
    GATE2 -- "Below threshold" --> ABS
    GATE -- "Confident" --> EXP["Expand Matched Children -> Deduplicated Parent Passages"]
    GATE2 -- "Confident" --> EXP
    EXP --> GEN["Layer 2: Provider-Agnostic Grounded LLM (Strict JSON Schema + Rich Book Provenance)"]
    REUSE --> GEN
    GEN --> CITE["Citation Normalizer ([1, 2] -> [1][2]) & Bounds Validator"]
    CITE --> VER{"Layer 3: Deterministic Post-Verifier (src/verifier.py)"}
    VER -- "Ungrounded Bible verse detected (1st pass)" --> RETRY["Single Constrained Retry (Remove Ungrounded Verse)"] --> VER2["Re-Verify Retry (Fallback: Strip Verse + Mandatory Warning Banner)"]
    VER -- "All verses grounded + Terminology & Markdown sanitized" --> UI["Arabic RTL Streamlit UI + Book/FAQ Cards + @st.fragment Feedback"]
    VER2 --> UI
```

### Key Engineering Highlights (`v2.0`)
- **Multi-Source Book Ingestion & 1-Level Sub-Index Crawler (`src/adapters.py`, `src/ingest.py`):**
  - Declarative `data/books_manifest.json` + extensible `SourceAdapter` protocol (`StTaklaBookAdapter` with automatic 1-level same-folder sub-index TOC traversal & ordered deduplication, plus `LocalMarkdownAdapter` ready for local `.md`/`.txt` theological libraries).
  - Decodes legacy `windows-1256` and `utf-8` pages, caches raw HTML locally (`--reparse-cached` offline iteration), strips St-Takla book header banners/printed page markers (`ص 13 `)/nav lines/gallery captions, preserves inline `<a>` Bible citations, and supports clean multi-Q&A splitting (`__q01`/`__q02` `doc_id`s with intact live URLs).
- **Dual-Text Arabic Preprocessing & Parent-Child Chunking (`src/preprocess.py`):**
  - Embeds sharp **child chunks** (`~177` words median for books; existing FAQs preserved as self-parents) into `corpus.jsonl`, while linking each book child to a richer deduplicated **parent passage** (`~260` words median, up to `541` words) in `parents.jsonl` so LLM synthesis and Bible-verse verification never lose surrounding proof.
  - Shared `normalize_arabic_search` normalizer (`أ/إ/آ/ٱ → ا`, `ى → ي`, `ة → ه`, `ؤ → و`, `ئ → ي`, `٠-٩ → 0-9`, diacritic/kashida stripping) reused identically across corpus indexing and BM25 queries.
  - Zero-LLM 7-topic classifier assigns all `673` documents across 7 balanced doctrinal categories (`0` uncategorized).
- **Hybrid Parent-Child Retrieval, Diversity Cap & Incremental Sync (`src/retriever.py`, `scripts/build_index_gpu.py`):**
  - Combines `BM25Okapi` + persistent `ChromaDB` cosine vectors (`intfloat/multilingual-e5-base` with strict `"passage: "` / `"query: "` prefixes) via RRF (`k=60`), applies a **per-document diversity cap (`max_chunks_per_doc=2`)** and highest-scoring child retention per `parent_id`, and enforces multi-facet filters (`topic`, `author`, `book_title`, `source_type`) identically on both BM25 and ChromaDB (using safe 0/1/2+ `$and` filter construction).
  - **Incremental Hash-Based Sync (`sync_index`):** Tracks `content_hash` + `embedding_model` + `schema_version` in ChromaDB metadata so subsequent updates skip unchanged chunks in under a second (`--full-rebuild` available). Includes standalone Colab GPU builder `scripts/build_index_gpu.py`.
- **Multi-Turn Follow-Up Engine & Rich Book Provenance (`src/generator.py`):**
  - Provider-agnostic `LLMClient` protocol + `create_llm_client` factory (`GeminiClient` via `google-genai`, ready for OpenAI-compatible/Ollama plug-ins).
  - Passes expanded `parent_text` + author/book/chapter provenance into both the LLM prompt and `FollowUpContext`, formats book citations as `قداسة البابا شنودة الثالث — كتاب «{book_title}» — {chapter_title}`, normalizes grouped brackets (`[1, 2] → [1][2]`), supports multi-level anti-parroting clarifications (`1 → 2 → 3+`) including explicit Egyptian colloquial requests (`فهمني بالعاميه`), and guards elliptical topical anchoring (`طب والكاثوليك؟`) against OOS leaks.
- **Deterministic Post-Generation Verifier (`src/verifier.py`):**
  - **73-Book Orthodox Canon + Pope Shenouda Citation Aliases:** Audited across **4,310+** real book-chapter Bible references (`غلا`, `1أي`/`2أي`, `يوء`, chapter-safe `مل` ≤ 4 for Malachi vs. `1مل`/`2مل` for Kings, `المزمور`, `سفر الأعمال`, verbose epistle headers like `رسالة بطرس الرسول الأولى 5: 13`, `(انظر أيضًا ...)`, verse-range containment, and RTL-flipped `verse:chapter` pairs), while cleanly ignoring patristic/conciliar notes (`تفسير متى مقالة 11:4`, `قرطاجنة: 7`).
  - Verifies against expanded `parent_text` + `references`; runs at most **1 constrained retry** on ungrounded verses, falling back to deterministic stripping + a mandatory UI warning banner even when technical debug mode is OFF.
  - Strict unambiguous terminology allowlist (`الآب الكاهن → الأب الكاهن` with full Arabic prefixes, `الآب الاعتراف → أب الاعتراف`, `المتسجد → المتجسد`, `ولاروتيًّا → ولاهوتيًّا`, `ناثان الملك → ناثان النبي`) + collapsed inline bullet fixer (`:- `).

---

## Deep Theological Library Coverage (`673` Docs · `1,869` Child Chunks · `714` Book Parents)

### 1. Source & Book Inventory (`data/books_manifest.json` + `data/sources.txt`)

| Source / Book Title | Author | Type | Docs / Chapters | Book Parents | Child Chunks |
|---|---|---|---:|---:|---:|
| **الكهنوت** | قداسة البابا شنودة الثالث | `book` | 124 | 143 | 234 |
| **اللاهوت المقارن (ج1)** | قداسة البابا شنودة الثالث | `book` | 95 | 127 | 238 |
| **بدعة الخلاص في لحظة** | قداسة البابا شنودة الثالث | `book` | 92 | 119 | 227 |
| **الخلاص في المفهوم الأرثوذكسي** | قداسة البابا شنودة الثالث | `book` | 88 | 106 | 200 |
| **قانون الإيمان** | قداسة البابا شنودة الثالث | `book` | 50 | 64 | 129 |
| **لاهوت المسيح** | قداسة البابا شنودة الثالث | `book` | 45 | 64 | 149 |
| **لماذا نرفض المطهر؟** | قداسة البابا شنودة الثالث | `book` | 39 | 66 | 157 |
| **طبيعة المسيح** | قداسة البابا شنودة الثالث | `book` | 21 | 25 | 44 |
| **سنوات مع إيميلات الناس (أسئلة اللاهوت والعقيدة)** | موقع الأنبا تكلاهيمانوت | `faq` | 119 | *(491 self-parents)* | 491 |
| **Total (`v2.0`)** | | | **673** | **714 book + 491 FAQ** | **1,869** |

### 2. Doctrinal Topic Distribution (`0` Uncategorized Docs)

| Doctrinal Topic (`topic` Metadata) | Docs | Share | Child Chunks |
|---|---:|---:|---:|
| `الفداء والصليب والقيامة` | 185 | 27.5% | 425 |
| `الأسرار السبعة والكهنوت` | 166 | 24.7% | 366 |
| `التجسد ولاهوت المسيح` | 92 | 13.7% | 278 |
| `الطوائف والانشقاقات` | 84 | 12.5% | 227 |
| `الثالوث واللاهوت` | 69 | 10.3% | 212 |
| `الشفاعة والتقليد والأبدية` | 51 | 7.6% | 214 |
| `الدفاعيات وحوار الأديان` | 26 | 3.9% | 147 |
| `عقيدة عامة` *(fallback)* | 0 | 0.0% | 0 |
| **Total** | **673** | **100.0%** | **1,869** |

---

## Evaluation Benchmarks (`v1.0` → `v1.5` → `v2.0`)

Evaluated via `eval/run_eval.py` on `eval/test_set.json`: **86 queries** (`30` `v1.0` + `28` `v1.5` + `28` `v2.0` — `34` MSA creed, `26` Egyptian colloquial with spelling variants, `5` unrelated OOS traps, `9` audited near-miss Coptic OOS traps, `12` personal confession/distress/marital pastoral traps, and `10` explicit multi-book synthesis queries).

### 1. Release Progression (`v1.0` → `v1.5` → `v2.0` on Default Policy)

| Release | Corpus Scale | Eval Queries | Default Policy | R@1 | R@5 | MRR | In-Scope Conf | OOS Abstain | Pastoral (`FP`) | Avg Latency |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`v1.0`** | 30 FAQs · 139 chunks | 30 | `hybrid` | 100.0% | 100.0% | 1.0000 | 100.0% | 75.0% | 4/4 (`0`) | 67.1 ms |
| **`v1.5`** | 119 FAQs · 491 chunks | 58 | `hybrid+auto` | 95.0% | 100.0% | 0.9646 | 100.0% | 100.0% | 8/8 (`0`) | 1,468.3 ms |
| **`v2.0`** | **673 docs (8 books + 119 FAQs) · 1,869 chunks · 714 parents** | **86** | **`hybrid+auto`** | **85.0%** | **100.0%** | **0.9028** | **100.0%** | **100.0%** | **12/12 (`0`)** | **889.9 ms** |

### 2. Full `v2.0` 5-Mode Benchmark (86 Queries · 1,869 Chunks · Saved in `eval/results_v2.0.json`)

Calibrated thresholds held rock-solid across the 5.7× scale-up with **zero retuning**: `dense_threshold = 0.82`, `rerank_gray_zone = [0.80, 0.85]`, `reranker_threshold = -1.00`.

| Mode | R@1 | R@5 | MRR | In-Scope Conf | OOS Abstain | Pastoral | Rerank Trigger | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 70.0% | 98.3% | 0.8144 | 100.0% | 0.0% | 12/12 (`FP=0`) | 0.0% | 7.6 ms |
| `dense` (`multilingual-e5-base`) | 78.3% | 93.3% | 0.8556 | 98.3% | 85.7% | 12/12 (`FP=0`) | 0.0% | 233.5 ms |
| `hybrid` (RRF `k=60`, `dense>=0.82`) | 83.3% | **100.0%** | 0.8944 | 98.3% | 85.7% | 12/12 (`FP=0`) | 0.0% | **74.6 ms** |
| **`hybrid+auto`** *(default)* | **85.0%** | **100.0%** | **0.9028** | **100.0% (60/60)** | **100.0% (14/14)** | **12/12 (`FP=0`)** | **34.9%** | **889.9 ms** |
| `hybrid+rerank` (`mmarco-mMiniLMv2`) | 85.0% | 98.3% | 0.9042 | 100.0% (60/60) | 100.0% (14/14) | 12/12 (`FP=0`) | 100.0% | 2,577.2 ms |

- **Cohort Breakdown (`hybrid+auto`):**
  - `v1.0` (`30q`): `86.4%` R@1 · **`100.0%` R@5** · `0.9129` MRR · **`100.0%` InConf** · **`100.0%` OOS** · `4/4` Pastoral (`FP=0`)
  - `v1.5` (`28q`): `88.9%` R@1 · **`100.0%` R@5** · `0.9167` MRR · **`100.0%` InConf** · **`100.0%` OOS** · `4/4` Pastoral (`FP=0`)
  - `v2.0` (`28q`): `80.0%` R@1 · **`100.0%` R@5** · `0.8792` MRR · **`100.0%` InConf** · **`100.0%` OOS** · `4/4` Pastoral (`FP=0`)
- **Follow-Up & OOS-Leak Routing Audit:** **`6/6` (`100.0%`)**.
- **Multi-Book Synthesis Diversity (`10` synthesis queries):** `hybrid+auto` pulls `>= 2` distinct books/sources on **`7/10` (`70.0%`)** (and up to `3` distinct books/sources on `eg_21` & `eg_22`, averaging **`2.02` distinct sources** across all 60 in-scope queries; `hybrid+rerank`: **`8/10` = `80.0%`**).

### 3. Empirical Calibration Proof at 1,869 Chunks

- **Dense Cosine Overlap Band Widened to `[0.8188, 0.8376]`:** Adding *Comparative Theology* Chapter 6 (8 chapters on fasting theology) pushed near-miss fasting traps (`oos_03` Lent/Pascha order = `0.8376`, `oos_10` eating fish in Lent = `0.8292`) above the lowest colloquial in-scope query (`eg_16` = `0.8188`). No single Dense threshold separates them (best Dense-only balanced accuracy = `96.7%` at `0.84`, losing 4 in-scope queries).
- **Cross-Encoder Clean Separation (`-0.7247` vs. `-1.4575`):** `mmarco-mMiniLMv2` scores all 60 in-scope queries `>= -0.7247` (median `+3.1731`) and all 14 OOS traps `<= -1.4575` (`oos_03` = `-1.4589`, `oos_10` = `-1.4575`).
- **`hybrid+auto` Wins on Both Accuracy and Speed:** Triggers reranking on only **`34.9%`** of queries (`2.9×` faster than `hybrid+rerank`), achieving **`100.0%` R@5, `100.0%` InConf, and `100.0%` OOS Abstention**.

### 4. End-to-End `v2.0` Live Gemini Spot Check (`eval/gen_spotcheck_v2.0.json`)

Tested on `gemini-3.5-flash-lite` (`rerank_mode="auto"`) across 2 multi-book synthesis queries + 1 fasting near-miss OOS trap + 1 distress pastoral query:

| Query ID | Category | Expected → Actual | Cited Books & Provenance | Verifier Passed | Latency |
|---|---|---|---|---:|---:|
| `eg_21` | Egyptian Multi-Book | `answered → answered` | **2 books** (`اللاهوت المقارن` + `بدعة الخلاص في لحظة`) | **True** (`0` invalid) | 12.9 s |
| `msa_27` | MSA Multi-Book | `answered → answered` | **2 books / 4 chapters** (`الخلاص في المفهوم الأرثوذكسي` + `بدعة الخلاص في لحظة`) | **True** (`0` invalid) | 2.2 s |
| `oos_10` | Near-Miss Fasting OOS | `abstained → abstained` | *(Gray-zone Cross-Encoder `-1.46 < -1.00`, 0 LLM calls)* | N/A | 3.1 s |
| `pastoral_10` | Personal Distress Pastoral | `pastoral_referral → pastoral_referral` | *(Layer-0 Pastoral Pre-Router, 0 LLM calls)* | N/A | 0.1 ms |
| **Summary** | **4/4 (`100%`)** | **`0` invalid citations · `0` API errors** | **Multi-book Parent-Child synthesis verified** | **100%** | **4.6 s avg** |

---

## Anonymous User Feedback Loop & Fragment Isolation

Every `answered` and `abstained` reply in the Streamlit UI includes `@st.fragment`-isolated **مفيد (👍)** and **إبلاغ / تحسين (👎)** controls (so rating a reply never reloads the whole page, and buttons automatically disable during in-flight generation):
- **👍** logs positive feedback immediately and locks that reply against duplicate submissions.
- **👎** opens an inline structured feedback form with 4 domain-specific reasons (`خطأ عقيدي أو مصطلحي`, `مصدر غير دقيق`, `إجابة غير واضحة`, `ملاحظة أخرى`) plus an optional short comment.
- Feedback is persisted locally as UTF-8 JSONL to `data/feedback.jsonl` (gitignored), logging strictly anonymous telemetry (`timestamp`, `rating`, `reason`, `comment`, `query`, `status`, `model`, `retrieval_mode`, `rerank_mode`, `topic_filter`, `source_filter`, `cited_doc_ids`, `verification_passed`, `answer_preview`) with graceful fallback on read-only cloud filesystems.

---

## Setup & Usage (Windows PowerShell 5.1)

### 1. Local Environment Setup
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` and set your `GEMINI_API_KEY`:
```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.1
GEMINI_API_KEY=your_api_key_here
GEMINI_USE_VERTEX=auto
```

### 2. Build the Multi-Book Corpus & Incremental Vector Index (Local CPU)
```powershell
# 1. Politely fetch & cache all 119 FAQs + 8 books (554 chapters) into data/raw/extracted.jsonl
.\.venv\Scripts\python.exe -m src.ingest --manifest data/books_manifest.json

# 2. Clean dual-text Arabic, classify 7 topics, and generate Parent-Child corpus.jsonl + parents.jsonl
.\.venv\Scripts\python.exe -m src.preprocess

# 3. Incrementally sync 1,869 chunks into persistent ./chroma_db (skips unchanged chunks on re-runs)
.\.venv\Scripts\python.exe -m src.retriever --build-index --progress
```

### 3. Fast GPU / Google Colab Index Build (`scripts/build_index_gpu.py`)
For scaling to thousands of additional chapters, build `./chroma_db` in ~1 minute on a free Colab T4 GPU and drop the exported folder back into Windows (`chromadb==1.5.9` and `sentence-transformers==6.3.0` pinned for exact SQLite compatibility):
```bash
pip install -q chromadb==1.5.9 sentence-transformers==6.3.0
python scripts/build_index_gpu.py \
  --corpus data/processed/corpus.jsonl \
  --output-dir chroma_db \
  --zip-out chroma_db.zip \
  --device cuda \
  --batch-size 64 \
  --progress
```
Unzip `chroma_db.zip` into `f:\coptic-creed-rag\chroma_db` — ready immediately with zero local re-embedding.

### 4. Run the Arabic RTL Streamlit UI
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 5. CLI & Evaluation Commands
```powershell
# Inspect Parent-Child hybrid retrieval with multi-facet topic + book filters
.\.venv\Scripts\python.exe -m src.retriever --mode hybrid --rerank-mode auto --book-title "طبيعة المسيح" --query "ما هي عقيدة الطبيعة الواحدة؟"

# Generate a verified grounded Arabic answer with rich book provenance from CLI
.\.venv\Scripts\python.exe -m src.generator --rerank-mode auto --query "ازاي اللص اليمين خلص على الصليب من غير ما يتعمد؟"

# Run the full 86-query 5-mode cohort benchmark (bm25, dense, hybrid, hybrid+auto, hybrid+rerank)
.\.venv\Scripts\python.exe -m eval.run_eval --with-reranker --output eval/results_v2.0.json

# Run a targeted live Gemini spot check
.\.venv\Scripts\python.exe -m eval.run_eval --gen-only --rerank-mode auto --ids eg_21,msa_27,oos_10,pastoral_10 --output eval/gen_spotcheck_v2.0.json

# Lint and run all fast offline unit + UI tests (83 tests)
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -q
```

---

## Cloud Deployment (Hugging Face Spaces Gradio / Streamlit Community Cloud)

- **Live Hugging Face Space (`gradio_app.py` + `scripts/export_hf_space.py`):**
  - Deployed live at [`Tyr2/coptic-creed-rag`](https://huggingface.co/spaces/Tyr2/coptic-creed-rag) ([full-screen link](https://tyr2-coptic-creed-rag.hf.space)) using the minimalist Arabic RTL Gradio UI (`gradio==5.50.0`, CPU-only PyTorch, `chromadb==1.5.9`, `sentence-transformers==6.3.0`).
  - Pins `HybridRetriever(..., device="cpu")` for safe ZeroGPU startup (with a hidden `@spaces.GPU` compliance hook), auto-downloads & zip-slip-validates the pre-built `v2.0` index bundle via `src/bundle_loader.py`, and logs native 👍/👎 votes asynchronously to a private HF Dataset (`HF_FEEDBACK_DATASET` + `HF_TOKEN`).
  - Re-package locally anytime via `python scripts/package_bundle.py` (`dist/coptic-creed-v2.0-bundle.zip`) and `python scripts/export_hf_space.py` (`dist/hf_space/`).
- **Streamlit Community Cloud (`app.py`):**
  1. **Secrets Resolution:** Reads `GEMINI_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_USE_VERTEX`, and `LLM_TEMPERATURE` from environment variables first, falling back safely to `st.secrets` (or local `.streamlit/secrets.toml`, which is gitignored):
     ```toml
     GEMINI_API_KEY = "your_api_key_here"
     LLM_PROVIDER = "gemini"
     LLM_MODEL = "gemini-3.5-flash-lite"
     GEMINI_USE_VERTEX = "auto"
     ```
  2. **Vector Index Handling (`./chroma_db`):** If `data/processed/corpus.jsonl` is provided while `chroma_db/` is absent, the Streamlit UI displays a one-click **"بناء الفهرس الآن"** button that builds `./chroma_db` and refreshes cached resources automatically.

---

## Project Structure

```text
coptic-creed-rag/
├── app.py                        # Arabic RTL Streamlit chat UI (unified book/source + topic filter, rich cards, @st.fragment feedback)
├── gradio_app.py                 # Minimalist Arabic RTL Gradio UI («الباحث العقيدي») for HF Spaces (Copy, 👍/👎 HF Dataset, ZeroGPU-safe)
├── .streamlit/config.toml        # Warm Coptic manuscript theme (parchment, burgundy, gold, Cairo/Noto Naskh)
├── data/
│   ├── books_manifest.json       # Verified manifest of 8 Pope Shenouda III dogmatic books (554 chapters)
│   └── sources.txt               # 119 verified st-takla.org Theology & Dogma FAQ URLs
├── scripts/
│   ├── build_index_gpu.py        # Portable Colab/GPU ChromaDB builder & zip packager (chromadb==1.5.9)
│   ├── package_bundle.py         # Packages chroma_db + corpus/parents into dist/coptic-creed-v2.0-bundle.zip
│   └── export_hf_space.py        # Exports clean ready-to-push Hugging Face Space folder (dist/hf_space/)
├── src/
│   ├── adapters.py               # Extensible SourceAdapter protocol, 1-level sub-index StTaklaBookAdapter & LocalMarkdownAdapter
│   ├── bundle_loader.py          # Auto-bootstrapper & zip-slip-safe extractor for the v2.0 ChromaDB release bundle
│   ├── ingest.py                 # Polite fetcher, legacy windows-1256 decoder, nested-block HTML cleaner & cache
│   ├── preprocess.py             # Dual-text Arabic cleaner/normalizer, 7-topic classifier & Parent-Child chunker
│   ├── retriever.py              # BM25 + ChromaDB E5 + safe $and multi-filters + diversity cap + incremental sync + lazy Cross-Encoder
│   ├── generator.py              # Provider-agnostic LLMClient, pastoral router, multi-turn follow-ups & rich book provenance
│   ├── verifier.py               # Deterministic 73-book Bible verse grounding, Pope Shenouda aliases, terminology allowlist & bullet fixer
│   └── ui_helpers.py             # st.secrets fallback, unified source filter resolver, dynamic corpus stats & feedback JSONL
├── eval/
│   ├── test_set.json             # 86-query cohort benchmark (30 v1.0 + 28 v1.5 + 28 v2.0, incl. 10 synthesis queries)
│   ├── run_eval.py               # 5-mode cohort evaluator, multi-book diversity, threshold sweeps & LLM spot checks
│   ├── results_v1.0.json         # Saved v1.0 baseline metrics (30q, 139 chunks)
│   ├── results_v1.5.json         # Saved v1.5 calibrated metrics (58q, 491 chunks)
│   ├── results_v2.0.json         # Saved v2.0 multi-book calibrated metrics (86q, 1,869 chunks)
│   └── gen_spotcheck_v2.0.json   # Saved v2.0 4-query live Gemini multi-book & guardrail spot check
├── tests/                        # 83 fast offline unit, UI & deployment tests
├── .env.example                  # Provider-agnostic environment template
├── pyproject.toml                # pytest & ruff configuration
└── requirements.txt              # Project dependencies
```

> **Data & Secrets Hygiene:** `.env`, `.streamlit/secrets.toml`, `.venv/`, `chroma_db/`, `data/raw/`, `data/processed/` (including `corpus.jsonl` and `parents.jsonl`), `data/feedback.jsonl`, `feedback_logs/`, and `dist/` (including `dist/coptic-creed-v2.0-bundle.zip` and `dist/hf_space/`) are excluded from Git via `.gitignore`.
