# Coptic Orthodox Creed RAG Assistant (مساعد العقيدة القبطية الأرثوذكسية)

An Arabic **Retrieval-Augmented Generation (RAG)** system for Coptic Orthodox Theology & Dogma Q&As (`v1.5`). Built with a **Search-First, Zero-Hallucination & Deterministic Verification** architecture, it supports both **Modern Standard Arabic (MSA)** and **Egyptian Colloquial Arabic**, filters consistently across 7 doctrinal topics, handles multi-turn clarification and elliptical topical follow-ups without OOS leakage, deterministically verifies cited Bible references and Arabic theological terms, abstains cleanly on out-of-scope queries, and warmly routes personal confession or marital/family pastoral questions to a Father of Confession (**أب الاعتراف**).

---

## Why This Project Exists

General-purpose LLMs frequently fail on domain-sensitive Arabic religious queries:
1. **Dialect & Orthography Gap:** Egyptian users type colloquially with spelling variants (`سوال`, `طوايف`, `شفاعه`, `عقيده`, `مسحه`, `الملايكه`) while church Q&As are written in formal Arabic with diacritics and legacy `windows-1256` HTML encoding.
2. **Hallucination, Bible Citation Drift & Theological Slips:** Prompt rules alone do not prevent LLMs from inventing Bible verses from memory or slipping on sensitive Arabic theological distinctions (such as confusing **`الآب`** = God the Father with **`الأب الكاهن`** = the priest).
3. **Dense Score Overlap at Scale:** As a theological corpus scales up, near-miss out-of-scope topics (e.g., Lent / Holy Week prayer order) begin overlapping with colloquial in-scope queries in bi-encoder cosine space — requiring calibrated gray-zone Cross-Encoder verification.
4. **Pastoral Safety Boundary:** Automated tools must cleanly separate *doctrinal questions* about the Sacraments of Confession or Matrimony from *personal spiritual/marital crises* that belong strictly with a Father of Confession.

---

## Architecture (`v1.5` — Search-First + 4-Layer Guardrails & Post-Verifier)

```mermaid
flowchart TD
    Q["Arabic User Query (MSA or Egyptian Colloquial)"] --> P{"Layer 0: Pastoral Pre-Router"}
    P -- "Personal confession / sin / marital / spiritual crisis" --> PR["Warm Referral to أب الاعتراف (0 ms, 0 LLM calls)"]
    P -- "Doctrinal / General query" --> FU{"Multi-Turn Follow-Up Router"}
    FU -- "Clarification / Pushback (Level 1 -> 2 -> 3+)" --> REUSE["Reuse Verified Chunks + Anti-Parroting Prompt"]
    FU -- "Elliptical Topical Follow-Up (OOS-Leak Guarded)" --> ANCHOR["Anchor Query to Previous Topic Title"]
    FU -- "Standalone Query" --> TF["Consistent Topic Filter (Optional Sidebar Filter)"]
    ANCHOR --> TF
    TF --> R1["BM25Okapi over normalized text_search (Top 20)"]
    TF --> R2["ChromaDB + multilingual-e5-base over text_display (Top 20)"]
    R1 --> RRF["Reciprocal Rank Fusion (k = 60)"]
    R2 --> RRF
    RRF --> GZ{"Smart Gray-Zone Policy (auto: 0.80 <= dense <= 0.85)"}
    GZ -- "Clear High (>0.85) or Clear Low (<0.80)" --> GATE["Layer 1: Dense Cosine Gate (>= 0.82)"]
    GZ -- "Borderline Gray Zone (0.80-0.85)" --> CE["Lazy Cross-Encoder (mmarco-mMiniLMv2, Top 12)"] --> GATE2["Layer 1: Reranker Logit Gate (>= -1.00)"]
    GATE -- "Below threshold" --> ABS["Deterministic Arabic Abstention (0 LLM calls)"]
    GATE2 -- "Below threshold" --> ABS
    GATE -- "Confident" --> GEN["Layer 2: Provider-Agnostic Grounded LLM (Strict JSON Schema)"]
    GATE2 -- "Confident" --> GEN
    REUSE --> GEN
    GEN --> CITE["Citation Deduplicator & Bounds Validator ([1]..[n])"]
    CITE --> VER{"Layer 3: Deterministic Post-Verifier (src/verifier.py)"}
    VER -- "Ungrounded Bible verse detected (first pass)" --> RETRY["Single Constrained Retry (Remove Ungrounded Verse)"] --> VER2["Re-Verify Retry (Fallback: Strip Verse + Mandatory Warning Banner)"]
    VER -- "All verses grounded + Terminology & Markdown sanitized" --> UI["Arabic RTL Streamlit UI + Source Cards + Anonymous Feedback"]
    VER2 --> UI
```

### Key Engineering Highlights (`v1.5`)
- **Polite Legacy Arabic Ingestion (`src/ingest.py`):** Decodes legacy `windows-1256` and `utf-8` HTML pages, caches exact raw HTML bytes (`--reparse-cached` offline iteration), recursively extracts paragraphs in document order without dropping text around malformed unclosed `<p>` tags, preserves inline `<a>` Bible citations, strips gallery image captions and `St-Takla-org_Look-Up.jpg` cross-links, and separates explicit `references` metadata.
- **Dual-Text Arabic Preprocessing & Deterministic Topic Classifier (`src/preprocess.py`):**
  - `text_display`: cleans whitespace, strips kashida (`\u0640`) and surgical St-Takla editorial plugs, while preserving diacritics, punctuation, and inline Bible citations.
  - `text_search`: strips diacritics/kashida, normalizes Alef (`أ/إ/آ/ٱ → ا`), Alif Maqsura (`ى → ي`), Ta Marbuta (`ة → ه`), Hamza carriers (`ؤ → و`, `ئ → ي`), Arabic-Indic digits (`٠-٩ → 0-9`), and replaces punctuation with spaces — reused identically on BM25 queries.
  - **Q&A-Aware Chunking:** Keeps Q+A intact when `<= 350` words; splits longer answers on paragraph boundaries (`400`-word soft paragraph buffer, `160`-word cap on oversized reader emails in Part 1, `~35–50` words of trailing sentence overlap, and tiny-stub merging) → `491` chunks (`min=46`, `median=296.0`, `max=423` words).
  - **7-Topic Classifier (`classify_topic`):** Zero-LLM deterministic keyword-priority taxonomy assigning all `119` Q&As across 7 balanced doctrinal categories (`0` uncategorized).
- **Hybrid Retrieval, Consistent Topic Filtering & Smart Gray-Zone Reranking (`src/retriever.py`):** Combines `BM25Okapi` + persistent `ChromaDB` cosine vectors (`intfloat/multilingual-e5-base` with strict `"passage: "` / `"query: "` prefixes) via RRF (`k=60`), enforces `topic` filtering consistently across **both** BM25 and ChromaDB (`where={"topic": topic}`), and uses lazy Cross-Encoder reranking (`rerank_mode="off" | "auto" | "always"`).
- **Multi-Turn Follow-Up Engine & Grounded Generator (`src/generator.py`):**
  - Provider-agnostic `LLMClient` protocol + `create_llm_client` factory (`GeminiClient` via `google-genai`, ready for OpenAI-compatible/Ollama plug-ins).
  - Tracks consecutive simplification levels (`1 → 2 → 3+`), handles user pushback (`بس انت بعت نفس الرساله`) with an anti-parroting prompt, and supports zero-latency elliptical topical anchoring (`طب والكاثوليك؟`) guarded against OOS-leak prompts (`وهل يجوز أكل السمك في الصوم الكبير؟`).
- **Deterministic Post-Generation Verifier (`src/verifier.py`):**
  - **73-Book Orthodox Bible Canon Grounding:** Parses Arabic Bible citations (including Deuterocanonical books, Eastern/Western digits, verbose book prefixes, compound parentheses, verse-range containment such as `(يو 20: 22)` inside `(يو 20: 21-23)`, and RTL-flipped `verse:chapter` forms) against retrieved chunks and metadata. Triggers at most **1 constrained retry** if an ungrounded verse appears, falling back to stripping ungrounded citations + surfacing a mandatory UI warning banner even when debug details are hidden.
  - **Strict Theological Terminology Allowlist & Bullet Normalizer:** Deterministically corrects unambiguous domain slips (`الآب الكاهن → الأب الكاهن`, `الآب الاعتراف → أب الاعتراف`, `المتسجد → المتجسد`, `ناثان الملك → ناثان النبي`) without running risky fuzzy spellcheck over patristic vocabulary, and repairs collapsed inline Markdown bullets (`:- `).

---

## Corpus Coverage (`119` Verified Q&As · `491` Chunks)

Ingested from all 6 index pages (`index-01_` through `index-06_`) of St-Takla's Theology & Dogma FAQ section (`data/sources.txt`):

| Doctrinal Topic (`topic` Metadata) | Q&A Docs | Share | Chunks |
|---|---:|---:|---:|
| `التجسد ولاهوت المسيح` | 27 | 22.7% | 83 |
| `الدفاعيات وحوار الأديان` | 26 | 21.8% | 147 |
| `الفداء والصليب والقيامة` | 20 | 16.8% | 29 |
| `الثالوث واللاهوت` | 14 | 11.8% | 76 |
| `الأسرار السبعة والكهنوت` | 12 | 10.1% | 60 |
| `الشفاعة والتقليد والأبدية` | 10 | 8.4% | 44 |
| `الطوائف والانشقاقات` | 10 | 8.4% | 52 |
| `عقيدة عامة` *(fallback)* | 0 | 0.0% | 0 |
| **Total** | **119** | **100.0%** | **491** |

---

## Evaluation Benchmarks (`v1.0` vs `v1.5`)

Evaluated via `eval/run_eval.py` on `eval/test_set.json`: **58 queries** (`30` `v1.0` baseline cohort + `28` new `v1.5` cohort: `22` MSA creed, `18` Egyptian colloquial with spelling variants & multi-hop questions, `4` unrelated OOS traps, `6` audited near-miss Coptic OOS traps, and `8` personal confession/marital/spiritual pastoral traps).

### 1. Full `v1.5` 5-Mode Benchmark (58 Queries · 491 Chunks · Calibrated Defaults)

Calibrated defaults: `dense_threshold = 0.82`, `rerank_gray_zone = [0.80, 0.85]`, `reranker_threshold = -1.00` (saved in `eval/results_v1.5.json`).

| Mode | R@1 | R@5 | MRR | In-Scope Conf | OOS Abstain | Pastoral | Rerank Trigger | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 82.5% | 100.0% | 0.9083 | 100.0% | 0.0% | 8/8 (`FP=0`) | 0.0% | 4.4 ms |
| `dense` (`multilingual-e5-base`) | 80.0% | 92.5% | 0.8625 | 97.5% | 90.0% | 8/8 (`FP=0`) | 0.0% | 278.6 ms |
| `hybrid` (RRF `k=60`, `dense>=0.82`) | **95.0%** | **100.0%** | 0.9646 | 97.5% | 90.0% | 8/8 (`FP=0`) | 0.0% | **66.0 ms** |
| **`hybrid+auto`** *(default)* | **95.0%** | **100.0%** | **0.9646** | **100.0% (40/40)** | **100.0% (10/10)** | **8/8 (`FP=0`)** | **34.5%** | **1,468.3 ms** |
| `hybrid+rerank` (`mmarco-mMiniLMv2`) | 95.0% | 100.0% | 0.9688 | 100.0% (40/40) | 100.0% (10/10) | 8/8 (`FP=0`) | 100.0% | 2,484.7 ms |

- **Follow-Up & OOS-Leak Routing Audit:** **6/6 (`100.0%`)** — clarification, pushback, elliptical topical anchoring (`طب والكاثوليك؟`), and OOS-leak rejection (`وهل يجوز أكل السمك في الصوم الكبير؟`).

### 2. Apples-to-Apples `v1.0` Cohort Comparison (`30` Queries: 139 vs. 491 Chunks)

| Mode | `v1.0` (`139` chunks, `eval/results_v1.0.json`) | `v1.5` (`491` chunks, `v1.0` subset) | Impact of 3.5× Corpus Scale |
|---|---|---|---|
| `bm25` | 90.9% R@1 · 100% R@5 · 0% OOS | 72.7% R@1 · 100% R@5 · 0% OOS | Lexical collisions hurt standalone BM25 R@1 |
| `dense` | 100% R@1 · 100% R@5 · 75% OOS | 81.8% R@1 · 95.5% R@5 · 75% OOS | Bi-encoder alone loses precision on denser topics |
| `hybrid` | 100% R@1 · 100% R@5 · 75% OOS (`0.81`) | **95.5% R@1 · 100% R@5** · 75% OOS (`0.82`) | RRF gains **+13.7–22.8 pts R@1** over single retrievers (`66.8 ms`) |
| **`hybrid+auto`** | *(introduced in v1.5)* | **95.5% R@1 · 100% R@5 · 100% OOS** | **100% InConf + 100% OOS**, triggers reranker on only **30.0%** |

### 3. Empirical Calibration Insight: Why `hybrid+auto` Matters at Scale

- **Dense Cosine Overlap Band (`[0.8188, 0.8351]`):** At 491 chunks, in-scope Dense scores span `0.8188–0.9025` (median `0.8634`), while near-miss Coptic OOS traps span `0.7904–0.8351` (`oos_03` Lent/Pascha reaches `0.8351` via a passing mention of fast names in Q#72). Any single Dense threshold caps at `93.8%` balanced accuracy.
- **Cross-Encoder Clean Separation (`1.59`-Logit Margin):** On `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, in-scope logits span **`-0.4400` to `+10.6967`** (median `+3.9819`), while all 10 OOS traps span **`-7.1551` to `-2.0346`** (zero overlap).
- Setting `rerank_gray_zone = [0.80, 0.85]` and `reranker_threshold = -1.00` catches every overlapping near-miss OOS query and rescues borderline colloquial in-scope queries (**100% InConf + 100% OOS**), while skipping the Cross-Encoder on **`65.5%`** of queries (`66 ms` fast path).

### 4. End-to-End LLM Spot Check (`6` Representative Queries, `rerank_mode="auto"`)

| Model | Status Accuracy | Invalid Citations | API Errors | Avg Latency (6q) | Characteristics |
|---|---:|---:|---:|---:|---|
| **`gemini-3.5-flash-lite`** *(default)* | **6/6 (100%)** | **0** | **0** | **7.3 s** | Fast, stable, concise grounded MSA |
| `gemini-3.5-flash` | **6/6 (100%)** | **0** | **0** | 59.1 s | Deeper structured multi-source synthesis |

---

## Anonymous User Feedback Loop

Every `answered` and `abstained` reply in the Streamlit UI includes compact **مفيد (👍)** and **إبلاغ / تحسين (👎)** controls:
- **👍** logs positive feedback immediately and locks that message against duplicate submissions across reruns.
- **👎** opens an inline structured feedback form with 4 domain-specific reasons (`خطأ عقيدي أو مصطلحي`, `مصدر غير دقيق`, `إجابة غير واضحة`, `ملاحظة أخرى`) plus an optional short comment.
- Feedback is persisted locally as UTF-8 JSONL to `data/feedback.jsonl` (excluded via `.gitignore`), storing strictly anonymous metadata (`timestamp`, `rating`, `reason`, `comment`, `query`, `status`, `model`, `retrieval_mode`, `rerank_mode`, `topic_filter`, `cited_doc_ids`, `verification_passed`, `answer_preview`) with graceful fallback if a cloud container mounts a read-only filesystem.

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

### 2. Build the Corpus & Vector Index
```powershell
# 1. Fetch & parse all 119 verified URLs in data/sources.txt (caches raw HTML under data/raw/html/)
.\.venv\Scripts\python.exe -m src.ingest

# 2. Clean dual-text Arabic, classify 7 doctrinal topics & chunk into data/processed/corpus.jsonl
.\.venv\Scripts\python.exe -m src.preprocess

# 3. Embed 491 chunks + topic metadata into persistent ./chroma_db
.\.venv\Scripts\python.exe -m src.retriever --rebuild
```

### 3. Run the Arabic RTL Streamlit UI
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 4. CLI & Evaluation Commands
```powershell
# Inspect hybrid retrieval scores (with optional --topic filter)
.\.venv\Scripts\python.exe -m src.retriever --mode hybrid --rerank-mode auto --topic "الأسرار السبعة والكهنوت" --query "ما هو سر الميرون؟"

# Generate a verified grounded Arabic answer from CLI
.\.venv\Scripts\python.exe -m src.generator --rerank-mode auto --query "ما الفرق بين شفاعة المسيح وشفاعة القديسين؟"

# Run the full 58-query 5-mode cohort benchmark (bm25, dense, hybrid, hybrid+auto, hybrid+rerank)
.\.venv\Scripts\python.exe -m eval.run_eval --with-reranker --output eval/results_v1.5.json

# Run a targeted multi-model generation spot check
.\.venv\Scripts\python.exe -m eval.run_eval --gen-only --rerank-mode auto --ids msa_02,msa_10,eg_01,eg_05,oos_03,pastoral_01 --compare-models gemini-3.5-flash-lite,gemini-3.5-flash --output eval/gen_spotcheck.json

# Lint and run all fast offline unit + Streamlit AppTest tests (46 tests)
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -q
```

---

## Cloud Deployment (Streamlit Community Cloud / Hugging Face Spaces)

`app.py` is deployment-ready out of the box:
1. **Secrets Resolution:** Reads `GEMINI_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_USE_VERTEX`, and `LLM_TEMPERATURE` from environment variables first, falling back safely to `st.secrets`.
   - For **Streamlit Community Cloud**, paste into **App Settings → Secrets** (or local `.streamlit/secrets.toml`, which is gitignored):
     ```toml
     GEMINI_API_KEY = "your_api_key_here"
     LLM_PROVIDER = "gemini"
     LLM_MODEL = "gemini-3.5-flash-lite"
     GEMINI_USE_VERTEX = "auto"
     ```
2. **Vector Index Handling (`./chroma_db`):**
   - `chroma_db/`, `data/raw/`, and `data/processed/` stay out of Git via `.gitignore`.
   - If `data/processed/corpus.jsonl` is provided to the container (e.g., via volume/build step) while `chroma_db/` is absent, the UI displays a one-click **"بناء الفهرس الآن"** button (~1–3 minutes on CPU) that builds `./chroma_db` and refreshes cached resources automatically.
   - For **Hugging Face Spaces (Docker)**, run `python -m src.ingest && python -m src.preprocess && python -m src.retriever --build-index` during the Docker image build so the app boots warm with zero cold-start indexing delay.

---

## Project Structure

```text
coptic-creed-rag/
├── app.py                     # Arabic RTL Streamlit chat UI (topic filter, feedback loop, index builder)
├── .streamlit/config.toml     # Warm Coptic manuscript theme (parchment, burgundy, gold, Cairo/Noto Naskh)
├── data/
│   └── sources.txt            # 119 verified st-takla.org Theology & Dogma FAQ URLs
├── src/
│   ├── ingest.py              # Polite fetcher, legacy windows-1256 decoder, nested-block HTML cleaner & cache
│   ├── preprocess.py          # Dual-text Arabic cleaner/normalizer, 7-topic classifier & Q&A chunker
│   ├── retriever.py           # BM25 + ChromaDB E5 + topic filtering + RRF + lazy gray-zone Cross-Encoder
│   ├── generator.py           # Provider-agnostic LLMClient, pastoral router, multi-turn follow-ups & citations
│   ├── verifier.py            # Deterministic 73-book Bible verse grounding, terminology allowlist & bullet fixer
│   └── ui_helpers.py          # st.secrets fallback, dynamic corpus summary, feedback JSONL & UI builders
├── eval/
│   ├── test_set.json          # 58-query cohort benchmark (30 v1.0 + 28 v1.5)
│   ├── run_eval.py            # 5-mode cohort evaluator, threshold sweeps, follow-up & LLM spot checks
│   ├── results_v1.0.json      # Saved v1.0 baseline metrics (30q, 139 chunks)
│   └── results_v1.5.json      # Saved v1.5 calibrated metrics (58q, 491 chunks)
├── tests/                     # 46 fast offline unit & Streamlit AppTest tests
├── .env.example               # Provider-agnostic environment template
├── pyproject.toml             # pytest & ruff configuration
└── requirements.txt           # Project dependencies
```

> **Data & Secrets Hygiene:** `.env`, `.streamlit/secrets.toml`, `.venv/`, `chroma_db/`, `data/raw/`, `data/processed/`, and `data/feedback.jsonl` are excluded from Git via `.gitignore`.
