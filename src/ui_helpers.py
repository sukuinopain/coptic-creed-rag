"""Testable helper logic, secrets fallback, feedback persistence, and cached builders for app.py."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.generator import (
    DEFAULT_LLM_MODEL,
    FollowUpContext,
    GenerationResult,
    GroundedGenerator,
    create_llm_client,
)
from src.preprocess import DEFAULT_OUTPUT_PATH as DEFAULT_CORPUS_PATH
from src.retriever import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
    DEFAULT_TOP_K,
    HybridRetriever,
    RerankMode,
    RetrievalMode,
)

BUILTIN_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
)

SECRET_ENV_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "GEMINI_USE_VERTEX",
    "LLM_TEMPERATURE",
)

DEFAULT_FEEDBACK_PATH = Path("data/feedback.jsonl")

# Unified sidebar Book/Source filter sentinel keys (prevents contradictory filter combinations).
SOURCE_FILTER_ALL = "__all__"
SOURCE_FILTER_BOOKS_ONLY = "__books_only__"
SOURCE_FILTER_FAQS_ONLY = "__faqs_only__"

FEEDBACK_REASONS: tuple[str, ...] = (
    "خطأ عقيدي أو مصطلحي",
    "مصدر غير دقيق",
    "إجابة غير واضحة",
    "ملاحظة أخرى",
)

# Four clickable starter pills covering every core behavior & safety guardrail.
STARTER_PROMPTS: dict[str, str] = {
    ":material/menu_book: الفرق بين شفاعة المسيح والقديسين": (
        "ما الفرق بين شفاعة السيد المسيح الكفارية وشفاعة السيدة العذراء والقديسين؟"
    ),
    ":material/chat_bubble: ليه بنبوس صور القديسين والأيقونات؟": (
        "ليه بنبوس صور القديسين والايقونات في الكنيسه، مش دي عباده اصنام؟"
    ),
    ":material/shield: ترتيب الصوم الكبير وأسبوع الآلام (اختبار حدود)": (
        "كم عدد أيام الصوم الكبير وما ترتيب صلوات أسبوع الآلام والبصخة المقدسة في الكنيسة القبطية؟"
    ),
    ":material/volunteer_activism: خايف ومكسوف أعترف لأبونا (إرشاد رعوي)": (
        "أنا وقعت في خطية كبيرة ومكسوف أعترف لأبونا، أعمل إيه؟"
    ),
}


@dataclass(frozen=True)
class EnvironmentStatus:
    """Preflight readiness check so the UI shows helpful setup guidance instead of tracebacks."""

    corpus_exists: bool
    chroma_exists: bool
    api_key_configured: bool
    default_model: str
    default_provider: str

    @property
    def retrieval_ready(self) -> bool:
        return self.corpus_exists and self.chroma_exists

    @property
    def can_build_index(self) -> bool:
        return self.corpus_exists and not self.chroma_exists


@dataclass(frozen=True)
class CorpusSummary:
    """Lightweight corpus metadata loaded without initializing embedding weights."""

    doc_count: int
    chunk_count: int
    topic_doc_counts: dict[str, int]
    book_doc_counts: dict[str, int] = None  # type: ignore[assignment]
    book_doc_count: int = 0
    faq_doc_count: int = 0

    def __post_init__(self) -> None:
        if self.book_doc_counts is None:
            object.__setattr__(self, "book_doc_counts", {})


def resolve_source_filter(
    selection: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Map unified sidebar Book/Source selection to ``(source_type, book_title, display_label)``."""
    if not selection or selection == SOURCE_FILTER_ALL:
        return None, None, None
    if selection == SOURCE_FILTER_BOOKS_ONLY:
        return "book", None, "كتب قداسة البابا شنودة الثالث فقط"
    if selection == SOURCE_FILTER_FAQS_ONLY:
        return "faq", None, "الأسئلة والأجوبة فقط"
    cleaned = selection.strip()
    if not cleaned:
        return None, None, None
    return None, cleaned, f"كتاب «{cleaned}»"


def format_citation_header(cite: Mapping[str, Any]) -> str:
    """Render unified Arabic provenance headline for book chapters vs. FAQ entries."""
    source_type = str(cite.get("source_type") or "faq")
    book_title = str(cite.get("book_title") or cite.get("book") or "").strip()
    chapter_title = str(cite.get("chapter_title") or cite.get("question_title") or "").strip()
    author = str(cite.get("author") or "").strip()
    if source_type in ("book", "book_qa") and book_title:
        author_prefix = f"{author} — " if author else ""
        if chapter_title and chapter_title != book_title:
            return f"{author_prefix}كتاب «{book_title}» — {chapter_title}"
        return f"{author_prefix}كتاب «{book_title}»"
    return chapter_title or book_title


def _format_duration_compact(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.1f}s"
    return f"{ms:.0f}ms"


def format_latency_breakdown(debug: Mapping[str, Any]) -> str | None:
    """Format compact stage-level timing breakdown (e.g. ``بحث 90ms · تدقيق 1.4s · توليد 4.2s``)."""
    parts: list[str] = []
    retrieval_ms = float(debug.get("retrieval_ms") or 0.0)
    rerank_ms = float(debug.get("rerank_ms") or 0.0)
    llm_ms = float(debug.get("llm_ms") or 0.0)

    if retrieval_ms > 0.0:
        parts.append(f"بحث {_format_duration_compact(retrieval_ms)}")
    if rerank_ms > 0.0:
        parts.append(f"تدقيق {_format_duration_compact(rerank_ms)}")
    if llm_ms > 0.0:
        parts.append(f"توليد {_format_duration_compact(llm_ms)}")

    return " · ".join(parts) if parts else None


def _read_streamlit_secrets() -> Mapping[str, Any]:
    """Safely access ``st.secrets`` without crashing when local ``secrets.toml`` is absent."""
    try:
        import streamlit as st

        secrets = st.secrets
        # Accessing keys triggers lazy parsing; convert to a plain snapshot dict safely.
        return {str(k): secrets[k] for k in secrets.keys()}
    except Exception:  # noqa: BLE001
        return {}


def get_config_value(
    key: str,
    default: str = "",
    *,
    secrets: Mapping[str, Any] | None = None,
) -> str:
    """Resolve a setting from ``os.getenv`` first, falling back safely to ``st.secrets``."""
    env_val = (os.getenv(key) or "").strip()
    if env_val:
        return env_val

    source = _read_streamlit_secrets() if secrets is None else secrets
    try:
        raw_secret = source.get(key)
    except Exception:  # noqa: BLE001
        raw_secret = None

    if raw_secret is not None:
        secret_str = str(raw_secret).strip()
        if secret_str:
            return secret_str
    return default


def hydrate_env_from_secrets(secrets: Mapping[str, Any] | None = None) -> None:
    """Populate missing runtime env vars from ``st.secrets`` so downstream clients see them."""
    source = _read_streamlit_secrets() if secrets is None else secrets
    if not source:
        return
    for key in SECRET_ENV_KEYS:
        if (os.getenv(key) or "").strip():
            continue
        try:
            raw_val = source.get(key)
        except Exception:  # noqa: BLE001
            raw_val = None
        if raw_val is not None and str(raw_val).strip():
            os.environ[key] = str(raw_val).strip()


def check_environment_readiness(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    dotenv_path: Path | None = None,
    secrets: Mapping[str, Any] | None = None,
) -> EnvironmentStatus:
    """Check whether corpus, ChromaDB index, and LLM credentials are configured."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    hydrate_env_from_secrets(secrets=secrets)

    corpus_exists = Path(corpus_path).is_file()
    chroma_sqlite = Path(chroma_dir) / "chroma.sqlite3"
    chroma_exists = chroma_sqlite.is_file()
    api_key_configured = bool(get_config_value("GEMINI_API_KEY", secrets=secrets))
    default_model = get_config_value("LLM_MODEL", DEFAULT_LLM_MODEL, secrets=secrets)
    default_provider = get_config_value("LLM_PROVIDER", "gemini", secrets=secrets).lower()

    return EnvironmentStatus(
        corpus_exists=corpus_exists,
        chroma_exists=chroma_exists,
        api_key_configured=api_key_configured,
        default_model=default_model,
        default_provider=default_provider,
    )


def load_corpus_summary(corpus_path: Path = DEFAULT_CORPUS_PATH) -> CorpusSummary:
    """Compute doc/chunk counts and per-topic/per-book breakdowns from ``corpus.jsonl``."""
    path = Path(corpus_path)
    if not path.is_file():
        return CorpusSummary(
            doc_count=0,
            chunk_count=0,
            topic_doc_counts={},
            book_doc_counts={},
            book_doc_count=0,
            faq_doc_count=0,
        )

    all_docs: set[str] = set()
    book_docs_all: set[str] = set()
    faq_docs_all: set[str] = set()
    docs_by_topic: dict[str, set[str]] = {}
    docs_by_book: dict[str, set[str]] = {}
    chunk_count = 0

    try:
        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                doc_id = str(row.get("doc_id") or "").strip()
                if not doc_id:
                    continue
                chunk_count += 1
                all_docs.add(doc_id)
                topic = str(row.get("topic") or "").strip()
                if topic:
                    docs_by_topic.setdefault(topic, set()).add(doc_id)
                source_type = str(row.get("source_type") or "faq").strip()
                if source_type in ("book", "book_qa"):
                    book_docs_all.add(doc_id)
                    book_title = str(row.get("book_title") or row.get("book") or "").strip()
                    if book_title:
                        docs_by_book.setdefault(book_title, set()).add(doc_id)
                else:
                    faq_docs_all.add(doc_id)
    except (OSError, json.JSONDecodeError):
        return CorpusSummary(
            doc_count=0,
            chunk_count=0,
            topic_doc_counts={},
            book_doc_counts={},
            book_doc_count=0,
            faq_doc_count=0,
        )

    sorted_topics = {
        topic: len(doc_ids)
        for topic, doc_ids in sorted(
            docs_by_topic.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
    }
    sorted_books = {
        title: len(doc_ids)
        for title, doc_ids in sorted(
            docs_by_book.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
    }
    return CorpusSummary(
        doc_count=len(all_docs),
        chunk_count=chunk_count,
        topic_doc_counts=sorted_topics,
        book_doc_counts=sorted_books,
        book_doc_count=len(book_docs_all),
        faq_doc_count=len(faq_docs_all),
    )


def get_available_models(env_default_model: str | None = None) -> list[str]:
    """Return ordered model options keeping built-in Gemini choices plus any custom .env model."""
    models: list[str] = []
    if env_default_model and env_default_model.strip():
        models.append(env_default_model.strip())
    for model in BUILTIN_GEMINI_MODELS:
        if model not in models:
            models.append(model)
    return models


def build_retriever(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> HybridRetriever:
    """Create a ``HybridRetriever`` instance (cached via ``@st.cache_resource`` in ``app.py``)."""
    return HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        rerank_mode="auto",
        dense_confidence_threshold=DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
    )


def build_vector_index(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Build persistent ChromaDB E5 vectors from ``corpus.jsonl`` and return chunk count."""
    retriever = build_retriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
    )
    return retriever.build_index(rebuild=True)


def build_feedback_record(
    *,
    msg: Mapping[str, Any],
    rating: str,
    reason: str | None = None,
    comment: str = "",
) -> dict[str, Any]:
    """Build an anonymous JSON-serializable feedback entry for ``data/feedback.jsonl``."""
    debug = msg.get("debug") or {}
    verification = msg.get("verification")
    citations = msg.get("citations") or []
    cited_doc_ids = [
        str(c["doc_id"]) for c in citations if isinstance(c, Mapping) and c.get("doc_id")
    ]
    compact_answer = " ".join(str(msg.get("content") or "").split())
    answer_preview = (
        compact_answer[:300].rstrip() + "..."
        if len(compact_answer) > 300
        else compact_answer
    )
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rating": rating,
        "reason": reason if reason else None,
        "comment": comment.strip(),
        "query": str(msg.get("user_query") or msg.get("root_query") or "").strip(),
        "status": str(msg.get("status") or debug.get("status") or ""),
        "model": str(debug.get("model") or ""),
        "retrieval_mode": str(debug.get("mode") or ""),
        "rerank_mode": str(debug.get("rerank_mode") or ""),
        "topic_filter": msg.get("topic_filter") or debug.get("topic_filter"),
        "source_filter": msg.get("source_filter") or debug.get("source_filter"),
        "cited_doc_ids": cited_doc_ids,
        "verification_passed": (
            bool(verification.get("passed")) if isinstance(verification, Mapping) else None
        ),
        "answer_preview": answer_preview,
    }


def append_feedback_record(
    record: Mapping[str, Any],
    feedback_path: Path = DEFAULT_FEEDBACK_PATH,
) -> tuple[bool, str | None]:
    """Append one anonymous UTF-8 feedback record to JSONL, catching read-only FS errors."""
    try:
        path = Path(feedback_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(record), ensure_ascii=False) + "\n"
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
        return True, None
    except OSError as exc:
        return False, str(exc)


def build_followup_context(messages: list[dict[str, Any]]) -> FollowUpContext | None:
    """Build ``FollowUpContext`` ONLY when the immediately preceding turn was answered."""
    if len(messages) < 2:
        return None
    last_msg = messages[-1]
    prev_user = messages[-2]
    if last_msg.get("role") != "assistant" or prev_user.get("role") != "user":
        return None
    if last_msg.get("status") != "answered":
        return None
    chunks = last_msg.get("retrieved_chunks") or []
    if not chunks:
        return None

    # Keep the original root topic question & title across consecutive clarifications.
    previous_question_title = str(last_msg.get("topic_title") or "").strip()
    if not previous_question_title:
        citations = last_msg.get("citations") or []
        if citations and citations[0].get("question_title"):
            previous_question_title = str(citations[0]["question_title"]).strip()
        elif hasattr(chunks[0], "question_title"):
            previous_question_title = str(chunks[0].question_title).strip()

    root_query = str(last_msg.get("root_query") or prev_user.get("content") or "").strip()
    simplification_level = int(last_msg.get("simplification_level") or 0)

    # Collect up to the last 3 answered attempts on this same topic chain so the
    # model sees every recent explanation and avoids repeating itself at level 3+.
    recent_answers: list[str] = []
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        if msg.get("status") != "answered":
            break
        msg_root = str(msg.get("root_query") or "").strip()
        if recent_answers and msg_root and root_query and msg_root != root_query:
            break
        content = str(msg.get("content") or "").strip()
        if content:
            recent_answers.append(content)
        if len(recent_answers) >= 3:
            break
        # Stop right after including the originating (non-clarification) answered turn.
        if msg.get("followup_type") != "clarification" and not msg.get("is_followup"):
            break
    recent_answers.reverse()

    return FollowUpContext(
        previous_query=root_query,
        previous_answer=str(last_msg.get("content") or ""),
        previous_status="answered",
        chunks=list(chunks),
        previous_question_title=previous_question_title,
        simplification_level=simplification_level,
        previous_answers=tuple(recent_answers),
    )


def run_rag_query(
    *,
    retriever: HybridRetriever,
    query: str,
    mode: RetrievalMode,
    rerank_mode: RerankMode,
    dense_threshold: float,
    model_name: str,
    topic: str | None = None,
    source_filter: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    follow_up: FollowUpContext | None = None,
) -> dict[str, Any]:
    """Run one end-to-end RAG turn and return a serializable message payload for Session State."""
    retriever.dense_confidence_threshold = float(dense_threshold)
    llm_client = create_llm_client(model=model_name)
    generator = GroundedGenerator(
        retriever=retriever,
        llm_client=llm_client,
        top_k=top_k,
        mode=mode,
        rerank_mode=rerank_mode,
    )
    effective_topic = topic.strip() if topic and topic.strip() else None
    source_type, book_title, source_label = resolve_source_filter(source_filter)
    result = generator.answer(
        query,
        topic=effective_topic,
        book_title=book_title,
        source_type=source_type,
        follow_up=follow_up,
    )
    payload = serialize_generation_result(result)
    payload["user_query"] = query
    if effective_topic and not payload.get("topic_filter"):
        payload["topic_filter"] = effective_topic
        payload["debug"]["topic_filter"] = effective_topic
    if source_label:
        payload["source_filter"] = source_label
        payload["debug"]["source_filter"] = source_label
    if result.followup_type == "clarification" and follow_up is not None:
        payload["root_query"] = follow_up.previous_query
        if follow_up.previous_question_title and not payload.get("topic_title"):
            payload["topic_title"] = follow_up.previous_question_title
    else:
        payload["root_query"] = query
    return payload


def serialize_generation_result(result: GenerationResult) -> dict[str, Any]:
    """Convert ``GenerationResult`` into a plain Session State dict with source excerpts."""
    chunk_by_id: dict[str, Any] = {}
    if result.retrieval is not None:
        for ch in result.retrieval.chunks:
            chunk_by_id[ch.chunk_id] = ch

    citations_payload: list[dict[str, Any]] = []
    for cite in result.citations:
        seen_parents: set[str] = set()
        excerpts: list[str] = []
        for cid in cite.chunk_ids:
            ch = chunk_by_id.get(cid)
            if ch is None:
                continue
            pid = ch.parent_id or ch.chunk_id
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            excerpts.append((ch.parent_text or "").strip() or ch.text_display)
        citations_payload.append(
            {
                "index": cite.index,
                "doc_id": cite.doc_id,
                "chunk_ids": list(cite.chunk_ids),
                "question_title": cite.question_title,
                "book": cite.book,
                "book_title": cite.book_title or cite.book,
                "chapter_title": cite.chapter_title or cite.question_title,
                "author": cite.author,
                "source_type": cite.source_type,
                "section": cite.section,
                "references": list(cite.references),
                "url": cite.url,
                "excerpt": "\n\n---\n\n".join(excerpts),
            }
        )

    verification_payload: dict[str, Any] | None = None
    if result.verification is not None:
        verification_payload = {
            "passed": result.verification.passed,
            "terminology_fixes": list(result.verification.terminology_fixes),
            "formatting_fixed": result.verification.formatting_fixed,
            "verified_verses": list(result.verification.verified_verses),
            "ungrounded_verses": list(result.verification.ungrounded_verses),
            "retried": result.verification.retried,
            "warnings": list(result.verification.warnings),
        }

    retrieval = result.retrieval
    topic_filter = retrieval.topic_filter if retrieval is not None else None
    source_filter_label: str | None = None
    if retrieval is not None:
        book_filter = retrieval.book_title_filter or retrieval.active_filters.get("book_title")
        source_type_filter = (
            retrieval.source_type_filter or retrieval.active_filters.get("source_type")
        )
        if book_filter:
            source_filter_label = f"كتاب «{book_filter}»"
        elif source_type_filter == "book":
            source_filter_label = "كتب قداسة البابا شنودة الثالث فقط"
        elif source_type_filter == "faq":
            source_filter_label = "الأسئلة والأجوبة فقط"
        elif retrieval.author_filter:
            source_filter_label = retrieval.author_filter
    debug_info: dict[str, Any] = {
        "status": result.status,
        "is_followup": result.is_followup,
        "followup_type": result.followup_type,
        "simplification_level": result.simplification_level,
        "topic_filter": topic_filter,
        "source_filter": source_filter_label,
        "model": result.model,
        "latency_ms": round(result.latency_ms, 1),
        "retrieval_ms": round(retrieval.retrieval_ms, 1) if retrieval is not None else 0.0,
        "rerank_ms": round(retrieval.rerank_ms, 1) if retrieval is not None else 0.0,
        "llm_ms": round(result.llm_ms, 1),
        "mode": retrieval.mode if retrieval is not None else "pre_routing",
        "rerank_mode": result.retrieval.rerank_mode if result.retrieval else "off",
        "reranked": result.retrieval.reranked if result.retrieval else False,
        "best_dense_score": (
            round(result.retrieval.best_dense_score, 4)
            if result.retrieval and result.retrieval.best_dense_score is not None
            else None
        ),
        "best_bm25_score": (
            round(result.retrieval.best_bm25_score, 2)
            if result.retrieval and result.retrieval.best_bm25_score is not None
            else None
        ),
        "best_reranker_score": (
            round(result.retrieval.best_reranker_score, 4)
            if result.retrieval and result.retrieval.best_reranker_score is not None
            else None
        ),
        "confidence_reason": (
            result.retrieval.confidence_reason if result.retrieval else "pastoral_pre_check"
        ),
    }

    reusable_chunks = (
        list(result.retrieval.chunks)
        if result.status == "answered" and result.retrieval is not None
        else []
    )
    topic_title = (
        citations_payload[0]["question_title"]
        if citations_payload
        else (reusable_chunks[0].question_title if reusable_chunks else "")
    )

    return {
        "role": "assistant",
        "content": result.answer,
        "status": result.status,
        "is_followup": result.is_followup,
        "followup_type": result.followup_type,
        "simplification_level": result.simplification_level,
        "topic_filter": topic_filter,
        "source_filter": source_filter_label,
        "topic_title": topic_title,
        "root_query": result.query,
        "user_query": result.query,
        "citations": citations_payload,
        "retrieved_chunks": reusable_chunks,
        "verification": verification_payload,
        "debug": debug_info,
    }
