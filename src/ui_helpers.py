"""Testable helper logic and cached resource builders for the Streamlit Arabic RTL UI."""

from __future__ import annotations

import os
from dataclasses import dataclass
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


def check_environment_readiness(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    dotenv_path: Path | None = None,
) -> EnvironmentStatus:
    """Check whether corpus, ChromaDB index, and LLM credentials are configured."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    corpus_exists = Path(corpus_path).is_file()
    chroma_sqlite = Path(chroma_dir) / "chroma.sqlite3"
    chroma_exists = chroma_sqlite.is_file()
    api_key_configured = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    default_model = (os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
    default_provider = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()

    return EnvironmentStatus(
        corpus_exists=corpus_exists,
        chroma_exists=chroma_exists,
        api_key_configured=api_key_configured,
        default_model=default_model,
        default_provider=default_provider,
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
    return FollowUpContext(
        previous_query=str(prev_user.get("content") or ""),
        previous_answer=str(last_msg.get("content") or ""),
        previous_status="answered",
        chunks=list(chunks),
    )


def run_rag_query(
    *,
    retriever: HybridRetriever,
    query: str,
    mode: RetrievalMode,
    rerank_mode: RerankMode,
    dense_threshold: float,
    model_name: str,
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
    result = generator.answer(query, follow_up=follow_up)
    return serialize_generation_result(result)


def serialize_generation_result(result: GenerationResult) -> dict[str, Any]:
    """Convert ``GenerationResult`` into a plain Session State dict with source excerpts."""
    chunk_text_by_id: dict[str, str] = {}
    if result.retrieval is not None:
        for ch in result.retrieval.chunks:
            chunk_text_by_id[ch.chunk_id] = ch.text_display

    citations_payload: list[dict[str, Any]] = []
    for cite in result.citations:
        excerpts = [chunk_text_by_id[cid] for cid in cite.chunk_ids if cid in chunk_text_by_id]
        citations_payload.append(
            {
                "index": cite.index,
                "doc_id": cite.doc_id,
                "chunk_ids": list(cite.chunk_ids),
                "question_title": cite.question_title,
                "book": cite.book,
                "section": cite.section,
                "references": list(cite.references),
                "url": cite.url,
                "excerpt": "\n\n---\n\n".join(excerpts),
            }
        )

    debug_info: dict[str, Any] = {
        "status": result.status,
        "is_followup": result.is_followup,
        "model": result.model,
        "latency_ms": round(result.latency_ms, 1),
        "mode": result.retrieval.mode if result.retrieval else "pre_routing",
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

    return {
        "role": "assistant",
        "content": result.answer,
        "status": result.status,
        "is_followup": result.is_followup,
        "citations": citations_payload,
        "retrieved_chunks": reusable_chunks,
        "debug": debug_info,
    }
