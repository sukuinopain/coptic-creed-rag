"""Hybrid Arabic retriever combining BM25, ChromaDB E5 dense vectors, RRF, and optional reranking.

Supports:
- Sparse BM25Okapi over ``text_search`` (reusing ``normalize_arabic_search`` on queries).
- Dense cosine retrieval via persistent ChromaDB (``./chroma_db``) using
  ``intfloat/multilingual-e5-base`` with strict ``"passage: "`` / ``"query: "`` prefixes
  over ``text_display``.
- Reciprocal Rank Fusion (RRF, k=60) combining top BM25 + top Dense candidates.
- Optional lazy-loaded cross-encoder reranking (default
  ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1``).
- Calibrated similarity / reranker confidence gating returning a structured
  ``RetrievalResult`` for downstream generation and evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from rank_bm25 import BM25Okapi

from src.preprocess import (
    CORPUS_SCHEMA_VERSION,
    DEFAULT_PARENTS_PATH,
    compute_chunk_content_hash,
    configure_stdio_utf8,
    normalize_arabic_search,
)
from src.preprocess import DEFAULT_OUTPUT_PATH as DEFAULT_CORPUS_PATH

DEFAULT_CHROMA_DIR = Path("chroma_db")
DEFAULT_COLLECTION_NAME = "coptic_creed_chunks"

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

DEFAULT_BM25_CANDIDATES = 20
DEFAULT_DENSE_CANDIDATES = 20
DEFAULT_RRF_K = 60
DEFAULT_RERANK_TOP_N = 12
DEFAULT_TOP_K = 5
DEFAULT_MAX_CHUNKS_PER_DOC = 2
DEFAULT_MAX_CHUNKS_PER_DOC_POOL = 3

DEFAULT_DENSE_CONFIDENCE_THRESHOLD = 0.82
DEFAULT_RERANKER_CONFIDENCE_THRESHOLD = -1.0
DEFAULT_BM25_CONFIDENCE_THRESHOLD = 0.0
DEFAULT_RERANK_GRAY_ZONE_LOW = 0.80
DEFAULT_RERANK_GRAY_ZONE_HIGH = 0.85

RetrievalMode = Literal["bm25", "dense", "hybrid"]
RerankMode = Literal["off", "auto", "always"]
DEFAULT_RERANK_MODE: RerankMode = "off"


class Embedder(Protocol):
    """Protocol for dense passage/query embedders (enables fast offline test mocks)."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Encode passage strings into normalized embedding vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Encode a single query string into a normalized embedding vector."""


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers (enables fast offline test mocks)."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return relevance scores for ``(query, passage)`` pairs."""


def resolve_torch_device(device: str | None) -> str | None:
    """Resolve ``'auto'`` to ``'cuda'`` when available, otherwise ``'cpu'``."""
    if device is None:
        return None
    cleaned = device.strip().lower()
    if cleaned in ("", "auto"):
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"
    return cleaned


class E5Embedder:
    """Lazy-loaded SentenceTransformer embedder enforcing E5 passage/query prefixes."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_torch_device(device)
        self.batch_size = batch_size
        self.show_progress_bar = show_progress_bar
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:  # noqa: BLE001
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        prefixed = [f"passage: {text}" for text in texts]
        vectors = model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=self.show_progress_bar,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        model = self._load()
        prefixed = f"query: {query.strip()}"
        vector = model.encode(
            prefixed,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)


class CrossEncoderReranker:
    """Lazy-loaded multilingual CrossEncoder reranker (loaded only when requested)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            try:
                self._model = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:  # noqa: BLE001
                self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        pairs = [(query.strip(), passage) for passage in passages]
        scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


@dataclass(frozen=True)
class IndexSyncStats:
    """Detailed counts emitted by incremental ChromaDB indexing."""

    added: int
    updated: int
    unchanged: int
    deleted: int
    total_indexed: int
    full_rebuilt: bool = False


@dataclass
class RetrievedChunk:
    """A retrieved corpus chunk annotated with per-stage scores and expanded parent text."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    total_chunks: int
    url: str
    book: str
    section: str
    author: str | None
    question_number: int | None
    question_title: str
    references: list[str]
    word_count: int
    text_display: str
    text_search: str
    rank: int
    score: float
    topic: str = ""
    parent_id: str = ""
    parent_text: str = ""
    source_type: str = "faq"
    book_id: str = "st_takla_faq_theology"
    book_title: str = ""
    chapter_title: str = ""
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None


@dataclass
class RetrievalResult:
    """Structured retrieval output including confidence/abstention metadata and stage scores."""

    query: str
    normalized_query: str
    mode: str
    reranked: bool
    rerank_mode: str
    chunks: list[RetrievedChunk]
    is_confident: bool
    best_score: float
    confidence_threshold: float
    confidence_reason: str
    best_dense_score: float | None
    best_bm25_score: float | None
    best_reranker_score: float | None
    latency_ms: float
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    topic_filter: str | None = None
    author_filter: str | None = None
    book_title_filter: str | None = None
    source_type_filter: str | None = None
    active_filters: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.active_filters:
            inferred = {
                key: val
                for key, val in (
                    ("topic", self.topic_filter),
                    ("author", self.author_filter),
                    ("book_title", self.book_title_filter),
                    ("source_type", self.source_type_filter),
                )
                if val
            }
            if inferred:
                self.active_filters = inferred
        else:
            if self.topic_filter is None:
                self.topic_filter = self.active_filters.get("topic")
            if self.author_filter is None:
                self.author_filter = self.active_filters.get("author")
            if self.book_title_filter is None:
                self.book_title_filter = self.active_filters.get("book_title")
            if self.source_type_filter is None:
                self.source_type_filter = self.active_filters.get("source_type")


def load_corpus(corpus_path: Path) -> list[dict[str, Any]]:
    """Load preprocessed chunk records from ``data/processed/corpus.jsonl``."""
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus JSONL not found: {corpus_path}")
    chunks: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                chunks.append(json.loads(stripped))
    return chunks


def load_parents(parents_path: Path) -> dict[str, dict[str, Any]]:
    """Load deduplicated parent passages from ``parents.jsonl``, returning ``{}`` if absent."""
    if not parents_path.is_file():
        return {}
    parents: dict[str, dict[str, Any]] = {}
    with parents_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            pid = str(row.get("parent_id") or "").strip()
            if pid:
                parents[pid] = row
    return parents


def build_chroma_where(filters: dict[str, str]) -> dict[str, Any] | None:
    """Build a ChromaDB ``where`` filter safely (never wrapping 1 filter in ``$and``)."""
    clean = {k: v.strip() for k, v in filters.items() if v and v.strip()}
    if not clean:
        return None
    if len(clean) == 1:
        key, val = next(iter(clean.items()))
        return {key: val}
    return {"$and": [{k: v} for k, v in clean.items()]}


def _chunk_field_value(chunk: dict[str, Any], field_name: str) -> str:
    if field_name == "book_title":
        return str(chunk.get("book_title") or chunk.get("book") or "").strip()
    if field_name == "source_type":
        return str(chunk.get("source_type") or "faq").strip()
    return str(chunk.get(field_name) or "").strip()


def _chunk_matches_filters(chunk: dict[str, Any], filters: dict[str, str]) -> bool:
    for key, val in filters.items():
        if _chunk_field_value(chunk, key) != val:
            return False
    return True


def apply_diversity_and_parent_dedup(
    candidate_ids: list[str],
    chunk_by_id: dict[str, dict[str, Any]],
    *,
    limit: int,
    max_per_doc: int | None = DEFAULT_MAX_CHUNKS_PER_DOC,
    dedup_parents: bool = True,
) -> list[str]:
    """Select top ``limit`` candidate IDs while deduplicating parents and capping per doc.

    Iterates in descending rank/score order so the highest-scoring child ALWAYS wins
    when multiple children share the same ``parent_id``.
    """
    selected: list[str] = []
    seen_parents: set[str] = set()
    doc_counts: dict[str, int] = {}

    for cid in candidate_ids:
        raw = chunk_by_id.get(cid)
        if raw is None:
            continue
        parent_id = str(raw.get("parent_id") or cid)
        doc_id = str(raw.get("doc_id") or cid)

        if dedup_parents and parent_id in seen_parents:
            continue
        if max_per_doc is not None and max_per_doc > 0 and doc_counts.get(doc_id, 0) >= max_per_doc:
            continue

        selected.append(cid)
        seen_parents.add(parent_id)
        doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
        if len(selected) >= limit:
            break

    return selected


def reciprocal_rank_fusion(
    ranked_id_lists: list[list[str]],
    k: int = DEFAULT_RRF_K,
) -> dict[str, float]:
    """Combine multiple ranked ``chunk_id`` lists via Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranked_ids in ranked_id_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def _compute_effective_index_hash(
    chunk: dict[str, Any],
    *,
    embedding_model: str,
) -> str:
    """Combine chunk content hash + embedding model + schema version for safe incremental sync."""
    base_hash = str(chunk.get("content_hash") or "").strip()
    if not base_hash:
        base_hash = compute_chunk_content_hash(
            text_display=str(chunk.get("text_display") or ""),
            topic=str(chunk.get("topic") or ""),
            author=chunk.get("author"),
            book_title=str(chunk.get("book_title") or chunk.get("book") or ""),
            chapter_title=str(chunk.get("chapter_title") or chunk.get("question_title") or ""),
            source_type=str(chunk.get("source_type") or "faq"),
            parent_id=str(chunk.get("parent_id") or chunk["chunk_id"]),
        )
    combined = f"{CORPUS_SCHEMA_VERSION}|{embedding_model}|{base_hash}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16]


def _build_chroma_metadata(
    chunk: dict[str, Any],
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, str | int | float | bool]:
    """Build ChromaDB-safe scalar metadata for a corpus chunk."""
    q_num = chunk.get("question_number")
    book_title = str(chunk.get("book_title") or chunk.get("book") or "").strip()
    chapter_title = str(chunk.get("chapter_title") or chunk.get("question_title") or "").strip()
    parent_id = str(chunk.get("parent_id") or chunk["chunk_id"]).strip()
    source_type = str(chunk.get("source_type") or "faq").strip()
    index_hash = _compute_effective_index_hash(chunk, embedding_model=embedding_model)
    return {
        "doc_id": str(chunk["doc_id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "total_chunks": int(chunk["total_chunks"]),
        "question_number": int(q_num) if q_num is not None else -1,
        "question_title": str(chunk.get("question_title") or ""),
        "section": str(chunk.get("section") or ""),
        "topic": str(chunk.get("topic") or ""),
        "author": str(chunk.get("author") or ""),
        "book_id": str(chunk.get("book_id") or "st_takla_faq_theology"),
        "book_title": book_title,
        "chapter_title": chapter_title,
        "source_type": source_type,
        "parent_id": parent_id,
        "content_hash": str(chunk.get("content_hash") or ""),
        "index_hash": index_hash,
        "embedding_model": embedding_model,
        "schema_version": CORPUS_SCHEMA_VERSION,
        "url": str(chunk.get("url") or ""),
    }


class HybridRetriever:
    """Hybrid Arabic retriever with in-memory BM25, persistent ChromaDB E5, RRF, and reranking."""

    def __init__(
        self,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        parents_path: Path | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        embed_batch_size: int = 32,
        use_reranker: bool = False,
        rerank_mode: RerankMode | None = None,
        rerank_gray_zone: tuple[float, float] = (
            DEFAULT_RERANK_GRAY_ZONE_LOW,
            DEFAULT_RERANK_GRAY_ZONE_HIGH,
        ),
        bm25_candidates: int = DEFAULT_BM25_CANDIDATES,
        dense_candidates: int = DEFAULT_DENSE_CANDIDATES,
        rrf_k: int = DEFAULT_RRF_K,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
        max_chunks_per_doc: int | None = DEFAULT_MAX_CHUNKS_PER_DOC,
        max_chunks_per_doc_pool: int | None = DEFAULT_MAX_CHUNKS_PER_DOC_POOL,
        dense_confidence_threshold: float = DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
        reranker_confidence_threshold: float = DEFAULT_RERANKER_CONFIDENCE_THRESHOLD,
        bm25_confidence_threshold: float = DEFAULT_BM25_CONFIDENCE_THRESHOLD,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.parents_path = (
            Path(parents_path)
            if parents_path is not None
            else self.corpus_path.parent / DEFAULT_PARENTS_PATH.name
        )
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.device = resolve_torch_device(device)
        self.embed_batch_size = embed_batch_size
        if rerank_mode is not None:
            if rerank_mode not in ("off", "auto", "always"):
                raise ValueError(f"Unsupported rerank_mode: {rerank_mode!r}")
            self.rerank_mode: RerankMode = rerank_mode
            self.use_reranker = rerank_mode == "always"
        else:
            self.rerank_mode = "always" if use_reranker else "off"
            self.use_reranker = use_reranker
        self.rerank_gray_zone = rerank_gray_zone

        self.bm25_candidates = bm25_candidates
        self.dense_candidates = dense_candidates
        self.rrf_k = rrf_k
        self.rerank_top_n = rerank_top_n
        self.max_chunks_per_doc = max_chunks_per_doc
        self.max_chunks_per_doc_pool = max_chunks_per_doc_pool

        self.dense_confidence_threshold = dense_confidence_threshold
        self.reranker_confidence_threshold = reranker_confidence_threshold
        self.bm25_confidence_threshold = bm25_confidence_threshold

        self._embedder: Embedder | None = embedder
        self._reranker: Reranker | None = reranker
        self._chroma_client: Any = None
        self.last_index_stats: IndexSyncStats | None = None

        self.chunks: list[dict[str, Any]] = load_corpus(self.corpus_path)
        self._parents_by_id: dict[str, dict[str, Any]] = load_parents(self.parents_path)
        self._chunk_by_id: dict[str, dict[str, Any]] = {
            str(chunk["chunk_id"]): chunk for chunk in self.chunks
        }
        tokenized = [str(chunk.get("text_search") or "").split() for chunk in self.chunks]
        self._bm25: BM25Okapi | None = BM25Okapi(tokenized) if tokenized else None

    @property
    def available_topics(self) -> list[str]:
        """Return sorted unique non-empty topic labels present in the loaded corpus."""
        return sorted({str(c.get("topic") or "").strip() for c in self.chunks if c.get("topic")})

    def get_topic_counts(self) -> dict[str, int]:
        """Return unique document counts per doctrinal topic in the loaded corpus."""
        docs_by_topic: dict[str, set[str]] = {}
        for chunk in self.chunks:
            topic = str(chunk.get("topic") or "").strip()
            if topic:
                docs_by_topic.setdefault(topic, set()).add(str(chunk["doc_id"]))
        return {
            topic: len(doc_ids)
            for topic, doc_ids in sorted(
                docs_by_topic.items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
        }

    def get_book_counts(self) -> dict[str, int]:
        """Return unique document counts per ``book_title`` in the loaded corpus."""
        docs_by_book: dict[str, set[str]] = {}
        for chunk in self.chunks:
            book_title = _chunk_field_value(chunk, "book_title")
            if book_title:
                docs_by_book.setdefault(book_title, set()).add(str(chunk["doc_id"]))
        return {
            book: len(doc_ids)
            for book, doc_ids in sorted(
                docs_by_book.items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
        }

    def get_author_counts(self) -> dict[str, int]:
        """Return unique document counts per ``author`` in the loaded corpus."""
        docs_by_author: dict[str, set[str]] = {}
        for chunk in self.chunks:
            author = _chunk_field_value(chunk, "author")
            if author:
                docs_by_author.setdefault(author, set()).add(str(chunk["doc_id"]))
        return {
            author: len(doc_ids)
            for author, doc_ids in sorted(
                docs_by_author.items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
        }

    def _get_embedder(self, *, show_progress_bar: bool = False) -> Embedder:
        if self._embedder is None:
            self._embedder = E5Embedder(
                model_name=self.embedding_model,
                device=self.device,
                batch_size=self.embed_batch_size,
                show_progress_bar=show_progress_bar,
            )
        return self._embedder

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                model_name=self.reranker_model,
                device=self.device,
            )
        return self._reranker

    def _get_chroma_client(self) -> Any:
        if self._chroma_client is None:
            import chromadb

            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
        return self._chroma_client

    def _get_or_create_collection(self) -> Any:
        client = self._get_chroma_client()
        return client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.embedding_model,
                "schema_version": CORPUS_SCHEMA_VERSION,
            },
        )

    def sync_index(
        self,
        *,
        full_rebuild: bool = False,
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> IndexSyncStats:
        """Incrementally sync ChromaDB vectors via ``index_hash`` (or drop & rebuild)."""
        client = self._get_chroma_client()
        effective_batch_size = batch_size or self.embed_batch_size
        force_full = full_rebuild

        if not force_full:
            try:
                existing_col = client.get_collection(name=self.collection_name)
                col_meta = existing_col.metadata or {}
                stored_model = col_meta.get("embedding_model")
                if stored_model and stored_model != self.embedding_model:
                    # Never silently mix vectors from incompatible embedding models.
                    force_full = True
            except Exception:  # noqa: BLE001
                pass

        if force_full:
            try:
                client.delete_collection(name=self.collection_name)
            except Exception:  # noqa: BLE001
                pass

        collection = self._get_or_create_collection()
        if not self.chunks:
            stats = IndexSyncStats(
                added=0,
                updated=0,
                unchanged=0,
                deleted=0,
                total_indexed=0,
                full_rebuilt=force_full,
            )
            self.last_index_stats = stats
            return stats

        existing_hashes: dict[str, str] = {}
        if not force_full and collection.count() > 0:
            # Fetch metadata only (no embedding vectors loaded into RAM).
            existing = collection.get(include=["metadatas"])
            for cid, meta in zip(
                existing.get("ids") or [],
                existing.get("metadatas") or [],
            ):
                meta_dict = meta or {}
                existing_hashes[str(cid)] = str(meta_dict.get("index_hash") or "")

        current_ids = {str(c["chunk_id"]) for c in self.chunks}
        to_add: list[dict[str, Any]] = []
        to_update: list[dict[str, Any]] = []
        unchanged = 0

        for chunk in self.chunks:
            cid = str(chunk["chunk_id"])
            new_hash = _compute_effective_index_hash(
                chunk,
                embedding_model=self.embedding_model,
            )
            if cid not in existing_hashes:
                to_add.append(chunk)
            elif existing_hashes[cid] != new_hash:
                to_update.append(chunk)
            else:
                unchanged += 1

        to_delete = [cid for cid in existing_hashes if cid not in current_ids]
        if to_delete:
            for start in range(0, len(to_delete), 500):
                collection.delete(ids=to_delete[start : start + 500])

        to_upsert = to_add + to_update
        if to_upsert:
            embedder = self._get_embedder(show_progress_bar=show_progress)
            if isinstance(embedder, E5Embedder):
                embedder.batch_size = effective_batch_size
                embedder.show_progress_bar = show_progress
            for start in range(0, len(to_upsert), effective_batch_size):
                batch = to_upsert[start : start + effective_batch_size]
                ids = [str(c["chunk_id"]) for c in batch]
                docs = [str(c["text_display"]) for c in batch]
                metadatas = [
                    _build_chroma_metadata(c, embedding_model=self.embedding_model)
                    for c in batch
                ]
                embeddings = embedder.embed_passages(docs)
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=docs,
                    metadatas=metadatas,
                )

        stats = IndexSyncStats(
            added=len(to_add),
            updated=len(to_update),
            unchanged=unchanged,
            deleted=len(to_delete),
            total_indexed=len(self.chunks),
            full_rebuilt=force_full,
        )
        self.last_index_stats = stats
        return stats

    def build_index(
        self,
        rebuild: bool = False,
        batch_size: int = 32,
        *,
        show_progress: bool = False,
    ) -> int:
        """Build or incrementally sync persistent ChromaDB embeddings, returning total chunks."""
        stats = self.sync_index(
            full_rebuild=rebuild,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        return stats.total_indexed

    def _search_bm25(
        self,
        normalized_query: str,
        limit: int,
        *,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[str, float]]:
        """Run BM25 over ``text_search``, filtering out zero-score and non-matching chunks."""
        if self._bm25 is None or not normalized_query:
            return []
        tokens = normalized_query.split()
        if not tokens:
            return []

        active_filters = filters or {}
        raw_scores = self._bm25.get_scores(tokens)
        scored: list[tuple[str, float]] = []
        for chunk, score in zip(self.chunks, raw_scores):
            if active_filters and not _chunk_matches_filters(chunk, active_filters):
                continue
            val = float(score)
            if val > 0.0:
                scored.append((str(chunk["chunk_id"]), val))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    def _search_dense(
        self,
        query: str,
        limit: int,
        *,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[str, float]]:
        """Run dense E5 cosine retrieval against ChromaDB (with consistent metadata filters)."""
        collection = self._get_or_create_collection()
        count = collection.count()
        if count == 0:
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' in '{self.chroma_dir}' is empty. "
                "Run `python -m src.retriever --build-index` first."
            )

        active_filters = filters or {}
        if active_filters:
            matching_count = sum(
                1 for chunk in self.chunks if _chunk_matches_filters(chunk, active_filters)
            )
            if matching_count == 0:
                return []
            n_results = min(limit, matching_count)
        else:
            n_results = min(limit, count)

        query_vec = self._get_embedder().embed_query(query)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": n_results,
            "include": ["distances"],
        }
        where_clause = build_chroma_where(active_filters)
        if where_clause is not None:
            query_kwargs["where"] = where_clause

        res = collection.query(**query_kwargs)
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]

        scored: list[tuple[str, float]] = []
        for chunk_id, dist in zip(ids, distances):
            raw = self._chunk_by_id.get(chunk_id)
            if raw is None:
                continue
            if active_filters and not _chunk_matches_filters(raw, active_filters):
                continue
            similarity = 1.0 - float(dist)
            scored.append((str(chunk_id), similarity))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def _resolve_rerank_mode(
        self,
        use_reranker: bool | None,
        rerank_mode: RerankMode | None,
    ) -> RerankMode:
        if rerank_mode is not None:
            if rerank_mode not in ("off", "auto", "always"):
                raise ValueError(f"Unsupported rerank_mode: {rerank_mode!r}")
            return rerank_mode
        if use_reranker is not None:
            return "always" if use_reranker else "off"
        return self.rerank_mode

    def _should_invoke_reranker(
        self,
        rerank_mode: RerankMode,
        best_dense_score: float | None,
    ) -> bool:
        if rerank_mode == "always":
            return True
        if rerank_mode == "auto":
            if best_dense_score is None:
                return False
            low, high = self.rerank_gray_zone
            return low <= best_dense_score <= high
        return False

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        rerank_mode: RerankMode | None = None,
        topic: str | None = None,
        author: str | None = None,
        book_title: str | None = None,
        source_type: str | None = None,
        max_chunks_per_doc: int | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked chunks with consistent metadata filters, diversity cap, and parents."""
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode: {mode!r}")

        t0 = time.perf_counter()
        cleaned_query = query.strip()
        normalized_query = normalize_arabic_search(cleaned_query)
        effective_rerank_mode = self._resolve_rerank_mode(use_reranker, rerank_mode)
        effective_max_per_doc = (
            self.max_chunks_per_doc if max_chunks_per_doc is None else max_chunks_per_doc
        )

        active_filters: dict[str, str] = {}
        for field_name, raw_val in (
            ("topic", topic),
            ("author", author),
            ("book_title", book_title),
            ("source_type", source_type),
        ):
            if raw_val and raw_val.strip():
                active_filters[field_name] = raw_val.strip()
        effective_topic = active_filters.get("topic")
        effective_author = active_filters.get("author")
        effective_book_title = active_filters.get("book_title")
        effective_source_type = active_filters.get("source_type")

        if not cleaned_query:
            threshold = self._active_threshold(mode, effective_rerank_mode == "always")
            return RetrievalResult(
                query=query,
                normalized_query="",
                mode=mode,
                reranked=False,
                rerank_mode=effective_rerank_mode,
                chunks=[],
                is_confident=False,
                best_score=0.0,
                confidence_threshold=threshold,
                confidence_reason="empty_query",
                best_dense_score=None,
                best_bm25_score=None,
                best_reranker_score=None,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                retrieval_ms=0.0,
                rerank_ms=0.0,
                topic_filter=effective_topic,
                author_filter=effective_author,
                book_title_filter=effective_book_title,
                source_type_filter=effective_source_type,
                active_filters=active_filters,
            )

        t_ret = time.perf_counter()
        bm25_hits: list[tuple[str, float]] = []
        dense_hits: list[tuple[str, float]] = []

        if mode in ("bm25", "hybrid"):
            bm25_limit = max(self.bm25_candidates, top_k * 3)
            bm25_hits = self._search_bm25(
                normalized_query,
                limit=bm25_limit,
                filters=active_filters,
            )

        if mode in ("dense", "hybrid"):
            dense_limit = max(self.dense_candidates, top_k * 3)
            dense_hits = self._search_dense(
                cleaned_query,
                limit=dense_limit,
                filters=active_filters,
            )

        bm25_score_map = dict(bm25_hits)
        bm25_rank_map = {cid: idx for idx, (cid, _) in enumerate(bm25_hits, start=1)}
        dense_score_map = dict(dense_hits)
        dense_rank_map = {cid: idx for idx, (cid, _) in enumerate(dense_hits, start=1)}

        best_bm25_score: float | None = (
            bm25_hits[0][1] if bm25_hits else (0.0 if mode in ("bm25", "hybrid") else None)
        )
        best_dense_score: float | None = dense_hits[0][1] if dense_hits else None

        rrf_scores: dict[str, float] = {}
        candidate_ids: list[str]
        primary_scores: dict[str, float]

        if mode == "bm25":
            candidate_ids = [cid for cid, _ in bm25_hits]
            primary_scores = bm25_score_map
        elif mode == "dense":
            candidate_ids = [cid for cid, _ in dense_hits]
            primary_scores = dense_score_map
        else:
            ranked_lists = [
                [cid for cid, _ in bm25_hits],
                [cid for cid, _ in dense_hits],
            ]
            rrf_scores = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k)
            candidate_ids = sorted(
                rrf_scores.keys(),
                key=lambda cid: (
                    -rrf_scores[cid],
                    -(dense_score_map.get(cid, -1e9)),
                    -(bm25_score_map.get(cid, -1e9)),
                    cid,
                ),
            )
            primary_scores = rrf_scores

        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        reranker_score_map: dict[str, float] = {}
        best_reranker_score: float | None = None
        did_rerank = False
        rerank_ms = 0.0
        should_rerank = self._should_invoke_reranker(effective_rerank_mode, best_dense_score)

        if should_rerank and candidate_ids:
            t_rr = time.perf_counter()
            # Cap candidates per doc entering reranking so one long chapter doesn't crowd the pool.
            pool_ids = apply_diversity_and_parent_dedup(
                candidate_ids,
                self._chunk_by_id,
                limit=max(self.rerank_top_n, top_k),
                max_per_doc=self.max_chunks_per_doc_pool,
                dedup_parents=False,
            )
            passages = [str(self._chunk_by_id[cid]["text_display"]) for cid in pool_ids]
            rerank_scores = self._get_reranker().score(cleaned_query, passages)
            reranker_score_map = dict(zip(pool_ids, rerank_scores))
            candidate_ids = sorted(
                pool_ids,
                key=lambda cid: (
                    -reranker_score_map[cid],
                    -(primary_scores.get(cid, -1e9)),
                    cid,
                ),
            )
            primary_scores = reranker_score_map
            best_reranker_score = reranker_score_map[candidate_ids[0]]
            did_rerank = True
            rerank_ms = (time.perf_counter() - t_rr) * 1000.0

        # Deduplicate identical parent_ids (keeping highest-scoring child) & cap chunks per doc.
        final_ids = apply_diversity_and_parent_dedup(
            candidate_ids,
            self._chunk_by_id,
            limit=top_k,
            max_per_doc=effective_max_per_doc,
            dedup_parents=True,
        )
        retrieved_chunks: list[RetrievedChunk] = []
        for rank, cid in enumerate(final_ids, start=1):
            raw = self._chunk_by_id[cid]
            parent_id = str(raw.get("parent_id") or cid)
            parent_rec = self._parents_by_id.get(parent_id)
            parent_text = (
                str(parent_rec["text_display"])
                if parent_rec is not None
                else str(raw["text_display"])
            )
            book_val = str(raw.get("book") or "")
            book_title_val = str(raw.get("book_title") or book_val)
            q_title_val = str(raw.get("question_title") or "")
            ch_title_val = str(raw.get("chapter_title") or q_title_val)
            retrieved_chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(raw["doc_id"]),
                    chunk_index=int(raw["chunk_index"]),
                    total_chunks=int(raw["total_chunks"]),
                    url=str(raw["url"]),
                    book=book_val,
                    section=str(raw.get("section") or ""),
                    topic=str(raw.get("topic") or ""),
                    parent_id=parent_id,
                    parent_text=parent_text,
                    source_type=str(raw.get("source_type") or "faq"),
                    book_id=str(raw.get("book_id") or "st_takla_faq_theology"),
                    book_title=book_title_val,
                    chapter_title=ch_title_val,
                    author=raw.get("author"),
                    question_number=raw.get("question_number"),
                    question_title=q_title_val,
                    references=list(raw.get("references") or []),
                    word_count=int(raw["word_count"]),
                    text_display=str(raw["text_display"]),
                    text_search=str(raw["text_search"]),
                    rank=rank,
                    score=float(primary_scores[cid]),
                    bm25_score=bm25_score_map.get(cid),
                    bm25_rank=bm25_rank_map.get(cid),
                    dense_score=dense_score_map.get(cid),
                    dense_rank=dense_rank_map.get(cid),
                    rrf_score=rrf_scores.get(cid),
                    reranker_score=reranker_score_map.get(cid),
                )
            )

        is_confident, best_score, threshold, reason = self._evaluate_confidence(
            mode=mode,
            did_rerank=did_rerank,
            rerank_mode=effective_rerank_mode,
            has_chunks=bool(retrieved_chunks),
            best_dense_score=best_dense_score,
            best_bm25_score=best_bm25_score,
            best_reranker_score=best_reranker_score,
        )

        return RetrievalResult(
            query=query,
            normalized_query=normalized_query,
            mode=mode,
            reranked=did_rerank,
            rerank_mode=effective_rerank_mode,
            chunks=retrieved_chunks,
            is_confident=is_confident,
            best_score=best_score,
            confidence_threshold=threshold,
            confidence_reason=reason,
            best_dense_score=best_dense_score,
            best_bm25_score=best_bm25_score,
            best_reranker_score=best_reranker_score,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            topic_filter=effective_topic,
            author_filter=effective_author,
            book_title_filter=effective_book_title,
            source_type_filter=effective_source_type,
            active_filters=active_filters,
        )

    def _active_threshold(self, mode: RetrievalMode, use_reranker: bool) -> float:
        if use_reranker:
            return self.reranker_confidence_threshold
        if mode in ("dense", "hybrid"):
            return self.dense_confidence_threshold
        return self.bm25_confidence_threshold

    def _evaluate_confidence(
        self,
        *,
        mode: RetrievalMode,
        did_rerank: bool,
        rerank_mode: RerankMode,
        has_chunks: bool,
        best_dense_score: float | None,
        best_bm25_score: float | None,
        best_reranker_score: float | None,
    ) -> tuple[bool, float, float, str]:
        threshold = self._active_threshold(mode, did_rerank)
        if not has_chunks:
            return False, 0.0, threshold, "no_candidates"

        if did_rerank and best_reranker_score is not None:
            ok = best_reranker_score >= self.reranker_confidence_threshold
            op = ">=" if ok else "<"
            tag = "reranker(auto)" if rerank_mode == "auto" else "reranker"
            reason = f"{tag}={best_reranker_score:.4f} {op} {threshold:.4f}"
            return ok, best_reranker_score, threshold, reason

        if mode in ("dense", "hybrid") and best_dense_score is not None:
            ok = best_dense_score >= self.dense_confidence_threshold
            op = ">=" if ok else "<"
            reason = f"dense_cosine={best_dense_score:.4f} {op} {threshold:.4f}"
            return ok, best_dense_score, threshold, reason

        bm25_val = best_bm25_score or 0.0
        ok = bm25_val > self.bm25_confidence_threshold
        op = ">" if ok else "<="
        reason = f"bm25={bm25_val:.4f} {op} {threshold:.4f}"
        return ok, bm25_val, threshold, reason


def _snippet(text: str, max_chars: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars].rstrip() + " ..."


def print_retrieval_result(result: RetrievalResult) -> None:
    """Print a readable UTF-8 diagnostic view of retrieved chunks and scores."""
    status = "CONFIDENT" if result.is_confident else "LOW CONFIDENCE / ABSTAIN"
    print("=" * 84)
    print(f"Query      : {result.query}")
    print(f"Normalized : {result.normalized_query}")
    print(
        f"Mode       : {result.mode} | rerank_mode={result.rerank_mode} "
        f"(reranked={result.reranked}) | latency={result.latency_ms:.1f} ms"
    )
    print(f"Gate       : {status} ({result.confidence_reason})")
    print(
        f"Best stages: dense={result.best_dense_score} | "
        f"bm25={result.best_bm25_score} | rerank={result.best_reranker_score}"
    )
    print("-" * 84)
    if not result.chunks:
        print("No chunks retrieved.")
        return

    for chunk in result.chunks:
        score_parts = [f"score={chunk.score:.4f}"]
        if chunk.dense_score is not None:
            score_parts.append(f"dense={chunk.dense_score:.4f}(#{chunk.dense_rank})")
        if chunk.bm25_score is not None:
            score_parts.append(f"bm25={chunk.bm25_score:.2f}(#{chunk.bm25_rank})")
        if chunk.rrf_score is not None:
            score_parts.append(f"rrf={chunk.rrf_score:.4f}")
        if chunk.reranker_score is not None:
            score_parts.append(f"rerank={chunk.reranker_score:.4f}")

        print(
            f"[{chunk.rank}] {chunk.chunk_id} ({chunk.chunk_index}/{chunk.total_chunks}) | "
            + " | ".join(score_parts)
        )
        print(f"    Title  : {chunk.question_title}")
        print(f"    Snippet: {_snippet(chunk.text_display)}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build ChromaDB E5 index and test hybrid Arabic retrieval from CLI.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="Path to preprocessed corpus.jsonl (default: data/processed/corpus.jsonl).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Persistent ChromaDB directory (default: chroma_db).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"SentenceTransformer model name (default: {DEFAULT_EMBEDDING_MODEL}).",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=DEFAULT_RERANKER_MODEL,
        help=f"CrossEncoder reranker model name (default: {DEFAULT_RERANKER_MODEL}).",
    )
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Incrementally build/sync persistent ChromaDB vectors from corpus.jsonl.",
    )
    parser.add_argument(
        "--rebuild",
        "--full-rebuild",
        dest="full_rebuild",
        action="store_true",
        help="Drop and rebuild the persistent ChromaDB dense index from scratch.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Torch device for embeddings/reranker (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size during index builds (default: 32).",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Show SentenceTransformer progress bar during index build.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Arabic query string to search from the CLI.",
    )
    parser.add_argument(
        "--mode",
        choices=("bm25", "dense", "hybrid"),
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to return (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=None,
        help="Optional doctrinal topic filter applied to both BM25 and Dense retrieval.",
    )
    parser.add_argument(
        "--author",
        type=str,
        default=None,
        help="Optional author filter applied to both BM25 and Dense retrieval.",
    )
    parser.add_argument(
        "--book-title",
        type=str,
        default=None,
        help="Optional book title filter applied to both BM25 and Dense retrieval.",
    )
    parser.add_argument(
        "--source-type",
        choices=("faq", "book", "book_qa"),
        default=None,
        help="Optional source type filter applied to both BM25 and Dense retrieval.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Shorthand for --rerank-mode always.",
    )
    parser.add_argument(
        "--rerank-mode",
        choices=("off", "auto", "always"),
        default=None,
        help=(
            "Cross-encoder reranking policy: 'off' (fast), 'auto' (gray-zone "
            "0.80..0.85 only), or 'always' (default: off)."
        ),
    )
    parser.add_argument(
        "--dense-threshold",
        type=float,
        default=DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
        help=f"Dense cosine confidence threshold (default: {DEFAULT_DENSE_CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--reranker-threshold",
        type=float,
        default=DEFAULT_RERANKER_CONFIDENCE_THRESHOLD,
        help=(
            "Cross-encoder confidence threshold when --rerank is enabled "
            f"(default: {DEFAULT_RERANKER_CONFIDENCE_THRESHOLD})."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.build_index and not args.full_rebuild and not args.query:
        parser.print_help()
        return 0

    effective_rerank_mode: RerankMode = (
        args.rerank_mode
        if args.rerank_mode is not None
        else ("always" if args.rerank else "off")
    )

    retriever = HybridRetriever(
        corpus_path=args.corpus,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        device=args.device,
        embed_batch_size=args.batch_size,
        rerank_mode=effective_rerank_mode,
        dense_confidence_threshold=args.dense_threshold,
        reranker_confidence_threshold=args.reranker_threshold,
    )

    if args.build_index or args.full_rebuild:
        t0 = time.perf_counter()
        stats = retriever.sync_index(
            full_rebuild=args.full_rebuild,
            batch_size=args.batch_size,
            show_progress=args.progress,
        )
        elapsed = time.perf_counter() - t0
        action = "Full-rebuilt" if stats.full_rebuilt else "Synced"
        print(
            f"{action} ChromaDB index '{args.collection}' in {args.chroma_dir} "
            f"(added={stats.added}, updated={stats.updated}, unchanged={stats.unchanged}, "
            f"deleted={stats.deleted}, total={stats.total_indexed}) in {elapsed:.2f}s."
        )

    if args.query:
        result = retriever.search(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            rerank_mode=effective_rerank_mode,
            topic=args.topic,
            author=args.author,
            book_title=args.book_title,
            source_type=args.source_type,
        )
        print_retrieval_result(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
