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
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from rank_bm25 import BM25Okapi

from src.preprocess import DEFAULT_OUTPUT_PATH as DEFAULT_CORPUS_PATH
from src.preprocess import configure_stdio_utf8, normalize_arabic_search

DEFAULT_CHROMA_DIR = Path("chroma_db")
DEFAULT_COLLECTION_NAME = "coptic_creed_chunks"

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

DEFAULT_BM25_CANDIDATES = 20
DEFAULT_DENSE_CANDIDATES = 20
DEFAULT_RRF_K = 60
DEFAULT_RERANK_TOP_N = 12
DEFAULT_TOP_K = 5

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


class E5Embedder:
    """Lazy-loaded SentenceTransformer embedder enforcing E5 passage/query prefixes."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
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
            show_progress_bar=False,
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


@dataclass
class RetrievedChunk:
    """A retrieved corpus chunk annotated with per-stage and final ranking scores."""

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
    topic_filter: str | None = None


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


def _build_chroma_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Build ChromaDB-safe scalar metadata for a corpus chunk."""
    q_num = chunk.get("question_number")
    return {
        "doc_id": str(chunk["doc_id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "total_chunks": int(chunk["total_chunks"]),
        "question_number": int(q_num) if q_num is not None else -1,
        "question_title": str(chunk.get("question_title") or ""),
        "section": str(chunk.get("section") or ""),
        "topic": str(chunk.get("topic") or ""),
        "url": str(chunk.get("url") or ""),
    }


class HybridRetriever:
    """Hybrid Arabic retriever with in-memory BM25, persistent ChromaDB E5, RRF, and reranking."""

    def __init__(
        self,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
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
        dense_confidence_threshold: float = DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
        reranker_confidence_threshold: float = DEFAULT_RERANKER_CONFIDENCE_THRESHOLD,
        bm25_confidence_threshold: float = DEFAULT_BM25_CONFIDENCE_THRESHOLD,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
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

        self.dense_confidence_threshold = dense_confidence_threshold
        self.reranker_confidence_threshold = reranker_confidence_threshold
        self.bm25_confidence_threshold = bm25_confidence_threshold

        self._embedder: Embedder | None = embedder
        self._reranker: Reranker | None = reranker
        self._chroma_client: Any = None

        self.chunks: list[dict[str, Any]] = load_corpus(self.corpus_path)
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

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = E5Embedder(model_name=self.embedding_model)
        return self._embedder

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(model_name=self.reranker_model)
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
            metadata={"hnsw:space": "cosine"},
        )

    def build_index(self, rebuild: bool = False, batch_size: int = 32) -> int:
        """Embed all corpus chunks (``text_display``) into persistent ChromaDB."""
        client = self._get_chroma_client()
        if rebuild:
            try:
                client.delete_collection(name=self.collection_name)
            except Exception:  # noqa: BLE001
                pass

        collection = self._get_or_create_collection()
        if not self.chunks:
            return 0

        embedder = self._get_embedder()
        total_indexed = 0

        for start in range(0, len(self.chunks), batch_size):
            batch = self.chunks[start : start + batch_size]
            ids = [str(c["chunk_id"]) for c in batch]
            docs = [str(c["text_display"]) for c in batch]
            metadatas = [_build_chroma_metadata(c) for c in batch]
            embeddings = embedder.embed_passages(docs)
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=docs,
                metadatas=metadatas,
            )
            total_indexed += len(batch)

        return total_indexed

    def _search_bm25(
        self,
        normalized_query: str,
        limit: int,
        *,
        topic: str | None = None,
    ) -> list[tuple[str, float]]:
        """Run BM25 over ``text_search``, filtering out zero-score and off-topic chunks."""
        if self._bm25 is None or not normalized_query:
            return []
        tokens = normalized_query.split()
        if not tokens:
            return []

        raw_scores = self._bm25.get_scores(tokens)
        scored: list[tuple[str, float]] = []
        for chunk, score in zip(self.chunks, raw_scores):
            if topic is not None and str(chunk.get("topic") or "").strip() != topic:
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
        topic: str | None = None,
    ) -> list[tuple[str, float]]:
        """Run dense E5 cosine retrieval against ChromaDB (with optional topic filter)."""
        collection = self._get_or_create_collection()
        count = collection.count()
        if count == 0:
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' in '{self.chroma_dir}' is empty. "
                "Run `python -m src.retriever --build-index` first."
            )

        if topic is not None:
            matching_count = sum(
                1 for chunk in self.chunks if str(chunk.get("topic") or "").strip() == topic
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
        if topic is not None:
            query_kwargs["where"] = {"topic": topic}

        res = collection.query(**query_kwargs)
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]

        scored: list[tuple[str, float]] = []
        for chunk_id, dist in zip(ids, distances):
            raw = self._chunk_by_id.get(chunk_id)
            if raw is None:
                continue
            if topic is not None and str(raw.get("topic") or "").strip() != topic:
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
    ) -> RetrievalResult:
        """Retrieve ranked chunks with per-stage scores, optional topic filter, and gating."""
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode: {mode!r}")

        t0 = time.perf_counter()
        cleaned_query = query.strip()
        normalized_query = normalize_arabic_search(cleaned_query)
        effective_rerank_mode = self._resolve_rerank_mode(use_reranker, rerank_mode)
        effective_topic = topic.strip() if topic and topic.strip() else None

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
                topic_filter=effective_topic,
            )

        bm25_hits: list[tuple[str, float]] = []
        dense_hits: list[tuple[str, float]] = []

        if mode in ("bm25", "hybrid"):
            bm25_limit = max(self.bm25_candidates, top_k)
            bm25_hits = self._search_bm25(
                normalized_query,
                limit=bm25_limit,
                topic=effective_topic,
            )

        if mode in ("dense", "hybrid"):
            dense_limit = max(self.dense_candidates, top_k)
            dense_hits = self._search_dense(
                cleaned_query,
                limit=dense_limit,
                topic=effective_topic,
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

        reranker_score_map: dict[str, float] = {}
        best_reranker_score: float | None = None
        did_rerank = False
        should_rerank = self._should_invoke_reranker(effective_rerank_mode, best_dense_score)

        if should_rerank and candidate_ids:
            pool_ids = candidate_ids[: max(self.rerank_top_n, top_k)]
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

        final_ids = candidate_ids[:top_k]
        retrieved_chunks: list[RetrievedChunk] = []
        for rank, cid in enumerate(final_ids, start=1):
            raw = self._chunk_by_id[cid]
            retrieved_chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(raw["doc_id"]),
                    chunk_index=int(raw["chunk_index"]),
                    total_chunks=int(raw["total_chunks"]),
                    url=str(raw["url"]),
                    book=str(raw["book"]),
                    section=str(raw["section"]),
                    topic=str(raw.get("topic") or ""),
                    author=raw.get("author"),
                    question_number=raw.get("question_number"),
                    question_title=str(raw["question_title"]),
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
            topic_filter=effective_topic,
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
        help="Build (upsert) the persistent ChromaDB dense index from corpus.jsonl.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop and rebuild the persistent ChromaDB dense index from scratch.",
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

    if not args.build_index and not args.rebuild and not args.query:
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
        rerank_mode=effective_rerank_mode,
        dense_confidence_threshold=args.dense_threshold,
        reranker_confidence_threshold=args.reranker_threshold,
    )

    if args.build_index or args.rebuild:
        t0 = time.perf_counter()
        indexed = retriever.build_index(rebuild=args.rebuild)
        elapsed = time.perf_counter() - t0
        action = "Rebuilt" if args.rebuild else "Built"
        print(
            f"{action} ChromaDB index '{args.collection}' in {args.chroma_dir} "
            f"with {indexed} chunks in {elapsed:.2f}s."
        )

    if args.query:
        result = retriever.search(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            rerank_mode=effective_rerank_mode,
            topic=args.topic,
        )
        print_retrieval_result(result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
