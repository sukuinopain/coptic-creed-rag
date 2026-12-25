"""Fast offline unit tests for hybrid retrieval, RRF, reranking, and confidence gating."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.preprocess import (
    TOPIC_INCARNATION,
    TOPIC_SACRAMENTS,
    TOPIC_TRADITION,
    TOPIC_TRINITY,
    normalize_arabic_search,
)
from src.retriever import (
    DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
    DEFAULT_RERANK_GRAY_ZONE_HIGH,
    DEFAULT_RERANK_GRAY_ZONE_LOW,
    DEFAULT_RERANKER_CONFIDENCE_THRESHOLD,
    E5Embedder,
    HybridRetriever,
    reciprocal_rank_fusion,
)


class FakeEmbedder:
    """Deterministic bag-of-keywords normalized embedder for fast offline ChromaDB tests."""

    TOPICS = (
        ("معموديه", "الماء", "الروح", "المعموديه"),
        ("شفاعه", "القديسين", "الكفاريه", "التوسليه"),
        ("التثليث", "التوحيد", "الاقانيم", "واحد"),
        ("الايقونات", "الصور", "اكرام"),
        ("التجسد", "اللاهوت", "الناسوت", "الصليب"),
    )

    def __init__(self) -> None:
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _encode_one(self, text: str) -> list[float]:
        norm = normalize_arabic_search(text)
        tokens = set(norm.split())
        vec = []
        for group in self.TOPICS:
            hits = sum(1.0 for kw in group if kw in tokens)
            vec.append(hits)
        # Put a small residual orthogonal slot so out-of-scope queries stay well-defined
        # and orthogonal to all in-domain topics.
        if sum(vec) == 0.0:
            vec.append(1.0)
        else:
            vec.append(0.0)
        norm_val = math.sqrt(sum(x * x for x in vec))
        return [x / norm_val for x in vec]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.passage_calls.append(list(texts))
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        self.query_calls.append(query)
        return self._encode_one(query)


class FakeReranker:
    """Deterministic reranker scoring passages by keyword boost."""

    def __init__(self, preferred_substring: str, high_score: float = 2.5, low_score: float = -1.5):
        self.preferred_substring = preferred_substring
        self.high_score = high_score
        self.low_score = low_score
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [
            self.high_score if self.preferred_substring in p else self.low_score
            for p in passages
        ]


def _write_sample_corpus(path: Path) -> Path:
    entries = [
        (
            "doc_baptism__chunk_01",
            "doc_baptism",
            22,
            TOPIC_SACRAMENTS,
            "سر المعمودية",
            "سر المعمودية هو الولادة الجديدة من الماء والروح القدس لدخول ملكوت الله (يو 3: 5).",
        ),
        (
            "doc_intercession__chunk_01",
            "doc_intercession",
            5,
            TOPIC_TRADITION,
            "الفرق بين شفاعة المسيح وشفاعة القديسين",
            "شفاعة المسيح شفاعة كفارية وحيدة، أما شفاعة القديسين فهي شفاعة توسلية لأجلنا.",
        ),
        (
            "doc_trinity__chunk_01",
            "doc_trinity",
            12,
            TOPIC_TRINITY,
            "التثليث والتوحيد في المسيحية",
            "نؤمن بإله واحد مثلث الأقانيم: الآب والابن والروح القدس، جوهر واحد بلا شرك.",
        ),
        (
            "doc_icons__chunk_01",
            "doc_icons",
            11,
            TOPIC_TRADITION,
            "إكرام الصور والأيقونات",
            "الكنيسة القبطية تكرم الصور والأيقونات إكرامًا لأصحابها ولا تعبد الصور أبدًا.",
        ),
        (
            "doc_incarnation__chunk_01",
            "doc_incarnation",
            17,
            TOPIC_INCARNATION,
            "التجسد الإلهي واللاهوت والناسوت",
            "المسيح أخذ ناسوتًا كاملًا متحدًا باللاهوت، والذي ذاق الموت على الصليب هو الناسوت.",
        ),
    ]

    with path.open("w", encoding="utf-8") as fh:
        for cid, did, qn, topic, title, body in entries:
            display = f"{title}\n\n{body}"
            record = {
                "chunk_id": cid,
                "doc_id": did,
                "chunk_index": 1,
                "total_chunks": 1,
                "url": f"https://st-takla.org/{did}.html",
                "book": "سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)",
                "section": "أسئلة اللاهوت والإيمان والعقيدة",
                "topic": topic,
                "author": None,
                "question_number": qn,
                "question_title": title,
                "references": ["مرجع اختباري"],
                "word_count": len(display.split()),
                "text_display": display,
                "text_search": normalize_arabic_search(display),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def test_reciprocal_rank_fusion_combines_ranks_correctly() -> None:
    fused = reciprocal_rank_fusion(
        [["a", "b", "c"], ["b", "a", "d"]],
        k=60,
    )
    assert math.isclose(fused["a"], 1 / 61 + 1 / 62)
    assert math.isclose(fused["b"], 1 / 62 + 1 / 61)
    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]


def test_e5_embedder_applies_strict_passage_and_query_prefixes() -> None:
    recorded: list[tuple[object, bool]] = []

    class DummySentenceTransformer:
        def encode(
            self,
            inputs: object,
            *,
            normalize_embeddings: bool = False,
            **_kwargs: object,
        ) -> list[list[float]] | list[float]:
            recorded.append((inputs, normalize_embeddings))
            if isinstance(inputs, list):
                return [[1.0, 0.0] for _ in inputs]
            return [1.0, 0.0]

    embedder = E5Embedder()
    embedder._model = DummySentenceTransformer()

    passages_out = embedder.embed_passages(["نص عربي أول", "نص عربي ثانٍ"])
    query_out = embedder.embed_query("  ما هو سر المعمودية؟  ")

    assert passages_out == [[1.0, 0.0], [1.0, 0.0]]
    assert query_out == [1.0, 0.0]
    assert recorded[0] == (["passage: نص عربي أول", "passage: نص عربي ثانٍ"], True)
    assert recorded[1] == ("query: ما هو سر المعمودية؟", True)


def test_hybrid_retriever_modes_confidence_gate_and_lazy_reranker(tmp_path: Path) -> None:
    corpus_path = _write_sample_corpus(tmp_path / "corpus.jsonl")
    chroma_dir = tmp_path / "chroma_db"
    fake_embedder = FakeEmbedder()
    fake_reranker = FakeReranker(preferred_substring="الأيقونات", high_score=2.2, low_score=-1.0)

    retriever = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        use_reranker=False,
        dense_confidence_threshold=0.78,
        reranker_confidence_threshold=0.0,
        embedder=fake_embedder,
        reranker=fake_reranker,
    )

    indexed = retriever.build_index(rebuild=True)
    assert indexed == 5
    # Verify raw display text (with punctuation/diacritics) was passed to embed_passages.
    assert any("(يو 3: 5)" in text for text in fake_embedder.passage_calls[0])

    # 1. BM25-only matches Egyptian spelling query via normalize_arabic_search (شفاعه -> شفاعة).
    bm25_res = retriever.search("شفاعه القديسين", mode="bm25", top_k=3)
    assert bm25_res.mode == "bm25"
    assert bm25_res.is_confident is True
    assert bm25_res.chunks[0].chunk_id == "doc_intercession__chunk_01"
    assert bm25_res.best_bm25_score is not None and bm25_res.best_bm25_score > 0.0
    assert bm25_res.best_dense_score is None
    assert not fake_reranker.calls  # Lazy reranker untouched.

    # 2. Dense-only retrieves the matching topic with cosine similarity ~1.0.
    dense_res = retriever.search("المعمودية من الماء والروح", mode="dense", top_k=3)
    assert dense_res.is_confident is True
    assert dense_res.chunks[0].chunk_id == "doc_baptism__chunk_01"
    assert dense_res.best_dense_score is not None and dense_res.best_dense_score > 0.95
    assert dense_res.best_bm25_score is None

    # 3. Hybrid RRF combines BM25 + Dense and exposes all raw stage scores.
    hybrid_res = retriever.search("التثليث والتوحيد الاقانيم", mode="hybrid", top_k=3)
    assert hybrid_res.mode == "hybrid"
    assert hybrid_res.reranked is False
    assert hybrid_res.is_confident is True
    assert hybrid_res.chunks[0].chunk_id == "doc_trinity__chunk_01"
    assert hybrid_res.chunks[0].rrf_score is not None
    assert hybrid_res.best_dense_score is not None and hybrid_res.best_dense_score >= 0.78
    assert hybrid_res.best_bm25_score is not None and hybrid_res.best_bm25_score > 0.0
    assert hybrid_res.best_reranker_score is None
    assert not fake_reranker.calls

    # 4. Out-of-scope query triggers confidence abstention gate (dense cosine ~0.0 < 0.78).
    oos_res = retriever.search("كيف أطبخ الكشري المصري؟", mode="hybrid", top_k=3)
    assert oos_res.is_confident is False
    assert oos_res.best_dense_score is not None and oos_res.best_dense_score < 0.78
    assert oos_res.best_bm25_score == 0.0
    assert "< 0.7800" in oos_res.confidence_reason

    # 5. Enabling reranker overrides order and gates on reranker score.
    reranked_res = retriever.search(
        "التثليث والتوحيد",
        mode="hybrid",
        top_k=3,
        use_reranker=True,
    )
    assert reranked_res.reranked is True
    assert len(fake_reranker.calls) == 1
    assert reranked_res.chunks[0].chunk_id == "doc_icons__chunk_01"
    assert reranked_res.best_reranker_score == pytest.approx(2.2)
    assert reranked_res.is_confident is True
    assert "reranker=" in reranked_res.confidence_reason

    # 6. Empty query fails confidence gate gracefully without crashing.
    empty_res = retriever.search("   ", mode="hybrid")
    assert empty_res.is_confident is False
    assert empty_res.chunks == []
    assert empty_res.confidence_reason == "empty_query"


def test_calibrated_default_threshold_and_auto_gray_zone_reranking(tmp_path: Path) -> None:
    assert DEFAULT_DENSE_CONFIDENCE_THRESHOLD == pytest.approx(0.82)
    assert DEFAULT_RERANKER_CONFIDENCE_THRESHOLD == pytest.approx(-1.0)
    assert DEFAULT_RERANK_GRAY_ZONE_LOW == pytest.approx(0.80)
    assert DEFAULT_RERANK_GRAY_ZONE_HIGH == pytest.approx(0.85)

    corpus_path = _write_sample_corpus(tmp_path / "corpus.jsonl")
    chroma_dir = tmp_path / "chroma_db"

    class ControlledCosineEmbedder:
        """Controls exact cosine similarity against a fixed unit passage vector."""

        def __init__(self, target_cos: float = 0.90) -> None:
            self.target_cos = target_cos

        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            c = self.target_cos
            s = math.sqrt(max(0.0, 1.0 - c * c))
            return [c, s]

    embedder = ControlledCosineEmbedder()
    reranker = FakeReranker(preferred_substring="الأيقونات", high_score=-2.5, low_score=-3.0)

    retriever = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        rerank_mode="auto",
        embedder=embedder,
        reranker=reranker,
    )
    retriever.build_index(rebuild=True)

    # 1. Clear in-scope (> 0.85): skips reranker (fast path) and passes calibrated 0.82 gate.
    embedder.target_cos = 0.89
    high_res = retriever.search("التثليث والتوحيد", mode="hybrid", top_k=3)
    assert high_res.rerank_mode == "auto"
    assert high_res.reranked is False
    assert high_res.is_confident is True
    assert len(reranker.calls) == 0

    # 2. Clear out-of-scope (< 0.80): skips reranker (fast path) and abstains.
    embedder.target_cos = 0.74
    low_res = retriever.search("الكشري المصري", mode="hybrid", top_k=3)
    assert low_res.reranked is False
    assert low_res.is_confident is False
    assert len(reranker.calls) == 0

    # 3. Gray-zone (0.80 <= 0.82 <= 0.85): triggers reranker and abstains on logit (-2.5 < -1.0).
    embedder.target_cos = 0.82
    gray_oos = retriever.search("الصوم الكبير والبصخة", mode="hybrid", top_k=3)
    assert gray_oos.reranked is True
    assert gray_oos.is_confident is False
    assert "reranker(auto)=" in gray_oos.confidence_reason
    assert len(reranker.calls) == 1

    # 4. Gray-zone with colloquial in-scope logit (-0.40 >= -1.0): triggers reranker and passes!
    reranker.high_score = -0.40
    embedder.target_cos = 0.83
    gray_ok = retriever.search("صور القديسين والايقونات", mode="hybrid", top_k=3)
    assert gray_ok.reranked is True
    assert gray_ok.is_confident is True
    assert gray_ok.chunks[0].chunk_id == "doc_icons__chunk_01"
    assert len(reranker.calls) == 2


def test_topic_filter_applies_consistently_to_bm25_dense_and_hybrid(tmp_path: Path) -> None:
    corpus_path = _write_sample_corpus(tmp_path / "corpus.jsonl")
    chroma_dir = tmp_path / "chroma_db"
    retriever = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        dense_confidence_threshold=0.5,
        embedder=FakeEmbedder(),
    )
    retriever.build_index(rebuild=True)

    assert retriever.get_topic_counts()[TOPIC_TRADITION] == 2
    assert TOPIC_SACRAMENTS in retriever.available_topics

    # Query mentions Trinity + Baptism, filtered strictly to Sacraments -> NEVER leaks Trinity.
    for mode in ("bm25", "dense", "hybrid"):
        res = retriever.search(
            "التثليث والأقانيم وسر المعمودية والروح",
            mode=mode,  # type: ignore[arg-type]
            top_k=5,
            topic=TOPIC_SACRAMENTS,
        )
        assert res.topic_filter == TOPIC_SACRAMENTS
        assert len(res.chunks) == 1
        assert all(c.topic == TOPIC_SACRAMENTS for c in res.chunks)
        assert res.chunks[0].chunk_id == "doc_baptism__chunk_01"

    # Filtering to Tradition returns only Tradition docs (max 2).
    trad_res = retriever.search(
        "شفاعة القديسين والصور",
        mode="hybrid",
        top_k=5,
        topic=TOPIC_TRADITION,
    )
    assert 1 <= len(trad_res.chunks) <= 2
    assert all(c.topic == TOPIC_TRADITION for c in trad_res.chunks)

    # Filtering by a topic with zero matching chunks returns empty cleanly (no ChromaDB error).
    empty_topic = retriever.search("التثليث", mode="hybrid", top_k=5, topic="موضوع غير موجود")
    assert empty_topic.chunks == []
    assert empty_topic.is_confident is False
    assert empty_topic.topic_filter == "موضوع غير موجود"
