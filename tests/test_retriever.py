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
    apply_diversity_and_parent_dedup,
    build_chroma_where,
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


def test_chroma_where_builder_handles_0_1_and_multi_filters() -> None:
    assert build_chroma_where({}) is None
    # Single filter MUST be flat dict (ChromaDB rejects 1-element $and).
    assert build_chroma_where({"topic": "الثالوث واللاهوت"}) == {"topic": "الثالوث واللاهوت"}
    multi = build_chroma_where(
        {
            "topic": "التجسد ولاهوت المسيح",
            "author": "قداسة البابا شنودة الثالث",
        }
    )
    assert multi == {
        "$and": [
            {"topic": "التجسد ولاهوت المسيح"},
            {"author": "قداسة البابا شنودة الثالث"},
        ]
    }


def test_parent_expansion_diversity_cap_multi_filters_and_incremental_sync(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    parents_path = tmp_path / "parents.jsonl"
    chroma_dir = tmp_path / "chroma_db"

    parent_1_text = (
        "النص الأب الكامل الأول حول طبيعة المسيح والتجسد واللاهوت والناسوت "
        "مع شاهد كتابي موسع في الأب فقط (عب 7: 26)."
    )
    parent_2_text = "النص الأب الكامل الثاني حول التجسد واللاهوت والناسوت في فصل آخر."

    parents_records = [
        {
            "parent_id": "book_ch1__parent_01",
            "doc_id": "book_ch1",
            "text_display": parent_1_text,
        },
        {
            "parent_id": "book_ch1__parent_02",
            "doc_id": "book_ch1",
            "text_display": parent_2_text,
        },
    ]
    parents_path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in parents_records) + "\n",
        encoding="utf-8",
    )

    # 4 children from book_ch1 (2 share parent_01, 1 parent_02, 1 parent_03)
    # + 1 FAQ doc on same topic (different author/source_type)
    # + 2 other-topic docs so BM25 IDF is realistic.
    rows = [
        {
            "chunk_id": "book_ch1__chunk_01",
            "doc_id": "book_ch1",
            "parent_id": "book_ch1__parent_01",
            "chunk_index": 1,
            "total_chunks": 4,
            "url": "https://st-takla.org/book_ch1.html",
            "book": "طبيعة المسيح",
            "book_id": "nature",
            "book_title": "طبيعة المسيح",
            "chapter_title": "الفصل الأول",
            "section": "طبيعة المسيح",
            "topic": TOPIC_INCARNATION,
            "author": "قداسة البابا شنودة الثالث",
            "source_type": "book",
            "question_number": 1,
            "question_title": "الفصل الأول",
            "references": [],
            "word_count": 10,
            "text_display": "التجسد واللاهوت والناسوت والصليب في المقطع الأول.",
            "text_search": normalize_arabic_search(
                "التجسد واللاهوت والناسوت والصليب في المقطع الأول"
            ),
            "content_hash": "hash_c1",
        },
        {
            "chunk_id": "book_ch1__chunk_02",
            "doc_id": "book_ch1",
            "parent_id": "book_ch1__parent_01",
            "chunk_index": 2,
            "total_chunks": 4,
            "url": "https://st-takla.org/book_ch1.html",
            "book": "طبيعة المسيح",
            "book_id": "nature",
            "book_title": "طبيعة المسيح",
            "chapter_title": "الفصل الأول",
            "section": "طبيعة المسيح",
            "topic": TOPIC_INCARNATION,
            "author": "قداسة البابا شنودة الثالث",
            "source_type": "book",
            "question_number": 1,
            "question_title": "الفصل الأول",
            "references": [],
            "word_count": 10,
            "text_display": "التجسد واللاهوت في المقطع الثاني من نفس الأب.",
            "text_search": normalize_arabic_search("التجسد واللاهوت في المقطع الثاني من نفس الأب"),
            "content_hash": "hash_c2",
        },
        {
            "chunk_id": "book_ch1__chunk_03",
            "doc_id": "book_ch1",
            "parent_id": "book_ch1__parent_02",
            "chunk_index": 3,
            "total_chunks": 4,
            "url": "https://st-takla.org/book_ch1.html",
            "book": "طبيعة المسيح",
            "book_id": "nature",
            "book_title": "طبيعة المسيح",
            "chapter_title": "الفصل الأول",
            "section": "طبيعة المسيح",
            "topic": TOPIC_INCARNATION,
            "author": "قداسة البابا شنودة الثالث",
            "source_type": "book",
            "question_number": 1,
            "question_title": "الفصل الأول",
            "references": [],
            "word_count": 10,
            "text_display": "التجسد واللاهوت والناسوت في الأب الثاني.",
            "text_search": normalize_arabic_search("التجسد واللاهوت والناسوت في الأب الثاني"),
            "content_hash": "hash_c3",
        },
        {
            "chunk_id": "book_ch1__chunk_04",
            "doc_id": "book_ch1",
            "parent_id": "book_ch1__parent_03",
            "chunk_index": 4,
            "total_chunks": 4,
            "url": "https://st-takla.org/book_ch1.html",
            "book": "طبيعة المسيح",
            "book_id": "nature",
            "book_title": "طبيعة المسيح",
            "chapter_title": "الفصل الأول",
            "section": "طبيعة المسيح",
            "topic": TOPIC_INCARNATION,
            "author": "قداسة البابا شنودة الثالث",
            "source_type": "book",
            "question_number": 1,
            "question_title": "الفصل الأول",
            "references": [],
            "word_count": 10,
            "text_display": "التجسد واللاهوت والناسوت في الأب الثالث.",
            "text_search": normalize_arabic_search("التجسد واللاهوت والناسوت في الأب الثالث"),
            "content_hash": "hash_c4",
        },
        {
            "chunk_id": "faq_inc__chunk_01",
            "doc_id": "faq_inc",
            "parent_id": "faq_inc__chunk_01",
            "chunk_index": 1,
            "total_chunks": 1,
            "url": "https://st-takla.org/faq_inc.html",
            "book": "سنوات مع إيميلات الناس!",
            "book_id": "st_takla_faq_theology",
            "book_title": "سنوات مع إيميلات الناس!",
            "chapter_title": "سؤال التجسد",
            "section": "عقيدة",
            "topic": TOPIC_INCARNATION,
            "author": "موقع الأنبا تكلاهيمانوت",
            "source_type": "faq",
            "question_number": 16,
            "question_title": "سؤال التجسد",
            "references": [],
            "word_count": 10,
            "text_display": "التجسد واللاهوت والناسوت والصليب في سؤال الموقع.",
            "text_search": normalize_arabic_search(
                "التجسد واللاهوت والناسوت والصليب في سؤال الموقع"
            ),
            "content_hash": "hash_f1",
        },
        {
            "chunk_id": "faq_bap__chunk_01",
            "doc_id": "faq_bap",
            "parent_id": "faq_bap__chunk_01",
            "chunk_index": 1,
            "total_chunks": 1,
            "url": "https://st-takla.org/faq_bap.html",
            "book": "سنوات مع إيميلات الناس!",
            "book_id": "st_takla_faq_theology",
            "book_title": "سنوات مع إيميلات الناس!",
            "chapter_title": "سر المعمودية",
            "section": "عقيدة",
            "topic": TOPIC_SACRAMENTS,
            "author": "موقع الأنبا تكلاهيمانوت",
            "source_type": "faq",
            "question_number": 22,
            "question_title": "سر المعمودية",
            "references": [],
            "word_count": 8,
            "text_display": "سر المعمودية بالماء والروح القدس لدخول الملكوت.",
            "text_search": normalize_arabic_search(
                "سر المعمودية بالماء والروح القدس لدخول الملكوت"
            ),
            "content_hash": "hash_b1",
        },
        {
            "chunk_id": "faq_ico__chunk_01",
            "doc_id": "faq_ico",
            "parent_id": "faq_ico__chunk_01",
            "chunk_index": 1,
            "total_chunks": 1,
            "url": "https://st-takla.org/faq_ico.html",
            "book": "سنوات مع إيميلات الناس!",
            "book_id": "st_takla_faq_theology",
            "book_title": "سنوات مع إيميلات الناس!",
            "chapter_title": "إكرام الصور",
            "section": "عقيدة",
            "topic": TOPIC_TRADITION,
            "author": "موقع الأنبا تكلاهيمانوت",
            "source_type": "faq",
            "question_number": 11,
            "question_title": "إكرام الصور",
            "references": [],
            "word_count": 8,
            "text_display": "إكرام الصور والأيقونات والشفاعة التوسلية للقديسين.",
            "text_search": normalize_arabic_search(
                "إكرام الصور والأيقونات والشفاعة التوسلية للقديسين"
            ),
            "content_hash": "hash_i1",
        },
    ]
    corpus_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    embedder = FakeEmbedder()
    retriever = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        dense_confidence_threshold=0.5,
        max_chunks_per_doc=2,
        embedder=embedder,
    )

    # 1. Incremental sync run #1: embeds all 7 chunks.
    stats1 = retriever.sync_index()
    assert stats1.added == 7
    assert stats1.updated == 0
    assert stats1.unchanged == 0
    assert stats1.deleted == 0
    assert len(embedder.passage_calls) == 1

    # 2. Incremental sync run #2 (no edits): 0 new embeddings computed!
    stats2 = retriever.sync_index()
    assert stats2.added == 0
    assert stats2.updated == 0
    assert stats2.unchanged == 7
    assert stats2.deleted == 0
    assert len(embedder.passage_calls) == 1  # Still 1 call total!

    # 3. Diversity cap (max 2 per doc) + parent_id dedup + parent_text expansion.
    res = retriever.search("التجسد واللاهوت والناسوت والصليب", mode="hybrid", top_k=5)
    doc_counts: dict[str, int] = {}
    parent_ids_seen: list[str] = []
    for ch in res.chunks:
        doc_counts[ch.doc_id] = doc_counts.get(ch.doc_id, 0) + 1
        parent_ids_seen.append(ch.parent_id)
    assert doc_counts.get("book_ch1", 0) <= 2
    assert len(parent_ids_seen) == len(set(parent_ids_seen))
    assert "faq_inc" in doc_counts
    # Verify parent_text expanded from parents.jsonl (contains verse only in parent).
    p1_hits = [c for c in res.chunks if c.parent_id == "book_ch1__parent_01"]
    assert p1_hits and "(عب 7: 26)" in p1_hits[0].parent_text

    # 4. Multi-filter (2+ filters -> $and) applied consistently across BM25, Dense, and Hybrid!
    for mode in ("bm25", "dense", "hybrid"):
        filtered = retriever.search(
            "التجسد واللاهوت والناسوت",
            mode=mode,  # type: ignore[arg-type]
            top_k=5,
            topic=TOPIC_INCARNATION,
            author="قداسة البابا شنودة الثالث",
            book_title="طبيعة المسيح",
            source_type="book",
        )
        assert len(filtered.chunks) >= 1
        assert all(c.source_type == "book" for c in filtered.chunks)
        assert all(c.author == "قداسة البابا شنودة الثالث" for c in filtered.chunks)
        assert all(c.book_title == "طبيعة المسيح" for c in filtered.chunks)
        assert filtered.active_filters["author"] == "قداسة البابا شنودة الثالث"

    # 5. Modify 1 chunk + add 1 chunk + delete 1 chunk -> incremental sync embeds only 2!
    rows_v2 = [r for r in rows if r["chunk_id"] != "book_ch1__chunk_04"]
    rows_v2[0] = dict(rows_v2[0], content_hash="hash_c1_modified")
    rows_v2.append(
        dict(
            rows[4],
            chunk_id="faq_inc__chunk_02",
            parent_id="faq_inc__chunk_02",
            chunk_index=2,
            content_hash="hash_f2",
        )
    )
    corpus_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_v2) + "\n",
        encoding="utf-8",
    )
    retriever_v2 = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        embedder=embedder,
    )
    stats3 = retriever_v2.sync_index()
    assert stats3.added == 1
    assert stats3.updated == 1
    assert stats3.unchanged == 5
    assert stats3.deleted == 1
    assert len(embedder.passage_calls) == 2
    assert len(embedder.passage_calls[-1]) == 2  # Only the 1 added + 1 updated chunk!

    # 6. Switching embedding model triggers automatic full rebuild (never mixes vectors).
    retriever_new_model = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        embedding_model="intfloat/multilingual-e5-large",
        embedder=embedder,
    )
    stats_model = retriever_new_model.sync_index()
    assert stats_model.full_rebuilt is True
    assert stats_model.added == 7

    # 7. Highest-scoring child always wins on parent_id dedup.
    deduped = apply_diversity_and_parent_dedup(
        ["book_ch1__chunk_01", "book_ch1__chunk_02", "book_ch1__chunk_03"],
        retriever._chunk_by_id,
        limit=5,
        max_per_doc=2,
        dedup_parents=True,
    )
    assert deduped == ["book_ch1__chunk_01", "book_ch1__chunk_03"]

    # 8. Graceful fallback when parents.jsonl is absent.
    parents_path.unlink()
    retriever_no_parents = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        embedding_model="intfloat/multilingual-e5-large",
        dense_confidence_threshold=0.5,
        embedder=embedder,
    )
    res_fallback = retriever_no_parents.search("التجسد واللاهوت", mode="hybrid", top_k=3)
    assert res_fallback.chunks
    assert all(ch.parent_text == ch.text_display for ch in res_fallback.chunks)
    assert res_fallback.topic_filter is None
    assert res_fallback.author_filter is None
    assert res_fallback.book_title_filter is None
    assert res_fallback.source_type_filter is None
    assert res_fallback.retrieval_ms >= 0.0
    assert res_fallback.rerank_ms == 0.0

    # Verify rerank_ms is measured when reranker executes (and 0.0 when skipped).
    res_reranked = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        embedding_model="intfloat/multilingual-e5-large",
        dense_confidence_threshold=0.5,
        embedder=embedder,
        reranker=FakeReranker("التجسد"),
    ).search("التجسد واللاهوت", mode="hybrid", rerank_mode="always", top_k=3)
    assert res_reranked.reranked is True
    assert res_reranked.retrieval_ms >= 0.0
    assert res_reranked.rerank_ms >= 0.0
    assert res_reranked.latency_ms >= res_reranked.retrieval_ms

    # 9. Verify RetrievalResult consistently populates all 4 filter fields on every return path.
    res_all_filters = retriever_no_parents.search(
        "التجسد واللاهوت",
        mode="hybrid",
        topic=TOPIC_INCARNATION,
        author="قداسة البابا شنودة الثالث",
        book_title="طبيعة المسيح",
        source_type="book",
    )
    assert res_all_filters.topic_filter == TOPIC_INCARNATION
    assert res_all_filters.author_filter == "قداسة البابا شنودة الثالث"
    assert res_all_filters.book_title_filter == "طبيعة المسيح"
    assert res_all_filters.source_type_filter == "book"

    res_empty_query = retriever_no_parents.search(
        "   ",
        mode="hybrid",
        book_title="طبيعة المسيح",
        source_type="book",
    )
    assert res_empty_query.chunks == []
    assert res_empty_query.book_title_filter == "طبيعة المسيح"
    assert res_empty_query.source_type_filter == "book"

    res_zero_match = retriever_no_parents.search(
        "التجسد واللاهوت",
        mode="hybrid",
        book_title="كتاب غير موجود",
        source_type="book",
    )
    assert res_zero_match.chunks == []
    assert res_zero_match.is_confident is False
    assert res_zero_match.book_title_filter == "كتاب غير موجود"
    assert res_zero_match.source_type_filter == "book"


def test_gpu_builder_zip_directory(tmp_path: Path) -> None:
    import zipfile

    from scripts.build_index_gpu import zip_directory

    src_dir = tmp_path / "chroma_db"
    src_dir.mkdir()
    (src_dir / "chroma.sqlite3").write_bytes(b"sqlite-data")
    sub = src_dir / "segment"
    sub.mkdir()
    (sub / "data.bin").write_bytes(b"vec-data")

    zip_out = tmp_path / "out" / "chroma_db.zip"
    count = zip_directory(src_dir, zip_out)
    assert count == 2
    assert zip_out.is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
    assert "chroma_db/chroma.sqlite3" in names
    assert "chroma_db/segment/data.bin" in names
