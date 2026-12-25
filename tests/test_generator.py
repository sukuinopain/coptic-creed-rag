"""Fast offline unit tests for grounded Arabic generation, routing, and citation validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.generator import (
    ABSTENTION_MESSAGE,
    PASTORAL_REFERRAL_MESSAGE,
    SYSTEM_PROMPT,
    FollowUpContext,
    GeminiClient,
    GroundedGenerator,
    LLMGenerationError,
    create_llm_client,
    deduplicate_sources,
    is_clarification_followup,
    is_pastoral_query,
    resolve_gemini_vertex_mode,
    validate_and_remap_citations,
)
from src.retriever import RetrievalMode, RetrievalResult, RetrievedChunk


class FakeLLMClient:
    """Offline mock LLMClient returning predetermined structured payloads or raising errors."""

    def __init__(
        self,
        payload: dict[str, Any] | None = None,
        *,
        error: Exception | None = None,
        provider: str = "mock",
        model: str = "mock-model-v1",
    ) -> None:
        self.payload = payload or {}
        self.error = error
        self.provider = provider
        self.model = model
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any],
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append((system_prompt, user_prompt, response_schema))
        if self.error is not None:
            raise self.error
        return dict(self.payload)


class FakeRetriever:
    """Offline mock retriever returning a fixed RetrievalResult."""

    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.queries: list[str] = []

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        rerank_mode: str | None = None,
    ) -> RetrievalResult:
        self.queries.append(query)
        return self.result


def _make_chunk(
    *,
    chunk_id: str,
    doc_id: str,
    chunk_index: int,
    total_chunks: int,
    question_title: str,
    text_display: str,
    url: str,
    references: list[str] | None = None,
    rank: int = 1,
    dense_score: float = 0.87,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        url=url,
        book="سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)",
        section="أسئلة اللاهوت والإيمان والعقيدة",
        author=None,
        question_number=11,
        question_title=question_title,
        references=references or [],
        word_count=len(text_display.split()),
        text_display=text_display,
        text_search=text_display,
        rank=rank,
        score=0.032,
        bm25_score=11.0,
        bm25_rank=rank,
        dense_score=dense_score,
        dense_rank=rank,
        rrf_score=0.032,
        reranker_score=None,
    )


def _make_retrieval_result(
    *,
    query: str,
    chunks: list[RetrievedChunk],
    is_confident: bool = True,
    best_dense: float = 0.87,
) -> RetrievalResult:
    op = ">=" if is_confident else "<"
    return RetrievalResult(
        query=query,
        normalized_query=query,
        mode="hybrid",
        reranked=False,
        rerank_mode="off",
        chunks=chunks,
        is_confident=is_confident,
        best_score=best_dense,
        confidence_threshold=0.81,
        confidence_reason=f"dense_cosine={best_dense:.4f} {op} 0.8100",
        best_dense_score=best_dense,
        best_bm25_score=11.0 if is_confident else 2.0,
        best_reranker_score=None,
        latency_ms=12.5,
    )


def test_resolve_gemini_vertex_mode_and_factory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert resolve_gemini_vertex_mode("AQ.Ab8RN6test", "auto") is False
    assert resolve_gemini_vertex_mode("AIzaSyTestKey", "auto") is False
    assert resolve_gemini_vertex_mode("AQ.Ab8RN6test", "true") is True
    assert resolve_gemini_vertex_mode("AIzaSyTestKey", "true") is True
    assert resolve_gemini_vertex_mode("AQ.Ab8RN6test", "false") is False

    with pytest.raises(ValueError, match="Invalid GEMINI_USE_VERTEX"):
        resolve_gemini_vertex_mode("AQ.test", "invalid")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\n"
        "LLM_MODEL=gemini-3.5-flash-lite\n"
        "LLM_TEMPERATURE=0.15\n"
        "GEMINI_API_KEY=AQ.sample_aistudio_key\n"
        "GEMINI_USE_VERTEX=auto\n",
        encoding="utf-8",
    )
    for var in (
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
        "GEMINI_API_KEY",
        "GEMINI_USE_VERTEX",
    ):
        monkeypatch.delenv(var, raising=False)

    client = create_llm_client(dotenv_path=env_file)
    assert isinstance(client, GeminiClient)
    assert client.model == "gemini-3.5-flash-lite"
    assert client.temperature == pytest.approx(0.15)
    assert client.use_vertex is False

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        create_llm_client(provider="unknown-provider", dotenv_path=env_file)

    with pytest.raises(LLMGenerationError, match="GEMINI_API_KEY is missing"):
        GeminiClient(api_key="")


def test_pastoral_detection_catches_personal_queries_without_doctrinal_false_positives() -> None:
    # Personal confession / distress / family & marital conflicts -> True
    assert is_pastoral_query("أنا وقعت في خطية كبيرة ومكسوف أعترف لأبونا، أعمل إيه؟") is True
    assert is_pastoral_query("بقالي سنتين ما اعترفتش وخايف أتناول، تنصحني بإيه؟") is True
    assert is_pastoral_query("عندي مشكلة زوجية صعبة ومراتي بتطلب الطلاق، أتصرف إزاي؟") is True
    assert is_pastoral_query("عملت ذنب كبير وحاسس بتأنيب ضمير هل ربنا هيسامحني؟") is True
    assert (
        is_pastoral_query(
            "عندي خلاف كبير مع زوجتي ووصلنا لمرحلة صعبة ومحتاج نصيحة أتصرف إزاي في بيتي."
        )
        is True
    )
    assert is_pastoral_query("في مشاكل وخلافات بيني وبين خطيبي ووصلنا للانفصال أعمل إيه؟") is True

    # Doctrinal creed questions about Confession / Matrimony / Divorce -> False
    assert is_pastoral_query("ما هو سر التوبة والاعتراف في الكنيسة القبطية؟") is False
    assert is_pastoral_query("ما الدليل الكتابي على سر الكهنوت والاعتراف أمام الكاهن؟") is False
    assert is_pastoral_query("ما هي كرامة الزواج ولماذا يُعد سرًا مقدسًا؟") is False
    assert is_pastoral_query("ما هو سر الزيجة في الكنيسة القبطية الأرثوذكسية؟") is False
    assert is_pastoral_query("هل يوجد طلاق في المسيحية وما أسبابه؟") is False
    assert is_pastoral_query("ليه بنبوس صور القديسين والأيقونات؟") is False


def test_generator_routes_pastoral_query_before_retrieval_and_llm() -> None:
    retriever = FakeRetriever(_make_retrieval_result(query="...", chunks=[], is_confident=False))
    llm = FakeLLMClient(payload={"status": "answered", "answer": "wrong", "cited_source_ids": [1]})
    gen = GroundedGenerator(retriever=retriever, llm_client=llm)

    res = gen.answer("أنا عملت خطية كبيرة ومكسوف أعترف، أعمل إيه؟")
    assert res.status == "pastoral_referral"
    assert res.answer == PASTORAL_REFERRAL_MESSAGE
    assert res.citations == []
    assert res.retrieval is None
    assert retriever.queries == []
    assert llm.calls == []


def test_generator_short_circuits_low_confidence_retrieval_without_llm_call() -> None:
    low_res = _make_retrieval_result(
        query="كيف أطبخ الكشري؟",
        chunks=[
            _make_chunk(
                chunk_id="c1",
                doc_id="d1",
                chunk_index=1,
                total_chunks=1,
                question_title="سؤال آخر",
                text_display="نص غير مرتبط",
                url="https://st-takla.org/d1.html",
                dense_score=0.76,
            )
        ],
        is_confident=False,
        best_dense=0.76,
    )
    retriever = FakeRetriever(low_res)
    llm = FakeLLMClient(payload={"status": "answered", "answer": "should not run"})
    gen = GroundedGenerator(retriever=retriever, llm_client=llm)

    res = gen.answer("كيف أطبخ الكشري؟")
    assert res.status == "abstained"
    assert res.answer == ABSTENTION_MESSAGE
    assert res.citations == []
    assert res.retrieval is low_res
    assert llm.calls == []


def test_generator_deduplicates_sources_remaps_citations_and_renders_footer() -> None:
    # 3 retrieved chunks: 2 from doc_icons, 1 from doc_tradition.
    chunks = [
        _make_chunk(
            chunk_id="011__chunk_02",
            doc_id="011_adoring_pictures",
            chunk_index=2,
            total_chunks=5,
            question_title="الصور في المسيحية: إكرام أم عبادة؟",
            text_display="نحن نكرم الصور لأصحابها وليس لمادتها.",
            url="https://st-takla.org/011.html",
            references=["كتاب الفروق العقيدية"],
            rank=1,
        ),
        _make_chunk(
            chunk_id="011__chunk_01",
            doc_id="011_adoring_pictures",
            chunk_index=1,
            total_chunks=5,
            question_title="الصور في المسيحية: إكرام أم عبادة؟",
            text_display="الكنيسة لا تعبد الصور ولا الأيقونات أبدًا.",
            url="https://st-takla.org/011.html",
            references=["كتاب الفروق العقيدية"],
            rank=2,
        ),
        _make_chunk(
            chunk_id="029__chunk_01",
            doc_id="029_church_tradition",
            chunk_index=1,
            total_chunks=4,
            question_title="التقليد الكنسي",
            text_display="التقليد هو التسليم الرسولي والآبائي.",
            url="https://st-takla.org/029.html",
            rank=3,
        ),
    ]
    sources = deduplicate_sources(chunks)
    assert len(sources) == 2
    # Chunks of doc 011 are sorted sequentially by chunk_index.
    assert sources[0].chunk_ids == ["011__chunk_01", "011__chunk_02"]

    # Simulate model citing only source [2] (and hallucinating an out-of-range [99]).
    llm = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "التقليد الكنسي هو التسليم الرسولي والآبائي [2] [99].",
            "cited_source_ids": [2, 99],
        }
    )
    gen = GroundedGenerator(
        retriever=FakeRetriever(
            _make_retrieval_result(query="ما هو التقليد الكنسي؟", chunks=chunks)
        ),
        llm_client=llm,
    )

    res = gen.answer("ما هو التقليد الكنسي؟")
    assert res.status == "answered"
    # [2] was remapped contiguously to [1], and out-of-range [99] was stripped!
    assert "[1]" in res.answer
    assert "[2]" not in res.answer
    assert "[99]" not in res.answer
    assert len(res.citations) == 1
    assert res.citations[0].index == 1
    assert res.citations[0].doc_id == "029_church_tradition"

    rendered = res.render_full_answer()
    assert "المصادر:" in rendered
    assert "[1] التقليد الكنسي" in rendered
    assert "https://st-takla.org/029.html" in rendered
    assert "011.html" not in rendered  # Uncited source omitted from footer.


def test_citation_validation_downgrades_ungrounded_answered_response_to_abstained() -> None:
    chunks = [
        _make_chunk(
            chunk_id="001__chunk_01",
            doc_id="001_creeds",
            chunk_index=1,
            total_chunks=1,
            question_title="الاختلافات بين الطوائف",
            text_display="نص عقيدي.",
            url="https://st-takla.org/001.html",
        )
    ]
    sources = deduplicate_sources(chunks)

    # Model claimed status="answered" but cited nothing valid (only out-of-range [5]).
    status, answer, citations = validate_and_remap_citations(
        status="answered",
        answer="إجابة غير موثقة [5].",
        cited_source_ids=[5],
        sources=sources,
    )
    assert status == "abstained"
    assert answer == ABSTENTION_MESSAGE
    assert citations == []


def test_generator_handles_llm_side_abstention_and_propagates_api_errors() -> None:
    chunks = [
        _make_chunk(
            chunk_id="001__chunk_01",
            doc_id="001_creeds",
            chunk_index=1,
            total_chunks=1,
            question_title="الاختلافات بين الطوائف",
            text_display="نص عن مجمع خلقيدونية.",
            url="https://st-takla.org/001.html",
        )
    ]
    ret = FakeRetriever(
        _make_retrieval_result(query="سؤال حدودي", chunks=chunks, is_confident=True)
    )

    # LLM-side abstention works cleanly.
    abstain_llm = FakeLLMClient(
        payload={
            "status": "abstained",
            "answer": "المصادر المرفقة لا تتناول هذا الموضوع.",
            "cited_source_ids": [],
        }
    )
    res = GroundedGenerator(retriever=ret, llm_client=abstain_llm).answer("سؤال حدودي")
    assert res.status == "abstained"
    assert res.citations == []
    assert "لا تتناول" in res.answer

    # API errors are NEVER silently swallowed.
    failing_llm = FakeLLMClient(error=LLMGenerationError("HTTP 401 Unauthorized"))
    with pytest.raises(LLMGenerationError, match="HTTP 401"):
        GroundedGenerator(retriever=ret, llm_client=failing_llm).answer("سؤال حدودي")


def test_clarification_followup_detection_and_grounded_reuse() -> None:
    # Real clarification/simplification follow-ups -> True
    assert is_clarification_followup("مش فاهم وضحلي اكتر") is True
    assert is_clarification_followup("ممكن تبسطها ببساطة؟") is True
    assert is_clarification_followup("لم أفهم، اشرح لي أكثر") is True
    assert is_clarification_followup("يعني إيه الكلام ده؟") is True
    assert is_clarification_followup("يعني إيه؟") is True

    # Brand-new standalone doctrinal questions -> False (must NOT falsely reuse old chunks)
    assert is_clarification_followup("يعني ايه المسيح ابن الله في العقيده المسيحيه؟") is False
    assert is_clarification_followup("ممكن توضح الفرق بين الأرثوذكسية والكاثوليكية؟") is False
    assert is_clarification_followup("ما هو سر الميرون المقدس؟") is False

    prev_chunks = [
        _make_chunk(
            chunk_id="011__chunk_01",
            doc_id="011_adoring_pictures",
            chunk_index=1,
            total_chunks=5,
            question_title="الصور في المسيحي: هدفها، وهل نعاملها بإكرام أم نعبد الصور؟!",
            text_display="نحن لا نعبد الصور ولكننا نكرم أصحابها بحب واحترام.",
            url="https://st-takla.org/011.html",
        )
    ]

    # 1. After an answered turn -> reuses previous verified chunks without calling retriever.
    low_ret = FakeRetriever(
        _make_retrieval_result(query="مش فاهم وضحلي اكتر", chunks=[], is_confident=False)
    )
    llm = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "ببساطة: الكنيسة تكرم أصحاب الصور ولا تعبد الصور نفسها [1].",
            "cited_source_ids": [1],
        }
    )
    gen = GroundedGenerator(retriever=low_ret, llm_client=llm)

    answered_followup = FollowUpContext(
        previous_query="ليه بنبوس صور القديسين؟",
        previous_answer="نحن لا نعبد الصور بل نكرمها [1].",
        previous_status="answered",
        chunks=prev_chunks,
    )
    res = gen.answer("مش فاهم وضحلي اكتر", follow_up=answered_followup)
    assert res.status == "answered"
    assert res.is_followup is True
    assert low_ret.queries == []  # Skipped literal search for "مش فاهم وضحلي اكتر"
    assert len(llm.calls) == 1
    assert "الإجابة السابقة" in llm.calls[0][1]
    assert "نكرم أصحابها" in llm.calls[0][1]
    assert len(res.citations) == 1
    assert res.citations[0].doc_id == "011_adoring_pictures"

    # 2. After an abstained or pastoral turn -> MUST NOT reuse previous context.
    for blocked_status in ("abstained", "pastoral_referral"):
        ret_check = FakeRetriever(
            _make_retrieval_result(query="مش فاهم وضحلي اكتر", chunks=[], is_confident=False)
        )
        llm_check = FakeLLMClient(
            payload={"status": "answered", "answer": "should not run", "cited_source_ids": [1]}
        )
        blocked_ctx = FollowUpContext(
            previous_query="سؤال سابق",
            previous_answer="رد سابق",
            previous_status=blocked_status,  # type: ignore[arg-type]
            chunks=prev_chunks,
        )
        res_blocked = GroundedGenerator(retriever=ret_check, llm_client=llm_check).answer(
            "مش فاهم وضحلي اكتر",
            follow_up=blocked_ctx,
        )
        assert res_blocked.is_followup is False
        assert res_blocked.status == "abstained"
        assert len(ret_check.queries) == 1
        assert llm_check.calls == []


def test_system_prompt_enforces_anti_shoehorning_and_theological_fidelity() -> None:
    # Rule 4: never pull unrelated verses on false/adversarial premises.
    assert "افتراضًا خاطئًا" in SYSTEM_PROMPT
    assert "إقحام آية أو فقرة غير مرتبطة" in SYSTEM_PROMPT

    # Rule 5: exact distinction between الآب vs الأب الكاهن and verbatim biblical titles.
    assert "الآب" in SYSTEM_PROMPT
    assert "الأب الكاهن" in SYSTEM_PROMPT
    assert "الآب الكاهن" in SYSTEM_PROMPT
    assert "داود الملك" in SYSTEM_PROMPT
    assert "ناثان النبي" in SYSTEM_PROMPT
    assert "المتجسد" in SYSTEM_PROMPT
