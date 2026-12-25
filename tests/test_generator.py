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
    is_topical_followup,
    requests_egyptian_colloquial,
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
        payloads: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
        provider: str = "mock",
        model: str = "mock-model-v1",
    ) -> None:
        self.payload = payload or {}
        self.payloads = list(payloads) if payloads is not None else []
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
        if self.payloads:
            idx = min(len(self.calls) - 1, len(self.payloads) - 1)
            return dict(self.payloads[idx])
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
    assert (
        is_pastoral_query(
            "مريت بظروف صعبة جدًا وحاسس بفتور واكتئاب وبعيد عن ربنا ومحتاج نصيحة أتصرف إزاي؟"
        )
        is True
    )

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


def test_verifier_single_retry_recovers_and_fallback_strips() -> None:
    chunks = [
        _make_chunk(
            chunk_id="025__chunk_01",
            doc_id="025_confession",
            chunk_index=1,
            total_chunks=1,
            question_title="سر التوبة والاعتراف",
            text_display="قال الرب لتلاميذه: اقبلوا الروح القدس (يو 20: 21-23).",
            url="https://st-takla.org/025.html",
        )
    ]
    ret = FakeRetriever(_make_retrieval_result(query="ما هو سر الاعتراف؟", chunks=chunks))

    # 1. Retry-recovers path: 1st call hallucinates (يو 3: 16) + typo; 2nd call fixes it.
    recover_llm = FakeLLMClient(
        payloads=[
            {
                "status": "answered",
                "answer": "يعترف الإنسان أمام الآب الكاهن (يو 3: 16) [1].",
                "cited_source_ids": [1],
            },
            {
                "status": "answered",
                "answer": "يعترف الإنسان أمام الآب الكاهن كما قال الرب (يو 20: 22) [1].",
                "cited_source_ids": [1],
            },
        ]
    )
    res_ok = GroundedGenerator(retriever=ret, llm_client=recover_llm).answer("ما هو سر الاعتراف؟")
    assert len(recover_llm.calls) == 2
    assert "يو 3: 16" in recover_llm.calls[1][1]  # Retry prompt named the exact ungrounded ref.
    assert res_ok.status == "answered"
    assert res_ok.verification is not None
    assert res_ok.verification.passed is True
    assert res_ok.verification.retried is True
    assert "الأب الكاهن" in res_ok.answer
    assert "الآب الكاهن" not in res_ok.answer
    assert "(يو 20: 22)" in res_ok.answer

    # 2. Retry-still-fails fallback path: strips ungrounded verse, passed=False, max 1 retry.
    fail_llm = FakeLLMClient(
        payloads=[
            {
                "status": "answered",
                "answer": "سر التوبة مقدس (يو 3: 16) [1].",
                "cited_source_ids": [1],
            },
            {
                "status": "answered",
                "answer": "سر التوبة مقدس (مت 99: 99) و(يو 20: 22) [1].",
                "cited_source_ids": [1],
            },
        ]
    )
    res_fb = GroundedGenerator(retriever=ret, llm_client=fail_llm).answer("ما هو سر الاعتراف؟")
    assert len(fail_llm.calls) == 2  # Never more than 1 retry.
    assert res_fb.status == "answered"
    assert res_fb.verification is not None
    assert res_fb.verification.passed is False
    assert res_fb.verification.retried is True
    assert "مت 99: 99" in res_fb.verification.ungrounded_verses
    assert "مت 99: 99" not in res_fb.answer  # Deterministically stripped!
    assert "(يو 20: 22)" in res_fb.answer
    assert res_fb.verification.warnings


def test_anti_parroting_simplification_levels_and_pushback() -> None:
    assert is_clarification_followup("تبسط الموضوع اكتر؟") is True
    assert is_clarification_followup("فيه ابسط؟") is True
    assert is_clarification_followup("بس انت بعت نفس الرساله") is True
    assert is_clarification_followup("عيدها بطريقة تانية باختصار شديد") is True

    chunks = [
        _make_chunk(
            chunk_id="011__chunk_01",
            doc_id="011_adoring_pictures",
            chunk_index=1,
            total_chunks=1,
            question_title="الصور في المسيحية",
            text_display="نحن لا نعبد الصور ولكننا نكرم أصحابها.",
            url="https://st-takla.org/011.html",
        )
    ]
    low_ret = FakeRetriever(_make_retrieval_result(query="...", chunks=[], is_confident=False))
    llm = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "باختصار شديد: نحن نكرم أصحاب الصور فقط ولا نعبدها [1].",
            "cited_source_ids": [1],
        }
    )
    gen = GroundedGenerator(retriever=low_ret, llm_client=llm)

    ctx_lvl1 = FollowUpContext(
        previous_query="ليه بنبوس صور القديسين؟",
        previous_answer="قائمة نقطية سابقة...",
        previous_status="answered",
        chunks=chunks,
        previous_question_title="الصور في المسيحية",
        simplification_level=1,
    )
    res = gen.answer("بس انت بعت نفس الرساله", follow_up=ctx_lvl1)
    assert res.status == "answered"
    assert res.is_followup is True
    assert res.followup_type == "clarification"
    assert res.simplification_level == 2
    assert low_ret.queries == []
    assert "من 2 إلى 4 جمل" in llm.calls[0][1]
    assert "قائمة نقطية سابقة" in llm.calls[0][1]


def test_topical_followup_anchoring_and_oos_leak_regression_guard() -> None:
    # Genuinely elliptical topical follow-ups -> True
    assert is_topical_followup("طب والكاثوليك؟") is True
    assert is_topical_followup("وماذا عن البروتستانت؟") is True
    assert is_topical_followup("وما الدليل من العهد القديم؟") is True
    assert is_topical_followup("وهل هذا ينطبق على القديسين؟") is True

    # CRITICAL OOS-leak regression: generic "وهل ..." OOS questions MUST return False!
    assert is_topical_followup("وهل يجوز أكل السمك في الصوم الكبير؟") is False
    assert is_topical_followup("وهل الصوم الكبير 55 يوم؟") is False
    assert is_topical_followup("وهل يجوز أكل السمك؟") is False
    assert is_topical_followup("ما هو سر المعمودية؟") is False

    chunks = [
        _make_chunk(
            chunk_id="001__chunk_01",
            doc_id="001_differences_between_creeds",
            chunk_index=1,
            total_chunks=3,
            question_title="الاختلافات بين الطوائف المسيحية الثلاث الكبيرة",
            text_display="الكاثوليك يؤمنون بانبثاق الروح القدس من الآب والابن.",
            url="https://st-takla.org/001.html",
        )
    ]
    ctx = FollowUpContext(
        previous_query="ما الفروق بين الطوائف المسيحية؟",
        previous_answer="الأرثوذكس حافظوا على التقليد القديم [1].",
        previous_status="answered",
        chunks=chunks,
        previous_question_title="الاختلافات بين الطوائف المسيحية الثلاث الكبيرة",
        simplification_level=0,
    )

    # 1. Elliptical topical follow-up anchors retrieval query to previous topic title.
    ret_topical = FakeRetriever(_make_retrieval_result(query="...", chunks=chunks))
    llm = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "الكاثوليك يؤمنون بانبثاق الروح القدس من الآب والابن [1].",
            "cited_source_ids": [1],
        }
    )
    res = GroundedGenerator(retriever=ret_topical, llm_client=llm).answer(
        "طب والكاثوليك؟",
        follow_up=ctx,
    )
    assert res.status == "answered"
    assert res.followup_type == "topical"
    assert res.is_followup is True
    assert res.simplification_level == 0
    assert ret_topical.queries == [
        "الاختلافات بين الطوائف المسيحية الثلاث الكبيرة — طب والكاثوليك؟"
    ]
    assert "سؤال المتابعة الحالي" in llm.calls[0][1]
    assert "طب والكاثوليك؟" in llm.calls[0][1]

    # 2. OOS-leak regression: "وهل يجوز أكل السمك في الصوم الكبير؟" runs UNANCHORED and abstains!
    oos_ret = FakeRetriever(
        _make_retrieval_result(
            query="وهل يجوز أكل السمك في الصوم الكبير؟",
            chunks=[],
            is_confident=False,
            best_dense=0.77,
        )
    )
    oos_llm = FakeLLMClient(
        payload={"status": "answered", "answer": "should not run", "cited_source_ids": [1]}
    )
    res_oos = GroundedGenerator(retriever=oos_ret, llm_client=oos_llm).answer(
        "وهل يجوز أكل السمك في الصوم الكبير؟",
        follow_up=ctx,
    )
    assert res_oos.status == "abstained"
    assert res_oos.followup_type == "none"
    assert res_oos.is_followup is False
    # Exact raw query passed to retriever — NEVER polluted with previous_question_title!
    assert oos_ret.queries == ["وهل يجوز أكل السمك في الصوم الكبير؟"]
    assert oos_llm.calls == []


def test_level3_colloquial_followup_tracks_prior_attempts_and_avoids_looping() -> None:
    assert requests_egyptian_colloquial("فهمني بالعاميه مش فاهم") is True
    assert requests_egyptian_colloquial("اشرحلي بالمصري ببساطة") is True
    assert requests_egyptian_colloquial("وضحلي اكتر من فضلك") is False
    assert is_clarification_followup("فهمني بالعاميه مش فاهم") is True
    assert is_clarification_followup("مش فاهم حاجة بصراحه") is True
    assert is_clarification_followup("منتا كدا بتعيد نفس الكلام") is True

    chunks = [
        _make_chunk(
            chunk_id="044__chunk_01",
            doc_id="044_hypostasis",
            chunk_index=1,
            total_chunks=2,
            question_title='معنى كلمة "أقنوم"',
            text_display=(
                "الأقنوم كلمة سريانية تعني كائنًا حقيقيًا متميزًا غير منفصل عن الجوهر الإلهي الواحد."
            ),
            url="https://st-takla.org/044.html",
        )
    ]
    ctx = FollowUpContext(
        previous_query="ما معنى كلمة أقنوم؟",
        previous_answer="الأقنوم يعني كائن متميز داخل الله الواحد بلا انفصال [1].",
        previous_status="answered",
        chunks=chunks,
        previous_question_title='معنى كلمة "أقنوم"',
        simplification_level=2,
        previous_answers=(
            "الأقنوم كلمة سريانية تعني الكائن الحقيقي المتميز في الجوهر الإلهي الواحد [1].",
            "الأقنوم يعني كائن متميز داخل الله الواحد بلا انفصال [1].",
        ),
    )

    ret = FakeRetriever(_make_retrieval_result(query="unused", chunks=[]))
    llm = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": (
                "ببساطة بالمصري: كلمة أقنوم أصلها سرياني ومعناها إن الآب والابن والروح القدس "
                "متمايزين عن بعض لكنهم إله واحد ومش منفصلين أبدًا [1]. "
                "لو في كلمة معينة لسه مش واضحة قولي عليها وأوضحها لك من المصدر."
            ),
            "cited_source_ids": [1],
        }
    )
    res = GroundedGenerator(retriever=ret, llm_client=llm).answer(
        "فهمني بالعاميه مش فاهم",
        follow_up=ctx,
    )

    assert res.status == "answered"
    assert res.followup_type == "clarification"
    assert res.simplification_level == 3
    assert ret.queries == []  # Reuses verified chunks without re-retrieving.

    sent_sys, sent_user, _ = llm.calls[0]
    assert "بالعامية المصرية" in sent_sys
    assert "طلب المستخدم صراحةً الشرح بالعامية المصرية" in sent_user
    assert "[محاولة سابقة 1]" in sent_user
    assert "[محاولة سابقة 2]" in sent_user
    assert "المحاولة الثالثة أو أكثر" in sent_user


def test_parent_expansion_verifies_bible_verse_outside_child_and_persists_in_followup() -> None:
    parent_full_text = (
        "طبيعة المسيح — الفصل الأول\n\n"
        "السيد المسيح قدوس بلا شر ولا دنس، كما شهد الرسول بولس بوضوح (عب 7: 26)، "
        "وقد اتحد لاهوته بناسوته بغير اختلاط ولا امتزاج."
    )
    # Two sibling children share parent_01; neither child slice contains "(عب 7: 26)" directly!
    child_a = _make_chunk(
        chunk_id="nature__ch01__chunk_01",
        doc_id="nature__ch01",
        chunk_index=1,
        total_chunks=2,
        question_title="الفصل الأول",
        text_display="وقد اتحد لاهوته بناسوته بغير اختلاط ولا امتزاج.",
        url="https://st-takla.org/books/nature/01.html",
    )
    child_a.parent_id = "nature__ch01__parent_01"
    child_a.parent_text = parent_full_text
    child_a.author = "قداسة البابا شنودة الثالث"
    child_a.book_title = "طبيعة المسيح"
    child_a.chapter_title = "الفصل الأول"
    child_a.source_type = "book"

    child_b = _make_chunk(
        chunk_id="nature__ch01__chunk_02",
        doc_id="nature__ch01",
        chunk_index=2,
        total_chunks=2,
        question_title="الفصل الأول",
        text_display="اتحاد اللاهوت بالناسوت دائم منذ لحظة التجسد.",
        url="https://st-takla.org/books/nature/01.html",
    )
    child_b.parent_id = "nature__ch01__parent_01"
    child_b.parent_text = parent_full_text
    child_b.author = "قداسة البابا شنودة الثالث"
    child_b.book_title = "طبيعة المسيح"
    child_b.chapter_title = "الفصل الأول"
    child_b.source_type = "book"

    # 1. Deduplication emits parent_full_text ONCE even when 2 children share parent_id.
    grouped = deduplicate_sources([child_a, child_b])
    assert len(grouped) == 1
    assert grouped[0].excerpts == [parent_full_text]
    assert grouped[0].author == "قداسة البابا شنودة الثالث"

    # 2. LLM cites (عب 7: 26) from expanded parent -> verifier passes with 0 retries!
    ret = FakeRetriever(_make_retrieval_result(query="ما طبيعة المسيح؟", chunks=[child_a, child_b]))
    llm = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "السيد المسيح قدوس بلا شر ولا دنس (عب 7: 26) واتحد لاهوته بناسوته [1].",
            "cited_source_ids": [1],
        }
    )
    gen = GroundedGenerator(retriever=ret, llm_client=llm)
    res = gen.answer("ما طبيعة المسيح؟")

    assert res.status == "answered"
    assert res.verification is not None
    assert res.verification.passed is True
    assert res.verification.retried is False
    assert len(llm.calls) == 1
    assert "(عب 7: 26)" in llm.calls[0][1]
    assert "المؤلف: قداسة البابا شنودة الثالث" in llm.calls[0][1]
    assert "(كتاب لاهوتي)" in llm.calls[0][1]
    assert res.citations[0].author == "قداسة البابا شنودة الثالث"
    assert res.citations[0].book_title == "طبيعة المسيح"
    assert (
        "قداسة البابا شنودة الثالث — كتاب «طبيعة المسيح» — الفصل الأول"
        in res.render_full_answer()
    )

    # 3. Follow-up clarification preserves expanded parent_text and verifies (عب 7: 26) cleanly!
    fu_ctx = FollowUpContext(
        previous_query="ما طبيعة المسيح؟",
        previous_answer=res.answer,
        previous_status="answered",
        chunks=res.retrieval.chunks if res.retrieval else [],
        previous_question_title="الفصل الأول",
        simplification_level=0,
    )
    llm_fu = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "ببساطة: المسيح قدوس بلا خطية (عب 7: 26) ولاهوته متحد بناسوته [1].",
            "cited_source_ids": [1],
        }
    )
    res_fu = GroundedGenerator(retriever=ret, llm_client=llm_fu).answer(
        "وضحلي اكتر",
        follow_up=fu_ctx,
    )
    assert res_fu.status == "answered"
    assert res_fu.verification is not None
    assert res_fu.verification.passed is True
    assert "(عب 7: 26)" in llm_fu.calls[0][1]

    # 4. Grouped inline brackets like "[1, 2]" normalize cleanly to "[1][2]" with no duplicate tail.
    from src.generator import validate_and_remap_citations

    src1 = grouped[0]
    src2 = deduplicate_sources(
        [
            _make_chunk(
                chunk_id="b2__c1",
                doc_id="b2",
                chunk_index=1,
                total_chunks=1,
                question_title="كتاب آخر",
                text_display="نص موثق ثانٍ",
                url="https://st-takla.org/b2.html",
            )
        ]
    )[0]
    src2.source_id = 2
    st_out, ans_out, cites_out = validate_and_remap_citations(
        status="answered",
        answer="توضح المصادر هذه الحقيقة بوضوح [1, 2].",
        cited_source_ids=[1, 2],
        sources=[src1, src2],
    )
    assert st_out == "answered"
    assert ans_out == "توضح المصادر هذه الحقيقة بوضوح [1][2]."
    assert len(cites_out) == 2


def test_english_clarification_followups_and_stage_llm_latency() -> None:
    from src.generator import is_clarification_followup

    # 1. Concise English clarification cues are recognized cleanly.
    for cue in (
        "explain more",
        "more details",
        "tell me more",
        "simplify",
        "simpler",
        "elaborate",
        "clarify",
        "in simple terms",
        "can you simplify",
        "Can you simplify this please?",
    ):
        assert is_clarification_followup(cue) is True, f"Expected True for {cue!r}"

    # Unrelated or longer English queries must NOT trigger clarification reuse.
    assert is_clarification_followup("explain more about koshary recipe") is False
    assert is_clarification_followup("can you simplify quantum physics equations") is False
    assert is_clarification_followup("what is the capital of france?") is False
    assert is_clarification_followup("tell me more about the pyramids of giza in egypt") is False

    # 2. With an answered prior turn -> reuses verified parent chunks, increments level,
    #    instructs Arabic reply, and records non-negative llm_ms.
    chunk = _make_chunk(
        chunk_id="c_en_1",
        doc_id="d_en_1",
        chunk_index=1,
        total_chunks=1,
        question_title="الطبيعة الواحدة",
        text_display="نص قصير",
        url="https://st-takla.org/d_en_1.html",
    )
    chunk.parent_text = "شرح موسع لاهوتي حول الطبيعة الواحدة للكلمة المتجسد (يو 1: 14)."
    prev_ctx = FollowUpContext(
        previous_query="ما هي الطبيعة الواحدة؟",
        previous_answer="نؤمن بطبيعة واحدة للكلمة المتجسد [1].",
        previous_status="answered",
        chunks=[chunk],
        previous_question_title="الطبيعة الواحدة",
        simplification_level=1,
    )
    unconfident_ret = FakeRetriever(
        _make_retrieval_result(query="simplify", chunks=[], is_confident=False, best_dense=0.60)
    )
    llm_ok = FakeLLMClient(
        payload={
            "status": "answered",
            "answer": "ببساطة: اللاهوت والناسوت اتحدا في طبيعة واحدة بلا انفصال [1].",
            "cited_source_ids": [1],
        }
    )
    gen = GroundedGenerator(retriever=unconfident_ret, llm_client=llm_ok)
    res_fu = gen.answer("can you simplify", follow_up=prev_ctx)
    assert res_fu.status == "answered"
    assert res_fu.followup_type == "clarification"
    assert res_fu.simplification_level == 2
    assert res_fu.retrieval is not None
    assert res_fu.retrieval.mode == "followup_reuse"
    assert res_fu.retrieval.retrieval_ms == 0.0
    assert res_fu.retrieval.rerank_ms == 0.0
    assert res_fu.llm_ms >= 0.0
    assert len(unconfident_ret.queries) == 0  # Reused verified chunks without re-searching!
    assert "أجب باللغة العربية الواضحة" in llm_ok.calls[0][1]

    # 3. Standalone English cue WITHOUT prior answered turn -> normal retrieval & abstains cleanly!
    llm_unused = FakeLLMClient(
        payload={"status": "answered", "answer": "wrong", "cited_source_ids": [1]}
    )
    gen_standalone = GroundedGenerator(retriever=unconfident_ret, llm_client=llm_unused)
    res_standalone = gen_standalone.answer("explain more", follow_up=None)
    assert res_standalone.status == "abstained"
    assert res_standalone.followup_type == "none"
    assert res_standalone.llm_ms == 0.0
    assert len(unconfident_ret.queries) == 1
    assert len(llm_unused.calls) == 0
