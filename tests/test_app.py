"""Fast headless AppTest and helper unit tests for the Streamlit Arabic RTL UI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src import ui_helpers
from src.generator import (
    ABSTENTION_MESSAGE,
    PASTORAL_REFERRAL_MESSAGE,
    Citation,
    GenerationResult,
)
from src.retriever import RetrievalResult, RetrievedChunk
from src.verifier import VerificationReport

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_ui_helpers_environment_readiness_and_models(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_USE_VERTEX", raising=False)

    missing_env = tmp_path / "empty.env"
    missing_env.write_text("", encoding="utf-8")

    status_missing = ui_helpers.check_environment_readiness(
        corpus_path=tmp_path / "missing.jsonl",
        chroma_dir=tmp_path / "missing_chroma",
        dotenv_path=missing_env,
        secrets={},
    )
    assert status_missing.retrieval_ready is False
    assert status_missing.can_build_index is False
    assert status_missing.api_key_configured is False

    # Fallback to st.secrets when env vars are absent.
    status_from_secrets = ui_helpers.check_environment_readiness(
        corpus_path=tmp_path / "missing.jsonl",
        chroma_dir=tmp_path / "missing_chroma",
        dotenv_path=missing_env,
        secrets={
            "GEMINI_API_KEY": "AQ.from_secrets",
            "LLM_MODEL": "gemini-3.5-flash",
            "LLM_PROVIDER": "gemini",
            "GEMINI_USE_VERTEX": "false",
        },
    )
    assert status_from_secrets.api_key_configured is True
    assert status_from_secrets.default_model == "gemini-3.5-flash"
    assert status_from_secrets.default_provider == "gemini"

    # Explicit env var takes precedence over secrets.
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    assert (
        ui_helpers.get_config_value("LLM_MODEL", secrets={"LLM_MODEL": "gemini-3.5-flash"})
        == "gemini-3.5-flash-lite"
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps({"doc_id": "d1", "topic": "الثالوث واللاهوت"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    (chroma_dir / "chroma.sqlite3").write_bytes(b"")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=AQ.sample\nLLM_MODEL=gemini-3.5-flash\n",
        encoding="utf-8",
    )

    status_ready = ui_helpers.check_environment_readiness(
        corpus_path=corpus,
        chroma_dir=chroma_dir,
        dotenv_path=env_file,
        secrets={},
    )
    assert status_ready.retrieval_ready is True
    assert status_ready.api_key_configured is True
    assert status_ready.default_model == "gemini-3.5-flash"

    summary = ui_helpers.load_corpus_summary(corpus)
    assert summary.doc_count == 1
    assert summary.chunk_count == 1
    assert summary.topic_doc_counts == {"الثالوث واللاهوت": 1}

    models = ui_helpers.get_available_models("custom-qwen-model")
    assert models[0] == "custom-qwen-model"
    assert "gemini-3.5-flash-lite" in models
    assert "gemini-3.5-flash" in models


def test_feedback_record_schema_append_and_readonly_fs(tmp_path: Path) -> None:
    sample_msg = {
        "id": "msg_1",
        "role": "assistant",
        "content": "إجابة موثّقة حول عقيدة الثالوث القدوس [1].",
        "status": "answered",
        "user_query": "ما معنى الثالوث؟",
        "topic_filter": "الثالوث واللاهوت",
        "citations": [{"doc_id": "012_adoring_3_gods__931fac67"}],
        "verification": {"passed": True},
        "debug": {
            "status": "answered",
            "model": "gemini/gemini-3.5-flash-lite",
            "mode": "hybrid",
            "rerank_mode": "auto",
            "topic_filter": "الثالوث واللاهوت",
        },
    }
    record = ui_helpers.build_feedback_record(
        msg=sample_msg,
        rating="down",
        reason="مصدر غير دقيق",
        comment="أحتاج شاهدًا إضافيًا",
    )
    expected_keys = {
        "timestamp",
        "rating",
        "reason",
        "comment",
        "query",
        "status",
        "model",
        "retrieval_mode",
        "rerank_mode",
        "topic_filter",
        "source_filter",
        "cited_doc_ids",
        "verification_passed",
        "answer_preview",
    }
    assert set(record.keys()) == expected_keys
    assert record["rating"] == "down"
    assert record["reason"] == "مصدر غير دقيق"
    assert record["cited_doc_ids"] == ["012_adoring_3_gods__931fac67"]
    assert record["verification_passed"] is True

    fb_path = tmp_path / "nested" / "feedback.jsonl"
    ok, err = ui_helpers.append_feedback_record(record, feedback_path=fb_path)
    assert ok is True
    assert err is None
    raw_text = fb_path.read_text(encoding="utf-8")
    assert "مصدر غير دقيق" in raw_text
    assert "\\u0645" not in raw_text
    loaded = json.loads(raw_text.strip())
    assert loaded["topic_filter"] == "الثالوث واللاهوت"

    # Read-only / OSError is handled gracefully without raising.
    with patch.object(Path, "open", side_effect=OSError("Read-only file system")):
        ok_fail, err_fail = ui_helpers.append_feedback_record(record, feedback_path=fb_path)
    assert ok_fail is False
    assert err_fail and "Read-only" in err_fail


def test_app_graceful_missing_index_and_api_key_banners() -> None:
    missing_status = ui_helpers.EnvironmentStatus(
        corpus_exists=False,
        chroma_exists=False,
        api_key_configured=False,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )
    with patch("src.ui_helpers.check_environment_readiness", return_value=missing_status):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()

    assert not at.exception
    assert len(at.error) == 1
    assert "build-index" in at.error[0].value
    assert len(at.warning) == 1
    assert "GEMINI_API_KEY" in at.warning[0].value


def test_app_renders_answered_pastoral_abstained_and_clears_chat() -> None:
    ready_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=True,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )

    def _fake_run_rag_query(*, query: str, follow_up=None, **_kwargs):
        if follow_up is not None and "وضحلي" in query:
            return {
                "role": "assistant",
                "content": "ببساطة: نكرم أصحاب الصور فقط ولا نعبدها [1].",
                "status": "answered",
                "is_followup": True,
                "citations": [
                    {
                        "index": 1,
                        "doc_id": "011_adoring_pictures__33a57036",
                        "chunk_ids": ["011_adoring_pictures__33a57036__chunk_01"],
                        "question_title": (
                            "الصور في المسيحي: هدفها، وهل نعاملها بإكرام أم نعبد الصور؟!"
                        ),
                        "book": "سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)",
                        "section": "أسئلة اللاهوت والإيمان والعقيدة",
                        "references": ["كتاب سؤال و جواب - القمص صليب حكيم"],
                        "url": "https://st-takla.org/011-Adoring-Pictures.html",
                        "excerpt": "نحن لا نعبد الصور ولكننا نحبها ونكرمها.",
                    }
                ],
                "retrieved_chunks": list(follow_up.chunks),
                "debug": {
                    "status": "answered",
                    "is_followup": True,
                    "model": "gemini/gemini-3.5-flash-lite",
                    "latency_ms": 3200.0,
                    "mode": "followup_reuse",
                    "rerank_mode": "off",
                    "reranked": False,
                    "best_dense_score": None,
                    "best_bm25_score": None,
                    "best_reranker_score": None,
                    "confidence_reason": "reused_previous_verified_sources",
                },
            }
        if "أعترف" in query:
            return {
                "role": "assistant",
                "content": PASTORAL_REFERRAL_MESSAGE,
                "status": "pastoral_referral",
                "is_followup": False,
                "citations": [],
                "retrieved_chunks": [],
                "debug": {
                    "status": "pastoral_referral",
                    "is_followup": False,
                    "model": "gemini/gemini-3.5-flash-lite",
                    "latency_ms": 0.2,
                    "mode": "pre_routing",
                    "rerank_mode": "off",
                    "reranked": False,
                    "best_dense_score": None,
                    "best_bm25_score": None,
                    "best_reranker_score": None,
                    "confidence_reason": "pastoral_pre_check",
                },
            }
        if "الصوم الكبير" in query:
            return {
                "role": "assistant",
                "content": ABSTENTION_MESSAGE,
                "status": "abstained",
                "is_followup": False,
                "citations": [],
                "retrieved_chunks": [],
                "debug": {
                    "status": "abstained",
                    "is_followup": False,
                    "model": "gemini/gemini-3.5-flash-lite",
                    "latency_ms": 2100.0,
                    "mode": "hybrid",
                    "rerank_mode": "auto",
                    "reranked": True,
                    "best_dense_score": 0.8139,
                    "best_bm25_score": 13.36,
                    "best_reranker_score": -3.4372,
                    "confidence_reason": "reranker(auto)=-3.4372 < 0.0000",
                },
            }
        sample_chunk = RetrievedChunk(
            chunk_id="011_adoring_pictures__33a57036__chunk_01",
            doc_id="011_adoring_pictures__33a57036",
            chunk_index=1,
            total_chunks=5,
            url="https://st-takla.org/011-Adoring-Pictures.html",
            book="سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)",
            section="أسئلة اللاهوت والإيمان والعقيدة",
            author=None,
            question_number=11,
            question_title="الصور في المسيحي: هدفها، وهل نعاملها بإكرام أم نعبد الصور؟!",
            references=["كتاب سؤال و جواب - القمص صليب حكيم"],
            word_count=20,
            text_display="نحن لا نعبد الصور ولكننا نحبها ونكرمها.",
            text_search="نحن لا نعبد الصور ولكننا نحبها ونكرمها",
            rank=1,
            score=0.032,
        )
        return {
            "role": "assistant",
            "content": "نحن لا نعبد الصور بل نكرم أصحابها [1].",
            "status": "answered",
            "is_followup": False,
            "citations": [
                {
                    "index": 1,
                    "doc_id": "011_adoring_pictures__33a57036",
                    "chunk_ids": ["011_adoring_pictures__33a57036__chunk_01"],
                    "question_title": "الصور في المسيحي: هدفها، وهل نعاملها بإكرام أم نعبد الصور؟!",
                    "book": "سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)",
                    "section": "أسئلة اللاهوت والإيمان والعقيدة",
                    "references": ["كتاب سؤال و جواب - القمص صليب حكيم"],
                    "url": "https://st-takla.org/011-Adoring-Pictures.html",
                    "excerpt": "نحن لا نعبد الصور ولكننا نحبها ونكرمها.",
                }
            ],
            "retrieved_chunks": [sample_chunk],
            "debug": {
                "status": "answered",
                "is_followup": False,
                "model": "gemini/gemini-3.5-flash-lite",
                "latency_ms": 8450.0,
                "mode": "hybrid",
                "rerank_mode": "auto",
                "reranked": True,
                "best_dense_score": 0.8403,
                "best_bm25_score": 11.63,
                "best_reranker_score": 0.3904,
                "confidence_reason": "reranker(auto)=0.3904 >= 0.0000",
            },
        }

    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=ready_status),
        patch("src.ui_helpers.build_retriever", return_value=object()),
        patch("src.ui_helpers.run_rag_query", side_effect=_fake_run_rag_query),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception
        assert len(at.pills) == 1
        assert len(at.pills[0].options) == 4

        # 1. Grounded creed question -> answered + source card expander.
        at.chat_input[0].set_value("ليه بنبوس صور القديسين؟").run()
        assert not at.exception
        assert any("نكرم أصحابها [1]" in m.value for m in at.markdown)
        assert len(at.expander) == 1

        # 1b. Clarification follow-up -> reuses previous chunks via build_followup_context!
        at.chat_input[0].set_value("مش فاهم وضحلي اكتر").run()
        assert not at.exception
        assert any("ببساطة: نكرم أصحاب الصور فقط" in m.value for m in at.markdown)
        assert len(at.expander) == 2

        # 2. Personal confession question -> pastoral referral info banner.
        at.chat_input[0].set_value("أنا وقعت في خطية ومكسوف أعترف").run()
        assert not at.exception
        assert len(at.info) == 1
        assert "أب اعترافك" in at.info[0].value

        # 3. Near-miss Coptic OOS trap -> abstained warning banner.
        at.chat_input[0].set_value("كم عدد أيام الصوم الكبير؟").run()
        assert not at.exception
        assert len(at.warning) == 1

        # 4. Clear chat resets history cleanly.
        at.button(key="clear_chat").click().run()
        assert not at.exception
        assert at.session_state["messages"] == []


def test_build_followup_context_guards_abstained_and_pastoral_turns() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        chunk_index=1,
        total_chunks=1,
        url="https://st-takla.org/d1.html",
        book="b",
        section="s",
        author=None,
        question_number=1,
        question_title="t",
        references=[],
        word_count=5,
        text_display="نص",
        text_search="نص",
        rank=1,
        score=0.5,
    )
    answered_hist = [
        {"role": "user", "content": "سؤال"},
        {
            "role": "assistant",
            "content": "إجابة [1]",
            "status": "answered",
            "retrieved_chunks": [chunk],
        },
    ]
    ctx = ui_helpers.build_followup_context(answered_hist)
    assert ctx is not None
    assert ctx.previous_query == "سؤال"
    assert ctx.chunks == [chunk]

    for blocked in ("abstained", "pastoral_referral"):
        blocked_hist = [
            {"role": "user", "content": "سؤال"},
            {"role": "assistant", "content": "رد", "status": blocked, "retrieved_chunks": [chunk]},
        ]
        assert ui_helpers.build_followup_context(blocked_hist) is None


def test_app_always_shows_verification_warning_banner_even_when_debug_off() -> None:
    ready_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=True,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )

    def _warn_reply(**_kwargs):
        return {
            "role": "assistant",
            "content": "إجابة موثّقة بعد إزالة الشاهد غير المطابق [1].",
            "status": "answered",
            "is_followup": False,
            "followup_type": "none",
            "simplification_level": 0,
            "topic_title": "سر التوبة والاعتراف",
            "root_query": "ما هو سر الاعتراف؟",
            "citations": [],
            "retrieved_chunks": [],
            "verification": {
                "passed": False,
                "terminology_fixes": ["الآب الكاهن -> الأب الكاهن"],
                "formatting_fixed": False,
                "verified_verses": [],
                "ungrounded_verses": ["يو 3: 16"],
                "retried": True,
                "warnings": [
                    "تمت إزالة شواهد كتابية غير مطابقة حرفيًا للنصوص المسترجعة: يو 3: 16."
                ],
            },
            "debug": {
                "status": "answered",
                "is_followup": False,
                "followup_type": "none",
                "simplification_level": 0,
                "model": "gemini/gemini-3.5-flash-lite",
                "latency_ms": 5000.0,
                "mode": "hybrid",
                "rerank_mode": "auto",
                "reranked": False,
                "best_dense_score": 0.87,
                "best_bm25_score": 12.0,
                "best_reranker_score": None,
                "confidence_reason": "dense_cosine=0.8700 >= 0.8200",
            },
        }

    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=ready_status),
        patch("src.ui_helpers.build_retriever", return_value=object()),
        patch("src.ui_helpers.run_rag_query", side_effect=_warn_reply),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        # Explicitly turn OFF the technical debug toggle.
        at.toggle(key="show_debug").set_value(False).run()
        at.chat_input[0].set_value("ما هو سر الاعتراف؟").run()

        assert not at.exception
        # Verification warning banner MUST still render even with debug OFF!
        assert len(at.warning) == 1
        assert "يو 3: 16" in at.warning[0].value


def test_app_feedback_up_down_and_duplicate_guard() -> None:
    ready_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=True,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )
    saved_records: list[dict[str, object]] = []

    def _capture_feedback(record, **_kwargs):
        saved_records.append(dict(record))
        return True, None

    def _fake_reply(*, query: str, **_kwargs):
        if "الصوم" in query:
            return {
                "role": "assistant",
                "content": ABSTENTION_MESSAGE,
                "status": "abstained",
                "user_query": query,
                "citations": [],
                "retrieved_chunks": [],
                "verification": None,
                "debug": {
                    "status": "abstained",
                    "model": "gemini/gemini-3.5-flash-lite",
                    "mode": "hybrid",
                    "rerank_mode": "auto",
                    "latency_ms": 150.0,
                },
            }
        return {
            "role": "assistant",
            "content": "إجابة موثّقة عن الشفاعة [1].",
            "status": "answered",
            "user_query": query,
            "citations": [{"index": 1, "doc_id": "005_shafa3a", "question_title": "الشفاعة"}],
            "retrieved_chunks": [],
            "verification": {"passed": True, "verified_verses": []},
            "debug": {
                "status": "answered",
                "model": "gemini/gemini-3.5-flash-lite",
                "mode": "hybrid",
                "rerank_mode": "auto",
                "latency_ms": 300.0,
            },
        }

    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=ready_status),
        patch("src.ui_helpers.build_retriever", return_value=object()),
        patch("src.ui_helpers.run_rag_query", side_effect=_fake_reply),
        patch("src.ui_helpers.append_feedback_record", side_effect=_capture_feedback),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()

        # 1. Answered turn -> thumbs up logs immediately and blocks duplicate submits.
        at.chat_input[0].set_value("ما هي الشفاعة؟").run()
        msg1_id = at.session_state["messages"][-1]["id"]
        at.button(key=f"fb_up_{msg1_id}").click().run()
        assert not at.exception
        assert len(saved_records) == 1
        assert saved_records[0]["rating"] == "up"
        assert saved_records[0]["cited_doc_ids"] == ["005_shafa3a"]
        assert at.session_state["feedback_submitted"][msg1_id] == "up"
        assert not [b for b in at.button if b.key == f"fb_up_{msg1_id}"]

        # 2. Abstained turn -> thumbs down opens inline 4-reason form and submits once.
        at.chat_input[0].set_value("كم عدد أيام الصوم الكبير؟").run()
        msg2_id = at.session_state["messages"][-1]["id"]
        at.button(key=f"fb_down_{msg2_id}").click().run()
        assert not at.exception
        at.radio(key=f"fb_reason_{msg2_id}").set_value("مصدر غير دقيق")
        at.text_input(key=f"fb_comment_{msg2_id}").set_value("سؤال عن الصوم")
        # Submit the inline form.
        submit_btn = [b for b in at.button if "إرسال الملاحظة" in b.label][0]
        submit_btn.click().run()
        assert not at.exception
        assert len(saved_records) == 2
        assert saved_records[1]["rating"] == "down"
        assert saved_records[1]["reason"] == "مصدر غير دقيق"
        assert saved_records[1]["comment"] == "سؤال عن الصوم"
        assert saved_records[1]["status"] == "abstained"
        assert at.session_state["feedback_submitted"][msg2_id] == "down"


def test_app_topic_filter_wiring_and_abstained_hint() -> None:
    ready_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=True,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )
    summary = ui_helpers.CorpusSummary(
        doc_count=119,
        chunk_count=491,
        topic_doc_counts={
            "التجسد ولاهوت المسيح": 27,
            "الأسرار السبعة والكهنوت": 12,
        },
    )
    captured_topics: list[str | None] = []

    def _capture_query(*, query: str, topic: str | None = None, **_kwargs):
        captured_topics.append(topic)
        return {
            "role": "assistant",
            "content": ABSTENTION_MESSAGE,
            "status": "abstained",
            "topic_filter": topic,
            "user_query": query,
            "citations": [],
            "retrieved_chunks": [],
            "verification": None,
            "debug": {
                "status": "abstained",
                "topic_filter": topic,
                "model": "gemini/gemini-3.5-flash-lite",
                "mode": "hybrid",
                "rerank_mode": "auto",
                "latency_ms": 80.0,
            },
        }

    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()

    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=ready_status),
        patch("src.ui_helpers.load_corpus_summary", return_value=summary),
        patch("src.ui_helpers.build_retriever", return_value=object()),
        patch("src.ui_helpers.run_rag_query", side_effect=_capture_query),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.selectbox(key="topic_filter").set_value("الأسرار السبعة والكهنوت").run()
        at.chat_input[0].set_value("ما هو الثالوث؟").run()

        assert not at.exception
        assert captured_topics == ["الأسرار السبعة والكهنوت"]
        assert len(at.warning) == 1
        assert "الأسرار السبعة والكهنوت" in at.warning[0].value
        assert "الكل" in at.warning[0].value


def test_app_one_click_index_builder_when_corpus_present() -> None:
    can_build_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=False,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )
    built_calls: list[bool] = []

    def _fake_build_index() -> int:
        built_calls.append(True)
        return 491

    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=can_build_status),
        patch("src.ui_helpers.build_vector_index", side_effect=_fake_build_index),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception
        assert [b for b in at.button if b.key == "build_index_now"]
        at.button(key="build_index_now").click().run()
        assert not at.exception
        assert built_calls == [True]


def test_app_disables_feedback_buttons_while_generating_and_tracks_recent_answers() -> None:
    # 1. Verify build_followup_context retains up to last 3 answers in a clarification chain.
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        chunk_index=1,
        total_chunks=1,
        url="https://st-takla.org/d1.html",
        book="b",
        section="s",
        author=None,
        question_number=44,
        question_title="أقنوم",
        references=[],
        word_count=5,
        text_display="نص",
        text_search="نص",
        rank=1,
        score=0.5,
    )
    chain = [
        {"role": "user", "content": "ما معنى أقنوم؟"},
        {
            "role": "assistant",
            "content": "الشرح الأول [1]",
            "status": "answered",
            "followup_type": "none",
            "simplification_level": 0,
            "root_query": "ما معنى أقنوم؟",
            "retrieved_chunks": [chunk],
        },
        {"role": "user", "content": "وضحلي اكتر"},
        {
            "role": "assistant",
            "content": "الشرح الثاني [1]",
            "status": "answered",
            "followup_type": "clarification",
            "simplification_level": 1,
            "root_query": "ما معنى أقنوم؟",
            "retrieved_chunks": [chunk],
        },
        {"role": "user", "content": "ابسط من كده"},
        {
            "role": "assistant",
            "content": "الشرح الثالث [1]",
            "status": "answered",
            "followup_type": "clarification",
            "simplification_level": 2,
            "root_query": "ما معنى أقنوم؟",
            "retrieved_chunks": [chunk],
        },
    ]
    ctx = ui_helpers.build_followup_context(chain)
    assert ctx is not None
    assert ctx.previous_answers == ("الشرح الأول [1]", "الشرح الثاني [1]", "الشرح الثالث [1]")

    # 2. Verify feedback buttons & chat input render disabled=True while is_generating is True.
    ready_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=True,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )
    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=ready_status),
        patch("src.ui_helpers.build_retriever", return_value=object()),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["messages"] = [
            {"id": "u1", "role": "user", "content": "ما معنى أقنوم؟"},
            {
                "id": "a1",
                "role": "assistant",
                "content": "إجابة موثّقة [1].",
                "status": "answered",
                "user_query": "ما معنى أقنوم؟",
                "citations": [],
                "retrieved_chunks": [],
                "verification": None,
                "debug": {
                    "status": "answered",
                    "model": "gemini/gemini-3.5-flash-lite",
                    "mode": "hybrid",
                    "rerank_mode": "auto",
                    "latency_ms": 200.0,
                },
            },
        ]
        at.session_state["is_generating"] = True
        at.session_state["pending_query"] = None
        at.run()

        assert not at.exception
        assert at.button(key="fb_up_a1").disabled is True
        assert at.button(key="fb_down_a1").disabled is True
        assert at.chat_input[0].disabled is True


def test_app_unified_source_filter_book_cards_and_multifilter_abstained_hint() -> None:
    # 1. Verify unified source filter resolution avoids contradictory pairs cleanly.
    assert ui_helpers.resolve_source_filter(ui_helpers.SOURCE_FILTER_ALL) == (None, None, None)
    assert ui_helpers.resolve_source_filter(ui_helpers.SOURCE_FILTER_BOOKS_ONLY) == (
        "book",
        None,
        "كتب قداسة البابا شنودة الثالث فقط",
    )
    assert ui_helpers.resolve_source_filter(ui_helpers.SOURCE_FILTER_FAQS_ONLY) == (
        "faq",
        None,
        "الأسئلة والأجوبة فقط",
    )
    assert ui_helpers.resolve_source_filter("طبيعة المسيح") == (
        None,
        "طبيعة المسيح",
        "كتاب «طبيعة المسيح»",
    )

    ready_status = ui_helpers.EnvironmentStatus(
        corpus_exists=True,
        chroma_exists=True,
        api_key_configured=True,
        default_model="gemini-3.5-flash-lite",
        default_provider="gemini",
    )
    summary = ui_helpers.CorpusSummary(
        doc_count=673,
        chunk_count=1869,
        topic_doc_counts={
            "التجسد ولاهوت المسيح": 92,
            "الأسرار السبعة والكهنوت": 166,
        },
        book_doc_counts={
            "طبيعة المسيح": 21,
            "الكهنوت": 124,
        },
        book_doc_count=554,
        faq_doc_count=119,
    )
    captured_calls: list[dict[str, object]] = []

    def _capture_query(
        *,
        query: str,
        topic: str | None = None,
        source_filter: str | None = None,
        **_kwargs,
    ):
        _, _, src_label = ui_helpers.resolve_source_filter(source_filter)
        captured_calls.append({"query": query, "topic": topic, "source_filter": source_filter})
        if "الطبيعة الواحدة" in query:
            return {
                "role": "assistant",
                "content": "نؤمن بطبيعة واحدة لله الكلمة المتجسد [1].",
                "status": "answered",
                "topic_filter": topic,
                "source_filter": src_label,
                "user_query": query,
                "citations": [
                    {
                        "index": 1,
                        "doc_id": "nature_of_christ__02",
                        "chunk_ids": ["nature_of_christ__02__chunk_01"],
                        "question_title": "2- عقيدة كنيستنا القبطية الأرثوذكسية",
                        "chapter_title": "2- عقيدة كنيستنا القبطية الأرثوذكسية",
                        "book": "طبيعة المسيح",
                        "book_title": "طبيعة المسيح",
                        "author": "قداسة البابا شنودة الثالث",
                        "source_type": "book",
                        "section": "طبيعة المسيح",
                        "references": [],
                        "url": "https://st-takla.org/Nature-of-Christ_02.html",
                        "excerpt": "نؤمن بطبيعة واحدة لله الكلمة المتجسد بلا اختلاط ولا امتزاج.",
                    }
                ],
                "retrieved_chunks": [],
                "verification": {"passed": True, "verified_verses": []},
                "debug": {
                    "status": "answered",
                    "topic_filter": topic,
                    "source_filter": src_label,
                    "model": "gemini/gemini-3.5-flash-lite",
                    "mode": "hybrid",
                    "rerank_mode": "auto",
                    "latency_ms": 210.0,
                },
            }
        return {
            "role": "assistant",
            "content": ABSTENTION_MESSAGE,
            "status": "abstained",
            "topic_filter": topic,
            "source_filter": src_label,
            "user_query": query,
            "citations": [],
            "retrieved_chunks": [],
            "verification": None,
            "debug": {
                "status": "abstained",
                "topic_filter": topic,
                "source_filter": src_label,
                "model": "gemini/gemini-3.5-flash-lite",
                "mode": "hybrid",
                "rerank_mode": "auto",
                "latency_ms": 95.0,
            },
        }

    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()

    with (
        patch("src.ui_helpers.check_environment_readiness", return_value=ready_status),
        patch("src.ui_helpers.load_corpus_summary", return_value=summary),
        patch("src.ui_helpers.build_retriever", return_value=object()),
        patch("src.ui_helpers.run_rag_query", side_effect=_capture_query),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception

        # 1. Select books-only filter + answer renders rich book citation provenance.
        at.selectbox(key="source_filter").set_value(ui_helpers.SOURCE_FILTER_BOOKS_ONLY).run()
        at.chat_input[0].set_value("ما هي عقيدة الطبيعة الواحدة؟").run()
        assert not at.exception
        assert captured_calls[-1]["source_filter"] == ui_helpers.SOURCE_FILTER_BOOKS_ONLY
        assert any(
            "قداسة البابا شنودة الثالث — كتاب «طبيعة المسيح»" in m.value for m in at.markdown
        )

        # 2. Combine Topic + specific Book -> abstained banner names BOTH active filters!
        at.selectbox(key="topic_filter").set_value("الأسرار السبعة والكهنوت").run()
        at.selectbox(key="source_filter").set_value("طبيعة المسيح").run()
        at.chat_input[0].set_value("سؤال غير مطابق").run()
        assert not at.exception
        assert captured_calls[-1]["topic"] == "الأسرار السبعة والكهنوت"
        assert captured_calls[-1]["source_filter"] == "طبيعة المسيح"
        assert len(at.warning) == 1
        assert "الأسرار السبعة والكهنوت" in at.warning[0].value
        assert "كتاب «طبيعة المسيح»" in at.warning[0].value
        assert "الكل" in at.warning[0].value


def test_serialize_generation_result_with_real_retrieval_result_contract() -> None:
    """Guard against dataclass/serializer schema drift using real RetrievalResult instances."""
    chunk = RetrievedChunk(
        chunk_id="nature__ch02__chunk_01",
        doc_id="nature__ch02",
        chunk_index=1,
        total_chunks=2,
        url="https://st-takla.org/Nature-of-Christ_02.html",
        book="طبيعة المسيح",
        section="طبيعة المسيح",
        topic="التجسد ولاهوت المسيح",
        parent_id="nature__ch02__parent_01",
        parent_text="نص الأصل الكامل حول الطبيعة الواحدة للكلمة المتجسد (يو 1: 14).",
        source_type="book",
        book_id="nature_of_christ",
        book_title="طبيعة المسيح",
        chapter_title="2- عقيدة كنيستنا القبطية الأرثوذكسية",
        author="قداسة البابا شنودة الثالث",
        question_number=2,
        question_title="2- عقيدة كنيستنا القبطية الأرثوذكسية",
        references=[],
        word_count=12,
        text_display="نص مقطع فرعي مختصر.",
        text_search="نص مقطع فرعي مختصر",
        rank=1,
        score=0.032,
        bm25_score=9.4,
        bm25_rank=1,
        dense_score=0.8812,
        dense_rank=1,
        rrf_score=0.032,
    )
    citation = Citation(
        index=1,
        doc_id=chunk.doc_id,
        chunk_ids=[chunk.chunk_id],
        question_title=chunk.question_title,
        book=chunk.book,
        section=chunk.section,
        references=[],
        url=chunk.url,
        author=chunk.author,
        book_title=chunk.book_title,
        chapter_title=chunk.chapter_title,
        source_type=chunk.source_type,
    )
    verification = VerificationReport(
        passed=True,
        terminology_fixes=[],
        formatting_fixed=False,
        verified_verses=["يو 1: 14"],
        ungrounded_verses=[],
        retried=False,
        warnings=[],
    )

    # 1. All filters None (unfiltered query) -> must serialize cleanly without AttributeError.
    unfiltered_retrieval = RetrievalResult(
        query="ما هي الطبيعة الواحدة؟",
        normalized_query="ما هي الطبيعه الواحده",
        mode="hybrid",
        reranked=False,
        rerank_mode="auto",
        chunks=[chunk],
        is_confident=True,
        best_score=0.8812,
        confidence_threshold=0.82,
        confidence_reason="dense_cosine=0.8812 >= 0.8200",
        best_dense_score=0.8812,
        best_bm25_score=9.4,
        best_reranker_score=None,
        latency_ms=42.3,
        retrieval_ms=41.8,
        rerank_ms=0.0,
    )
    assert unfiltered_retrieval.topic_filter is None
    assert unfiltered_retrieval.author_filter is None
    assert unfiltered_retrieval.book_title_filter is None
    assert unfiltered_retrieval.source_type_filter is None
    assert unfiltered_retrieval.active_filters == {}

    unfiltered_gen = GenerationResult(
        query="ما هي الطبيعة الواحدة؟",
        answer="نؤمن بطبيعة واحدة لله الكلمة المتجسد (يو 1: 14) [1].",
        status="answered",
        citations=[citation],
        retrieval=unfiltered_retrieval,
        model="gemini/gemini-3.5-flash-lite",
        latency_ms=1250.0,
        llm_ms=1195.4,
        verification=verification,
    )
    payload = ui_helpers.serialize_generation_result(unfiltered_gen)
    assert payload["topic_filter"] is None
    assert payload["source_filter"] is None
    assert payload["debug"]["source_filter"] is None
    assert payload["debug"]["retrieval_ms"] == 41.8
    assert payload["debug"]["rerank_ms"] == 0.0
    assert payload["debug"]["llm_ms"] == 1195.4
    assert ui_helpers.format_latency_breakdown(payload["debug"]) == "بحث 42ms · توليد 1.2s"
    assert payload["citations"][0]["excerpt"] == chunk.parent_text
    assert payload["citations"][0]["author"] == "قداسة البابا شنودة الثالث"

    # 2. Combined topic + book_title filter set on real RetrievalResult.
    filtered_retrieval = RetrievalResult(
        query="ما هي الطبيعة الواحدة؟",
        normalized_query="ما هي الطبيعه الواحده",
        mode="hybrid",
        reranked=False,
        rerank_mode="auto",
        chunks=[chunk],
        is_confident=True,
        best_score=0.8812,
        confidence_threshold=0.82,
        confidence_reason="dense_cosine=0.8812 >= 0.8200",
        best_dense_score=0.8812,
        best_bm25_score=9.4,
        best_reranker_score=None,
        latency_ms=35.0,
        topic_filter="التجسد ولاهوت المسيح",
        book_title_filter="طبيعة المسيح",
    )
    assert filtered_retrieval.active_filters == {
        "topic": "التجسد ولاهوت المسيح",
        "book_title": "طبيعة المسيح",
    }
    filtered_payload = ui_helpers.serialize_generation_result(
        GenerationResult(
            query="ما هي الطبيعة الواحدة؟",
            answer="نؤمن بطبيعة واحدة [1].",
            status="answered",
            citations=[citation],
            retrieval=filtered_retrieval,
            model="gemini/gemini-3.5-flash-lite",
            latency_ms=900.0,
            verification=verification,
        )
    )
    assert filtered_payload["topic_filter"] == "التجسد ولاهوت المسيح"
    assert filtered_payload["source_filter"] == "كتاب «طبيعة المسيح»"
    assert filtered_payload["debug"]["source_filter"] == "كتاب «طبيعة المسيح»"

    # 3. source_type_filter="book" and empty-candidates abstention.
    books_only_retrieval = RetrievalResult(
        query="سؤال بلا نتائج",
        normalized_query="سوال بلا نتايج",
        mode="hybrid",
        reranked=False,
        rerank_mode="auto",
        chunks=[],
        is_confident=False,
        best_score=0.0,
        confidence_threshold=0.82,
        confidence_reason="no_candidates",
        best_dense_score=None,
        best_bm25_score=0.0,
        best_reranker_score=None,
        latency_ms=10.0,
        source_type_filter="book",
    )
    books_only_payload = ui_helpers.serialize_generation_result(
        GenerationResult(
            query="سؤال بلا نتائج",
            answer=ABSTENTION_MESSAGE,
            status="abstained",
            citations=[],
            retrieval=books_only_retrieval,
            model="gemini/gemini-3.5-flash-lite",
            latency_ms=10.0,
        )
    )
    assert books_only_payload["source_filter"] == "كتب قداسة البابا شنودة الثالث فقط"
    assert books_only_payload["retrieved_chunks"] == []

    # 4. Pastoral referral (retrieval=None) serializes cleanly.
    pastoral_payload = ui_helpers.serialize_generation_result(
        GenerationResult(
            query="مكسوف أعترف",
            answer=PASTORAL_REFERRAL_MESSAGE,
            status="pastoral_referral",
            citations=[],
            retrieval=None,
            model="gemini/gemini-3.5-flash-lite",
            latency_ms=0.2,
        )
    )
    assert pastoral_payload["topic_filter"] is None
    assert pastoral_payload["source_filter"] is None
    assert pastoral_payload["debug"]["mode"] == "pre_routing"
    assert pastoral_payload["debug"]["retrieval_ms"] == 0.0
    assert pastoral_payload["debug"]["rerank_ms"] == 0.0
    assert pastoral_payload["debug"]["llm_ms"] == 0.0
    assert ui_helpers.format_latency_breakdown(pastoral_payload["debug"]) is None

    # 5. Stage latency breakdown formatting with all 3 stages vs. abstention without LLM.
    assert (
        ui_helpers.format_latency_breakdown(
            {"retrieval_ms": 90.0, "rerank_ms": 1400.0, "llm_ms": 4200.0}
        )
        == "بحث 90ms · تدقيق 1.4s · توليد 4.2s"
    )
    assert (
        ui_helpers.format_latency_breakdown(
            {"retrieval_ms": 85.0, "rerank_ms": 1350.0, "llm_ms": 0.0}
        )
        == "بحث 85ms · تدقيق 1.4s"
    )
