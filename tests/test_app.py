"""Fast headless AppTest and helper unit tests for the Streamlit Arabic RTL UI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src import ui_helpers
from src.generator import ABSTENTION_MESSAGE, PASTORAL_REFERRAL_MESSAGE
from src.retriever import RetrievedChunk

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_ui_helpers_environment_readiness_and_models(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    missing_env = tmp_path / "empty.env"
    missing_env.write_text("", encoding="utf-8")

    status_missing = ui_helpers.check_environment_readiness(
        corpus_path=tmp_path / "missing.jsonl",
        chroma_dir=tmp_path / "missing_chroma",
        dotenv_path=missing_env,
    )
    assert status_missing.retrieval_ready is False
    assert status_missing.api_key_configured is False

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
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
    )
    assert status_ready.retrieval_ready is True
    assert status_ready.api_key_configured is True
    assert status_ready.default_model == "gemini-3.5-flash"

    models = ui_helpers.get_available_models("custom-qwen-model")
    assert models[0] == "custom-qwen-model"
    assert "gemini-3.5-flash-lite" in models
    assert "gemini-3.5-flash" in models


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
