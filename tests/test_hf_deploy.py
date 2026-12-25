"""Offline unit tests for the Hugging Face Spaces (Gradio) deployment layer.

Covers:
- ``src/bundle_loader.py`` (no-op when present, valid extraction + marker, zip-slip blocking)
- ``gradio_app.py``:
  * inline citation stripping (keeping Bible refs & Markdown links intact)
  * 100% HTML-free pure Markdown replies & native Copy button wiring
  * native ``chatbot.like`` 👍/👎 feedback (local JSONL + mocked HF Dataset upload + fallback)
  * colloquial Egyptian follow-up anchoring (with zero OOS leak)
  * 4s cooldown, graceful errors, pastoral routing without API key
  * strict CPU device pinning against ZeroGPU's CUDA stub & hidden ``@spaces.GPU`` hook
  * empty-state vs. active-chat visibility switching & iframe-safe Light/Dark CSS
- ``scripts/package_bundle.py`` and ``scripts/export_hf_space.py``
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

import gradio_app
from scripts.export_hf_space import (
    DEFAULT_GRADIO_SDK_VERSION,
    RUNTIME_SRC_FILES,
    export_hf_space,
)
from scripts.package_bundle import package_bundle
from src import bundle_loader
from src.generator import FollowUpContext
from src.retriever import (
    CrossEncoderReranker,
    E5Embedder,
    HybridRetriever,
    RetrievedChunk,
)

_RAW_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")


def _create_dummy_index_tree(root: Path) -> tuple[Path, Path, Path]:
    """Create minimal non-empty ChromaDB + corpus + parents files under ``root``."""
    chroma_dir = root / "chroma_db"
    (chroma_dir / "segment_01").mkdir(parents=True, exist_ok=True)
    (chroma_dir / "chroma.sqlite3").write_bytes(b"SQLite format 3\x00dummy-index-bytes")
    (chroma_dir / "segment_01" / "data.bin").write_bytes(b"\x01\x02\x03\x04")

    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = processed_dir / "corpus.jsonl"
    parents_path = processed_dir / "parents.jsonl"
    corpus_path.write_text('{"chunk_id":"c1","doc_id":"d1"}\n', encoding="utf-8")
    parents_path.write_text('{"parent_id":"p1","parent_text":"نص"}\n', encoding="utf-8")
    return chroma_dir, corpus_path, parents_path


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="nature_of_christ__ch01__c01",
        doc_id="nature_of_christ__ch01",
        chunk_index=1,
        total_chunks=2,
        url="https://st-takla.org/books/pope-sheenouda-iii/nature-of-christ/one-nature.html",
        book="طبيعة المسيح",
        section="اللاهوت والعقيدة",
        author="قداسة البابا شنودة الثالث",
        question_number=None,
        question_title="الطبيعة الواحدة للكلمة المتجسد",
        references=[],
        word_count=190,
        text_display="نص مقطع عن طبيعة المسيح الواحدة.",
        text_search="نص مقطع عن طبيعه المسيح الواحده",
        rank=1,
        score=0.88,
        topic="التجسد ولاهوت المسيح",
        parent_id="nature_of_christ__ch01__p01",
        parent_text="نص الفقرة الكاملة المرجعية عن الطبيعة الواحدة للكلمة المتجسد.",
        source_type="book",
        book_id="nature_of_christ",
        book_title="طبيعة المسيح",
        chapter_title="الطبيعة الواحدة للكلمة المتجسد",
    )


# ---------------------------------------------------------------------------
# src/bundle_loader.py & scripts/package_bundle.py
# ---------------------------------------------------------------------------


def test_bundle_loader_noop_when_artifacts_already_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_dummy_index_tree(tmp_path)

    def _forbid_download(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Download should never be called when local bundle exists")

    monkeypatch.setattr(bundle_loader, "_download_file", _forbid_download)
    status = bundle_loader.ensure_bundle_ready(base_dir=tmp_path)
    assert status.ready is True
    assert status.downloaded is False


def test_package_and_bundle_loader_valid_extraction_with_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_root = tmp_path / "source"
    chroma_dir, corpus_path, parents_path = _create_dummy_index_tree(src_root)
    zip_out = tmp_path / "dist" / "bundle.zip"

    stats = package_bundle(
        chroma_dir=chroma_dir,
        corpus_path=corpus_path,
        parents_path=parents_path,
        output_zip=zip_out,
    )
    assert stats["file_count"] == 4
    assert zip_out.is_file()

    dest_root = tmp_path / "deployed"
    dest_root.mkdir()

    def _fake_download(url: str, dest_path: Path, *, timeout: int = 180) -> None:
        assert url == "https://example.test/coptic-bundle.zip"
        shutil.copy2(zip_out, dest_path)

    monkeypatch.setattr(bundle_loader, "_download_file", _fake_download)

    status = bundle_loader.ensure_bundle_ready(
        base_dir=dest_root,
        bundle_url="https://example.test/coptic-bundle.zip",
    )
    assert status.ready is True
    assert status.downloaded is True
    assert status.file_count == 4
    assert bundle_loader.is_bundle_present(dest_root) is True

    marker_path = dest_root / bundle_loader.MARKER_REL_PATH
    assert marker_path.is_file()
    marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker_data["ready"] is True
    assert marker_data["file_count"] == 4

    monkeypatch.setattr(
        bundle_loader,
        "_download_file",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected download")),
    )
    second = bundle_loader.ensure_bundle_ready(base_dir=dest_root)
    assert second.ready is True
    assert second.downloaded is False


def test_bundle_roundtrip_with_real_chromadb_collection(tmp_path: Path) -> None:
    """Prove packaging + fresh extraction preserves a real, queryable ChromaDB collection."""
    src_root = tmp_path / "src_repo"
    processed = src_root / "data" / "processed"
    processed.mkdir(parents=True)
    corpus_path = processed / "corpus.jsonl"
    parents_path = processed / "parents.jsonl"
    chroma_dir = src_root / "chroma_db"

    corpus_row = {
        "chunk_id": "salvation__ch01__c01",
        "doc_id": "salvation__ch01",
        "chunk_index": 1,
        "total_chunks": 1,
        "url": "https://st-takla.org/salvation.html",
        "book": "الخلاص في المفهوم الأرثوذكسي",
        "book_title": "الخلاص في المفهوم الأرثوذكسي",
        "chapter_title": "الخلاص بالإيمان والأعمال",
        "section": "اللاهوت",
        "author": "قداسة البابا شنودة الثالث",
        "source_type": "book",
        "topic": "الفداء والصليب والقيامة",
        "question_title": "الخلاص بالإيمان والأعمال",
        "references": [],
        "word_count": 12,
        "text_display": "الخلاص في المفهوم الأرثوذكسي يشمل الإيمان والأعمال والجهاد.",
        "text_search": "الخلاص في المفهوم الارثوذكسي يشمل الايمان والاعمال والجهاد",
        "parent_id": "salvation__ch01__p01",
    }
    corpus_path.write_text(json.dumps(corpus_row, ensure_ascii=False) + "\n", encoding="utf-8")
    parents_path.write_text(
        json.dumps(
            {
                "parent_id": "salvation__ch01__p01",
                "doc_id": "salvation__ch01",
                "text_display": corpus_row["text_display"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    class _UnitEmbedder:
        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            return [[0.6, 0.8, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [0.6, 0.8, 0.0, 0.0]

    builder = HybridRetriever(
        corpus_path=corpus_path,
        chroma_dir=chroma_dir,
        embedder=_UnitEmbedder(),
        device="cpu",
    )
    assert builder.build_index(rebuild=True) == 1
    builder._chroma_client = None

    zip_path = tmp_path / "dist" / "bundle.zip"
    package_bundle(
        chroma_dir=chroma_dir,
        corpus_path=corpus_path,
        parents_path=parents_path,
        output_zip=zip_path,
    )

    deployed = tmp_path / "deployed_space"
    deployed.mkdir()
    extracted = bundle_loader.safe_extract_bundle(zip_path, deployed)
    assert extracted >= 3

    loaded = HybridRetriever(
        corpus_path=deployed / "data" / "processed" / "corpus.jsonl",
        chroma_dir=deployed / "chroma_db",
        embedder=_UnitEmbedder(),
        device="cpu",
    )
    col = loaded._get_or_create_collection()
    assert col.count() == 1
    res = loaded.search("الخلاص في المفهوم الأرثوذكسي", mode="dense", rerank_mode="off")
    assert res.best_dense_score is not None
    assert res.best_dense_score > 0.99
    assert res.is_confident is True


@pytest.mark.parametrize(
    "malicious_member",
    [
        "../evil.txt",
        "chroma_db/../../escaped.txt",
        "/etc/passwd",
        "C:/Windows/evil.txt",
        "src/injected.py",
    ],
)
def test_bundle_loader_blocks_zip_slip_and_disallowed_paths(
    tmp_path: Path,
    malicious_member: str,
) -> None:
    bad_zip = tmp_path / "malicious.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("chroma_db/chroma.sqlite3", b"ok")
        zf.writestr("data/processed/corpus.jsonl", "{}\n")
        zf.writestr("data/processed/parents.jsonl", "{}\n")
        zf.writestr(malicious_member, "pwned")

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    with pytest.raises(bundle_loader.BundleError):
        bundle_loader.safe_extract_bundle(bad_zip, target_dir)

    assert not (target_dir / "chroma_db").exists()
    assert not (target_dir / "data").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_bundle_loader_rejects_incomplete_zip_archive(tmp_path: Path) -> None:
    incomplete_zip = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(incomplete_zip, "w") as zf:
        zf.writestr("chroma_db/chroma.sqlite3", b"ok")
        zf.writestr("data/processed/corpus.jsonl", "{}\n")

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    with pytest.raises(bundle_loader.BundleError, match="missing required artifacts"):
        bundle_loader.safe_extract_bundle(incomplete_zip, target_dir)
    assert not (target_dir / "chroma_db").exists()


def test_package_bundle_raises_when_required_artifact_missing(tmp_path: Path) -> None:
    chroma_dir, corpus_path, parents_path = _create_dummy_index_tree(tmp_path)
    parents_path.unlink()
    with pytest.raises(FileNotFoundError, match="parents.jsonl"):
        package_bundle(
            chroma_dir=chroma_dir,
            corpus_path=corpus_path,
            parents_path=parents_path,
            output_zip=tmp_path / "out.zip",
        )


# ---------------------------------------------------------------------------
# 1. Inline citation stripping & 2. Pure HTML-free Markdown replies
# ---------------------------------------------------------------------------


def test_strip_inline_citations_preserves_bible_refs_and_cleans_spacing() -> None:
    raw = (
        "تعلّم الكنيسة سلطان الحل والربط (مت 18: 18) [1][2]، "
        "كما يظهر في إنجيل يوحنا (يو 20: 23) [1, 2] . "
        "وهل هذا واضح [3] ؟ راجع [المصدر](https://st-takla.org/a.html) [4] :"
    )
    cleaned = gradio_app.strip_inline_citations(raw)
    assert "(مت 18: 18)" in cleaned
    assert "(يو 20: 23)" in cleaned
    assert "[المصدر](https://st-takla.org/a.html)" in cleaned
    for token in ("[1]", "[2]", "[3]", "[4]", "[1, 2]", "  ", " ،", " .", " ؟", " :"):
        assert token not in cleaned


def test_gradio_format_readable_prose_splits_wall_of_text_without_html() -> None:
    dense_wall = (
        "تعلم الكنيسة القبطية الأرثوذكسية أن الخلاص ليس مجرد لحظة عابرة بل هو حياة كاملة مع الله "
        "تبدأ بالإيمان والمعمودية وتستمر بالتوبة والجهاد الروحي طوال العمر (مت 10: 22) [1]. "
        "ويؤكد قداسة البابا شنودة الثالث أن الإيمان العامل بالمحبة لا ينفصل أبدًا عن الأعمال "
        "الصالحة كما يعلّم الرسول يعقوب بوضوح في رسالته (يع 2: 17) [1][2]. "
        "كما يوضح الكتاب المقدس أن المؤمن مطالب بأن يتمم خلاصه بخوف ورعدة في شركة الكنيسة "
        "وممارسة الأسرار المقدسة يومًا بعد يوم [2]. "
        "ولهذا ترفض الكنيسة بدعة الخلاص في لحظة واحدة دون جهاد أو ثبات حتى المنتهى [1, 2]."
    )
    formatted = gradio_app.format_readable_prose(dense_wall)
    assert "\n\n" in formatted
    assert "(مت 10: 22)" in formatted
    assert "(يع 2: 17)" in formatted
    assert "[1]" not in formatted
    assert "[2]" not in formatted
    assert _RAW_HTML_TAG_RE.search(formatted) is None

    bulleted = "- النقطة الأولى [1]\n- راجع [الرابط](https://st-takla.org)"
    formatted_bullets = gradio_app.format_readable_prose(bulleted)
    assert "- النقطة الأولى\n" in formatted_bullets
    assert "[الرابط](https://st-takla.org)" in formatted_bullets


def test_gradio_format_assistant_reply_is_pure_html_free_markdown() -> None:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "تعلم الكنيسة أن للسيد المسيح طبيعة واحدة من طبيعتين (يو 1: 14) [1][2].",
        "status": "answered",
        "citations": [
            {
                "index": 1,
                "doc_id": "nature_of_christ__ch01",
                "source_type": "book",
                "author": "قداسة البابا شنودة الثالث",
                "book": "طبيعة المسيح",
                "book_title": "طبيعة المسيح",
                "chapter_title": "الطبيعة الواحدة <script>المتجسد</script>",
                "question_title": "الطبيعة الواحدة للكلمة المتجسد",
                "url": "https://st-takla.org/books/pope-sheenouda-iii/nature-of-christ/01.html",
            }
        ],
        "verification": {"passed": True},
        "debug": {"status": "answered", "best_dense_score": 0.8712},
    }

    rendered = gradio_app.format_assistant_reply_markdown(msg)
    # 100% pure Markdown: ZERO raw HTML tags anywhere in the reply!
    assert _RAW_HTML_TAG_RE.search(rendered) is None
    assert "(يو 1: 14)." in rendered
    assert "[1]" not in rendered
    assert "[2]" not in rendered
    assert "**المصادر:**" in rendered
    assert "https://st-takla.org/books/pope-sheenouda-iii/nature-of-christ/01.html" in rendered
    assert "قداسة البابا شنودة الثالث — كتاب «طبيعة المسيح»" in rendered
    assert "<script>" not in rendered

    for forbidden in ("Dense:", "Rerank:", "<details", "<div", "<sup", "<a ", "تحقق سليم"):
        assert forbidden not in rendered

    # Pastoral, abstained, and ungrounded-warning replies MUST also be pure HTML-free Markdown.
    for sample in (
        {"role": "assistant", "content": "تواصل مع أب اعترافك.", "status": "pastoral_referral"},
        {"role": "assistant", "content": "خارج النطاق.", "status": "abstained"},
        {
            "role": "assistant",
            "content": "إجابة [1].",
            "status": "answered",
            "verification": {"passed": False},
        },
    ):
        md = gradio_app.format_assistant_reply_markdown(sample)
        assert _RAW_HTML_TAG_RE.search(md) is None
        assert ">" in md


# ---------------------------------------------------------------------------
# 3. Native 👍/👎 feedback (local JSONL + async/sync private HF Dataset)
# ---------------------------------------------------------------------------


def test_handle_feedback_writes_local_jsonl_and_uploads_to_hf_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [
        {"role": "user", "content": "ما معنى لقب والدة الإله؟"},
        {
            "role": "assistant",
            "content": "تُدعى السيدة العذراء والدة الإله لأن المولود منها هو الله.",
        },
    ]
    log_path = tmp_path / "feedback_logs" / "feedback.jsonl"

    uploaded_calls: list[dict[str, Any]] = []

    class _FakeHfApi:
        def __init__(self, *, token: str | None = None) -> None:
            self.token = token

        def upload_file(self, **kwargs: Any) -> None:
            raw_bytes = kwargs["path_or_fileobj"].read()
            uploaded_calls.append(
                {
                    "token": self.token,
                    "repo_id": kwargs["repo_id"],
                    "repo_type": kwargs["repo_type"],
                    "path_in_repo": kwargs["path_in_repo"],
                    "payload": json.loads(raw_bytes.decode("utf-8")),
                }
            )

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("HF_FEEDBACK_DATASET", "Tyr2/coptic-creed-feedback")
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")

    like_data = types.SimpleNamespace(index=1, liked=True, value=history[1]["content"])
    rec = gradio_app.handle_feedback(
        history,
        like_data,
        log_path=log_path,
        async_upload=False,
    )

    assert rec["vote"] == "up"
    assert rec["question"] == "ما معنى لقب والدة الإله؟"
    assert "والدة الإله" in rec["answer"]
    assert rec["message_index"] == 1
    assert "timestamp_utc" in rec

    # Local JSONL written cleanly in UTF-8.
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["vote"] == "up"
    assert saved["question"] == "ما معنى لقب والدة الإله؟"

    # Remote HF Dataset uploaded to a unique events/YYYY-MM-DD/<ts>_<uuid>.json file.
    assert len(uploaded_calls) == 1
    call = uploaded_calls[0]
    assert call["token"] == "hf_test_secret_token"
    assert call["repo_id"] == "Tyr2/coptic-creed-feedback"
    assert call["repo_type"] == "dataset"
    assert re.match(
        r"^events/\d{4}-\d{2}-\d{2}/\d{8}T\d{12}Z_[0-9a-f]{8}\.json$",
        call["path_in_repo"],
    )
    assert call["payload"]["vote"] == "up"
    assert call["payload"]["question"] == "ما معنى لقب والدة الإله؟"


def test_handle_feedback_handles_missing_token_list_index_and_network_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    history = [
        {"role": "user", "content": "سؤال تجريبي"},
        {"role": "assistant", "content": "إجابة تجريبية"},
    ]
    log_path = tmp_path / "feedback_logs" / "feedback.jsonl"

    # Case A: HF_FEEDBACK_DATASET set without HF_TOKEN -> warns and saves locally cleanly.
    monkeypatch.setenv("HF_FEEDBACK_DATASET", "Tyr2/coptic-creed-feedback")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    like_down = types.SimpleNamespace(index=[1], liked=False, value="إجابة تجريبية")
    rec_a = gradio_app.handle_feedback(
        history,
        like_down,
        log_path=log_path,
        async_upload=False,
    )
    assert rec_a["vote"] == "down"
    assert rec_a["question"] == "سؤال تجريبي"
    assert "HF_TOKEN is missing" in capsys.readouterr().out

    # Case B: HF_TOKEN set but HfApi.upload_file raises network error -> never crashes UI.
    class _FailingHfApi:
        def __init__(self, *, token: str | None = None) -> None:
            pass

        def upload_file(self, **kwargs: Any) -> None:
            raise ConnectionError("network unreachable")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _FailingHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("HF_TOKEN", "hf_dummy")

    rec_b = gradio_app.handle_feedback(
        history,
        like_down,
        log_path=log_path,
        async_upload=False,
    )
    assert rec_b["vote"] == "down"
    assert "Failed to upload feedback" in capsys.readouterr().out
    assert len(log_path.read_text(encoding="utf-8").strip().splitlines()) == 2


# ---------------------------------------------------------------------------
# 4. Colloquial Egyptian follow-up anchoring (with zero OOS leak)
# ---------------------------------------------------------------------------


def test_colloquial_egyptian_followup_anchoring_and_oos_safety() -> None:
    theotokos_ctx = FollowUpContext(
        previous_query="ليه الكنيسة بتسمي العذراء والدة الإله؟",
        previous_answer="لأن المولود منها هو الله المتجسد.",
        previous_status="answered",
        chunks=[_sample_chunk()],
        previous_question_title="لماذا تدعو الكنيسة السيدة العذراء بوالدة الإله؟",
    )

    # Exact live-test colloquial Egyptian follow-up MUST anchor to the active topic!
    anchored = gradio_app.anchor_colloquial_followup_query(
        "طب إيه الشواهد من الكتاب المقدس اللي بتأكد الكلام ده؟",
        theotokos_ctx,
    )
    assert "لماذا تدعو الكنيسة السيدة العذراء بوالدة الإله؟" in anchored
    assert "الشواهد من الكتاب المقدس" in anchored

    # Other colloquial anaphoric & evidence follow-ups also anchor cleanly.
    anchored_2 = gradio_app.anchor_colloquial_followup_query(
        "ممكن آيات أكتر بتثبت ده؟",
        theotokos_ctx,
    )
    assert "والدة الإله" in anchored_2

    anchored_3 = gradio_app.anchor_colloquial_followup_query(
        "طب إيه الدليل من الكتاب المقدس؟",
        theotokos_ctx,
    )
    assert "والدة الإله" in anchored_3

    # Pure clarification follow-ups stay untouched for GroundedGenerator's clarification path.
    assert (
        gradio_app.anchor_colloquial_followup_query("وضحلي أكتر", theotokos_ctx)
        == "وضحلي أكتر"
    )
    assert (
        gradio_app.anchor_colloquial_followup_query("simplify", theotokos_ctx)
        == "simplify"
    )

    # Standalone OOS questions MUST NEVER be anchored (zero OOS leak!).
    for oos_q in (
        "كم عدد حروف الأبجدية القبطية؟",
        "وهل يجوز أكل السمك في الصوم الكبير؟",
        "ما هي أفضل طريقة لعمل الكشري المصري؟",
    ):
        assert gradio_app.anchor_colloquial_followup_query(oos_q, theotokos_ctx) == oos_q

    # Without an active answered FollowUpContext, nothing is rewritten.
    assert (
        gradio_app.anchor_colloquial_followup_query(
            "طب إيه الشواهد من الكتاب المقدس اللي بتأكد الكلام ده؟",
            None,
        )
        == "طب إيه الشواهد من الكتاب المقدس اللي بتأكد الكلام ده؟"
    )


# ---------------------------------------------------------------------------
# Session cooldown, errors, multi-turn chat, CPU pin, ZeroGPU & layout tests
# ---------------------------------------------------------------------------


def test_gradio_cooldown_and_error_classification() -> None:
    allowed, rem = gradio_app.check_session_cooldown(None, 100.0)
    assert allowed is True and rem == 0.0
    allowed_fast, rem_fast = gradio_app.check_session_cooldown(100.0, 101.5, cooldown_seconds=4.0)
    assert allowed_fast is False and rem_fast == pytest.approx(2.5)
    allowed_ok, rem_ok = gradio_app.check_session_cooldown(100.0, 104.0, cooldown_seconds=4.0)
    assert allowed_ok is True and rem_ok == 0.0

    msg_key = gradio_app.classify_user_facing_error("GEMINI_API_KEY is missing from environment")
    assert "قيد الإعداد" in msg_key and "GEMINI_API_KEY" not in msg_key

    msg_429 = gradio_app.classify_user_facing_error(
        "429 RESOURCE_EXHAUSTED: quota exceeded for AQ.SECRET_TOKEN_XYZ"
    )
    assert "ضغط مؤقت" in msg_429 and "AQ.SECRET_TOKEN_XYZ" not in msg_429

    msg_503 = gradio_app.classify_user_facing_error("503 UNAVAILABLE model overloaded")
    assert "مشغولة مؤقتًا" in msg_503


def test_gradio_css_enforces_iframe_safe_centered_layout_and_contrast() -> None:
    css = gradio_app.CUSTOM_CSS
    assert "max-width: 820px !important;" in css
    assert "margin: 0 auto !important;" in css
    assert "scrollbar-width: thin;" in css
    assert "white-space: nowrap !important;" in css
    assert "min-width: fit-content !important;" in css
    assert "body.dark" in css
    assert "--cc-bg: #ffffff;" in css
    assert "--cc-bg: #212121;" in css
    assert "--cc-user-bg: #f0f0f0;" in css
    assert "--cc-user-bg: #2f2f2f;" in css
    for forbidden in (
        "100dvh",
        "100vh",
        "display: none",
        "visibility: hidden",
        "overflow: hidden",
        "position: sticky",
    ):
        assert forbidden not in css
    assert "اسأل أي سؤال في العقيدة القبطية الأرثوذكسية" in gradio_app._build_welcome_html()
    assert len(gradio_app.EXAMPLE_QUESTIONS) == 4


def test_gradio_handle_chat_turn_followup_anchoring_cooldown_and_pastoral() -> None:
    state = gradio_app.new_session_state()
    chat, state, cleared, notice = gradio_app.handle_chat_turn(
        "أنا وقعت في خطية كبيرة ومكسوف أعترف لأبونا، أعمل إيه؟",
        state,
        api_key_present=False,
        now_fn=lambda: 10.0,
    )
    assert notice == "" and cleared == ""
    assert state["messages"][-1]["status"] == "pastoral_referral"
    assert "توجيه لأب الاعتراف" in chat[-1]["content"]
    assert _RAW_HTML_TAG_RE.search(chat[-1]["content"]) is None

    chat2, state2, kept_query, cooldown_notice = gradio_app.handle_chat_turn(
        "ما هو التعليم عن طبيعة المسيح؟",
        state,
        api_key_present=False,
        now_fn=lambda: 11.2,
    )
    assert "الانتظار" in cooldown_notice
    assert kept_query == "ما هو التعليم عن طبيعة المسيح؟"
    assert len(chat2) == len(chat)

    empty_chat, reset_state, _, _ = gradio_app.reset_chat_session(state2)
    assert empty_chat == [] and reset_state["last_request_ts"] == 10.0

    captured_calls: list[dict[str, Any]] = []
    chunk = _sample_chunk()

    def _fake_runner(**kwargs: Any) -> dict[str, Any]:
        captured_calls.append(kwargs)
        return {
            "role": "assistant",
            "content": "إجابة موثّقة [1].",
            "status": "answered",
            "is_followup": False,
            "followup_type": "none",
            "simplification_level": 0,
            "topic_filter": None,
            "source_filter": None,
            "topic_title": chunk.question_title,
            "root_query": kwargs["query"],
            "user_query": kwargs["query"],
            "citations": [],
            "retrieved_chunks": [chunk],
            "verification": {"passed": True},
            "debug": {"status": "answered"},
        }

    _, state_t1, _, _ = gradio_app.handle_chat_turn(
        "ما هو التعليم الأرثوذكسي عن طبيعة المسيح؟",
        reset_state,
        runner=_fake_runner,
        now_fn=lambda: 20.0,
    )
    assert captured_calls[0]["follow_up"] is None

    # Turn 2: colloquial Egyptian proof follow-up -> anchored in runner query, original in UI!
    chat_t2, _, _, _ = gradio_app.handle_chat_turn(
        "طب إيه الشواهد من الكتاب المقدس اللي بتأكد الكلام ده؟",
        state_t1,
        runner=_fake_runner,
        now_fn=lambda: 25.0,
    )
    assert chunk.question_title in captured_calls[1]["query"]
    assert "الكلام ده" in captured_calls[1]["query"]
    assert chat_t2[-2]["content"] == "طب إيه الشواهد من الكتاب المقدس اللي بتأكد الكلام ده؟"
    assert "[1]" not in chat_t2[-1]["content"]


def test_gradio_initialize_runtime_pins_cpu_even_when_zerogpu_fakes_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Contract + ZeroGPU regression test: device MUST stay 'cpu' and log warmup dense."""
    assert callable(getattr(E5Embedder, "embed_query", None))
    assert callable(getattr(E5Embedder, "embed_passages", None))
    assert callable(getattr(CrossEncoderReranker, "score", None))
    assert callable(getattr(HybridRetriever, "_get_embedder", None))
    assert callable(getattr(HybridRetriever, "_get_or_create_collection", None))

    _create_dummy_index_tree(tmp_path)
    (tmp_path / "data" / "processed" / "corpus.jsonl").write_text(
        json.dumps(
            {
                "chunk_id": "c1",
                "doc_id": "d1",
                "chunk_index": 1,
                "total_chunks": 1,
                "url": "https://st-takla.org/test.html",
                "book": "الخلاص في المفهوم الأرثوذكسي",
                "book_title": "الخلاص في المفهوم الأرثوذكسي",
                "chapter_title": "الفصل الأول",
                "section": "اللاهوت",
                "author": "قداسة البابا شنودة الثالث",
                "source_type": "book",
                "topic": "الفداء والصليب والقيامة",
                "question_title": "الفصل الأول",
                "references": [],
                "word_count": 5,
                "text_display": "نص تجريبي عن الخلاص",
                "text_search": "نص تجريبي عن الخلاص",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    encoded_inputs: list[str] = []

    class _DummySTModel:
        def encode(
            self,
            text: str,
            *,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> list[float]:
            encoded_inputs.append(text)
            return [0.6, 0.8, 0.0, 0.0]

    class _FakeCollection:
        def count(self) -> int:
            return 1

        def query(self, **kwargs: Any) -> dict[str, Any]:
            return {"ids": [["c1"]], "distances": [[0.11]]}

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(E5Embedder, "_load", lambda self: _DummySTModel())
    monkeypatch.setattr(
        HybridRetriever,
        "_get_or_create_collection",
        lambda self: _FakeCollection(),
    )

    try:
        ctx = gradio_app.initialize_runtime(
            base_dir=tmp_path,
            warm_embedder=True,
            force_reload=True,
        )
    finally:
        gradio_app._RUNTIME = None

    assert ctx.startup_error is None
    assert ctx.retriever is not None
    assert ctx.retriever.device == "cpu"
    assert ctx.retriever._get_embedder().device == "cpu"
    assert ctx.retriever._get_reranker().device == "cpu"
    assert ctx.chroma_count == 1
    assert ctx.warmup_dense_score == pytest.approx(0.89)
    assert encoded_inputs == [f"query: {gradio_app.STARTUP_WARMUP_QUERY}"]

    stdout = capsys.readouterr().out
    assert "[STARTUP]" in stdout
    assert "chroma_collection_count=1" in stdout
    assert "device=cpu" in stdout
    assert "warmup_dense=0.8900" in stdout


def test_create_demo_wires_copy_like_zerogpu_and_visibility_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify show_copy_button, chatbot.like(LikeData), hidden ZeroGPU hook, and empty toggle."""
    decorated_calls: list[tuple[int, str]] = []
    fake_spaces = types.ModuleType("spaces")

    def _fake_gpu(duration: int = 60) -> Any:
        def _decorator(fn: Any) -> Any:
            decorated_calls.append((duration, fn.__name__))
            fn.__zerogpu_duration__ = duration
            return fn

        return _decorator

    fake_spaces.GPU = _fake_gpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spaces", fake_spaces)

    try:
        reloaded = importlib.reload(gradio_app)
        assert (15, "_run_gpu_diagnostics") in decorated_calls

        bound_clicks: list[tuple[tuple[Any, ...], dict[str, Any], Any]] = []
        bound_likes: list[tuple[Any, Any, Any]] = []
        created_components: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

        class _FakeLikeData:
            pass

        def _make_fake_component(comp_name: str) -> type:
            if comp_name == "Chatbot":

                class _FakeChatbot:
                    def __init__(
                        self,
                        label: Any = None,
                        show_label: bool = True,
                        visible: bool = True,
                        height: Any = None,
                        type: str = "messages",
                        render_markdown: bool = True,
                        container: bool = True,
                        show_copy_button: bool = False,
                        elem_classes: Any = None,
                    ) -> None:
                        kw = {
                            "label": label,
                            "show_label": show_label,
                            "visible": visible,
                            "height": height,
                            "type": type,
                            "render_markdown": render_markdown,
                            "container": container,
                            "show_copy_button": show_copy_button,
                            "elem_classes": elem_classes,
                        }
                        self._kwargs = kw
                        created_components.append((comp_name, (), kw))

                    def like(self, *, fn: Any, inputs: Any = None, outputs: Any = None) -> None:
                        bound_likes.append((fn, inputs, outputs))

                return _FakeChatbot

            class _FakeComponent:
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self._args = args
                    self._kwargs = dict(kwargs)
                    created_components.append((comp_name, args, dict(kwargs)))

                def __enter__(self) -> _FakeComponent:
                    return self

                def __exit__(self, *args: Any) -> None:
                    pass

                def click(self, *, fn: Any, **kwargs: Any) -> None:
                    bound_clicks.append((self._args, self._kwargs, fn))

                def submit(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def change(self, *args: Any, **kwargs: Any) -> None:
                    pass

                def queue(self, **kwargs: Any) -> None:
                    pass

            return _FakeComponent

        fake_gr = types.ModuleType("gradio")
        fake_gr.LikeData = _FakeLikeData  # type: ignore[attr-defined]
        fake_gr.themes = types.SimpleNamespace(  # type: ignore[attr-defined]
            Base=lambda **kwargs: object(),
            Soft=lambda **kwargs: object(),
        )
        fake_gr.update = lambda **kwargs: dict(kwargs)  # type: ignore[attr-defined]
        for attr in (
            "Blocks",
            "State",
            "HTML",
            "Accordion",
            "Column",
            "Row",
            "Dropdown",
            "Checkbox",
            "Chatbot",
            "Markdown",
            "Textbox",
            "Button",
        ):
            setattr(fake_gr, attr, _make_fake_component(attr))

        monkeypatch.setitem(sys.modules, "gradio", fake_gr)
        reloaded.create_demo(runtime=reloaded.RuntimeContext())

        # Copy button enabled & chatbot starts hidden at height=480.
        chatbot_kw = [kw for name, _, kw in created_components if name == "Chatbot"][0]
        assert chatbot_kw["show_copy_button"] is True
        assert chatbot_kw["visible"] is False
        assert chatbot_kw["height"] == 480

        # Native chatbot.like wired cleanly with real gr.LikeData annotation!
        assert len(bound_likes) == 1
        like_fn, like_inputs, like_outputs = bound_likes[0]
        assert like_fn.__annotations__["data"] is _FakeLikeData
        assert len(like_inputs) == 1
        assert like_outputs is None

        # ZeroGPU hidden button wired directly.
        gpu_bindings = [
            btn_kwargs
            for _, btn_kwargs, fn in bound_clicks
            if fn is reloaded._run_gpu_diagnostics
        ]
        assert len(gpu_bindings) == 1
        assert gpu_bindings[0].get("visible") is False

        # Empty-state -> active-chat -> reset visibility switching works cleanly.
        send_fn = [fn for args, _, fn in bound_clicks if args and args[0] == "إرسال"][0]
        reset_fn = [
            fn for args, _, fn in bound_clicks if args and args[0] == "محادثة جديدة"
        ][0]

        chatbot_upd, welcome_upd, new_state, cleared_box, notice = send_fn(
            "أنا وقعت في خطية كبيرة ومكسوف أعترف لأبونا، أعمل إيه؟",
            reloaded.new_session_state(),
        )
        assert chatbot_upd["visible"] is True
        assert welcome_upd["visible"] is False
        assert cleared_box == "" and notice == ""

        chatbot_rst, welcome_rst, reset_state, _, _ = reset_fn(new_state)
        assert chatbot_rst["visible"] is False
        assert welcome_rst["visible"] is True
        assert reset_state["messages"] == []
    finally:
        monkeypatch.delitem(sys.modules, "spaces", raising=False)
        monkeypatch.delitem(sys.modules, "gradio", raising=False)
        importlib.reload(gradio_app)


# ---------------------------------------------------------------------------
# scripts/export_hf_space.py
# ---------------------------------------------------------------------------


def test_export_hf_space_generates_clean_space_folder(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = tmp_path / "hf_space"
    stats = export_hf_space(
        source_app=repo_root / "gradio_app.py",
        src_dir=repo_root / "src",
        output_dir=out_dir,
        gradio_version=DEFAULT_GRADIO_SDK_VERSION,
    )
    assert stats["gradio_version"] == DEFAULT_GRADIO_SDK_VERSION
    assert (out_dir / "app.py").is_file()
    assert (out_dir / "requirements.txt").is_file()
    assert (out_dir / "README.md").is_file()

    exported_src = sorted(p.name for p in (out_dir / "src").iterdir())
    assert exported_src == sorted(RUNTIME_SRC_FILES)
    assert not any("__pycache__" in str(p) for p in out_dir.rglob("*"))
    assert not (out_dir / "src" / "ingest.py").exists()

    req_text = (out_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in req_text
    assert f"gradio=={DEFAULT_GRADIO_SDK_VERSION}" in req_text
    assert "chromadb==1.5.9" in req_text
    assert "sentence-transformers==6.3.0" in req_text
    assert "spaces" not in req_text.splitlines()

    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    assert "sdk: gradio\n" in readme_text
    assert f"sdk_version: {DEFAULT_GRADIO_SDK_VERSION}\n" in readme_text
    assert "app_file: app.py\n" in readme_text
    assert "pinned: false\n" in readme_text
