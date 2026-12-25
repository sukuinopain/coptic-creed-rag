"""Minimalist modern Arabic RTL Gradio UI («الباحث العقيدي») for Coptic Creed RAG v2.0.

ChatGPT / Claude / Gemini-inspired clean layout for everyday church members on
Hugging Face Spaces (ZeroGPU / CPU Basic):
- Reuses ``src/`` directly (``HybridRetriever``, ``GroundedGenerator``, ``src/verifier.py``,
  ``src/ui_helpers.py``, and ``src/bundle_loader.py``).
- Explicitly pins ``HybridRetriever(..., device="cpu")`` so Hugging Face ZeroGPU's
  ``torch.cuda.is_available()`` startup monkey-patch can never route E5 or CrossEncoder
  onto an unallocated CUDA stub (preventing all-zero embeddings / ``Dense: 0.0000``).
- Renders 100% pure, HTML-free Arabic Markdown replies (stripping inline ``[1]`` markers
  while preserving Bible verse citations and clean bottom ``المصادر`` links) so Gradio's
  native Copy button produces ready-to-share WhatsApp text.
- Wires Gradio's native 👍 / 👎 ``chatbot.like`` feedback to local thread-safe JSONL and
  asynchronous per-event uploads to a private Hugging Face Dataset when configured.
- Anchors colloquial Egyptian anaphoric follow-ups (e.g. «طب إيه الشواهد اللي بتأكد الكلام ده؟»)
  to the active topic when a prior answered ``FollowUpContext`` exists.
- Registers a silent, ChromaDB-free ``@spaces.GPU`` diagnostic handler wired to a hidden
  ``visible=False`` control so ZeroGPU startup validation passes invisibly.
- Keeps Gradio imports lazy inside ``create_demo()`` so helpers remain 100% offline-testable.
"""

from __future__ import annotations

import inspect
import io
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src import ui_helpers
from src.bundle_loader import BundleError, BundleStatus, ensure_bundle_ready
from src.generator import (
    DEFAULT_LLM_MODEL,
    PASTORAL_REFERRAL_MESSAGE,
    FollowUpContext,
    is_clarification_followup,
    is_pastoral_query,
)
from src.preprocess import normalize_arabic_search
from src.retriever import (
    DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
    HybridRetriever,
)

# Optional Hugging Face ZeroGPU support (pre-installed by HF ZeroGPU runtime;
# never added to requirements.txt). Imported at module level before torch loads.
try:
    import spaces

    _zerogpu = spaces.GPU(duration=15)
except ImportError:

    def _zerogpu(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn


LOGGER = logging.getLogger(__name__)

COOLDOWN_SECONDS: float = 4.0
DEFAULT_GRADIO_SDK_VERSION: str = "5.50.0"
STARTUP_WARMUP_QUERY: str = "الخلاص في المفهوم الأرثوذكسي"
DEFAULT_FEEDBACK_LOG_PATH: Path = Path("feedback_logs/feedback.jsonl")
FEEDBACK_DATASET_ENV: str = "HF_FEEDBACK_DATASET"
FEEDBACK_TOKEN_ENV: str = "HF_TOKEN"
FEEDBACK_TOAST_MESSAGE: str = "شكراً لتقييمك!"

_FEEDBACK_LOCK = threading.Lock()

# Matches inline numeric citation brackets like [1], [2], [1][2], [1, 2], [1، 2],
# while preserving Markdown links like [text](https://...) via negative lookahead.
_INLINE_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,،]\s*\d+)*)\](?!\()")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.،؛:؟!,;])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Colloquial Egyptian / Arabic anaphoric follow-up detection (normalized Arabic).
MAX_COLLOQUIAL_ANCHOR_WORDS: int = 16
MAX_EVIDENCE_ONLY_ANCHOR_WORDS: int = 12

_ANAPHORIC_PHRASES: tuple[str, ...] = (
    "الكلام ده",
    "الكلام دا",
    "الموضوع ده",
    "الموضوع دا",
    "النقطه دي",
    "القصه دي",
    "الفكره دي",
    "الراي ده",
    "التعليم ده",
    "هذا الكلام",
    "هذا الموضوع",
    "علي ده",
    "علي دي",
    "علي دا",
    "في ده",
    "في دي",
    "عن ده",
    "عن دي",
)

_ANAPHORIC_TOKENS: frozenset[str] = frozenset(
    {
        "ده",
        "دا",
        "دي",
        "دول",
        "كده",
        "كذا",
        "ذلك",
        "تلك",
        "فيه",
        "فيها",
        "عنه",
        "عنها",
        "منها",
    }
)

_EVIDENCE_FOLLOWUP_TOKENS: frozenset[str] = frozenset(
    {
        "الشواهد",
        "شواهد",
        "الدليل",
        "دليل",
        "الادله",
        "ادله",
        "ايات",
        "الايات",
        "اكتر",
        "اكثر",
        "بتاكد",
        "توكد",
        "بتثبت",
        "تثبت",
    }
)

_CONVERSATIONAL_BRIDGE_TOKENS: frozenset[str] = frozenset(
    {
        "طب",
        "طيب",
        "ممكن",
        "اديني",
        "هات",
        "عايز",
        "عايزه",
        "اعطني",
        "اذكر",
        "ايه",
        "وايه",
        "وما",
        "وهل",
    }
)

# Four everyday Arabic doctrinal questions for the empty-state starter chips.
EXAMPLE_QUESTIONS: tuple[tuple[str, str], ...] = (
    (
        "هل الخلاص يتم في لحظة واحدة بالإيمان فقط؟",
        (
            "هل الخلاص يتم في لحظة واحدة بالإيمان فقط أم يحتاج إلى الجهاد والأعمال "
            "في المفهوم الأرثوذكسي؟"
        ),
    ),
    (
        "ليه بنبوس صور القديسين والأيقونات في الكنيسة؟",
        "ليه بنبوس صور القديسين والايقونات في الكنيسه، مش دي عباده اصنام؟",
    ),
    (
        "ما هو التعليم الأرثوذكسي عن طبيعة السيد المسيح؟",
        "ما هو التعليم الأرثوذكسي عن طبيعة السيد المسيح الواحدة من طبيعتين؟",
    ),
    (
        "لماذا نعترف أمام الأب الكاهن في سر الاعتراف؟",
        "لماذا نعترف أمام الأب الكاهن في سر التوبة والاعتراف ولا نكتفي بالاعتراف لله وحده؟",
    ),
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Cairo:wght@400;600;700&display=swap');

:root {
  --cc-bg: #ffffff;
  --cc-ink: #1f1f1f;
  --cc-muted: #666666;
  --cc-border: #e5e5e5;
  --cc-hairline: #efefef;
  --cc-user-bg: #f0f0f0;
  --cc-user-ink: #1f1f1f;
  --cc-composer-bg: #f7f7f8;
  --cc-chip-bg: #fafafa;
  --cc-chip-hover: #f0f0f0;
  --cc-callout-bg: #f7f7f8;
  --cc-accent: #8c6d46;
  --cc-accent-hover: #735735;
  --cc-accent-ink: #ffffff;
  --cc-scroll-thumb: #d4d4d4;
}

body.dark,
.dark,
.dark .gradio-container {
  --cc-bg: #212121;
  --cc-ink: #ececec;
  --cc-muted: #a3a3a3;
  --cc-border: #383838;
  --cc-hairline: #2e2e2e;
  --cc-user-bg: #2f2f2f;
  --cc-user-ink: #ececec;
  --cc-composer-bg: #2f2f2f;
  --cc-chip-bg: #2a2a2a;
  --cc-chip-hover: #353535;
  --cc-callout-bg: #2a2a2a;
  --cc-accent: #c8aa76;
  --cc-accent-hover: #d8be8f;
  --cc-accent-ink: #171717;
  --cc-scroll-thumb: #454545;
}

/* Global canvas, typography & subtle thin scrollbars (iframe-safe normal flow) */
html, body, gradio-app, .gradio-container {
  background-color: var(--cc-bg) !important;
  color: var(--cc-ink) !important;
  font-family:
    'IBM Plex Sans Arabic', 'Cairo', -apple-system, BlinkMacSystemFont, sans-serif !important;
  direction: rtl;
  text-align: right;
  scrollbar-width: thin;
  scrollbar-color: var(--cc-scroll-thumb) transparent;
}

* {
  scrollbar-width: thin;
  scrollbar-color: var(--cc-scroll-thumb) transparent;
}

*::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}

*::-webkit-scrollbar-track {
  background: transparent;
}

*::-webkit-scrollbar-thumb {
  background-color: var(--cc-scroll-thumb);
  border-radius: 999px;
}

/* Cleanly centered normal-flow container (iframe-safe for HF Spaces) */
.gradio-container {
  max-width: 820px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 12px 16px 24px 16px !important;
  box-shadow: none !important;
}

.gradio-container > .main,
.gradio-container > .main > .wrap,
.gradio-container > .main > .wrap > .contain {
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 0 !important;
  background: transparent !important;
}

/* Strip Gradio's default box-in-box borders and frames */
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel,
.gradio-container .padded {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

/* Minimalist single-line top bar */
.top-bar {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  justify-content: space-between !important;
  padding: 10px 2px 12px 2px !important;
  margin-bottom: 12px !important;
  border-bottom: 1px solid var(--cc-hairline) !important;
  background: transparent !important;
  gap: 12px !important;
}

.top-title-wrap {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}

.app-title {
  font-size: 1.12rem !important;
  font-weight: 600 !important;
  color: var(--cc-ink) !important;
  margin: 0 !important;
  padding: 0 !important;
  white-space: nowrap !important;
}

.new-chat-btn,
button.new-chat-btn,
.new-chat-btn button {
  background: transparent !important;
  color: var(--cc-muted) !important;
  border: 1px solid var(--cc-border) !important;
  border-radius: 999px !important;
  padding: 6px 16px !important;
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  white-space: nowrap !important;
  width: auto !important;
  min-width: fit-content !important;
  flex: 0 0 auto !important;
  box-shadow: none !important;
  transition: background-color 0.15s ease, color 0.15s ease;
}

button.new-chat-btn:hover,
.new-chat-btn button:hover {
  background-color: var(--cc-chip-hover) !important;
  color: var(--cc-ink) !important;
}

/* Startup alert (only rendered if index or key is missing) */
.startup-notice {
  background-color: var(--cc-callout-bg) !important;
  color: var(--cc-ink) !important;
  border-right: 2px solid var(--cc-accent) !important;
  border-radius: 10px;
  padding: 10px 14px;
  margin: 0 0 14px 0;
  font-size: 0.92rem !important;
  line-height: 1.7 !important;
}

/* Compact centered empty-state welcome + 2x2 starter pills (fits above the fold) */
.welcome-panel {
  padding: 28px 4px 20px 4px !important;
  margin: 0 auto 14px auto !important;
  width: 100% !important;
  background: transparent !important;
}

.welcome-heading {
  text-align: center !important;
  direction: rtl;
  max-width: 620px;
  margin: 0 auto 18px auto;
}

.welcome-heading h1 {
  font-size: 1.55rem !important;
  font-weight: 600 !important;
  color: var(--cc-ink) !important;
  margin: 0 0 8px 0 !important;
  line-height: 1.45 !important;
}

.welcome-heading p {
  font-size: 0.95rem !important;
  color: var(--cc-muted) !important;
  margin: 0 !important;
  line-height: 1.7 !important;
}

.starter-row {
  gap: 10px !important;
  margin-bottom: 10px !important;
  width: 100% !important;
  max-width: 720px !important;
  margin-left: auto !important;
  margin-right: auto !important;
}

button.starter-chip,
.starter-chip button {
  background-color: var(--cc-chip-bg) !important;
  color: var(--cc-ink) !important;
  border: 1px solid var(--cc-border) !important;
  border-radius: 16px !important;
  padding: 10px 16px !important;
  height: auto !important;
  white-space: normal !important;
  text-align: right !important;
  font-size: 0.92rem !important;
  font-weight: 400 !important;
  line-height: 1.55 !important;
  box-shadow: none !important;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}

button.starter-chip:hover,
.starter-chip button:hover {
  background-color: var(--cc-chip-hover) !important;
  border-color: var(--cc-accent) !important;
  color: var(--cc-ink) !important;
}

/* Frameless ChatGPT / Claude message stream */
.chat-stream,
.chat-stream .wrapper,
.chat-stream .bubble-wrap,
.chat-stream .message-wrap {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  direction: rtl !important;
  text-align: right !important;
}

.chat-stream {
  margin-bottom: 10px !important;
}

.chat-stream .message-row {
  margin-bottom: 18px !important;
  gap: 0 !important;
}

/* User bubble: soft neutral pill aligned cleanly to the right (RTL start) */
.chat-stream .message-row.user-row {
  justify-content: flex-start !important;
}

.chat-stream .message.user,
.chat-stream [data-testid="user"] {
  background-color: var(--cc-user-bg) !important;
  color: var(--cc-user-ink) !important;
  border: none !important;
  box-shadow: none !important;
  border-radius: 18px !important;
  padding: 10px 16px !important;
  max-width: 78% !important;
  width: fit-content !important;
}

.chat-stream .message.user p,
.chat-stream .message.user span,
.chat-stream [data-testid="user"] p {
  color: var(--cc-user-ink) !important;
  font-size: 16px !important;
  line-height: 1.75 !important;
  margin: 0 !important;
}

/* Assistant reply: pure Markdown rendered directly on clean page background */
.chat-stream .message-row.bot-row {
  justify-content: flex-start !important;
}

.chat-stream .message.bot,
.chat-stream [data-testid="bot"] {
  background: transparent !important;
  color: var(--cc-ink) !important;
  border: none !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  padding: 2px 4px !important;
  max-width: 100% !important;
  width: 100% !important;
}

.chat-stream .message.bot p,
.chat-stream .message.bot li,
.chat-stream .message.bot span,
.chat-stream .message.bot strong,
.chat-stream .message.bot div,
.chat-stream .message.bot h1,
.chat-stream .message.bot h2,
.chat-stream .message.bot h3,
.chat-stream [data-testid="bot"] p,
.chat-stream [data-testid="bot"] li {
  color: var(--cc-ink) !important;
  font-size: 16px !important;
  line-height: 1.85 !important;
}

.chat-stream .message.bot p {
  margin: 0 0 12px 0 !important;
}

.chat-stream .message.bot p:last-child {
  margin-bottom: 0 !important;
}

.chat-stream .message.bot ul,
.chat-stream .message.bot ol {
  margin: 6px 0 10px 0 !important;
  padding-right: 20px !important;
  padding-left: 0 !important;
}

.chat-stream .message.bot li {
  margin-bottom: 6px !important;
}

/* Styled pure-Markdown blockquote callouts (pastoral / abstention / notes) */
.chat-stream .message.bot blockquote,
.chat-stream [data-testid="bot"] blockquote {
  background-color: var(--cc-callout-bg) !important;
  color: var(--cc-ink) !important;
  border: none !important;
  border-right: 2px solid var(--cc-accent) !important;
  border-left: none !important;
  border-radius: 10px !important;
  padding: 12px 16px !important;
  margin: 6px 0 10px 0 !important;
}

.chat-stream .message.bot blockquote p,
.chat-stream [data-testid="bot"] blockquote p {
  color: var(--cc-ink) !important;
  margin: 0 0 6px 0 !important;
}

.chat-stream .message.bot blockquote p:last-child,
.chat-stream [data-testid="bot"] blockquote p:last-child {
  margin-bottom: 0 !important;
}

/* Subtle pure-Markdown divider before bottom sources list */
.chat-stream .message.bot hr,
.chat-stream [data-testid="bot"] hr {
  border: none !important;
  border-top: 1px solid var(--cc-hairline) !important;
  margin: 14px 0 10px 0 !important;
}

/* Clean accent styling for Markdown source links */
.chat-stream .message.bot a,
.chat-stream [data-testid="bot"] a {
  color: var(--cc-accent) !important;
  text-decoration: none !important;
  font-size: 0.92rem !important;
  font-weight: 500 !important;
}

.chat-stream .message.bot a:hover,
.chat-stream [data-testid="bot"] a:hover {
  color: var(--cc-accent-hover) !important;
  text-decoration: underline !important;
}

/* Subtle styling for native Gradio copy / like / dislike action icons */
.chat-stream .message-buttons-bot,
.chat-stream .action-button,
.chat-stream .icon-button {
  color: var(--cc-muted) !important;
}

/* Inline cooldown notice */
.cooldown-notice p {
  margin: 4px 0 6px 0 !important;
  font-size: 0.86rem !important;
  color: var(--cc-muted) !important;
  text-align: center !important;
}

/* Sleek ChatGPT / Gemini rounded bottom pill composer (normal flow, iframe-safe) */
.composer-dock {
  background-color: var(--cc-bg) !important;
  padding: 8px 0 6px 0 !important;
  width: 100% !important;
}

.composer-pill {
  display: flex !important;
  flex-direction: row !important;
  flex-wrap: nowrap !important;
  align-items: center !important;
  gap: 8px !important;
  background-color: var(--cc-composer-bg) !important;
  border: 1px solid var(--cc-border) !important;
  border-radius: 26px !important;
  padding: 6px 14px 6px 8px !important;
  transition: border-color 0.15s ease;
}

.composer-pill:focus-within {
  border-color: var(--cc-accent) !important;
}

.composer-input,
.composer-input .wrap,
.composer-input label {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
  flex: 1 1 auto !important;
}

.composer-input textarea {
  background: transparent !important;
  color: var(--cc-ink) !important;
  border: none !important;
  box-shadow: none !important;
  outline: none !important;
  direction: rtl !important;
  text-align: right !important;
  font-size: 15.5px !important;
  line-height: 1.6 !important;
  padding: 8px 4px !important;
  resize: none !important;
}

.composer-input textarea::placeholder {
  color: var(--cc-muted) !important;
  opacity: 0.85 !important;
}

.send-btn,
button.send-btn,
.send-btn button {
  background-color: var(--cc-accent) !important;
  color: var(--cc-accent-ink) !important;
  border: none !important;
  border-radius: 999px !important;
  padding: 8px 20px !important;
  font-size: 0.9rem !important;
  font-weight: 600 !important;
  white-space: nowrap !important;
  width: auto !important;
  min-width: fit-content !important;
  height: 38px !important;
  box-shadow: none !important;
  flex: 0 0 auto !important;
  transition: background-color 0.15s ease;
}

button.send-btn:hover,
.send-btn button:hover {
  background-color: var(--cc-accent-hover) !important;
  color: var(--cc-accent-ink) !important;
}

.composer-disclaimer {
  text-align: center !important;
  font-size: 0.78rem !important;
  color: var(--cc-muted) !important;
  margin: 8px 0 0 0 !important;
  line-height: 1.5 !important;
}

/* Keep LTR safe for code/URLs */
code, pre {
  direction: ltr;
  unicode-bidi: isolate;
}

@media (max-width: 640px) {
  .gradio-container {
    padding: 8px 10px 18px 10px !important;
  }
  .welcome-panel {
    padding: 18px 2px 14px 2px !important;
  }
  .welcome-heading h1 {
    font-size: 1.32rem !important;
  }
  .chat-stream .message.user,
  .chat-stream [data-testid="user"] {
    max-width: 88% !important;
  }
}
"""


@dataclass
class RuntimeContext:
    """Global warm state initialized once when the Gradio process starts."""

    retriever: HybridRetriever | None = None
    summary: ui_helpers.CorpusSummary = ui_helpers.CorpusSummary(
        doc_count=0,
        chunk_count=0,
        topic_doc_counts={},
        book_doc_counts={},
        book_doc_count=0,
        faq_doc_count=0,
    )
    bundle_status: BundleStatus | None = None
    chroma_count: int = 0
    warmup_dense_score: float | None = None
    startup_error: str | None = None
    default_model: str = DEFAULT_LLM_MODEL


_RUNTIME: RuntimeContext | None = None


def new_session_state(last_request_ts: float | None = None) -> dict[str, Any]:
    """Create a fresh per-user Gradio ``gr.State`` payload."""
    return {
        "messages": [],
        "last_request_ts": last_request_ts,
    }


def check_session_cooldown(
    last_request_ts: float | None,
    now_ts: float,
    *,
    cooldown_seconds: float = COOLDOWN_SECONDS,
) -> tuple[bool, float]:
    """Return ``(allowed, remaining_seconds)`` for lightweight per-session quota protection."""
    if last_request_ts is None or cooldown_seconds <= 0.0:
        return True, 0.0
    elapsed = now_ts - last_request_ts
    if elapsed >= cooldown_seconds:
        return True, 0.0
    return False, max(0.0, cooldown_seconds - elapsed)


def classify_user_facing_error(exc_or_msg: Exception | str) -> str:
    """Convert raw LLM/runtime exceptions into warm Arabic messages without leaking internals."""
    raw = str(exc_or_msg or "")
    lower = raw.lower()

    if "gemini_api_key" in lower and ("missing" in lower or "not set" in lower or "empty" in lower):
        return (
            "الخدمة قيد الإعداد حاليًا ولم يتم تفعيل مفتاح التشغيل بعد. "
            "يُرجى المحاولة لاحقًا."
        )

    if any(
        token in lower
        for token in ("429", "resource_exhausted", "rate limit", "rate-limit", "quota")
    ):
        return (
            "يوجد ضغط مؤقت على الخدمة حاليًا. "
            "يُرجى الانتظار دقيقة واحدة ثم إعادة إرسال سؤالك."
        )

    if any(
        token in lower
        for token in ("503", "unavailable", "overloaded", "deadline_exceeded", "timed out")
    ):
        return "الخدمة مشغولة مؤقتًا حاليًا. يُرجى المحاولة مجددًا بعد لحظات قليلة."

    return "حدث عطل مؤقت أثناء إعداد الإجابة. يُرجى المحاولة مرة أخرى بعد قليل."


def _safe_http_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = url.strip()
    if cleaned.startswith(("https://", "http://")):
        return cleaned.replace(" ", "%20").replace(")", "%29")
    return None


def _sanitize_markdown_label(label: str) -> str:
    """Keep Markdown link labels pure text with zero raw HTML or bracket breakage."""
    cleaned = re.sub(r"<[^>]+>", "", label or "")
    cleaned = cleaned.replace("[", "(").replace("]", ")")
    return " ".join(cleaned.split())


def strip_inline_citations(text: str) -> str:
    """Remove inline ``[1]`` / ``[1][2]`` / ``[1, 2]`` markers cleanly for display only.

    Preserves paragraph breaks, bullet formatting, Markdown links ``[label](url)``,
    and parenthetical Bible verse references such as ``(مت 18: 18)``.
    """
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _INLINE_CITATION_RE.sub("", raw_line)
        line = _MULTI_SPACE_RE.sub(" ", line)
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
        cleaned_lines.append(line.rstrip())
    return "\n".join(cleaned_lines).strip()


def _split_long_paragraph_into_readable_blocks(
    paragraph: str,
    *,
    min_split_chars: int = 320,
    sentences_per_block: int = 2,
) -> str:
    """Break a dense single-paragraph Arabic reply into calm 2-sentence paragraphs.

    Never splits inside parentheses (such as Bible verse citations ``(مت 16: 19)``).
    """
    text = paragraph.strip()
    if len(text) < min_split_chars:
        return text

    sentences: list[str] = []
    start = 0
    paren_depth = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in "([{«":
            paren_depth += 1
        elif ch in ")]}»":
            paren_depth = max(0, paren_depth - 1)
        elif paren_depth == 0 and ch in ".؟!":
            end = i + 1
            while end < n and text[end] in "»\"')]}":
                end += 1
            if end >= n or text[end].isspace():
                segment = text[start:end].strip()
                if segment:
                    sentences.append(segment)
                start = end
                i = end
                continue
        i += 1

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)

    if len(sentences) <= sentences_per_block:
        return text

    grouped: list[str] = []
    for idx in range(0, len(sentences), sentences_per_block):
        chunk = " ".join(sentences[idx : idx + sentences_per_block]).strip()
        if chunk:
            grouped.append(chunk)

    if len(grouped) >= 2 and len(grouped[-1]) < 90:
        grouped[-2] = f"{grouped[-2]} {grouped[-1]}"
        grouped.pop()

    return "\n\n".join(grouped)


def format_readable_prose(text: str) -> str:
    """Clean display prose: strip inline ``[1]`` markers and break up walls of text."""
    cleaned = strip_inline_citations(text)
    if not cleaned:
        return ""

    has_structure = (
        "\n\n" in cleaned
        or any(
            line.lstrip().startswith(("- ", "* ", "• ", "1.", "2.", "#"))
            for line in cleaned.splitlines()
        )
    )
    if not has_structure:
        cleaned = _split_long_paragraph_into_readable_blocks(cleaned)

    return cleaned


def _format_markdown_blockquote(text: str, *, title: str | None = None) -> str:
    """Render clean HTML-free Markdown blockquote for pastoral/abstention callouts."""
    lines: list[str] = []
    if title:
        lines.append(f"> **{title}**")
        lines.append(">")
    for raw_line in (text or "").strip().splitlines():
        stripped = raw_line.strip()
        lines.append(f"> {stripped}" if stripped else ">")
    return "\n".join(lines)


def _render_sources_markdown(citations: list[Mapping[str, Any]]) -> str:
    """Render a clean, HTML-free Markdown ``المصادر`` list ready for WhatsApp copy/paste."""
    if not citations:
        return ""
    lines = ["---", "", "**المصادر:**"]
    for cite in citations:
        header = _sanitize_markdown_label(ui_helpers.format_citation_header(cite))
        safe_url = _safe_http_url(str(cite.get("url") or ""))
        if safe_url:
            lines.append(f"- [{header}]({safe_url})")
        else:
            lines.append(f"- {header}")
    return "\n".join(lines)


def format_assistant_reply_markdown(msg: Mapping[str, Any]) -> str:
    """Format one assistant turn as 100% pure, HTML-free Arabic Markdown."""
    status = str(msg.get("status") or "answered")
    content = str(msg.get("content") or "").strip()
    verification = msg.get("verification")
    citations = list(msg.get("citations") or [])

    blocks: list[str] = []

    if status == "pastoral_referral":
        blocks.append(_format_markdown_blockquote(content, title="توجيه لأب الاعتراف"))
    elif status in ("abstained", "notice"):
        blocks.append(_format_markdown_blockquote(content))
    else:
        blocks.append(format_readable_prose(content))

    if isinstance(verification, Mapping) and not verification.get("passed", True):
        blocks.append(
            "> ملاحظة: تمت مراجعة الشواهد المذكورة آليًا وحُذفت إشارة غير مطابقة "
            "حرفيًا للنص المرجعي حرصًا على الدقة."
        )

    if citations:
        blocks.append(_render_sources_markdown(citations))

    return "\n\n".join(b for b in blocks if b)


# Backwards-compatible alias kept for callers/tests importing the older name.
format_assistant_reply_html = format_assistant_reply_markdown


def render_chatbot_history(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert internal rich session messages to Gradio ``messages`` format."""
    rendered: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role") or "assistant")
        if role == "user":
            rendered.append({"role": "user", "content": str(msg.get("content") or "")})
        else:
            rendered.append(
                {
                    "role": "assistant",
                    "content": format_assistant_reply_markdown(msg),
                }
            )
    return rendered


# ---------------------------------------------------------------------------
# Colloquial Egyptian anaphoric follow-up anchoring
# ---------------------------------------------------------------------------


def anchor_colloquial_followup_query(
    query: str,
    follow_up: FollowUpContext | None,
) -> str:
    """Augment short anaphoric Arabic/Egyptian follow-ups with the active topic.

    Example: after answering a question on Theotokos, a user asks
    ``"طب إيه الشواهد من الكتاب المقدس اللي بتأكد الكلام ده؟"`` -> anchored with
    the previous turn's topic so retrieval stays focused instead of going OOS.
    Leaves pure clarification follow-ups (``"وضحلي أكتر"``, ``"simplify"``) and
    standalone/OOS queries completely untouched.
    """
    cleaned = (query or "").strip()
    if not cleaned or follow_up is None or follow_up.previous_status != "answered":
        return cleaned

    # Keep zero-retrieval clarification follow-ups routed directly to GroundedGenerator.
    if is_clarification_followup(cleaned):
        return cleaned

    norm = normalize_arabic_search(cleaned)
    tokens = norm.split()
    if not tokens or len(tokens) > MAX_COLLOQUIAL_ANCHOR_WORDS:
        return cleaned

    token_set = set(tokens)
    has_anaphoric_phrase = any(phrase in norm for phrase in _ANAPHORIC_PHRASES)
    has_anaphoric_token = bool(token_set & _ANAPHORIC_TOKENS)
    has_evidence_cue = bool(token_set & _EVIDENCE_FOLLOWUP_TOKENS)
    has_bridge_cue = bool(token_set & _CONVERSATIONAL_BRIDGE_TOKENS)

    should_anchor = (
        has_anaphoric_phrase
        or has_anaphoric_token
        or (
            has_evidence_cue
            and has_bridge_cue
            and len(tokens) <= MAX_EVIDENCE_ONLY_ANCHOR_WORDS
        )
    )
    if not should_anchor:
        return cleaned

    anchor = (
        (follow_up.previous_question_title or "").strip()
        or (follow_up.previous_query or "").strip()
    )
    if not anchor:
        return cleaned

    # Avoid double-anchoring if the topic is already present in the follow-up query.
    if normalize_arabic_search(anchor) in norm:
        return cleaned

    return f"{anchor} — {cleaned}"


# ---------------------------------------------------------------------------
# Native Gradio 👍 / 👎 feedback -> Local JSONL + Async Private HF Dataset
# ---------------------------------------------------------------------------


def _stringify_chat_content(raw_content: Any) -> str:
    """Extract clean plain text from Gradio message content (string or block list)."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(raw_content).strip()


def _extract_feedback_pair(
    history: list[Any] | None,
    raw_index: Any,
) -> tuple[str, str, int]:
    """Return ``(user_question, assistant_answer, message_index)`` from Chatbot history."""
    if not history:
        return "", "", -1

    if isinstance(raw_index, (list, tuple)):
        idx = int(raw_index[0]) if raw_index else -1
    else:
        try:
            idx = int(raw_index)
        except (TypeError, ValueError):
            idx = -1

    if idx < 0 or idx >= len(history):
        return "", "", idx

    entry = history[idx]

    # Standard Gradio 5 `type="messages"` list of dicts.
    if isinstance(entry, Mapping):
        answer_text = _stringify_chat_content(entry.get("content"))
        question_text = ""
        for prev_i in range(idx - 1, -1, -1):
            prev = history[prev_i]
            if isinstance(prev, Mapping) and str(prev.get("role") or "") == "user":
                question_text = _stringify_chat_content(prev.get("content"))
                break
        return question_text, answer_text, idx

    # Fallback for legacy tuple/list `[user, bot]` pairs.
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return _stringify_chat_content(entry[0]), _stringify_chat_content(entry[1]), idx

    return "", _stringify_chat_content(entry), idx


def _append_feedback_local(
    record: Mapping[str, Any],
    *,
    log_path: Path = DEFAULT_FEEDBACK_LOG_PATH,
) -> bool:
    """Thread-safely append one feedback JSONL event locally without raising."""
    try:
        path = Path(log_path)
        line = json.dumps(dict(record), ensure_ascii=False) + "\n"
        with _FEEDBACK_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
        return True
    except OSError as exc:
        print(f"[FEEDBACK WARN] Local feedback write failed: {exc}", flush=True)
        return False


def _upload_feedback_hf_dataset(
    record: Mapping[str, Any],
    *,
    dataset_id: str,
    hf_token: str,
    path_in_repo: str,
) -> bool:
    """Upload one unique feedback JSON event to a private HF Dataset repo safely."""
    try:
        from huggingface_hub import HfApi

        payload_bytes = (
            json.dumps(dict(record), ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")
        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=io.BytesIO(payload_bytes),
            path_in_repo=path_in_repo,
            repo_id=dataset_id,
            repo_type="dataset",
            commit_message=f"feedback({record.get('vote', 'unknown')}): {path_in_repo}",
        )
        return True
    except Exception as exc:  # noqa: BLE001
        print(
            f"[FEEDBACK WARN] Failed to upload feedback to HF Dataset '{dataset_id}': "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return False


def _show_feedback_toast(message: str = FEEDBACK_TOAST_MESSAGE) -> None:
    """Show a non-blocking Gradio info toast when Gradio is available."""
    try:
        import gradio as gr

        info_fn = getattr(gr, "Info", None)
        if callable(info_fn):
            info_fn(message)
    except Exception:  # noqa: BLE001
        pass


def handle_feedback(
    history: list[Any] | None,
    data: Any,
    *,
    log_path: Path | None = None,
    async_upload: bool = True,
) -> dict[str, Any]:
    """Handle Gradio ``chatbot.like`` 👍/👎 event cleanly with local + async HF Dataset logging."""
    now_dt = datetime.now(timezone.utc)
    liked = bool(getattr(data, "liked", True))
    vote = "up" if liked else "down"
    raw_index = getattr(data, "index", -1)

    question, answer, msg_idx = _extract_feedback_pair(history, raw_index)
    if not answer:
        answer = _stringify_chat_content(getattr(data, "value", ""))

    record: dict[str, Any] = {
        "timestamp_utc": now_dt.isoformat(),
        "vote": vote,
        "question": question,
        "answer": answer,
        "message_index": msg_idx,
    }

    target_log = (
        Path(log_path)
        if log_path is not None
        else Path(__file__).resolve().parent / DEFAULT_FEEDBACK_LOG_PATH
    )
    _append_feedback_local(record, log_path=target_log)

    dataset_id = os.getenv(FEEDBACK_DATASET_ENV, "").strip()
    hf_token = os.getenv(FEEDBACK_TOKEN_ENV, "").strip()
    if dataset_id and hf_token:
        date_str = now_dt.strftime("%Y-%m-%d")
        ts_slug = now_dt.strftime("%Y%m%dT%H%M%S%fZ")
        short_id = uuid.uuid4().hex[:8]
        path_in_repo = f"events/{date_str}/{ts_slug}_{short_id}.json"

        if async_upload:
            worker = threading.Thread(
                target=_upload_feedback_hf_dataset,
                args=(record,),
                kwargs={
                    "dataset_id": dataset_id,
                    "hf_token": hf_token,
                    "path_in_repo": path_in_repo,
                },
                daemon=True,
                name="hf-feedback-upload",
            )
            worker.start()
        else:
            _upload_feedback_hf_dataset(
                record,
                dataset_id=dataset_id,
                hf_token=hf_token,
                path_in_repo=path_in_repo,
            )
    elif dataset_id and not hf_token:
        print(
            "[FEEDBACK WARN] HF_FEEDBACK_DATASET is configured but HF_TOKEN is missing; "
            "saved feedback locally only.",
            flush=True,
        )

    _show_feedback_toast(FEEDBACK_TOAST_MESSAGE)
    return record


# ---------------------------------------------------------------------------
# Chat turn handling & runtime bootstrap
# ---------------------------------------------------------------------------


def _build_pastoral_payload(query: str, *, model_name: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": PASTORAL_REFERRAL_MESSAGE,
        "status": "pastoral_referral",
        "is_followup": False,
        "followup_type": "none",
        "simplification_level": 0,
        "topic_filter": None,
        "source_filter": None,
        "topic_title": "",
        "root_query": query,
        "user_query": query,
        "citations": [],
        "retrieved_chunks": [],
        "verification": None,
        "debug": {"status": "pastoral_referral", "model": model_name},
    }


def _build_notice_payload(query: str, notice_text: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": notice_text,
        "status": "notice",
        "is_followup": False,
        "followup_type": "none",
        "simplification_level": 0,
        "topic_filter": None,
        "source_filter": None,
        "topic_title": "",
        "root_query": query,
        "user_query": query,
        "citations": [],
        "retrieved_chunks": [],
        "verification": None,
        "debug": {"status": "notice"},
    }


def handle_chat_turn(
    query: str,
    session_state: dict[str, Any] | None,
    *,
    model_name: str = DEFAULT_LLM_MODEL,
    retriever: HybridRetriever | None = None,
    startup_error: str | None = None,
    api_key_present: bool | None = None,
    cooldown_seconds: float = COOLDOWN_SECONDS,
    now_fn: Callable[[], float] = time.monotonic,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any], str, str]:
    """Process one user turn with per-session cooldown, follow-up anchoring, and graceful errors.

    Searches automatically across all 673 references using ``mode="hybrid"`` and
    ``rerank_mode="auto"``.
    Returns ``(chatbot_messages, updated_session_state, cleared_input, status_notice_md)``.
    """
    state = (
        dict(session_state)
        if isinstance(session_state, dict)
        else new_session_state()
    )
    messages: list[dict[str, Any]] = list(state.get("messages") or [])
    last_ts = state.get("last_request_ts")

    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return render_chatbot_history(messages), state, "", ""

    now_ts = now_fn()
    allowed, remaining = check_session_cooldown(
        last_ts,
        now_ts,
        cooldown_seconds=cooldown_seconds,
    )
    if not allowed:
        wait_sec = max(1, math.ceil(remaining))
        notice = f"يُرجى الانتظار {wait_sec} ثوانٍ قبل إرسال السؤال التالي."
        return render_chatbot_history(messages), state, cleaned_query, notice

    follow_up: FollowUpContext | None = ui_helpers.build_followup_context(messages)

    # Personal pastoral/confession intent ALWAYS routes gently to Father of Confession.
    if is_pastoral_query(cleaned_query):
        messages.append({"role": "user", "content": cleaned_query})
        messages.append(_build_pastoral_payload(cleaned_query, model_name=model_name))
        state["messages"] = messages
        state["last_request_ts"] = now_ts
        return render_chatbot_history(messages), state, "", ""

    if startup_error or (retriever is None and runner is None):
        err_msg = "الخدمة قيد التهيئة حاليًا، يُرجى المحاولة مجددًا بعد قليل."
        messages.append({"role": "user", "content": cleaned_query})
        messages.append(_build_notice_payload(cleaned_query, err_msg))
        state["messages"] = messages
        state["last_request_ts"] = now_ts
        return render_chatbot_history(messages), state, "", ""

    has_key = (
        api_key_present
        if api_key_present is not None
        else bool(os.getenv("GEMINI_API_KEY", "").strip())
    )
    if not has_key and runner is None:
        key_msg = classify_user_facing_error("GEMINI_API_KEY is missing")
        messages.append({"role": "user", "content": cleaned_query})
        messages.append(_build_notice_payload(cleaned_query, key_msg))
        state["messages"] = messages
        state["last_request_ts"] = now_ts
        return render_chatbot_history(messages), state, "", ""

    # Anchor colloquial Egyptian follow-ups (e.g. "طب إيه الشواهد اللي بتأكد الكلام ده؟")
    # while displaying the user's original natural message in the chat bubble.
    effective_query = anchor_colloquial_followup_query(cleaned_query, follow_up)

    execute_fn = runner or ui_helpers.run_rag_query
    messages.append({"role": "user", "content": cleaned_query})
    try:
        assistant_payload = execute_fn(
            retriever=retriever,
            query=effective_query,
            mode="hybrid",
            rerank_mode="auto",
            dense_threshold=DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
            model_name=model_name,
            topic=None,
            source_filter=ui_helpers.SOURCE_FILTER_ALL,
            follow_up=follow_up,
        )
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Gradio RAG turn failed: %s", type(exc).__name__)
        assistant_payload = _build_notice_payload(
            cleaned_query,
            classify_user_facing_error(exc),
        )

    messages.append(assistant_payload)
    state["messages"] = messages
    state["last_request_ts"] = now_ts
    return render_chatbot_history(messages), state, "", ""


def reset_chat_session(
    session_state: dict[str, Any] | None,
) -> tuple[list[dict[str, str]], dict[str, Any], str, str]:
    """Reset conversation turns while preserving the per-session cooldown timestamp."""
    last_ts = (
        session_state.get("last_request_ts")
        if isinstance(session_state, dict)
        else None
    )
    return [], new_session_state(last_request_ts=last_ts), "", ""


def initialize_runtime(
    *,
    base_dir: Path | None = None,
    warm_embedder: bool = True,
    force_reload: bool = False,
) -> RuntimeContext:
    """Bootstrap index bundle, pin ``HybridRetriever`` to CPU, and verify vector search."""
    global _RUNTIME
    if _RUNTIME is not None and not force_reload:
        return _RUNTIME

    load_dotenv(override=False)
    resolved_base = (
        Path(base_dir).resolve()
        if base_dir is not None
        else Path(__file__).resolve().parent
    )
    default_model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL

    ctx = RuntimeContext(default_model=default_model)

    try:
        bundle_status = ensure_bundle_ready(base_dir=resolved_base)
        ctx.bundle_status = bundle_status
        corpus_path = resolved_base / "data" / "processed" / "corpus.jsonl"
        chroma_dir = resolved_base / "chroma_db"
        ctx.summary = ui_helpers.load_corpus_summary(corpus_path=corpus_path)

        # CRITICAL for Hugging Face ZeroGPU:
        # `import spaces` monkey-patches torch.cuda.is_available() == True even outside
        # @spaces.GPU. Pinning device="cpu" prevents SentenceTransformer and CrossEncoder
        # from binding to ZeroGPU's unallocated CUDA stub and emitting all-zero vectors.
        retriever = HybridRetriever(
            corpus_path=corpus_path,
            chroma_dir=chroma_dir,
            rerank_mode="auto",
            dense_confidence_threshold=DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
            device="cpu",
        )
        corpus_chunks = len(retriever.chunks)
        collection = retriever._get_or_create_collection()
        chroma_count = int(collection.count()) if hasattr(collection, "count") else 0
        ctx.chroma_count = chroma_count

        warmup_dense: float | None = None
        if warm_embedder:
            if chroma_count > 0:
                warmup_res = retriever.search(
                    STARTUP_WARMUP_QUERY,
                    top_k=1,
                    mode="dense",
                    rerank_mode="off",
                )
                warmup_dense = warmup_res.best_dense_score
            else:
                retriever._get_embedder().embed_query(STARTUP_WARMUP_QUERY)
        ctx.warmup_dense_score = warmup_dense

        warmup_str = f"{warmup_dense:.4f}" if warmup_dense is not None else "n/a"
        print(
            f"[STARTUP] chroma_dir={chroma_dir} | corpus_chunks={corpus_chunks} | "
            f"chroma_collection_count={chroma_count} | device={retriever.device} | "
            f"warmup_dense={warmup_str}",
            flush=True,
        )
        if chroma_count == 0:
            LOGGER.warning("ChromaDB collection is empty at %s", chroma_dir)
        elif warmup_dense is not None and warmup_dense < 0.5:
            LOGGER.warning(
                "Unexpectedly low warmup dense similarity (%.4f) — verify CPU embedding device.",
                warmup_dense,
            )

        ctx.retriever = retriever
    except (BundleError, FileNotFoundError, RuntimeError, OSError) as exc:
        LOGGER.error("Startup initialization failed: %s", exc)
        print(f"[STARTUP ERROR] {exc}", flush=True)
        ctx.startup_error = str(exc)

    _RUNTIME = ctx
    return ctx


@_zerogpu
def _run_gpu_diagnostics() -> str:
    """Silent ZeroGPU compliance handler (ChromaDB-free, hidden from end users)."""
    t0 = time.perf_counter()
    try:
        import torch

        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            a = torch.randn((256, 256), device="cuda")
            b = torch.randn((256, 256), device="cuda")
            _ = (a @ b).sum().item()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return f"GPU OK ({device_name}, {elapsed_ms:.1f} ms)"

        a = torch.randn((128, 128), device="cpu")
        b = torch.randn((128, 128), device="cpu")
        _ = (a @ b).sum().item()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return f"CPU OK ({elapsed_ms:.1f} ms)"
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("ZeroGPU diagnostics check failed: %s", type(exc).__name__)
        return "Diagnostics unavailable"


def _build_welcome_html() -> str:
    return (
        '<div class="welcome-heading">'
        "<h1>اسأل أي سؤال في العقيدة القبطية الأرثوذكسية</h1>"
        "<p>إجابات موثّقة من كتب قداسة البابا شنودة الثالث وموسوعة موقع الأنبا تكلاهيمانوت</p>"
        "</div>"
    )


def _build_startup_alert_html(ctx: RuntimeContext) -> str:
    if ctx.startup_error:
        return (
            '<div class="startup-notice">'
            "تعذّر تحميل المكتبة المرجعية حاليًا، يُرجى إعادة المحاولة بعد قليل."
            "</div>"
        )
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return (
            '<div class="startup-notice">'
            "الخدمة قيد الإعداد حاليًا؛ يُرجى المحاولة لاحقًا."
            "</div>"
        )
    return ""


def create_demo(runtime: RuntimeContext | None = None) -> tuple[Any, dict[str, Any]]:
    """Build the minimalist ChatGPT/Claude-style Gradio app and return ``(demo, launch_kwargs)``."""
    import gradio as gr

    ctx = runtime if runtime is not None else initialize_runtime(warm_embedder=True)

    # Neutral base theme avoids Gradio's default pink/purple/amber accent washes.
    theme_cls = getattr(gr.themes, "Base", gr.themes.Soft)
    theme = theme_cls(
        primary_hue="stone",
        neutral_hue="neutral",
    )

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {
        "title": "الباحث العقيدي",
    }

    launch_kwargs: dict[str, Any] = {}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    else:
        launch_kwargs["theme"] = theme

    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_kwargs["css"] = CUSTOM_CSS

    chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
    chatbot_kwargs: dict[str, Any] = {
        "label": "المحادثة",
        "show_label": False,
        "visible": False,
        "height": 480,
        "elem_classes": ["chat-stream"],
    }
    if "type" in chatbot_params:
        chatbot_kwargs["type"] = "messages"
    if "render_markdown" in chatbot_params:
        chatbot_kwargs["render_markdown"] = True
    if "container" in chatbot_params:
        chatbot_kwargs["container"] = False
    if "show_copy_button" in chatbot_params:
        chatbot_kwargs["show_copy_button"] = True
    elif "buttons" in chatbot_params:
        chatbot_kwargs["buttons"] = ["copy"]

    row_params = inspect.signature(gr.Row.__init__).parameters
    row_no_stretch: dict[str, Any] = (
        {"equal_height": False} if "equal_height" in row_params else {}
    )

    button_params = inspect.signature(gr.Button.__init__).parameters
    reset_btn_extra: dict[str, Any] = (
        {"min_width": 120} if "min_width" in button_params else {}
    )
    send_btn_extra: dict[str, Any] = (
        {"min_width": 84} if "min_width" in button_params else {}
    )

    textbox_params = inspect.signature(gr.Textbox.__init__).parameters
    textbox_kwargs: dict[str, Any] = {
        "placeholder": "اكتب سؤالك هنا...",
        "show_label": False,
        "lines": 1,
        "max_lines": 4,
        "scale": 1,
        "elem_classes": ["composer-input"],
    }
    if "container" in textbox_params:
        textbox_kwargs["container"] = False

    with gr.Blocks(**blocks_kwargs) as demo:
        session_state = gr.State(value=new_session_state())

        # Minimalist single-line top bar (title right, single-line pill New Chat left in RTL)
        with gr.Row(elem_classes=["top-bar"], **row_no_stretch):
            gr.HTML(
                '<div class="app-title">الباحث العقيدي</div>',
                elem_classes=["top-title-wrap"],
            )
            reset_btn = gr.Button(
                "محادثة جديدة",
                size="sm",
                scale=0,
                elem_classes=["new-chat-btn"],
                **reset_btn_extra,
            )

        startup_alert = _build_startup_alert_html(ctx)
        if startup_alert:
            gr.HTML(startup_alert)

        # Clean centered empty-state welcome + 2x2 starter pills (hides once chat starts)
        with gr.Column(visible=True, elem_classes=["welcome-panel"]) as welcome_panel:
            gr.HTML(_build_welcome_html())
            example_buttons: list[tuple[Any, str]] = []
            with gr.Row(elem_classes=["starter-row"]):
                for label, prompt_text in EXAMPLE_QUESTIONS[:2]:
                    btn = gr.Button(label, size="sm", elem_classes=["starter-chip"])
                    example_buttons.append((btn, prompt_text))
            with gr.Row(elem_classes=["starter-row"]):
                for label, prompt_text in EXAMPLE_QUESTIONS[2:]:
                    btn = gr.Button(label, size="sm", elem_classes=["starter-chip"])
                    example_buttons.append((btn, prompt_text))

        # Frameless message stream with native Copy + 👍/👎 feedback
        chatbot = gr.Chatbot(**chatbot_kwargs)

        # Bind native Gradio like/dislike feedback cleanly with real gr.LikeData annotation.
        def _on_like(history: Any, data: Any) -> None:
            handle_feedback(history, data)

        like_data_cls = getattr(gr, "LikeData", Any)
        _on_like.__annotations__ = {
            "history": Any,
            "data": like_data_cls,
            "return": None,
        }
        if hasattr(chatbot, "like"):
            chatbot.like(fn=_on_like, inputs=[chatbot], outputs=None)

        # Clean rounded bottom pill composer
        with gr.Column(elem_classes=["composer-dock"]):
            notice_md = gr.Markdown(value="", elem_classes=["cooldown-notice"])
            with gr.Row(elem_classes=["composer-pill"], **row_no_stretch):
                query_box = gr.Textbox(**textbox_kwargs)
                send_btn = gr.Button(
                    "إرسال",
                    size="sm",
                    scale=0,
                    elem_classes=["send-btn"],
                    **send_btn_extra,
                )
            gr.HTML(
                '<div class="composer-disclaimer">'
                "مساعد بحثي موثّق لا يغني عن الكنيسة وأب الاعتراف"
                "</div>"
            )

        # Hidden ZeroGPU compliance hook (keeps @spaces.GPU registered in demo.fns
        # without exposing any developer control to users).
        hidden_gpu_btn = gr.Button("GPU", visible=False)
        hidden_gpu_out = gr.Textbox(visible=False)
        hidden_gpu_btn.click(
            fn=_run_gpu_diagnostics,
            inputs=[],
            outputs=[hidden_gpu_out],
        )

        def _update_ui(
            chat_msgs: list[dict[str, str]],
            new_state: dict[str, Any],
            box_val: str,
            notice_val: str,
        ) -> tuple[Any, Any, dict[str, Any], str, str]:
            has_msgs = bool(chat_msgs)
            return (
                gr.update(value=chat_msgs, visible=has_msgs),
                gr.update(visible=not has_msgs),
                new_state,
                box_val,
                notice_val,
            )

        def _on_submit(
            user_text: str,
            st_val: dict[str, Any] | None,
        ) -> tuple[Any, Any, dict[str, Any], str, str]:
            chat_msgs, new_state, box_val, notice_val = handle_chat_turn(
                user_text,
                st_val,
                model_name=ctx.default_model,
                retriever=ctx.retriever,
                startup_error=ctx.startup_error,
            )
            return _update_ui(chat_msgs, new_state, box_val, notice_val)

        def _on_reset(
            st_val: dict[str, Any] | None,
        ) -> tuple[Any, Any, dict[str, Any], str, str]:
            chat_msgs, new_state, box_val, notice_val = reset_chat_session(st_val)
            return _update_ui(chat_msgs, new_state, box_val, notice_val)

        submit_inputs = [query_box, session_state]
        submit_outputs = [chatbot, welcome_panel, session_state, query_box, notice_md]

        send_btn.click(
            fn=_on_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
        )
        query_box.submit(
            fn=_on_submit,
            inputs=submit_inputs,
            outputs=submit_outputs,
        )
        reset_btn.click(
            fn=_on_reset,
            inputs=[session_state],
            outputs=submit_outputs,
        )

        for btn, prompt_text in example_buttons:

            def _make_example_handler(fixed_prompt: str) -> Callable[..., Any]:
                def _run_example(
                    st_val: dict[str, Any] | None,
                ) -> tuple[Any, Any, dict[str, Any], str, str]:
                    chat_msgs, new_state, box_val, notice_val = handle_chat_turn(
                        fixed_prompt,
                        st_val,
                        model_name=ctx.default_model,
                        retriever=ctx.retriever,
                        startup_error=ctx.startup_error,
                    )
                    return _update_ui(chat_msgs, new_state, box_val, notice_val)

                return _run_example

            btn.click(
                fn=_make_example_handler(prompt_text),
                inputs=[session_state],
                outputs=submit_outputs,
            )

    queue_params = inspect.signature(demo.queue).parameters
    if "default_concurrency_limit" in queue_params:
        demo.queue(default_concurrency_limit=1)
    else:
        demo.queue()

    return demo, launch_kwargs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    runtime = initialize_runtime(warm_embedder=True)
    demo, launch_kwargs = create_demo(runtime=runtime)
    server_port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    demo.launch(
        server_name="0.0.0.0",
        server_port=server_port,
        **launch_kwargs,
    )


if __name__ == "__main__":
    main()
