"""Streamlit Arabic RTL Chat UI for the Coptic Orthodox Creed RAG Assistant."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from src import ui_helpers
from src.generator import LLMGenerationError
from src.retriever import DEFAULT_DENSE_CONFIDENCE_THRESHOLD, HybridRetriever

st.set_page_config(
    page_title="مساعد العقيدة القبطية الأرثوذكسية",
    page_icon=":material/menu_book:",
    layout="centered",
)

# Explicit RTL layout CSS requested by user; theme colors/fonts live in .streamlit/config.toml.
st.html(
    """
    <style>
      html, body,
      [data-testid="stAppViewContainer"],
      [data-testid="stSidebar"],
      [data-testid="stChatMessage"],
      [data-testid="stChatInput"],
      [data-testid="stExpander"],
      [data-testid="stAlert"] {
        direction: rtl;
        text-align: right;
      }
      [data-testid="stChatInput"] textarea {
        direction: rtl;
        text-align: right;
      }
      code, pre, a[href^="http"] {
        direction: ltr;
        unicode-bidi: isolate;
      }
      .st-key-coptic_header {
        border-bottom: 2px solid #B6862C;
        padding-bottom: 0.75rem;
        margin-bottom: 0.75rem;
      }
    </style>
    """
)


@st.cache_resource(show_spinner="جارٍ تحميل نماذج البحث لأول مرة... قد يستغرق ذلك نحو دقيقة")
def _load_cached_retriever() -> HybridRetriever:
    return ui_helpers.build_retriever()


@st.cache_data(show_spinner=False)
def _load_cached_corpus_summary() -> ui_helpers.CorpusSummary:
    return ui_helpers.load_corpus_summary()


def _reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.chat_nonce = uuid.uuid4().hex
    st.session_state.feedback_open_down = set()
    st.session_state.pending_query = None
    st.session_state.pending_followup = None
    st.session_state.is_generating = False
    st.session_state.last_generation_error = None


def _submit_feedback(
    msg: dict[str, Any],
    *,
    rating: str,
    reason: str | None = None,
    comment: str = "",
) -> None:
    msg_id = str(msg.get("id") or "")
    if not msg_id or msg_id in st.session_state.feedback_submitted:
        return
    record = ui_helpers.build_feedback_record(
        msg=msg,
        rating=rating,
        reason=reason,
        comment=comment,
    )
    saved, err = ui_helpers.append_feedback_record(record)
    st.session_state.feedback_submitted[msg_id] = rating
    st.session_state.feedback_open_down.discard(msg_id)
    if saved:
        st.session_state[f"fb_toast_{msg_id}"] = (
            "تم تسجيل تقييمك — شكرًا لك",
            ":material/check_circle:",
        )
    else:
        st.session_state[f"fb_toast_{msg_id}"] = (
            "شكرًا لملاحظتك (تعذّر الحفظ المحلي بسبب قيود نظام الملفات).",
            ":material/info:",
        )
        st.session_state.last_feedback_error = err


@st.fragment
def _render_feedback_controls(msg: dict[str, Any], *, disabled: bool = False) -> None:
    """Fragment-isolated feedback widget so clicking 👍/👎 never freezes or reloads the page."""
    status = msg.get("status")
    if status not in ("answered", "abstained"):
        return
    msg_id = str(msg.get("id") or "")
    if not msg_id:
        return

    if fb_toast := st.session_state.pop(f"fb_toast_{msg_id}", None):
        st.toast(fb_toast[0], icon=fb_toast[1])

    if msg_id in st.session_state.feedback_submitted:
        st.badge(
            "تم تسجيل تقييمك — شكرًا لك",
            icon=":material/check_circle:",
            color="green",
        )
        return

    with st.container(horizontal=True):
        if st.button(
            "مفيد",
            icon=":material/thumb_up:",
            type="tertiary",
            disabled=disabled,
            key=f"fb_up_{msg_id}",
        ):
            _submit_feedback(msg, rating="up")
            st.rerun(scope="fragment")

        if st.button(
            "إبلاغ / تحسين",
            icon=":material/thumb_down:",
            type="tertiary",
            disabled=disabled,
            key=f"fb_down_{msg_id}",
        ):
            if msg_id in st.session_state.feedback_open_down:
                st.session_state.feedback_open_down.discard(msg_id)
            else:
                st.session_state.feedback_open_down.add(msg_id)
            st.rerun(scope="fragment")

    if msg_id in st.session_state.feedback_open_down:
        with st.form(key=f"fb_form_{msg_id}", border=True):
            reason = st.radio(
                "سبب الملاحظة",
                options=list(ui_helpers.FEEDBACK_REASONS),
                disabled=disabled,
                key=f"fb_reason_{msg_id}",
            )
            comment = st.text_input(
                "ملاحظة إضافية (اختياري)",
                max_chars=300,
                placeholder="اكتب تفاصيل مختصرة تساعدنا على تحسين الدقة...",
                disabled=disabled,
                key=f"fb_comment_{msg_id}",
            )
            submitted = st.form_submit_button(
                "إرسال الملاحظة",
                icon=":material/send:",
                type="primary",
                disabled=disabled,
            )
            if submitted:
                _submit_feedback(
                    msg,
                    rating="down",
                    reason=str(reason) if reason else None,
                    comment=str(comment or ""),
                )
                st.rerun(scope="fragment")


def _render_debug_bar(
    debug: dict[str, Any],
    verification: dict[str, Any] | None = None,
) -> None:
    status = debug.get("status", "unknown")
    status_badges = {
        "answered": ("موثّق من المصادر", "green", ":material/verified:"),
        "abstained": ("خارج نطاق المصادر", "orange", ":material/gpp_maybe:"),
        "pastoral_referral": ("توجيه لأب الاعتراف", "blue", ":material/volunteer_activism:"),
    }
    label, color, icon = status_badges.get(status, (status, "gray", ":material/info:"))
    followup_type = debug.get("followup_type") or (
        "clarification" if debug.get("is_followup") else "none"
    )
    simp_level = int(debug.get("simplification_level") or 0)
    active_topic = debug.get("topic_filter")
    active_source = debug.get("source_filter")

    with st.container(horizontal=True):
        st.badge(label, icon=icon, color=color)
        if active_topic:
            st.badge(f"الموضوع: {active_topic}", icon=":material/category:", color="blue")
        if active_source:
            st.badge(f"المصدر: {active_source}", icon=":material/menu_book:", color="blue")
        if followup_type == "clarification":
            lvl_label = f"توضيح مبسّط (مستوى {simp_level})" if simp_level > 0 else "توضيح مبسّط"
            st.badge(lvl_label, icon=":material/replay:", color="violet")
        elif followup_type == "topical":
            st.badge("متابعة سياقية", icon=":material/forum:", color="violet")

        if verification is not None:
            if verification.get("passed"):
                v_count = len(verification.get("verified_verses") or [])
                v_label = f"تحقق سليم ({v_count} شواهد)" if v_count > 0 else "تحقق سليم"
                st.badge(v_label, icon=":material/fact_check:", color="green")
            else:
                st.badge("تحذير تحقق", icon=":material/warning:", color="orange")

            fixes = verification.get("terminology_fixes") or []
            if fixes:
                st.badge(
                    f"تصحيح مصطلحي ({len(fixes)})",
                    icon=":material/spellcheck:",
                    color="blue",
                )

        st.badge(f"{debug.get('latency_ms', 0):.0f} ms", icon=":material/timer:", color="gray")
        if stage_breakdown := ui_helpers.format_latency_breakdown(debug):
            st.badge(stage_breakdown, icon=":material/monitoring:", color="gray")
        if debug.get("best_dense_score") is not None:
            st.badge(
                f"Dense: {debug['best_dense_score']:.4f}",
                icon=":material/hub:",
                color="gray",
            )
        if debug.get("reranked") and debug.get("best_reranker_score") is not None:
            st.badge(
                f"Rerank: {debug['best_reranker_score']:+.2f}",
                icon=":material/auto_awesome:",
                color="violet",
            )
        elif debug.get("mode") and debug.get("mode") not in ("pre_routing", "followup_reuse"):
            st.badge(
                f"Mode: {debug['mode']} ({debug.get('rerank_mode', 'off')})",
                icon=":material/tune:",
                color="gray",
            )


def _render_source_cards(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(
        f"المصادر الموثّقة ({len(citations)})",
        icon=":material/library_books:",
    ):
        for cite in citations:
            source_type = str(cite.get("source_type") or "faq")
            is_book = source_type in ("book", "book_qa")
            header_title = ui_helpers.format_citation_header(cite)

            with st.container(border=True):
                with st.container(horizontal=True):
                    if is_book:
                        st.badge("كتاب", icon=":material/menu_book:", color="violet")
                    else:
                        st.badge("سؤال وجواب", icon=":material/quiz:", color="blue")
                st.markdown(f"**[{cite['index']}] {header_title}**")
                if not is_book:
                    meta_parts = [p for p in (cite.get("book"), cite.get("section")) if p]
                    if meta_parts:
                        st.caption(" — ".join(meta_parts))
                if cite.get("references"):
                    refs = "؛ ".join(cite["references"])
                    st.caption(f"المراجع المذكورة: {refs}")
                if cite.get("excerpt"):
                    excerpt_preview = cite["excerpt"]
                    if len(excerpt_preview) > 850:
                        excerpt_preview = excerpt_preview[:850].rstrip() + " ..."
                    st.markdown(f"> {excerpt_preview}")
                if cite.get("url"):
                    st.markdown(f":material/open_in_new: [{cite['url']}]({cite['url']})")


def _render_assistant_message(
    msg: dict[str, Any],
    *,
    show_debug: bool,
    feedback_disabled: bool = False,
) -> None:
    status = msg.get("status", "answered")
    verification = msg.get("verification")
    debug = msg.get("debug") or {}
    active_topic = msg.get("topic_filter") or debug.get("topic_filter")
    active_source = msg.get("source_filter") or debug.get("source_filter")

    if status == "pastoral_referral":
        st.info(
            msg["content"],
            title="توجيه رعوي لأب الاعتراف",
            icon=":material/volunteer_activism:",
        )
    elif status == "abstained":
        abstain_body = msg["content"]
        active_restrictions: list[str] = []
        if active_topic:
            active_restrictions.append(f"الموضوع **«{active_topic}»**")
        if active_source:
            active_restrictions.append(f"المصدر **«{active_source}»**")
        if active_restrictions:
            joined = " و".join(active_restrictions)
            abstain_body += (
                f"\n\n**تلميح:** البحث مقيّد حاليًا بـ{joined}. "
                "جرّب تغيير التصفية في الشريط الجانبي إلى **«الكل»** "
                "للبحث في كامل المكتبة اللاهوتية."
            )
        st.warning(
            abstain_body,
            title="خارج نطاق المصادر المتاحة",
            icon=":material/gpp_maybe:",
        )
    else:
        st.markdown(msg["content"])

    # Always show a visible warning banner when post-verification fails, even if debug is OFF.
    if verification and not verification.get("passed", True):
        warn_lines = verification.get("warnings") or [
            "تم رصد شواهد غير مطابقة حرفيًا للنصوص المسترجعة وتمت مراجعتها تلقائيًا."
        ]
        st.warning(
            "\n".join(warn_lines),
            title="تنبيه تحقق تلقائي من الشواهد",
            icon=":material/fact_check:",
        )

    _render_source_cards(msg.get("citations") or [])
    if show_debug and msg.get("debug"):
        _render_debug_bar(msg["debug"], verification=verification)
    _render_feedback_controls(msg, disabled=feedback_disabled)


# Initialize session state cleanly in one place.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_nonce" not in st.session_state:
    st.session_state.chat_nonce = uuid.uuid4().hex
if "feedback_submitted" not in st.session_state:
    st.session_state.feedback_submitted = {}
if "feedback_open_down" not in st.session_state:
    st.session_state.feedback_open_down = set()
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "pending_followup" not in st.session_state:
    st.session_state.pending_followup = None
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False
if "last_generation_error" not in st.session_state:
    st.session_state.last_generation_error = None
if "models_warmed" not in st.session_state:
    st.session_state.models_warmed = False

if pending_toast := st.session_state.pop("pending_toast", None):
    toast_text, toast_icon = pending_toast
    st.toast(toast_text, icon=toast_icon)

env_status = ui_helpers.check_environment_readiness()
corpus_summary = _load_cached_corpus_summary()
model_options = ui_helpers.get_available_models(env_status.default_model)

# Sidebar controls, topic filter, and compact benchmark badge.
with st.sidebar:
    st.subheader("إعدادات البحث والنموذج", icon=":material/tune:")

    topic_options: list[str | None] = [None, *corpus_summary.topic_doc_counts.keys()]

    def _format_topic_option(opt: str | None) -> str:
        if opt is None:
            if corpus_summary.doc_count > 0:
                return f"الكل ({corpus_summary.doc_count} مرجعًا)"
            return "الكل"
        count = corpus_summary.topic_doc_counts.get(opt, 0)
        return f"{opt} ({count})"

    selected_topic = st.selectbox(
        "تصفية حسب الموضوع العقيدي",
        options=topic_options,
        index=0,
        format_func=_format_topic_option,
        key="topic_filter",
        help="يطبَّق المرشّح على كلٍ من البحث اللفظي (BM25) والدلالي (ChromaDB) معًا.",
    )

    source_options: list[str] = [ui_helpers.SOURCE_FILTER_ALL]
    if corpus_summary.book_doc_count > 0:
        source_options.append(ui_helpers.SOURCE_FILTER_BOOKS_ONLY)
    if corpus_summary.faq_doc_count > 0:
        source_options.append(ui_helpers.SOURCE_FILTER_FAQS_ONLY)
    source_options.extend(corpus_summary.book_doc_counts.keys())

    def _format_source_option(opt: str) -> str:
        if opt == ui_helpers.SOURCE_FILTER_ALL:
            if corpus_summary.doc_count > 0:
                return f"الكل ({corpus_summary.doc_count} مرجعًا)"
            return "الكل"
        if opt == ui_helpers.SOURCE_FILTER_BOOKS_ONLY:
            return f"كتب قداسة البابا شنودة الثالث فقط ({corpus_summary.book_doc_count} فصلًا)"
        if opt == ui_helpers.SOURCE_FILTER_FAQS_ONLY:
            return f"الأسئلة والأجوبة فقط ({corpus_summary.faq_doc_count} سؤالًا)"
        count = corpus_summary.book_doc_counts.get(opt, 0)
        return f"كتاب «{opt}» ({count} فصلًا)"

    selected_source = st.selectbox(
        "تصفية حسب الكتاب / المصدر",
        options=source_options,
        index=0,
        format_func=_format_source_option,
        key="source_filter",
        help="اختر المكتبة كاملة، أو الكتب فقط، أو الأسئلة والأجوبة فقط، أو كتابًا محددًا.",
    )

    retrieval_mode = st.segmented_control(
        "وضع الاسترجاع",
        options=["hybrid", "dense", "bm25"],
        default="hybrid",
        format_func=lambda m: {
            "hybrid": "هجين",
            "dense": "دلالي",
            "bm25": "لفظي",
        }[m],
        key="retrieval_mode",
        width="stretch",
    ) or "hybrid"

    rerank_mode = st.segmented_control(
        "سياسة إعادة الترتيب (Reranker)",
        options=["auto", "off", "always"],
        default="auto",
        format_func=lambda m: {
            "auto": "ذكي (تلقائي)",
            "off": "إيقاف",
            "always": "دائمًا",
        }[m],
        help="الوضع الذكي يشغّل Cross-Encoder فقط في المنطقة الرمادية (0.80–0.85).",
        key="rerank_mode",
        width="stretch",
    ) or "auto"

    selected_model = st.selectbox(
        "نموذج الإجابة (LLM)",
        options=model_options,
        index=0,
        key="selected_model",
        help="gemini-3.5-flash-lite أسرع وأكثر ثباتًا، وgemini-3.5-flash يعطي تفصيلًا أوسع.",
    )

    dense_threshold = st.slider(
        "حد الثقة الدلالي (Dense Threshold)",
        min_value=0.70,
        max_value=0.90,
        value=float(DEFAULT_DENSE_CONFIDENCE_THRESHOLD),
        step=0.01,
        key="dense_threshold",
        help="القيمة المُعايَرة هي 0.82 (والوضع الذكي يراجع النطاق 0.80–0.85 عبر Cross-Encoder).",
    )

    show_debug = st.toggle(
        "عرض تفاصيل البحث التقنية",
        value=True,
        key="show_debug",
    )

    st.button(
        "مسح المحادثة",
        icon=":material/delete_sweep:",
        on_click=_reset_chat,
        width="stretch",
        key="clear_chat",
    )

    badge_docs = corpus_summary.doc_count if corpus_summary.doc_count > 0 else 673
    badge_chunks = corpus_summary.chunk_count if corpus_summary.chunk_count > 0 else 1869
    with st.container(border=True):
        st.caption("مؤشرات جودة الإصدار v2.0")
        with st.container(horizontal=True):
            st.badge(f"{badge_docs} مرجعًا", icon=":material/library_books:", color="gray")
            st.badge(f"{badge_chunks} مقطعًا", icon=":material/segment:", color="gray")
            st.badge("100% R@5", icon=":material/check_circle:", color="green")
            st.badge("100% OOS", icon=":material/verified_user:", color="green")
        st.caption(
            "الإجابات مقيّدة حصريًا بثمانية كتب عقيدية لقداسة البابا شنودة الثالث "
            "وقسم الأسئلة اللاهوتية — موقع الأنبا تكلا هيمانوت."
        )

# Main header
with st.container(key="coptic_header"):
    st.title("مساعد العقيدة القبطية الأرثوذكسية", icon=":material/menu_book:")
    st.caption(
        "مكتبة لاهوتية قبطية أرثوذكسية موثّقة بالمصادر (8 كتب عقيدية لقداسة البابا شنودة الثالث "
        "+ 119 سؤالًا وجوابًا) — بحث هجين Parent-Child يدعم الفصحى والعامية المصرية، "
        "مع التحقق الحتمي من الشواهد والامتناع التلقائي والتوجيه لأب الاعتراف."
    )

# Preflight setup guidance & optional one-click index builder when corpus.jsonl is present.
if not env_status.retrieval_ready:
    if env_status.can_build_index:
        st.warning(
            "ملف قاعدة المعرفة `data/processed/corpus.jsonl` موجود، لكن فهرس المتجهات "
            "`chroma_db/` لم يُبنَ بعد. يمكنك بناؤه الآن بضغطة زر "
            "(يستغرق عادةً نحو 1–3 دقائق على المعالج CPU لمرة واحدة فقط).",
            title="فهرس البحث غير مبني بعد / Vector Index Not Built",
            icon=":material/database_off:",
        )
        if st.button(
            "بناء الفهرس الآن",
            icon=":material/build:",
            type="primary",
            key="build_index_now",
        ):
            try:
                with st.spinner("جاري تضمين المقاطع وبناء فهرس ChromaDB (قد يستغرق 1–3 دقائق)..."):
                    indexed_count = ui_helpers.build_vector_index()
                _load_cached_retriever.clear()
                _load_cached_corpus_summary.clear()
                st.session_state.pending_toast = (
                    f"تم بناء الفهرس بنجاح ({indexed_count} مقطعًا).",
                    ":material/check_circle:",
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(
                    f"تعذّر بناء الفهرس تلقائيًا: {exc}",
                    title="خطأ أثناء بناء الفهرس",
                    icon=":material/error:",
                )
    else:
        st.error(
            "لم يتم العثور على قاعدة المعرفة أو فهرس ChromaDB "
            "(`data/processed/corpus.jsonl` و`chroma_db/`).\n\n"
            "يُرجى تشغيل الأوامر التالية في PowerShell أولًا:\n"
            "```powershell\n"
            ".\\.venv\\Scripts\\python.exe -m src.ingest --manifest data/books_manifest.json\n"
            ".\\.venv\\Scripts\\python.exe -m src.preprocess\n"
            ".\\.venv\\Scripts\\python.exe -m src.retriever --build-index --progress\n"
            "```",
            title="ملفات الفهرس غير جاهزة / Index Not Built",
            icon=":material/database_off:",
        )

if not env_status.api_key_configured:
    st.warning(
        "مفتاح `GEMINI_API_KEY` غير مضبوط في `.env` أو في `st.secrets` "
        "(`.streamlit/secrets.toml` أو إعدادات Secrets عند النشر السحابي). "
        "أضف مفتاح Gemini API لتفعيل توليد الإجابات الموثّقة "
        "(التوجيه الرعوي وفحص الثقة المحلي يعملان بدون مفتاح).",
        title="مفتاح API غير مُعدّ / GEMINI_API_KEY Missing",
        icon=":material/key_off:",
    )

# Render chat history (disable feedback buttons while a new reply is generating).
is_generating = bool(st.session_state.is_generating)
for msg in st.session_state.messages:
    avatar = ":material/person:" if msg["role"] == "user" else ":material/menu_book:"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            _render_assistant_message(
                msg,
                show_debug=show_debug,
                feedback_disabled=is_generating,
            )

if last_err := st.session_state.last_generation_error:
    st.error(
        f"تعذّر إتمام الطلب حاليًا: {last_err}",
        title="خطأ أثناء توليد الإجابة",
        icon=":material/error:",
    )

# Chat input (disabled while a response is generating or when index is missing).
prompt = st.chat_input(
    "اكتب سؤالك في العقيدة القبطية الأرثوذكسية (بالفصحى أو بالعامية المصرية)...",
    disabled=(not env_status.retrieval_ready) or is_generating,
    submit_mode="disable",
    key="chat_input",
)

# Welcome-state clickable starter pills (4 demos covering MSA, Egyptian, OOS, and Pastoral).
if not st.session_state.messages and env_status.retrieval_ready and not is_generating:
    starter_slot = st.empty()
    with starter_slot.container():
        st.caption("جرّب أحد الأسئلة الجاهزة لاختبار الاسترجاع وحدود الثقة والتوجيه الرعوي:")
        selected_pill = st.pills(
            "أسئلة تجريبية",
            options=list(ui_helpers.STARTER_PROMPTS.keys()),
            label_visibility="collapsed",
            key=f"starter_pills_{st.session_state.chat_nonce}",
        )
    if selected_pill:
        prompt = ui_helpers.STARTER_PROMPTS[selected_pill]
    if prompt:
        starter_slot.empty()

# Phase 1: enqueue submitted prompt and rerun so existing feedback buttons disable immediately.
if prompt and env_status.retrieval_ready and not is_generating:
    st.session_state.pending_followup = ui_helpers.build_followup_context(
        st.session_state.messages
    )
    st.session_state.pending_query = prompt
    st.session_state.is_generating = True
    st.session_state.last_generation_error = None
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    st.rerun()

# Phase 2: execute generation while feedback controls & chat input are safely disabled.
if st.session_state.pending_query and env_status.retrieval_ready:
    pending_query = str(st.session_state.pending_query)
    pending_followup = st.session_state.pending_followup
    status_label = (
        ":shimmer[جارٍ تحميل نماذج البحث لأول مرة... قد يستغرق ذلك نحو دقيقة]"
        if not st.session_state.models_warmed
        else ":shimmer[جاري البحث في المصادر العقيدية والتحقق من التوثيق...]"
    )
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        try:
            with st.status(
                status_label,
                type="compact",
            ) as status_box:
                retriever = _load_cached_retriever()
                reply_payload = ui_helpers.run_rag_query(
                    retriever=retriever,
                    query=pending_query,
                    mode=retrieval_mode,
                    rerank_mode=rerank_mode,
                    dense_threshold=dense_threshold,
                    model_name=selected_model,
                    topic=selected_topic,
                    source_filter=selected_source,
                    follow_up=pending_followup,
                )
                if reply_payload.get("debug", {}).get("mode") not in (
                    "pre_routing",
                    "followup_reuse",
                ):
                    st.session_state.models_warmed = True
                elapsed_s = reply_payload["debug"]["latency_ms"] / 1000.0
                status_box.update(
                    label=f"اكتمل البحث والتحقق خلال {elapsed_s:.1f} ثانية",
                    state="complete",
                )

            reply_payload["id"] = uuid.uuid4().hex
            st.session_state.messages.append(reply_payload)
        except (LLMGenerationError, RuntimeError, ValueError) as exc:
            st.session_state.last_generation_error = str(exc)
        finally:
            st.session_state.pending_query = None
            st.session_state.pending_followup = None
            st.session_state.is_generating = False
    st.rerun()
