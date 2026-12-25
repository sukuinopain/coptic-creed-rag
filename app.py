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


@st.cache_resource(show_spinner="جاري تحميل نماذج البحث وقاعدة المعرفة...")
def _load_cached_retriever() -> HybridRetriever:
    return ui_helpers.build_retriever()


def _reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.chat_nonce = uuid.uuid4().hex


def _render_debug_bar(debug: dict[str, Any]) -> None:
    status = debug.get("status", "unknown")
    status_badges = {
        "answered": ("موثّق من المصادر", "green", ":material/verified:"),
        "abstained": ("خارج نطاق المصادر", "orange", ":material/gpp_maybe:"),
        "pastoral_referral": ("توجيه لأب الاعتراف", "blue", ":material/volunteer_activism:"),
    }
    label, color, icon = status_badges.get(status, (status, "gray", ":material/info:"))

    with st.container(horizontal=True):
        st.badge(label, icon=icon, color=color)
        if debug.get("is_followup"):
            st.badge(
                "توضيح مبسّط (نفس المصادر)",
                icon=":material/replay:",
                color="violet",
            )
        st.badge(f"{debug.get('latency_ms', 0):.0f} ms", icon=":material/timer:", color="gray")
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
            with st.container(border=True):
                st.markdown(f"**[{cite['index']}] {cite['question_title']}**")
                meta_parts = [p for p in (cite.get("book"), cite.get("section")) if p]
                if meta_parts:
                    st.caption(" — ".join(meta_parts))
                if cite.get("references"):
                    refs = "؛ ".join(cite["references"])
                    st.caption(f"المراجع المذكورة: {refs}")
                if cite.get("excerpt"):
                    excerpt_preview = cite["excerpt"]
                    if len(excerpt_preview) > 650:
                        excerpt_preview = excerpt_preview[:650].rstrip() + " ..."
                    st.markdown(f"> {excerpt_preview}")
                if cite.get("url"):
                    st.markdown(f":material/open_in_new: [{cite['url']}]({cite['url']})")


def _render_assistant_message(msg: dict[str, Any], *, show_debug: bool) -> None:
    status = msg.get("status", "answered")
    if status == "pastoral_referral":
        st.info(
            msg["content"],
            title="توجيه رعوي لأب الاعتراف",
            icon=":material/volunteer_activism:",
        )
    elif status == "abstained":
        st.warning(
            msg["content"],
            title="خارج نطاق المصادر المتاحة",
            icon=":material/gpp_maybe:",
        )
    else:
        st.markdown(msg["content"])

    _render_source_cards(msg.get("citations") or [])
    if show_debug and msg.get("debug"):
        _render_debug_bar(msg["debug"])


# Initialize session state cleanly in one place.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_nonce" not in st.session_state:
    st.session_state.chat_nonce = uuid.uuid4().hex

env_status = ui_helpers.check_environment_readiness()
model_options = ui_helpers.get_available_models(env_status.default_model)

# Sidebar controls and compact benchmark badge.
with st.sidebar:
    st.subheader("إعدادات البحث والنموذج", icon=":material/tune:")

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
        help="الوضع الذكي يشغّل Cross-Encoder فقط في المنطقة الرمادية (0.79–0.85).",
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
        help="القيمة المُعايَرة على مجموعة الاختبار هي 0.82.",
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

    with st.container(border=True):
        st.caption("مؤشرات جودة المرحلة الثانية")
        with st.container(horizontal=True):
            st.badge("30 سؤالًا", icon=":material/article:", color="gray")
            st.badge("139 مقطعًا", icon=":material/segment:", color="gray")
            st.badge("100% R@5", icon=":material/check_circle:", color="green")
        st.caption(
            "الإجابات مقيّدة حصريًا بنصوص قسم الأسئلة اللاهوتية والعقيدية — موقع الأنبا تكلا هيمانوت."
        )

# Main header
with st.container(key="coptic_header"):
    st.title("مساعد العقيدة القبطية الأرثوذكسية", icon=":material/menu_book:")
    st.caption(
        "بحث هجين موثّق بالمصادر في الأسئلة اللاهوتية والعقيدية — "
        "يدعم الفصحى والعامية المصرية، مع الامتناع التلقائي "
        "والتوجيه لأب الاعتراف في الأسئلة الشخصية."
    )

# Preflight setup warnings (graceful guidance instead of raw tracebacks).
if not env_status.retrieval_ready:
    st.error(
        "لم يتم العثور على قاعدة المعرفة أو فهرس ChromaDB "
        "(`data/processed/corpus.jsonl` و`chroma_db/`).\n\n"
        "يُرجى تشغيل الأوامر التالية في PowerShell أولًا:\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe -m src.preprocess\n"
        ".\\.venv\\Scripts\\python.exe -m src.retriever --build-index\n"
        "```",
        title="ملفات الفهرس غير جاهزة / Index Not Built",
        icon=":material/database_off:",
    )

if not env_status.api_key_configured:
    st.warning(
        "مفتاح `GEMINI_API_KEY` غير مضبوط في ملف `.env`. "
        "انسخ `.env.example` إلى `.env` وأضف مفتاح Gemini API لتفعيل توليد الإجابات الموثّقة "
        "(التوجيه الرعوي وفحص الثقة المحلي يعملان بدون مفتاح).",
        title="مفتاح API غير مُعدّ / GEMINI_API_KEY Missing",
        icon=":material/key_off:",
    )

# Render chat history.
for msg in st.session_state.messages:
    avatar = ":material/person:" if msg["role"] == "user" else ":material/menu_book:"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            _render_assistant_message(msg, show_debug=show_debug)

# Chat input (disabled while a response is generating or when index is missing).
prompt = st.chat_input(
    "اكتب سؤالك في العقيدة القبطية الأرثوذكسية (بالفصحى أو بالعامية المصرية)...",
    disabled=not env_status.retrieval_ready,
    submit_mode="disable",
    key="chat_input",
)

# Welcome-state clickable starter pills (4 demos covering MSA, Egyptian, OOS, and Pastoral).
if not st.session_state.messages and env_status.retrieval_ready:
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

# Handle submitted or starter-selected prompt.
if prompt and env_status.retrieval_ready:
    follow_up_ctx = ui_helpers.build_followup_context(st.session_state.messages)
    user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=":material/menu_book:"):
        try:
            with st.status(
                ":shimmer[جاري البحث في المصادر العقيدية والتحقق من التوثيق...]",
                type="compact",
            ) as status_box:
                retriever = _load_cached_retriever()
                reply_payload = ui_helpers.run_rag_query(
                    retriever=retriever,
                    query=prompt,
                    mode=retrieval_mode,
                    rerank_mode=rerank_mode,
                    dense_threshold=dense_threshold,
                    model_name=selected_model,
                    follow_up=follow_up_ctx,
                )
                elapsed_s = reply_payload["debug"]["latency_ms"] / 1000.0
                status_box.update(
                    label=f"اكتمل البحث والتحقق خلال {elapsed_s:.1f} ثانية",
                    state="complete",
                )

            reply_payload["id"] = uuid.uuid4().hex
            _render_assistant_message(reply_payload, show_debug=show_debug)
            st.session_state.messages.append(reply_payload)
        except (LLMGenerationError, RuntimeError, ValueError) as exc:
            st.error(
                f"تعذّر إتمام الطلب حاليًا: {exc}",
                title="خطأ أثناء توليد الإجابة",
                icon=":material/error:",
            )
