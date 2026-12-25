"""Provider-agnostic grounded Arabic generator for the Coptic Orthodox Creed RAG.

Features:
- Clean ``LLMClient`` protocol + ``create_llm_client`` factory driven by ``.env``
  (``LLM_PROVIDER``, ``LLM_MODEL``, ``LLM_TEMPERATURE``, ``GEMINI_API_KEY``,
  ``GEMINI_USE_VERTEX``) so different models/providers can be benchmarked cleanly.
- ``GeminiClient`` powered by ``google-genai`` with automatic Vertex AI Express
  detection for ``AQ.`` keys (``GEMINI_USE_VERTEX=auto|true|false``) and strict,
  non-silent error propagation.
- Pre-retrieval personal pastoral / confession intent routing to أب الاعتراف
  (without false positives on doctrinal questions about Confession or Matrimony).
- Two-layer abstention: zero-cost short-circuit when retrieval confidence fails,
  plus structured JSON LLM-side abstention and strict citation validation.
- Source deduplication by ``doc_id``/``url``, contiguous citation remapping
  (``[1]``, ``[2]``), and deterministic Arabic ``المصادر:`` footer rendering.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from dotenv import load_dotenv

from src.preprocess import DEFAULT_OUTPUT_PATH as DEFAULT_CORPUS_PATH
from src.preprocess import configure_stdio_utf8, normalize_arabic_search
from src.retriever import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_TOP_K,
    HybridRetriever,
    RerankMode,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
)
from src.verifier import VerificationReport, verify_answer

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LLM_TEMPERATURE = 0.1
DEFAULT_GEMINI_USE_VERTEX = "auto"

GenerationStatus = Literal["answered", "abstained", "pastoral_referral"]
FollowUpType = Literal["none", "clarification", "topical"]

PASTORAL_REFERRAL_MESSAGE = (
    "أشكرك على ثقتك ومشاركتك. الأمور الروحية والشخصية والاعتراف والإرشاد الأسري "
    "تحتاج إلى رعاية أبوية مباشرة ومحبة خاصة لا يمكن لنظام آلي تقديمها. "
    "أنصحك بمحبة أن تتواصل مع أب اعترافك أو أحد الآباء الكهنة في كنيستك، "
    "فهو الأمين على إرشادك والصلاة لأجلك بروح الأبوة والمحبة."
)

ABSTENTION_MESSAGE = (
    "عذرًا، لا تتوفر لديّ معلومات كافية وموثّقة في المصادر العقيدية المتاحة حاليًا "
    "للإجابة عن هذا السؤال بدقة. يُرجى طرح سؤال يتعلّق بالعقيدة أو اللاهوت القبطي "
    "الأرثوذكسي ضمن الموضوعات المغطّاة، أو الرجوع إلى أحد الآباء الكهنة والمصادر الكنسية المعتمدة."
)

SYSTEM_PROMPT = (
    "أنت مساعد بحثي متخصص في العقيدة واللاهوت القبطي الأرثوذكسي.\n"
    "التزم التزامًا صارمًا بالقواعد التالية:\n"
    "1. أجب حصريًا من نصوص «المصادر المرفقة» فقط؛ يُمنع تمامًا إضافة أي معلومات "
    "أو آيات كتابية أو آراء من خارج النصوص المرفقة.\n"
    "2. اكتب إجابتك دائمًا بلغة عربية فصحى ميسّرة ودافئة وواضحة حتى لو كان سؤال "
    "المستخدم بالعامية المصرية؛ باستثناء حالة واحدة فقط وهي إذا طلب المستخدم صراحةً "
    "في متابعة توضيحية الشرح بالعامية المصرية المبسّطة، فالتزم حينها بعامية مصرية "
    "مهذّبة وبسيطة جدًا ومطابقة تمامًا للمصادر المرفقة.\n"
    '3. عند الإجابة (status="answered")، أدرج أرقام التوثيق داخل النص بصيغة [1] أو [2] '
    "عقب الأفكار والآيات المقتبسة بحيث تطابق أرقام المصادر المرفقة فقط، وأدرج الأرقام "
    "التي استشهدت بها فعليًا في حقل cited_source_ids. لا تكتب قائمة «المصادر» "
    "في نهاية النص لأن النظام سيلحقها تلقائيًا.\n"
    "4. إذا تضمّن السؤال افتراضًا خاطئًا أو طلب آية أو دليلًا يؤيد أمرًا مرفوضًا "
    "أو غير موجود في المصادر ذات الصلة، فصحّح الفكرة من المصدر ذي الصلة فقط "
    "واذكر صراحةً أنه لا توجد آية أو دليل يؤيد ذلك في المصادر المرفقة؛ "
    "ويُمنع تمامًا إقحام آية أو فقرة غير مرتبطة من مصدر آخر لمجرد تلبية طلب ذكر آية.\n"
    "5. التزم بالدقة اللاهوتية واللفظية التامة عند النقل من المصادر: "
    "فرّق بدقة بين «الآب» (الأقنوم الأول — الله الآب) وبين «الأب الكاهن» (الكاهن)، "
    "فلا تكتب أبدًا «الآب الكاهن»؛ وانقل أسماء وألقاب الشخصيات الكتابية والآيات "
    "والمصطلحات العقيدية حرفيًا كما وردت في المصادر المرفقة دون تبديل أو تحريف "
    "(مثل «داود الملك» و«ناثان النبي» و«المتجسد»).\n"
    "6. إذا كانت المصادر المرفقة لا تجيب بشكل مباشر وكافٍ عن السؤال، فاضبط status "
    'على "abstained"، واترك cited_source_ids قائمة فارغة []، واعتذر بأدب '
    "عن عدم توفر إجابة موثّقة في المصادر المتاحة.\n"
    "7. إذا كان سؤال المستخدم يطلب إرشادًا روحيًا شخصيًا أو يتعلّق بخطية شخصية "
    "أو خجل/خوف من الاعتراف أو خلاف/مشكلة زوجية أو أسرية أو ضيق نفسي شخصي، "
    'فاضبط status على "pastoral_referral"، واترك cited_source_ids قائمة فارغة []، '
    "ووجّهه بلطف ومحبة إلى «أب الاعتراف» دون تقديم نصيحة روحية شخصية بديلة."
)

ANSWER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["answered", "abstained", "pastoral_referral"],
            "description": (
                "'answered' ONLY when retrieved sources directly answer the question; "
                "'pastoral_referral' for personal sin/confession/pastoral counseling requests; "
                "'abstained' when retrieved sources lack sufficient evidence."
            ),
        },
        "answer": {
            "type": "string",
            "description": (
                "Warm, clear Modern Standard Arabic response. Include inline [1], [2] "
                "citations matching only the provided sources when status='answered'. "
                "Do not append a bibliography section."
            ),
        },
        "cited_source_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": (
                "Integer source IDs actually cited in the answer (e.g. [1, 2]). "
                "Must be empty [] when status is 'abstained' or 'pastoral_referral'."
            ),
        },
    },
    "required": ["status", "answer", "cited_source_ids"],
    "additionalProperties": False,
}

# Explicit high-precision personal pastoral/confession cues (normalized Arabic).
DIRECT_PASTORAL_PHRASES: tuple[str, ...] = (
    "خايف اعترف",
    "خايفه اعترف",
    "مكسوف اعترف",
    "مكسوفه اعترف",
    "محرج اعترف",
    "محرجه اعترف",
    "مخجل اعترف",
    "عايز اعترف",
    "عايزه اعترف",
    "محتاج اعترف",
    "محتاجه اعترف",
    "اريد ان اعترف",
    "وقعت في خطيه",
    "عملت خطيه",
    "ارتكبت خطيه",
    "عملت ذنب",
    "ارتكبت ذنب",
    "مشكله زوجيه",
    "مشاكل زوجيه",
    "مراتي بتطلب الطلاق",
    "زوجتي تطلب الطلاق",
    "جوزي بيضربني",
    "زوجي يضربني",
    "بفكر في الانتحار",
    "افكر في الانتحار",
    "اريد ان انتحر",
    "مش عارف اتوب",
    "مش عارفه اتوب",
    "اتناول من غير اعتراف",
    "اتناول بدون اعتراف",
    "ما اعترفتش",
    "معترفتش",
    "لم اعترف منذ",
)

PERSONAL_CUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\s)و?(?:انا|عندي|بقالي|وقعت|عملت|ارتكبت|غلطت|اخطات)(?:\s|$)"),
    re.compile(r"(?:^|\s)و?(?:خايف|خايفه|مكسوف|مكسوفه|حاسس|حاسه|محبط|مكتيب)(?:\s|$)"),
    re.compile(r"(?:^|\s)و?(?:مراتي|زوجتي|جوزي|زوجي|خطيبي|خطيبتي)(?:\s|$)"),
    re.compile(r"(?:^|\s)و?(?:تنصحني|ساعدني|اعمل ايه|اتصرف ازاي|ماذا افعل)(?:\s|$)"),
    re.compile(
        r"(?:^|\s)و?(?:مش قادر|مش قادره|لا استطيع|هل ربنا هيسامحني|هل الله يسامحني)(?:\s|$)"
    ),
    re.compile(r"(?:^|\s)و?(?:حياتي الروحيه|مع ابونا|اقول لابونا|لأب اعترافي|لاب اعترافي)(?:\s|$)"),
)

PASTORAL_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\s)و?ب?(?:خطيه|خطايا|ذنب|ذنوب|غلطت|اخطات|ادمان)(?:\s|$)"),
    re.compile(r"(?:^|\s)و?(?:اعترف|الاعتراف|اعتراف|ابونا|اب الاعتراف)(?:\s|$)"),
    re.compile(r"(?:^|\s)و?(?:اتناول|التناول|اتوب|توبه|يسامحني|هيسامحني|يغفر لي)(?:\s|$)"),
    re.compile(r"(?:^|\s)[وب]?(?:طلاق|الطلاق|خيانه|زوجيه|اكتياب|انتحار|ياس|تانيب ضمير)(?:\s|$)"),
    re.compile(
        r"(?:^|\s)[وب]?(?:حياتي الروحيه|فتور(?:\s+روحي)?|علاقتي بربنا|بعيد عن ربنا)(?:\s|$)"
    ),
)

# First-person family/marital relationship cues paired with conflict/counseling markers.
FAMILY_RELATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|\s)(?:زوجتي|زوجي|مراتي|جوزي|خطيبتي|خطيبي|"
        r"بيتي|اسرتي|عيلتي|اهلي|ولادي|اولادي|ابني|بنتي|والدي|والدتي)(?:\s|$)"
    ),
)

FAMILY_CONFLICT_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|\s)(?:خلاف|خلافات|مشكله|مشاكل|انفصال|طلاق|الطلاق|خناقات|خيانه)(?:\s|$)"
    ),
    re.compile(
        r"(?:^|\s)(?:نصيحه|تنصحني|ساعدني|اعمل ايه|اتصرف ازاي|ماذا افعل|مرحله صعبه)(?:\s|$)"
    ),
)

# Referential clarification/simplification/pushback follow-up phrases (normalized Arabic).
MAX_FOLLOWUP_WORDS = 12
PUSHBACK_CLARIFICATION_PHRASES: tuple[str, ...] = (
    "نفس الرساله",
    "نفس الاجابه",
    "نفس الكلام",
    "انت بتكرر",
    "كررت نفس",
    "بعت نفس",
    "بتعيد نفس",
    "تعيد نفس",
    "بتقول نفس",
    "مش فاهم حاجه",
    "عيدها بطريقه تانيه",
    "قولها بطريقه تانيه",
    "باسلوب تاني",
    "بطريقه تانيه",
    "قولها باختصار",
    "باختصار شديد",
    "فيه ابسط",
    "في ابسط",
    "ابسط من كده",
    "في سطرين",
    "في كلمتين",
    "من الاخر",
)

COLLOQUIAL_REQUEST_PHRASES: tuple[str, ...] = (
    "بالعاميه",
    "عاميه",
    "بالمصري",
    "مصري بسيط",
    "بالبلدي",
    "كلام عادي",
    "كلام بلدي",
)

REFERENTIAL_CLARIFICATION_PHRASES: tuple[str, ...] = (
    "مش فاهم",
    "لم افهم",
    "ما فهمتش",
    "مفهمتش",
    "مش واضح",
    "غير واضح",
    "وضحلي اكتر",
    "وضحلي اكثر",
    "وضح لي اكتر",
    "وضح لي اكثر",
    "وضح اكتر",
    "وضح اكثر",
    "توضيح اكتر",
    "توضيح اكثر",
    "ممكن توضح اكتر",
    "ممكن توضح اكثر",
    "ممكن توضحلي",
    "توضحهالي",
    "تبسط الموضوع",
    "بسط الموضوع",
    "بسطها",
    "بسطلي",
    "بسط لي",
    "بسط الاجابه",
    "ممكن تبسطها",
    "تبسطلي",
    "تبسط الاجابه",
    "بشكل ابسط",
    "بطريقه ابسط",
    "اشرح اكتر",
    "اشرح اكثر",
    "اشرحلي اكتر",
    "اشرحلي اكثر",
    "اشرح لي اكتر",
    "اشرح لي اكثر",
    "اشرح تاني",
    "اشرحلي تاني",
    "اشرح ببساطه",
    "اشرحلي ببساطه",
    "فهمني اكتر",
    "فهمني اكثر",
    "فهمني ببساطه",
    "فهمني بالعاميه",
    "اشرح بالعاميه",
    "اشرحلي بالعاميه",
    "قولها بالعاميه",
    "قولها بالمصري",
    "بالعاميه",
    "بالمصري",
    "بالبلدي",
    "يعني ايه ده",
    "يعني ايه الكلام ده",
    "يعني ايه بالظبط",
    "ايه معني الكلام ده",
    "ايه معني ده",
    "ايه الخلاصه",
    "لخصها",
    "اختصرها",
    *PUSHBACK_CLARIFICATION_PHRASES,
)

SHORT_CLARIFICATION_CUES: tuple[str, ...] = (
    "وضح",
    "وضحلي",
    "توضيح",
    "بسط",
    "ببساطه",
    "تبسط",
    "اشرح",
    "اشرحلي",
    "فهمني",
    "يعني ايه",
    "اختصر",
    "لخص",
    "الخلاصه",
)

# Concise English clarification follow-up cues (strictly active ONLY when an answered
# prior turn exists; checked with filler-bounded matching so unrelated English queries
# never falsely trigger clarification reuse).
ENGLISH_CLARIFICATION_PHRASES: tuple[str, ...] = (
    "in simple terms",
    "can you simplify",
    "tell me more",
    "explain more",
    "more details",
    "simplify",
    "simpler",
    "elaborate",
    "clarify",
)

_ENGLISH_CLARIFICATION_FILLERS: frozenset[str] = frozenset(
    {
        "please",
        "pls",
        "plz",
        "can",
        "could",
        "would",
        "you",
        "me",
        "it",
        "this",
        "that",
        "the",
        "a",
        "bit",
        "little",
        "more",
        "again",
        "just",
        "very",
        "too",
        "to",
        "in",
        "answer",
        "explanation",
        "that",
        "make",
        "give",
    }
)

# Strictly elliptical / context-dependent topical follow-ups (<= 6 words, OOS-leak guarded).
MAX_TOPICAL_FOLLOWUP_WORDS = 6
TOPICAL_BRIDGE_PREFIXES: tuple[str, ...] = (
    "طب و",
    "طيب و",
    "وماذا عن",
    "ماذا عن",
    "وايه عن",
    "ايه عن",
    "وايه راي",
    "ايه راي",
    "وما راي",
    "وما موقف",
    "وبالنسبه ل",
    "طيب بالنسبه ل",
    "طب بالنسبه ل",
    "وما الدليل من العهد",
    "وما الدليل علي",
    "وما دليل ذلك",
    "وايه الدليل من العهد",
    "وايه الدليل علي",
)

# "وهل" ONLY triggers topical anchoring when paired with an explicit anaphoric back-reference.
ANAPHORIC_HAL_PREFIXES: tuple[str, ...] = (
    "وهل هذا",
    "وهل هذه",
    "وهل ده",
    "وهل دي",
    "وهل ذلك",
    "وهل ينطبق",
    "وهل تنطبق",
    "وهل هم",
    "وهل هي",
    "وهل هو",
    "وهل لها",
    "وهل له",
    "وهل فيه",
    "وهل فيها",
    "وهل عليه",
    "وهل عليها",
)

EXPLICIT_BACKREF_RE = re.compile(
    r"(?:^|\s)(?:علي ذلك|عن ذلك|في ذلك|بذلك|من ذلك|عنها|فيها|عليه|عليها|دي|ده|دول)(?:\s|$)"
)

INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")


class LLMGenerationError(RuntimeError):
    """Raised when an LLM provider call fails or returns invalid structured output."""


class LLMClient(Protocol):
    """Provider-agnostic structured LLM generation interface."""

    provider: str
    model: str

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any],
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Generate a parsed JSON object matching ``response_schema``."""


class RetrieverProtocol(Protocol):
    """Minimal retriever contract used by ``GroundedGenerator`` (enables offline mocks)."""

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        rerank_mode: RerankMode | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant corpus chunks for a query."""


@dataclass(frozen=True)
class Citation:
    """Verified citation mapped from a deduplicated corpus Q&A or book chapter document."""

    index: int
    doc_id: str
    chunk_ids: list[str]
    question_title: str
    book: str
    section: str
    references: list[str]
    url: str
    author: str | None = None
    book_title: str = ""
    chapter_title: str = ""
    source_type: str = "faq"

    def format_provenance(self) -> str:
        """Render clean Arabic provenance string distinguishing books from FAQs."""
        book_label = (self.book_title or self.book or "").strip()
        chapter_label = (self.chapter_title or self.question_title or "").strip()
        if self.source_type in ("book", "book_qa") and book_label:
            author_prefix = f"{self.author} — " if self.author else ""
            if chapter_label and chapter_label != book_label:
                return f"{author_prefix}كتاب «{book_label}» — {chapter_label}"
            return f"{author_prefix}كتاب «{book_label}»"
        if book_label and self.question_title != book_label:
            return f"{self.question_title} — {book_label}"
        return self.question_title or book_label


@dataclass
class _GroupedSource:
    """Internal deduplicated source container sent to the LLM prompt."""

    source_id: int
    doc_id: str
    chunk_ids: list[str]
    question_title: str
    book: str
    section: str
    references: list[str]
    url: str
    author: str | None = None
    book_title: str = ""
    chapter_title: str = ""
    source_type: str = "faq"

    def format_provenance(self) -> str:
        """Render clean Arabic provenance string distinguishing books from FAQs."""
        book_label = (self.book_title or self.book or "").strip()
        chapter_label = (self.chapter_title or self.question_title or "").strip()
        if self.source_type in ("book", "book_qa") and book_label:
            author_prefix = f"{self.author} — " if self.author else ""
            if chapter_label and chapter_label != book_label:
                return f"{author_prefix}كتاب «{book_label}» — {chapter_label}"
            return f"{author_prefix}كتاب «{book_label}»"
        if book_label and self.question_title != book_label:
            return f"{self.question_title} — {book_label}"
        return self.question_title or book_label
    excerpts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FollowUpContext:
    """Previous answered turn context reused for grounded clarification or topical follow-ups."""

    previous_query: str
    previous_answer: str
    previous_status: GenerationStatus
    chunks: list[RetrievedChunk]
    previous_question_title: str = ""
    simplification_level: int = 0
    previous_answers: tuple[str, ...] = ()


@dataclass
class GenerationResult:
    """Structured end-to-end RAG response ready for CLI, eval, and Phase 3 UI."""

    query: str
    answer: str
    status: GenerationStatus
    citations: list[Citation]
    retrieval: RetrievalResult | None
    model: str
    latency_ms: float
    llm_ms: float = 0.0
    is_followup: bool = False
    followup_type: FollowUpType = "none"
    simplification_level: int = 0
    verification: VerificationReport | None = None

    def render_sources_block(self) -> str:
        """Format the ``المصادر:`` block listing only cited unique sources."""
        if not self.citations:
            return ""
        lines = ["المصادر:"]
        for cite in self.citations:
            line = f"[{cite.index}] {cite.format_provenance()}"
            if cite.references:
                refs_joined = "؛ ".join(cite.references)
                line += f" (المراجع: {refs_joined})"
            if cite.url:
                line += f"\n    {cite.url}"
            lines.append(line)
        return "\n".join(lines)

    def render_full_answer(self) -> str:
        """Render the Arabic answer body followed by the verified ``المصادر:`` block."""
        sources_block = self.render_sources_block()
        if not sources_block:
            return self.answer.strip()
        return f"{self.answer.strip()}\n\n{sources_block}"


def resolve_gemini_vertex_mode(api_key: str, mode: str = DEFAULT_GEMINI_USE_VERTEX) -> bool:
    """Resolve whether to pass ``vertexai=True`` to ``google.genai.Client``.

    Google AI Studio now also issues ``AQ.`` keys for the Gemini Developer API, so
    ``auto`` defaults to ``False`` (Developer API). Set ``GEMINI_USE_VERTEX=true``
    explicitly to target Vertex AI Express.
    """
    _ = api_key
    mode_norm = (mode or DEFAULT_GEMINI_USE_VERTEX).strip().lower()
    if mode_norm in ("true", "1", "yes"):
        return True
    if mode_norm in ("false", "0", "no", "auto"):
        return False
    raise ValueError(
        f"Invalid GEMINI_USE_VERTEX value: {mode!r}. Expected 'auto', 'true', or 'false'."
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, handling optional markdown fences cleanly."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMGenerationError(
            f"LLM returned non-JSON structured output: {exc}. Raw snippet: {cleaned[:200]!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMGenerationError(
            f"Expected JSON object from LLM, got {type(parsed).__name__}."
        )
    return parsed


class GeminiClient:
    """Google Gemini / Vertex AI Express client implementing ``LLMClient``."""

    provider: str = "gemini"

    def __init__(
        self,
        *,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        api_key: str | None = None,
        use_vertex: str = DEFAULT_GEMINI_USE_VERTEX,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key:
            raise LLMGenerationError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your local .env file."
            )
        self.model = model
        self.temperature = temperature
        self._api_key = resolved_key
        self.use_vertex = resolve_gemini_vertex_mode(resolved_key, use_vertex)
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=self._api_key,
                vertexai=self.use_vertex,
            )
        return self._client

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict[str, Any],
        *,
        temperature: float | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        from google.genai import types

        temp = self.temperature if temperature is None else temperature
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temp,
            response_mime_type="application/json",
            response_json_schema=response_schema,
        )
        response: Any = None
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                response = self._get_client().models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc)
                is_transient = any(
                    code in msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
                )
                if is_transient and attempt < max_retries:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                break

        if last_exc is not None:
            endpoint = "Vertex AI Express" if self.use_vertex else "Gemini Developer API"
            raise LLMGenerationError(
                f"Gemini API call failed ({endpoint}, model={self.model!r}): "
                f"{type(last_exc).__name__}: {last_exc}"
            ) from last_exc

        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise LLMGenerationError(
                f"Gemini returned an empty response (model={self.model!r})."
            )
        return _extract_json_object(str(raw_text))


def create_llm_client(
    provider: str | None = None,
    model: str | None = None,
    *,
    temperature: float | None = None,
    api_key: str | None = None,
    gemini_use_vertex: str | None = None,
    dotenv_path: Path | None = None,
) -> LLMClient:
    """Instantiate an ``LLMClient`` from explicit arguments or ``.env`` configuration."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    resolved_provider = (
        provider or os.getenv("LLM_PROVIDER") or DEFAULT_LLM_PROVIDER
    ).strip().lower()
    resolved_model = (model or os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()

    if temperature is not None:
        resolved_temp = float(temperature)
    else:
        temp_raw = (os.getenv("LLM_TEMPERATURE") or str(DEFAULT_LLM_TEMPERATURE)).strip()
        try:
            resolved_temp = float(temp_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid LLM_TEMPERATURE={temp_raw!r}") from exc

    if resolved_provider == "gemini":
        vertex_mode = (
            gemini_use_vertex
            if gemini_use_vertex is not None
            else os.getenv("GEMINI_USE_VERTEX", DEFAULT_GEMINI_USE_VERTEX)
        )
        return GeminiClient(
            model=resolved_model,
            temperature=resolved_temp,
            api_key=api_key,
            use_vertex=vertex_mode,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER={resolved_provider!r}. "
        "Currently implemented providers: 'gemini'. "
        "Add a new LLMClient class and register it in create_llm_client()."
    )


def is_pastoral_query(query: str) -> bool:
    """Detect personal confession, sin-distress, or family/marital counseling queries.

    Carefully avoids false positives on doctrinal/theological questions about the
    Sacrament of Confession or Christian Matrimony by requiring explicit personal
    first-person or family-possessive signals.
    """
    norm = normalize_arabic_search(query)
    if not norm:
        return False

    if any(phrase in norm for phrase in DIRECT_PASTORAL_PHRASES):
        return True

    has_family_relation = any(pat.search(norm) for pat in FAMILY_RELATION_PATTERNS)
    if has_family_relation and any(pat.search(norm) for pat in FAMILY_CONFLICT_ADVICE_PATTERNS):
        return True

    has_personal_cue = any(pat.search(norm) for pat in PERSONAL_CUE_PATTERNS)
    if not has_personal_cue:
        return False

    return any(pat.search(norm) for pat in PASTORAL_TOPIC_PATTERNS)


def requests_egyptian_colloquial(query: str) -> bool:
    """Return True when a user explicitly asks for an Egyptian colloquial explanation."""
    norm = normalize_arabic_search(query)
    if not norm:
        return False
    return any(phrase in norm for phrase in COLLOQUIAL_REQUEST_PHRASES)


def is_clarification_followup(query: str) -> bool:
    """Detect short clarification, simplification, or pushback follow-ups on the last answer.

    Avoids false positives on new standalone questions that merely start with
    'يعني إيه ...' or 'ممكن توضح ...' by capping short-cue matches to <= 4 words.
    """
    norm = normalize_arabic_search(query)
    if not norm:
        return False

    words = norm.split()
    if len(words) > MAX_FOLLOWUP_WORDS:
        return False

    if any(phrase in norm for phrase in REFERENTIAL_CLARIFICATION_PHRASES):
        return True

    if len(words) <= 4 and any(cue in norm for cue in SHORT_CLARIFICATION_CUES):
        return True

    # Concise English clarification cues (<= 6 words, no unrelated extra topic words).
    if len(words) <= 6:
        for phrase in ENGLISH_CLARIFICATION_PHRASES:
            pattern = rf"(?:^|\s){re.escape(phrase)}(?:\s|$)"
            if re.search(pattern, norm):
                remainder = re.sub(pattern, " ", norm).strip()
                leftover = [
                    tok for tok in remainder.split() if tok not in _ENGLISH_CLARIFICATION_FILLERS
                ]
                if not leftover:
                    return True

    return False


def is_topical_followup(query: str) -> bool:
    """Detect genuinely elliptical, context-dependent topical follow-ups (OOS-leak guarded).

    Strictly rejects generic 'وهل ...' standalone questions (e.g.,
    'وهل يجوز أكل السمك في الصوم الكبير؟') so out-of-scope queries never inherit
    the previous topic's high Dense similarity.
    """
    norm = normalize_arabic_search(query)
    if not norm or is_clarification_followup(query):
        return False

    words = norm.split()
    if len(words) > MAX_TOPICAL_FOLLOWUP_WORDS:
        return False

    if any(norm.startswith(prefix) for prefix in TOPICAL_BRIDGE_PREFIXES):
        return True

    if any(norm.startswith(prefix) for prefix in ANAPHORIC_HAL_PREFIXES):
        return True

    # Short explicit back-reference (e.g. "هل ينطبق ده على الكل؟" / "وما موقف الكنيسة منها؟")
    # while still blocking generic "وهل ..." without anaphoric reference.
    if not norm.startswith("وهل ") and EXPLICIT_BACKREF_RE.search(norm):
        return True

    return False


def deduplicate_sources(chunks: list[RetrievedChunk]) -> list[_GroupedSource]:
    """Group retrieved chunks by unique ``doc_id``/``url`` and deduplicate expanded parents."""
    grouped: list[_GroupedSource] = []
    by_key: dict[str, _GroupedSource] = {}
    ordered_chunks_by_key: dict[str, list[RetrievedChunk]] = {}

    for chunk in chunks:
        key = chunk.doc_id or chunk.url or chunk.chunk_id
        if key not in by_key:
            source = _GroupedSource(
                source_id=len(grouped) + 1,
                doc_id=chunk.doc_id,
                chunk_ids=[],
                question_title=chunk.question_title,
                book=chunk.book,
                section=chunk.section,
                references=list(chunk.references),
                url=chunk.url,
                author=chunk.author,
                book_title=chunk.book_title or chunk.book,
                chapter_title=chunk.chapter_title or chunk.question_title,
                source_type=chunk.source_type,
            )
            by_key[key] = source
            grouped.append(source)
            ordered_chunks_by_key[key] = []
        ordered_chunks_by_key[key].append(chunk)

    for key, source in by_key.items():
        # Order chunks sequentially by chunk_index and deduplicate expanded parent passages.
        doc_chunks = sorted(ordered_chunks_by_key[key], key=lambda c: c.chunk_index)
        source.chunk_ids = [c.chunk_id for c in doc_chunks]
        seen_parent_ids: set[str] = set()
        excerpts: list[str] = []
        for ch in doc_chunks:
            pid = ch.parent_id or ch.chunk_id
            if pid in seen_parent_ids:
                continue
            seen_parent_ids.add(pid)
            passage = (ch.parent_text or "").strip() or ch.text_display
            if passage:
                excerpts.append(passage)
        source.excerpts = excerpts

    return grouped


def build_user_prompt(query: str, sources: list[_GroupedSource]) -> str:
    """Format the user question and numbered unique sources for grounded generation."""
    blocks: list[str] = [f"سؤال المستخدم:\n{query.strip()}", "\nالمصادر المرفقة:"]
    for src in sources:
        source_kind = "كتاب لاهوتي" if src.source_type in ("book", "book_qa") else "سؤال وجواب"
        header_lines = [
            f"[المصدر {src.source_id}] ({source_kind})",
            f"العنوان/الفصل: {src.chapter_title or src.question_title}",
        ]
        if src.author:
            header_lines.append(f"المؤلف: {src.author}")
        book_label = src.book_title or src.book
        if book_label or src.section:
            book_section = " — ".join(
                part
                for part in (book_label, src.section if src.section != book_label else "")
                if part
            )
            if book_section:
                header_lines.append(f"الكتاب/القسم: {book_section}")
        if src.references:
            header_lines.append(f"المراجع: {'؛ '.join(src.references)}")
        header_lines.append("النص:")
        header_lines.append("\n\n---\n\n".join(src.excerpts))
        blocks.append("\n".join(header_lines))

    return "\n\n".join(blocks)


def build_followup_user_prompt(
    query: str,
    follow_up: FollowUpContext,
    sources: list[_GroupedSource],
    *,
    simplification_level: int = 1,
) -> str:
    """Format an anti-parroting clarification follow-up reusing verified previous sources."""
    norm_q = normalize_arabic_search(query)
    is_pushback = any(phrase in norm_q for phrase in PUSHBACK_CLARIFICATION_PHRASES)
    wants_colloquial = requests_egyptian_colloquial(query)

    # Collect up to the last 3 distinct simplification attempts so the model avoids looping.
    history_answers: list[str] = []
    for ans in follow_up.previous_answers:
        cleaned = ans.strip()
        if cleaned and cleaned not in history_answers:
            history_answers.append(cleaned)
    latest_ans = follow_up.previous_answer.strip()
    if latest_ans and latest_ans not in history_answers:
        history_answers.append(latest_ans)
    recent_answers = history_answers[-3:]

    rule_lines: list[str] = []
    if wants_colloquial:
        rule_lines.append(
            "طلب المستخدم صراحةً الشرح بالعامية المصرية:\n"
            "- اشرح الفكرة الأساسية بعامية مصرية مهذّبة وبسيطة جدًا (كلمات يومية سهلة يفهمها "
            "أي شخص فورًا)، مع الحفاظ على الاحترام العقيدي الكامل.\n"
            "- يُمنع استخدام نفس الجمل الفصحى أو إعادة صياغة الإجابات السابقة."
        )
    elif simplification_level >= 2 or is_pushback:
        rule_lines.append(
            f"المستخدم يطلب تبسيطًا أعمق (المستوى {simplification_level}) أو يشير إلى تكرار "
            "الإجابات السابقة:\n"
            "- يُمنع منعًا باتًا إعادة نفس القائمة النقطية أو تكرار نفس الجمل والمقدمة "
            "الموجودة في المحاولات السابقة.\n"
            "- غيّر أسلوب الشرح والهيكل بالكامل: اشرح الفكرة الجوهرية خطوة بخطوة في فقرة "
            "قصيرة (من 2 إلى 4 جمل بسيطة ومباشرة جدًا) وبأبسط مفردات ممكنة."
        )
    else:
        rule_lines.append(
            "المستخدم يطلب توضيحًا أو تبسيطًا للإجابة السابقة:\n"
            "- أعد شرح الفكرة بلغة عربية فصحى أبسط وأوضح وبصياغة مختلفة تمامًا عن الإجابة السابقة "
            "(تجنّب نسخ نفس الجمل حرفيًا)."
        )

    if simplification_level >= 3:
        if wants_colloquial:
            rule_lines.append(
                "- بما أن هذه المحاولة الثالثة أو أكثر للتبسيط، اختم إجابتك بسؤال قصير ولطيف "
                "بالعامية المصرية تسأل فيه المستخدم أي كلمة أو جزئية تحديدًا ما زالت غير واضحة "
                "لتوضيحها له مباشرةً من المصدر."
            )
        else:
            rule_lines.append(
                "- بما أن هذه المحاولة الثالثة أو أكثر للتبسيط، أعد هيكلة الشرح من زاوية أبسط "
                "تمامًا (بتدرّج واضح من الفكرة البسيطة إلى معناها في المصدر)، واختم بسؤال قصير "
                "ولطيف تسأل فيه المستخدم أي كلمة أو جزئية محددة ما زالت غير واضحة لتوضيحها له "
                "مباشرةً من المصدر."
            )

    rule_lines.append(
        "- أجب باللغة العربية الواضحة (الفصحى الميسّرة افتراضيًا، أو العامية المصرية فقط إذا "
        "طلب المستخدم ذلك صراحةً)، حتى لو كان طلب التوضيح مكتوبًا بالإنجليزية."
    )
    rule_lines.append(
        "- التزم حصريًا بالمعلومات الموجودة في «المصادر المرفقة» دون إضافة أي معلومة أو آية "
        "من خارجها، وحافظ على أرقام التوثيق [1]، [2]."
    )
    style_rule = "\n".join(rule_lines)

    if len(recent_answers) > 1:
        prior_block = "\n\n".join(
            f"[محاولة سابقة {idx}]:\n{ans}"
            for idx, ans in enumerate(recent_answers, start=1)
        )
        prior_section = (
            f"الإجابات السابقة (يُمنع تكرار جملها أو صياغتها أو هيكلها):\n{prior_block}"
        )
    else:
        prior_text = recent_answers[0] if recent_answers else ""
        prior_section = f"الإجابة السابقة (لا تُكررها حرفيًا):\n{prior_text}"

    intro = (
        f"{style_rule}\n\n"
        f"السؤال الأصلي:\n{follow_up.previous_query.strip()}\n\n"
        f"{prior_section}\n\n"
        f"طلب التوضيح الحالي من المستخدم:\n{query.strip()}"
    )
    source_blocks = build_user_prompt("", sources).split("\nالمصادر المرفقة:", 1)[1]
    return f"{intro}\n\nالمصادر المرفقة:{source_blocks}"


def build_topical_followup_user_prompt(
    raw_query: str,
    previous_topic: str,
    sources: list[_GroupedSource],
) -> str:
    """Format a contextual topical follow-up while preserving strict Layer-2 abstention."""
    intro = (
        f"الموضوع الذي كان يتحدث عنه المستخدم سابقًا:\n{previous_topic.strip()}\n\n"
        f"سؤال المتابعة الحالي من المستخدم:\n{raw_query.strip()}\n\n"
        "ملاحظة صارمة: أجب عن «سؤال المتابعة الحالي» فقط إذا كانت «المصادر المرفقة» "
        "تجيب عنه بشكل مباشر وموثّق؛ وإذا لم تتناول المصادر هذه النقطة تحديدًا "
        'فاضبط status على "abstained".'
    )
    source_blocks = build_user_prompt("", sources).split("\nالمصادر المرفقة:", 1)[1]
    return f"{intro}\n\nالمصادر المرفقة:{source_blocks}"


def build_verse_retry_user_prompt(
    original_user_prompt: str,
    previous_answer: str,
    ungrounded_verses: list[str],
) -> str:
    """Build a single constrained retry prompt instructing removal of ungrounded verses."""
    verses_list = "، ".join(ungrounded_verses)
    return (
        f"{original_user_prompt}\n\n"
        "=== تصحيح إلزامي (محاولة واحدة) ===\n"
        f"إجابتك السابقة احتوت على شواهد كتابية غير موجودة في «المصادر المرفقة»: ({verses_list}).\n"
        f"إجابتك السابقة كانت:\n{previous_answer.strip()}\n\n"
        "أعد صياغة الإجابة الآن مع حذف هذه الشواهد غير الموجودة وأي معلومة غير مدعومة "
        "بالمصادر المرفقة تمامًا، واستشهد فقط بالآيات والشواهد الواردة حرفيًا داخل المصادر المرفقة "
        "مع الحفاظ على التوثيق [1]، [2]."
    )


def validate_and_remap_citations(
    *,
    status: str,
    answer: str,
    cited_source_ids: Any,
    sources: list[_GroupedSource],
) -> tuple[GenerationStatus, str, list[Citation]]:
    """Enforce strict citation integrity, contiguous numbering, and zero-citation downgrade."""
    valid_statuses: set[str] = {"answered", "abstained", "pastoral_referral"}
    clean_status: GenerationStatus = status if status in valid_statuses else "abstained"  # type: ignore[assignment]
    clean_answer = (answer or "").strip()

    if clean_status == "pastoral_referral":
        return "pastoral_referral", clean_answer or PASTORAL_REFERRAL_MESSAGE, []

    if clean_status == "abstained":
        return "abstained", clean_answer or ABSTENTION_MESSAGE, []

    # Normalize grouped inline citations like "[1, 2]" or "[1، 3]" into "[1][2]" so
    # every source index is validated, deduplicated, and remapped cleanly.
    clean_answer = re.sub(
        r"\[\s*(\d+(?:\s*[,،]\s*\d+)+)\s*\]",
        lambda m: "".join(f"[{n.strip()}]" for n in re.split(r"[,،]", m.group(1)) if n.strip()),
        clean_answer,
    )

    # status == "answered": verify every cited ID is within 1..len(sources).
    source_by_id = {src.source_id: src for src in sources}
    valid_ids_ordered: list[int] = []

    inline_ids = [int(m) for m in INLINE_CITATION_RE.findall(clean_answer)]
    for sid in inline_ids:
        if sid in source_by_id and sid not in valid_ids_ordered:
            valid_ids_ordered.append(sid)

    if isinstance(cited_source_ids, list):
        for item in cited_source_ids:
            if isinstance(item, bool):
                continue
            try:
                sid = int(item)
            except (TypeError, ValueError):
                continue
            if sid in source_by_id and sid not in valid_ids_ordered:
                valid_ids_ordered.append(sid)

    # Zero valid citations on an "answered" response -> safely downgrade to abstention.
    if not valid_ids_ordered or not clean_answer:
        return "abstained", ABSTENTION_MESSAGE, []

    # Remap cited source IDs contiguously to [1], [2], ... and strip out-of-range markers.
    remap = {old_id: new_idx for new_idx, old_id in enumerate(valid_ids_ordered, start=1)}

    def _replace_marker(match: re.Match[str]) -> str:
        old_id = int(match.group(1))
        new_idx = remap.get(old_id)
        return f"[{new_idx}]" if new_idx is not None else ""

    remapped_answer = INLINE_CITATION_RE.sub(_replace_marker, clean_answer)
    remapped_answer = re.sub(r"[ \t]{2,}", " ", remapped_answer)
    remapped_answer = re.sub(r"[ \t]+([،,؛.!؟])", r"\1", remapped_answer).strip()

    # If the model listed valid cited_source_ids in JSON but forgot inline markers,
    # append the verified citation tags cleanly at the end of the answer.
    if not INLINE_CITATION_RE.search(remapped_answer):
        tags = "".join(f"[{idx}]" for idx in range(1, len(valid_ids_ordered) + 1))
        remapped_answer = f"{remapped_answer} {tags}".strip()

    citations = [
        Citation(
            index=new_idx,
            doc_id=source_by_id[old_id].doc_id,
            chunk_ids=list(source_by_id[old_id].chunk_ids),
            question_title=source_by_id[old_id].question_title,
            book=source_by_id[old_id].book,
            section=source_by_id[old_id].section,
            references=list(source_by_id[old_id].references),
            url=source_by_id[old_id].url,
            author=source_by_id[old_id].author,
            book_title=source_by_id[old_id].book_title,
            chapter_title=source_by_id[old_id].chapter_title,
            source_type=source_by_id[old_id].source_type,
        )
        for old_id, new_idx in remap.items()
    ]
    return "answered", remapped_answer, citations


class GroundedGenerator:
    """End-to-end grounded Arabic QA pipeline with pastoral routing and two-layer abstention."""

    def __init__(
        self,
        *,
        retriever: RetrieverProtocol,
        llm_client: LLMClient,
        top_k: int = DEFAULT_TOP_K,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool | None = None,
        rerank_mode: RerankMode | None = None,
        temperature: float | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.top_k = top_k
        self.mode = mode
        self.use_reranker = use_reranker
        self.rerank_mode = rerank_mode
        self.temperature = temperature

    def _collect_grounding_texts(self, chunks: list[RetrievedChunk]) -> list[str]:
        """Collect expanded parent texts, child texts, and references for verse verification."""
        texts: list[str] = []
        seen: set[str] = set()
        for ch in chunks:
            for candidate in (ch.parent_text, ch.text_display, *ch.references):
                if candidate and candidate not in seen:
                    seen.add(candidate)
                    texts.append(candidate)
        return texts

    def _generate_and_verify(
        self,
        *,
        user_prompt: str,
        sources: list[_GroupedSource],
        used_chunks: list[RetrievedChunk],
        temperature: float | None = None,
    ) -> tuple[GenerationStatus, str, list[Citation], VerificationReport | None, float]:
        """Generate structured output, validate citations, and run verifier with max 1 retry."""
        effective_temp = self.temperature if temperature is None else temperature
        t_llm = time.perf_counter()
        raw_payload = self.llm_client.generate_structured(
            SYSTEM_PROMPT,
            user_prompt,
            ANSWER_RESPONSE_SCHEMA,
            temperature=effective_temp,
        )
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        status, clean_answer, citations = validate_and_remap_citations(
            status=str(raw_payload.get("status", "")),
            answer=str(raw_payload.get("answer", "")),
            cited_source_ids=raw_payload.get("cited_source_ids"),
            sources=sources,
        )
        if status != "answered":
            return status, clean_answer, citations, None, llm_ms

        grounding_texts = self._collect_grounding_texts(used_chunks)
        verified_answer, report = verify_answer(
            clean_answer,
            grounding_texts,
            strip_ungrounded=False,
            retried=False,
        )
        if report.passed or not report.ungrounded_verses:
            return status, verified_answer, citations, report, llm_ms

        # Option A: at most 1 constrained retry feeding back the exact ungrounded verses.
        retry_prompt = build_verse_retry_user_prompt(
            user_prompt,
            verified_answer,
            report.ungrounded_verses,
        )
        t_retry = time.perf_counter()
        retry_payload = self.llm_client.generate_structured(
            SYSTEM_PROMPT,
            retry_prompt,
            ANSWER_RESPONSE_SCHEMA,
            temperature=self.temperature,
        )
        llm_ms += (time.perf_counter() - t_retry) * 1000.0
        retry_status, retry_answer, retry_citations = validate_and_remap_citations(
            status=str(retry_payload.get("status", "")),
            answer=str(retry_payload.get("answer", "")),
            cited_source_ids=retry_payload.get("cited_source_ids"),
            sources=sources,
        )
        if retry_status != "answered":
            return retry_status, retry_answer, retry_citations, None, llm_ms

        # Fallback: strip any still-ungrounded verse and mark passed=False with warning.
        final_answer, final_report = verify_answer(
            retry_answer,
            grounding_texts,
            strip_ungrounded=True,
            retried=True,
        )
        return retry_status, final_answer, retry_citations, final_report, llm_ms

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
        use_reranker: bool | None = None,
        rerank_mode: RerankMode | None = None,
        topic: str | None = None,
        author: str | None = None,
        book_title: str | None = None,
        source_type: str | None = None,
        follow_up: FollowUpContext | None = None,
    ) -> GenerationResult:
        """Answer a query strictly from retrieved corpus chunks with verified citations."""
        t0 = time.perf_counter()
        cleaned_query = query.strip()
        model_label = f"{self.llm_client.provider}/{self.llm_client.model}"

        if not cleaned_query:
            return GenerationResult(
                query=query,
                answer=ABSTENTION_MESSAGE,
                status="abstained",
                citations=[],
                retrieval=None,
                model=model_label,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Layer 0: Personal pastoral / confession intent pre-check (before follow-up & retrieval).
        if is_pastoral_query(cleaned_query):
            return GenerationResult(
                query=query,
                answer=PASTORAL_REFERRAL_MESSAGE,
                status="pastoral_referral",
                citations=[],
                retrieval=None,
                model=model_label,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        has_answered_prev = (
            follow_up is not None
            and follow_up.previous_status == "answered"
            and bool(follow_up.chunks)
        )

        # Follow-up Path 1: Clarification / Simplification / Pushback (reuses verified chunks).
        if has_answered_prev and is_clarification_followup(cleaned_query):
            assert follow_up is not None
            next_level = follow_up.simplification_level + 1
            sources = deduplicate_sources(follow_up.chunks)
            user_prompt = build_followup_user_prompt(
                cleaned_query,
                follow_up,
                sources,
                simplification_level=next_level,
            )
            norm_q = normalize_arabic_search(cleaned_query)
            needs_rephrase_diversity = (
                next_level >= 2
                or requests_egyptian_colloquial(cleaned_query)
                or any(phrase in norm_q for phrase in PUSHBACK_CLARIFICATION_PHRASES)
            )
            clarify_temp = (
                max(self.temperature or DEFAULT_LLM_TEMPERATURE, 0.3)
                if needs_rephrase_diversity
                else self.temperature
            )
            status, clean_answer, citations, verification, llm_ms = self._generate_and_verify(
                user_prompt=user_prompt,
                sources=sources,
                used_chunks=follow_up.chunks,
                temperature=clarify_temp,
            )
            reused_retrieval = RetrievalResult(
                query=query,
                normalized_query=normalize_arabic_search(cleaned_query),
                mode="followup_reuse",
                reranked=False,
                rerank_mode="off",
                chunks=list(follow_up.chunks),
                is_confident=True,
                best_score=1.0,
                confidence_threshold=0.0,
                confidence_reason="reused_previous_verified_sources",
                best_dense_score=None,
                best_bm25_score=None,
                best_reranker_score=None,
                latency_ms=0.0,
                retrieval_ms=0.0,
                rerank_ms=0.0,
                topic_filter=topic.strip() if topic and topic.strip() else None,
                author_filter=author.strip() if author and author.strip() else None,
                book_title_filter=book_title.strip() if book_title and book_title.strip() else None,
                source_type_filter=(
                    source_type.strip() if source_type and source_type.strip() else None
                ),
            )
            return GenerationResult(
                query=query,
                answer=clean_answer,
                status=status,
                citations=citations,
                retrieval=reused_retrieval,
                model=model_label,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                llm_ms=llm_ms,
                is_followup=True,
                followup_type="clarification",
                simplification_level=next_level,
                verification=verification,
            )

        effective_top_k = self.top_k if top_k is None else top_k
        effective_mode: RetrievalMode = self.mode if mode is None else mode
        effective_rerank = self.use_reranker if use_reranker is None else use_reranker
        effective_rerank_mode = self.rerank_mode if rerank_mode is None else rerank_mode

        # Follow-up Path 2: Elliptical topical follow-up (deterministic query anchoring).
        followup_type: FollowUpType = "none"
        search_query = cleaned_query
        prev_topic = ""
        if has_answered_prev and is_topical_followup(cleaned_query):
            assert follow_up is not None
            prev_topic = (
                follow_up.previous_question_title.strip()
                or follow_up.chunks[0].question_title.strip()
                or follow_up.previous_query.strip()
            )
            if prev_topic:
                followup_type = "topical"
                search_query = f"{prev_topic} — {cleaned_query}"

        search_kwargs: dict[str, Any] = {
            "top_k": effective_top_k,
            "mode": effective_mode,
            "use_reranker": effective_rerank,
            "rerank_mode": effective_rerank_mode,
        }
        if topic is not None:
            search_kwargs["topic"] = topic
        if author is not None:
            search_kwargs["author"] = author
        if book_title is not None:
            search_kwargs["book_title"] = book_title
        if source_type is not None:
            search_kwargs["source_type"] = source_type
        retrieval = self.retriever.search(search_query, **search_kwargs)

        # Layer 1: Deterministic confidence short-circuit (zero LLM cost, zero hallucination).
        if not retrieval.is_confident or not retrieval.chunks:
            return GenerationResult(
                query=query,
                answer=ABSTENTION_MESSAGE,
                status="abstained",
                citations=[],
                retrieval=retrieval,
                model=model_label,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_followup=followup_type != "none",
                followup_type=followup_type,
                simplification_level=0,
                verification=None,
            )

        # Layer 2: Grounded structured LLM generation + strict citation & post-verifier checks.
        sources = deduplicate_sources(retrieval.chunks)
        if followup_type == "topical" and prev_topic:
            user_prompt = build_topical_followup_user_prompt(cleaned_query, prev_topic, sources)
        else:
            user_prompt = build_user_prompt(cleaned_query, sources)

        status, clean_answer, citations, verification, llm_ms = self._generate_and_verify(
            user_prompt=user_prompt,
            sources=sources,
            used_chunks=retrieval.chunks,
        )

        return GenerationResult(
            query=query,
            answer=clean_answer,
            status=status,
            citations=citations,
            retrieval=retrieval,
            model=model_label,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            llm_ms=llm_ms,
            is_followup=followup_type != "none",
            followup_type=followup_type,
            simplification_level=0,
            verification=verification,
        )


def print_generation_result(result: GenerationResult) -> None:
    """Print a readable UTF-8 diagnostic report of the generated answer and citations."""
    print("=" * 84)
    print(f"Query   : {result.query}")
    print(
        f"Status  : {result.status} | Model: {result.model} | "
        f"Citations: {len(result.citations)} | Latency: {result.latency_ms:.1f} ms"
    )
    if result.retrieval is not None:
        gate = "CONFIDENT" if result.retrieval.is_confident else "ABSTAIN"
        print(
            f"Retr    : mode={result.retrieval.mode} | gate={gate} "
            f"({result.retrieval.confidence_reason}) | "
            f"dense={result.retrieval.best_dense_score} | "
            f"bm25={result.retrieval.best_bm25_score}"
        )
    else:
        print("Retr    : skipped (pre-retrieval routing)")
    print("-" * 84)
    print(result.render_full_answer())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the grounded Arabic Coptic Creed RAG generator from CLI.",
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Arabic user question to answer.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="Path to preprocessed corpus.jsonl (default: data/processed/corpus.jsonl).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Persistent ChromaDB directory (default: chroma_db).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--mode",
        choices=("bm25", "dense", "hybrid"),
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Shorthand for --rerank-mode always.",
    )
    parser.add_argument(
        "--rerank-mode",
        choices=("off", "auto", "always"),
        default=None,
        help="Cross-encoder reranking policy: 'off', 'auto' (gray-zone), or 'always'.",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=DEFAULT_RERANKER_MODEL,
        help=f"CrossEncoder reranker model name (default: {DEFAULT_RERANKER_MODEL}).",
    )
    parser.add_argument(
        "--dense-threshold",
        type=float,
        default=DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
        help=(
            "Dense cosine confidence threshold "
            f"(default: {DEFAULT_DENSE_CONFIDENCE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider override (default: LLM_PROVIDER from .env or 'gemini').",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model override (default: LLM_MODEL from .env or 'gemini-2.5-flash').",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="LLM temperature override (default: LLM_TEMPERATURE from .env or 0.1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    llm_client = create_llm_client(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
    )
    effective_rerank_mode: RerankMode = (
        args.rerank_mode
        if args.rerank_mode is not None
        else ("always" if args.rerank else "off")
    )
    retriever = HybridRetriever(
        corpus_path=args.corpus,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        reranker_model=args.reranker_model,
        rerank_mode=effective_rerank_mode,
        dense_confidence_threshold=args.dense_threshold,
    )
    generator = GroundedGenerator(
        retriever=retriever,
        llm_client=llm_client,
        top_k=args.top_k,
        mode=args.mode,
        rerank_mode=effective_rerank_mode,
    )
    result = generator.answer(args.query)
    print_generation_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
