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

DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LLM_TEMPERATURE = 0.1
DEFAULT_GEMINI_USE_VERTEX = "auto"

GenerationStatus = Literal["answered", "abstained", "pastoral_referral"]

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
    "2. اكتب إجابتك دائمًا بلغة عربية فصحى ميسّرة ودافئة وواضحة، "
    "حتى لو كان سؤال المستخدم بالعامية المصرية.\n"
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
    re.compile(r"(?:^|\s)(?:انا|عندي|بقالي|وقعت|عملت|ارتكبت|غلطت|اخطات)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:خايف|خايفه|مكسوف|مكسوفه|حاسس|حاسه|محبط|مكتيب)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:مراتي|زوجتي|جوزي|زوجي|خطيبي|خطيبتي)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:تنصحني|ساعدني|اعمل ايه|اتصرف ازاي|ماذا افعل)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:مش قادر|مش قادره|لا استطيع|هل ربنا هيسامحني|هل الله يسامحني)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:حياتي الروحيه|مع ابونا|اقول لابونا|لأب اعترافي|لاب اعترافي)(?:\s|$)"),
)

PASTORAL_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\s)(?:خطيه|خطايا|ذنب|ذنوب|غلطت|اخطات|ادمان)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:اعترف|الاعتراف|اعتراف|ابونا|اب الاعتراف)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:اتناول|التناول|اتوب|توبه|يسامحني|هيسامحني|يغفر لي)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:طلاق|الطلاق|خيانه|زوجيه|اكتياب|انتحار|ياس|تانيب ضمير)(?:\s|$)"),
    re.compile(r"(?:^|\s)(?:حياتي الروحيه|فتور روحي|علاقتي بربنا)(?:\s|$)"),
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

# Referential clarification/simplification follow-up phrases (normalized Arabic).
MAX_FOLLOWUP_WORDS = 12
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
    "بسطها",
    "بسطلي",
    "بسط لي",
    "بسط الاجابه",
    "ممكن تبسطها",
    "تبسطلي",
    "تبسط الاجابه",
    "بشكل ابسط",
    "بطريقه ابسط",
    "ابسط من كده",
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
    "يعني ايه ده",
    "يعني ايه الكلام ده",
    "يعني ايه بالظبط",
    "ايه معني الكلام ده",
    "ايه معني ده",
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
    """Verified citation mapped from a deduplicated corpus Q&A document."""

    index: int
    doc_id: str
    chunk_ids: list[str]
    question_title: str
    book: str
    section: str
    references: list[str]
    url: str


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
    excerpts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FollowUpContext:
    """Previous answered turn context reused for grounded clarification follow-ups."""

    previous_query: str
    previous_answer: str
    previous_status: GenerationStatus
    chunks: list[RetrievedChunk]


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
    is_followup: bool = False

    def render_sources_block(self) -> str:
        """Format the ``المصادر:`` block listing only cited unique sources."""
        if not self.citations:
            return ""
        lines = ["المصادر:"]
        for cite in self.citations:
            parts = [f"[{cite.index}] {cite.question_title}"]
            if cite.book:
                parts.append(f"— {cite.book}")
            line = " ".join(parts)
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


def is_clarification_followup(query: str) -> bool:
    """Detect short clarification/simplification follow-ups referring to the last answer.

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

    return False


def deduplicate_sources(chunks: list[RetrievedChunk]) -> list[_GroupedSource]:
    """Group retrieved chunks by unique ``doc_id``/``url`` in order of first appearance."""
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
            )
            by_key[key] = source
            grouped.append(source)
            ordered_chunks_by_key[key] = []
        ordered_chunks_by_key[key].append(chunk)

    for key, source in by_key.items():
        # Order chunks from the same Q&A sequentially by chunk_index for coherent reading.
        doc_chunks = sorted(ordered_chunks_by_key[key], key=lambda c: c.chunk_index)
        source.chunk_ids = [c.chunk_id for c in doc_chunks]
        source.excerpts = [c.text_display for c in doc_chunks]

    return grouped


def build_user_prompt(query: str, sources: list[_GroupedSource]) -> str:
    """Format the user question and numbered unique sources for grounded generation."""
    blocks: list[str] = [f"سؤال المستخدم:\n{query.strip()}", "\nالمصادر المرفقة:"]
    for src in sources:
        header_lines = [
            f"[المصدر {src.source_id}]",
            f"العنوان: {src.question_title}",
        ]
        if src.book or src.section:
            book_section = " — ".join(part for part in (src.book, src.section) if part)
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
) -> str:
    """Format a grounded clarification follow-up reusing the previous turn's verified sources."""
    intro = (
        "المستخدم يطلب توضيحًا أو تبسيطًا للإجابة السابقة.\n"
        "أعد شرح الفكرة بلغة عربية فصحى أبسط وأوضح (يمكنك استخدام نقاط قصيرة) "
        "اعتمادًا حصريًا على «المصادر المرفقة» أدناه فقط، مع الحفاظ على أرقام التوثيق [1]، [2] "
        "وعدم إضافة أي معلومة أو آية أو تشبيه من خارج المصادر المرفقة.\n\n"
        f"السؤال السابق:\n{follow_up.previous_query.strip()}\n\n"
        f"الإجابة السابقة:\n{follow_up.previous_answer.strip()}\n\n"
        f"طلب التوضيح الحالي من المستخدم:\n{query.strip()}"
    )
    source_blocks = build_user_prompt("", sources).split("\nالمصادر المرفقة:", 1)[1]
    return f"{intro}\n\nالمصادر المرفقة:{source_blocks}"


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

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
        use_reranker: bool | None = None,
        rerank_mode: RerankMode | None = None,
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

        # Grounded follow-up reuse: ONLY when immediately preceding turn was answered with chunks.
        if (
            follow_up is not None
            and follow_up.previous_status == "answered"
            and follow_up.chunks
            and is_clarification_followup(cleaned_query)
        ):
            sources = deduplicate_sources(follow_up.chunks)
            user_prompt = build_followup_user_prompt(cleaned_query, follow_up, sources)
            raw_payload = self.llm_client.generate_structured(
                SYSTEM_PROMPT,
                user_prompt,
                ANSWER_RESPONSE_SCHEMA,
                temperature=self.temperature,
            )
            status, clean_answer, citations = validate_and_remap_citations(
                status=str(raw_payload.get("status", "")),
                answer=str(raw_payload.get("answer", "")),
                cited_source_ids=raw_payload.get("cited_source_ids"),
                sources=sources,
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
            )
            return GenerationResult(
                query=query,
                answer=clean_answer,
                status=status,
                citations=citations,
                retrieval=reused_retrieval,
                model=model_label,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                is_followup=True,
            )

        effective_top_k = self.top_k if top_k is None else top_k
        effective_mode: RetrievalMode = self.mode if mode is None else mode
        effective_rerank = self.use_reranker if use_reranker is None else use_reranker
        effective_rerank_mode = self.rerank_mode if rerank_mode is None else rerank_mode

        retrieval = self.retriever.search(
            cleaned_query,
            top_k=effective_top_k,
            mode=effective_mode,
            use_reranker=effective_rerank,
            rerank_mode=effective_rerank_mode,
        )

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
            )

        # Layer 2: Grounded structured LLM generation + strict citation validation.
        sources = deduplicate_sources(retrieval.chunks)
        user_prompt = build_user_prompt(cleaned_query, sources)
        raw_payload = self.llm_client.generate_structured(
            SYSTEM_PROMPT,
            user_prompt,
            ANSWER_RESPONSE_SCHEMA,
            temperature=self.temperature,
        )

        status, clean_answer, citations = validate_and_remap_citations(
            status=str(raw_payload.get("status", "")),
            answer=str(raw_payload.get("answer", "")),
            cited_source_ids=raw_payload.get("cited_source_ids"),
            sources=sources,
        )

        return GenerationResult(
            query=query,
            answer=clean_answer,
            status=status,
            citations=citations,
            retrieval=retrieval,
            model=model_label,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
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
