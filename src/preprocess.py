"""Arabic dual-text cleaning and Q&A-aware chunking for the Coptic Creed RAG corpus.

Reads structured raw Q&A entries from ``data/raw/extracted.jsonl``, produces clean
``text_display`` (preserving diacritics, punctuation, and Bible citations) and
normalized ``text_search`` (for Arabic BM25/hybrid retrieval), chunks long answers
on paragraph boundaries with light sentence overlap, and writes
``data/processed/corpus.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

DEFAULT_INPUT_PATH = Path("data/raw/extracted.jsonl")
DEFAULT_OUTPUT_PATH = Path("data/processed/corpus.jsonl")
DEFAULT_PARENTS_PATH = Path("data/processed/parents.jsonl")
CORPUS_SCHEMA_VERSION = "2.0"

DEFAULT_MAX_WORDS = 350
DEFAULT_SOFT_MAX_WORDS = 400
DEFAULT_OVERLAP_MIN_WORDS = 35
DEFAULT_OVERLAP_MAX_WORDS = 50
MIN_TAIL_CHUNK_WORDS = 30
MAX_PART1_QUESTION_WORDS = 160

# Parent-Child sizing defaults for long book chapters (source_type="book" / long book_qa).
DEFAULT_CHILD_MAX_WORDS = 220
DEFAULT_CHILD_SOFT_MAX_WORDS = 260
DEFAULT_CHILD_OVERLAP_MIN_WORDS = 25
DEFAULT_CHILD_OVERLAP_MAX_WORDS = 40
DEFAULT_PARENT_MAX_WORDS = 520
DEFAULT_PARENT_SOFT_MAX_WORDS = 600

TOPIC_TRINITY = "الثالوث واللاهوت"
TOPIC_INCARNATION = "التجسد ولاهوت المسيح"
TOPIC_REDEMPTION = "الفداء والصليب والقيامة"
TOPIC_SACRAMENTS = "الأسرار السبعة والكهنوت"
TOPIC_DENOMINATIONS = "الطوائف والانشقاقات"
TOPIC_TRADITION = "الشفاعة والتقليد والأبدية"
TOPIC_APOLOGETICS = "الدفاعيات وحوار الأديان"
TOPIC_GENERAL = "عقيدة عامة"

VALID_TOPICS: tuple[str, ...] = (
    TOPIC_TRINITY,
    TOPIC_INCARNATION,
    TOPIC_REDEMPTION,
    TOPIC_SACRAMENTS,
    TOPIC_DENOMINATIONS,
    TOPIC_TRADITION,
    TOPIC_APOLOGETICS,
    TOPIC_GENERAL,
)

# Deterministic keyword-priority rules applied to normalized Arabic text.
TOPIC_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        TOPIC_SACRAMENTS,
        (
            "اسرار الكنيسه",
            "الاسرار السبعه",
            "سر المعموديه",
            "المعموديه",
            "معموديه الاطفال",
            "معموديه النساء",
            "سر الميرون",
            "الميرون",
            "سر التناول",
            "الافخارستيا",
            "سر التوبه والاعتراف",
            "سر الاعتراف",
            "سر مسحه المرضي",
            "مسحه المرضي",
            "سر الزيجه",
            "الزواج هو سرا مقدسا",
            "كرامه الزواج",
            "سر الكهنوت",
            "درجات الكهنوت",
            "رتب الاكليروس",
            "الكهنوت",
            "المذبح في الكنيسه",
        ),
    ),
    (
        TOPIC_DENOMINATIONS,
        (
            "الطوايف المسيحيه",
            "طايفه الكاثوليك",
            "طايفه البروتستانت",
            "انفصال المذاهب",
            "نشاه الطوايف",
            "الارثوذكسيه الكاثوليكيه البروتستانتيه",
            "الكنيسه القبطيه الارثوذكسيه",
            "الخمسينيين",
            "الخمسينيون",
            "الحكم الالفي",
            "الادفنتست",
            "اتبع اي عقيده او طايفه",
            "العقيده الارثوذكسيه",
            "الوحده علي حساب العقيده",
            "الاقتناع بالعقيده الارثوذكسيه",
        ),
    ),
    (
        TOPIC_TRADITION,
        (
            "شفاعه القديسين",
            "التشفع بالقديسين",
            "الشفاعه التوسليه",
            "الشفاعه الكفاريه",
            "الصور في المسيحي",
            "تعبدون الصور",
            "الايقونات",
            "التقليد الكنسي",
            "بدعه المطهر",
            "المطهر",
            "ارواح البشر بعد الموت",
            "عذاب للاشرار",
            "الجحيم والعذاب",
            "سقوط الملايكه",
            "موت الشيطان",
            "عباده الشيطان",
            "يتزوج الشيطان",
        ),
    ),
    (
        TOPIC_APOLOGETICS,
        (
            "القران",
            "الاسلام",
            "رسول الاسلام",
            "محمد رسول",
            "نبوه محمد",
            "روايه عزازيل",
            "عزازيل",
            "الالحاد",
            "حريه الاديان",
            "الاديان الاخري",
            "كفره",
            "ارهابي",
            "الايمان المسيحي",
            "صحه الايمان المسيحي",
            "قصيده اعباد المسيح",
            "ابن الجوزيه",
            "اليهود ولا النصاري",
            "عدد تابعيه",
            "بطش بشر",
            "ترك المسيحيه",
            "اتخذ الرحمن ولدا",
        ),
    ),
    (
        TOPIC_REDEMPTION,
        (
            "الصليب",
            "الصلب",
            "صلب يهوذا",
            "شبه لهم",
            "الفداء",
            "كفاره",
            "الخطيه الجديه",
            "خطيه ادم",
            "وراثه الخطيه",
            "رفع العقوبه",
            "عقاب الخطيه",
            "يموت عن العالم",
            "يموت الله",
            "موت الله",
            "مات المسيح",
            "موت المسيح",
            "قيامه المسيح",
            "الخلاص في المفهوم المسيحي",
            "الخلاص ومحو العقوبه",
            "بعد الخلاص",
            "يغفر لادم",
            "ما زالوا يخطيون",
            "الالام تليق بالله",
        ),
    ),
    (
        TOPIC_TRINITY,
        (
            "التثليث",
            "الثالوث",
            "الاقانيم",
            "اقنوم",
            "الروح القدس",
            "الباركليت",
            "باركليط",
            "التجديف علي الروح",
            "وحدانيه الله",
            "مشركون بالله",
            "شركا بالله",
            "لا تقولوا ثلاثه",
            "ثلاثه انما الله واحد",
            "الله لم يره احد",
            "كيف راوا الله",
        ),
    ),
    (
        TOPIC_INCARNATION,
        (
            "التجسد",
            "تجسد",
            "لاهوت المسيح",
            "اللاهوت والناسوت",
            "ابن الله",
            "بنوه المسيح",
            "ابن الانسان",
            "لماذا تدعوني صالحا",
            "ابي اعظم مني",
            "صعود المسيح",
            "معجزات المسيح",
            "اقامه المسيح للموتي",
            "قبل ان يكون ابراهيم",
            "المسيح يصلي",
            "يجوع ويعطش",
            "يموت يعطش يتعب",
            "انسان ام اله",
            "خلق ادم وولاده المسيح",
            "خيانه اليهود",
            "لا تلمسيني",
            "دفع الي",
            "الله غير المحدود",
            "اللامحدود والمحدود",
            "احتاج المسيح للمعموديه",
        ),
    ),
)

# Unicode ranges for Arabic diacritics (tashkeel + Quranic annotation marks) and kashida.
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
KASHIDA_AND_ZERO_WIDTH_RE = re.compile(r"[\u0640\u200B-\u200F\uFEFF]")

# Normalization map shared between corpus indexing and Phase 2 query preprocessing.
ARABIC_SEARCH_TRANS = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)

# Replace punctuation, brackets, underscores, and symbols with spaces in text_search.
SEARCH_NON_WORD_RE = re.compile(r"[^\w\s]|_")

# Surgical regexes for recurring St-Takla.org inline editorial plugs.
# Designed strictly to remove self-promotional site plugs without touching
# adjacent theological prose or legitimate church attributions.
SITE_PLUG_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Parenthetical plugs: "(ستجد النص الكامل للكتاب المقدس هنا في موقع الأنبا تكلا)."
    re.compile(
        r"(?:"
        r"(?<=[.؟!])[ \t]*\(\s*(?:ستجد|اقرأ|انظر)[^()]{0,140}موقع الأنبا تكلا[^()]{0,80}\)[ \t]*\.?"
        r"|"
        r"[ \t]*\(\s*(?:ستجد|اقرأ|انظر)[^()]{0,140}موقع الأنبا تكلا[^()]{0,80}\)"
        r")"
    ),
    # Inline clause plugs: "، كما ذكرنا أيضًا هنا في موقع الأنبا تكلا هيمانوت في أقسام أخرى"
    re.compile(
        r"[،,]?[ \t]*كما[ \t]+(?:سبق[ \t]+و)?(?:ذكرنا|أوضحنا)"
        r"(?:[ \t]+(?:أيضًا|ايضا|أيضا))?"
        r"(?:[ \t]+في[ \t]+(?:مقالات|أسئلة|أقسام)[ \t]+أخرى)?"
        r"(?:[ \t]+من[ \t]+هذا[ \t]+القسم)?"
        r"[ \t]*(?:هنا[ \t]+)?(?:في[ \t]+|ب)موقع الأنبا تكلا[ \t]*(?:هيمانوت)?"
        r"(?:[ \t]+في[ \t]+(?:أقسام|مقالات|أسئلة)[ \t]+أخرى)?"
        r"(?:[ \t]*[،,])?"
    ),
    # Inline clause plugs: "، واقرأ مقالًا آخر عن هذا الموضوع هنا في موقع الأنبا تكلا..."
    re.compile(
        r"[،,]?[ \t]*و?(?:اقرأ|انظر)[ \t]+مقال(?:ًا|ا)[ \t]+آخر(?:ًا|ا)?"
        r"[ \t]+عن[ \t]+هذا[ \t]+الموضوع"
        r"[ \t]+هنا[ \t]+في[ \t]+موقع الأنبا تكلا[ \t]*(?:هيمانوت)?"
        r"(?:[ \t]+في[ \t]+قسم[ \t]+الأسئلة[ \t]+والمقالات)?"
    ),
    # Standalone trailing navigation sentences pointing back to other site sections.
    re.compile(
        r"(?:^|[ \t]+)ويوجد قسم[ \t]+[^.!؟\n]{0,120}هنا في موقع الأنبا تكلا[ \t]*(?:هيمانوت)?\.?",
        re.MULTILINE,
    ),
    re.compile(
        r"(?:^|[ \t]+)أما بخصوص[^.!؟\n]{0,80}فنرجو أن تعود لقائمة الأسئلة"
        r"[ \t]+هنا في موقع الأنبا تكلا[ \t]*(?:هيمانوت)?[^.!؟\n]{0,60}\.?",
        re.MULTILINE,
    ),
    # Inline parenthetical / dashed Bible-text plugs:
    # "(نص الإنجيل موجود هنا بموقع الأنبا تكلا)" / "– نص الكتاب المقدس كاملًا هنا بموقع الأنبا تكلا"
    re.compile(
        r"[ \t]*\(\s*نص[ \t]+(?:الإنجيل|الكتاب المقدس)[^()]{0,60}موقع الأنبا تكلا[^()]{0,40}\)"
    ),
    re.compile(
        r"[ \t]*[–—\-][ \t]*نص[ \t]+(?:الإنجيل|الكتاب المقدس)"
        r"[^.\n؟!]{0,60}موقع الأنبا تكلا[ \t]*(?:هيمانوت)?\.?"
    ),
    # Inline cross-section plugs mentioning other St-Takla sections.
    re.compile(
        r"[،,]?[ \t]*وقد[ \t]+تحدثنا[ \t]+عن[ \t]+هذا[ \t]+الموضوع"
        r"[ \t]+هنا[ \t]+في[ \t]+موقع الأنبا تكلا[ \t]*(?:هيمانوت)?"
        r"(?:[ \t]+في[ \t]+(?:أقسام|مقالات|أسئلة)[ \t]+أخرى)?"
    ),
    # Trailing site attribution footnote line: "(*) المصدر: من مقالات وأبحاث موقع الأنبا تكلا..."
    re.compile(
        r"^[ \t]*(?:\*\s*مرجع\s*:\s*)?\(\*\)[ \t]*(?:ال)?مصدر\s*:[ \t]*"
        r"من مقالات وأبحاث موقع الأنبا تكلا[ \t]*(?:هيمانوت)?[^\n]*$",
        re.MULTILINE,
    ),
)

# Sentence boundary splitter for Arabic and Latin punctuation.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟])\s+(?=[^\s])")


@dataclass
class ParentPassage:
    """Rich deduplicated parent passage stored in ``data/processed/parents.jsonl``."""

    parent_id: str
    doc_id: str
    parent_index: int
    total_parents: int
    source_type: str
    book_id: str
    book_title: str
    chapter_title: str
    author: str | None
    topic: str
    url: str
    references: list[str]
    word_count: int
    text_display: str


@dataclass
class CorpusChunk:
    """Single preprocessed searchable child chunk written to ``data/processed/corpus.jsonl``."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    total_chunks: int
    url: str
    book: str
    section: str
    topic: str
    author: str | None
    question_number: int | None
    question_title: str
    references: list[str]
    word_count: int
    text_display: str
    text_search: str
    parent_id: str = ""
    source_type: str = "faq"
    book_id: str = "st_takla_faq_theology"
    book_title: str = ""
    chapter_title: str = ""
    content_hash: str = ""


def configure_stdio_utf8() -> None:
    """Ensure Arabic text prints cleanly in Windows PowerShell 5.1."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


def strip_site_plugs(text: str) -> str:
    """Surgically strip recurring St-Takla inline editorial plugs from text."""
    cleaned = text
    for pattern in SITE_PLUG_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    # Fix accidental spaces left directly before closing punctuation after removal.
    cleaned = re.sub(r"[ \t]+([،,؛])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def clean_display_text(text: str) -> str:
    """Clean text for human/LLM display: strip plugs, kashida, and messy whitespace.

    Preserves Arabic diacritics, punctuation, and inline Bible verse citations.
    """
    if not text:
        return ""
    cleaned = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = KASHIDA_AND_ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = strip_site_plugs(cleaned)

    paragraphs: list[str] = []
    for raw_para in re.split(r"\n{2,}", cleaned):
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in raw_para.split("\n")]
        para = "\n".join(line for line in lines if line)
        if para:
            paragraphs.append(para)

    return "\n\n".join(paragraphs).strip()


def normalize_arabic_search(text: str) -> str:
    """Normalize Arabic text for search/BM25 indexing and query preprocessing.

    Rules:
    - Strip Arabic diacritics/tashkeel and kashida.
    - Normalize Alef variants (أ/إ/آ/ٱ -> ا), Alif Maqsura (ى -> ي),
      Ta Marbuta (ة -> ه), and Hamza carriers (ؤ -> و, ئ -> ي).
    - Normalize Arabic-Indic digits (٠-٩ -> 0-9).
    - Replace punctuation and brackets with spaces and lowercase Latin letters.
    """
    if not text:
        return ""
    normalized = KASHIDA_AND_ZERO_WIDTH_RE.sub("", text)
    normalized = ARABIC_DIACRITICS_RE.sub("", normalized)
    normalized = normalized.translate(ARABIC_SEARCH_TRANS)
    normalized = SEARCH_NON_WORD_RE.sub(" ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()
    return normalized


def classify_topic(
    question_title: str,
    question_text: str = "",
    answer_text: str = "",
) -> str:
    """Deterministically assign a canonical Arabic doctrinal topic to a Q&A record."""
    t_norm = normalize_arabic_search(question_title)
    q_norm = normalize_arabic_search(question_text)
    a_head = normalize_arabic_search(" ".join(answer_text.split()[:150]))

    # High-precision disambiguation for overlapping title phrases.
    if "احتاج المسيح للمعموديه" in t_norm or "تعمد من يوحنا المعمدان" in q_norm:
        return TOPIC_INCARNATION
    if "رسم الثالوث" in t_norm:
        return TOPIC_TRINITY
    if "صلب يهوذا" in t_norm or "شبه لهم" in t_norm:
        return TOPIC_REDEMPTION
    if "الصليب هل نكرمه" in t_norm:
        return TOPIC_REDEMPTION
    if "وحدانيه الله هي عقيده" in t_norm or "لا تقولوا ثلاثه" in t_norm:
        return TOPIC_TRINITY
    if "محمد رسول الاسلام هو الروح القدس" in t_norm:
        return TOPIC_APOLOGETICS

    scores: dict[str, float] = {topic: 0.0 for topic, _ in TOPIC_KEYWORD_RULES}
    for topic, keywords in TOPIC_KEYWORD_RULES:
        for kw in keywords:
            if kw in t_norm:
                scores[topic] += 4.0
            if kw in q_norm:
                scores[topic] += 1.5
            if kw in a_head:
                scores[topic] += 0.3

    best_topic, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score < 1.5:
        return TOPIC_GENERAL
    return best_topic


def count_words(text: str) -> int:
    """Count whitespace-delimited words."""
    return len(text.split())


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences on ``.``, ``؟``, ``!``, or line breaks."""
    sentences: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for part in SENTENCE_SPLIT_RE.split(line):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def split_oversized_paragraph(
    paragraph: str,
    max_words: int = DEFAULT_MAX_WORDS,
    soft_max_words: int = DEFAULT_SOFT_MAX_WORDS,
) -> list[str]:
    """Keep paragraphs <= ``soft_max_words`` intact; split larger ones on sentence boundaries."""
    if count_words(paragraph) <= soft_max_words:
        return [paragraph]

    sentences = split_sentences(paragraph)
    if len(sentences) <= 1:
        # Fallback if a single sentence itself exceeds soft_max_words.
        words = paragraph.split()
        return [
            " ".join(words[i : i + max_words])
            for i in range(0, len(words), max_words)
        ]

    parts: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = count_words(sent)
        if sent_words > soft_max_words:
            if current:
                parts.append(" ".join(current))
                current = []
                current_words = 0
            words = sent.split()
            for i in range(0, len(words), max_words):
                parts.append(" ".join(words[i : i + max_words]))
            continue

        if current and current_words + sent_words > max_words:
            parts.append(" ".join(current))
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        parts.append(" ".join(current))

    return parts


def extract_trailing_overlap(
    paragraphs: list[str],
    min_words: int = DEFAULT_OVERLAP_MIN_WORDS,
    max_words: int = DEFAULT_OVERLAP_MAX_WORDS,
) -> str:
    """Extract ~1–2 trailing sentences (~35–50 words) for smooth chunk overlap."""
    sentences: list[str] = []
    for para in paragraphs[-2:]:
        sentences.extend(split_sentences(para))

    if not sentences:
        return ""

    selected: list[str] = []
    selected_words = 0
    hard_cap = max_words + 15

    for sent in reversed(sentences):
        sent_words = count_words(sent)
        if not selected:
            if sent_words > hard_cap:
                # Trim an unusually long final sentence cleanly to the last ~max_words words.
                words = sent.split()
                return " ".join(words[-max_words:])
            selected.append(sent)
            selected_words = sent_words
            if selected_words >= min_words:
                break
        else:
            if len(selected) >= 2:
                break
            if selected_words + sent_words <= hard_cap:
                selected.append(sent)
                selected_words += sent_words
                if selected_words >= min_words:
                    break
            else:
                break

    return " ".join(reversed(selected)).strip()


def _build_part1_header(
    title: str,
    question_text: str,
    *,
    max_question_words: int | None = None,
) -> str:
    """Build the clean header for single-chunk records and Part 1 of split records."""
    if question_text and question_text != title:
        q_display = question_text
        if max_question_words is not None and count_words(q_display) > max_question_words:
            q_display = " ".join(q_display.split()[:max_question_words]).rstrip("،؛:.") + "..."
        return f"{title}\nالسؤال: {q_display}"
    return title or question_text


def compute_chunk_content_hash(
    *,
    text_display: str,
    topic: str,
    author: str | None,
    book_title: str,
    chapter_title: str,
    source_type: str,
    parent_id: str,
    schema_version: str = CORPUS_SCHEMA_VERSION,
) -> str:
    """Compute a stable SHA-256 content hash for incremental ChromaDB indexing."""
    payload = "|".join(
        [
            schema_version,
            source_type,
            parent_id,
            topic,
            author or "",
            book_title,
            chapter_title,
            text_display,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _pack_units_into_groups(
    units: list[str],
    *,
    first_header_words: int,
    repeat_header_words: int,
    max_words: int,
    soft_max_words: int,
    overlap_max_words: int,
    min_limit: int = 100,
) -> list[list[str]]:
    """Pack paragraph units into groups honoring header + overlap word budgets."""
    grouped: list[list[str]] = []
    current_group: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = count_words(unit)
        is_first = len(grouped) == 0
        header_words = first_header_words if is_first else repeat_header_words
        overlap_budget = 0 if is_first else overlap_max_words
        effective_limit = max(max_words - header_words - overlap_budget, min_limit)

        if not current_group:
            current_group = [unit]
            current_words = unit_words
        elif current_words + unit_words <= effective_limit or (
            current_words < MIN_TAIL_CHUNK_WORDS
            and header_words + overlap_budget + current_words + unit_words <= soft_max_words
        ):
            current_group.append(unit)
            current_words += unit_words
        else:
            grouped.append(current_group)
            current_group = [unit]
            current_words = unit_words

    if current_group:
        if (
            grouped
            and current_words < MIN_TAIL_CHUNK_WORDS
            and sum(count_words(p) for p in grouped[-1])
            + current_words
            + repeat_header_words
            + overlap_max_words
            <= soft_max_words
        ):
            grouped[-1].extend(current_group)
        else:
            grouped.append(current_group)

    return grouped


def _build_book_parent_child_chunks(
    *,
    doc_id: str,
    url: str,
    book: str,
    book_id: str,
    book_title: str,
    chapter_title: str,
    section: str,
    topic: str,
    author_clean: str | None,
    question_number: int | None,
    title: str,
    question_text: str,
    answer_text: str,
    references: list[str],
    source_type: str,
    child_max_words: int = DEFAULT_CHILD_MAX_WORDS,
    child_soft_max_words: int = DEFAULT_CHILD_SOFT_MAX_WORDS,
    parent_max_words: int = DEFAULT_PARENT_MAX_WORDS,
    parent_soft_max_words: int = DEFAULT_PARENT_SOFT_MAX_WORDS,
) -> tuple[list[CorpusChunk], list[ParentPassage]]:
    """Build focused child chunks (~180-240w) linked to rich parent passages (~450-600w)."""
    header = (
        f"{book_title} — {chapter_title}"
        if book_title and chapter_title and book_title != chapter_title
        else (chapter_title or title or book_title)
    )
    if source_type == "book_qa" and question_text and question_text != title:
        first_header = _build_part1_header(
            header,
            question_text,
            max_question_words=MAX_PART1_QUESTION_WORDS,
        )
    else:
        first_header = header

    raw_paragraphs = [p.strip() for p in answer_text.split("\n\n") if p.strip()]
    if not raw_paragraphs:
        raw_paragraphs = [answer_text.strip()] if answer_text.strip() else []

    # 1. Split only oversized paragraphs exceeding parent_soft_max_words (600w) into parent units.
    parent_units: list[str] = []
    for para in raw_paragraphs:
        parent_units.extend(
            split_oversized_paragraph(
                para,
                max_words=parent_max_words,
                soft_max_words=parent_soft_max_words,
            )
        )

    parent_groups = _pack_units_into_groups(
        parent_units,
        first_header_words=count_words(first_header),
        repeat_header_words=count_words(header),
        max_words=parent_max_words,
        soft_max_words=parent_soft_max_words,
        overlap_max_words=DEFAULT_OVERLAP_MAX_WORDS,
        min_limit=180,
    )
    if not parent_groups:
        parent_groups = [[""]]

    parents: list[ParentPassage] = []
    raw_child_specs: list[tuple[str, str]] = []  # (parent_id, child_display_text)
    total_parents = len(parent_groups)

    for p_idx, p_paras in enumerate(parent_groups, start=1):
        parent_id = f"{doc_id}__parent_{p_idx:02d}"
        p_body = "\n\n".join(p for p in p_paras if p)
        p_header = first_header if p_idx == 1 else header

        if p_idx == 1:
            parent_display = f"{p_header}\n\n{p_body}".strip() if p_body else p_header
        else:
            p_overlap = extract_trailing_overlap(
                parent_groups[p_idx - 2],
                min_words=DEFAULT_OVERLAP_MIN_WORDS,
                max_words=DEFAULT_OVERLAP_MAX_WORDS,
            )
            parent_display = "\n\n".join(p for p in (p_header, p_overlap, p_body) if p).strip()

        parents.append(
            ParentPassage(
                parent_id=parent_id,
                doc_id=doc_id,
                parent_index=p_idx,
                total_parents=total_parents,
                source_type=source_type,
                book_id=book_id,
                book_title=book_title,
                chapter_title=chapter_title,
                author=author_clean,
                topic=topic,
                url=url,
                references=references,
                word_count=count_words(parent_display),
                text_display=parent_display,
            )
        )

        # 2. Split this parent's paragraphs into focused child chunks (~180-240 words).
        child_units: list[str] = []
        for para in p_paras:
            if not para:
                continue
            child_units.extend(
                split_oversized_paragraph(
                    para,
                    max_words=child_max_words,
                    soft_max_words=child_soft_max_words,
                )
            )
        child_groups = _pack_units_into_groups(
            child_units,
            first_header_words=count_words(p_header),
            repeat_header_words=count_words(header),
            max_words=child_max_words,
            soft_max_words=child_soft_max_words,
            overlap_max_words=DEFAULT_CHILD_OVERLAP_MAX_WORDS,
            min_limit=90,
        )
        if not child_groups:
            raw_child_specs.append((parent_id, parent_display))
            continue

        for c_offset, c_paras in enumerate(child_groups):
            c_body = "\n\n".join(c_paras)
            c_header = p_header if (p_idx == 1 and c_offset == 0) else header
            if c_offset == 0:
                c_display = f"{c_header}\n\n{c_body}".strip()
            else:
                c_overlap = extract_trailing_overlap(
                    child_groups[c_offset - 1],
                    min_words=DEFAULT_CHILD_OVERLAP_MIN_WORDS,
                    max_words=DEFAULT_CHILD_OVERLAP_MAX_WORDS,
                )
                c_display = "\n\n".join(p for p in (c_header, c_overlap, c_body) if p).strip()
            raw_child_specs.append((parent_id, c_display))

    total_chunks = len(raw_child_specs)
    chunks: list[CorpusChunk] = []
    for c_idx, (parent_id, c_display) in enumerate(raw_child_specs, start=1):
        chunk_id = f"{doc_id}__chunk_{c_idx:02d}"
        chunks.append(
            CorpusChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=c_idx,
                total_chunks=total_chunks,
                url=url,
                book=book,
                section=section,
                topic=topic,
                author=author_clean,
                question_number=question_number,
                question_title=title,
                references=references,
                word_count=count_words(c_display),
                text_display=c_display,
                text_search=normalize_arabic_search(c_display),
                parent_id=parent_id,
                source_type=source_type,
                book_id=book_id,
                book_title=book_title,
                chapter_title=chapter_title,
                content_hash=compute_chunk_content_hash(
                    text_display=c_display,
                    topic=topic,
                    author=author_clean,
                    book_title=book_title,
                    chapter_title=chapter_title,
                    source_type=source_type,
                    parent_id=parent_id,
                ),
            )
        )

    return chunks, parents


def chunk_record_with_parents(
    record: dict[str, Any],
    max_words: int = DEFAULT_MAX_WORDS,
    soft_max_words: int = DEFAULT_SOFT_MAX_WORDS,
    overlap_min_words: int = DEFAULT_OVERLAP_MIN_WORDS,
    overlap_max_words: int = DEFAULT_OVERLAP_MAX_WORDS,
    child_max_words: int = DEFAULT_CHILD_MAX_WORDS,
    child_soft_max_words: int = DEFAULT_CHILD_SOFT_MAX_WORDS,
    parent_max_words: int = DEFAULT_PARENT_MAX_WORDS,
    parent_soft_max_words: int = DEFAULT_PARENT_SOFT_MAX_WORDS,
) -> tuple[list[CorpusChunk], list[ParentPassage]]:
    """Clean and chunk one raw FAQ or book record into ``(child_chunks, parent_passages)``."""
    doc_id = str(record["doc_id"])
    url = str(record["url"])
    book = clean_display_text(str(record.get("book") or ""))
    section = clean_display_text(str(record.get("section") or ""))
    author = record.get("author")
    author_clean = clean_display_text(str(author)) if author else None
    question_number = record.get("question_number")

    source_type = str(record.get("source_type") or "faq").strip()
    book_id = str(record.get("book_id") or "st_takla_faq_theology").strip()
    book_title = clean_display_text(str(record.get("book_title") or book)).replace("\n", " ")

    title = clean_display_text(str(record.get("question_title") or "")).replace("\n", " ")
    chapter_title = clean_display_text(
        str(record.get("chapter_title") or title)
    ).replace("\n", " ")
    question_text = clean_display_text(str(record.get("question_text") or ""))
    answer_text = clean_display_text(str(record.get("answer_text") or ""))

    raw_topic = record.get("topic")
    if raw_topic and str(raw_topic).strip() in VALID_TOPICS:
        topic = str(raw_topic).strip()
    else:
        topic = classify_topic(title, question_text, answer_text)
        default_topic = str(record.get("default_topic") or "").strip()
        if topic == TOPIC_GENERAL and default_topic in VALID_TOPICS:
            topic = default_topic

    raw_refs = record.get("references") or []
    references = [
        clean_display_text(str(ref)).replace("\n", " ")
        for ref in raw_refs
        if str(ref).strip()
    ]

    # Route long book chapters (and long book_qa entries exceeding parent_max_words)
    # through Parent-Child chunking; keep FAQs and short Q&As 100% backwards-compatible.
    use_parent_child = source_type == "book" or (
        source_type == "book_qa" and count_words(answer_text) > parent_max_words
    )
    if use_parent_child:
        return _build_book_parent_child_chunks(
            doc_id=doc_id,
            url=url,
            book=book,
            book_id=book_id,
            book_title=book_title,
            chapter_title=chapter_title,
            section=section,
            topic=topic,
            author_clean=author_clean,
            question_number=question_number,
            title=title,
            question_text=question_text,
            answer_text=answer_text,
            references=references,
            source_type=source_type,
            child_max_words=child_max_words,
            child_soft_max_words=child_soft_max_words,
            parent_max_words=parent_max_words,
            parent_soft_max_words=parent_soft_max_words,
        )

    full_part1_header = _build_part1_header(title, question_text)
    single_display = (
        f"{full_part1_header}\n\n{answer_text}".strip() if answer_text else full_part1_header
    )

    if count_words(single_display) <= max_words:
        chunk_id = f"{doc_id}__chunk_01"
        return (
            [
                CorpusChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    chunk_index=1,
                    total_chunks=1,
                    url=url,
                    book=book,
                    section=section,
                    topic=topic,
                    author=author_clean,
                    question_number=question_number,
                    question_title=title,
                    references=references,
                    word_count=count_words(single_display),
                    text_display=single_display,
                    text_search=normalize_arabic_search(single_display),
                    parent_id=chunk_id,
                    source_type=source_type,
                    book_id=book_id,
                    book_title=book_title,
                    chapter_title=chapter_title,
                    content_hash=compute_chunk_content_hash(
                        text_display=single_display,
                        topic=topic,
                        author=author_clean,
                        book_title=book_title,
                        chapter_title=chapter_title,
                        source_type=source_type,
                        parent_id=chunk_id,
                    ),
                )
            ],
            [],
        )

    # For multi-chunk documents with very long emailed questions (>160 words),
    # trim the Part-1 question header so chunk_01 still fits cleanly inside dense
    # encoder token limits while keeping the start of the answer intact.
    part1_header = _build_part1_header(
        title,
        question_text,
        max_question_words=MAX_PART1_QUESTION_WORDS,
    )

    raw_paragraphs = [p.strip() for p in answer_text.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(
            split_oversized_paragraph(
                para,
                max_words=max_words,
                soft_max_words=soft_max_words,
            )
        )

    grouped_bodies = _pack_units_into_groups(
        units,
        first_header_words=count_words(part1_header),
        repeat_header_words=count_words(title),
        max_words=max_words,
        soft_max_words=soft_max_words,
        overlap_max_words=overlap_max_words,
        min_limit=120,
    )

    total_chunks = len(grouped_bodies)
    chunks: list[CorpusChunk] = []

    for idx, body_paras in enumerate(grouped_bodies):
        chunk_index = idx + 1
        body_text = "\n\n".join(body_paras)

        if chunk_index == 1:
            display = f"{part1_header}\n\n{body_text}".strip()
        else:
            overlap = extract_trailing_overlap(
                grouped_bodies[idx - 1],
                min_words=overlap_min_words,
                max_words=overlap_max_words,
            )
            parts = [p for p in (title, overlap, body_text) if p]
            display = "\n\n".join(parts).strip()

        chunk_id = f"{doc_id}__chunk_{chunk_index:02d}"
        chunks.append(
            CorpusChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                total_chunks=total_chunks,
                url=url,
                book=book,
                section=section,
                topic=topic,
                author=author_clean,
                question_number=question_number,
                question_title=title,
                references=references,
                word_count=count_words(display),
                text_display=display,
                text_search=normalize_arabic_search(display),
                parent_id=chunk_id,
                source_type=source_type,
                book_id=book_id,
                book_title=book_title,
                chapter_title=chapter_title,
                content_hash=compute_chunk_content_hash(
                    text_display=display,
                    topic=topic,
                    author=author_clean,
                    book_title=book_title,
                    chapter_title=chapter_title,
                    source_type=source_type,
                    parent_id=chunk_id,
                ),
            )
        )

    return chunks, []


def chunk_record(
    record: dict[str, Any],
    max_words: int = DEFAULT_MAX_WORDS,
    soft_max_words: int = DEFAULT_SOFT_MAX_WORDS,
    overlap_min_words: int = DEFAULT_OVERLAP_MIN_WORDS,
    overlap_max_words: int = DEFAULT_OVERLAP_MAX_WORDS,
) -> list[CorpusChunk]:
    """Clean and chunk one raw extracted record into ``CorpusChunk`` objects."""
    chunks, _ = chunk_record_with_parents(
        record,
        max_words=max_words,
        soft_max_words=soft_max_words,
        overlap_min_words=overlap_min_words,
        overlap_max_words=overlap_max_words,
    )
    return chunks


def load_extracted_records(input_path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL records emitted by ``src/ingest.py``."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {input_path}")
    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_corpus_jsonl(chunks: Iterable[CorpusChunk], output_path: Path) -> int:
    """Write preprocessed chunks as UTF-8 JSONL (``ensure_ascii=False``)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for chunk in chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1
    return count


def write_parents_jsonl(parents: Iterable[ParentPassage], output_path: Path) -> int:
    """Write deduplicated parent passages as UTF-8 JSONL (``ensure_ascii=False``)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for parent in parents:
            fh.write(json.dumps(asdict(parent), ensure_ascii=False) + "\n")
            count += 1
    return count


def preprocess_corpus(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    parents_output_path: Path | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
    soft_max_words: int = DEFAULT_SOFT_MAX_WORDS,
    overlap_min_words: int = DEFAULT_OVERLAP_MIN_WORDS,
    overlap_max_words: int = DEFAULT_OVERLAP_MAX_WORDS,
) -> list[CorpusChunk]:
    """Run full preprocessing from ``extracted.jsonl`` to ``corpus.jsonl`` + ``parents.jsonl``."""
    records = load_extracted_records(input_path)
    all_chunks: list[CorpusChunk] = []
    all_parents: list[ParentPassage] = []
    for record in records:
        chunks, parents = chunk_record_with_parents(
            record,
            max_words=max_words,
            soft_max_words=soft_max_words,
            overlap_min_words=overlap_min_words,
            overlap_max_words=overlap_max_words,
        )
        all_chunks.extend(chunks)
        all_parents.extend(parents)

    write_corpus_jsonl(all_chunks, output_path)
    resolved_parents_path = (
        parents_output_path
        if parents_output_path is not None
        else output_path.parent / DEFAULT_PARENTS_PATH.name
    )
    write_parents_jsonl(all_parents, resolved_parents_path)
    return all_chunks


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Clean Arabic Q&A text (dual display/search fields) and chunk into "
            "data/processed/corpus.jsonl."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Input raw extracted JSONL (default: data/raw/extracted.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output preprocessed child chunks JSONL (default: data/processed/corpus.jsonl).",
    )
    parser.add_argument(
        "--parents-output",
        type=Path,
        default=None,
        help="Output parent passages JSONL (default: <output_dir>/parents.jsonl).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help="Target max words per chunk (default: 350).",
    )
    parser.add_argument(
        "--soft-max-words",
        type=int,
        default=DEFAULT_SOFT_MAX_WORDS,
        help="Soft max words to avoid splitting single paragraphs (default: 400).",
    )
    parser.add_argument(
        "--overlap-min-words",
        type=int,
        default=DEFAULT_OVERLAP_MIN_WORDS,
        help="Target minimum trailing overlap words between consecutive chunks (default: 35).",
    )
    parser.add_argument(
        "--overlap-max-words",
        type=int,
        default=DEFAULT_OVERLAP_MAX_WORDS,
        help="Target maximum trailing overlap words between consecutive chunks (default: 50).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        chunks = preprocess_corpus(
            input_path=args.input,
            output_path=args.output,
            parents_output_path=args.parents_output,
            max_words=args.max_words,
            soft_max_words=args.soft_max_words,
            overlap_min_words=args.overlap_min_words,
            overlap_max_words=args.overlap_max_words,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not chunks:
        print("[INFO] No chunks produced.")
        return 0

    word_counts = [c.word_count for c in chunks]
    doc_ids = {c.doc_id for c in chunks}
    single_docs = sum(1 for c in chunks if c.total_chunks == 1)
    print(
        f"Processed {len(doc_ids)} documents -> {len(chunks)} chunks "
        f"({single_docs} single-chunk docs, {len(doc_ids) - single_docs} split docs)."
    )
    print(
        f"Chunk word counts: min={min(word_counts)}, "
        f"median={statistics.median(word_counts):.1f}, "
        f"max={max(word_counts)}"
    )
    topic_docs: dict[str, set[str]] = {}
    topic_chunks: dict[str, int] = {}
    for chunk in chunks:
        topic_docs.setdefault(chunk.topic, set()).add(chunk.doc_id)
        topic_chunks[chunk.topic] = topic_chunks.get(chunk.topic, 0) + 1
    print("Topic distribution:")
    for topic, docs in sorted(topic_docs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        print(f"  - {topic}: {len(docs)} docs ({topic_chunks[topic]} chunks)")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
