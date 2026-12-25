"""Arabic dual-text cleaning and Q&A-aware chunking for the Coptic Creed RAG corpus.

Reads structured raw Q&A entries from ``data/raw/extracted.jsonl``, produces clean
``text_display`` (preserving diacritics, punctuation, and Bible citations) and
normalized ``text_search`` (for Arabic BM25/hybrid retrieval), chunks long answers
on paragraph boundaries with light sentence overlap, and writes
``data/processed/corpus.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

DEFAULT_INPUT_PATH = Path("data/raw/extracted.jsonl")
DEFAULT_OUTPUT_PATH = Path("data/processed/corpus.jsonl")

DEFAULT_MAX_WORDS = 350
DEFAULT_SOFT_MAX_WORDS = 400
DEFAULT_OVERLAP_MIN_WORDS = 35
DEFAULT_OVERLAP_MAX_WORDS = 50
MIN_TAIL_CHUNK_WORDS = 30
MAX_PART1_QUESTION_WORDS = 160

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
class CorpusChunk:
    """Single preprocessed chunk written to ``data/processed/corpus.jsonl``."""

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


def chunk_record(
    record: dict[str, Any],
    max_words: int = DEFAULT_MAX_WORDS,
    soft_max_words: int = DEFAULT_SOFT_MAX_WORDS,
    overlap_min_words: int = DEFAULT_OVERLAP_MIN_WORDS,
    overlap_max_words: int = DEFAULT_OVERLAP_MAX_WORDS,
) -> list[CorpusChunk]:
    """Clean and chunk one raw extracted Q&A record into ``CorpusChunk`` objects."""
    doc_id = str(record["doc_id"])
    url = str(record["url"])
    book = clean_display_text(str(record.get("book") or ""))
    section = clean_display_text(str(record.get("section") or ""))
    author = record.get("author")
    author_clean = clean_display_text(str(author)) if author else None
    question_number = record.get("question_number")

    title = clean_display_text(str(record.get("question_title") or "")).replace("\n", " ")
    question_text = clean_display_text(str(record.get("question_text") or ""))
    answer_text = clean_display_text(str(record.get("answer_text") or ""))
    raw_topic = record.get("topic")
    topic = (
        str(raw_topic).strip()
        if raw_topic and str(raw_topic).strip() in VALID_TOPICS
        else classify_topic(title, question_text, answer_text)
    )

    raw_refs = record.get("references") or []
    references = [
        clean_display_text(str(ref)).replace("\n", " ")
        for ref in raw_refs
        if str(ref).strip()
    ]

    full_part1_header = _build_part1_header(title, question_text)
    single_display = (
        f"{full_part1_header}\n\n{answer_text}".strip() if answer_text else full_part1_header
    )

    if count_words(single_display) <= max_words:
        return [
            CorpusChunk(
                chunk_id=f"{doc_id}__chunk_01",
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
            )
        ]

    # For multi-chunk documents with very long emailed questions (>160 words),
    # trim the Part-1 question header so chunk_01 still fits cleanly inside dense
    # encoder token limits while keeping the start of the answer intact.
    part1_header = _build_part1_header(
        title,
        question_text,
        max_question_words=MAX_PART1_QUESTION_WORDS,
    )

    # Expand paragraphs, splitting only individual paragraphs exceeding soft_max_words (400).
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

    # Pack paragraph units into chunks while reserving room for headers and overlap.
    grouped_bodies: list[list[str]] = []
    current_group: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = count_words(unit)
        is_first_chunk = len(grouped_bodies) == 0
        header_words = count_words(part1_header if is_first_chunk else title)
        overlap_budget = 0 if is_first_chunk else overlap_max_words
        effective_limit = max(max_words - header_words - overlap_budget, 120)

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
            grouped_bodies.append(current_group)
            current_group = [unit]
            current_words = unit_words

    if current_group:
        # Avoid tiny trailing orphan chunks (e.g., a 7-word closing attribution)
        # when merging into the previous chunk stays within soft_max_words.
        if (
            grouped_bodies
            and current_words < MIN_TAIL_CHUNK_WORDS
            and sum(count_words(p) for p in grouped_bodies[-1]) + current_words
            + count_words(title) + overlap_max_words
            <= soft_max_words
        ):
            grouped_bodies[-1].extend(current_group)
        else:
            grouped_bodies.append(current_group)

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

        chunks.append(
            CorpusChunk(
                chunk_id=f"{doc_id}__chunk_{chunk_index:02d}",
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
            )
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


def preprocess_corpus(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_words: int = DEFAULT_MAX_WORDS,
    soft_max_words: int = DEFAULT_SOFT_MAX_WORDS,
    overlap_min_words: int = DEFAULT_OVERLAP_MIN_WORDS,
    overlap_max_words: int = DEFAULT_OVERLAP_MAX_WORDS,
) -> list[CorpusChunk]:
    """Run full preprocessing from ``extracted.jsonl`` to ``corpus.jsonl``."""
    records = load_extracted_records(input_path)
    all_chunks: list[CorpusChunk] = []
    for record in records:
        all_chunks.extend(
            chunk_record(
                record,
                max_words=max_words,
                soft_max_words=soft_max_words,
                overlap_min_words=overlap_min_words,
                overlap_max_words=overlap_max_words,
            )
        )
    write_corpus_jsonl(all_chunks, output_path)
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
        help="Output preprocessed JSONL (default: data/processed/corpus.jsonl).",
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
