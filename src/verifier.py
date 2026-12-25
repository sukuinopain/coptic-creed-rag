"""Deterministic post-generation verifier for Arabic Coptic Orthodox RAG answers.

Enforces three deterministic guarantees in Python (never relying solely on LLM prompts):
1. Strict allowlist theological terminology & unambiguous typo sanitization
   (e.g., ``الآب الكاهن`` -> ``الأب الكاهن`` with full Arabic prefix support,
   ``الآب الاعتراف`` / ``آب الاعتراف`` -> ``أب الاعتراف``, ``المتسجد`` -> ``المتجسد``,
   ``لاعراف`` -> ``لاعتراف``, ``ناثان الملك`` -> ``ناثان النبي``).
2. Markdown collapsed inline-bullet normalization (``:- `` -> newline bullets) without
   corrupting prose dashes or hyphenated verse ranges.
3. Bible verse citation grounding verification across retrieved chunk text and
   ``references`` metadata — supporting Arabic book aliases, verbose prefixes
   (``إنجيل`` / ``رسالة بولس الرسول ...``), compound parentheses, Eastern/Western
   digits, verse-range containment, and St-Takla's RTL-flipped ``verse:chapter`` pairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from src.preprocess import ARABIC_DIACRITICS_RE, KASHIDA_AND_ZERO_WIDTH_RE

ARABIC_INDIC_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ALEF_AND_TA_NORM = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
    }
)

# Canonical Bible book key -> Arabic full names, common spellings, and St-Takla abbreviations.
# Every alias is normalized via `_norm_book_token` at module load time.
RAW_BOOK_ALIASES: dict[str, tuple[str, ...]] = {
    # Old Testament & Deuterocanon
    "gen": ("تكوين", "التكوين", "تك"),
    "exod": ("خروج", "الخروج", "خر"),
    "lev": ("لاويين", "اللاويين", "لا"),
    "num": ("عدد", "العدد", "عد"),
    "deut": ("تثنية", "التثنية", "تث"),
    "josh": ("يشوع", "يش"),
    "judg": ("قضاة", "القضاة", "قض"),
    "ruth": ("راعوث", "را"),
    "1sam": ("1 صموئيل", "1صم", "صموئيل الأول", "صموئيل الاول", "1 صم"),
    "2sam": ("2 صموئيل", "2صم", "صموئيل الثاني", "صموئيل الثانى", "2 صم"),
    "1kgs": ("1 ملوك", "1مل", "ملوك الأول", "ملوك الاول", "1 مل"),
    "2kgs": ("2 ملوك", "2مل", "ملوك الثاني", "ملوك الثانى", "2 مل"),
    "1chr": (
        "1 أخبار",
        "1أخ",
        "1 اخ",
        "1أي",
        "1 أي",
        "1اي",
        "1 اي",
        "أخبار الأيام الأول",
        "أخبار الأيام الأولى",
        "1 اخبار",
    ),
    "2chr": (
        "2 أخبار",
        "2أخ",
        "2 اخ",
        "2أي",
        "2 أي",
        "2اي",
        "2 اي",
        "أخبار الأيام الثاني",
        "أخبار الأيام الثانية",
        "2 اخبار",
    ),
    "ezra": ("عزرا", "عز"),
    "neh": ("نحميا", "نح"),
    "tob": ("طوبيا", "طو"),
    "jdt": ("يهوديت", "يهو"),
    "esth": ("أستير", "استير", "أس", "اس"),
    "job": ("أيوب", "ايوب", "أي", "اي"),
    "ps": ("مزمور", "المزمور", "مزامير", "المزامير", "مز"),
    "prov": ("أمثال", "امثال", "الأمثال", "أم", "ام"),
    "eccl": ("جامعة", "الجامعة", "جا"),
    "song": ("نشيد الأنشاد", "نشيد الانشاد", "نشيد", "نش"),
    "wis": ("حكمة سليمان", "الحكمة", "حك"),
    "sir": ("يشوع بن سيراخ", "ابن سيراخ", "سيراخ", "سي"),
    "isa": ("إشعياء", "اشعياء", "أشعياء", "اشعيا", "إشعيا", "إش", "اش", "أش"),
    "jer": ("إرميا", "ارميا", "أرميا", "إر", "ار", "أر"),
    "lam": ("مراثي إرميا", "مراثي", "مرا"),
    "bar": ("باروخ", "با"),
    "ezek": ("حزقيال", "حز"),
    "dan": ("دانيال بالتتمة", "دانيال", "دا"),
    "hos": ("هوشع", "هو"),
    "joel": ("يوئيل", "يوئ", "يوء"),
    "amos": ("عاموس", "عا"),
    "obad": ("عوبديا", "عو"),
    "jonah": ("يونان", "يون"),
    "mic": ("ميخا", "مي"),
    "nah": ("ناحوم", "نا"),
    "hab": ("حبقوق", "حب"),
    "zeph": ("صفنيا", "صف"),
    "hag": ("حجي", "حج"),
    "zech": ("زكريا", "زك"),
    "mal": ("ملاخي", "ملا"),
    "1macc": ("1 مكابيين", "1مك", "مكابيين الأول", "1 مك"),
    "2macc": ("2 مكابيين", "2مك", "مكابيين الثاني", "2 مك"),
    # New Testament
    "matt": ("متى", "متي", "مت"),
    "mark": ("مرقس", "مر"),
    "luke": ("لوقا", "لو"),
    "john": ("يوحنا", "يو"),
    "acts": ("أعمال الرسل", "اعمال الرسل", "الأعمال", "الاعمال", "أعمال", "اعمال", "أع", "اع"),
    "rom": ("رومية", "روميه", "رو"),
    "1cor": ("1 كورنثوس", "1كو", "1 كو", "كورنثوس الأولى", "كورنثوس الاولى"),
    "2cor": ("2 كورنثوس", "2كو", "2 كو", "كورنثوس الثانية", "كورنثوس الثانيه"),
    "gal": ("غلاطية", "غلاطيه", "غلا", "غل"),
    "eph": ("أفسس", "افسس", "أف", "اف"),
    "phil": ("فيلبي", "في"),
    "col": ("كولوسي", "كو"),
    "1thess": ("1 تسالونيكي", "1تس", "1 تس", "تسالونيكي الأولى", "تسالونيكي الاولى"),
    "2thess": ("2 تسالونيكي", "2تس", "2 تس", "تسالونيكي الثانية", "تسالونيكي الثانيه"),
    "1tim": ("1 تيموثاوس", "1تي", "1 تي", "تيموثاوس الأولى", "تيموثاوس الاولى"),
    "2tim": ("2 تيموثاوس", "2تي", "2 تي", "تيموثاوس الثانية", "تيموثاوس الثانيه"),
    "titus": ("تيطس", "تي"),
    "phlm": ("فليمون", "فل"),
    "heb": ("عبرانيين", "العبرانيين", "عب"),
    "jas": ("يعقوب", "يع"),
    "1pet": ("1 بطرس", "1بط", "1 بط", "بطرس الأولى", "بطرس الاولى"),
    "2pet": ("2 بطرس", "2بط", "2 بط", "بطرس الثانية", "بطرس الثانيه"),
    "1john": ("1 يوحنا", "1يو", "1 يو", "يوحنا الأولى", "يوحنا الاولى"),
    "2john": ("2 يوحنا", "2يو", "2 يو", "يوحنا الثانية", "يوحنا الثانيه"),
    "3john": ("3 يوحنا", "3يو", "3 يو", "يوحنا الثالثة", "يوحنا الثالثه"),
    "jude": ("يهوذا", "يه"),
    "rev": ("رؤيا يوحنا", "الرؤيا", "رؤيا", "رؤ"),
}


def _norm_book_text(text: str) -> str:
    """Normalize Arabic Bible book labels for canonical alias lookup."""
    s = KASHIDA_AND_ZERO_WIDTH_RE.sub("", text)
    s = ARABIC_DIACRITICS_RE.sub("", s)
    s = s.translate(ARABIC_INDIC_TO_ASCII).translate(ALEF_AND_TA_NORM)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Map normalized alias -> canonical book key, plus sorted list longest-first for regexes.
BOOK_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canon, _aliases in RAW_BOOK_ALIASES.items():
    for _alias in _aliases:
        _norm = _norm_book_text(_alias)
        BOOK_ALIAS_TO_CANONICAL[_norm] = _canon
        # Also allow space-less numbered forms like "1كورنثوس" alongside "1 كورنثوس".
        if re.match(r"^[123]\s+", _norm):
            BOOK_ALIAS_TO_CANONICAL[re.sub(r"^([123])\s+", r"\1", _norm)] = _canon

# Verbose Arabic book prefixes frequently used on st-takla.org & Pope Shenouda's books (normalized).
VERBOSE_BOOK_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:انظر|راجع|قارن)\s+(?:ايضا\s+)?|"
    r"سفر\s+|"
    r"انجيل\s+(?:معلمنا\s+)?|"
    r"رساله\s+(?:معلمنا\s+|القديس\s+)?(?:بولس\s+الرسول\s+)?"
    r"(?:الاولي\s+|الثانيه\s+|الثالثه\s+)?(?:الي\s+اهل\s+|الي\s+|اهل\s+)?"
    r")+"
)

# Inline honorific titles inside epistle book names like "بطرس الرسول الأولى" -> "بطرس الأولى".
APOSTLE_TITLE_RE = re.compile(r"\b(?:الرسول|البشير|النبي|الانجيلي)\b")

# Recognize ordinal words in verbose prefixes like "رسالة بولس الرسول الثانية إلى تيموثاوس".
ORDINAL_PREFIX_RE = re.compile(r"\b(الاولي|الاول|الثانيه|الثاني|الثالثه|الثالث)\b")

# Reference segment patterns: e.g., "16: 19", "20: 21-23", "12: 13، 15", "5:6".
_DIGITS = r"[0-9٠-٩۰-۹]"
CHAPTER_VERSE_RE = re.compile(
    rf"(?P<ch>{_DIGITS}{{1,3}})\s*:\s*"
    rf"(?P<vs>{_DIGITS}{{1,3}}(?:\s*[-–—]\s*{_DIGITS}{{1,3}})?"
    rf"(?:\s*[،,]\s*{_DIGITS}{{1,3}}(?!{_DIGITS}|\s*:)(?:\s*[-–—]\s*{_DIGITS}{{1,3}})?)*)"
)

# Standalone parenthetical extractor for answer auditing & stripping.
PAREN_GROUP_RE = re.compile(r"\(([^()]{2,90})\)")

# Strict, unambiguous theological terminology & typo rules (no fuzzy spell-checking).
# Each rule is ``(description, compiled_regex, replacement)``.
_BOUNDARY_LEFT = r"(^|(?<=[\s«\"(\[،,؛]))"
_BOUNDARY_RIGHT = r"(?=$|[\s»\")\]،,؛.!؟:])"

TERMINOLOGY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    # "للآب الكاهن" / "وللآب الكاهن" -> "للأب الكاهن" / "وللأب الكاهن"
    (
        "للآب الكاهن -> للأب الكاهن",
        re.compile(rf"{_BOUNDARY_LEFT}(و|ف)?للآب(\s+الكاهن){_BOUNDARY_RIGHT}"),
        r"\1\2للأب\3",
    ),
    # "(و|ف)?(ب|ك|ل)?ـ?الآب الكاهن" -> "(و|ف)?(ب|ك|ل)?ـ?الأب الكاهن" (handles وبالآب, بالآب, ...)
    (
        "الآب الكاهن -> الأب الكاهن",
        re.compile(rf"{_BOUNDARY_LEFT}(و|ف)?(ب|ك|ل)?(ـ?)الآب(\s+الكاهن){_BOUNDARY_RIGHT}"),
        r"\1\2\3\4الأب\5",
    ),
    # "للآب الاعتراف" / "لآب الاعتراف" -> "لأب الاعتراف"
    (
        "للآب الاعتراف -> لأب الاعتراف",
        re.compile(rf"{_BOUNDARY_LEFT}(و|ف)?(?:للآب|لآب)(\s+الاعتراف){_BOUNDARY_RIGHT}"),
        r"\1\2لأب\3",
    ),
    # "(و|ف)?(ب|ك)?ـ?(الآب|آب) الاعتراف" -> "(و|ف)?(ب|ك)?ـ?أب الاعتراف"
    (
        "الآب الاعتراف / آب الاعتراف -> أب الاعتراف",
        re.compile(
            rf"{_BOUNDARY_LEFT}(و|ف)?(ب|ك)?(ـ?)(?:الآب|آب)(\s+الاعتراف){_BOUNDARY_RIGHT}"
        ),
        r"\1\2\3\4أب\5",
    ),
    # Unambiguous domain typo: "المتسجد" / "متسجد" / "للمتسجد" -> "المتجسد" / "متجسد" / "للمتجسد"
    (
        "المتسجد -> المتجسد",
        re.compile(rf"{_BOUNDARY_LEFT}(و|ف|ب|ك|ل)?(لل|ال)?متسجد(ًا|ا|ة|ون|ين)?{_BOUNDARY_RIGHT}"),
        r"\1\2\3متجسد\4",
    ),
    # Exact LLM typo: "لاعراف" -> "لاعتراف"
    (
        "لاعراف -> لاعتراف",
        re.compile(rf"{_BOUNDARY_LEFT}لاعراف{_BOUNDARY_RIGHT}"),
        r"\1لاعتراف",
    ),
    # Exact LLM typo: "لاروتي" / "ولاروتيًّا" / "لاروتية" -> "لاهوتي" / "ولاهوتيًّا" / "لاهوتية"
    (
        "لاروتي -> لاهوتي",
        re.compile(
            rf"{_BOUNDARY_LEFT}(و|ف)?(ب|ك|ل)?(ال)?لاروت[يى]"
            rf"([\u064B-\u065F]*(?:ا|ة|ه|ون|ين|ات)?)?{_BOUNDARY_RIGHT}"
        ),
        r"\1\2\3\4لاهوتي\5",
    ),
    # Biblical title swap: "داود النبي لناثان الملك" -> "داود الملك لناثان النبي"
    (
        "داود النبي لناثان الملك -> داود الملك لناثان النبي",
        re.compile(r"داود\s+النبي(\s+(?:ل|على\s+يد\s+|أمام\s+|امام\s+))ناثان\s+الملك"),
        r"داود الملك\1ناثان النبي",
    ),
    # Unambiguous biblical title slip: "ناثان الملك" -> "ناثان النبي"
    (
        "ناثان الملك -> ناثان النبي",
        re.compile(r"ناثان\s+الملك"),
        "ناثان النبي",
    ),
    # Unambiguous phrase typo: "ومراثهم الأبدي" -> "وميراثهم الأبدي"
    (
        "ومراثهم الأبدي -> وميراثهم الأبدي",
        re.compile(r"ومراثهم\s+الأبدي"),
        "وميراثهم الأبدي",
    ),
)

# Collapsed inline Markdown bullet normalization: ":- item" or ": - item" -> ":\n- item".
COLLAPSED_COLON_BULLET_RE = re.compile(r":\s*-\s+(?=\S)")
INLINE_AFTER_PUNCT_BULLET_RE = re.compile(r"([.!؟])\s+-\s+(?=\S)")


@dataclass(frozen=True)
class BibleRef:
    """Canonical representation of one parsed Bible chapter:verse(s) reference."""

    book: str
    chapter: int
    verses: frozenset[int]
    raw_text: str


@dataclass
class VerificationReport:
    """Structured audit report produced by ``src/verifier.py`` on answered turns."""

    passed: bool
    terminology_fixes: list[str] = field(default_factory=list)
    formatting_fixed: bool = False
    verified_verses: list[str] = field(default_factory=list)
    ungrounded_verses: list[str] = field(default_factory=list)
    retried: bool = False
    warnings: list[str] = field(default_factory=list)


def sanitize_theological_terms(text: str) -> tuple[str, list[str]]:
    """Apply strict, unambiguous theological and typo fixes, returning ``(text, fixes)``."""
    updated = text
    applied: list[str] = []
    for label, pattern, replacement in TERMINOLOGY_RULES:
        new_text, count = pattern.subn(replacement, updated)
        if count > 0:
            updated = new_text
            applied.append(f"{label} (×{count})" if count > 1 else label)
    return updated, applied


def normalize_markdown_bullets(text: str) -> tuple[str, bool]:
    """Expand collapsed inline ``:- `` Markdown bullets into proper newline bullet lists.

    Leaves hyphenated verse ranges (``21-23``) and prose dashes untouched.
    """
    if not text:
        return text, False

    updated = COLLAPSED_COLON_BULLET_RE.sub(":\n- ", text)
    # Only expand subsequent ". - " inline dashes on lines that already contain a bullet.
    fixed_lines: list[str] = []
    for line in updated.split("\n"):
        if line.lstrip().startswith("- "):
            line = INLINE_AFTER_PUNCT_BULLET_RE.sub(r"\1\n- ", line)
        fixed_lines.append(line)
    final = "\n".join(fixed_lines)
    return final, final != text


def _parse_verse_set(vs_str: str) -> frozenset[int]:
    """Parse verse lists/ranges like ``'21-23'`` or ``'13، 15'`` into a set of verse numbers."""
    ascii_str = vs_str.translate(ARABIC_INDIC_TO_ASCII)
    verses: set[int] = set()
    for part in re.split(r"[،,]", ascii_str):
        part = part.strip()
        if not part:
            continue
        range_match = re.fullmatch(r"(\d{1,3})\s*[-–—]\s*(\d{1,3})", part)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start <= end and (end - start) <= 200:
                verses.update(range(start, end + 1))
            else:
                verses.add(start)
                verses.add(end)
        elif part.isdigit():
            verses.add(int(part))
    return frozenset(verses)


def _resolve_book_alias(raw_prefix: str) -> str | None:
    """Resolve an Arabic book name or verbose St-Takla prefix to its canonical book key."""
    norm = _norm_book_text(raw_prefix)
    if not norm:
        return None

    # Ignore Quranic references like "سورة البقرة" immediately.
    if "سوره" in norm:
        return None

    # Direct match first (handles "1 كورنثوس", "1يو", "مت", "يوحنا الأولى", etc.).
    if norm in BOOK_ALIAS_TO_CANONICAL:
        return BOOK_ALIAS_TO_CANONICAL[norm]

    # Capture ordinal from verbose prefix like "رسالة بولس الرسول الثانية إلى تيموثاوس".
    ordinal_num: str | None = None
    ord_match = ORDINAL_PREFIX_RE.search(norm)
    if ord_match:
        word = ord_match.group(1)
        if word in ("الاولي", "الاول"):
            ordinal_num = "1"
        elif word in ("الثانيه", "الثاني"):
            ordinal_num = "2"
        elif word in ("الثالثه", "الثالث"):
            ordinal_num = "3"

    stripped = VERBOSE_BOOK_PREFIX_RE.sub("", norm).strip()
    stripped = re.sub(r"\s+", " ", APOSTLE_TITLE_RE.sub("", stripped)).strip()
    if stripped in BOOK_ALIAS_TO_CANONICAL:
        if ordinal_num and f"{ordinal_num} {stripped}" in BOOK_ALIAS_TO_CANONICAL:
            return BOOK_ALIAS_TO_CANONICAL[f"{ordinal_num} {stripped}"]
        return BOOK_ALIAS_TO_CANONICAL[stripped]

    if ordinal_num and f"{ordinal_num} {stripped}" in BOOK_ALIAS_TO_CANONICAL:
        return BOOK_ALIAS_TO_CANONICAL[f"{ordinal_num} {stripped}"]

    # Handle verbose epistle targets like "رسالة بولس الرسول الأولى إلى أهل كورنثوس" -> "1 كورنثوس".
    if ordinal_num:
        no_ord = re.sub(r"\s+", " ", ORDINAL_PREFIX_RE.sub("", stripped)).strip()
        if f"{ordinal_num} {no_ord}" in BOOK_ALIAS_TO_CANONICAL:
            return BOOK_ALIAS_TO_CANONICAL[f"{ordinal_num} {no_ord}"]

    # Trailing book token match (handles non-parenthetical prose right before "مت 16: 19").
    tokens = stripped.split()
    for span in (3, 2, 1):
        if len(tokens) < span:
            continue
        tail = " ".join(tokens[-span:])
        if tail in BOOK_ALIAS_TO_CANONICAL:
            if ordinal_num and f"{ordinal_num} {tail}" in BOOK_ALIAS_TO_CANONICAL:
                return BOOK_ALIAS_TO_CANONICAL[f"{ordinal_num} {tail}"]
            return BOOK_ALIAS_TO_CANONICAL[tail]

    return None


def _extract_refs_from_segment(
    segment: str,
    inherited_book: str | None = None,
) -> tuple[list[BibleRef], str | None]:
    """Parse one semicolon-delimited citation segment into canonical ``BibleRef`` objects."""
    refs: list[BibleRef] = []
    current_book = inherited_book
    pos = 0

    for match in CHAPTER_VERSE_RE.finditer(segment):
        prefix = segment[pos : match.start()].strip(" ،,؛;-–—()[]\"'«»")
        pos = match.end()

        chapter = int(match.group("ch").translate(ARABIC_INDIC_TO_ASCII))
        resolved = _resolve_book_alias(prefix) if prefix else None
        # Bare "مل" (without book number 1/2) appears in Pope Shenouda's books for Malachi
        # (which has 4 chapters); guard with 1 <= chapter <= 4 so bare "مل" never collides
        # with Kings (1مل / 2مل are already explicitly mapped to 1kgs / 2kgs).
        if resolved is None and prefix and _norm_book_text(prefix) == "مل" and 1 <= chapter <= 4:
            resolved = "mal"

        if resolved is not None:
            current_book = resolved
        elif prefix and any(ch.isalpha() for ch in prefix):
            # Unrecognized non-empty label (e.g., "سورة البقرة" or patristic citation) -> stop.
            current_book = None
            continue

        if current_book is None:
            continue

        verses = _parse_verse_set(match.group("vs"))
        if not verses:
            continue

        raw_piece = f"{prefix} {match.group(0)}".strip() if prefix else match.group(0).strip()
        refs.append(
            BibleRef(
                book=current_book,
                chapter=chapter,
                verses=verses,
                raw_text=raw_piece,
            )
        )

    return refs, current_book


def extract_bible_refs(text: str, *, parenthetical_only: bool = False) -> list[BibleRef]:
    """Extract canonical Bible references from Arabic text.

    When ``parenthetical_only=True``, scans inside ``(...)`` groups (high precision for
    generated answer auditing). When ``False``, scans both parenthetical and bare
    in-prose ``Book Ch:V`` references (high recall for ground-truth source extraction).
    """
    if not text:
        return []

    found: list[BibleRef] = []
    if parenthetical_only:
        for group_match in PAREN_GROUP_RE.finditer(text):
            inner = group_match.group(1).strip()
            if ":" not in inner:
                continue
            inherited: str | None = None
            for part in re.split(r"[؛;]", inner):
                part = part.strip()
                if not part:
                    continue
                seg_refs, inherited = _extract_refs_from_segment(part, inherited_book=inherited)
                found.extend(seg_refs)
        return found

    # Full scan: first collect all parentheticals, then scan full lines for bare prose refs.
    found.extend(extract_bible_refs(text, parenthetical_only=True))
    seen_keys = {(r.book, r.chapter, r.verses) for r in found}

    for line in text.splitlines():
        if ":" not in line:
            continue
        inherited = None
        for part in re.split(r"[؛;]", line):
            seg_refs, inherited = _extract_refs_from_segment(part, inherited_book=inherited)
            for ref in seg_refs:
                key = (ref.book, ref.chapter, ref.verses)
                if key not in seen_keys:
                    seen_keys.add(key)
                    found.append(ref)
    return found


def _build_source_verse_index(
    source_texts: Iterable[str],
) -> tuple[dict[tuple[str, int], set[int]], set[tuple[str, int, int]]]:
    """Build lookup sets from retrieved chunks (text + references) for grounding checks.

    Returns ``(by_book_chapter, swapped_pairs)`` where:
    - ``by_book_chapter[(book, ch)]`` holds all verse integers present in sources
      (including full ranges like ``21-23`` -> ``{21, 22, 23}``).
    - ``swapped_pairs`` holds RTL-flipped ``(book, v, ch)`` pairs from legacy St-Takla
      citations like ``(1يو1:2)`` or ``(مت17:19)`` so normalized ``(1 يو 2: 1)`` matches.
    """
    by_book_chapter: dict[tuple[str, int], set[int]] = {}
    swapped_pairs: set[tuple[str, int, int]] = set()

    for text in source_texts:
        for ref in extract_bible_refs(text, parenthetical_only=False):
            bucket = by_book_chapter.setdefault((ref.book, ref.chapter), set())
            bucket.update(ref.verses)
            # Support St-Takla RTL-flipped "verse:chapter" (e.g., (1يو1:2), (رومية 12:3)).
            for v in ref.verses:
                if v <= 150:
                    swapped_pairs.add((ref.book, v, ref.chapter))

    return by_book_chapter, swapped_pairs


def is_bible_ref_grounded(
    ref: BibleRef,
    by_book_chapter: dict[tuple[str, int], set[int]],
    swapped_pairs: set[tuple[str, int, int]],
) -> bool:
    """Return True if every verse in ``ref`` is grounded in the retrieved source index."""
    # Normal chapter:verse(s) containment check (handles range subsets like 20:22 in 20:21-23).
    source_verses = by_book_chapter.get((ref.book, ref.chapter))
    if source_verses is not None and ref.verses.issubset(source_verses):
        return True

    # RTL-flipped compatibility: e.g., source had (1يو1:2), answer wrote (1 يو 2: 1).
    if all((ref.book, ref.chapter, v) in swapped_pairs for v in ref.verses):
        return True

    # Reverse RTL-flipped case: source had normal (1 يو 2: 1), answer copied (1يو1:2).
    if len(ref.verses) == 1:
        only_v = next(iter(ref.verses))
        rev_verses = by_book_chapter.get((ref.book, only_v))
        if rev_verses is not None and ref.chapter in rev_verses:
            return True

    return False


def strip_ungrounded_bible_citations(
    answer: str,
    by_book_chapter: dict[tuple[str, int], set[int]],
    swapped_pairs: set[tuple[str, int, int]],
) -> str:
    """Deterministically remove ungrounded parenthetical Bible citations from ``answer``."""

    def _clean_paren(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if ":" not in inner:
            return match.group(0)

        parts = re.split(r"[؛;]", inner)
        kept_parts: list[str] = []
        had_any_bible_ref = False
        inherited: str | None = None

        for part in parts:
            stripped_part = part.strip()
            if not stripped_part:
                continue
            seg_refs, inherited = _extract_refs_from_segment(
                stripped_part,
                inherited_book=inherited,
            )
            if not seg_refs:
                kept_parts.append(stripped_part)
                continue
            had_any_bible_ref = True
            if all(is_bible_ref_grounded(r, by_book_chapter, swapped_pairs) for r in seg_refs):
                kept_parts.append(stripped_part)

        if not had_any_bible_ref:
            return match.group(0)
        if not kept_parts:
            return ""
        return "(" + "؛ ".join(kept_parts) + ")"

    cleaned = PAREN_GROUP_RE.sub(_clean_paren, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([،,؛.!؟])", r"\1", cleaned)
    return cleaned.strip()


def verify_answer(
    answer: str,
    source_texts: Iterable[str],
    *,
    strip_ungrounded: bool = False,
    retried: bool = False,
) -> tuple[str, VerificationReport]:
    """Run deterministic terminology sanitization, bullet cleanup, and verse grounding check."""
    sanitized, terminology_fixes = sanitize_theological_terms(answer)
    formatted, formatting_fixed = normalize_markdown_bullets(sanitized)

    by_book_chapter, swapped_pairs = _build_source_verse_index(source_texts)
    answer_refs = extract_bible_refs(formatted, parenthetical_only=True)

    verified_verses: list[str] = []
    ungrounded_verses: list[str] = []
    seen_verified: set[str] = set()
    seen_ungrounded: set[str] = set()

    for ref in answer_refs:
        if is_bible_ref_grounded(ref, by_book_chapter, swapped_pairs):
            if ref.raw_text not in seen_verified:
                seen_verified.add(ref.raw_text)
                verified_verses.append(ref.raw_text)
        else:
            if ref.raw_text not in seen_ungrounded:
                seen_ungrounded.add(ref.raw_text)
                ungrounded_verses.append(ref.raw_text)

    final_answer = formatted
    warnings: list[str] = []

    if ungrounded_verses:
        if strip_ungrounded:
            final_answer = strip_ungrounded_bible_citations(
                formatted,
                by_book_chapter,
                swapped_pairs,
            )
            refs_joined = "، ".join(ungrounded_verses)
            warnings.append(
                f"تمت إزالة شواهد كتابية غير مطابقة حرفيًا للنصوص المسترجعة: {refs_joined}."
            )
        else:
            refs_joined = "، ".join(ungrounded_verses)
            warnings.append(
                f"تم رصد شواهد كتابية غير موجودة في النصوص المسترجعة: {refs_joined}."
            )

    report = VerificationReport(
        passed=len(ungrounded_verses) == 0,
        terminology_fixes=terminology_fixes,
        formatting_fixed=formatting_fixed,
        verified_verses=verified_verses,
        ungrounded_verses=ungrounded_verses,
        retried=retried,
        warnings=warnings,
    )
    return final_answer, report
