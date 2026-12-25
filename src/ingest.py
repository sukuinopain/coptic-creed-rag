"""Polite HTML ingestion and extraction for Arabic Coptic creed Q&A pages.

Reads verified URLs from ``data/sources.txt``, caches raw HTML bytes locally in
``data/raw/html/``, handles legacy Arabic encodings (UTF-8 and Windows-1256),
and writes structured raw Q&A records to ``data/raw/extracted.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlparse

import charset_normalizer
import requests
from bs4 import BeautifulSoup, Comment, Tag

DEFAULT_SOURCES_PATH = Path("data/sources.txt")
DEFAULT_HTML_DIR = Path("data/raw/html")
DEFAULT_OUTPUT_PATH = Path("data/raw/extracted.jsonl")

DEFAULT_BOOK = "موقع الأنبا تكلا هيمانوت - قسم الأسئلة والأجوبة"
EMAILS_SERIES_BOOK = "سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)"
DEFAULT_SECTION = "أسئلة لاهوتية وعقيدية"
DEFAULT_FAQ_AUTHOR = "موقع الأنبا تكلاهيمانوت"
DEFAULT_FAQ_BOOK_ID = "st_takla_faq_theology"
DEFAULT_AUTHOR: str | None = None
DEFAULT_DELAY_SECONDS = 1.5
DEFAULT_TIMEOUT_SECONDS = 20

USER_AGENT = (
    "CopticCreedRAG-Research/0.1 "
    "(+educational-arabic-rag; polite-rate-limited-fetcher)"
)

# Candidate content container selectors ordered from most specific to most general.
CONTENT_SELECTORS: tuple[str, ...] = (
    "div#bodytext",
    "article",
    "main",
    "[itemprop='articleBody']",
    "#article-body",
    "#main-content",
    ".article-body",
    ".article-content",
    ".entry-content",
    ".post-content",
    ".main-content",
    "div#content",
    "div.content",
    "td.content",
)

# Tags stripped completely before extracting text from the content container.
NOISE_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "iframe",
    "form",
    "header",
    "footer",
    "nav",
    "aside",
    "svg",
    "button",
    "input",
    "select",
    "textarea",
)

# Class/ID tokens that indicate non-content boilerplate blocks.
NOISE_ATTR_RE = re.compile(
    r"(?:^|[\s_\-])("
    r"nav|navbar|menu|sidebar|footer|header|breadcrumb|breadcrumbs|"
    r"ad|ads|advert|banner|sponsor|social|share|sharing|print|"
    r"related|recommend|comments|comment|search|pagination|pager|"
    r"copyright|disclaimer"
    r")(?:$|[\s_\-])",
    re.IGNORECASE,
)

# Trailing boilerplate prefixes commonly found at the bottom of Arabic article pages.
TRAILING_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "انظر أيضاً",
    "انظر أيضا",
    "اقرأ أيضاً",
    "اقرأ أيضا",
    "مواضيع ذات صلة",
    "مقالات ذات صلة",
    "صفحات ذات صلة",
    "روابط ذات صلة",
    "المزيد عن",
    "شارك المقال",
    "جميع الحقوق محفوظة",
    "الكتاب المقدس: بحث",
    "موقع الأنبا تكلا",
)

# Regexes for encoding detection, Arabic text scoring, and Q&A splitting.
META_CHARSET_RE = re.compile(
    rb"<meta[^>]+charset\s*=\s*['\"]?\s*([a-zA-Z0-9_\-]+)",
    re.IGNORECASE,
)
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
ARABIC_INDIC_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

TITLE_SITE_SUFFIX_RE = re.compile(
    r"\s*(?:\||\-|–|—)\s*(?:St-Takla\.org|موقع الأنبا تكلا.*|الأنبا تكلا.*)$",
    re.IGNORECASE,
)

TITLE_QUESTION_NUM_RE = re.compile(
    r"^\s*(?:سؤال\s*(?:رقم\s*)?|س\s*)?([0-9٠-٩]{1,4})\s*[:\-–—\.\)]"
)
URL_STEM_QUESTION_NUM_RE = re.compile(r"(?:^|__|_)(\d{1,4})(?:-|_|__|$)")
GENERIC_SITE_AUTHOR_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?st-takla\.org$|"
    r"^(?:موقع\s+)?(?:الأنبا\s+تكلا(?:\s*هيمانوت)?)$",
    re.IGNORECASE,
)
REFERENCE_ITEM_RE = re.compile(r"^\s*(?:ال)?مرجع\s*[:\-–—]\s*")
FOOTNOTE_SITE_BOILERPLATE_RE = re.compile(
    r"\s*لهذه الصفحة هنا في\s+موقع الأنبا تكلا\s*هيمانوت\s*:?"
)
IMAGE_CAPTION_PREFIX_RE = re.compile(
    r"^\s*(?:St-Takla\.org\s+Image\s*:|صورة\s+في\s+موقع\s+الأنبا\s+تكلا\s*:)",
    re.IGNORECASE,
)
IMAGE_CAPTION_ANY_RE = re.compile(
    r"(?:St-Takla\.org\s+Image\s*:|صورة\s+في\s+موقع\s+الأنبا\s+تكلا\s*:)",
    re.IGNORECASE,
)
DECORATIVE_SEPARATOR_RE = re.compile(r"^[\s_\-=*•·~]+$")
BR_SENTINEL = "\x00BR\x00"

# Optional Arabic diacritics allowed between letters in marker headings.
_DIACRITICS = r"[\u064B-\u065F\u0670]*"
QUESTION_MARKER_RE = re.compile(
    rf"^\s*(?:نص\s+)?(?:ال)?س{_DIACRITICS}ؤ{_DIACRITICS}ا{_DIACRITICS}ل"
    rf"(?:\s*[0-9٠-٩]{{1,4}})?\s*[:\-–—]?\s*"
    r"|^\s*س\s*[:\-–—]\s*"
)
ANSWER_MARKER_RE = re.compile(
    rf"^\s*(?:ال)?[إأا]{_DIACRITICS}ج{_DIACRITICS}ا{_DIACRITICS}ب{_DIACRITICS}[ةه]"
    r"(?:\s+قداسة\s+البابا(?:\s+شنودة(?:\s+الثالث)?)?)?"
    r"(?:\s*\([0-9٠-٩]+\))?\s*[:\-–—]?\s*"
    rf"|^\s*(?:ال)?ج{_DIACRITICS}و{_DIACRITICS}ا{_DIACRITICS}ب\s*[:\-–—]?\s*"
    r"|^\s*رد\s+قداسة\s+البابا(?:\s+شنودة(?:\s+الثالث)?)?\s*[:\-–—]?\s*"
    r"|^\s*ج\s*[:\-–—]\s*"
)


@dataclass(frozen=True)
class SourceEntry:
    """A single target URL entry parsed from ``data/sources.txt``."""

    url: str
    section_override: str | None = None
    line_number: int = 0


@dataclass
class ExtractedRecord:
    """Structured raw Q&A or book-chapter record written to ``data/raw/extracted.jsonl``."""

    doc_id: str
    url: str
    book: str
    section: str
    author: str | None
    question_number: int | None
    question_title: str
    question_text: str
    answer_text: str
    references: list[str]
    raw_html_path: str
    encoding: str
    fetched_at: str
    source_type: str = "faq"
    book_id: str = DEFAULT_FAQ_BOOK_ID
    book_title: str = ""
    chapter_title: str = ""
    default_topic: str | None = None


@dataclass
class ParseDiagnostics:
    """Detailed parsing metrics printed in ``--inspect-first`` mode."""

    meta_charset: str | None
    http_charset: str | None
    detected_encoding: str
    encoding_reason: str
    matched_selector: str
    breadcrumbs: list[str]
    raw_meta_author: str | None
    split_mode: str
    paragraph_count: int
    inline_link_count: int
    stripped_boilerplate_lines: list[str]
    warnings: list[str]


def configure_stdio_utf8() -> None:
    """Ensure Arabic text prints cleanly in Windows PowerShell 5.1."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass


def load_sources(sources_path: Path) -> list[SourceEntry]:
    """Read URLs (and optional ``| section`` overrides) from a text file."""
    if not sources_path.exists():
        raise FileNotFoundError(f"Sources file not found: {sources_path}")

    entries: list[SourceEntry] = []
    seen_urls: set[str] = set()

    with sources_path.open("r", encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            section_override: str | None = None
            if "|" in line:
                url_part, section_part = line.split("|", 1)
                url = url_part.strip()
                section_override = section_part.strip() or None
            else:
                url = line

            if not url.startswith(("http://", "https://")):
                print(
                    f"[WARN] Line {line_number}: skipping non-HTTP(S) line: {url!r}",
                    file=sys.stderr,
                )
                continue

            if url in seen_urls:
                print(
                    f"[WARN] Line {line_number}: duplicate URL skipped: {url}",
                    file=sys.stderr,
                )
                continue

            seen_urls.add(url)
            entries.append(
                SourceEntry(
                    url=url,
                    section_override=section_override,
                    line_number=line_number,
                )
            )

    return entries


def make_doc_id(url: str) -> str:
    """Create a deterministic, Windows-safe document ID from a URL."""
    parsed = urlparse(url)
    raw_stem = Path(unquote(parsed.path)).stem
    safe_stem = re.sub(r"[^A-Za-z0-9]+", "_", raw_stem).strip("_").lower()
    if len(safe_stem) > 56:
        safe_stem = safe_stem[:56].rstrip("_")
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    if safe_stem:
        return f"{safe_stem}__{url_hash}"
    return f"page__{url_hash}"


def normalize_charset_name(charset: str | None) -> str | None:
    """Normalize common charset aliases to canonical Python codec names."""
    if not charset:
        return None
    cleaned = charset.strip().lower().strip("\"'")
    aliases = {
        "utf8": "utf-8",
        "utf-8": "utf-8",
        "cp1256": "windows-1256",
        "windows-1256": "windows-1256",
        "win-1256": "windows-1256",
        "arabic": "windows-1256",
        "iso-8859-6": "iso-8859-6",
        "latin1": "iso-8859-1",
        "latin-1": "iso-8859-1",
        "iso-8859-1": "iso-8859-1",
    }
    return aliases.get(cleaned, cleaned)


def extract_meta_charset(raw_bytes: bytes) -> str | None:
    """Inspect the first 4 KB of raw HTML bytes for a declared meta charset."""
    head = raw_bytes[:4096]
    match = META_CHARSET_RE.search(head)
    if not match:
        return None
    try:
        declared = match.group(1).decode("ascii", errors="ignore")
    except Exception:  # noqa: BLE001
        return None
    return normalize_charset_name(declared)


def decode_html(
    raw_bytes: bytes,
    http_charset: str | None = None,
) -> tuple[str, str, str, str | None]:
    """Decode raw HTML bytes handling both UTF-8 and legacy Windows-1256 pages.

    Returns ``(decoded_html, chosen_encoding, reason, meta_charset)``.
    """
    meta_charset = extract_meta_charset(raw_bytes)
    norm_http = normalize_charset_name(http_charset)

    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes.decode("utf-8-sig", errors="replace"), "utf-8-sig", "bom", meta_charset

    # Strict UTF-8 succeeds on real UTF-8 pages and almost always fails on
    # legacy windows-1256 Arabic byte streams.
    try:
        utf8_text = raw_bytes.decode("utf-8")
        if ARABIC_CHAR_RE.search(utf8_text) or meta_charset == "utf-8" or norm_http == "utf-8":
            return utf8_text, "utf-8", "strict-utf8", meta_charset
    except UnicodeDecodeError:
        utf8_text = None

    # Prefer declared legacy Arabic charsets next.
    for source_label, candidate in (
        ("meta-charset", meta_charset),
        ("http-header", norm_http if norm_http != "iso-8859-1" else None),
    ):
        if not candidate:
            continue
        try:
            decoded = raw_bytes.decode(candidate)
            return decoded, candidate, source_label, meta_charset
        except (LookupError, UnicodeDecodeError):
            continue

    # Fall back to charset-normalizer detection.
    best = charset_normalizer.from_bytes(raw_bytes).best()
    if best is not None:
        detected = normalize_charset_name(best.encoding) or best.encoding
        return str(best), detected, "charset-normalizer", meta_charset

    # Final safe fallback.
    if utf8_text is not None:
        return utf8_text, "utf-8", "ascii-or-utf8-fallback", meta_charset

    win1256_text = raw_bytes.decode("windows-1256", errors="replace")
    if ARABIC_CHAR_RE.search(win1256_text):
        return win1256_text, "windows-1256", "windows-1256-fallback", meta_charset

    return (
        raw_bytes.decode("utf-8", errors="replace"),
        "utf-8",
        "utf8-replace-fallback",
        meta_charset,
    )


def fetch_html_bytes(
    session: requests.Session,
    url: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = 2,
) -> tuple[bytes, str | None, int]:
    """Fetch raw HTML bytes politely with basic retry on transient failures."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            http_charset: str | None = None
            content_type = response.headers.get("Content-Type", "")
            charset_match = re.search(r"charset=([^\s;]+)", content_type, re.IGNORECASE)
            if charset_match:
                http_charset = charset_match.group(1)
            return response.content, http_charset, response.status_code
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
    assert last_error is not None
    raise last_error


def _normalize_single_line(text: str) -> str:
    """Collapse all whitespace (including HTML source line wraps) to single spaces."""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _normalize_inline_ws(text: str) -> str:
    """Normalize whitespace inside a paragraph while honoring explicit <br> line breaks."""
    cleaned = text.replace("\xa0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    parts = [part.strip() for part in cleaned.split(BR_SENTINEL)]
    return "\n".join(part for part in parts if part)


def _extract_breadcrumbs(soup: BeautifulSoup) -> list[str]:
    """Extract breadcrumb link labels before navigation containers are removed."""
    breadcrumb_selectors = (
        "[class*='bread']",
        "[id*='bread']",
        "nav[aria-label*='bread' i]",
        "ol.breadcrumb",
    )
    for selector in breadcrumb_selectors:
        node = soup.select_one(selector)
        if node is None:
            continue
        crumbs = [
            _normalize_inline_ws(a.get_text())
            for a in node.find_all(["a", "span", "li"])
            if _normalize_inline_ws(a.get_text())
        ]
        # Deduplicate adjacent identical strings from nested <li><a>...</a></li>.
        deduped: list[str] = []
        for crumb in crumbs:
            if not deduped or deduped[-1] != crumb:
                deduped.append(crumb)
        if deduped:
            return deduped
    return []


def _extract_question_title(soup: BeautifulSoup, container: Tag | None) -> str:
    """Extract the cleanest available question title from headings or page metadata."""
    candidates: list[str] = []
    if container is not None:
        for heading_tag in ("h1", "h2"):
            heading = container.find(heading_tag)
            if heading is not None:
                text = _normalize_inline_ws(heading.get_text())
                if text:
                    candidates.append(text)

    for heading_tag in ("h1", "h2"):
        heading = soup.find(heading_tag)
        if heading is not None:
            text = _normalize_inline_ws(heading.get_text())
            if text:
                candidates.append(text)

    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        candidates.append(_normalize_inline_ws(str(og_title["content"])))

    if soup.title and soup.title.string:
        candidates.append(_normalize_inline_ws(soup.title.string))

    for candidate in candidates:
        cleaned = _normalize_single_line(
            TITLE_SITE_SUFFIX_RE.sub("", candidate)
        ).strip(" -–—|:")
        if cleaned:
            return cleaned
    return ""


def _extract_question_number(title: str, url: str) -> int | None:
    """Extract an optional question number from the title or URL filename stem."""
    title_match = TITLE_QUESTION_NUM_RE.search(title)
    if title_match:
        num = int(title_match.group(1).translate(ARABIC_INDIC_TRANS))
        if 1 <= num <= 5000:
            return num

    stem = Path(unquote(urlparse(url).path)).stem
    match = URL_STEM_QUESTION_NUM_RE.search(stem)
    if match:
        num = int(match.group(1))
        if 1 <= num <= 5000 and not (1900 <= num <= 2099):
            return num
    return None


def _extract_author(soup: BeautifulSoup) -> tuple[str | None, str | None]:
    """Extract explicit author metadata if present, ignoring generic site credits."""
    meta_author = soup.find("meta", attrs={"name": re.compile(r"^author$", re.IGNORECASE)})
    raw_meta = (
        _normalize_inline_ws(str(meta_author["content"]))
        if meta_author and meta_author.get("content")
        else None
    )
    if raw_meta and not GENERIC_SITE_AUTHOR_RE.match(raw_meta):
        return raw_meta, raw_meta
    return DEFAULT_AUTHOR, raw_meta


def _extract_book(breadcrumbs: list[str], section: str, question_title: str) -> str:
    """Infer book/source name from breadcrumbs when explicit, else default FAQ source."""
    for crumb in breadcrumbs:
        if crumb in (section, question_title):
            continue
        if any(marker in crumb for marker in ("كتاب", "سنوات مع أسئلة الناس")):
            return crumb
    return DEFAULT_BOOK


def _is_noise_tag(tag: Tag) -> bool:
    """Return True if a tag's class/id strongly indicates boilerplate or navigation."""
    if tag.name in ("html", "body"):
        return False
    classes = " ".join(tag.get("class") or [])
    tag_id = str(tag.get("id") or "")
    combined = f"{classes} {tag_id}".strip()
    if not combined:
        return False
    return bool(NOISE_ATTR_RE.search(combined))


def _arabic_char_count(text: str) -> int:
    return len(ARABIC_CHAR_RE.findall(text))


def _select_content_container(soup: BeautifulSoup) -> tuple[Tag, str]:
    """Select the main content container using explicit selectors then text-density fallback."""
    for selector in CONTENT_SELECTORS:
        matches = soup.select(selector)
        if not matches:
            continue
        best = max(matches, key=lambda tag: _arabic_char_count(tag.get_text()))
        if _arabic_char_count(best.get_text()) >= 80:
            return best, selector

    # Heuristic fallback: choose the tightest block holding the bulk of Arabic paragraphs.
    root = soup.body if soup.body is not None else soup
    total_arabic = _arabic_char_count(root.get_text())
    best_tag: Tag = root
    best_score = -1.0

    for candidate in root.find_all(["article", "main", "section", "div", "td"]):
        if _is_noise_tag(candidate):
            continue
        text = candidate.get_text()
        ar_chars = _arabic_char_count(text)
        if ar_chars < 80:
            continue
        # Penalize link-heavy menus/directories while keeping inline verse links safe.
        link_ar = sum(_arabic_char_count(a.get_text()) for a in candidate.find_all("a"))
        link_ratio = link_ar / max(ar_chars, 1)
        if link_ratio > 0.65:
            continue
        p_count = len(candidate.find_all("p"))
        depth = len(list(candidate.parents))
        coverage_bonus = 1.0 if total_arabic == 0 or ar_chars >= 0.45 * total_arabic else 0.5
        # Prefer richer Arabic prose, paragraph structure, and tighter (deeper) containers.
        score = ar_chars * (1.0 - 0.5 * link_ratio) * coverage_bonus + p_count * 40 + depth * 15
        if score > best_score:
            best_score = score
            best_tag = candidate

    desc = best_tag.name
    if best_tag.get("id"):
        desc += f"#{best_tag['id']}"
    elif best_tag.get("class"):
        desc += "." + ".".join(best_tag["class"][:2])
    return best_tag, f"heuristic:{desc}"


def _extract_top_banner(container: Tag) -> tuple[str | None, str | None]:
    """Extract St-Takla's top series/section banner and remove it from the body container."""
    first_p = container.find("p")
    if first_p is None:
        return None, None

    raw_text = _normalize_single_line(first_p.get_text(" "))
    if "سنوات مع إيميلات الناس" not in raw_text:
        return None, None

    banner_book = EMAILS_SERIES_BOOK
    banner_section: str | None = None

    links = [_normalize_single_line(a.get_text()) for a in first_p.find_all("a")]
    links = [label for label in links if label]
    for label in links:
        if "سنوات مع إيميلات الناس" not in label and ARABIC_CHAR_RE.search(label):
            banner_section = label
            break

    if banner_section is None:
        remainder = raw_text.replace("سنوات مع إيميلات الناس!", "").replace(
            "سنوات مع إيميلات الناس", ""
        )
        remainder = remainder.strip(" -–—|:")
        if ARABIC_CHAR_RE.search(remainder):
            banner_section = remainder

    first_p.decompose()
    return banner_book, banner_section


def _extract_lookup_related_block(container: Tag) -> tuple[list[str], list[str]]:
    """Extract reference items from St-Takla's Look-Up block and strip related cross-links."""
    references: list[str] = []
    stripped_links: list[str] = []

    lookup_imgs: list[Tag] = []
    for img in container.find_all("img"):
        src = str(img.get("src") or "")
        alt = str(img.get("alt") or "")
        if "look-up" in src.lower() or "إذا أردت المزيد عن هذا الموضوع" in alt:
            lookup_imgs.append(img)

    for img in lookup_imgs:
        if img.parent is None:
            continue

        next_ul = img.find_next("ul")
        if next_ul is not None and container in next_ul.parents:
            for li in next_ul.find_all("li"):
                item_text = _normalize_single_line(li.get_text())
                if not item_text:
                    continue
                if REFERENCE_ITEM_RE.match(item_text):
                    cleaned_ref = REFERENCE_ITEM_RE.sub("", item_text, count=1).strip()
                    if cleaned_ref and cleaned_ref not in references:
                        references.append(cleaned_ref)
                else:
                    stripped_links.append(item_text[:120])
            next_ul.decompose()

        parent = img.parent
        if parent is not None and parent.name == "p" and not _normalize_single_line(
            parent.get_text()
        ):
            parent.decompose()
        else:
            img.decompose()

    return references, stripped_links


def _strip_image_caption_blocks(container: Tag) -> list[str]:
    """Remove St-Takla gallery image-caption tables/figures from the article body."""
    stripped: list[str] = []
    for block in list(container.find_all(["table", "figure"])):
        if block.parent is None:
            continue
        if block.name == "table" and block.find("table") is not None:
            continue
        if block.find("img") is None:
            continue
        text = _normalize_single_line(block.get_text(" "))
        if IMAGE_CAPTION_ANY_RE.search(text):
            stripped.append(text[:120])
            block.decompose()
    return stripped


def _clean_container_in_place(container: Tag) -> None:
    """Strip non-content tags and comments from container while keeping inline <a> text."""
    for comment in container.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    for tag_name in NOISE_TAGS:
        for tag in container.find_all(tag_name):
            tag.decompose()

    # Remove nested boilerplate divs/lists/tables without touching inline <a> tags.
    for tag in list(container.find_all(["div", "section", "ul", "ol", "table", "p"])):
        if tag is container or tag.parent is None:
            continue
        if _is_noise_tag(tag):
            tag.decompose()


def _collect_block_paragraphs(
    node: Tag,
    block_tags: set[str],
    out: list[str],
) -> None:
    """Recursively extract paragraphs in document order without dropping text around nested blocks.

    Legacy FrontPage HTML occasionally leaves ``<p>`` unclosed before footnotes or subheadings,
    causing ``lxml`` to nest subsequent ``<p>``/``<h6>`` tags inside an earlier ``<p>``.
    Flushing inline siblings before recursing into nested block elements preserves every
    paragraph exactly once without duplication.
    """
    from bs4 import NavigableString

    inline_buf: list[str] = []

    def _flush() -> None:
        if not inline_buf:
            return
        text = _normalize_inline_ws("".join(inline_buf))
        inline_buf.clear()
        text = FOOTNOTE_SITE_BOILERPLATE_RE.sub("", text).strip()
        if text and not DECORATIVE_SEPARATOR_RE.match(text):
            out.append(text)

    for child in node.children:
        if isinstance(child, NavigableString):
            inline_buf.append(str(child))
        elif isinstance(child, Tag):
            if child.name in block_tags or child.find(list(block_tags)) is not None:
                _flush()
                _collect_block_paragraphs(child, block_tags, out)
            else:
                inline_buf.append(child.get_text())

    _flush()


def _extract_paragraphs(container: Tag) -> tuple[list[str], int, list[str]]:
    """Extract clean paragraphs from a cleaned container, preserving inline link text.

    Returns ``(paragraphs, inline_link_count, stripped_boilerplate_lines)``.
    """
    inline_link_count = len(container.find_all("a"))

    for br in container.find_all("br"):
        br.replace_with(BR_SENTINEL)

    block_tags = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"}
    raw_paragraphs: list[str] = []

    if container.find(list(block_tags)) is not None:
        _collect_block_paragraphs(container, block_tags, raw_paragraphs)
    else:
        # Fallback for legacy HTML that uses plain text + <br> without <p> tags.
        whole = container.get_text(BR_SENTINEL)
        for chunk in whole.split(BR_SENTINEL + BR_SENTINEL):
            text = _normalize_inline_ws(chunk)
            text = FOOTNOTE_SITE_BOILERPLATE_RE.sub("", text).strip()
            if text and not DECORATIVE_SEPARATOR_RE.match(text):
                raw_paragraphs.append(text)

    # Filter trailing boilerplate sections (e.g., "انظر أيضاً", copyright footers).
    kept: list[str] = []
    stripped_boilerplate: list[str] = []
    hit_trailing_section = False

    for para in raw_paragraphs:
        if IMAGE_CAPTION_PREFIX_RE.match(para):
            stripped_boilerplate.append(para[:120])
            continue
        if any(para.startswith(prefix) for prefix in TRAILING_BOILERPLATE_PREFIXES):
            hit_trailing_section = True
            stripped_boilerplate.append(para[:120])
            continue
        if hit_trailing_section:
            stripped_boilerplate.append(para[:120])
            continue
        kept.append(para)

    return kept, inline_link_count, stripped_boilerplate


def split_question_and_answer(
    paragraphs: list[str],
    question_title: str,
) -> tuple[str, str, str]:
    """Separate question_text and answer_text when explicit Arabic Q/A markers exist."""
    if not paragraphs:
        return question_title, "", "empty_body"

    working = list(paragraphs)
    # Avoid duplicating the exact question title if it was repeated as the first block.
    if question_title and working and working[0] == question_title:
        working = working[1:]

    if not working:
        return question_title, "", "title_only"

    answer_idx: int | None = None
    for idx, para in enumerate(working):
        if ANSWER_MARKER_RE.match(para):
            answer_idx = idx
            break

    if answer_idx is not None:
        pre_answer = working[:answer_idx]
        # If an explicit "سؤال:" paragraph appears before the answer, discard any
        # leading banner/title echoes that preceded it.
        q_start_idx = 0
        for idx, para in enumerate(pre_answer):
            if QUESTION_MARKER_RE.match(para):
                q_start_idx = idx
                break

        q_parts: list[str] = []
        for idx, para in enumerate(pre_answer[q_start_idx:]):
            cleaned = QUESTION_MARKER_RE.sub("", para, count=1).strip() if idx == 0 else para
            if cleaned:
                q_parts.append(cleaned)

        a_parts: list[str] = []
        first_answer = ANSWER_MARKER_RE.sub("", working[answer_idx], count=1).strip()
        if first_answer:
            a_parts.append(first_answer)
        a_parts.extend(working[answer_idx + 1 :])

        question_text = "\n\n".join(q_parts).strip() or question_title
        answer_text = "\n\n".join(a_parts).strip()
        return question_text, answer_text, "explicit_markers"

    for idx, para in enumerate(working[:-1]):
        if QUESTION_MARKER_RE.match(para):
            first_q = QUESTION_MARKER_RE.sub("", para, count=1).strip() or question_title
            answer_text = "\n\n".join(working[idx + 1 :]).strip()
            return first_q, answer_text, "question_prefix_only"

    return question_title, "\n\n".join(working).strip(), "title_as_question"


def parse_html_document(
    raw_bytes: bytes,
    entry: SourceEntry,
    raw_html_path: Path,
    fetched_at: str,
    http_charset: str | None = None,
) -> tuple[ExtractedRecord, ParseDiagnostics]:
    """Decode and parse one raw HTML page into an ``ExtractedRecord`` and diagnostics."""
    html_text, encoding, encoding_reason, meta_charset = decode_html(
        raw_bytes,
        http_charset=http_charset,
    )
    soup = BeautifulSoup(html_text, "lxml")

    breadcrumbs = _extract_breadcrumbs(soup)
    author, raw_meta_author = _extract_author(soup)
    container, matched_selector = _select_content_container(soup)
    question_title = _extract_question_title(soup, container)

    banner_book, banner_section = _extract_top_banner(container)
    references, lookup_stripped = _extract_lookup_related_block(container)
    caption_stripped = _strip_image_caption_blocks(container)
    _clean_container_in_place(container)
    paragraphs, inline_link_count, trailing_stripped = _extract_paragraphs(container)
    stripped_boilerplate = lookup_stripped + caption_stripped + trailing_stripped
    question_text, answer_text, split_mode = split_question_and_answer(
        paragraphs,
        question_title,
    )
    question_number = _extract_question_number(question_title, entry.url)

    section = entry.section_override or banner_section or DEFAULT_SECTION
    if not entry.section_override and not banner_section and len(breadcrumbs) >= 2:
        # Use the most specific non-title breadcrumb if it contains Arabic text.
        for crumb in reversed(breadcrumbs[:-1]):
            if ARABIC_CHAR_RE.search(crumb) and crumb != question_title:
                section = crumb
                break

    book = banner_book or _extract_book(breadcrumbs, section, question_title)

    warnings: list[str] = []
    if not question_title:
        warnings.append("Empty question_title")
    if _arabic_char_count(answer_text) < 40:
        warnings.append("Very short or empty Arabic answer_text — verify content selector")
    if "\ufffd" in question_title or "\ufffd" in answer_text:
        warnings.append("Replacement character U+FFFD detected — verify page encoding")

    record = ExtractedRecord(
        doc_id=make_doc_id(entry.url),
        url=entry.url,
        book=book,
        section=section,
        author=author or DEFAULT_FAQ_AUTHOR,
        question_number=question_number,
        question_title=question_title,
        question_text=question_text,
        answer_text=answer_text,
        references=references,
        raw_html_path=raw_html_path.as_posix(),
        encoding=encoding,
        fetched_at=fetched_at,
        source_type="faq",
        book_id=DEFAULT_FAQ_BOOK_ID,
        book_title=book,
        chapter_title=question_title,
    )
    diagnostics = ParseDiagnostics(
        meta_charset=meta_charset,
        http_charset=http_charset,
        detected_encoding=encoding,
        encoding_reason=encoding_reason,
        matched_selector=matched_selector,
        breadcrumbs=breadcrumbs,
        raw_meta_author=raw_meta_author,
        split_mode=split_mode,
        paragraph_count=len(paragraphs),
        inline_link_count=inline_link_count,
        stripped_boilerplate_lines=stripped_boilerplate,
        warnings=warnings,
    )
    return record, diagnostics


def _preview(text: str, max_chars: int = 260) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars].rstrip() + " ..."


def print_inspection_report(
    index: int,
    total: int,
    source_status: str,
    record: ExtractedRecord,
    diag: ParseDiagnostics,
) -> None:
    """Print a readable UTF-8 diagnostic summary for ``--inspect-first``."""
    print("=" * 78)
    print(f"[{index}/{total}] {source_status} | doc_id={record.doc_id}")
    print(f"URL        : {record.url}")
    print(f"Cache path : {record.raw_html_path}")
    print(
        f"Encoding   : {diag.detected_encoding} (reason={diag.encoding_reason}, "
        f"meta={diag.meta_charset}, http={diag.http_charset})"
    )
    print(
        f"Container  : {diag.matched_selector} | paragraphs={diag.paragraph_count} | "
        f"inline_links={diag.inline_link_count} | split={diag.split_mode}"
    )
    print(f"Breadcrumbs: {diag.breadcrumbs or '[]'}")
    print(f"Book/Source: {record.book}")
    print(f"Section    : {record.section}")
    print(f"Author     : {record.author} (meta_author={diag.raw_meta_author!r})")
    print(f"Q Number   : {record.question_number}")
    print(f"Title      : {record.question_title}")
    print(f"References : {record.references}")
    print(f"Question   : {_preview(record.question_text, 260)}")
    print(f"Answer head: {_preview(record.answer_text, 300)}")
    if len(record.answer_text) > 300:
        tail = re.sub(r"\s+", " ", record.answer_text[-220:]).strip()
        print(f"Answer tail: ... {tail}")
    print(
        f"Stats      : q_words={len(record.question_text.split())} | "
        f"a_words={len(record.answer_text.split())} | "
        f"stripped_boilerplate={len(diag.stripped_boilerplate_lines)}"
    )
    if diag.stripped_boilerplate_lines:
        print(f"Boilerplate: {diag.stripped_boilerplate_lines[:3]}")
    if diag.warnings:
        for warning in diag.warnings:
            print(f"[WARN] {warning}")


def write_jsonl(records: Iterable[ExtractedRecord], output_path: Path) -> int:
    """Write extracted records as UTF-8 JSONL (``ensure_ascii=False``)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            count += 1
    return count


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch, cache, and extract Arabic creed Q&A HTML pages into "
            "data/raw/extracted.jsonl."
        ),
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=DEFAULT_SOURCES_PATH,
        help="Path to sources.txt containing one URL per line (default: data/sources.txt).",
    )
    parser.add_argument(
        "--html-dir",
        type=Path,
        default=DEFAULT_HTML_DIR,
        help="Directory for cached raw HTML files (default: data/raw/html).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSONL path (default: data/raw/extracted.jsonl).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help="Polite delay in seconds between live HTTP requests (default: 1.5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of URLs to process.",
    )
    parser.add_argument(
        "--inspect-first",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Inspect only the first N URLs, print extraction diagnostics, "
            "and skip writing extracted.jsonl unless --write is also set."
        ),
    )
    parser.add_argument(
        "--reparse-cached",
        action="store_true",
        help="Parse only already-cached HTML files without making any network requests.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-fetch HTML from the network even when a cached copy exists.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Also write extracted.jsonl when running with --inspect-first.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional books_manifest.json path to ingest theological books alongside FAQs.",
    )
    parser.add_argument(
        "--books-only",
        action="store_true",
        help="Ingest only books from --manifest (skip data/sources.txt FAQs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.reparse_cached and args.force_refresh:
        parser.error("--reparse-cached and --force-refresh cannot be used together.")

    entries: list[SourceEntry] = []
    if not args.books_only:
        try:
            entries = load_sources(args.sources)
        except FileNotFoundError as exc:
            if args.manifest is None:
                print(f"[ERROR] {exc}", file=sys.stderr)
                return 1

    if not entries and args.manifest is None:
        print(
            f"[INFO] No URLs found in {args.sources}. "
            "Paste verified URLs (one per line) and re-run.",
        )
        return 0

    inspect_mode = args.inspect_first is not None
    effective_limit = args.inspect_first if inspect_mode else args.limit
    if effective_limit is not None:
        entries = entries[: max(0, effective_limit)]

    args.html_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ar,en;q=0.8",
        }
    )

    records: list[ExtractedRecord] = []
    network_requests = 0
    cache_hits = 0
    failures = 0

    for idx, entry in enumerate(entries, start=1):
        doc_id = make_doc_id(entry.url)
        cache_path = args.html_dir / f"{doc_id}.html"
        http_charset: str | None = None
        source_status: str

        if cache_path.exists() and not args.force_refresh:
            raw_bytes = cache_path.read_bytes()
            fetched_at = datetime.fromtimestamp(
                cache_path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat()
            cache_hits += 1
            source_status = "CACHED"
        elif args.reparse_cached:
            print(
                f"[SKIP] Not cached yet (reparse-cached mode): {entry.url}",
                file=sys.stderr,
            )
            continue
        else:
            if network_requests > 0 and args.delay > 0:
                time.sleep(args.delay)
            try:
                raw_bytes, http_charset, status_code = fetch_html_bytes(
                    session,
                    entry.url,
                )
            except requests.RequestException as exc:
                failures += 1
                print(
                    f"[ERROR] Failed to fetch ({idx}/{len(entries)}) {entry.url}: {exc}",
                    file=sys.stderr,
                )
                continue
            cache_path.write_bytes(raw_bytes)
            fetched_at = datetime.now(timezone.utc).isoformat()
            network_requests += 1
            source_status = f"HTTP {status_code}"

        record, diag = parse_html_document(
            raw_bytes=raw_bytes,
            entry=entry,
            raw_html_path=cache_path,
            fetched_at=fetched_at,
            http_charset=http_charset,
        )
        records.append(record)

        if inspect_mode:
            print_inspection_report(idx, len(entries), source_status, record, diag)
        else:
            print(
                f"[{idx}/{len(entries)}] {source_status} | {record.doc_id} | "
                f"enc={diag.detected_encoding} | split={diag.split_mode} | "
                f"title={_preview(record.question_title, 70)}"
            )

    if args.manifest is not None and not inspect_mode:
        from src.adapters import ingest_manifest

        book_records = ingest_manifest(
            manifest_path=args.manifest,
            html_dir=args.html_dir,
            delay=args.delay,
            reparse_cached=args.reparse_cached,
            force_refresh=args.force_refresh,
            limit_per_book=args.limit,
        )
        records.extend(book_records)

    should_write = (not inspect_mode) or args.write
    if should_write and records:
        written = write_jsonl(records, args.output)
        print(f"\nWrote {written} records to {args.output}")
    elif inspect_mode:
        print(
            f"\nInspection complete ({len(records)} pages; {network_requests} fetched, "
            f"{cache_hits} cached, {failures} failed). "
            "No JSONL written (use --write or run without --inspect-first after confirming)."
        )

    return 1 if failures and not records else 0


if __name__ == "__main__":
    raise SystemExit(main())
