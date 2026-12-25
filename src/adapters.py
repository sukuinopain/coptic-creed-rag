"""Multi-source ingestion adapters for St-Takla online books and local Markdown/text libraries.

Supports:
- ``data/books_manifest.json`` declaring each book's metadata, adapter, URL allow/deny rules,
  and ``excluded_title_keywords`` (to exclude personal/social counseling Q&As so they never
  clash with the pastoral referral guardrail).
- ``StTaklaBookAdapter``: polite, cache-first chapter crawler/parser for St-Takla's HTML books.
- ``LocalMarkdownAdapter``: extensible local ``.md`` / ``.txt`` book adapter.
- Clean multi-Q&A splitting for ``source_type="book_qa"`` pages (e.g., *Years with the Questions
  of People*) with ``__q01`` / ``__q02`` suffixes on ``doc_id`` while keeping live ``url`` clean.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import unquote, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

from src.ingest import (
    ANSWER_MARKER_RE,
    ARABIC_CHAR_RE,
    DEFAULT_DELAY_SECONDS,
    DEFAULT_HTML_DIR,
    QUESTION_MARKER_RE,
    USER_AGENT,
    ExtractedRecord,
    _clean_container_in_place,
    _extract_breadcrumbs,
    _extract_lookup_related_block,
    _extract_paragraphs,
    _extract_question_number,
    _extract_question_title,
    _extract_top_banner,
    _normalize_single_line,
    _select_content_container,
    _strip_image_caption_blocks,
    decode_html,
    fetch_html_bytes,
    split_question_and_answer,
)
from src.preprocess import normalize_arabic_search

DEFAULT_MANIFEST_PATH = Path("data/books_manifest.json")
MIN_SUB_QA_WORDS = 25

SourceType = Literal["faq", "book", "book_qa"]
AdapterType = Literal["st_takla_book", "local_markdown"]

# Recurring St-Takla online book chapter navigation & header lines stripped during extraction.
BOOK_NAV_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:الصفحة|الفصل|المقال)\s+(?:التالية|السابقة|التالى|السابق)\b"),
    re.compile(r"^(?:العودة|ارجع|رجوع)\s+(?:إلى|الى|لـ?)\s*فهرس\b"),
    re.compile(r"^(?:←|→|«|»)?\s*فهرس\s+الكتاب\s*(?:←|→|«|»)?$"),
    re.compile(r"^(?:التالي|السابق)\s*[:\-–—]?\s*$"),
    re.compile(r"^قائمة\s+محتويات\s+الكتاب\b"),
    re.compile(r"^(?:مكتبة\s+الكتب\s+المسيحية\s*\|\s*)?كتب\s+قبطية(?:\s*\|\s*المكتبة\s+القبطية\s+الأرثوذكسية)?$"),
)

# Leading book title/author banner repeated at the top of every St-Takla book chapter body:
# e.g. "كتاب لاهوت المسيح - البابا شنودة الثالث" / "كتاب اللاهوت المقارن (1) - البابا شنودة الثالث"
BOOK_HEADER_BANNER_RE = re.compile(
    r"^كتاب\s+.{2,90}[-–—]\s*(?:قداسة\s+)?البابا\s+شنود[ةه]\s+الثالث\s*$"
)
# Printed book page number prefixes occasionally retained in St-Takla OCR/HTML: e.g. "ص 13 ..."
PRINTED_PAGE_PREFIX_RE = re.compile(r"^ص\s*\d{1,4}\s+(?=\S)")

YAML_FRONTMATTER_RE = re.compile(r"^\s*---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(frozen=True)
class BookManifestEntry:
    """One book source declaration loaded from ``data/books_manifest.json``."""

    book_id: str
    book_title: str
    author: str
    source_type: Literal["book", "book_qa"] = "book"
    adapter: AdapterType = "st_takla_book"
    index_url: str = ""
    local_path: str = ""
    allowed_url_prefixes: list[str] = field(default_factory=list)
    excluded_url_patterns: list[str] = field(default_factory=list)
    excluded_title_keywords: list[str] = field(default_factory=list)
    chapter_urls: list[str] = field(default_factory=list)
    section: str = ""
    default_topic: str | None = None
    enabled: bool = True


class SourceAdapter(Protocol):
    """Extensible adapter contract for ingesting multi-book or local theological sources."""

    adapter_name: str

    def ingest(
        self,
        entry: BookManifestEntry,
        *,
        html_dir: Path,
        delay: float = DEFAULT_DELAY_SECONDS,
        reparse_cached: bool = False,
        force_refresh: bool = False,
        limit: int | None = None,
    ) -> list[ExtractedRecord]:
        """Ingest all allowed chapters/Q&As for ``entry`` into ``ExtractedRecord`` objects."""


def normalize_http_url(url: str) -> str:
    """Normalize St-Takla URLs (https, canonical host, no query/fragment)."""
    parsed = urlparse(url.strip())
    scheme = "https" if parsed.scheme in ("http", "https", "") else parsed.scheme
    netloc = parsed.netloc.lower()
    if netloc == "www.st-takla.org":
        netloc = "st-takla.org"
    return urlunparse((scheme, netloc, parsed.path, "", "", ""))


def make_book_doc_id(book_id: str, identifier: str) -> str:
    """Build a deterministic, Windows-safe doc_id scoped to ``book_id``."""
    safe_book = re.sub(r"[^A-Za-z0-9]+", "_", book_id).strip("_").lower()[:32]
    raw_stem = Path(unquote(urlparse(identifier).path)).stem
    safe_stem = re.sub(r"[^A-Za-z0-9]+", "_", raw_stem).strip("_").lower()[:44]
    ident_hash = hashlib.sha256(f"{book_id}::{identifier}".encode("utf-8")).hexdigest()[:8]
    if safe_stem:
        return f"{safe_book}__{safe_stem}__{ident_hash}"
    return f"{safe_book}__ch__{ident_hash}"


def load_books_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> list[BookManifestEntry]:
    """Load and validate enabled/disabled book entries from ``data/books_manifest.json``."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Books manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_books = raw.get("books") if isinstance(raw, dict) else raw
    if not isinstance(raw_books, list):
        raise ValueError(f"Expected a JSON object with 'books' list in {manifest_path}")

    entries: list[BookManifestEntry] = []
    seen_ids: set[str] = set()
    for item in raw_books:
        if not isinstance(item, dict):
            continue
        book_id = str(item.get("book_id") or "").strip()
        book_title = str(item.get("book_title") or "").strip()
        author = str(item.get("author") or "").strip()
        if not book_id or not book_title or not author:
            raise ValueError(
                f"Manifest entry missing required book_id/book_title/author: {item!r}"
            )
        if book_id in seen_ids:
            raise ValueError(f"Duplicate book_id in manifest: {book_id!r}")
        seen_ids.add(book_id)

        source_type = str(item.get("source_type") or "book").strip()
        if source_type not in ("book", "book_qa"):
            raise ValueError(f"Invalid source_type {source_type!r} for book_id={book_id!r}")

        adapter = str(item.get("adapter") or "st_takla_book").strip()
        if adapter not in ("st_takla_book", "local_markdown"):
            raise ValueError(f"Unsupported adapter {adapter!r} for book_id={book_id!r}")

        entries.append(
            BookManifestEntry(
                book_id=book_id,
                book_title=book_title,
                author=author,
                source_type=source_type,  # type: ignore[arg-type]
                adapter=adapter,  # type: ignore[arg-type]
                index_url=str(item.get("index_url") or "").strip(),
                local_path=str(item.get("local_path") or "").strip(),
                allowed_url_prefixes=[
                    str(p).strip()
                    for p in (item.get("allowed_url_prefixes") or [])
                    if str(p).strip()
                ],
                excluded_url_patterns=[
                    str(p).strip()
                    for p in (item.get("excluded_url_patterns") or [])
                    if str(p).strip()
                ],
                excluded_title_keywords=[
                    str(k).strip()
                    for k in (item.get("excluded_title_keywords") or [])
                    if str(k).strip()
                ],
                chapter_urls=[
                    normalize_http_url(str(u))
                    for u in (item.get("chapter_urls") or [])
                    if str(u).strip()
                ],
                section=str(item.get("section") or book_title).strip(),
                default_topic=(
                    str(item["default_topic"]).strip()
                    if item.get("default_topic")
                    else None
                ),
                enabled=bool(item.get("enabled", True)),
            )
        )
    return entries


def matches_excluded_title(
    title_or_question: str,
    excluded_keywords: list[str],
) -> str | None:
    """Return the first matching normalized excluded keyword, or ``None`` if allowed."""
    if not excluded_keywords or not title_or_question:
        return None
    norm_text = normalize_arabic_search(title_or_question)
    if not norm_text:
        return None
    for kw in excluded_keywords:
        norm_kw = normalize_arabic_search(kw)
        if norm_kw and norm_kw in norm_text:
            return kw
    return None


def filter_book_nav_paragraphs(paragraphs: list[str]) -> list[str]:
    """Strip recurring book next/prev/TOC nav lines, top book banners, and printed page prefixes."""
    cleaned: list[str] = []
    for para in paragraphs:
        single = _normalize_single_line(para)
        if not single:
            continue
        if len(single.split()) <= 12 and any(pat.match(single) for pat in BOOK_NAV_LINE_PATTERNS):
            continue
        if len(cleaned) < 2 and BOOK_HEADER_BANNER_RE.match(single):
            continue
        stripped = PRINTED_PAGE_PREFIX_RE.sub("", para).strip()
        if stripped:
            cleaned.append(stripped)
    return cleaned


def split_multi_qa_paragraphs(
    paragraphs: list[str],
    *,
    min_qa_words: int = MIN_SUB_QA_WORDS,
) -> list[tuple[str, str, str]]:
    """Split a page containing repeating ``سؤال:`` / ``الإجابة:`` blocks into distinct Q&As.

    Returns a list of ``(sub_title, question_text, answer_text)`` tuples ONLY when
    at least 2 clean Q&A pairs are detected and EVERY pair has a non-empty question
    plus an answer meeting ``min_qa_words``. Otherwise returns ``[]`` so the caller
    falls back cleanly to a single record.
    """
    if len(paragraphs) < 4:
        return []

    # Locate paragraph indices where a new question block starts.
    q_starts = [idx for idx, para in enumerate(paragraphs) if QUESTION_MARKER_RE.match(para)]
    if len(q_starts) < 2:
        return []

    extracted: list[tuple[str, str, str]] = []
    for seg_idx, start in enumerate(q_starts):
        end = q_starts[seg_idx + 1] if seg_idx + 1 < len(q_starts) else len(paragraphs)
        segment = paragraphs[start:end]

        answer_offset: int | None = None
        for offset, para in enumerate(segment):
            if ANSWER_MARKER_RE.match(para):
                answer_offset = offset
                break
        if answer_offset is None or answer_offset == 0:
            # Ambiguous structure (missing answer marker) -> abort splitting safely.
            return []

        q_parts: list[str] = []
        for idx, para in enumerate(segment[:answer_offset]):
            cleaned = QUESTION_MARKER_RE.sub("", para, count=1).strip() if idx == 0 else para
            if cleaned:
                q_parts.append(cleaned)

        a_parts: list[str] = []
        first_answer = ANSWER_MARKER_RE.sub("", segment[answer_offset], count=1).strip()
        if first_answer:
            a_parts.append(first_answer)
        a_parts.extend(segment[answer_offset + 1 :])

        question_text = "\n\n".join(q_parts).strip()
        answer_text = "\n\n".join(a_parts).strip()

        total_words = len(question_text.split()) + len(answer_text.split())
        if not question_text or not answer_text or total_words < min_qa_words:
            return []

        # Derive a concise sub-title from the first sentence/line of the question (<= 110 chars).
        first_line = _normalize_single_line(question_text.split("\n", 1)[0])
        sub_title = first_line[:110].rstrip(" ،؛:.-") if len(first_line) > 110 else first_line
        extracted.append((sub_title, question_text, answer_text))

    return extracted if len(extracted) >= 2 else []


INDEX_STEM_RE = re.compile(r"(?:^|[-_])(?:0{0,3})?index(?:[-_]|$)", re.IGNORECASE)


def _is_index_stem(stem: str) -> bool:
    """Return True if a URL filename stem represents a book TOC/index page."""
    stem_lower = stem.lower()
    return (
        "00-index" in stem_lower
        or stem_lower.endswith("-index")
        or stem_lower == "index"
        or bool(INDEX_STEM_RE.search(stem_lower))
    )


def discover_sub_index_urls_from_html(
    index_html: str,
    index_url: str,
    entry: BookManifestEntry,
) -> list[str]:
    """Extract unique, ordered 1-level same-folder sub-index TOC URLs from a book index page."""
    soup = BeautifulSoup(index_html, "lxml")
    norm_index = normalize_http_url(index_url)
    allowed_prefixes = [normalize_http_url(p) for p in entry.allowed_url_prefixes]
    if not allowed_prefixes:
        # Restrict sub-index discovery to the exact parent folder of index_url.
        parent_folder = norm_index.rsplit("/", 1)[0] + "/"
        allowed_prefixes = [parent_folder]

    sub_indexes: list[str] = []
    seen: set[str] = {norm_index}

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_url = normalize_http_url(urljoin(norm_index, href))
        if abs_url in seen:
            continue

        path = urlparse(abs_url).path
        if not path.lower().endswith((".html", ".htm")):
            continue

        if not any(abs_url.startswith(pref) for pref in allowed_prefixes):
            continue

        if any(
            re.search(pat, abs_url, re.IGNORECASE) for pat in entry.excluded_url_patterns
        ):
            continue

        stem = Path(path).stem
        if not _is_index_stem(stem):
            continue

        seen.add(abs_url)
        sub_indexes.append(abs_url)

    return sub_indexes


def discover_chapter_urls_from_html(
    index_html: str,
    index_url: str,
    entry: BookManifestEntry,
) -> list[str]:
    """Extract unique, allowed chapter URLs from a book's HTML index or sub-index page."""
    soup = BeautifulSoup(index_html, "lxml")
    norm_index = normalize_http_url(index_url)
    allowed_prefixes = [normalize_http_url(p) for p in entry.allowed_url_prefixes]

    discovered: list[str] = []
    seen: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_url = normalize_http_url(urljoin(norm_index, href))
        if abs_url == norm_index or abs_url in seen:
            continue

        path = urlparse(abs_url).path
        if not path.lower().endswith((".html", ".htm")):
            continue

        if _is_index_stem(Path(path).stem):
            continue

        if allowed_prefixes and not any(abs_url.startswith(pref) for pref in allowed_prefixes):
            continue

        if any(
            re.search(pat, abs_url, re.IGNORECASE) for pat in entry.excluded_url_patterns
        ):
            continue

        link_text = _normalize_single_line(anchor.get_text(" "))
        if link_text and matches_excluded_title(link_text, entry.excluded_title_keywords):
            continue

        seen.add(abs_url)
        discovered.append(abs_url)

    return discovered


def parse_book_html_page(
    raw_bytes: bytes,
    *,
    url: str,
    entry: BookManifestEntry,
    raw_html_path: Path,
    fetched_at: str,
    http_charset: str | None = None,
) -> list[ExtractedRecord]:
    """Parse one St-Takla book chapter HTML page into one or more ``ExtractedRecord``s."""
    html_text, encoding, _, _ = decode_html(raw_bytes, http_charset=http_charset)
    soup = BeautifulSoup(html_text, "lxml")

    breadcrumbs = _extract_breadcrumbs(soup)
    container, _ = _select_content_container(soup)
    page_title = _extract_question_title(soup, container)

    _extract_top_banner(container)
    references, _ = _extract_lookup_related_block(container)
    _strip_image_caption_blocks(container)
    _clean_container_in_place(container)
    paragraphs, _, _ = _extract_paragraphs(container)
    paragraphs = filter_book_nav_paragraphs(paragraphs)

    if not paragraphs:
        return []

    # Check page-level title exclusion (for prose chapters or single-Q&A pages).
    if entry.source_type == "book":
        matched_kw = matches_excluded_title(page_title, entry.excluded_title_keywords)
        if matched_kw is not None:
            print(
                f"[SKIP] Excluded chapter by keyword {matched_kw!r}: {page_title} ({url})",
                file=sys.stderr,
            )
            return []

    base_doc_id = make_book_doc_id(entry.book_id, url)
    section_label = entry.section or entry.book_title
    if not entry.section and len(breadcrumbs) >= 2:
        for crumb in reversed(breadcrumbs[:-1]):
            if ARABIC_CHAR_RE.search(crumb) and crumb != page_title:
                section_label = crumb
                break

    # Multi-Q&A splitting for source_type="book_qa" (e.g., Years with the Questions of People).
    if entry.source_type == "book_qa":
        sub_qas = split_multi_qa_paragraphs(paragraphs)
        if sub_qas:
            records: list[ExtractedRecord] = []
            for idx, (sub_title, q_text, a_text) in enumerate(sub_qas, start=1):
                matched_kw = matches_excluded_title(
                    f"{sub_title} {q_text}",
                    entry.excluded_title_keywords,
                )
                if matched_kw is not None:
                    print(
                        f"[SKIP] Excluded sub-Q&A ({matched_kw!r}): {sub_title[:70]} ({url})",
                        file=sys.stderr,
                    )
                    continue
                if len(a_text.split()) < 15:
                    continue
                records.append(
                    ExtractedRecord(
                        doc_id=f"{base_doc_id}__q{idx:02d}",
                        url=url,  # Keep exact live clickable URL (no fake #qN anchor).
                        book=entry.book_title,
                        section=section_label,
                        author=entry.author,
                        question_number=_extract_question_number(sub_title, url),
                        question_title=sub_title,
                        question_text=q_text,
                        answer_text=a_text,
                        references=list(references),
                        raw_html_path=raw_html_path.as_posix(),
                        encoding=encoding,
                        fetched_at=fetched_at,
                        source_type="book_qa",
                        book_id=entry.book_id,
                        book_title=entry.book_title,
                        chapter_title=page_title or sub_title,
                        default_topic=entry.default_topic,
                    )
                )
            return records

        # Single Q&A on page.
        q_text, a_text, _ = split_question_and_answer(paragraphs, page_title)
        matched_kw = matches_excluded_title(
            f"{page_title} {q_text}",
            entry.excluded_title_keywords,
        )
        if matched_kw is not None:
            print(
                f"[SKIP] Excluded Q&A ({matched_kw!r}): {page_title[:70]} ({url})",
                file=sys.stderr,
            )
            return []
        if _arabic_char_count(a_text) < 40:
            return []
        return [
            ExtractedRecord(
                doc_id=base_doc_id,
                url=url,
                book=entry.book_title,
                section=section_label,
                author=entry.author,
                question_number=_extract_question_number(page_title, url),
                question_title=page_title or q_text[:100],
                question_text=q_text,
                answer_text=a_text,
                references=list(references),
                raw_html_path=raw_html_path.as_posix(),
                encoding=encoding,
                fetched_at=fetched_at,
                source_type="book_qa",
                book_id=entry.book_id,
                book_title=entry.book_title,
                chapter_title=page_title,
                default_topic=entry.default_topic,
            )
        ]

    # Prose book chapter (source_type="book").
    body_paragraphs = list(paragraphs)
    if page_title and body_paragraphs and body_paragraphs[0] == page_title:
        body_paragraphs = body_paragraphs[1:]
    chapter_body = "\n\n".join(body_paragraphs).strip()
    if _arabic_char_count(chapter_body) < 40:
        return []

    return [
        ExtractedRecord(
            doc_id=base_doc_id,
            url=url,
            book=entry.book_title,
            section=section_label,
            author=entry.author,
            question_number=_extract_question_number(page_title, url),
            question_title=page_title,
            question_text=page_title,
            answer_text=chapter_body,
            references=list(references),
            raw_html_path=raw_html_path.as_posix(),
            encoding=encoding,
            fetched_at=fetched_at,
            source_type="book",
            book_id=entry.book_id,
            book_title=entry.book_title,
            chapter_title=page_title,
            default_topic=entry.default_topic,
        )
    ]


def _arabic_char_count(text: str) -> int:
    return len(ARABIC_CHAR_RE.findall(text))


class StTaklaBookAdapter:
    """Polite, cache-first chapter crawler & extractor for St-Takla online HTML books."""

    adapter_name = "st_takla_book"

    def _fetch_or_cache(
        self,
        session: requests.Session,
        url: str,
        cache_path: Path,
        *,
        delay: float,
        reparse_cached: bool,
        force_refresh: bool,
        network_counter: list[int],
    ) -> tuple[bytes, str | None, str] | None:
        if cache_path.exists() and not force_refresh:
            raw_bytes = cache_path.read_bytes()
            fetched_at = datetime.fromtimestamp(
                cache_path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat()
            return raw_bytes, None, fetched_at
        if reparse_cached:
            return None

        if network_counter[0] > 0 and delay > 0:
            time.sleep(delay)
        raw_bytes, http_charset, _ = fetch_html_bytes(session, url)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(raw_bytes)
        network_counter[0] += 1
        fetched_at = datetime.now(timezone.utc).isoformat()
        return raw_bytes, http_charset, fetched_at

    def ingest(
        self,
        entry: BookManifestEntry,
        *,
        html_dir: Path = DEFAULT_HTML_DIR,
        delay: float = DEFAULT_DELAY_SECONDS,
        reparse_cached: bool = False,
        force_refresh: bool = False,
        limit: int | None = None,
    ) -> list[ExtractedRecord]:
        book_cache_dir = Path(html_dir) / "books" / entry.book_id
        book_cache_dir.mkdir(parents=True, exist_ok=True)

        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "ar,en;q=0.8",
            }
        )
        network_counter = [0]

        chapter_urls: list[str]
        if entry.chapter_urls:
            chapter_urls = list(entry.chapter_urls)
        elif entry.index_url:
            norm_idx = normalize_http_url(entry.index_url)
            idx_cache = book_cache_dir / "_index.html"
            fetched_idx = self._fetch_or_cache(
                session,
                norm_idx,
                idx_cache,
                delay=delay,
                reparse_cached=reparse_cached,
                force_refresh=force_refresh,
                network_counter=network_counter,
            )
            if fetched_idx is None:
                print(
                    f"[SKIP] Book index not cached yet ({entry.book_id}): {norm_idx}",
                    file=sys.stderr,
                )
                return []
            idx_bytes, idx_charset, _ = fetched_idx
            idx_html, _, _, _ = decode_html(idx_bytes, http_charset=idx_charset)

            chapter_urls = discover_chapter_urls_from_html(idx_html, norm_idx, entry)
            seen_chapters: set[str] = set(chapter_urls)

            # Traverse 1-level same-folder sub-index TOC pages (used by longer St-Takla books).
            sub_index_urls = discover_sub_index_urls_from_html(idx_html, norm_idx, entry)
            for sub_pos, sub_url in enumerate(sub_index_urls, start=1):
                sub_cache = book_cache_dir / f"_index_sub_{sub_pos:02d}.html"
                try:
                    fetched_sub = self._fetch_or_cache(
                        session,
                        sub_url,
                        sub_cache,
                        delay=delay,
                        reparse_cached=reparse_cached,
                        force_refresh=force_refresh,
                        network_counter=network_counter,
                    )
                except requests.RequestException as exc:
                    print(
                        f"[ERROR] Failed sub-index fetch ({entry.book_id}) {sub_url}: {exc}",
                        file=sys.stderr,
                    )
                    continue
                if fetched_sub is None:
                    continue
                sub_bytes, sub_charset, _ = fetched_sub
                sub_html, _, _, _ = decode_html(sub_bytes, http_charset=sub_charset)
                for chap_url in discover_chapter_urls_from_html(sub_html, sub_url, entry):
                    if chap_url not in seen_chapters:
                        seen_chapters.add(chap_url)
                        chapter_urls.append(chap_url)
        else:
            return []

        if limit is not None:
            chapter_urls = chapter_urls[: max(0, limit)]

        total_urls = len(chapter_urls)
        print(
            f"[BOOK] Starting {entry.book_id} ({entry.book_title}): "
            f"{total_urls} chapters to process...",
            flush=True,
        )

        records: list[ExtractedRecord] = []
        skipped_empty = 0
        failed_fetches = 0
        for idx, url in enumerate(chapter_urls, start=1):
            doc_id = make_book_doc_id(entry.book_id, url)
            cache_path = book_cache_dir / f"{doc_id}.html"
            try:
                fetched = self._fetch_or_cache(
                    session,
                    url,
                    cache_path,
                    delay=delay,
                    reparse_cached=reparse_cached,
                    force_refresh=force_refresh,
                    network_counter=network_counter,
                )
            except requests.RequestException as exc:
                failed_fetches += 1
                print(
                    f"[ERROR] Failed chapter fetch ({entry.book_id}) {url}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if fetched is None:
                continue
            raw_bytes, http_charset, fetched_at = fetched
            page_records = parse_book_html_page(
                raw_bytes,
                url=url,
                entry=entry,
                raw_html_path=cache_path,
                fetched_at=fetched_at,
                http_charset=http_charset,
            )
            if not page_records:
                skipped_empty += 1
            records.extend(page_records)
            if idx % 25 == 0 or idx == total_urls:
                print(
                    f"  [{entry.book_id}] {idx}/{total_urls} chapters "
                    f"(records={len(records)}, net={network_counter[0]}, "
                    f"empty={skipped_empty}, failed={failed_fetches})",
                    flush=True,
                )

        return records


class LocalMarkdownAdapter:
    """Extensible adapter ingesting local UTF-8 ``.md`` / ``.txt`` book chapters."""

    adapter_name = "local_markdown"

    def _parse_frontmatter(self, text: str) -> tuple[dict[str, str], str]:
        match = YAML_FRONTMATTER_RE.match(text)
        if not match:
            return {}, text
        meta: dict[str, str] = {}
        for line in match.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip("\"'")
        return meta, text[match.end() :]

    def ingest(
        self,
        entry: BookManifestEntry,
        *,
        html_dir: Path = DEFAULT_HTML_DIR,
        delay: float = DEFAULT_DELAY_SECONDS,
        reparse_cached: bool = False,
        force_refresh: bool = False,
        limit: int | None = None,
    ) -> list[ExtractedRecord]:
        del html_dir, delay, reparse_cached, force_refresh
        root = Path(entry.local_path)
        if not root.exists():
            raise FileNotFoundError(
                f"Local book path not found for {entry.book_id!r}: {root}"
            )

        if root.is_file():
            files = [root]
        else:
            files = sorted(
                p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".md", ".txt")
            )
        if limit is not None:
            files = files[: max(0, limit)]

        records: list[ExtractedRecord] = []
        for file_path in files:
            raw_text = file_path.read_text(encoding="utf-8")
            meta, body = self._parse_frontmatter(raw_text)
            lines = [line.rstrip() for line in body.splitlines()]

            chapter_title = meta.get("title", "")
            body_lines: list[str] = []
            for line in lines:
                if not chapter_title and line.lstrip().startswith("#"):
                    chapter_title = line.lstrip("#").strip()
                    continue
                body_lines.append(line)
            if not chapter_title:
                chapter_title = file_path.stem.replace("_", " ").replace("-", " ").strip()

            paragraphs = [
                _normalize_single_line(p)
                for p in re.split(r"\n{2,}", "\n".join(body_lines))
                if _normalize_single_line(p)
            ]
            if not paragraphs:
                continue

            rel_id = file_path.name if root.is_file() else file_path.relative_to(root).as_posix()
            url = meta.get("url") or f"local://{entry.book_id}/{rel_id}"
            base_doc_id = make_book_doc_id(entry.book_id, rel_id)
            fetched_at = datetime.fromtimestamp(
                file_path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat()

            if entry.source_type == "book_qa":
                sub_qas = split_multi_qa_paragraphs(paragraphs)
                if sub_qas:
                    for idx, (sub_title, q_text, a_text) in enumerate(sub_qas, start=1):
                        if matches_excluded_title(
                            f"{sub_title} {q_text}",
                            entry.excluded_title_keywords,
                        ):
                            continue
                        records.append(
                            ExtractedRecord(
                                doc_id=f"{base_doc_id}__q{idx:02d}",
                                url=url,
                                book=entry.book_title,
                                section=entry.section or entry.book_title,
                                author=entry.author,
                                question_number=None,
                                question_title=sub_title,
                                question_text=q_text,
                                answer_text=a_text,
                                references=[],
                                raw_html_path=file_path.as_posix(),
                                encoding="utf-8",
                                fetched_at=fetched_at,
                                source_type="book_qa",
                                book_id=entry.book_id,
                                book_title=entry.book_title,
                                chapter_title=chapter_title,
                                default_topic=entry.default_topic,
                            )
                        )
                    continue

            if matches_excluded_title(chapter_title, entry.excluded_title_keywords):
                continue

            answer_text = "\n\n".join(paragraphs).strip()
            if _arabic_char_count(answer_text) < 20:
                continue

            records.append(
                ExtractedRecord(
                    doc_id=base_doc_id,
                    url=url,
                    book=entry.book_title,
                    section=entry.section or entry.book_title,
                    author=entry.author,
                    question_number=None,
                    question_title=chapter_title,
                    question_text=chapter_title,
                    answer_text=answer_text,
                    references=[],
                    raw_html_path=file_path.as_posix(),
                    encoding="utf-8",
                    fetched_at=fetched_at,
                    source_type=entry.source_type,
                    book_id=entry.book_id,
                    book_title=entry.book_title,
                    chapter_title=chapter_title,
                    default_topic=entry.default_topic,
                )
            )
        return records


ADAPTER_REGISTRY: dict[str, type[SourceAdapter]] = {
    "st_takla_book": StTaklaBookAdapter,
    "local_markdown": LocalMarkdownAdapter,
}


def get_adapter(adapter_name: str) -> SourceAdapter:
    """Instantiate a registered ``SourceAdapter`` by name."""
    cls = ADAPTER_REGISTRY.get(adapter_name)
    if cls is None:
        raise ValueError(
            f"Unknown adapter {adapter_name!r}. Available: {sorted(ADAPTER_REGISTRY)}"
        )
    return cls()


def ingest_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    html_dir: Path = DEFAULT_HTML_DIR,
    delay: float = DEFAULT_DELAY_SECONDS,
    reparse_cached: bool = False,
    force_refresh: bool = False,
    limit_per_book: int | None = None,
    only_book_ids: set[str] | None = None,
) -> list[ExtractedRecord]:
    """Run all enabled books from ``data/books_manifest.json`` via their adapters."""
    entries = load_books_manifest(manifest_path)
    all_records: list[ExtractedRecord] = []
    for entry in entries:
        if not entry.enabled:
            continue
        if only_book_ids is not None and entry.book_id not in only_book_ids:
            continue
        adapter = get_adapter(entry.adapter)
        book_records = adapter.ingest(
            entry,
            html_dir=html_dir,
            delay=delay,
            reparse_cached=reparse_cached,
            force_refresh=force_refresh,
            limit=limit_per_book,
        )
        print(
            f"[BOOK] {entry.book_id} ({entry.book_title}) -> {len(book_records)} records "
            f"(adapter={entry.adapter}, source_type={entry.source_type})"
        )
        all_records.extend(book_records)
    return all_records
