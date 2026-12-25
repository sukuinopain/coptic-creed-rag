"""Offline unit tests for multi-source book adapters, manifest loading, and multi-Q&A splitting."""

from __future__ import annotations

import json
from pathlib import Path

from src.adapters import (
    DEFAULT_MANIFEST_PATH,
    BookManifestEntry,
    LocalMarkdownAdapter,
    StTaklaBookAdapter,
    discover_chapter_urls_from_html,
    discover_sub_index_urls_from_html,
    load_books_manifest,
    make_book_doc_id,
    parse_book_html_page,
    split_multi_qa_paragraphs,
)


def test_default_books_manifest_loads_cleanly() -> None:
    entries = load_books_manifest(DEFAULT_MANIFEST_PATH)
    assert isinstance(entries, list)


def test_discover_chapter_urls_applies_allow_deny_and_title_exclusions() -> None:
    entry = BookManifestEntry(
        book_id="pope_shenouda_nature_of_christ",
        book_title="طبيعة المسيح",
        author="قداسة البابا شنودة الثالث",
        source_type="book",
        adapter="st_takla_book",
        index_url="https://st-takla.org/books/pope-shenouda-iii/nature-of-christ/00-index.html",
        allowed_url_prefixes=["https://st-takla.org/books/pope-shenouda-iii/nature-of-christ/"],
        excluded_url_patterns=[r"gallery|audio"],
        excluded_title_keywords=["مشاكل زوجية", "الخطوبة"],
    )
    index_html = """
    <html><body>
      <a href="00-index.html">الفهرس</a>
      <a href="01-one-nature.html">الطبيعة الواحدة للكلمة المتجسد</a>
      <a href="02-chalcedon.html">مجمع خلقيدونية والانشقاق</a>
      <a href="03-marital-advice.html">مشاكل زوجية ونصائح أسرية</a>
      <a href="gallery-01.html">صور</a>
      <a href="https://st-takla.org/other-section/page.html">قسم آخر</a>
    </body></html>
    """
    urls = discover_chapter_urls_from_html(index_html, entry.index_url, entry)
    assert urls == [
        "https://st-takla.org/books/pope-shenouda-iii/nature-of-christ/01-one-nature.html",
        "https://st-takla.org/books/pope-shenouda-iii/nature-of-christ/02-chalcedon.html",
    ]


def test_parse_book_html_prose_and_multi_qa_splitting_with_clean_urls(tmp_path: Path) -> None:
    # 1. Prose book chapter strips nav lines and keeps provenance + inline Bible links.
    book_entry = BookManifestEntry(
        book_id="nature_of_christ",
        book_title="طبيعة المسيح",
        author="قداسة البابا شنودة الثالث",
        source_type="book",
        adapter="st_takla_book",
        default_topic="التجسد ولاهوت المسيح",
    )
    prose_html = """
    <html><head><meta charset="utf-8"><title>الطبيعة الواحدة | St-Takla.org</title></head>
    <body><div id="bodytext">
      <p>مكتبة الكتب المسيحية | كتب قبطية | المكتبة القبطية الأرثوذكسية</p>
      <p>كتاب طبيعة المسيح - البابا شنودة الثالث</p>
      <h1>الطبيعة الواحدة للكلمة المتجسد</h1>
      <p>الصفحة السابقة</p>
      <p>ص 14 نؤمن بطبيعة واحدة لله الكلمة المتجسد دون اختلاط ولا امتزاج ولا تغيير
         كما شهد القديس كيرلس الكبير وأكده الكتاب المقدس (<a href="#">يو 1: 14</a>).</p>
      <p>الصفحة التالية</p>
    </div></body></html>
    """.encode("utf-8")

    prose_url = "https://st-takla.org/books/nature-of-christ/01.html"
    prose_records = parse_book_html_page(
        prose_html,
        url=prose_url,
        entry=book_entry,
        raw_html_path=tmp_path / "01.html",
        fetched_at="2026-12-25T00:00:00+00:00",
    )
    assert len(prose_records) == 1
    rec = prose_records[0]
    assert rec.source_type == "book"
    assert rec.author == "قداسة البابا شنودة الثالث"
    assert rec.book_title == "طبيعة المسيح"
    assert rec.chapter_title == "الطبيعة الواحدة للكلمة المتجسد"
    assert rec.url == prose_url
    assert "(يو 1: 14)" in rec.answer_text
    assert "الصفحة التالية" not in rec.answer_text
    assert "الصفحة السابقة" not in rec.answer_text
    assert "مكتبة الكتب المسيحية" not in rec.answer_text
    assert "كتاب طبيعة المسيح - البابا شنودة الثالث" not in rec.answer_text
    assert not rec.answer_text.startswith("ص 14")

    # 2. Multi-Q&A book page splits into distinct records with __q01/__q02 doc_ids,
    #    keeps exact live URL (no #q1 anchor), and filters personal/social excluded Q&As.
    qa_entry = BookManifestEntry(
        book_id="years_theology",
        book_title="سنوات مع أسئلة الناس - أسئلة لاهوتية",
        author="قداسة البابا شنودة الثالث",
        source_type="book_qa",
        adapter="st_takla_book",
        excluded_title_keywords=["مشاكل زوجية", "خلافات عائلية"],
    )
    qa_html = """
    <html><head><meta charset="utf-8"><title>أسئلة لاهوتية متنوعة</title></head>
    <body><div id="bodytext">
      <h1>أسئلة لاهوتية متنوعة</h1>
      <p>سؤال: ما معنى عقيدة انبثاق الروح القدس من الآب وحده في قانون الإيمان؟</p>
      <p>الإجابة: نؤمن بأن الروح القدس ينبثق من الآب وحده كما قال السيد المسيح بوضوح
         في إنجيل يوحنا (يو 15: 26): روح الحق الذي من عند الآب ينبثق، وهو ما أقرّه
         مجمع القسطنطينية المسكوني سنة 381 ميلادية بوضوح تام.</p>
      <p>سؤال: عندي مشاكل زوجية كبيرة في بيتي وأريد نصيحة شخصية عاجلة؟</p>
      <p>الإجابة: هذه مسألة أسرية شخصية طويلة تحتاج إلى متابعة رعوية فردية مع أب الاعتراف
         في الكنيسة لمناقشة ظروف الأسرة بتفصيل ومحبة كاملة وبشكل شخصي مباشر.</p>
      <p>سؤال: ما المقصود بأن الله واحد مثلث الأقانيم بلا انفصال أو انقسام؟</p>
      <p>الإجابة: الله واحد في جوهره ولاهوته ولكنه مثلث الأقانيم: الآب والابن والروح القدس،
         وليس هناك ثلاثة آلهة حاشا، بل إله واحد منذ الأزل وإلى الأبد كما يشهد الكتاب المقدس
         في مواضع كثيرة واضحة وصريحة.</p>
    </div></body></html>
    """.encode("utf-8")

    qa_url = "https://st-takla.org/books/years/theology-05.html"
    qa_records = parse_book_html_page(
        qa_html,
        url=qa_url,
        entry=qa_entry,
        raw_html_path=tmp_path / "theology-05.html",
        fetched_at="2026-12-25T00:00:00+00:00",
    )
    assert len(qa_records) == 2
    assert qa_records[0].doc_id.endswith("__q01")
    assert qa_records[1].doc_id.endswith("__q03")
    # URL stays completely clean & clickable (no fake #qN anchors!).
    assert all(r.url == qa_url and "#" not in r.url for r in qa_records)
    assert all("مشاكل زوجية" not in r.question_text for r in qa_records)
    assert "(يو 15: 26)" in qa_records[0].answer_text


def test_split_multi_qa_refuses_too_short_segments() -> None:
    short_paras = [
        "سؤال: سؤال قصير؟",
        "الإجابة: نعم.",
        "سؤال: سؤال آخر؟",
        "الإجابة: لا.",
    ]
    assert split_multi_qa_paragraphs(short_paras, min_qa_words=25) == []


def test_local_markdown_adapter_reads_chapters_and_frontmatter(tmp_path: Path) -> None:
    book_dir = tmp_path / "local_book"
    book_dir.mkdir()
    (book_dir / "01_incarnation.md").write_text(
        "---\n"
        "title: حتمية التجسد الإلهي\n"
        "url: https://example.org/incarnation\n"
        "---\n\n"
        "تؤكد العقيدة الأرثوذكسية أن التجسد كان ضروريًا لخلاص الإنسان وتجديد طبيعته "
        "كما شرح القديس أثناسيوس الرسولي في كتاب تجسد الكلمة.\n",
        encoding="utf-8",
    )
    (book_dir / "02_excluded.md").write_text(
        "# نصائح زوجية خاصة\n\nفقرة شخصية مستبعدة لا ينبغي فهرستها.\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "books": [
                    {
                        "book_id": "local_theology",
                        "book_title": "مختارات لاهوتية",
                        "author": "قداسة البابا شنودة الثالث",
                        "source_type": "book",
                        "adapter": "local_markdown",
                        "local_path": str(book_dir),
                        "excluded_title_keywords": ["زوجية"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    entries = load_books_manifest(manifest_path)
    records = LocalMarkdownAdapter().ingest(entries[0], html_dir=tmp_path)
    assert len(records) == 1
    assert records[0].book_title == "مختارات لاهوتية"
    assert records[0].chapter_title == "حتمية التجسد الإلهي"
    assert records[0].url == "https://example.org/incarnation"
    assert records[0].author == "قداسة البابا شنودة الثالث"


def test_st_takla_adapter_traverses_same_folder_sub_indexes_with_ordered_dedup(
    tmp_path: Path,
) -> None:
    prefix = "https://st-takla.org/Full-Free-Coptic-Books/Book-Demo/"
    index_url = f"{prefix}Book-Demo-00-index.html"
    sub1_url = f"{prefix}Book-Demo-00-index-01.html"
    sub2_url = f"{prefix}Book-Demo-00-index-02.html"
    intro_url = f"{prefix}Book-Demo-01-Intro.html"
    ch2_url = f"{prefix}Book-Demo-02-Baptism.html"
    ch3_url = f"{prefix}Book-Demo-03-Tradition.html"

    entry = BookManifestEntry(
        book_id="demo_two_level",
        book_title="كتاب تجريبي متعدد الفهارس",
        author="قداسة البابا شنودة الثالث",
        source_type="book",
        adapter="st_takla_book",
        index_url=index_url,
        allowed_url_prefixes=[prefix],
        excluded_url_patterns=[r"/En/", r"-En\.html"],
        default_topic="الطوائف والانشقاقات",
    )

    main_index_html = """
    <html><body>
      <a href="Book-Demo-00-index.html">الفهرس الرئيسي</a>
      <a href="Book-Demo-01-Intro.html">المقدمة</a>
      <a href="Book-Demo-00-index-01.html">الفصل الأول</a>
      <a href="Book-Demo-00-index-02.html">الفصل الثاني</a>
      <a href="Book-Demo-00-index-01.html">تكرار الفصل الأول</a>
      <a href="En/Book-Demo-00-index.html">English Index</a>
      <a href="https://st-takla.org/Other-Book/Other-00-index.html">كتاب آخر</a>
    </body></html>
    """
    sub_urls = discover_sub_index_urls_from_html(main_index_html, index_url, entry)
    assert sub_urls == [sub1_url, sub2_url]

    sub1_html = """
    <html><body>
      <a href="Book-Demo-00-index.html">عودة للفهرس</a>
      <a href="Book-Demo-01-Intro.html">المقدمة المكررة</a>
      <a href="Book-Demo-02-Baptism.html">سر المعمودية المقدس</a>
    </body></html>
    """
    sub2_html = """
    <html><body>
      <a href="Book-Demo-02-Baptism.html">تكرار المعمودية</a>
      <a href="Book-Demo-03-Tradition.html">التقليد الكنسي المقدس</a>
    </body></html>
    """

    book_cache = tmp_path / "books" / entry.book_id
    book_cache.mkdir(parents=True)
    (book_cache / "_index.html").write_text(main_index_html, encoding="utf-8")
    (book_cache / "_index_sub_01.html").write_text(sub1_html, encoding="utf-8")
    (book_cache / "_index_sub_02.html").write_text(sub2_html, encoding="utf-8")

    for url, title, body in [
        (
            intro_url,
            "المقدمة اللاهوتية",
            "هذه مقدمة لاهوتية واضحة تشرح أساس الإيمان القبطي الأرثوذكسي المستقيم.",
        ),
        (
            ch2_url,
            "سر المعمودية",
            "المعمودية هي الولادة الثانية من الماء والروح كما علم السيد المسيح "
            "في إنجيل يوحنا (يو 3: 5).",
        ),
        (
            ch3_url,
            "التقليد الكنسي",
            "التقليد الرسولي المقدس هو التعليم المسلم مرة للقديسين عبر أجيال الكنيسة الأولى.",
        ),
    ]:
        doc_id = make_book_doc_id(entry.book_id, url)
        (book_cache / f"{doc_id}.html").write_text(
            f"<html><head><meta charset='utf-8'></head><body><div id='bodytext'>"
            f"<h1>{title}</h1><p>{body}</p></div></body></html>",
            encoding="utf-8",
        )

    records = StTaklaBookAdapter().ingest(entry, html_dir=tmp_path, reparse_cached=True)
    assert [r.url for r in records] == [intro_url, ch2_url, ch3_url]
    assert [r.chapter_title for r in records] == [
        "المقدمة اللاهوتية",
        "سر المعمودية",
        "التقليد الكنسي",
    ]
