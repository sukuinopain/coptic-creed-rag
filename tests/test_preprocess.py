"""Unit tests for Arabic dual-text cleaning, site-plug stripping, and Q&A chunking."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.preprocess import (
    TOPIC_APOLOGETICS,
    TOPIC_DENOMINATIONS,
    TOPIC_GENERAL,
    TOPIC_INCARNATION,
    TOPIC_REDEMPTION,
    TOPIC_SACRAMENTS,
    TOPIC_TRADITION,
    TOPIC_TRINITY,
    VALID_TOPICS,
    chunk_record,
    chunk_record_with_parents,
    classify_topic,
    clean_display_text,
    compute_chunk_content_hash,
    extract_trailing_overlap,
    normalize_arabic_search,
    preprocess_corpus,
    split_oversized_paragraph,
    strip_site_plugs,
)

EXPECTED_SCHEMA_KEYS = {
    "chunk_id",
    "doc_id",
    "chunk_index",
    "total_chunks",
    "url",
    "book",
    "section",
    "topic",
    "author",
    "question_number",
    "question_title",
    "references",
    "word_count",
    "text_display",
    "text_search",
    "parent_id",
    "source_type",
    "book_id",
    "book_title",
    "chapter_title",
    "content_hash",
}


def _make_record(
    *,
    doc_id: str = "001_test_doc__abcd1234",
    question_title: str = "الفرق بين شفاعة المسيح وشفاعة القديسين",
    question_text: str = "ما هو الفرق بين شفاعة المسيح الكفارية وشفاعة القديسين التوسلية؟",
    answer_text: str = "",
    references: list[str] | None = None,
) -> dict[str, object]:
    return {
        "doc_id": doc_id,
        "url": "https://st-takla.org/FAQ-Questions-VS-Answers/test.html",
        "book": "سنوات مع إيميلات الناس! (موقع الأنبا تكلا هيمانوت)",
        "section": "أسئلة اللاهوت والإيمان والعقيدة",
        "author": None,
        "question_number": 5,
        "question_title": question_title,
        "question_text": question_text,
        "answer_text": answer_text,
        "references": references if references is not None else ["مرجع اختباري"],
    }


def test_normalize_arabic_search_letters_diacritics_digits_and_punctuation() -> None:
    raw = (
        "سُؤالٌ: مَا هِيَ العَقِيدَةُ الأُرْثُوذُكْسِيَّةُ؟ "
        "طَوَائِفُ، مُؤْمِنُونَ، إِيمَانٌ، آيَةٌ، عِيسَى، "
        "الـمَـسِـيـحُ (يو ١: ١٤) — [رؤ ٢٢: ١٣]!"
    )
    normalized = normalize_arabic_search(raw)

    # All diacritics, kashida, and unnormalized forms are gone.
    assert not re.search(r"[\u064B-\u065F\u0670\u0640]", normalized)
    assert not re.search(r"[أإآٱىةؤئ٠-٩]", normalized)
    assert not re.search(r"[^\w\s]|_", normalized)

    # Egyptian user query spellings match normalized tokens directly.
    tokens = set(normalized.split())
    for expected in (
        "سوال",
        "العقيده",
        "الارثوذكسيه",
        "طوايف",
        "مومنون",
        "ايمان",
        "ايه",
        "عيسي",
        "المسيح",
        "يو",
        "1",
        "14",
        "رو",
        "22",
        "13",
    ):
        assert expected in tokens


def test_clean_display_text_preserves_diacritics_punctuation_and_bible_citations() -> None:
    raw = (
        'قالَ الربُّ يَسُوعُ: "أنا هو الألفُ والياءُ" (رؤ22: 13)،   '
        "وهـذا إيمـانٌ مُـطْـلَقٌ!\r\n\r\n\r\n"
        "انظر أيضًا (يو 1: 1-14) و(عبرانيين 7: 26)."
    )
    cleaned = clean_display_text(raw)

    # Kashida and messy whitespace removed.
    assert "\u0640" not in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned

    # Diacritics, quotes, punctuation, and Bible verse citations preserved.
    assert "قالَ الربُّ يَسُوعُ:" in cleaned
    assert "مُطْلَقٌ!" in cleaned
    assert "(رؤ22: 13)" in cleaned
    assert "(يو 1: 1-14)" in cleaned
    assert "(عبرانيين 7: 26)." in cleaned


def test_strip_site_plugs_is_surgical_and_preserves_surrounding_theology() -> None:
    text = (
        'قال الكتاب: "لا سلام قال الرب للأشرار". '
        "(ستجد النص الكامل للكتاب المقدس هنا في موقع الأنبا تكلا). "
        "والإيمان المسيحي يؤكد صلاح الله.\n\n"
        "إن تكريمنا للصور هو تكريم لأصحابها، "
        "كما ذكرنا أيضًا هنا في موقع الأنبا تكلا هيمانوت في أقسام أخرى. "
        "وليس هذا أمرًا غريبًا.\n\n"
        "اللاهوت لا يموت..\n\n"
        "كما سبق وذكرنا في أسئلة أخرى من هذا القسم بموقع الأنبا تكلا، "
        "فإن الله لم يمت بلاهوته.\n\n"
        "كنيستنا حافظت على الإيمان. "
        "ويوجد قسم لتاريخ الكنيسة القبطية من القرن الأول وحتى الآن هنا في موقع الأنبا تكلا.\n\n"
        "الآباء الكهنة بكنيسة الأنبا تكلا بالإسكندرية بمصر"
    )
    cleaned = clean_display_text(text)

    # Editorial plugs are removed.
    assert "ستجد النص الكامل للكتاب المقدس" not in cleaned
    assert "كما ذكرنا أيضًا هنا في موقع الأنبا تكلا" not in cleaned
    assert "كما سبق وذكرنا في أسئلة أخرى" not in cleaned
    assert "ويوجد قسم لتاريخ الكنيسة القبطية" not in cleaned
    assert ".." in cleaned  # Original ellipsis preserved, not broken.

    # Surrounding theological content, paragraph breaks, and genuine church attribution remain.
    assert '"لا سلام قال الرب للأشرار". والإيمان المسيحي يؤكد صلاح الله.' in cleaned
    assert "إن تكريمنا للصور هو تكريم لأصحابها. وليس هذا أمرًا غريبًا." in cleaned
    assert "اللاهوت لا يموت..\n\nفإن الله لم يمت بلاهوته." in cleaned
    assert "كنيستنا حافظت على الإيمان." in cleaned
    assert "الآباء الكهنة بكنيسة الأنبا تكلا بالإسكندرية بمصر" in cleaned

    # Also verify strip_site_plugs removes the plug cleanly from a standalone record's dual text.
    record = _make_record(
        answer_text=(
            "الإيمان بالثالوث واحد (يو 1: 1) "
            "(ستجد النص الكامل للكتاب المقدس هنا في موقع الأنبا تكلا)، وهو عقيدة راسخة."
        )
    )
    chunks = chunk_record(record)
    assert len(chunks) == 1
    assert "ستجد" not in chunks[0].text_display
    assert "ستجد" not in chunks[0].text_search
    assert "(يو 1: 1)، وهو عقيدة راسخة." in chunks[0].text_display


def test_chunk_record_keeps_short_qa_as_single_chunk() -> None:
    record = _make_record(
        answer_text="المسيح هو الشفيع الكفاري الوحيد (1 يو 2: 1)، أما القديسون فشفاعتهم توسلية.",
    )
    chunks = chunk_record(record, max_words=350)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "001_test_doc__abcd1234__chunk_01"
    assert chunk.chunk_index == 1
    assert chunk.total_chunks == 1
    assert chunk.question_title in chunk.text_display
    assert record["question_text"] in chunk.text_display
    assert "(1 يو 2: 1)" in chunk.text_display
    assert chunk.word_count == len(chunk.text_display.split())


def test_chunk_record_splits_long_answer_with_title_part1_question_and_overlap() -> None:
    # Build 9 distinct Arabic paragraphs (~75 words each -> ~675 words total).
    paragraphs = []
    for i in range(1, 10):
        sent1 = (
            f"الفقرة رقم {i} تشرح العقيدة الأرثوذكسية في التثليث والتوحيد "
            "بوضوح تام من الكتاب المقدس."
        )
        sent2 = (
            f"وتؤكد تعاليم الآباء في الفقرة {i} أن الله واحد في جوهره مثلث في أقانيمه "
            f"منذ الأزل وإلى الأبد بلا انفصال أو انقسام."
        )
        sent3 = (
            f"وهذه الجملة الختامية المميزة للفقرة {i} توضح استمرارية البرهان الكتابي "
            f"في الكنيسة القبطية الأرثوذكسية عبر الأجيال كلها."
        )
        paragraphs.append(" ".join([sent1, sent2, sent2, sent3]))

    record = _make_record(answer_text="\n\n".join(paragraphs))
    chunks = chunk_record(
        record,
        max_words=350,
        soft_max_words=400,
        overlap_min_words=35,
        overlap_max_words=50,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks, start=1):
        assert chunk.chunk_index == idx
        assert chunk.total_chunks == len(chunks)
        assert chunk.chunk_id == f"001_test_doc__abcd1234__chunk_{idx:02d}"
        assert chunk.text_display.startswith(chunk.question_title)
        assert chunk.word_count == len(chunk.text_display.split())

    # Part 1 contains full question_text; Part 2 does not repeat "السؤال:".
    assert str(record["question_text"]) in chunks[0].text_display
    assert "السؤال:" not in chunks[1].text_display

    # Trailing sentence(s) from Chunk 1 overlap into Chunk 2.
    chunk1_last_sentence = chunks[0].text_display.split("\n\n")[-1].split(". ")[-1]
    assert chunk1_last_sentence in chunks[1].text_display

    # Overlap helper targets roughly 35–50 words (with modest sentence-completion slack).
    overlap = extract_trailing_overlap([paragraphs[0]], min_words=35, max_words=50)
    overlap_wc = len(overlap.split())
    assert 15 <= overlap_wc <= 65


def test_oversized_paragraph_soft_buffer_and_sentence_split() -> None:
    # A 368-word single paragraph stays unbroken under the 400-word soft buffer.
    unit_sentence = "الله واحد مثلث الأقانيم الآب والابن والروح القدس إله واحد آمين."  # 11 words
    para_363 = " ".join([unit_sentence] * 33)  # 363 words
    assert 350 < len(para_363.split()) <= 400
    assert split_oversized_paragraph(para_363, max_words=350, soft_max_words=400) == [para_363]

    # A 550-word single paragraph exceeds 400 words and splits cleanly on sentence boundaries.
    para_550 = " ".join([unit_sentence] * 50)
    parts = split_oversized_paragraph(para_550, max_words=350, soft_max_words=400)
    assert len(parts) == 2
    assert all(part.endswith(".") for part in parts)
    assert all(len(part.split()) <= 350 for part in parts)


def test_preprocess_corpus_writes_valid_utf8_jsonl_schema(tmp_path: Path) -> None:
    input_path = tmp_path / "extracted.jsonl"
    output_path = tmp_path / "corpus.jsonl"

    rec = _make_record(
        answer_text=(
            "الإيمان المسيحي يقوم على وحدانية الله (تث 6: 4). "
            "(ستجد النص الكامل للكتاب المقدس هنا في موقع الأنبا تكلا)."
        ),
        references=["كتاب اللاهوت المقارن"],
    )
    input_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    chunks = preprocess_corpus(input_path=input_path, output_path=output_path)
    assert len(chunks) == 1

    raw_output = output_path.read_text(encoding="utf-8")
    # Ensure Arabic is written directly (ensure_ascii=False), not \uXXXX escaped.
    assert "الإيمان المسيحي" in raw_output
    assert "\\u0627" not in raw_output

    loaded = [json.loads(line) for line in raw_output.splitlines() if line.strip()]
    assert len(loaded) == 1
    row = loaded[0]
    assert set(row.keys()) == EXPECTED_SCHEMA_KEYS
    assert row["chunk_index"] == 1
    assert row["total_chunks"] == 1
    assert row["references"] == ["كتاب اللاهوت المقارن"]
    assert row["word_count"] == len(row["text_display"].split())
    assert row["topic"] in VALID_TOPICS
    assert strip_site_plugs(row["text_display"]) == row["text_display"]


def test_classify_topic_covers_doctrinal_categories_and_disambiguation() -> None:
    assert classify_topic("ما هو سر المعمودية؟", "أهمية سر المعمودية") == TOPIC_SACRAMENTS
    assert (
        classify_topic("لماذا احتاج المسيح للمعمودية؟", "هل تعمد من يوحنا المعمدان؟")
        == TOPIC_INCARNATION
    )
    assert classify_topic("معنى كلمة أقنوم والثالوث القدوس") == TOPIC_TRINITY
    assert classify_topic("رسم الثالوث القدوس") == TOPIC_TRINITY
    assert classify_topic("كيف مات المسيح على الصليب للفداء؟") == TOPIC_REDEMPTION
    assert classify_topic("هل صلب يهوذا بدلًا من المسيح؟") == TOPIC_REDEMPTION
    assert (
        classify_topic("الاختلافات بين الطوائف المسيحية الأرثوذكسية والكاثوليكية")
        == TOPIC_DENOMINATIONS
    )
    assert classify_topic("الفرق بين شفاعة المسيح وشفاعة القديسين") == TOPIC_TRADITION
    assert classify_topic("القرآن والمسيحية وحرية الأديان") == TOPIC_APOLOGETICS
    assert classify_topic("سؤال عام غير مصنف", "نص قصير") == TOPIC_GENERAL


def test_long_question_header_capped_and_extra_site_plugs_stripped() -> None:
    long_q = " ".join(f"كلمة{i}" for i in range(250))
    long_a = "\n\n".join(
        " ".join(f"إجابة{p}_{w}" for w in range(90)) for p in range(5)
    )
    rec = _make_record(question_text=long_q, answer_text=long_a)
    chunks = chunk_record(rec)
    assert len(chunks) >= 2
    assert chunks[0].word_count <= 430
    assert "..." in chunks[0].text_display

    plug_sample = (
        'آية الإنجيل (يو 3: 13) (نص الإنجيل موجود هنا بموقع الأنبا تكلا)، '
        "وقد تحدثنا عن هذا الموضوع هنا في موقع الأنبا تكلاهيمانوت في أقسام أخرى.\n\n"
        "(*) المصدر: من مقالات وأبحاث موقع الأنبا تكلاهيمانوت"
    )
    cleaned = clean_display_text(plug_sample)
    assert "موقع الأنبا تكلا" not in cleaned
    assert "(يو 3: 13)" in cleaned


def test_book_parent_child_chunking_writes_parents_jsonl_and_content_hash(
    tmp_path: Path,
) -> None:
    # Build a ~1,050-word multi-paragraph theological book chapter.
    paras = []
    for idx in range(1, 13):
        p = (
            f"الفقرة اللاهوتية {idx} تشرح عقيدة الطبيعة الواحدة لله الكلمة المتجسد "
            "في تعليم القديس كيرلس الكبير والكنيسة القبطية الأرثوذكسية بوضوح عميق. "
            f"ويؤكد الكتاب المقدس في المقطع {idx} أن اللاهوت اتحد بالناسوت بغير اختلاط "
            "ولا امتزاج ولا تغيير ولا انفصال منذ لحظة التجسد الإلهي وإلى الأبد. "
            f"وهذه الفكرة الجوهرية رقم {idx} توضح تمامًا وحدة شخص السيد المسيح الفادي "
            "والكفارة الأبدية التي قدمها على الصليب من أجل خلاص البشرية كلها. "
            f"وتختم الفقرة {idx} بالاستشهاد بشهادة الإنجيل المقدس وآباء الكنيسة الأولى."
        )
        paras.append(p)

    book_record = {
        "doc_id": "nature_of_christ__ch01__1234abcd",
        "url": "https://st-takla.org/books/nature-of-christ/01.html",
        "book": "طبيعة المسيح",
        "book_id": "nature_of_christ",
        "book_title": "طبيعة المسيح",
        "chapter_title": "الطبيعة الواحدة للكلمة المتجسد",
        "section": "طبيعة المسيح",
        "source_type": "book",
        "author": "قداسة البابا شنودة الثالث",
        "question_number": 1,
        "question_title": "الطبيعة الواحدة للكلمة المتجسد",
        "question_text": "الطبيعة الواحدة للكلمة المتجسد",
        "answer_text": "\n\n".join(paras),
        "references": ["كتاب طبيعة المسيح - البابا شنودة الثالث"],
    }

    children, parents = chunk_record_with_parents(book_record)
    assert len(parents) >= 2
    assert len(children) > len(parents)

    parent_ids = {p.parent_id for p in parents}
    for parent in parents:
        assert 200 <= parent.word_count <= 650
        assert parent.book_title == "طبيعة المسيح"
        assert parent.author == "قداسة البابا شنودة الثالث"

    for child in children:
        assert child.parent_id in parent_ids
        assert child.source_type == "book"
        assert child.word_count <= 280
        assert len(child.content_hash) == 16

    # Deterministic content_hash changes when text or topic changes.
    h1 = compute_chunk_content_hash(
        text_display="نص أ",
        topic=TOPIC_INCARNATION,
        author="البابا شنودة",
        book_title="طبيعة المسيح",
        chapter_title="فصل 1",
        source_type="book",
        parent_id="p1",
    )
    h2 = compute_chunk_content_hash(
        text_display="نص ب",
        topic=TOPIC_INCARNATION,
        author="البابا شنودة",
        book_title="طبيعة المسيح",
        chapter_title="فصل 1",
        source_type="book",
        parent_id="p1",
    )
    assert h1 != h2

    # preprocess_corpus writes both corpus.jsonl and sibling parents.jsonl in UTF-8.
    in_path = tmp_path / "extracted.jsonl"
    out_corpus = tmp_path / "corpus.jsonl"
    out_parents = tmp_path / "parents.jsonl"
    in_path.write_text(json.dumps(book_record, ensure_ascii=False) + "\n", encoding="utf-8")

    preprocess_corpus(input_path=in_path, output_path=out_corpus)
    assert out_corpus.is_file()
    assert out_parents.is_file()
    loaded_parents = [
        json.loads(line)
        for line in out_parents.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(loaded_parents) == len(parents)
