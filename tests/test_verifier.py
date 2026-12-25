"""Fast offline unit tests for deterministic post-generation verification (src/verifier.py)."""

from __future__ import annotations

from src.verifier import (
    extract_bible_refs,
    normalize_markdown_bullets,
    sanitize_theological_terms,
    verify_answer,
)


def test_sanitize_theological_terms_prefixes_and_zero_false_positives() -> None:
    text = (
        "يعترف الإنسان أمام الآب الكاهن، ويتوجه للآب الكاهن والآب الكاهن "
        "وبالآب الكاهن، ويسترشد بـالآب الاعتراف أو آب الاعتراف وللآب الاعتراف. "
        "ونؤمن بالإله المتسجد وللمتسجد، وسر لاعراف، وقصة اعتراف داود النبي لناثان الملك "
        "وكذلك ناثان الملك ومراثهم الأبدي، ومعناه لغويًا ولاروتيًّا ولاروتية واللاروتي."
    )
    cleaned, fixes = sanitize_theological_terms(text)

    assert "الآب الكاهن" not in cleaned
    assert "للآب الكاهن" not in cleaned
    assert "الآب الاعتراف" not in cleaned
    assert "آب الاعتراف" not in cleaned
    assert "المتسجد" not in cleaned
    assert "لاعراف" not in cleaned
    assert "ناثان الملك" not in cleaned
    assert "لاروتي" not in cleaned

    assert "الأب الكاهن" in cleaned
    assert "للأب الكاهن" in cleaned
    assert "والأب الكاهن" in cleaned
    assert "أب الاعتراف" in cleaned
    assert "لأب الاعتراف" in cleaned
    assert "المتجسد" in cleaned
    assert "للمتجسد" in cleaned
    assert "لاعتراف" in cleaned
    assert "داود الملك لناثان النبي" in cleaned
    assert "وميراثهم الأبدي" in cleaned
    assert "ولاهوتيًّا" in cleaned
    assert "ولاهوتية" in cleaned
    assert "واللاهوتي" in cleaned
    assert len(fixes) >= 7

    # Standalone "الآب" (God the Father) and valid theological/patristic terms stay untouched.
    protected = (
        "باسم الآب والابن والروح القدس، الإله الواحد. من عند الآب ينبثق، "
        "والآب السماوي أرسل ابنه. ونؤمن بسر الميرون ومجمع خلقيدونية "
        "وحامل الأيقونوستاسيس وشفاعة المسيح الكفارية وتراثهم الكنسي واللاهوتي."
    )
    out, protected_fixes = sanitize_theological_terms(protected)
    assert out == protected
    assert protected_fixes == []


def test_normalize_markdown_bullets_fixes_collapsed_dashes_without_breaking_prose() -> None:
    collapsed = "تتعدد الأسباب:- النقطة الأولى. - النقطة الثانية. - النقطة الثالثة."
    fixed, did_fix = normalize_markdown_bullets(collapsed)
    assert did_fix is True
    assert fixed == "تتعدد الأسباب:\n- النقطة الأولى.\n- النقطة الثانية.\n- النقطة الثالثة."

    # Verse ranges and prose dashes remain completely untouched.
    untouched = (
        "قال الرب (يو 20: 21-23) -كما ورد في الإنجيل- نقلاً عن كتاب سؤال وجواب - القمص صليب حكيم."
    )
    out, changed = normalize_markdown_bullets(untouched)
    assert out == untouched
    assert changed is False


def test_bible_verse_grounding_aliases_ranges_rtl_flip_and_compound_parens() -> None:
    source_chunks = [
        (
            "منح الرب الرسل سلطان الحل (مت 16: 19، 18: 18) "
            "وقال بعد قيامته (إنجيل يوحنا 20: 21-23) "
            "وكما جاء في (2صم 12: 13، 15) و(راعوث 1: 16؛ إرميا 7: 16). "
            "ولنا شفيع عند الآب (1يو1:2) وقال للشاب الغني (مت17:19) "
            "وفي (رسالة بولس الرسول الثانية إلى تيموثاوس 2: 2). "
            "وكما ورد في ملاخي 2: 7 بغير أقواس."
        ),
        "مرجع إضافي: شرح رسالة عبرانيين 7: 26",
    ]

    answer = (
        "أكد الكتاب سلطان الكنيسة (متى 16: 19) و(مت 18: 18) و(يوحنا ٢٠: ٢٢) [1]، "
        "وكذلك (2 صموئيل 12: 13) و(ملا 2: 7) و(عب 7: 26) [1]، "
        "وشفاعة المسيح (1 يو 2: 1) و(مت 19: 17) و(2تي 2: 2) "
        "و(راعوث 1: 16؛ إرميا 7: 16) [1]. "
        "ولا يُقصد به (سورة البقرة 111) ولا (عام 451 م.) ولا حاشية (1)."
    )
    final, report = verify_answer(answer, source_chunks, strip_ungrounded=False)
    assert report.passed is True
    assert report.ungrounded_verses == []
    assert len(report.verified_verses) >= 10
    assert final == answer

    # Verify Quranic refs, years, and footnotes were not extracted as Bible refs.
    non_bible = extract_bible_refs("(سورة البقرة 111) (سورة المائدة 82) (عام 451 م.) (1)")
    assert non_bible == []


def test_verify_answer_detects_and_strips_ungrounded_bible_citations() -> None:
    sources = ["قال الرب لتلاميذه: اقبلوا الروح القدس (يو 20: 21-23)."]
    answer = (
        "المسيح وهب الرسل سلطان المغفرة (يو 20: 22) [1]، "
        "وهكذا محبة الله (يو 3: 16) و(يو 20: 21؛ مت 99: 99) [1]."
    )

    # First pass (without stripping): flags both ungrounded refs cleanly.
    _, report = verify_answer(answer, sources, strip_ungrounded=False)
    assert report.passed is False
    assert "يو 3: 16" in report.ungrounded_verses
    assert "مت 99: 99" in report.ungrounded_verses
    assert "يو 20: 22" in report.verified_verses
    assert report.warnings

    # Fallback pass (strip_ungrounded=True): removes ungrounded refs while preserving grounded ones.
    stripped, report2 = verify_answer(answer, sources, strip_ungrounded=True, retried=True)
    assert report2.passed is False
    assert report2.retried is True
    assert "(يو 20: 22)" in stripped
    assert "(يو 20: 21)" in stripped
    assert "يو 3: 16" not in stripped
    assert "مت 99: 99" not in stripped


def test_pope_shenouda_book_citation_variants_and_patristic_ignores() -> None:
    book_sources = [
        "لبستم المسيح (غلا 3: 27) وكذلك (انظر أيضًا غلا 2: 17) و(1أي 18: 10) و(2أي20:4). "
        "وأسكب روحي (يوء 2: 28) وفي (المزمور 82: 6-7) و(سفر الأعمال 31:28). "
        "وبحسب (رسالة بطرس الرسول الأولى 5: 13) "
        "و(رسالة بولس الرسول الأولى إلى أهل كورنثوس 11: 23). "
        "ومكتوبة أمامه في سفر التذكرة (مل 3: 16) وأيضًا (1 مل 11: 34) و(2مل 2: 11)."
    ]
    answer = (
        "تشهد الآيات في (غل 3: 27) و(غلا 2: 17) و(1أخ 18: 10) و(2 أخبار 4: 20) "
        "و(يوئيل 2: 28) و(مز 82: 6) و(أع 28: 31) و(1بط 5: 13) و(1كو 11: 23) "
        "و(ملا 3: 16) و(1مل 11: 34) و(2 ملوك 2: 11) [1]."
    )
    _, report = verify_answer(answer, book_sources, strip_ungrounded=False)
    assert report.passed is True
    assert report.ungrounded_verses == []
    assert len(report.verified_verses) == 12

    # Bare "مل" with chapter > 4 (e.g., Kings chapter 18) must NOT be misclassified as Malachi.
    assert extract_bible_refs("(مل 18: 21)", parenthetical_only=True) == []
    # Numbered Kings citations stay strictly 1kgs / 2kgs.
    kings_refs = extract_bible_refs("(1مل 11: 34) (2 مل 2: 11)", parenthetical_only=True)
    assert [(r.book, r.chapter) for r in kings_refs] == [("1kgs", 11), ("2kgs", 2)]

    # Patristic / conciliar references must NOT be falsely parsed as Bible verses.
    patristic = extract_bible_refs(
        "(تفسير متى مقالة 11:4) (قرطاجنة: 7) (مجمع نيقية 325 م.)",
        parenthetical_only=True,
    )
    assert patristic == []
