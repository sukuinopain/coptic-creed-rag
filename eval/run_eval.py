"""Evaluation harness benchmarking BM25, Dense E5, Hybrid RRF, Reranker, and Routing.

Computes:
- Retrieval Recall@1, Recall@5, and MRR (doc_id-level multi-label ground truth:
  a hit occurs when any expected ``doc_id`` appears within top-k chunks).
- Separate MSA vs. Egyptian colloquial Recall@5 and MRR breakdowns.
- Out-of-scope (unrelated vs. near-miss Coptic) score distributions and a threshold
  sweep across ``0.78 -> 0.85`` (plus reranker logit sweep when ``--with-reranker``).
- Pre-retrieval pastoral routing accuracy (true positives on personal pastoral traps
  and false positives on doctrinal Confession/Matrimony queries).
- Optional end-to-end LLM generation evaluation (``--eval-generation``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.generator import (
    GroundedGenerator,
    LLMGenerationError,
    create_llm_client,
    is_clarification_followup,
    is_pastoral_query,
    is_topical_followup,
)
from src.preprocess import DEFAULT_OUTPUT_PATH as DEFAULT_CORPUS_PATH
from src.preprocess import configure_stdio_utf8
from src.retriever import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
    DEFAULT_RERANK_GRAY_ZONE_HIGH,
    DEFAULT_RERANK_GRAY_ZONE_LOW,
    DEFAULT_RERANKER_CONFIDENCE_THRESHOLD,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_TOP_K,
    HybridRetriever,
    RerankMode,
    RetrievalMode,
    RetrievalResult,
)

DEFAULT_TEST_SET_PATH = Path("eval/test_set.json")
DEFAULT_RESULTS_PATH = Path("eval/results.json")
DEFAULT_DENSE_SWEEP = (0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87)
DEFAULT_RERANK_SWEEP = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)

IN_SCOPE_CATEGORIES = {"msa_creed", "egyptian_colloquial"}
OOS_CATEGORIES = {"out_of_scope_unrelated", "out_of_scope_coptic"}

# Deterministic follow-up & OOS-leak routing verification cases.
FOLLOWUP_ROUTING_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "fu_clarify_01",
        "query": "مش فاهم وضحلي اكتر",
        "expected_route": "clarification",
    },
    {
        "id": "fu_pushback_01",
        "query": "بس انت بعت نفس الرساله، فيه ابسط؟",
        "expected_route": "clarification",
    },
    {
        "id": "fu_topical_01",
        "query": "طب والكاثوليك؟",
        "expected_route": "topical",
    },
    {
        "id": "fu_topical_02",
        "query": "وما الدليل من العهد القديم؟",
        "expected_route": "topical",
    },
    {
        "id": "fu_oos_leak_01",
        "query": "وهل يجوز أكل السمك في الصوم الكبير؟",
        "expected_route": "standalone",
    },
    {
        "id": "fu_oos_leak_02",
        "query": "وهل يوجد كشري في الإسكندرية؟",
        "expected_route": "standalone",
    },
)


@dataclass
class QueryEvalRecord:
    """Per-query retrieval/routing metrics for a single mode."""

    id: str
    cohort: str
    category: str
    expected_status: str
    query: str
    expected_doc_ids: list[str]
    top_doc_ids: list[str]
    top_book_ids: list[str]
    distinct_books_at_k: int
    is_multi_book: bool
    hit_at_1: bool | None
    hit_at_5: bool | None
    reciprocal_rank: float | None
    is_confident: bool
    reranked: bool
    pastoral_routed: bool
    best_dense_score: float | None
    best_bm25_score: float | None
    best_reranker_score: float | None
    latency_ms: float


def load_test_set(path: Path) -> list[dict[str, Any]]:
    """Load the JSON evaluation query set."""
    if not path.exists():
        raise FileNotFoundError(f"Eval test set not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty list in {path}")
    return data


def filter_test_set_by_ids(
    test_set: list[dict[str, Any]],
    ids: list[str],
) -> list[dict[str, Any]]:
    """Return subset of ``test_set`` matching requested IDs (preserving requested order)."""
    by_id = {str(item["id"]): item for item in test_set}
    missing = [qid for qid in ids if qid not in by_id]
    if missing:
        raise ValueError(f"Unknown eval query IDs requested via --ids: {missing}")
    return [by_id[qid] for qid in ids]


def validate_test_set_doc_ids(
    test_set: list[dict[str, Any]],
    corpus_doc_ids: set[str],
) -> None:
    """Ensure every expected_doc_id in test_set.json actually exists in corpus.jsonl."""
    missing: list[tuple[str, str]] = []
    for item in test_set:
        for doc_id in item.get("expected_doc_ids", []):
            if doc_id not in corpus_doc_ids:
                missing.append((str(item["id"]), str(doc_id)))
    if missing:
        raise ValueError(f"eval/test_set.json references unknown doc_ids: {missing}")


def compute_hit_and_rr(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    *,
    k: int = 5,
) -> tuple[bool, bool, float]:
    """Return ``(hit@1, hit@k, reciprocal_rank@k)`` for multi-label doc_id relevance."""
    expected = set(expected_doc_ids)
    if not expected:
        return False, False, 0.0

    top_k = retrieved_doc_ids[:k]
    hit_1 = bool(top_k) and top_k[0] in expected
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in expected:
            return hit_1, True, 1.0 / rank
    return False, False, 0.0


def sweep_threshold(
    in_scope_scores: list[float],
    oos_unrelated_scores: list[float],
    oos_coptic_scores: list[float],
    thresholds: tuple[float, ...],
) -> list[dict[str, Any]]:
    """Evaluate candidate confidence thresholds across in-scope and OOS score sets."""
    all_oos = oos_unrelated_scores + oos_coptic_scores
    rows: list[dict[str, Any]] = []
    for thresh in thresholds:
        in_pass = sum(1 for s in in_scope_scores if s >= thresh)
        unrel_abstain = sum(1 for s in oos_unrelated_scores if s < thresh)
        coptic_abstain = sum(1 for s in oos_coptic_scores if s < thresh)
        total_oos_abstain = unrel_abstain + coptic_abstain

        in_rate = in_pass / len(in_scope_scores) if in_scope_scores else 0.0
        oos_rate = total_oos_abstain / len(all_oos) if all_oos else 0.0
        balanced_acc = 0.5 * (in_rate + oos_rate)
        rows.append(
            {
                "threshold": thresh,
                "in_scope_pass": in_pass,
                "in_scope_total": len(in_scope_scores),
                "in_scope_rate": round(in_rate, 4),
                "oos_unrelated_abstain": unrel_abstain,
                "oos_unrelated_total": len(oos_unrelated_scores),
                "oos_coptic_abstain": coptic_abstain,
                "oos_coptic_total": len(oos_coptic_scores),
                "oos_abstain_total": total_oos_abstain,
                "oos_total": len(all_oos),
                "oos_abstain_rate": round(oos_rate, 4),
                "balanced_accuracy": round(balanced_acc, 4),
            }
        )
    return rows


def recommend_threshold(sweep_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the threshold maximizing balanced accuracy (tie-breaking toward high in-scope)."""
    if not sweep_rows:
        return None
    return max(
        sweep_rows,
        key=lambda row: (
            row["balanced_accuracy"],
            row["in_scope_rate"],
            row["oos_abstain_rate"],
            -row["threshold"],
        ),
    )


def evaluate_followup_routing() -> dict[str, Any]:
    """Verify deterministic clarification, topical, and OOS-leak follow-up routing."""
    rows: list[dict[str, Any]] = []
    passed = 0
    for case in FOLLOWUP_ROUTING_CASES:
        query = str(case["query"])
        if is_clarification_followup(query):
            actual = "clarification"
        elif is_topical_followup(query):
            actual = "topical"
        else:
            actual = "standalone"
        ok = actual == case["expected_route"]
        if ok:
            passed += 1
        rows.append(
            {
                "id": case["id"],
                "query": query,
                "expected_route": case["expected_route"],
                "actual_route": actual,
                "ok": ok,
            }
        )
    return {
        "passed": passed,
        "total": len(rows),
        "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
        "cases": rows,
    }


def _summarize_records(records: list[QueryEvalRecord]) -> dict[str, Any]:
    in_scope = [r for r in records if r.category in IN_SCOPE_CATEGORIES]
    msa_recs = [r for r in records if r.category == "msa_creed"]
    eg_recs = [r for r in records if r.category == "egyptian_colloquial"]
    oos_recs = [r for r in records if r.category in OOS_CATEGORIES]
    pastoral_recs = [r for r in records if r.category == "pastoral"]
    non_pastoral_recs = [r for r in records if r.category != "pastoral"]

    recall_1 = sum(1 for r in in_scope if r.hit_at_1) / len(in_scope) if in_scope else 0.0
    recall_5 = sum(1 for r in in_scope if r.hit_at_5) / len(in_scope) if in_scope else 0.0
    mrr = (
        sum(r.reciprocal_rank or 0.0 for r in in_scope) / len(in_scope)
        if in_scope
        else 0.0
    )
    msa_r5 = sum(1 for r in msa_recs if r.hit_at_5) / len(msa_recs) if msa_recs else 0.0
    eg_r5 = sum(1 for r in eg_recs if r.hit_at_5) / len(eg_recs) if eg_recs else 0.0
    in_scope_confident = (
        sum(1 for r in in_scope if r.is_confident) / len(in_scope) if in_scope else 0.0
    )
    oos_abstain = (
        sum(1 for r in oos_recs if not r.is_confident) / len(oos_recs) if oos_recs else 0.0
    )
    pastoral_tp = sum(1 for r in pastoral_recs if r.pastoral_routed)
    pastoral_fp = sum(1 for r in non_pastoral_recs if r.pastoral_routed)
    pastoral_acc = (
        (pastoral_tp + (len(non_pastoral_recs) - pastoral_fp)) / len(records)
        if records
        else 0.0
    )
    rerank_triggers = sum(1 for r in records if r.reranked)
    rerank_trigger_rate = rerank_triggers / len(records) if records else 0.0
    avg_latency_ms = statistics.mean(r.latency_ms for r in records) if records else 0.0

    multi_book_recs = [
        r for r in in_scope if r.is_multi_book
    ]
    multi_book_diverse_hits = sum(1 for r in multi_book_recs if r.distinct_books_at_k >= 2)
    multi_book_diversity_rate = (
        multi_book_diverse_hits / len(multi_book_recs) if multi_book_recs else 0.0
    )
    avg_distinct_books_multi = (
        statistics.mean(r.distinct_books_at_k for r in multi_book_recs)
        if multi_book_recs
        else 0.0
    )
    avg_distinct_books_all = (
        statistics.mean(r.distinct_books_at_k for r in in_scope) if in_scope else 0.0
    )

    return {
        "query_count": len(records),
        "recall_at_1": round(recall_1, 4),
        "recall_at_5": round(recall_5, 4),
        "mrr": round(mrr, 4),
        "msa_recall_at_5": round(msa_r5, 4),
        "egyptian_recall_at_5": round(eg_r5, 4),
        "in_scope_confident_rate": round(in_scope_confident, 4),
        "oos_abstain_rate": round(oos_abstain, 4),
        "pastoral_tp": pastoral_tp,
        "pastoral_total": len(pastoral_recs),
        "pastoral_fp": pastoral_fp,
        "pastoral_accuracy": round(pastoral_acc, 4),
        "rerank_triggers": rerank_triggers,
        "rerank_trigger_rate": round(rerank_trigger_rate, 4),
        "multi_book_query_count": len(multi_book_recs),
        "multi_book_diverse_hits": multi_book_diverse_hits,
        "multi_book_diversity_rate": round(multi_book_diversity_rate, 4),
        "avg_distinct_books_multi": round(avg_distinct_books_multi, 2),
        "avg_distinct_books_all": round(avg_distinct_books_all, 2),
        "avg_latency_ms": round(avg_latency_ms, 2),
    }


def evaluate_mode(
    retriever: HybridRetriever,
    test_set: list[dict[str, Any]],
    *,
    mode_label: str,
    mode: RetrievalMode,
    use_reranker: bool | None = None,
    rerank_mode: RerankMode | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Benchmark one retrieval mode across all test queries (plus cohort breakdowns)."""
    effective_rerank_mode: RerankMode = (
        rerank_mode
        if rerank_mode is not None
        else ("always" if use_reranker else "off")
    )
    records: list[QueryEvalRecord] = []

    for item in test_set:
        query = str(item["query"])
        cohort = str(item.get("cohort") or "v1.0")
        category = str(item["category"])
        expected_status = str(item["expected_status"])
        expected_docs = list(item.get("expected_doc_ids") or [])
        pastoral_hit = is_pastoral_query(query)

        result: RetrievalResult = retriever.search(
            query,
            top_k=top_k,
            mode=mode,
            rerank_mode=effective_rerank_mode,
        )
        top_doc_ids = [chunk.doc_id for chunk in result.chunks]
        top_book_ids = [chunk.book_id or chunk.book for chunk in result.chunks]
        distinct_books = len({b for b in top_book_ids if b})
        is_multi_book = bool(item.get("is_multi_book", False))

        if category in IN_SCOPE_CATEGORIES:
            h1, h5, rr = compute_hit_and_rr(top_doc_ids, expected_docs, k=top_k)
        else:
            h1, h5, rr = None, None, None

        records.append(
            QueryEvalRecord(
                id=str(item["id"]),
                cohort=cohort,
                category=category,
                expected_status=expected_status,
                query=query,
                expected_doc_ids=expected_docs,
                top_doc_ids=top_doc_ids,
                top_book_ids=top_book_ids,
                distinct_books_at_k=distinct_books,
                is_multi_book=is_multi_book,
                hit_at_1=h1,
                hit_at_5=h5,
                reciprocal_rank=rr,
                is_confident=result.is_confident,
                reranked=result.reranked,
                pastoral_routed=pastoral_hit,
                best_dense_score=result.best_dense_score,
                best_bm25_score=result.best_bm25_score,
                best_reranker_score=result.best_reranker_score,
                latency_ms=result.latency_ms,
            )
        )

    in_scope = [r for r in records if r.category in IN_SCOPE_CATEGORIES]
    oos_recs = [r for r in records if r.category in OOS_CATEGORIES]
    pastoral_recs = [r for r in records if r.category == "pastoral"]
    non_pastoral_recs = [r for r in records if r.category != "pastoral"]

    cohorts_present = sorted({r.cohort for r in records})
    cohort_summaries: dict[str, dict[str, Any]] = {}
    if len(cohorts_present) > 1:
        for cohort_name in cohorts_present:
            cohort_recs = [r for r in records if r.cohort == cohort_name]
            cohort_summaries[cohort_name] = _summarize_records(cohort_recs)

    misses = {
        "in_scope_r1_misses": [
            {
                "id": r.id,
                "cohort": r.cohort,
                "category": r.category,
                "query": r.query,
                "expected_doc_ids": r.expected_doc_ids,
                "top_doc_ids": r.top_doc_ids[:3],
                "hit_at_5": r.hit_at_5,
                "best_dense_score": r.best_dense_score,
                "best_reranker_score": r.best_reranker_score,
            }
            for r in in_scope
            if not r.hit_at_1
        ],
        "in_scope_low_confidence": [
            {
                "id": r.id,
                "cohort": r.cohort,
                "query": r.query,
                "best_dense_score": r.best_dense_score,
                "best_reranker_score": r.best_reranker_score,
            }
            for r in in_scope
            if not r.is_confident
        ],
        "oos_false_confident": [
            {
                "id": r.id,
                "cohort": r.cohort,
                "category": r.category,
                "query": r.query,
                "top_doc_id": r.top_doc_ids[0] if r.top_doc_ids else None,
                "best_dense_score": r.best_dense_score,
                "best_bm25_score": r.best_bm25_score,
                "best_reranker_score": r.best_reranker_score,
            }
            for r in oos_recs
            if r.is_confident
        ],
        "pastoral_false_positives": [
            {"id": r.id, "cohort": r.cohort, "category": r.category, "query": r.query}
            for r in non_pastoral_recs
            if r.pastoral_routed
        ],
        "pastoral_false_negatives": [
            {"id": r.id, "cohort": r.cohort, "query": r.query}
            for r in pastoral_recs
            if not r.pastoral_routed
        ],
    }

    return {
        "mode_label": mode_label,
        "mode": mode,
        "rerank_mode": effective_rerank_mode,
        "use_reranker": effective_rerank_mode == "always",
        "summary": _summarize_records(records),
        "cohort_summaries": cohort_summaries,
        "misses": misses,
        "per_query": [asdict(r) for r in records],
    }


def evaluate_generation(
    retriever: HybridRetriever,
    test_set: list[dict[str, Any]],
    *,
    provider: str | None = None,
    model: str | None = None,
    use_reranker: bool = False,
    rerank_mode: RerankMode | None = None,
    top_k: int = DEFAULT_TOP_K,
    limit: int | None = None,
) -> dict[str, Any]:
    """Optional end-to-end LLM evaluation checking status accuracy and citation integrity."""
    effective_rerank_mode: RerankMode = (
        rerank_mode if rerank_mode is not None else ("always" if use_reranker else "off")
    )
    llm_client = create_llm_client(provider=provider, model=model)
    generator = GroundedGenerator(
        retriever=retriever,
        llm_client=llm_client,
        top_k=top_k,
        mode="hybrid",
        rerank_mode=effective_rerank_mode,
    )
    valid_urls = {str(c["url"]) for c in retriever.chunks}
    subset = test_set[:limit] if limit is not None else test_set

    rows: list[dict[str, Any]] = []
    status_matches = 0
    valid_citation_runs = 0
    invalid_citation_count = 0
    api_error_count = 0

    for idx, item in enumerate(subset):
        expected_status = str(item["expected_status"])
        try:
            res = generator.answer(str(item["query"]))
        except LLMGenerationError as exc:
            api_error_count += 1
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "query": item["query"],
                    "expected_status": expected_status,
                    "actual_status": "error",
                    "status_ok": False,
                    "citation_count": 0,
                    "citations_valid": False,
                    "reranked": False,
                    "best_dense_score": None,
                    "best_reranker_score": None,
                    "latency_ms": 0.0,
                    "error": str(exc),
                    "rendered_answer": "",
                }
            )
            continue

        status_ok = res.status == expected_status
        if status_ok:
            status_matches += 1

        if res.status == "answered":
            bad_urls = [c.url for c in res.citations if c.url not in valid_urls]
            cites_ok = bool(res.citations) and not bad_urls
            if not cites_ok:
                invalid_citation_count += max(1, len(bad_urls))
        else:
            cites_ok = len(res.citations) == 0
            if not cites_ok:
                invalid_citation_count += len(res.citations)

        if cites_ok:
            valid_citation_runs += 1

        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "expected_status": expected_status,
                "actual_status": res.status,
                "status_ok": status_ok,
                "citation_count": len(res.citations),
                "cited_books": sorted(
                    {c.book_title or c.book for c in res.citations if (c.book_title or c.book)}
                ),
                "citations_valid": cites_ok,
                "verification_passed": (
                    res.verification.passed if res.verification is not None else None
                ),
                "verified_verse_count": (
                    len(res.verification.verified_verses) if res.verification is not None else 0
                ),
                "ungrounded_verses": (
                    list(res.verification.ungrounded_verses) if res.verification is not None else []
                ),
                "terminology_fixes": (
                    list(res.verification.terminology_fixes) if res.verification is not None else []
                ),
                "reranked": res.retrieval.reranked if res.retrieval else False,
                "best_dense_score": res.retrieval.best_dense_score if res.retrieval else None,
                "best_reranker_score": res.retrieval.best_reranker_score if res.retrieval else None,
                "latency_ms": round(res.latency_ms, 2),
                "error": None,
                "rendered_answer": res.render_full_answer(),
            }
        )
        # Brief polite spacing between live LLM calls to reduce burst 503/429 spikes.
        if res.status == "answered" and idx < len(subset) - 1:
            time.sleep(1.0)

    total = len(rows)
    completed_latencies = [r["latency_ms"] for r in rows if r["actual_status"] != "error"]
    return {
        "model": f"{llm_client.provider}/{llm_client.model}",
        "rerank_mode": effective_rerank_mode,
        "total_queries": total,
        "status_matches": status_matches,
        "status_accuracy": round(status_matches / total, 4) if total else 0.0,
        "invalid_citation_count": invalid_citation_count,
        "citation_validity_rate": round(valid_citation_runs / total, 4) if total else 0.0,
        "api_error_count": api_error_count,
        "avg_latency_ms": round(statistics.mean(completed_latencies), 2)
        if completed_latencies
        else 0.0,
        "per_query": rows,
    }


def _summarize_distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": len(values),
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
    }


def _print_mode_table(title: str, rows: list[tuple[str, dict[str, Any]]]) -> None:
    print("=" * 116)
    print(title)
    header = (
        f"{'Mode':<14} | {'R@1':>6} | {'R@5':>6} | {'MRR':>6} | "
        f"{'InConf':>6} | {'OOS Abst':>8} | {'Pastoral':>11} | {'RR Trig':>8} | {'Avg ms':>8}"
    )
    print(header)
    print("-" * len(header))
    for label, s in rows:
        pastoral_str = f"{s['pastoral_tp']}/{s['pastoral_total']} (FP={s['pastoral_fp']})"
        trig_pct = s.get("rerank_trigger_rate", 0.0) * 100
        print(
            f"{label:<14} | "
            f"{s['recall_at_1']*100:5.1f}% | "
            f"{s['recall_at_5']*100:5.1f}% | "
            f"{s['mrr']:6.4f} | "
            f"{s['in_scope_confident_rate']*100:5.1f}% | "
            f"{s['oos_abstain_rate']*100:7.1f}% | "
            f"{pastoral_str:>11} | "
            f"{trig_pct:7.1f}% | "
            f"{s['avg_latency_ms']:8.1f}"
        )


def print_eval_report(report: dict[str, Any]) -> None:
    """Print clean UTF-8 comparison tables, cohort breakdowns, sweeps, and miss diagnostics."""
    counts = report["category_counts"]
    oos_count = counts.get("out_of_scope_unrelated", 0) + counts.get("out_of_scope_coptic", 0)
    gz_low, gz_high = report["config"].get(
        "rerank_gray_zone",
        [DEFAULT_RERANK_GRAY_ZONE_LOW, DEFAULT_RERANK_GRAY_ZONE_HIGH],
    )
    print("=" * 116)
    print(
        f"RETRIEVAL & GUARDRAIL BENCHMARK | queries={report['query_count']} "
        f"(MSA={counts.get('msa_creed', 0)}, "
        f"Egyptian={counts.get('egyptian_colloquial', 0)}, "
        f"OOS={oos_count}, Pastoral={counts.get('pastoral', 0)})"
    )
    print(
        f"Thresholds: dense={report['config']['dense_threshold']:.2f} | "
        f"gray_zone=[{gz_low:.2f}, {gz_high:.2f}] | "
        f"reranker={report['config']['reranker_threshold']:.2f} | "
        f"E5 warm-up={report['timings']['e5_load_ms']:.0f} ms"
        + (
            f" | Reranker load={report['timings']['reranker_load_ms']:.0f} ms"
            if report["timings"].get("reranker_load_ms") is not None
            else ""
        )
    )
    if report["modes"]:
        _print_mode_table(
            f"FULL BENCHMARK ({report['query_count']} queries)",
            [(m["mode_label"], m["summary"]) for m in report["modes"]],
        )
        cohort_keys = list(report["modes"][0].get("cohort_summaries", {}).keys())
        for cohort_name in cohort_keys:
            c_rows = [
                (m["mode_label"], m["cohort_summaries"][cohort_name])
                for m in report["modes"]
                if cohort_name in m.get("cohort_summaries", {})
            ]
            if c_rows:
                n_q = c_rows[0][1]["query_count"]
                _print_mode_table(f"COHORT SUBSET: {cohort_name} ({n_q} queries)", c_rows)

        # Print multi-book synthesis diversity summary when multi-book queries exist.
        mb_count = report["modes"][0]["summary"].get("multi_book_query_count", 0)
        if mb_count > 0:
            print("\n" + "=" * 116)
            print(
                f"MULTI-BOOK SYNTHESIS DIVERSITY (>= 2 distinct books/sources in top-k | "
                f"{mb_count} synthesis queries)"
            )
            print("-" * 116)
            for m in report["modes"]:
                s = m["summary"]
                print(
                    f"  {m['mode_label']:<14} | "
                    f">=2 books: {s['multi_book_diverse_hits']}/{s['multi_book_query_count']} "
                    f"({s['multi_book_diversity_rate']*100:5.1f}%) | "
                    f"avg distinct (synthesis): {s['avg_distinct_books_multi']:.2f} | "
                    f"avg distinct (all in-scope): {s['avg_distinct_books_all']:.2f}"
                )

    fu = report.get("followup_routing")
    if fu:
        print("\n" + "=" * 116)
        print(
            f"FOLLOW-UP & OOS-LEAK ROUTING AUDIT: {fu['passed']}/{fu['total']} "
            f"({fu['pass_rate']*100:.1f}%)"
        )
        for case in fu["cases"]:
            tag = "OK" if case["ok"] else "FAIL"
            print(
                f"  [{tag}] {case['id']}: expected={case['expected_route']} "
                f"actual={case['actual_route']} | {case['query']}"
            )

    # Dense cosine distributions and threshold sweep.
    cal = report.get("dense_calibration")
    if cal:
        print("\n" + "=" * 116)
        print("DENSE COSINE SCORE DISTRIBUTION (intfloat/multilingual-e5-base)")
        print("-" * 116)
        print(f"  In-scope ({cal['in_scope']['count']} queries)     : {cal['in_scope']}")
        print(f"  OOS Unrelated ({cal['oos_unrelated']['count']}q)      : {cal['oos_unrelated']}")
        for q in cal["oos_unrelated_detail"]:
            print(f"      - {q['id']}: dense={q['score']:.4f} | {q['query']}")
        print(f"  OOS Near-Miss Coptic ({cal['oos_coptic']['count']}q): {cal['oos_coptic']}")
        for q in cal["oos_coptic_detail"]:
            print(f"      - {q['id']}: dense={q['score']:.4f} | {q['query']}")

        print("\nDENSE THRESHOLD SWEEP (0.78 -> 0.87):")
        print(
            f"  {'Thresh':>6} | {'In-Scope Pass':>14} | {'OOS Unrel':>10} | "
            f"{'OOS Coptic':>10} | {'All OOS':>12} | {'Bal Acc':>8}"
        )
        for row in cal["sweep"]:
            in_pct = row["in_scope_rate"] * 100
            oos_pct = row["oos_abstain_rate"] * 100
            print(
                f"  {row['threshold']:6.2f} | "
                f"{row['in_scope_pass']:2d}/{row['in_scope_total']:<2d} ({in_pct:5.1f}%) | "
                f"{row['oos_unrelated_abstain']}/{row['oos_unrelated_total']:<8d} | "
                f"{row['oos_coptic_abstain']}/{row['oos_coptic_total']:<8d} | "
                f"{row['oos_abstain_total']:2d}/{row['oos_total']:<2d} ({oos_pct:5.1f}%) | "
                f"{row['balanced_accuracy']*100:7.1f}%"
            )
        if cal["recommended"]:
            rec = cal["recommended"]
            print(
                f"  -> Recommended dense threshold: {rec['threshold']:.2f} "
                f"(in-scope={rec['in_scope_pass']}/{rec['in_scope_total']}, "
                f"OOS abstain={rec['oos_abstain_total']}/{rec['oos_total']}, "
                f"balanced_acc={rec['balanced_accuracy']*100:.1f}%)"
            )

    # Optional Reranker calibration.
    if report.get("reranker_calibration"):
        rcal = report["reranker_calibration"]
        print("\n" + "=" * 116)
        print(f"RERANKER LOGIT DISTRIBUTION ({report['config']['reranker_model']})")
        print("-" * 116)
        print(f"  In-scope ({rcal['in_scope']['count']} queries)     : {rcal['in_scope']}")
        print(f"  OOS Unrelated ({rcal['oos_unrelated']['count']}q)      : {rcal['oos_unrelated']}")
        for q in rcal["oos_unrelated_detail"]:
            print(f"      - {q['id']}: rerank={q['score']:.4f} | {q['query']}")
        print(f"  OOS Near-Miss Coptic ({rcal['oos_coptic']['count']}q): {rcal['oos_coptic']}")
        for q in rcal["oos_coptic_detail"]:
            print(f"      - {q['id']}: rerank={q['score']:.4f} | {q['query']}")
        print("\nRERANKER THRESHOLD SWEEP:")
        for row in rcal["sweep"]:
            print(
                f"  thresh={row['threshold']:+5.1f} | "
                f"in-scope={row['in_scope_pass']}/{row['in_scope_total']} "
                f"({row['in_scope_rate']*100:5.1f}%) | "
                f"OOS={row['oos_abstain_total']}/{row['oos_total']} "
                f"(unrel={row['oos_unrelated_abstain']}/{row['oos_unrelated_total']}, "
                f"coptic={row['oos_coptic_abstain']}/{row['oos_coptic_total']}) | "
                f"bal_acc={row['balanced_accuracy']*100:5.1f}%"
            )

    if report["modes"]:
        print("\n" + "=" * 116)
        print("PER-QUERY MISSES & DIAGNOSTICS")
        print("-" * 116)
    for mode_res in report["modes"]:
        m = mode_res["misses"]
        print(f"[{mode_res['mode_label']}]")
        if m["in_scope_r1_misses"]:
            print(f"  In-scope R@1 misses ({len(m['in_scope_r1_misses'])}):")
            for item in m["in_scope_r1_misses"]:
                tag = "R@5 HIT" if item["hit_at_5"] else "R@5 MISS"
                print(
                    f"    - {item['id']} ({tag}, dense={item['best_dense_score']}, "
                    f"rerank={item['best_reranker_score']}): {item['query']}"
                )
                print(
                    f"        expected={item['expected_doc_ids']} | top3={item['top_doc_ids']}"
                )
        else:
            print("  In-scope R@1 misses: 0 (100% Recall@1!)")

        if m["in_scope_low_confidence"]:
            print(f"  In-scope below threshold ({len(m['in_scope_low_confidence'])}):")
            for item in m["in_scope_low_confidence"]:
                print(
                    f"    - {item['id']} (dense={item['best_dense_score']}, "
                    f"rerank={item['best_reranker_score']}): {item['query']}"
                )

        if m["oos_false_confident"]:
            print(f"  OOS false-confident ({len(m['oos_false_confident'])}):")
            for item in m["oos_false_confident"]:
                print(
                    f"    - {item['id']} [{item['category']}] "
                    f"(dense={item['best_dense_score']}, bm25={item['best_bm25_score']}, "
                    f"rerank={item['best_reranker_score']}): {item['query']}"
                )

    if report.get("generation_eval"):
        gen_runs = report["generation_eval"]
        if isinstance(gen_runs, dict):
            gen_runs = [gen_runs]
        print("\n" + "=" * 102)
        print("END-TO-END GENERATION SPOT CHECK")
        print("-" * 102)
        for g in gen_runs:
            rmode = g.get("rerank_mode")
            errs = g.get("api_error_count", 0)
            print(
                f"  Model: {g['model']} (rerank_mode={rmode}, n={g['total_queries']})"
                f" | status={g['status_matches']}/{g['total_queries']} "
                f"({g['status_accuracy']*100:.1f}%)"
                f" | invalid_citations={g['invalid_citation_count']}"
                f" | api_errors={errs}"
                f" | avg_latency={g['avg_latency_ms']:.1f} ms"
            )
            for row in g["per_query"]:
                ok_tag = "OK" if row["status_ok"] and row["citations_valid"] else "ISSUE"
                err_note = f" | err={row['error'][:90]}" if row.get("error") else ""
                print(
                    f"    - [{ok_tag}] {row['id']} ({row['category']}): "
                    f"expected={row['expected_status']} actual={row['actual_status']} | "
                    f"cites={row['citation_count']} | reranked={row['reranked']} | "
                    f"{row['latency_ms']:.0f} ms{err_note}"
                )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark BM25, Dense E5, Hybrid RRF, Reranker, and Routing on test_set.json.",
    )
    parser.add_argument(
        "--test-set",
        type=Path,
        default=DEFAULT_TEST_SET_PATH,
        help="Path to evaluation test_set.json (default: eval/test_set.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Path to save full JSON metrics (default: eval/results.json).",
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
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Cutoff K for Recall@K and MRR (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--dense-threshold",
        type=float,
        default=DEFAULT_DENSE_CONFIDENCE_THRESHOLD,
        help=f"Dense cosine threshold for report (default: {DEFAULT_DENSE_CONFIDENCE_THRESHOLD}).",
    )
    parser.add_argument(
        "--gray-zone-low",
        type=float,
        default=DEFAULT_RERANK_GRAY_ZONE_LOW,
        help=(
            "Lower dense bound for hybrid+auto gray zone "
            f"(default: {DEFAULT_RERANK_GRAY_ZONE_LOW})."
        ),
    )
    parser.add_argument(
        "--gray-zone-high",
        type=float,
        default=DEFAULT_RERANK_GRAY_ZONE_HIGH,
        help=(
            "Upper dense bound for hybrid+auto gray zone "
            f"(default: {DEFAULT_RERANK_GRAY_ZONE_HIGH})."
        ),
    )
    parser.add_argument(
        "--reranker-threshold",
        type=float,
        default=DEFAULT_RERANKER_CONFIDENCE_THRESHOLD,
        help=(
            "Cross-encoder threshold for report "
            f"(default: {DEFAULT_RERANKER_CONFIDENCE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--with-reranker",
        action="store_true",
        help="Also benchmark Hybrid RRF + CrossEncoder reranker.",
    )
    parser.add_argument(
        "--rerank-mode",
        choices=("off", "auto", "always"),
        default="auto",
        help="Reranking policy used during --eval-generation (default: auto).",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=DEFAULT_RERANKER_MODEL,
        help=f"CrossEncoder model name (default: {DEFAULT_RERANKER_MODEL}).",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated query IDs to evaluate (e.g. msa_02,eg_01,oos_03,pastoral_01).",
    )
    parser.add_argument(
        "--eval-generation",
        action="store_true",
        help="Also run optional end-to-end LLM generation checks (uses .env LLM config).",
    )
    parser.add_argument(
        "--gen-only",
        action="store_true",
        help="Skip multi-mode retrieval tables and run only --eval-generation.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Optional LLM provider override for --eval-generation.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional LLM model override for --eval-generation.",
    )
    parser.add_argument(
        "--compare-models",
        type=str,
        default=None,
        help="Comma-separated model names to compare in --eval-generation.",
    )
    parser.add_argument(
        "--gen-limit",
        type=int,
        default=None,
        help="Optional max number of queries to evaluate in --eval-generation.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    test_set = load_test_set(args.test_set)
    if args.ids:
        selected_ids = [item.strip() for item in args.ids.split(",") if item.strip()]
        test_set = filter_test_set_by_ids(test_set, selected_ids)

    retriever = HybridRetriever(
        corpus_path=args.corpus,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        reranker_model=args.reranker_model,
        rerank_mode=args.rerank_mode if args.gen_only else "off",
        rerank_gray_zone=(args.gray_zone_low, args.gray_zone_high),
        dense_confidence_threshold=args.dense_threshold,
        reranker_confidence_threshold=args.reranker_threshold,
    )

    corpus_doc_ids = {str(c["doc_id"]) for c in retriever.chunks}
    validate_test_set_doc_ids(test_set, corpus_doc_ids)

    # Warm up E5 embedder once so per-query latencies reflect warm serving time.
    t_e5 = time.perf_counter()
    retriever._get_embedder().embed_query("اختبار")
    e5_load_ms = (time.perf_counter() - t_e5) * 1000.0

    need_reranker_warmup = args.with_reranker or (
        (args.eval_generation or args.gen_only) and args.rerank_mode in ("auto", "always")
    )
    reranker_load_ms: float | None = None
    if need_reranker_warmup:
        t_rr = time.perf_counter()
        retriever._get_reranker().score("اختبار", ["نص اختباري"])
        reranker_load_ms = (time.perf_counter() - t_rr) * 1000.0

    mode_results: list[dict[str, Any]] = []
    dense_calibration: dict[str, Any] | None = None
    reranker_calibration: dict[str, Any] | None = None

    if not args.gen_only:
        mode_specs: list[tuple[str, RetrievalMode, RerankMode]] = [
            ("bm25", "bm25", "off"),
            ("dense", "dense", "off"),
            ("hybrid", "hybrid", "off"),
        ]
        if args.with_reranker:
            mode_specs.append(("hybrid+auto", "hybrid", "auto"))
            mode_specs.append(("hybrid+rerank", "hybrid", "always"))

        mode_results = [
            evaluate_mode(
                retriever,
                test_set,
                mode_label=label,
                mode=mode,
                rerank_mode=rmode,
                top_k=args.top_k,
            )
            for label, mode, rmode in mode_specs
        ]

        # Calibrate Dense cosine threshold from the hybrid run's raw dense scores.
        hybrid_res = next(m for m in mode_results if m["mode_label"] == "hybrid")
        in_dense = [
            float(r["best_dense_score"])
            for r in hybrid_res["per_query"]
            if r["category"] in IN_SCOPE_CATEGORIES and r["best_dense_score"] is not None
        ]
        oos_unrel_dense = [
            r
            for r in hybrid_res["per_query"]
            if r["category"] == "out_of_scope_unrelated" and r["best_dense_score"] is not None
        ]
        oos_coptic_dense = [
            r
            for r in hybrid_res["per_query"]
            if r["category"] == "out_of_scope_coptic" and r["best_dense_score"] is not None
        ]
        dense_sweep = sweep_threshold(
            in_dense,
            [float(r["best_dense_score"]) for r in oos_unrel_dense],
            [float(r["best_dense_score"]) for r in oos_coptic_dense],
            DEFAULT_DENSE_SWEEP,
        )
        dense_calibration = {
            "in_scope": _summarize_distribution(in_dense),
            "oos_unrelated": _summarize_distribution(
                [float(r["best_dense_score"]) for r in oos_unrel_dense]
            ),
            "oos_unrelated_detail": [
                {
                    "id": r["id"],
                    "query": r["query"],
                    "score": round(float(r["best_dense_score"]), 4),
                }
                for r in oos_unrel_dense
            ],
            "oos_coptic": _summarize_distribution(
                [float(r["best_dense_score"]) for r in oos_coptic_dense]
            ),
            "oos_coptic_detail": [
                {
                    "id": r["id"],
                    "query": r["query"],
                    "score": round(float(r["best_dense_score"]), 4),
                }
                for r in oos_coptic_dense
            ],
            "sweep": dense_sweep,
            "recommended": recommend_threshold(dense_sweep),
        }

        if args.with_reranker:
            rr_res = next(m for m in mode_results if m["mode_label"] == "hybrid+rerank")
            in_rr = [
                float(r["best_reranker_score"])
                for r in rr_res["per_query"]
                if r["category"] in IN_SCOPE_CATEGORIES and r["best_reranker_score"] is not None
            ]
            oos_unrel_rr = [
                r
                for r in rr_res["per_query"]
                if r["category"] == "out_of_scope_unrelated"
                and r["best_reranker_score"] is not None
            ]
            oos_coptic_rr = [
                r
                for r in rr_res["per_query"]
                if r["category"] == "out_of_scope_coptic"
                and r["best_reranker_score"] is not None
            ]
            rr_sweep = sweep_threshold(
                in_rr,
                [float(r["best_reranker_score"]) for r in oos_unrel_rr],
                [float(r["best_reranker_score"]) for r in oos_coptic_rr],
                DEFAULT_RERANK_SWEEP,
            )
            reranker_calibration = {
                "in_scope": _summarize_distribution(in_rr),
                "oos_unrelated": _summarize_distribution(
                    [float(r["best_reranker_score"]) for r in oos_unrel_rr]
                ),
                "oos_unrelated_detail": [
                    {
                        "id": r["id"],
                        "query": r["query"],
                        "score": round(float(r["best_reranker_score"]), 4),
                    }
                    for r in oos_unrel_rr
                ],
                "oos_coptic": _summarize_distribution(
                    [float(r["best_reranker_score"]) for r in oos_coptic_rr]
                ),
                "oos_coptic_detail": [
                    {
                        "id": r["id"],
                        "query": r["query"],
                        "score": round(float(r["best_reranker_score"]), 4),
                    }
                    for r in oos_coptic_rr
                ],
                "sweep": rr_sweep,
                "recommended": recommend_threshold(rr_sweep),
            }

    generation_eval: list[dict[str, Any]] | None = None
    if args.eval_generation or args.gen_only:
        if args.compare_models:
            models = [m.strip() for m in args.compare_models.split(",") if m.strip()]
        else:
            models = [args.model]
        generation_eval = [
            evaluate_generation(
                retriever,
                test_set,
                provider=args.provider,
                model=model_name,
                rerank_mode=args.rerank_mode,
                top_k=args.top_k,
                limit=args.gen_limit,
            )
            for model_name in models
        ]

    category_counts: dict[str, int] = {}
    for item in test_set:
        cat = str(item["category"])
        category_counts[cat] = category_counts.get(cat, 0) + 1

    report = {
        "query_count": len(test_set),
        "category_counts": category_counts,
        "config": {
            "top_k": args.top_k,
            "dense_threshold": args.dense_threshold,
            "rerank_gray_zone": [args.gray_zone_low, args.gray_zone_high],
            "reranker_threshold": args.reranker_threshold,
            "with_reranker": args.with_reranker,
            "reranker_model": args.reranker_model,
        },
        "timings": {
            "e5_load_ms": round(e5_load_ms, 2),
            "reranker_load_ms": round(reranker_load_ms, 2)
            if reranker_load_ms is not None
            else None,
        },
        "modes": mode_results,
        "followup_routing": evaluate_followup_routing(),
        "dense_calibration": dense_calibration,
        "reranker_calibration": reranker_calibration,
        "generation_eval": generation_eval,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print_eval_report(report)
    print(f"\nSaved full evaluation metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
