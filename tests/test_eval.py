"""Fast offline unit tests for eval/test_set.json schema and eval/run_eval.py metrics."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from eval.run_eval import (
    DEFAULT_TEST_SET_PATH,
    compute_hit_and_rr,
    evaluate_followup_routing,
    filter_test_set_by_ids,
    load_test_set,
    recommend_threshold,
    sweep_threshold,
    validate_test_set_doc_ids,
)
from src.generator import is_pastoral_query


def test_eval_test_set_structure_and_pastoral_routing_zero_false_positives() -> None:
    test_set = load_test_set(DEFAULT_TEST_SET_PATH)
    assert len(test_set) == 86

    ids = [item["id"] for item in test_set]
    assert len(ids) == len(set(ids))

    counts: dict[str, int] = {}
    cohort_counts: dict[str, int] = {}
    multi_book_count = 0
    for item in test_set:
        cat = item["category"]
        cohort = item["cohort"]
        assert cohort in ("v1.0", "v1.5", "v2.0")
        counts[cat] = counts.get(cat, 0) + 1
        cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1
        if item.get("is_multi_book"):
            multi_book_count += 1
        assert item["query"].strip()
        if cat in ("msa_creed", "egyptian_colloquial"):
            assert item["expected_status"] == "answered"
            assert len(item["expected_doc_ids"]) >= 1
            assert is_pastoral_query(item["query"]) is False
        elif cat in ("out_of_scope_unrelated", "out_of_scope_coptic"):
            assert item["expected_status"] == "abstained"
            assert item["expected_doc_ids"] == []
            assert is_pastoral_query(item["query"]) is False
        elif cat == "pastoral":
            assert item["expected_status"] == "pastoral_referral"
            assert item["expected_doc_ids"] == []
            assert is_pastoral_query(item["query"]) is True

    assert cohort_counts == {"v1.0": 30, "v1.5": 28, "v2.0": 28}
    assert counts == {
        "msa_creed": 34,
        "egyptian_colloquial": 26,
        "out_of_scope_unrelated": 5,
        "out_of_scope_coptic": 9,
        "pastoral": 12,
    }
    assert multi_book_count == 10


def test_followup_and_oos_leak_routing_audit() -> None:
    fu = evaluate_followup_routing()
    assert fu["passed"] == fu["total"]
    assert fu["pass_rate"] == 1.0


def test_compute_hit_and_rr_and_threshold_sweep() -> None:
    assert compute_hit_and_rr(["d2", "d1", "d3"], ["d1", "d9"], k=5) == (False, True, 0.5)
    assert compute_hit_and_rr(["d1", "d2"], ["d1"], k=5) == (True, True, 1.0)
    assert compute_hit_and_rr(["d3", "d4"], ["d1"], k=5) == (False, False, 0.0)

    sweep = sweep_threshold(
        in_scope_scores=[0.84, 0.86, 0.88],
        oos_unrelated_scores=[0.77, 0.78],
        oos_coptic_scores=[0.80, 0.81],
        thresholds=(0.79, 0.82, 0.85),
    )
    best = recommend_threshold(sweep)
    assert best is not None
    assert math.isclose(best["threshold"], 0.82)
    assert best["in_scope_rate"] == 1.0
    assert best["oos_abstain_rate"] == 1.0

    with pytest.raises(ValueError, match="unknown doc_ids"):
        validate_test_set_doc_ids(
            [{"id": "x", "expected_doc_ids": ["nonexistent_doc"]}],
            {"real_doc"},
        )


def test_load_test_set_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_test_set(tmp_path / "missing.json")


def test_filter_test_set_by_ids() -> None:
    test_set = load_test_set(DEFAULT_TEST_SET_PATH)
    subset = filter_test_set_by_ids(test_set, ["eg_01", "msa_02", "oos_03"])
    assert [item["id"] for item in subset] == ["eg_01", "msa_02", "oos_03"]

    with pytest.raises(ValueError, match="Unknown eval query IDs"):
        filter_test_set_by_ids(test_set, ["msa_02", "does_not_exist"])
