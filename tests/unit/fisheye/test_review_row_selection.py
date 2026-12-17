from __future__ import annotations

import json

import numpy as np
import pytest

from fisheye.shared.review_row_selection import (
    SPREAD_RULE_ID,
    ReviewRowPicker,
    order_by_score,
    spread_evenly,
)


def test_spread_keeps_both_ends_and_follows_the_given_order() -> None:
    rows = np.asarray([50, 10, 40, 20, 30, 60, 70])
    assert spread_evenly(rows, 3).tolist() == [50, 20, 70]
    assert spread_evenly(rows, 1).tolist() == [50]
    assert spread_evenly(rows, 0).tolist() == []
    # Asking for more than exist returns every row once, in order.
    assert spread_evenly(rows, 99).tolist() == rows.tolist()
    assert spread_evenly([], 5).tolist() == []


@pytest.mark.parametrize("n", [1, 2, 3, 7, 10, 64, 101, 1000])
def test_spread_never_repeats_a_row(n: int) -> None:
    rows = np.arange(n) * 3
    for count in range(0, n + 2):
        picked = spread_evenly(rows, count)
        assert len(picked) == min(count, n)
        assert len(set(picked.tolist())) == len(picked)
        assert picked.tolist() == sorted(picked.tolist())
        if len(picked) >= 2:
            assert picked[0] == rows[0] and picked[-1] == rows[-1]


def test_spread_rule_is_pinned() -> None:
    # A change to these rows is a change of rule and needs a new SPREAD_RULE_ID.
    assert SPREAD_RULE_ID == "nearest_rank_linspace_v1"
    assert spread_evenly(np.arange(10), 4).tolist() == [0, 3, 6, 9]
    assert spread_evenly(np.arange(11), 4).tolist() == [0, 3, 7, 10]
    assert spread_evenly(np.arange(100), 7).tolist() == [0, 16, 33, 50, 66, 82, 99]


def test_order_by_score_puts_unusable_scores_last_and_keeps_ties_in_order() -> None:
    rows = np.asarray([7, 3, 9, 1, 5, 8])
    scores = np.asarray([0.4, np.nan, 0.1, 0.4, np.inf, -np.inf])
    assert order_by_score(rows, scores).tolist() == [9, 7, 1, 3, 5, 8]
    assert order_by_score(rows, scores, descending=True).tolist() == [7, 1, 9, 3, 5, 8]
    with pytest.raises(ValueError, match="identical lengths"):
        order_by_score(rows, scores[:2])


def test_picker_fills_each_quota_from_rows_not_yet_picked() -> None:
    picker = ReviewRowPicker()
    assert picker.take_first("failures", [4, 2]) == [4, 2]
    # Row 4 is taken, so the quota of two reaches further down the ranking.
    assert picker.take_first("low_confidence", [4, 9, 2, 6, 1], 2) == [9, 6]
    # Rows 2, 4, 6 and 9 are gone; the spread runs over the eight left.
    assert picker.take_spread("coverage", np.arange(12), 3) == [0, 7, 11]
    assert picker.take_first("nothing_left", [4, 9], 5) == []
    assert len(picker) == 7

    selection = picker.result()
    assert selection.as_lists() == {
        "failures": [4, 2],
        "low_confidence": [9, 6],
        "coverage": [0, 7, 11],
        "nothing_left": [],
    }
    assert selection.rows.tolist() == [0, 2, 4, 6, 7, 9, 11]
    assert selection.rows.dtype == np.int64
    assert len(selection) == 7
    assert selection.reason_by_row[9] == "low_confidence"
    assert selection.reason_by_row[7] == "coverage"
    # Plain ints, so a selection record serializes without a custom encoder.
    assert json.loads(json.dumps(selection.as_lists())) == selection.as_lists()


def test_picker_ignores_repeats_inside_one_rule() -> None:
    picker = ReviewRowPicker()
    assert picker.take_first("ranked", [3, 3, 1, 3, 2], 3) == [3, 1, 2]
    other = ReviewRowPicker()
    assert other.take_spread("coverage", [0, 0, 1, 1, 2, 2], 3) == [0, 1, 2]


def test_result_is_a_snapshot() -> None:
    picker = ReviewRowPicker()
    picker.take_first("first", [1])
    before = picker.result()
    picker.take_first("second", [2])
    assert before.as_lists() == {"first": [1]}
    assert picker.result().as_lists() == {"first": [1], "second": [2]}


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda p: p.take_first("", [1]), "nonempty reason"),
        (lambda p: p.take_first("a", [1.5]), "integers"),
        (lambda p: p.take_first("a", [[1, 2], [3, 4]]), "one-dimensional"),
        (lambda p: p.take_first("a", [1], -1), "nonnegative"),
        (lambda p: p.take_first("a", [1], 1.0), "integer"),
        (lambda p: p.take_spread("a", [1], True), "integer"),
        (lambda p: (p.take_first("a", [1]), p.take_first("a", [2])), "already used"),
    ],
)
def test_picker_refuses_malformed_rules(call, message) -> None:
    with pytest.raises(ValueError, match=message):
        call(ReviewRowPicker())


def test_a_refused_rule_picks_nothing() -> None:
    picker = ReviewRowPicker()
    picker.take_first("kept", [1])
    with pytest.raises(ValueError):
        picker.take_first("kept", [2])
    with pytest.raises(ValueError):
        picker.take_first("bad_quota", [3], -1)
    assert picker.result().as_lists() == {"kept": [1]}
    assert picker.take_first("after", [2, 3]) == [2, 3]
