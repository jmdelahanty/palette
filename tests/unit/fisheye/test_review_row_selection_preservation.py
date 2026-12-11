"""Callers moved onto ``shared.review_row_selection`` keep their exact picks.

The two ``_legacy_*`` functions below are verbatim copies of the selectors as
they stood on main (4504c563) before they adopted the shared picker. They are
the oracle: for every input, the maintained function must return what the
legacy copy returns.
"""

from __future__ import annotations

import numpy as np
import pytest

from fisheye.diagnostics.audit_arena_geometry_detection_gates import (
    select_review_rows as select_gate_review_rows,
)
from fisheye.utils.render_keypoint_work_package_review import (
    select_review_rows as select_keypoint_review_rows,
)


def _legacy_keypoint_review_rows(
    *,
    detection_success: np.ndarray,
    confidence: np.ndarray,
    provider_codes: np.ndarray,
    low_confidence_per_provider: int,
    spread_per_provider: int,
) -> dict[str, list[int]]:
    success = np.asarray(detection_success, dtype=bool).reshape(-1)
    scores = np.asarray(confidence, dtype=np.float64).reshape(-1)
    providers = np.asarray(provider_codes, dtype=np.int16).reshape(-1)
    if not (success.shape == scores.shape == providers.shape):
        raise ValueError("Review-selection arrays must have identical lengths.")
    if int(low_confidence_per_provider) < 0 or int(spread_per_provider) < 0:
        raise ValueError("Review sample counts must be nonnegative.")

    result: dict[str, list[int]] = {
        "failures": np.flatnonzero(~success).astype(int).tolist()
    }
    used = set(result["failures"])
    for provider_code in sorted(int(value) for value in np.unique(providers)):
        eligible = np.flatnonzero(success & (providers == provider_code))
        finite_rank = np.where(np.isfinite(scores[eligible]), scores[eligible], np.inf)
        order = np.argsort(finite_rank, kind="stable")
        low = eligible[order[: int(low_confidence_per_provider)]].astype(int).tolist()
        result[f"provider_{provider_code}_low_confidence"] = low
        used.update(low)

        remaining = np.asarray(
            [int(row) for row in eligible.tolist() if int(row) not in used],
            dtype=np.int64,
        )
        count = min(int(spread_per_provider), int(remaining.shape[0]))
        if count:
            positions = np.rint(
                np.linspace(0, int(remaining.shape[0]) - 1, count)
            ).astype(np.int64)
            spread = remaining[positions].astype(int).tolist()
        else:
            spread = []
        result[f"provider_{provider_code}_spread"] = spread
        used.update(spread)
    return result


def _legacy_gate_review_rows(
    *,
    categories: np.ndarray,
    frame_indices: np.ndarray,
    max_per_category: int,
) -> np.ndarray:
    labels = np.asarray(categories)
    frames = np.asarray(frame_indices, dtype=np.int64)
    if labels.ndim != 1 or frames.shape != labels.shape:
        raise ValueError("categories and frame_indices must be equal vectors")
    if max_per_category <= 0:
        raise ValueError("max_per_category must be positive")
    selected: list[int] = []
    for label in ("palette_only", "acquisition_only"):
        rows = np.flatnonzero(labels == label)
        if len(rows) == 0:
            continue
        rows = rows[np.lexsort((rows, frames[rows]))]
        if len(rows) <= max_per_category:
            chosen = rows
        else:
            positions = np.rint(np.linspace(0, len(rows) - 1, max_per_category)).astype(
                np.int64
            )
            chosen = rows[positions]
        selected.extend(int(row) for row in chosen)
    return np.asarray(
        sorted(set(selected), key=lambda row: (int(frames[row]), row)),
        dtype=np.int64,
    )


def _keypoint_case(seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 80))
    confidence = rng.random(n)
    # Ties, NaN and inf all occur in stored confidences.
    confidence = np.round(confidence, int(rng.integers(1, 4)))
    confidence[rng.random(n) < 0.15] = np.nan
    confidence[rng.random(n) < 0.05] = np.inf
    return {
        "detection_success": rng.random(n) < 0.8,
        "confidence": confidence,
        "provider_codes": rng.integers(0, int(rng.integers(1, 4)), size=n),
        "low_confidence_per_provider": int(rng.integers(0, 12)),
        "spread_per_provider": int(rng.integers(0, 12)),
    }


@pytest.mark.parametrize("seed", range(300))
def test_keypoint_work_package_rows_match_the_pre_adoption_selector(seed: int) -> None:
    case = _keypoint_case(seed)
    expected = _legacy_keypoint_review_rows(**case)  # type: ignore[arg-type]
    actual = select_keypoint_review_rows(**case)  # type: ignore[arg-type]
    # Same reasons in the same order, the same rows in the same order, and the
    # same plain-int JSON payload the review bundle stores.
    assert list(actual) == list(expected)
    assert actual == expected
    assert all(type(row) is int for rows in actual.values() for row in rows)


def test_keypoint_work_package_rows_golden_example() -> None:
    selected = select_keypoint_review_rows(
        detection_success=np.asarray(
            [False, True, True, True, True, True, True, True, True, False, True, True]
        ),
        confidence=np.asarray(
            [np.nan, 0.9, 0.2, 0.8, 0.1, 0.7, 0.3, 0.6, 0.4, np.nan, np.nan, 0.2]
        ),
        provider_codes=np.asarray([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0]),
        low_confidence_per_provider=2,
        spread_per_provider=2,
    )
    assert selected == {
        "failures": [0, 9],
        "provider_0_low_confidence": [4, 2],
        "provider_0_spread": [1, 11],
        "provider_1_low_confidence": [6, 8],
        "provider_1_spread": [5, 7],
    }


@pytest.mark.parametrize("seed", range(300))
def test_gate_audit_rows_match_the_pre_adoption_selector(seed: int) -> None:
    rng = np.random.default_rng(10_000 + seed)
    n = int(rng.integers(0, 80))
    case = {
        "categories": rng.choice(
            np.asarray(["both_inside", "palette_only", "acquisition_only", "neither"]),
            size=n,
        ),
        # Repeated frames exercise the (frame, row) tie order.
        "frame_indices": rng.integers(0, max(2, n // 2), size=n),
        "max_per_category": int(rng.integers(1, 12)),
    }
    expected = _legacy_gate_review_rows(**case)  # type: ignore[arg-type]
    actual = select_gate_review_rows(**case)  # type: ignore[arg-type]
    assert actual.dtype == expected.dtype
    assert actual.tolist() == expected.tolist()


@pytest.mark.parametrize(
    ("selector", "legacy", "kwargs", "message"),
    [
        (
            select_keypoint_review_rows,
            _legacy_keypoint_review_rows,
            {
                "detection_success": np.asarray([True, False]),
                "confidence": np.asarray([0.5]),
                "provider_codes": np.asarray([0, 0]),
                "low_confidence_per_provider": 1,
                "spread_per_provider": 1,
            },
            "identical lengths",
        ),
        (
            select_keypoint_review_rows,
            _legacy_keypoint_review_rows,
            {
                "detection_success": np.asarray([True]),
                "confidence": np.asarray([0.5]),
                "provider_codes": np.asarray([0]),
                "low_confidence_per_provider": -1,
                "spread_per_provider": 1,
            },
            "nonnegative",
        ),
        (
            select_gate_review_rows,
            _legacy_gate_review_rows,
            {
                "categories": np.asarray(["palette_only"]),
                "frame_indices": np.asarray([0, 1]),
                "max_per_category": 1,
            },
            "equal vectors",
        ),
        (
            select_gate_review_rows,
            _legacy_gate_review_rows,
            {
                "categories": np.asarray(["palette_only"]),
                "frame_indices": np.asarray([0]),
                "max_per_category": 0,
            },
            "positive",
        ),
    ],
)
def test_refusals_are_unchanged(selector, legacy, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        legacy(**kwargs)
    with pytest.raises(ValueError, match=message):
        selector(**kwargs)
