"""Plan which subject-mask rows to send to labelers.

The default policy is the mix used for the 2026-10-14 labeling demo, plus whole
swim bouts: every frame of a few bouts, so labelers see the tail through a
complete movement. Whole-bout rows are added on top of ``count``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from fisheye.shared.review_row_selection import (
    SPREAD_RULE_ID,
    ReviewRowPicker,
    order_by_score,
    spread_evenly,
)

from .mask_source import MaskSelectionSource, array_digest
from .record import seal_selection_record
from .swim_bout_rows import full_bout_rows, load_swim_bout_table, sampled_bout_rows

REASON_FULL_BOUT = "full_swim_bout"
REASON_BOUT = "swim_bout"
REASON_LOW_CONFIDENCE = "low_foreground_confidence"
REASON_AREA_OUTLIER = "mask_area_outlier"
REASON_COVERAGE = "temporal_coverage"

_READ_BATCH = 8


@dataclass(frozen=True)
class MaskSelectionPolicy:
    """Rules and quotas for one mask selection. Shares are exact fractions."""

    policy_id: str = "mask_mixed_with_full_bouts_v1"
    component: str = "subject_body"
    count: int = 100
    swim_bout_share: str = "1/2"
    low_confidence_share: str = "1/4"
    area_outlier_share: str = "1/5"
    full_bouts: int = 2
    full_bout_min_frames: int = 5
    full_bout_max_frames: int = 48
    pool_size: int = 512
    use_swim_bouts: bool = True

    def __post_init__(self) -> None:
        for name in ("count", "pool_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("full_bouts", "full_bout_min_frames", "full_bout_max_frames"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if self.full_bout_min_frames > self.full_bout_max_frames:
            raise ValueError("full_bout_min_frames exceeds full_bout_max_frames.")
        shares = [
            Fraction(getattr(self, name))
            for name in (
                "swim_bout_share",
                "low_confidence_share",
                "area_outlier_share",
            )
        ]
        if any(share < 0 for share in shares) or sum(shares) > 1:
            raise ValueError("Shares must be nonnegative and sum to at most 1.")

    def quotas(self) -> dict[str, int]:
        """Rows per ranked rule; time coverage fills whatever is left of ``count``."""

        area_share = Fraction(self.area_outlier_share)
        return {
            REASON_BOUT: int(self.count * Fraction(self.swim_bout_share)),
            REASON_LOW_CONFIDENCE: int(
                self.count * Fraction(self.low_confidence_share)
            ),
            # At least one outlier whenever the rule is on.
            REASON_AREA_OUTLIER: (
                max(1, int(self.count * area_share)) if area_share > 0 else 0
            ),
        }


def _row_signals(
    source: MaskSelectionSource, rows: np.ndarray, component: str
) -> tuple[dict[int, dict[str, Any]], str]:
    """Area and foreground confidence for ``rows``, and where the area came from."""

    channel = source.component_index(component)
    stored_area = source.stored_area_px(rows, component)
    need_pixels = stored_area is None or "mask_probs_roi" in source.raw
    signals: dict[int, dict[str, Any]] = {
        int(row): {"area_px": None, "foreground_mean_probability": None}
        for row in rows.tolist()
    }
    if stored_area is not None:
        for row, area in zip(rows.tolist(), stored_area.tolist()):
            signals[int(row)]["area_px"] = int(area) if np.isfinite(area) else 0
    if need_pixels:
        for start in range(0, len(rows), _READ_BATCH):
            batch = rows[start : start + _READ_BATCH]
            masks, probabilities = source.read_masks(batch)
            for position, row in enumerate(batch.tolist()):
                foreground = masks[position, channel] != 0
                if stored_area is None:
                    signals[int(row)]["area_px"] = int(foreground.sum())
                if probabilities is not None and foreground.any():
                    signals[int(row)]["foreground_mean_probability"] = float(
                        np.mean(probabilities[position, channel][foreground])
                    )
    return signals, ("stored_metrics" if stored_area is not None else "mask_pixels")


def plan_mask_selection(
    source: MaskSelectionSource, policy: MaskSelectionPolicy | None = None
) -> dict[str, Any]:
    """Return a sealed selection record for ``source`` under ``policy``."""

    policy = policy or MaskSelectionPolicy()
    n = source.row_count
    if policy.count > n:
        raise ValueError(
            f"The source has {n} rows; cannot select {policy.count} of them."
        )
    source.component_index(policy.component)
    frames = source.frames
    all_rows = np.arange(n, dtype=np.int64)

    table = load_swim_bout_table(source.root, frames) if policy.use_swim_bouts else None
    whole_bouts = (
        full_bout_rows(
            table,
            frames,
            bout_count=policy.full_bouts,
            min_frames=policy.full_bout_min_frames,
            max_frames=policy.full_bout_max_frames,
        )
        if table is not None
        else []
    )
    sampled = (
        sampled_bout_rows(table, frames, max(policy.count * 3, policy.pool_size // 2))
        if table is not None
        else {}
    )
    bout_info: dict[int, dict[str, Any]] = dict(sampled)
    whole_bout_row_list: list[int] = []
    for bout in whole_bouts:
        for row in bout["rows"].tolist():
            whole_bout_row_list.append(int(row))
            bout_info[int(row)] = {
                "bout_id": bout["bout_id"],
                "phase": "whole_bout",
                "start_frame": bout["start_frame"],
                "end_frame": bout["end_frame"],
            }

    # Ranked rules look at a bounded pool spread over the recording, so the
    # lowest-scoring rows are not all neighbouring frames of one bad stretch.
    pool = np.union1d(
        spread_evenly(all_rows, max(policy.count, policy.pool_size)),
        np.asarray(sorted(sampled), dtype=np.int64),
    ).astype(np.int64)
    measured = np.union1d(pool, np.asarray(whole_bout_row_list, dtype=np.int64))
    signals, area_source = _row_signals(
        source, measured.astype(np.int64), policy.component
    )
    positive = [
        signals[int(r)]["area_px"] for r in pool if signals[int(r)]["area_px"] > 0
    ]
    reference = float(np.median(positive)) if positive else 0.0
    for signal in signals.values():
        signal["area_log_deviation"] = float(
            abs(np.log((signal["area_px"] + 1) / (reference + 1)))
        )

    quotas = policy.quotas()
    picker = ReviewRowPicker()
    picker.take_first(REASON_FULL_BOUT, whole_bout_row_list)
    whole_bout_rows_picked = len(picker)
    picker.take_spread(REASON_BOUT, sorted(sampled), quotas[REASON_BOUT])
    with_confidence = np.asarray(
        [r for r in pool if signals[int(r)]["foreground_mean_probability"] is not None],
        dtype=np.int64,
    )
    picker.take_first(
        REASON_LOW_CONFIDENCE,
        order_by_score(
            with_confidence,
            [signals[int(r)]["foreground_mean_probability"] for r in with_confidence],
        ),
        quotas[REASON_LOW_CONFIDENCE],
    )
    picker.take_first(
        REASON_AREA_OUTLIER,
        order_by_score(
            pool,
            [signals[int(r)]["area_log_deviation"] for r in pool],
            descending=True,
        ),
        quotas[REASON_AREA_OUTLIER],
    )
    still_needed = policy.count - (len(picker) - whole_bout_rows_picked)
    already_picked = picker.result().reason_by_row
    left_in_pool = sum(1 for r in pool.tolist() if r not in already_picked)
    picker.take_spread(
        REASON_COVERAGE,
        pool if left_in_pool >= still_needed else all_rows,
        max(0, still_needed),
    )

    selection = picker.result()
    reason_by_row = selection.reason_by_row
    rows = [
        {
            "source_row": int(row),
            "source_crop_row": int(source.crop_rows[row]),
            "source_frame": int(frames[row]),
            "reason": reason_by_row[int(row)],
            "signals": signals.get(int(row)),
            "swim_bout": bout_info.get(int(row)),
        }
        for row in selection.rows.tolist()
    ]
    return seal_selection_record(
        {
            "label_kind": "subject_mask",
            "component": policy.component,
            "source": source.identity,
            "policy": {
                **asdict(policy),
                "quotas": quotas,
                "spread_rule": SPREAD_RULE_ID,
            },
            "signals": {
                "candidate_pool_count": int(len(pool)),
                "candidate_pool_rows_digest": array_digest(pool),
                "area_source": area_source,
                "area_reference": "median_positive_area_in_candidate_pool",
                "area_reference_px": reference,
                "confidence_definition": (
                    "mean_probability_on_predicted_foreground; "
                    "a row with an empty mask or no stored probabilities has none"
                ),
                "swim_bouts": table.provenance if table is not None else None,
                "whole_bouts": [
                    {key: value for key, value in bout.items() if key != "rows"}
                    | {"row_count": int(len(bout["rows"]))}
                    for bout in whole_bouts
                ],
            },
            "counts": {
                reason: len(picked)
                for reason, picked in selection.rows_by_reason.items()
            },
            "rows": rows,
        }
    )
