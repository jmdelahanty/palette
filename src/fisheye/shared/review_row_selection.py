"""Pick which rows a person should look at, and keep the reason for each pick.

This is the one owner of the mechanics behind "send these rows to a reviewer or
labeler": take everything in a group, take the first few of a ranked list, take
rows spread evenly over a sequence, never pick a row twice, and remember which
rule picked it. The module has no Zarr, registry or labeling-store access: the
caller reads its own signals (confidence, mask area, swim bouts, failure flags)
and passes plain row numbers and scores.

Selection is triage, never acceptance. A picked row is a row worth looking at;
nothing here says a label is right or wrong.

Design: ``docs/design/2026-12-09-labeling-prioritization/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

# Name of the even-spacing rule, for selection records that must say how their
# rows were spaced. Changing the arithmetic in ``spread_evenly`` needs a new
# name, because the same inputs would then give different rows.
SPREAD_RULE_ID = "nearest_rank_linspace_v1"


def _row_vector(rows: object) -> np.ndarray:
    values = np.asarray(rows)
    if values.size == 0:
        return np.empty(0, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("Rows must be a one-dimensional sequence of row numbers.")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Rows must be integers.")
    return values.astype(np.int64, copy=False)


def _nonnegative_count(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    if int(value) < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return int(value)


def spread_evenly(rows: object, count: int) -> np.ndarray:
    """Return ``count`` of ``rows``, evenly spaced along the order given.

    The first and last rows are always included when ``count`` is at least two.
    With ``count`` at or above the number of rows, every row comes back. Pass
    the rows in the order the spacing should follow (usually time order).
    """

    values = _row_vector(rows)
    wanted = min(_nonnegative_count(count, "count"), int(values.shape[0]))
    if wanted == 0:
        return values[:0]
    positions = np.rint(np.linspace(0, int(values.shape[0]) - 1, wanted)).astype(
        np.int64
    )
    return values[positions]


def order_by_score(
    rows: object, scores: object, *, descending: bool = False
) -> np.ndarray:
    """Return ``rows`` ordered by score, lowest first unless ``descending``.

    ``scores[i]`` belongs to ``rows[i]``. Rows whose score is NaN or infinite
    go last in either direction, and tied rows keep the order they came in.
    """

    values = _row_vector(rows)
    keys = np.asarray(scores, dtype=np.float64).reshape(-1)
    if keys.shape != values.shape:
        raise ValueError("Rows and scores must have identical lengths.")
    finite = np.isfinite(keys)
    rank = np.where(finite, -keys if descending else keys, np.inf)
    return values[np.argsort(rank, kind="stable")]


@dataclass(frozen=True)
class ReviewRowSelection:
    """Rows picked for review, grouped by the reason each was picked.

    Reasons are in the order the rules ran, and a rule that picked nothing is
    still listed with no rows. Each row appears under exactly one reason: the
    first rule that picked it.
    """

    rows_by_reason: Mapping[str, tuple[int, ...]]

    @property
    def rows(self) -> np.ndarray:
        """Every picked row, in ascending order."""

        picked = [row for rows in self.rows_by_reason.values() for row in rows]
        return np.asarray(sorted(picked), dtype=np.int64)

    @property
    def reason_by_row(self) -> dict[int, str]:
        return {
            row: reason for reason, rows in self.rows_by_reason.items() for row in rows
        }

    def __len__(self) -> int:
        return sum(len(rows) for rows in self.rows_by_reason.values())

    def as_lists(self) -> dict[str, list[int]]:
        """Plain ``{reason: [row, ...]}`` in pick order, ready for JSON."""

        return {reason: list(rows) for reason, rows in self.rows_by_reason.items()}


class ReviewRowPicker:
    """Apply selection rules in order; earlier rules keep the rows they picked.

    Each ``take_*`` call is one rule with its own reason. A row already picked
    by an earlier rule is skipped, so quotas are filled from rows that are
    still available.
    """

    def __init__(self) -> None:
        self._rows_by_reason: dict[str, tuple[int, ...]] = {}
        self._picked: set[int] = set()

    def __len__(self) -> int:
        return len(self._picked)

    def _available(self, rows: object) -> np.ndarray:
        values = _row_vector(rows)
        seen = set(self._picked)
        keep = np.zeros(values.shape[0], dtype=bool)
        for position, row in enumerate(values.tolist()):
            if row not in seen:
                seen.add(row)
                keep[position] = True
        return values[keep]

    def _record(self, reason: str, rows: np.ndarray) -> list[int]:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A selection rule needs a nonempty reason.")
        if reason in self._rows_by_reason:
            raise ValueError(f"Selection reason {reason!r} was already used.")
        picked = [int(row) for row in rows.tolist()]
        self._rows_by_reason[reason] = tuple(picked)
        self._picked.update(picked)
        return picked

    def take_first(
        self, reason: str, rows: object, quota: int | None = None
    ) -> list[int]:
        """Pick the first ``quota`` still-available rows, in the order given.

        ``quota=None`` picks every available row. Rank the rows first (see
        ``order_by_score``) to pick the lowest or highest scoring ones.
        """

        available = self._available(rows)
        if quota is not None:
            available = available[: _nonnegative_count(quota, "quota")]
        return self._record(reason, available)

    def take_spread(self, reason: str, rows: object, count: int) -> list[int]:
        """Pick ``count`` still-available rows, evenly spaced in the order given."""

        return self._record(reason, spread_evenly(self._available(rows), count))

    def result(self) -> ReviewRowSelection:
        return ReviewRowSelection(rows_by_reason=dict(self._rows_by_reason))
