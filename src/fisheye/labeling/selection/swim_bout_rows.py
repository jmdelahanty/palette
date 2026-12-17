"""Map a recording's swim bouts onto the rows of a label source. Read-only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fisheye.shared.review_row_selection import spread_evenly
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

from .mask_source import array_digest

BOUT_PHASES = ("start_frame", "peak_frame", "end_frame")


@dataclass(frozen=True)
class SwimBoutTable:
    """Bouts ordered by start frame, and where they were read from."""

    bouts: np.ndarray
    provenance: dict[str, Any]


def load_swim_bout_table(root: Any, frames: np.ndarray) -> SwimBoutTable | None:
    """Return the root's selected swim bouts, or None when it has no bout runs.

    Bout frames are acquisition frames, so they can only be matched to rows
    whose ``frames`` are acquisition frames in strictly increasing order (one
    row per frame). Anything else is refused rather than matched loosely.
    """

    if "analysis/swim_bout_runs" not in root:
        return None
    from fisheye.analysis.swim_bout_frame_axis import resolve_swim_bout_frame_axis
    from fisheye.analysis.swim_bout_io import (
        load_swim_bout_events,
        resolve_swim_bout_candidate,
    )

    candidate = resolve_swim_bout_candidate(root)
    signal = next(
        (s for s in candidate.signals if s.signal_id == candidate.default_signal_id),
        candidate.signals[0],
    )
    events = load_swim_bout_events(root, candidate=candidate, signal=signal)
    if resolve_swim_bout_frame_axis(root, root[events.run_path]) is None:
        raise ValueError("Swim-bout acquisition frame authority is unavailable.")
    contract = events.run_attrs.get("frame_axis_contract", {})
    if contract.get("identity_array_role") != "source_acquisition_frame_index":
        raise ValueError("Swim bouts lack an acquisition-frame axis contract.")
    if np.any(np.diff(np.asarray(frames, dtype=np.int64)) <= 0):
        raise ValueError(
            "Swim-bout selection needs one row per acquisition frame, in order."
        )
    bouts = np.asarray(events.bouts)
    bouts = bouts[np.argsort(bouts["start_frame"], kind="stable")]
    return SwimBoutTable(
        bouts=bouts,
        provenance={
            "run": candidate.run_name,
            "candidate_id": int(candidate.candidate_id),
            "signal_id": int(signal.signal_id),
            "frame_axis_contract": dict(contract),
            "available_bouts": int(len(bouts)),
            "run_attrs_digest": canonical_json_sha256(dict(events.run_attrs)),
            "bout_table_digest": array_digest(events.bouts),
        },
    )


def _row_of_frame(frames: np.ndarray, frame: int) -> int | None:
    row = int(np.searchsorted(frames, frame))
    if row == len(frames) or int(frames[row]) != int(frame):
        return None
    return row


def sampled_bout_rows(
    table: SwimBoutTable, frames: np.ndarray, limit: int
) -> dict[int, dict[str, Any]]:
    """One row from each of up to ``limit`` bouts spread over the recording.

    The row is the bout's onset, peak or end, rotated from bout to bout, so the
    sample covers different moments of a swim instead of neighbouring frames of
    the same bout. Bouts whose chosen frame has no row are skipped.
    """

    selected: dict[int, dict[str, Any]] = {}
    for bout_index in spread_evenly(np.arange(len(table.bouts)), int(limit)).tolist():
        bout = table.bouts[bout_index]
        phase = BOUT_PHASES[bout_index % len(BOUT_PHASES)]
        row = _row_of_frame(frames, int(bout[phase]))
        if row is None:
            continue
        selected[row] = {
            "bout_id": int(bout["bout_id"]),
            "phase": phase.removesuffix("_frame"),
            "start_frame": int(bout["start_frame"]),
            "end_frame": int(bout["end_frame"]),
        }
    return selected


def full_bout_rows(
    table: SwimBoutTable,
    frames: np.ndarray,
    *,
    bout_count: int,
    min_frames: int,
    max_frames: int,
) -> list[dict[str, Any]]:
    """Every row of ``bout_count`` whole bouts, spaced through the recording.

    A bout qualifies when it is ``min_frames`` to ``max_frames`` long, every
    frame from its start to its end has a row, and the bout table does not mark
    it ``gap_censored`` (a tracking gap inside the bout).
    """

    names = table.bouts.dtype.names or ()
    eligible: list[tuple[int, int, int]] = []
    for bout_index, bout in enumerate(table.bouts):
        start, end = int(bout["start_frame"]), int(bout["end_frame"])
        length = end - start + 1
        if length < int(min_frames) or length > int(max_frames):
            continue
        if "gap_censored" in names and bool(bout["gap_censored"]):
            continue
        first = _row_of_frame(frames, start)
        if first is None or first + length > len(frames):
            continue
        if int(frames[first + length - 1]) != end:
            continue
        eligible.append((bout_index, first, length))
    wanted = int(bout_count)
    positions = np.arange(len(eligible))
    if len(eligible) >= wanted + 2:
        # Interior points: two whole bouts should not be the recording's very
        # first and very last swim.
        chosen = spread_evenly(positions, wanted + 2)[1:-1].tolist()
    else:
        chosen = spread_evenly(positions, wanted).tolist()
    result = []
    for position in chosen:
        bout_index, first, length = eligible[position]
        bout = table.bouts[bout_index]
        result.append(
            {
                "bout_id": int(bout["bout_id"]),
                "start_frame": int(bout["start_frame"]),
                "peak_frame": int(bout["peak_frame"]),
                "end_frame": int(bout["end_frame"]),
                "rows": np.arange(first, first + length, dtype=np.int64),
            }
        )
    return result
