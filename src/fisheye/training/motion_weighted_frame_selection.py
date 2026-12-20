"""Choose sampled training frames that favour a moving fish.

A fixed step takes frames evenly through a recording, and a larva is still for
most of it. This selector reads the realtime detection the acquisition crop
recorder logged for every frame and picks a stated number of frames where the
detection centre is moving and a stated number where it is not, both spread
through the recording.

The realtime detection sometimes leaves the fish: its centre jumps hundreds of
pixels in one frame to something else in the dish and later jumps back. None
of those frames may be chosen, including the frames spent on the other object.
So the recording is first cut into segments at every jump, every frame without
a usable detection, and every gap in the frame numbering. A frame can be
chosen only from a segment that is long and whose detections are confident,
and only if it is far enough from both ends of its segment that the frames
around it (the video context a pose model reads) lie in the same segment.

The result is the ``selection`` block of a version 2
``palette.sampled_training_frame_list`` document.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
import hashlib
from typing import Any

import numpy as np

MOTION_WEIGHTED_SELECTION_METHOD_ID = "palette.motion_weighted_crop_detection_frames"
MOTION_WEIGHTED_SELECTION_METHOD_VERSION = 1

MOTION_CLASS_MOVING = "moving"
MOTION_CLASS_STILL = "still"


@dataclass(frozen=True)
class MotionWeightedSelectionParameters:
    """Everything that decides which frames are chosen.

    Distances are in full-frame pixels of the realtime detection centre.
    """

    # Frames wanted in each class.
    moving_count: int = 140
    still_count: int = 60
    # Motion score of frame f: distance between the centres at f - h and f + h.
    motion_half_window_frames: int = 5
    # A frame is moving when its score is above this, still otherwise.
    moving_threshold_px: float = 12.0
    # A single-frame centre step above this is a jump and ends a segment.
    max_step_px: float = 100.0
    # A segment is used only if it has at least this many frames ...
    min_segment_frames: int = 2000
    # ... and its median detection confidence is at least this.
    min_segment_median_confidence: float = 0.6
    # A chosen frame keeps this many frames of the same segment on each side.
    context_half_window_frames: int = 16
    # Chosen frames are at least this many source frames apart.
    min_gap_frames: int = 33
    # Changes which eligible frames are picked, not which are eligible.
    seed: int = 0

    def validated(self) -> "MotionWeightedSelectionParameters":
        whole = {
            "moving_count": self.moving_count,
            "still_count": self.still_count,
            "motion_half_window_frames": self.motion_half_window_frames,
            "min_segment_frames": self.min_segment_frames,
            "context_half_window_frames": self.context_half_window_frames,
            "min_gap_frames": self.min_gap_frames,
            "seed": self.seed,
        }
        for name, value in whole.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be a whole number; found {value!r}.")
        if self.moving_count < 0 or self.still_count < 0:
            raise ValueError("moving_count and still_count must not be negative.")
        if self.moving_count + self.still_count == 0:
            raise ValueError("Ask for at least one frame.")
        if self.motion_half_window_frames < 1:
            raise ValueError("motion_half_window_frames must be at least 1.")
        if self.context_half_window_frames < self.motion_half_window_frames:
            raise ValueError(
                "context_half_window_frames must be at least "
                "motion_half_window_frames, so the motion score is measured "
                "inside the frames kept around a chosen frame."
            )
        if self.min_segment_frames < 2 * self.context_half_window_frames + 1:
            raise ValueError(
                "min_segment_frames must be at least "
                "2 * context_half_window_frames + 1."
            )
        if self.min_gap_frames < 1:
            raise ValueError("min_gap_frames must be at least 1.")
        for name in ("moving_threshold_px", "max_step_px"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive number.")
        if float(self.moving_threshold_px) >= float(self.max_step_px) * 2 * int(
            self.motion_half_window_frames
        ):
            raise ValueError(
                "moving_threshold_px can never be exceeded without a jump at "
                "these settings."
            )
        confidence = float(self.min_segment_median_confidence)
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("min_segment_median_confidence must be within 0 to 1.")
        return self


@dataclass(frozen=True)
class MotionWeightedSelection:
    """The chosen frames, in increasing order, and how the choice went."""

    source_frame_indices: tuple[int, ...]
    motion_classes: tuple[str, ...]
    motion_scores_px: tuple[float, ...]
    parameters: MotionWeightedSelectionParameters
    counts: dict[str, int]


def _priority(seed: int, frame: int) -> int:
    """A fixed pseudo-random rank for one frame; lowest is picked first."""

    digest = hashlib.blake2b(
        f"{int(seed)}:{int(frame)}".encode("ascii"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big")


def _segments(linked: np.ndarray, usable: np.ndarray) -> list[tuple[int, int]]:
    """Half-open row ranges of usable rows joined by unbroken links.

    ``linked[i]`` says row ``i`` and row ``i + 1`` belong together.
    """

    row_count = int(usable.shape[0])
    if row_count == 0:
        return []
    starts = np.ones(row_count, dtype=bool)
    starts[1:] = ~linked
    boundaries = np.flatnonzero(starts).tolist() + [row_count]
    return [
        (int(first), int(stop))
        for first, stop in zip(boundaries[:-1], boundaries[1:])
        if bool(usable[first])
    ]


def _far_enough(chosen: list[int], frame: int, min_gap: int) -> bool:
    position = bisect_left(chosen, frame)
    if position < len(chosen) and chosen[position] - frame < min_gap:
        return False
    if position > 0 and frame - chosen[position - 1] < min_gap:
        return False
    return True


def _pick_class(
    *,
    candidate_rows: np.ndarray,
    frame_indices: np.ndarray,
    row_count: int,
    wanted: int,
    seed: int,
    min_gap: int,
    chosen_frames: list[int],
) -> list[int]:
    """Pick up to ``wanted`` rows, one per equal stretch of the recording first.

    Stretches with no candidate are made up from the rest of the recording in
    priority order. ``chosen_frames`` (sorted) is updated in place.
    """

    if wanted <= 0 or candidate_rows.size == 0:
        return []
    priorities = np.fromiter(
        (_priority(seed, int(frame_indices[row])) for row in candidate_rows),
        dtype=np.uint64,
        count=int(candidate_rows.size),
    )
    picked: list[int] = []
    picked_set: set[int] = set()

    def take(row: int) -> bool:
        frame = int(frame_indices[row])
        if row in picked_set or not _far_enough(chosen_frames, frame, min_gap):
            return False
        chosen_frames.insert(bisect_left(chosen_frames, frame), frame)
        picked.append(row)
        picked_set.add(row)
        return True

    edges = np.linspace(0, row_count, wanted + 1)
    lows = np.searchsorted(candidate_rows, np.ceil(edges[:-1]), side="left")
    highs = np.searchsorted(candidate_rows, np.ceil(edges[1:]), side="left")
    for low, high in zip(lows.tolist(), highs.tolist()):
        if high <= low:
            continue
        for offset in np.argsort(priorities[low:high], kind="stable").tolist():
            if take(int(candidate_rows[low + offset])):
                break
    if len(picked) < wanted:
        for position in np.argsort(priorities, kind="stable").tolist():
            if take(int(candidate_rows[position])) and len(picked) >= wanted:
                break
    return picked


def select_motion_weighted_frames(
    *,
    frame_indices: np.ndarray,
    has_usable_detection: np.ndarray,
    centre_xy: np.ndarray,
    detection_confidence: np.ndarray,
    parameters: MotionWeightedSelectionParameters | None = None,
) -> MotionWeightedSelection:
    """Choose frames from one camera's per-frame realtime detections.

    Each argument has one entry per crop-metadata row, in recording order.
    ``frame_indices`` is the zero-based source frame of the row.
    """

    params = (parameters or MotionWeightedSelectionParameters()).validated()
    frames = np.asarray(frame_indices, dtype=np.int64)
    row_count = int(frames.shape[0])
    usable = np.asarray(has_usable_detection, dtype=bool)
    centre = np.asarray(centre_xy, dtype=np.float64)
    confidence = np.asarray(detection_confidence, dtype=np.float64)
    if (
        usable.shape != (row_count,)
        or centre.shape != (row_count, 2)
        or confidence.shape != (row_count,)
    ):
        raise ValueError("Every per-frame input must have one entry per row.")
    if row_count == 0:
        raise ValueError("There are no crop-metadata rows to choose from.")
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Crop-metadata frame numbers must be strictly increasing.")
    usable = usable & np.isfinite(centre).all(axis=1)
    if np.any(usable & ~np.isfinite(confidence)):
        raise ValueError(
            "Some detections have no recorded confidence, so segments cannot "
            "be checked against min_segment_median_confidence."
        )

    step = np.hypot(*(centre[1:] - centre[:-1]).T)
    both_usable = usable[1:] & usable[:-1]
    consecutive = np.diff(frames) == 1
    with np.errstate(invalid="ignore"):
        jump = both_usable & consecutive & (step > float(params.max_step_px))
    linked = both_usable & consecutive & ~jump

    margin = int(params.context_half_window_frames)
    half = int(params.motion_half_window_frames)
    segments = _segments(linked, usable)
    candidate = np.zeros(row_count, dtype=bool)
    accepted_segments = 0
    rows_in_accepted = 0
    for first, stop in segments:
        if stop - first < int(params.min_segment_frames):
            continue
        if float(np.median(confidence[first:stop])) < float(
            params.min_segment_median_confidence
        ):
            continue
        accepted_segments += 1
        rows_in_accepted += stop - first
        candidate[first + margin : stop - margin] = True

    score = np.full(row_count, np.nan, dtype=np.float64)
    rows = np.flatnonzero(candidate)
    score[rows] = np.hypot(*(centre[rows + half] - centre[rows - half]).T)
    moving_rows = rows[score[rows] > float(params.moving_threshold_px)]
    still_rows = rows[score[rows] <= float(params.moving_threshold_px)]

    chosen_frames: list[int] = []
    picked_moving = _pick_class(
        candidate_rows=moving_rows,
        frame_indices=frames,
        row_count=row_count,
        wanted=int(params.moving_count),
        seed=int(params.seed),
        min_gap=int(params.min_gap_frames),
        chosen_frames=chosen_frames,
    )
    picked_still = _pick_class(
        candidate_rows=still_rows,
        frame_indices=frames,
        row_count=row_count,
        wanted=int(params.still_count),
        seed=int(params.seed),
        min_gap=int(params.min_gap_frames),
        chosen_frames=chosen_frames,
    )
    if not picked_moving and not picked_still:
        raise ValueError(
            "No frame can be chosen: no segment of the recording is long "
            "enough, confident enough and free of jumps."
        )
    labelled = sorted(
        [(row, MOTION_CLASS_MOVING) for row in picked_moving]
        + [(row, MOTION_CLASS_STILL) for row in picked_still]
    )
    return MotionWeightedSelection(
        source_frame_indices=tuple(int(frames[row]) for row, _ in labelled),
        motion_classes=tuple(label for _, label in labelled),
        motion_scores_px=tuple(round(float(score[row]), 3) for row, _ in labelled),
        parameters=params,
        counts={
            "rows": row_count,
            "rows_with_usable_detection": int(usable.sum()),
            "jump_steps": int(jump.sum()),
            "segments": len(segments),
            "accepted_segments": int(accepted_segments),
            "rows_in_accepted_segments": int(rows_in_accepted),
            "candidate_rows": int(rows.size),
            "moving_candidate_rows": int(moving_rows.size),
            "still_candidate_rows": int(still_rows.size),
            "moving_selected": len(picked_moving),
            "still_selected": len(picked_still),
        },
    )


def motion_weighted_selection_block(
    selection: MotionWeightedSelection,
    *,
    source: dict[str, Any],
) -> dict[str, Any]:
    """The ``selection`` block a version 2 frame list carries for this method.

    ``source`` names the crop metadata the detections were read from.
    """

    return {
        "method_id": MOTION_WEIGHTED_SELECTION_METHOD_ID,
        "method_version": MOTION_WEIGHTED_SELECTION_METHOD_VERSION,
        "source": dict(source),
        "parameters": asdict(selection.parameters),
        "counts": dict(selection.counts),
        "frame_motion_class": list(selection.motion_classes),
        "frame_motion_score_px": list(selection.motion_scores_px),
    }


__all__ = [
    "MOTION_CLASS_MOVING",
    "MOTION_CLASS_STILL",
    "MOTION_WEIGHTED_SELECTION_METHOD_ID",
    "MOTION_WEIGHTED_SELECTION_METHOD_VERSION",
    "MotionWeightedSelection",
    "MotionWeightedSelectionParameters",
    "motion_weighted_selection_block",
    "select_motion_weighted_frames",
]
