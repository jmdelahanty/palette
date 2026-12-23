"""Where a recovered pose crop sits on its camera frame, and the checks that it does.

The recovered January stores hold, for each reviewed pose row, a crop at
camera scale and the detector box the crop was cut around. They do not hold
the crop's corner on the camera frame. The crop code of the time placed it by
one rule (``src/fisheye/tracking/crop.py`` at commit ``f867543e``, the commit
the January merged export recorded)::

    cx_px = int(cx_norm * W)
    x1 = cx_px - roi_w // 2          # the same for y

with a crop that crosses the frame edge zero-padded, not shifted. This module
is that rule and nothing else about cropping.

**How exact the rule is.** One other code path of that commit truncates after
the subtraction, which differs by one pixel for a crop crossing the top or
left edge. The corner is therefore known to within one camera pixel, and this
module records that.

Because the corner comes from old code and not from a stored value, a row is
used only after two checks against its own stored frame (the downsampled
frame; no camera frame survives):

- **place**: the in-frame part of the crop, reduced to the frame's scale, is
  searched for near the rule's place, and the best match must be close to it;
- **anchor window**: a small window around the anchor keypoint must match the
  frame at the rule's place.

Thresholds were set from a measurement of all 10,721 January rows on
2026-12-23 (largest place error 1.96 px of the 640 px frame; lowest
anchor-window correlation 0.951), with a margin. The checks guard against a
wrong corner or a wrong frame. They are not a sub-pixel measurement, and the
anchor window alone would pass some wrong placements, which is why both run.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

LEGACY_CROP_ORIGIN_RULE = "legacy_crop_origin_int_centre_minus_half_v1"
LEGACY_CROP_ORIGIN_SOURCE = "src/fisheye/tracking/crop.py at f867543e"
LEGACY_CROP_ORIGIN_UNCERTAINTY_PX = 1

PLACEMENT_CHECK_ID = "recovered_pose_crop_placement_check_v1"
PLACE_SEARCH_RADIUS_PX = 6
PLACE_TOLERANCE_PX = 2.5
PLACE_MIN_MATCH = 0.7
ANCHOR_WINDOW_HALF_PX = 64
ANCHOR_WINDOW_MIN_SIDE_PX = 32
ANCHOR_MIN_CORRELATION = 0.9


def placement_check_parameters() -> dict[str, Any]:
    """The check's identity and thresholds, for a run's record."""

    return {
        "check_id": PLACEMENT_CHECK_ID,
        "compared_against": "raw_video/images_ds",
        "place_search_radius_stored_px": PLACE_SEARCH_RADIUS_PX,
        "place_tolerance_stored_px": PLACE_TOLERANCE_PX,
        "place_min_match": PLACE_MIN_MATCH,
        "anchor_window_half_camera_px": ANCHOR_WINDOW_HALF_PX,
        "anchor_min_correlation": ANCHOR_MIN_CORRELATION,
    }


def legacy_crop_origins(
    crop_box_norm: np.ndarray, *, frame_hw: tuple[int, int], crop_hw: tuple[int, int]
) -> np.ndarray:
    """Top-left corner ``[x, y]`` of each crop on the camera frame, by the rule.

    ``crop_box_norm`` holds ``[cx, cy, ...]`` normalised to the camera frame.
    The product is taken in ``float32``, as the crop code did with the stored
    ``float32`` box.
    """

    boxes = np.asarray(crop_box_norm, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] < 2:
        raise ValueError("crop boxes must be [row, >=2] as normalised [cx, cy, ...].")
    if not np.isfinite(boxes[:, :2]).all() or (boxes[:, :2] < 0).any() or (boxes[:, :2] > 1).any():
        raise ValueError("crop box centres must be finite and normalised to [0, 1].")
    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    crop_h, crop_w = int(crop_hw[0]), int(crop_hw[1])
    centre_x = np.floor(boxes[:, 0] * np.float32(frame_w)).astype(np.int64)
    centre_y = np.floor(boxes[:, 1] * np.float32(frame_h)).astype(np.int64)
    return np.stack([centre_x - crop_w // 2, centre_y - crop_h // 2], axis=1)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    left = a.astype(np.float64) - float(a.mean())
    right = b.astype(np.float64) - float(b.mean())
    scale = float(np.sqrt((left * left).sum() * (right * right).sum()))
    return float((left * right).sum() / scale) if scale > 0 else float("nan")


def _sample(frame: np.ndarray, x0: float, y0: float, width: float, height: float,
            out_w: int, out_h: int) -> np.ndarray:
    """The frame region with corner ``(x0, y0)`` and the given size, resampled."""

    matrix = np.array(
        [
            [width / out_w, 0.0, x0 + 0.5 * width / out_w - 0.5],
            [0.0, height / out_h, y0 + 0.5 * height / out_h - 0.5],
        ],
        dtype=np.float64,
    )
    return cv2.warpAffine(
        frame, matrix, (out_w, out_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
    )


@dataclass(frozen=True)
class RowPlacement:
    """The two checks of one row. ``nan`` means the check could not be made."""

    place_error_px: float
    place_match: float
    anchor_correlation: float

    @property
    def place_passed(self) -> bool:
        return bool(
            np.isfinite(self.place_error_px)
            and np.isfinite(self.place_match)
            and self.place_error_px <= PLACE_TOLERANCE_PX
            and self.place_match >= PLACE_MIN_MATCH
        )

    @property
    def passed(self) -> bool:
        return bool(
            self.place_passed
            and np.isfinite(self.anchor_correlation)
            and self.anchor_correlation >= ANCHOR_MIN_CORRELATION
        )


def check_row_placement(
    *,
    crop: np.ndarray,
    frame: np.ndarray,
    origin_xy: tuple[int, int],
    anchor_xy_in_crop: tuple[float, float],
    frame_hw: tuple[int, int],
) -> RowPlacement:
    """Check one crop against its stored frame at the place the rule gives.

    ``crop`` is at camera scale; ``frame`` is the stored (downsampled) frame of
    a camera frame of size ``frame_hw``; ``origin_xy`` is the crop's corner on
    the camera frame. Only the part of the crop inside the camera frame is
    compared, since the rest is padding.
    """

    crop = np.asarray(crop)
    frame = np.asarray(frame)
    if crop.ndim != 2 or frame.ndim != 2:
        raise ValueError("the placement check compares single-channel images.")
    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    stored_h, stored_w = int(frame.shape[0]), int(frame.shape[1])
    scale_x, scale_y = stored_w / frame_w, stored_h / frame_h
    crop_h, crop_w = int(crop.shape[0]), int(crop.shape[1])
    x0, y0 = int(origin_xy[0]), int(origin_xy[1])
    nan = float("nan")

    # In-frame part of the crop, in crop pixels.
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = min(crop_w, frame_w - x0), min(crop_h, frame_h - y0)
    if right - left < ANCHOR_WINDOW_MIN_SIDE_PX or bottom - top < ANCHOR_WINDOW_MIN_SIDE_PX:
        return RowPlacement(nan, nan, nan)

    # Place: template search around the rule's corner.
    part = crop[top:bottom, left:right]
    template_w = max(8, int(round((right - left) * scale_x)))
    template_h = max(8, int(round((bottom - top) * scale_y)))
    template = cv2.resize(part, (template_w, template_h), interpolation=cv2.INTER_AREA)
    expected_x, expected_y = (x0 + left) * scale_x, (y0 + top) * scale_y
    place_error = place_match = nan
    if float(template.std()) > 0.0:
        search = PLACE_SEARCH_RADIUS_PX
        window_x0 = max(0, int(np.floor(expected_x)) - search)
        window_y0 = max(0, int(np.floor(expected_y)) - search)
        window_x1 = min(stored_w, int(np.floor(expected_x)) + template_w + search + 1)
        window_y1 = min(stored_h, int(np.floor(expected_y)) + template_h + search + 1)
        window = frame[window_y0:window_y1, window_x0:window_x1]
        if window.shape[0] >= template_h and window.shape[1] >= template_w:
            scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
            _, best, _, best_at = cv2.minMaxLoc(scores)
            place_match = float(best)
            place_error = float(
                np.hypot(window_x0 + best_at[0] - expected_x, window_y0 + best_at[1] - expected_y)
            )

    # Anchor window: a square around the anchor, kept inside the crop and the frame.
    anchor_x, anchor_y = float(anchor_xy_in_crop[0]), float(anchor_xy_in_crop[1])
    anchor = nan
    if np.isfinite(anchor_x) and np.isfinite(anchor_y):
        half = ANCHOR_WINDOW_HALF_PX
        a0 = max(int(round(anchor_x)) - half, left)
        b0 = max(int(round(anchor_y)) - half, top)
        a1 = min(int(round(anchor_x)) + half, right)
        b1 = min(int(round(anchor_y)) + half, bottom)
        if a1 - a0 >= ANCHOR_WINDOW_MIN_SIDE_PX and b1 - b0 >= ANCHOR_WINDOW_MIN_SIDE_PX:
            out_w = max(2, int(round((a1 - a0) * scale_x)))
            out_h = max(2, int(round((b1 - b0) * scale_y)))
            small = cv2.resize(crop[b0:b1, a0:a1], (out_w, out_h), interpolation=cv2.INTER_AREA)
            region = _sample(
                frame, (x0 + a0) * scale_x, (y0 + b0) * scale_y,
                (a1 - a0) * scale_x, (b1 - b0) * scale_y, out_w, out_h,
            )
            anchor = _correlation(region, small)
    return RowPlacement(place_error, place_match, anchor)


def summarize_placements(rows: list[RowPlacement]) -> dict[str, Any]:
    """Counts and worst values of a store's rows, for a run's record."""

    passed = [row.passed for row in rows]
    errors = np.asarray([row.place_error_px for row in rows], dtype=np.float64)
    matches = np.asarray([row.place_match for row in rows], dtype=np.float64)
    anchors = np.asarray([row.anchor_correlation for row in rows], dtype=np.float64)

    def worst(values: np.ndarray, reducer: Any) -> float | None:
        finite = values[np.isfinite(values)]
        return float(reducer(finite)) if finite.size else None

    return {
        **placement_check_parameters(),
        "rows_checked": len(rows),
        "rows_passed": int(sum(passed)),
        "rows_failed": int(len(rows) - sum(passed)),
        "rows_place_passed": int(sum(row.place_passed for row in rows)),
        "largest_place_error_stored_px": worst(errors, np.max),
        "lowest_place_match": worst(matches, np.min),
        "lowest_anchor_correlation": worst(anchors, np.min),
    }


__all__ = [
    "ANCHOR_MIN_CORRELATION",
    "LEGACY_CROP_ORIGIN_RULE",
    "LEGACY_CROP_ORIGIN_SOURCE",
    "LEGACY_CROP_ORIGIN_UNCERTAINTY_PX",
    "PLACEMENT_CHECK_ID",
    "PLACE_TOLERANCE_PX",
    "RowPlacement",
    "check_row_placement",
    "legacy_crop_origins",
    "placement_check_parameters",
    "summarize_placements",
]
