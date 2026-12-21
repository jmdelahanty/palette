"""Synthetic eye/swim-bladder geometry for eye-assignment tests.

The geometry reproduces the measured sleepyfish failure: two eye blobs about
18 x 11 px with centres 20 px apart, a swim bladder about 45 px behind their
midpoint, and pose keypoints that jump while the masks stay still.

The fish faces +x in a y-down ROI, so anatomical left (``left_axis`` of
``(1, 0)``) is ``(0, -1)``: the left eye is the upper blob.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

ROI_HW = (96, 112)
EYE_LEFT_CENTER = (60.0, 38.0)
EYE_RIGHT_CENTER = (60.0, 58.0)
EYE_MIDPOINT = (60.0, 48.0)
SWIM_BLADDER_CENTER = (15.0, 48.0)
# Semi-axes: 9 px across the body (18 px), 5.5 px along it (11 px).
EYE_SEMI_AXES_XY = (5.5, 8.8)

# Keypoint order used by these fixtures.
KP_SWIM_BLADDER, KP_EYE_LEFT, KP_EYE_RIGHT = 0, 1, 2
EYE_KEYPOINT_INDICES = (KP_EYE_LEFT, KP_EYE_RIGHT)


def ellipse_mask(
    center_xy: tuple[float, float],
    semi_axes_xy: tuple[float, float],
    *,
    shape_hw: tuple[int, int] = ROI_HW,
) -> np.ndarray:
    yy, xx = np.indices(shape_hw, dtype=np.float64)
    cx, cy = center_xy
    ax, ay = semi_axes_xy
    return (((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2) <= 1.0


def two_eye_union() -> np.ndarray:
    return ellipse_mask(EYE_LEFT_CENTER, EYE_SEMI_AXES_XY) | ellipse_mask(
        EYE_RIGHT_CENTER, EYE_SEMI_AXES_XY
    )


def merged_eye_union() -> np.ndarray:
    """Both eyes touching: one 8-connected blob."""

    return ellipse_mask((60.0, 41.0), EYE_SEMI_AXES_XY) | ellipse_mask(
        (60.0, 55.0), EYE_SEMI_AXES_XY
    )


def swim_bladder_mask() -> np.ndarray:
    return ellipse_mask(SWIM_BLADDER_CENTER, (6.0, 4.0))


def keypoints(
    eye_left_xy: tuple[float, float],
    eye_right_xy: tuple[float, float],
    swim_bladder_xy: tuple[float, float] = (16.0, 48.0),
) -> np.ndarray:
    points = np.zeros((3, 2), dtype=np.float32)
    points[KP_SWIM_BLADDER] = swim_bladder_xy
    points[KP_EYE_LEFT] = eye_left_xy
    points[KP_EYE_RIGHT] = eye_right_xy
    return points


# Placement A: keypoints close to the blob centres.
KEYPOINTS_NEAR = keypoints((60.5, 38.3), (59.6, 57.8))
# Placement B: the left-eye keypoint moved 8.5 px toward the right eye and both
# eye keypoints shifted 7 px along the body axis (the jump seen on still fish).
KEYPOINTS_JUMPED = keypoints((67.0, 46.5), (67.0, 58.0), (18.0, 50.0))
# Labels swapped: the eye_left keypoint sits on the anatomical right eye.
KEYPOINTS_SWAPPED = keypoints((59.6, 57.8), (60.5, 38.3))


def stack(*rows: np.ndarray, dtype=np.uint8) -> np.ndarray:
    return np.stack([np.asarray(row) for row in rows], axis=0).astype(dtype)


def _digest_value(hasher: "hashlib._Hash", value: object) -> None:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        if array.dtype == object:
            hasher.update(json.dumps([None if item is None else str(item) for item in array.tolist()]).encode())
        else:
            hasher.update(str(array.dtype).encode())
            hasher.update(str(array.shape).encode())
            hasher.update(array.tobytes())
    else:
        hasher.update(json.dumps(value, sort_keys=True, default=str).encode())


def assignment_result_entries(result: object) -> list[tuple[str, object]]:
    """Every deterministic output of an EyesUnionAssignmentResult, in digest order.

    Numeric arrays (masks, ellipses, centroids, contours) can be compared
    against stored goldens; the rest (labels, statuses, summary) is exact JSON.
    """

    entries: list[tuple[str, object]] = []
    for name in ("eye_left", "eye_right"):
        entries.append((f"masks/{name}", np.asarray(result.masks[name])))
        entries.append(
            (f"reason_labels/{name}", np.asarray(result.reason_labels[name], dtype=object))
        )
    entries.append(("assignment_status", np.asarray(result.assignment_status, dtype=object)))
    entries.append(("summary", dict(result.summary)))
    geometry = result.eye_geometry
    for key in ("ellipse_params", "ellipse_success", "centroids"):
        entries.append((f"eye_geometry/{key}", np.asarray(geometry[key])))
    for name in ("eye_left", "eye_right"):
        for index, contour in enumerate(geometry["contours"][name]):
            entries.append(
                (
                    f"contours/{name}/{index}",
                    None if contour is None else np.asarray(contour),
                )
            )
    return entries


def entries_digest(entries: list[tuple[str, object]]) -> str:
    """Raw-bytes digest: exact on one machine, NOT comparable across machines."""

    hasher = hashlib.sha256()
    for key, value in entries:
        if key.startswith("contours/") and value is None:
            hasher.update(b"none")
        else:
            _digest_value(hasher, value)
    return hasher.hexdigest()


def assignment_result_digest(result: object) -> str:
    """Digest every deterministic output of an EyesUnionAssignmentResult."""

    return entries_digest(assignment_result_entries(result))
