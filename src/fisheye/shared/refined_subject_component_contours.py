"""Component contour helpers for refined subject-mask runs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

import cv2
import numpy as np
import zarr

from .mask_store import MaskStoreError, open_mask_store
from .subject_mask_chunks import whole_array_row_shards
from .zarr_row_chunk_updates import update_rows_by_chunk

COMPONENT_CONTOUR_SCHEMA_ID = "component_contours_v1"
SAMPLED_COMPONENT_CONTOUR_SCHEMA_ID = "sampled_component_contours_v1"
SAMPLED_COMPONENT_CONTOUR_PUBLICATION_PROFILE_ID = (
    "palette_subject_mask_sampled_contours_default"
)
SAMPLED_COMPONENT_CONTOUR_PUBLICATION_PROFILE_VERSION = 1
SAMPLED_COMPONENT_CONTOUR_CANONICALIZATION = (
    "clockwise_in_roi_y_down_topmost_then_leftmost_v1"
)
COMPONENT_ROW_UPDATE_SCHEMA_ID = "refined_subject_component_row_updates_v1"
DEFAULT_CONTOUR_METHOD = "largest_external_contour"
DEFAULT_CONTOUR_METHOD_VERSION = 2
DEFAULT_BOUNDARY_POLICY = "external_only"
DEFAULT_CONTOUR_COORDINATE_SPACE = "roi_pixels"
DEFAULT_SAMPLED_CONTOUR_ROW_CHUNK = 1024
DEFAULT_SAMPLED_CONTOUR_COUNTS = {
    "subject_body": 128,
    "swim_bladder": 32,
    "eye_left": 64,
    "eye_right": 64,
}
ROW_UPDATE_TIMESTAMP_WIDTH = 40
ROW_UPDATE_REASON_WIDTH = 128


@dataclass(frozen=True)
class ComponentContourSummary:
    component: str
    status: str
    roi_count: int
    contour_count: int = 0
    point_count: int = 0
    reason: Optional[str] = None
    existing: bool = False


@dataclass(frozen=True)
class SampledComponentContourSummary:
    component: str
    status: str
    roi_count: int
    sample_count: int
    valid_count: int = 0
    source_point_count: int = 0
    row_chunk: int = DEFAULT_SAMPLED_CONTOUR_ROW_CHUNK
    reason: Optional[str] = None


@dataclass(frozen=True)
class ComponentContourRowUpdateSummary:
    component: str
    row_index: int
    status: str
    contour_len: int = 0
    point_offset: int = -1
    row_revision: int = 0
    reason: Optional[str] = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _group_source_path(group: zarr.Group) -> str:
    return str(getattr(group, "name", "") or "")


def foreground_bounding_crop(
    foreground: np.ndarray,
) -> tuple[int, int, int, int] | None:
    """Return the foreground bounding box grown by one pixel, clipped to the ROI."""

    rows = np.flatnonzero(foreground.any(axis=1))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(foreground.any(axis=0))
    height, width = (int(foreground.shape[0]), int(foreground.shape[1]))
    return (
        max(0, int(rows[0]) - 1),
        min(height, int(rows[-1]) + 2),
        max(0, int(columns[0]) - 1),
        min(width, int(columns[-1]) + 2),
    )


def extract_largest_external_contour(
    mask: np.ndarray,
    *,
    min_points: int = 2,
) -> np.ndarray | None:
    """Return the largest external contour in ``(x, y)`` coordinates."""

    values = np.asarray(mask)
    if values.dtype == np.bool_:
        foreground = values
    elif values.dtype == np.uint8:
        foreground = values != 0
    else:
        # Other dtypes keep the historical cast-then-threshold semantics.
        foreground = np.asarray(values, dtype=np.uint8) > 0
    if foreground.ndim != 2:
        mask_u8 = foreground.astype(np.uint8)
        if int(np.count_nonzero(mask_u8)) == 0:
            return None
        contours, _ = cv2.findContours(
            mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        return _select_largest_contour(contours, min_points=min_points)
    crop = foreground_bounding_crop(foreground)
    if crop is None:
        return None
    return largest_external_contour_in_crop(foreground, crop, min_points=min_points)


def largest_external_contour_in_crop(
    foreground: np.ndarray,
    crop: tuple[int, int, int, int],
    *,
    min_points: int = 2,
) -> np.ndarray | None:
    """Largest external contour of a 2-D bool mask, traced inside ``crop``.

    ``crop`` must be :func:`foreground_bounding_crop` of ``foreground``.
    Border following is local and OpenCV pads the image with zeros, so the
    foreground bounding box plus a one-pixel background margin (clipped at the
    ROI edge) yields the identical contour point sequences; ``offset``
    restores ROI coordinates.
    """

    row_start, row_stop, column_start, column_stop = crop
    contours, _ = cv2.findContours(
        np.ascontiguousarray(
            foreground[row_start:row_stop, column_start:column_stop],
            dtype=np.uint8,
        ),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
        offset=(int(column_start), int(row_start)),
    )
    return _select_largest_contour(contours, min_points=min_points)


def _select_largest_contour(
    contours: Sequence[np.ndarray], *, min_points: int
) -> np.ndarray | None:
    if not contours:
        return None
    candidates = tuple(
        canonicalize_closed_contour(
            contour.reshape(-1, 2).astype(np.float32, copy=False)
        )
        for contour in contours
    )
    # Equivalent to min(key=(-|area|, coordinates)): the largest |area| wins
    # and the coordinate tuple only breaks exact area ties (first minimum).
    if len(candidates) == 1:
        contour = candidates[0]
    else:
        areas = [
            float(abs(cv2.contourArea(points.reshape(-1, 1, 2))))
            for points in candidates
        ]
        largest = max(areas)
        tied = [
            points
            for points, area in zip(candidates, areas, strict=True)
            if area == largest
        ]
        contour = (
            tied[0]
            if len(tied) == 1
            else min(
                tied,
                key=lambda points: tuple(float(value) for value in points.ravel()),
            )
        )
    if int(contour.shape[0]) < int(min_points):
        return None
    return contour


def resample_closed_contour(points_xy: np.ndarray, sample_count: int) -> np.ndarray:
    """Canonically order and arc-length sample one closed ROI-pixel contour."""

    points = canonicalize_closed_contour(points_xy)
    k = int(sample_count)
    if k <= 0:
        raise ValueError("sample_count must be positive.")
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if int(points.shape[0]) == 0:
        return np.full((k, 2), np.nan, dtype=np.float32)
    if int(points.shape[0]) == 1:
        return np.repeat(points, k, axis=0).astype(np.float32, copy=False)

    closed = points
    if not np.allclose(closed[0], closed[-1]):
        closed = np.concatenate([closed, closed[:1]], axis=0)
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    perimeter = float(np.sum(segment_lengths))
    if not np.isfinite(perimeter) or perimeter <= 0.0:
        return np.repeat(points[:1], k, axis=0).astype(np.float32, copy=False)

    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)]).astype(np.float64)
    targets = np.linspace(0.0, perimeter, num=k, endpoint=False, dtype=np.float64)
    x = np.interp(targets, cumulative, closed[:, 0].astype(np.float64))
    y = np.interp(targets, cumulative, closed[:, 1].astype(np.float64))
    return np.stack([x, y], axis=1).astype(np.float32)


def _canonical_rotation(points: np.ndarray) -> np.ndarray:
    """Rotate a contour to its deterministic topmost-then-leftmost vertex."""

    y_min = np.min(points[:, 1])
    y_candidates = np.flatnonzero(points[:, 1] == y_min)
    x_min = np.min(points[y_candidates, 0])
    candidates = y_candidates[points[y_candidates, 0] == x_min]
    if candidates.size == 1:
        start = int(candidates[0])
        return np.roll(points, -start, axis=0)

    # Repeated identical vertices are unusual, but choosing the smallest full
    # cyclic sequence keeps cache bytes deterministic even for malformed input.
    rotations = [np.roll(points, -int(index), axis=0) for index in candidates]
    start = min(
        range(len(rotations)),
        key=lambda index: tuple(float(value) for value in rotations[index].ravel()),
    )
    return rotations[start]


def canonicalize_closed_contour(points_xy: np.ndarray) -> np.ndarray:
    """Return one byte-stable ordering for a closed image-coordinate contour.

    ROI image coordinates have ``y`` increasing downward.  Positive shoelace
    area therefore denotes visual clockwise winding.  The returned sequence
    starts at the topmost, then leftmost, vertex and omits a duplicate closing
    point.
    """

    points = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if points.shape[0] > 1:
        keep = np.ones(points.shape[0], dtype=bool)
        keep[1:] = np.any(points[1:] != points[:-1], axis=1)
        points = points[keep]
    if points.shape[0] > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if points.shape[0] <= 1:
        return points.astype(np.float32, copy=False)

    next_points = np.roll(points, -1, axis=0)
    signed_area_twice = float(
        np.sum(
            points[:, 0].astype(np.float64) * next_points[:, 1]
            - next_points[:, 0].astype(np.float64) * points[:, 1],
            dtype=np.float64,
        )
    )
    if signed_area_twice < 0.0:
        points = points[::-1]
    elif signed_area_twice == 0.0:
        forward = _canonical_rotation(points)
        reverse = _canonical_rotation(points[::-1])
        if tuple(float(value) for value in reverse.ravel()) < tuple(
            float(value) for value in forward.ravel()
        ):
            points = reverse
        else:
            points = forward
        return points.astype(np.float32, copy=False)
    return _canonical_rotation(points).astype(np.float32, copy=False)


def sample_contours_fixed_k(
    contours_by_row: Sequence[np.ndarray | None],
    *,
    sample_count: int,
    min_points: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert row contours to fixed-K points, validity, and source lengths."""

    row_count = int(len(contours_by_row))
    k = int(sample_count)
    if k <= 0:
        raise ValueError("sample_count must be positive.")
    points_xy = np.full((row_count, k, 2), np.nan, dtype=np.float32)
    valid = np.zeros((row_count,), dtype=bool)
    source_point_count = np.zeros((row_count,), dtype=np.int32)
    for row_index, contour in enumerate(contours_by_row):
        if contour is None:
            continue
        points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        source_point_count[row_index] = np.int32(points.shape[0])
        if int(points.shape[0]) < int(min_points):
            continue
        sampled = resample_closed_contour(points, k)
        if not bool(np.isfinite(sampled).all()):
            continue
        points_xy[row_index] = sampled
        valid[row_index] = True
    return points_xy, valid, source_point_count


_BLOCK_KEY_SHIFT = 1 << 20
_BLOCK_PAD_BUDGET = 1 << 20  # padded vertices per vectorised group


# ---------------------------------------------------------------------------
# column windows
# ---------------------------------------------------------------------------


def _block_rows_contiguous(masks: np.ndarray) -> np.ndarray:
    """Copy only if each 2D mask is not C-contiguous (a ``block[:, c]`` view is fine)."""

    if masks.strides[-1] != masks.itemsize or masks.strides[-2] != masks.shape[-1] * masks.itemsize:
        return np.ascontiguousarray(masks)
    return masks


def _block_as_uint8(masks: np.ndarray) -> np.ndarray:
    """uint8 view for uint8/bool input (no copy), else ``(m > 0)`` as uint8."""

    if masks.dtype == np.bool_:
        masks = masks.view(np.uint8)
    elif masks.dtype != np.uint8:
        masks = (masks > 0).astype(np.uint8)
    return _block_rows_contiguous(masks)


def _block_foreground_windows(masks: np.ndarray, row_block: int = 8) -> np.ndarray:
    """Return ``(N, 4)`` int64 ``[y0, y1, x0, x1)`` windows; empty rows get -1.

    Columns are exact; rows are rounded outward to ``row_block`` rows.  The
    window always contains every foreground pixel, which is all the
    exactness argument needs (extra rows are zero).
    """

    masks = _block_rows_contiguous(masks)
    n, h, w = masks.shape
    out = np.full((n, 4), -1, dtype=np.int64)
    if masks.dtype.itemsize == 1 and w % 8 == 0 and h % row_block == 0:
        words = masks.view(np.uint64).reshape(n, h // row_block, row_block, w // 8)
        coarse = np.bitwise_or.reduce(words, axis=2)  # (n, h/rb, w/8)
        cols = (
            np.bitwise_or.reduce(coarse, axis=1).view(np.uint8).reshape(n, w) != 0
        )
        rows = (coarse != 0).any(axis=2)  # (n, h/rb)
        scale = row_block
    else:
        cols = masks.any(axis=1)
        rows = masks.any(axis=2)
        scale = 1
    nonempty = cols.any(axis=1)
    if nonempty.any():
        c = cols[nonempty]
        r = rows[nonempty]
        out[nonempty, 0] = np.argmax(r, axis=1) * scale
        out[nonempty, 1] = (r.shape[1] - np.argmax(r[:, ::-1], axis=1)) * scale
        out[nonempty, 2] = np.argmax(c, axis=1)
        out[nonempty, 3] = w - np.argmax(c[:, ::-1], axis=1)
    return out


# ---------------------------------------------------------------------------
# per-mask contour selection (raw integer contour or original canonical form)
# ---------------------------------------------------------------------------


def _block_original_tie_key(points: np.ndarray) -> tuple:
    return (
        -float(abs(cv2.contourArea(points.reshape(-1, 1, 2)))),
        tuple(float(value) for value in points.ravel()),
    )


def _block_select_largest(mask: np.ndarray, window) -> tuple | None:
    """Return ('raw', int contour (n,2)) or ('canon', float32 canonical) or None."""

    h, w = mask.shape
    y0, y1, x0, x1 = window
    a = x0 - 1 if x0 > 0 else 0
    b = x1 + 1 if x1 < w else w
    c = y0 - 1 if y0 > 0 else 0
    d = y1 + 1 if y1 < h else h
    contours, _ = cv2.findContours(
        mask[c:d, a:b], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(a, c)
    )
    if not contours:
        return None
    if len(contours) == 1:
        return ("raw", contours[0].reshape(-1, 2))
    areas = [abs(cv2.contourArea(c)) for c in contours]
    best = max(areas)
    tied = [c for c, area in zip(contours, areas) if area == best]
    if len(tied) == 1:
        return ("raw", tied[0].reshape(-1, 2))
    candidates = [
        canonicalize_closed_contour(c.reshape(-1, 2).astype(np.float32)) for c in tied
    ]
    return ("canon", min(candidates, key=_block_original_tie_key))


def _block_canonicalize_many(contours: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Canonicalise raw integer contours in one padded array.

    Returns ``closed`` float32 ``(M, Lmax + 1, 2)`` holding each canonical
    contour in ``[:n]`` and its first point repeated in ``[n:]`` (the closing
    point plus padding), and ``ok`` bool ``(M,)``; rows with ``ok == False``
    are not fast-path eligible and must use the original functions.
    """

    m = len(contours)
    lengths = np.fromiter((c.shape[0] for c in contours), dtype=np.int64, count=m)
    lmax = int(lengths.max())
    flat = np.concatenate(contours, axis=0)
    fx = flat[:, 0].astype(np.int64)
    fy = flat[:, 1].astype(np.int64)
    total = int(fx.shape[0])
    ptr = np.zeros(m, dtype=np.int64)
    np.cumsum(lengths[:-1], out=ptr[1:])
    ends = ptr + lengths - 1
    local = np.arange(total, dtype=np.int64) - np.repeat(ptr, lengths)
    # signed area (twice), exact in int64: sum x_i * y_next - x_next * y_i
    nxt = np.arange(1, total + 1, dtype=np.int64)
    nxt[ends] = ptr
    cross = fx * fy[nxt] - fx[nxt] * fy
    area2 = np.add.reduceat(cross, ptr)
    # consecutive duplicate vertices inside a contour (not across contours)
    same_next = (fx[nxt] == fx) & (fy[nxt] == fy)
    same_next[ends] = False
    consecutive_dup = np.add.reduceat(same_next.astype(np.int64), ptr) > 0
    closing_dup = (fx[ptr] == fx[ends]) & (fy[ptr] == fy[ends])
    # unique topmost-then-leftmost vertex (orientation independent)
    key = fy * _BLOCK_KEY_SHIFT + fx
    kmin = np.minimum.reduceat(key, ptr)
    hits = key == np.repeat(kmin, lengths)
    unique_start = np.add.reduceat(hits.astype(np.int64), ptr) == 1
    start_raw = np.maximum.reduceat(np.where(hits, local, -1), ptr)
    reverse = area2 < 0
    ok = (lengths > 2) & ~consecutive_dup & ~closing_dup & (area2 != 0) & unique_start
    # canonical position c -> raw (p + c) mod n (clockwise already) or
    # (p - c) mod n (reversed); positions c >= n repeat canonical position 0
    n = lengths[:, None]
    c_pos = np.arange(lmax + 1, dtype=np.int64)[None, :]
    c_pos = np.where(c_pos < n, c_pos, 0)
    signed = np.where(reverse[:, None], -c_pos, c_pos)
    idx = ptr[:, None] + (start_raw[:, None] + signed) % n
    closed = np.empty((m, lmax + 1, 2), dtype=np.float32)
    closed[..., 0] = np.take(fx, idx)
    closed[..., 1] = np.take(fy, idx)
    return closed, ok


# ---------------------------------------------------------------------------
# batched resampling of canonical contours
# ---------------------------------------------------------------------------


def _block_resample_closed_padded(
    closed: np.ndarray, lengths: np.ndarray, sample_count: int
) -> np.ndarray:
    """Batched ``resample_closed_contour`` for canonical contours.

    ``closed`` is float32 ``(M, L, 2)``: canonical points in ``[:n]``, first
    point repeated in ``[n:]`` (``L >= n + 1``); integer valued, n >= 2.
    """

    k = int(sample_count)
    m, lpad, _ = closed.shape
    out = np.empty((m, k, 2), dtype=np.float32)
    if m == 0:
        return out
    lengths = np.asarray(lengths, dtype=np.int64)
    d = np.diff(closed, axis=1)
    seg = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1])  # float32
    add_reduce = np.add.reduce
    perim = np.fromiter(
        (float(add_reduce(seg[i, :ni])) for i, ni in enumerate(lengths.tolist())),
        dtype=np.float64,
        count=m,
    )
    cum = np.zeros((m, lpad), dtype=np.float64)
    cum[:, 1:] = np.cumsum(seg, axis=1)
    targets = np.arange(k, dtype=np.float64)[None, :] * (perim / float(k))[:, None]
    targets += 0.0
    row_f = np.arange(m, dtype=np.float64)[:, None]
    keys = np.empty((m, lpad), dtype=np.complex128)
    keys.real = row_f
    keys.imag = cum
    query = np.empty((m, k), dtype=np.complex128)
    query.real = row_f
    query.imag = targets
    j = np.searchsorted(keys.ravel(), query.ravel(), side="right").reshape(m, k)
    j -= (np.arange(m, dtype=np.int64) * lpad)[:, None] + 1
    last = lengths[:, None]  # closing-point index == len(xp) - 1
    at_end = j >= last
    j = np.minimum(j, last - 1)
    rows = np.arange(m)[:, None]
    x0 = cum[rows, j]
    dx = cum[rows, j + 1] - x0
    exact_hit = x0 == targets
    t_minus = targets - x0
    for axis in (0, 1):
        fp = closed[..., axis].astype(np.float64)
        y0 = fp[rows, j]
        res = ((fp[rows, j + 1] - y0) / dx) * t_minus + y0
        res = np.where(exact_hit, y0, res)
        res = np.where(at_end, fp[rows, last], res)
        out[..., axis] = res
    return out


def sample_largest_external_contours_block(
    masks: np.ndarray,
    sample_count: int,
    *,
    min_points: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block form of the sampled-contour cache computation.

    Returns exactly ``sample_contours_fixed_k([extract_largest_external_contour(m)
    for m in masks], sample_count=K, min_points=min_points)``: same float32
    points (bitwise), validity and source point counts.  Each shortcut is exact
    by construction or defers to the per-row functions for that row:

    * one 64-bit OR pass gives each mask's exact occupied columns and its rows
      rounded outward to 8-row blocks; ``findContours`` runs on that window
      plus a one-pixel ring with ``offset`` (empty masks are skipped);
    * integer contour areas are exact, so only exact area ties are
      canonicalized and compared with the original ``(-area, coordinates)``
      key;
    * canonicalization is vectorized only for contours with more than two
      vertices, no duplicate vertices, non-zero area and a unique
      topmost-then-leftmost vertex; others use ``canonicalize_closed_contour``
      and ``resample_closed_contour``;
    * batched resampling reproduces ``resample_closed_contour`` operation by
      operation (float32 segment norms and pairwise perimeter sum, sequential
      cumulative sum, numpy ``linspace``/``interp`` arithmetic).

    The equality depends on OpenCV contour tracing and numpy's ``linspace`` /
    ``interp`` arithmetic; ``test_refined_subject_sampled_contour_block`` pins it.
    """

    masks = np.asarray(masks)
    masks = _block_as_uint8(masks)
    n_rows = int(masks.shape[0])
    k = int(sample_count)
    points_xy = np.full((n_rows, k, 2), np.nan, dtype=np.float32)
    valid = np.zeros((n_rows,), dtype=bool)
    source_point_count = np.zeros((n_rows,), dtype=np.int32)
    windows = _block_foreground_windows(masks)
    window_list = windows.tolist()

    raw_rows: list[int] = []
    raw_contours: list[np.ndarray] = []
    slow: list[tuple[int, np.ndarray]] = []  # (row, original canonical contour)
    for row in np.flatnonzero(windows[:, 0] >= 0).tolist():
        picked = _block_select_largest(masks[row], window_list[row])
        if picked is None:
            continue
        kind, contour = picked
        if kind == "raw":
            raw_rows.append(row)
            raw_contours.append(contour)
        else:
            slow.append((row, contour))

    if raw_contours:
        all_rows = np.asarray(raw_rows, dtype=np.int64)
        all_len = np.fromiter(
            (c.shape[0] for c in raw_contours), dtype=np.int64, count=len(raw_contours)
        )
        # bound padded memory: process length-sorted groups whose
        # rows * max_length stays under the budget (rows are independent)
        order = np.argsort(all_len, kind="stable")
        groups: list[np.ndarray] = []
        begin = 0
        while begin < order.size:
            end = begin + 1
            while end < order.size and (end - begin + 1) * int(all_len[order[end]]) <= _BLOCK_PAD_BUDGET:
                end += 1
            groups.append(order[begin:end])
            begin = end
        for group in groups:
            contours = [raw_contours[i] for i in group.tolist()]
            closed, ok = _block_canonicalize_many(contours)
            fast = np.flatnonzero(ok)
            if fast.size:
                rows = all_rows[group[fast]]
                sel_len = all_len[group[fast]]
                sel = closed[fast, : int(sel_len.max()) + 1]
                points_xy[rows] = _block_resample_closed_padded(sel, sel_len, k)
                valid[rows] = True
                source_point_count[rows] = sel_len.astype(np.int32)
            for i in np.flatnonzero(~ok).tolist():
                slow.append(
                    (
                        int(all_rows[group[i]]),
                        canonicalize_closed_contour(contours[i].astype(np.float32)),
                    )
                )

    for row, contour in slow:
        # identical to extract (min_points=2) followed by sample_contours_fixed_k
        if int(contour.shape[0]) < 2:
            continue
        pts = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        pts = pts[np.isfinite(pts).all(axis=1)]
        source_point_count[row] = np.int32(pts.shape[0])
        if int(pts.shape[0]) < int(min_points):
            continue
        sampled = resample_closed_contour(pts, k)
        if not bool(np.isfinite(sampled).all()):
            continue
        points_xy[row] = sampled
        valid[row] = True
    return points_xy, valid, source_point_count


def write_sampled_component_contours(
    component_group: zarr.Group,
    contours_by_row: Sequence[np.ndarray | None],
    *,
    sample_count: int,
    row_chunk: int = DEFAULT_SAMPLED_CONTOUR_ROW_CHUNK,
    component: str,
    source_mask_run: str | None = None,
    source_mask_label_schema_id: str | None = None,
    method: str = DEFAULT_CONTOUR_METHOD,
    method_version: int = DEFAULT_CONTOUR_METHOD_VERSION,
    boundary_policy: str = DEFAULT_BOUNDARY_POLICY,
    coordinate_space: str = DEFAULT_CONTOUR_COORDINATE_SPACE,
    min_points: int = 2,
    whole_array_shard: bool = False,
) -> SampledComponentContourSummary:
    """Write a fixed-K sampled display contour cache for one component."""

    points_xy, valid, source_point_count = sample_contours_fixed_k(
        contours_by_row,
        sample_count=int(sample_count),
        min_points=int(min_points),
    )
    return write_sampled_component_contour_arrays(
        component_group,
        points_xy=points_xy,
        valid=valid,
        source_point_count=source_point_count,
        row_chunk=int(row_chunk),
        component=component,
        source_mask_run=source_mask_run,
        source_mask_label_schema_id=source_mask_label_schema_id,
        method=method,
        method_version=int(method_version),
        boundary_policy=boundary_policy,
        coordinate_space=coordinate_space,
        min_points=int(min_points),
        whole_array_shard=bool(whole_array_shard),
    )


def write_sampled_component_contour_arrays(
    component_group: zarr.Group,
    *,
    points_xy: np.ndarray,
    valid: np.ndarray,
    source_point_count: np.ndarray,
    row_chunk: int = DEFAULT_SAMPLED_CONTOUR_ROW_CHUNK,
    component: str,
    source_mask_run: str | None = None,
    source_mask_label_schema_id: str | None = None,
    method: str = DEFAULT_CONTOUR_METHOD,
    method_version: int = DEFAULT_CONTOUR_METHOD_VERSION,
    boundary_policy: str = DEFAULT_BOUNDARY_POLICY,
    coordinate_space: str = DEFAULT_CONTOUR_COORDINATE_SPACE,
    min_points: int = 2,
    whole_array_shard: bool = False,
) -> SampledComponentContourSummary:
    """Persist a precomputed fixed-K sampled contour payload.

    ``whole_array_shard`` stores each array as one shard of ``row_chunk``-row
    inner chunks instead of one file per row chunk.
    """

    points_xy = np.asarray(points_xy, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    source_point_count = np.asarray(source_point_count, dtype=np.int32).reshape(-1)
    if points_xy.ndim != 3 or int(points_xy.shape[2]) != 2:
        raise ValueError(
            f"points_xy must have shape (N,K,2); got {tuple(points_xy.shape)}."
        )
    total_rois = int(points_xy.shape[0])
    sample_count = int(points_xy.shape[1])
    if sample_count <= 0:
        raise ValueError("points_xy sample axis must be non-empty.")
    if tuple(valid.shape) != (total_rois,) or tuple(source_point_count.shape) != (
        total_rois,
    ):
        raise ValueError(
            "valid and source_point_count must have one entry per points_xy row."
        )
    if bool(np.any(valid & ~np.isfinite(points_xy).all(axis=(1, 2)))):
        raise ValueError("valid sampled contour rows must contain only finite points.")
    total_rois = int(points_xy.shape[0])
    chunk = max(1, min(int(row_chunk), total_rois if total_rois > 0 else 1))
    sampled_group = component_group.require_group("sampled_contours")
    sampled_group.attrs.update(
        {
            "schema_id": SAMPLED_COMPONENT_CONTOUR_SCHEMA_ID,
            "contour_schema_id": SAMPLED_COMPONENT_CONTOUR_SCHEMA_ID,
            "coordinate_space": str(coordinate_space),
            "point_order": "xy",
            "source_component": str(component),
            "source_mask_run": str(source_mask_run or ""),
            "source_mask_label_schema_id": str(source_mask_label_schema_id or ""),
            "source_contour_method": str(method),
            "source_contour_method_version": int(method_version),
            "sampling_method": "closed_arc_length_uniform",
            "sampling_method_version": 2,
            "publication_profile_id": (
                SAMPLED_COMPONENT_CONTOUR_PUBLICATION_PROFILE_ID
            ),
            "publication_profile_version": (
                SAMPLED_COMPONENT_CONTOUR_PUBLICATION_PROFILE_VERSION
            ),
            "point_canonicalization": (SAMPLED_COMPONENT_CONTOUR_CANONICALIZATION),
            "winding": "clockwise_in_roi_y_down",
            "start_point": "topmost_then_leftmost_vertex",
            "duplicate_closing_point": False,
            "sample_count": sample_count,
            "boundary_policy": str(boundary_policy),
            "min_source_points": int(min_points),
            "generated_at_utc": _utc_now(),
            "cache_coverage": "full_indexed_rows",
            "surface_role": "derived_display_cache",
            "authoritative_pixels": False,
            "row_chunk": int(chunk),
        }
    )
    def _layout(chunks: tuple[int, ...]) -> dict[str, object]:
        if not whole_array_shard:
            return {"chunks": chunks}
        return {
            "chunks": chunks,
            "shards": whole_array_row_shards(chunks, total_rois),
        }

    sampled_group.create_array(
        "points_xy",
        data=points_xy,
        overwrite=True,
        **_layout((chunk, sample_count, 2)),
    )
    sampled_group.create_array(
        "valid", data=valid, overwrite=True, **_layout((chunk,))
    )
    sampled_group.create_array(
        "source_point_count",
        data=source_point_count,
        overwrite=True,
        **_layout((chunk,)),
    )
    return SampledComponentContourSummary(
        component=str(component),
        status="written",
        roi_count=total_rois,
        sample_count=sample_count,
        valid_count=int(np.count_nonzero(valid)),
        source_point_count=int(np.sum(source_point_count, dtype=np.int64)),
        row_chunk=int(chunk),
    )


def component_contours_exist(component_group: zarr.Group, roi_count: int) -> bool:
    return (
        summarize_existing_component_contours(
            component_group, component="", roi_count=roi_count
        )
        is not None
    )


def summarize_existing_component_contours(
    component_group: zarr.Group,
    *,
    component: str,
    roi_count: int,
) -> ComponentContourSummary | None:
    contours = component_group.get("contours")
    if not isinstance(contours, zarr.Group):
        return None
    for name, expected_shape in (("ptr", (roi_count,)), ("len", (roi_count,))):
        array = contours.get(name)
        if array is None:
            return None
        try:
            if tuple(array.shape) != tuple(expected_shape):
                return None
        except Exception:
            return None
    points = contours.get("points_xy")
    if points is None:
        return None
    try:
        if len(tuple(points.shape)) != 2 or int(points.shape[1]) != 2:
            return None
    except Exception:
        return None
    try:
        lengths = np.asarray(contours["len"][:], dtype=np.int64)
        contour_count = int(np.count_nonzero(lengths > 0))
        point_count = int(np.sum(lengths[lengths > 0]))
    except Exception:
        contour_count = 0
        point_count = 0
    return ComponentContourSummary(
        component=str(component),
        status="existing",
        roi_count=int(roi_count),
        contour_count=contour_count,
        point_count=point_count,
        existing=True,
    )


def read_component_contours(component_group: zarr.Group, roi_count: int) -> list[np.ndarray | None] | None:
    """Decode a component's packed contours per row; None when absent or malformed."""

    contours = component_group.get("contours") if isinstance(component_group, zarr.Group) else None
    if not isinstance(contours, zarr.Group) or not all(name in contours for name in ("ptr", "len", "points_xy")):
        return None
    ptr = np.asarray(contours["ptr"][:], dtype=np.int64)
    length = np.asarray(contours["len"][:], dtype=np.int64)
    points = np.asarray(contours["points_xy"][:], dtype=np.float32)
    if ptr.shape != (int(roi_count),) or length.shape != (int(roi_count),) or points.ndim != 2 or points.shape[1] != 2:
        return None
    rows: list[np.ndarray | None] = []
    for begin, count in zip(ptr.tolist(), length.tolist()):
        if begin < 0 or count <= 0:
            rows.append(None)
            continue
        if begin + count > points.shape[0]:
            return None
        rows.append(points[begin:begin + count].copy())
    return rows


def write_component_contours(
    component_group: zarr.Group,
    contours_by_row: Sequence[np.ndarray | None],
    *,
    chunk_rois: int,
    component: str,
    source_mask_run: str | None = None,
    source_mask_label_schema_id: str | None = None,
    method: str = DEFAULT_CONTOUR_METHOD,
    method_version: int = DEFAULT_CONTOUR_METHOD_VERSION,
    boundary_policy: str = DEFAULT_BOUNDARY_POLICY,
    coordinate_space: str = DEFAULT_CONTOUR_COORDINATE_SPACE,
    min_points: int = 2,
) -> ComponentContourSummary:
    """Write packed variable-length contour arrays into a component group."""

    total_rois = int(len(contours_by_row))
    ptr = np.full((total_rois,), -1, dtype=np.int64)
    length = np.zeros((total_rois,), dtype=np.int32)
    point_chunks: list[np.ndarray] = []
    offset = 0

    for row_idx, contour in enumerate(contours_by_row):
        if contour is None:
            continue
        points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        if int(points.shape[0]) < int(min_points):
            continue
        ptr[int(row_idx)] = np.int64(offset)
        length[int(row_idx)] = np.int32(points.shape[0])
        point_chunks.append(points)
        offset += int(points.shape[0])

    points_xy = (
        np.concatenate(point_chunks, axis=0).astype(np.float32, copy=False)
        if point_chunks
        else np.zeros((1, 2), dtype=np.float32)
    )
    contours_group = component_group.require_group("contours")
    contours_group.attrs.update(
        {
            "schema_id": COMPONENT_CONTOUR_SCHEMA_ID,
            "contour_schema_id": COMPONENT_CONTOUR_SCHEMA_ID,
            "coordinate_space": coordinate_space,
            "point_order": "xy",
            "source_component": str(component),
            "source_mask_run": str(source_mask_run or ""),
            "source_mask_label_schema_id": str(source_mask_label_schema_id or ""),
            "method": str(method),
            "method_version": int(method_version),
            "boundary_policy": str(boundary_policy),
            "min_points": int(min_points),
            "generated_at_utc": _utc_now(),
            "points_placeholder_when_empty": bool(not point_chunks),
            "cache_coverage": "full_indexed_rows",
        }
    )
    contours_group.create_array(
        "ptr", data=ptr, chunks=(max(1, int(chunk_rois)),), overwrite=True
    )
    contours_group.create_array(
        "len", data=length, chunks=(max(1, int(chunk_rois)),), overwrite=True
    )
    contours_group.create_array(
        "points_xy",
        data=points_xy,
        chunks=(max(1, min(4096, int(points_xy.shape[0]))), 2),
        overwrite=True,
    )
    return ComponentContourSummary(
        component=str(component),
        status="written",
        roi_count=total_rois,
        contour_count=int(np.count_nonzero(length > 0)),
        point_count=int(points_xy.shape[0]) if point_chunks else 0,
    )


def _label_index_map(refined_group: zarr.Group) -> dict[str, int]:
    labels_raw = refined_group.attrs.get("mask_labels")
    if not isinstance(labels_raw, (list, tuple)):
        return {}
    return {str(label): int(idx) for idx, label in enumerate(labels_raw)}


def _component_available(refined_group: zarr.Group, component_idx: int) -> bool:
    available_arr = refined_group.get("available_channels")
    if available_arr is None:
        return True
    available = np.asarray(available_arr[:], dtype=bool).reshape(-1)
    return int(component_idx) < int(available.shape[0]) and bool(
        available[int(component_idx)]
    )


def _metric_chunk(roi_count: int, *, max_chunk: int = 256) -> int:
    return max(1, min(int(max_chunk), int(roi_count)))


def _ensure_array(
    group: zarr.Group,
    name: str,
    *,
    shape: tuple[int, ...],
    dtype: object,
    chunks: tuple[int, ...],
    fill_value: object = 0,
) -> zarr.Array:
    existing = group.get(name)
    if existing is not None:
        if tuple(existing.shape) != tuple(shape):
            raise ValueError(
                f"{group.name}/{name} shape mismatch: expected {shape}, got {tuple(existing.shape)}"
            )
        return existing
    return group.create_array(
        name,
        shape=shape,
        dtype=dtype,
        chunks=chunks,
        fill_value=fill_value,
    )


def _write_ascii_row(
    array: zarr.Array, row_index: int, value: str, *, width: int
) -> None:
    array[int(row_index), :] = _encode_ascii_row(value, width=width)


def _encode_ascii_row(value: str, *, width: int) -> np.ndarray:
    encoded = str(value).encode("utf-8", errors="replace")[: int(width)]
    row = np.zeros((int(width),), dtype=np.uint8)
    if encoded:
        row[: len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
    return row


def ensure_component_row_update_tracking(
    component_group: zarr.Group,
    *,
    roi_count: int,
    reason_width: int = ROW_UPDATE_REASON_WIDTH,
) -> tuple[zarr.Array, zarr.Array, zarr.Array]:
    """Ensure per-row component revision arrays used by row-local cache refresh."""

    chunk = _metric_chunk(roi_count)
    component_group.attrs["row_update_schema_id"] = COMPONENT_ROW_UPDATE_SCHEMA_ID
    component_group.attrs["row_update_schema_version"] = 1
    revision = _ensure_array(
        component_group,
        "row_revision",
        shape=(int(roi_count),),
        dtype=np.int64,
        chunks=(chunk,),
        fill_value=0,
    )
    updated_at = _ensure_array(
        component_group,
        "row_updated_at_utc_bytes",
        shape=(int(roi_count), ROW_UPDATE_TIMESTAMP_WIDTH),
        dtype=np.uint8,
        chunks=(chunk, ROW_UPDATE_TIMESTAMP_WIDTH),
        fill_value=0,
    )
    reason = _ensure_array(
        component_group,
        "row_update_reason_bytes",
        shape=(int(roi_count), int(reason_width)),
        dtype=np.uint8,
        chunks=(chunk, int(reason_width)),
        fill_value=0,
    )
    return revision, updated_at, reason


def mark_component_rows_updated(
    component_group: zarr.Group,
    row_indices: Sequence[int],
    *,
    component: str,
    roi_count: int,
    reason: str,
    chunked: bool = False,
) -> list[ComponentContourRowUpdateSummary]:
    """Bump row-local component revisions without refreshing derived payloads.

    Dense mask edits make contours/derived caches stale, but consumers still need
    a cheap per-row revision signal to invalidate cached component views.
    """

    revision_arr, updated_at_arr, reason_arr = ensure_component_row_update_tracking(
        component_group,
        roi_count=int(roi_count),
    )
    now = _utc_now()
    summaries: list[ComponentContourRowUpdateSummary] = []
    revisions: dict[int, int] = {}
    for raw_row in row_indices:
        row_idx = int(raw_row)
        previous_revision = revisions.get(row_idx)
        if previous_revision is None:
            previous_revision = int(np.asarray(revision_arr[row_idx], dtype=np.int64))
        row_revision = previous_revision + 1
        revisions[row_idx] = row_revision
        if not chunked:
            revision_arr[row_idx] = np.int64(row_revision)
            _write_ascii_row(updated_at_arr, row_idx, now, width=ROW_UPDATE_TIMESTAMP_WIDTH)
            _write_ascii_row(reason_arr, row_idx, reason, width=ROW_UPDATE_REASON_WIDTH)
        summaries.append(
            ComponentContourRowUpdateSummary(
                component=str(component),
                row_index=row_idx,
                status="marked_stale",
                row_revision=row_revision,
                reason=str(reason),
            )
        )

    if chunked and summaries:
        rows = [summary.row_index for summary in summaries]
        update_rows_by_chunk(revision_arr, rows, [np.int64(summary.row_revision) for summary in summaries])
        update_rows_by_chunk(
            updated_at_arr, rows,
            [_encode_ascii_row(now, width=ROW_UPDATE_TIMESTAMP_WIDTH)] * len(rows),
        )
        update_rows_by_chunk(
            reason_arr, rows,
            [_encode_ascii_row(reason, width=ROW_UPDATE_REASON_WIDTH)] * len(rows),
        )

    component_group.attrs["last_row_update_at_utc"] = now
    component_group.attrs["last_row_update_reason"] = str(reason)
    component_group.attrs["last_row_update_row_count"] = len(summaries)
    return summaries


def _ensure_component_contour_arrays(
    component_group: zarr.Group,
    *,
    component: str,
    roi_count: int,
    chunk_rois: int,
    source_mask_run: str | None,
    source_mask_label_schema_id: str | None,
    method: str,
    method_version: int,
    boundary_policy: str,
    coordinate_space: str,
    min_points: int,
) -> zarr.Group:
    contours_group = component_group.require_group("contours")
    contours_group.attrs.update(
        {
            "schema_id": COMPONENT_CONTOUR_SCHEMA_ID,
            "contour_schema_id": COMPONENT_CONTOUR_SCHEMA_ID,
            "coordinate_space": coordinate_space,
            "point_order": "xy",
            "source_component": str(component),
            "source_mask_run": str(
                source_mask_run or contours_group.attrs.get("source_mask_run", "")
            ),
            "source_mask_label_schema_id": str(
                source_mask_label_schema_id
                or contours_group.attrs.get("source_mask_label_schema_id", "")
            ),
            "method": str(method),
            "method_version": int(method_version),
            "boundary_policy": str(boundary_policy),
            "min_points": int(min_points),
        }
    )
    chunk = max(1, int(chunk_rois))
    _ensure_array(
        contours_group,
        "ptr",
        shape=(int(roi_count),),
        dtype=np.int64,
        chunks=(chunk,),
        fill_value=-1,
    )
    _ensure_array(
        contours_group,
        "len",
        shape=(int(roi_count),),
        dtype=np.int32,
        chunks=(chunk,),
        fill_value=0,
    )
    points = contours_group.get("points_xy")
    if points is None:
        contours_group.create_array(
            "points_xy",
            data=np.zeros((1, 2), dtype=np.float32),
            chunks=(1, 2),
            overwrite=True,
        )
        contours_group.attrs["points_placeholder_when_empty"] = True
        contours_group.attrs.setdefault("cache_coverage", "partial_row_updates")
    else:
        if len(tuple(points.shape)) != 2 or int(points.shape[1]) != 2:
            raise ValueError(
                f"{contours_group.name}/points_xy must have shape (M, 2), got {tuple(points.shape)}"
            )
        contours_group.attrs.setdefault("cache_coverage", "partial_row_updates")
    return contours_group


def _append_points(
    points_array: zarr.Array, points: np.ndarray, *, placeholder: bool
) -> int:
    points_xy = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    old_count = int(points_array.shape[0])
    append_offset = 0 if placeholder and old_count == 1 else old_count
    new_count = int(append_offset + points_xy.shape[0])
    resize = getattr(points_array, "resize", None)
    if not callable(resize):
        raise RuntimeError(
            f"{points_array.name} does not support resize; cannot append row-local contour points."
        )
    resize((new_count, 2))
    points_array[append_offset:new_count, :] = points_xy
    return append_offset


def write_component_contour_row(
    component_group: zarr.Group,
    *,
    row_index: int,
    mask: np.ndarray,
    roi_count: int,
    component: str,
    reason: str = "row_local_mask_cache_refresh",
    updated_at_utc: str | None = None,
    chunk_rois: int = 256,
    source_mask_run: str | None = None,
    source_mask_label_schema_id: str | None = None,
    method: str = DEFAULT_CONTOUR_METHOD,
    method_version: int = DEFAULT_CONTOUR_METHOD_VERSION,
    boundary_policy: str = DEFAULT_BOUNDARY_POLICY,
    coordinate_space: str = DEFAULT_CONTOUR_COORDINATE_SPACE,
    min_points: int = 2,
) -> ComponentContourRowUpdateSummary:
    """Append-update one component contour row and increment its row revision."""

    row_idx = int(row_index)
    if row_idx < 0 or row_idx >= int(roi_count):
        raise IndexError(
            f"row_index {row_idx} outside component contour row count {int(roi_count)}"
        )
    now = str(updated_at_utc or _utc_now())
    contours_group = _ensure_component_contour_arrays(
        component_group,
        component=component,
        roi_count=int(roi_count),
        chunk_rois=int(chunk_rois),
        source_mask_run=source_mask_run,
        source_mask_label_schema_id=source_mask_label_schema_id,
        method=method,
        method_version=method_version,
        boundary_policy=boundary_policy,
        coordinate_space=coordinate_space,
        min_points=min_points,
    )
    revision_arr, updated_at_arr, reason_arr = ensure_component_row_update_tracking(
        component_group,
        roi_count=int(roi_count),
    )

    contour = extract_largest_external_contour(mask, min_points=min_points)
    if contour is None:
        contours_group["ptr"][row_idx] = np.int64(-1)
        contours_group["len"][row_idx] = np.int32(0)
        status = "missing_contour"
        point_offset = -1
        contour_len = 0
    else:
        points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        points_array = contours_group["points_xy"]
        lengths = np.asarray(contours_group["len"][:], dtype=np.int64)
        placeholder = (
            bool(contours_group.attrs.get("points_placeholder_when_empty"))
            and int(np.count_nonzero(lengths > 0)) == 0
        )
        point_offset = _append_points(points_array, points, placeholder=placeholder)
        contours_group["ptr"][row_idx] = np.int64(point_offset)
        contours_group["len"][row_idx] = np.int32(points.shape[0])
        contours_group.attrs["points_placeholder_when_empty"] = False
        contour_len = int(points.shape[0])
        status = "written"

    previous_revision = int(np.asarray(revision_arr[row_idx], dtype=np.int64))
    row_revision = previous_revision + 1
    revision_arr[row_idx] = np.int64(row_revision)
    _write_ascii_row(updated_at_arr, row_idx, now, width=ROW_UPDATE_TIMESTAMP_WIDTH)
    _write_ascii_row(reason_arr, row_idx, reason, width=ROW_UPDATE_REASON_WIDTH)
    component_group.attrs["last_row_update_at_utc"] = now
    component_group.attrs["last_row_update_reason"] = str(reason)
    contours_group.attrs["last_row_local_update_at_utc"] = now
    contours_group.attrs["last_row_local_update_reason"] = str(reason)
    contours_group.attrs["last_row_local_update_row"] = row_idx
    contours_group.attrs["row_local_update_count"] = (
        int(contours_group.attrs.get("row_local_update_count", 0)) + 1
    )
    contours_group.attrs["orphaned_points_possible"] = True

    return ComponentContourRowUpdateSummary(
        component=str(component),
        row_index=row_idx,
        status=status,
        contour_len=contour_len,
        point_offset=point_offset,
        row_revision=row_revision,
        reason=str(reason),
    )


def refresh_component_contour_rows_from_masks(
    refined_group: zarr.Group,
    component: str,
    row_indices: Sequence[int],
    *,
    reason: str = "row_local_mask_cache_refresh",
    updated_at_utc: str | None = None,
    chunk_rois: int = 256,
    min_points: int = 2,
) -> list[ComponentContourRowUpdateSummary]:
    """Refresh packed contour rows for a refined subject-mask component."""

    label_map = _label_index_map(refined_group)
    component_name = str(component)
    if component_name not in label_map:
        raise KeyError(
            f"Component {component_name!r} is not present in refined mask labels."
        )
    try:
        mask_store = open_mask_store(
            refined_group, source_path=_group_source_path(refined_group), prefer="dense"
        )
    except MaskStoreError as exc:
        raise ValueError(
            "refined_group must contain masks_roi or compact mask_rle storage."
        ) from exc
    roi_count = int(mask_store.n_rows)
    component_idx = int(label_map[component_name])
    if component_idx < 0 or component_idx >= int(mask_store.n_channels):
        raise ValueError(
            f"Component {component_name!r} channel {component_idx} outside mask store channel count "
            f"{int(mask_store.n_channels)}."
        )
    if not _component_available(refined_group, component_idx):
        raise ValueError(
            f"Component {component_name!r} is marked unavailable in available_channels."
        )

    component_group = refined_group.require_group("components").require_group(
        component_name
    )
    updated_at = str(updated_at_utc or _utc_now())
    source_label_schema = refined_group.attrs.get("label_schema_id")
    refined_path = _group_source_path(refined_group)
    source_mask_run = str(
        refined_group.attrs.get("run_name") or refined_path.rstrip("/").split("/")[-1]
    )
    summaries: list[ComponentContourRowUpdateSummary] = []
    for row_index in row_indices:
        row_idx = int(row_index)
        mask = mask_store.read_dense(rows=row_idx, channels=component_idx)[0, 0]
        summaries.append(
            write_component_contour_row(
                component_group,
                row_index=row_idx,
                mask=mask,
                roi_count=roi_count,
                component=component_name,
                reason=reason,
                updated_at_utc=updated_at,
                chunk_rois=chunk_rois,
                source_mask_run=source_mask_run,
                source_mask_label_schema_id=str(source_label_schema or ""),
                min_points=min_points,
            )
        )
    return summaries


def build_component_contours_from_masks(
    refined_group: zarr.Group,
    component: str,
    *,
    min_points: int = 2,
    read_chunk_size: int = 256,
    rows: Sequence[int] | None = None,
    existing: Sequence[np.ndarray | None] | None = None,
) -> tuple[list[np.ndarray | None], ComponentContourSummary]:
    """Extract largest external contours for one refined mask component.

    With ``rows`` and ``existing`` (the stored contours), only those rows are
    re-extracted; the others are taken from ``existing``.
    """

    label_map = _label_index_map(refined_group)
    if component not in label_map:
        return [], ComponentContourSummary(
            component=component,
            status="missing_label",
            roi_count=0,
            reason="label absent",
        )
    try:
        mask_store = open_mask_store(
            refined_group, source_path=_group_source_path(refined_group), prefer="dense"
        )
    except MaskStoreError:
        return [], ComponentContourSummary(
            component=component,
            status="missing_mask_store",
            roi_count=0,
            reason="neither masks_roi nor mask_rle storage is available",
        )
    roi_count = int(mask_store.n_rows)
    channel_count = int(mask_store.n_channels)
    component_idx = int(label_map[component])
    if component_idx < 0 or component_idx >= channel_count:
        return [], ComponentContourSummary(
            component=component,
            status="shape_mismatch",
            roi_count=roi_count,
            reason=f"component channel {component_idx} outside mask store channel count {channel_count}",
        )
    if not _component_available(refined_group, component_idx):
        return [], ComponentContourSummary(
            component=component,
            status="unavailable",
            roi_count=roi_count,
            reason="available_channels marks component unavailable",
        )

    chunk_size = max(1, int(read_chunk_size))
    scoped = rows is not None and existing is not None and len(existing) == int(roi_count)
    contours: list[np.ndarray | None] = list(existing) if scoped else [None] * int(roi_count)
    wanted = {int(row) for row in rows} if scoped else None
    for start in range(0, int(roi_count), chunk_size):
        stop = min(int(roi_count), start + chunk_size)
        if wanted is not None and not any(start <= row < stop for row in wanted):
            continue
        masks = mask_store.read_dense(rows=slice(start, stop), channels=component_idx)[
            :, 0
        ]
        for offset, mask in enumerate(masks):
            row_idx = start + int(offset)
            if wanted is not None and row_idx not in wanted:
                continue
            contours[row_idx] = extract_largest_external_contour(mask, min_points=min_points)
    contour_count = sum(1 for contour in contours if contour is not None)
    point_count = sum(int(contour.shape[0]) for contour in contours if contour is not None)
    return contours, ComponentContourSummary(
        component=component,
        status="computed",
        roi_count=roi_count,
        contour_count=contour_count,
        point_count=point_count,
    )


def write_refined_subject_component_contours(
    refined_group: zarr.Group,
    *,
    components: Sequence[str],
    source_mask_run: str | None = None,
    chunk_rois: int = 256,
    min_points: int = 2,
    read_chunk_size: int = 256,
    overwrite: bool = False,
    rows: Sequence[int] | None = None,
) -> list[ComponentContourSummary]:
    """Write component contour caches for selected refined mask components.

    ``rows`` re-extracts only those rows and keeps every other row's stored
    contour (a component without readable stored contours is rebuilt fully);
    the packed arrays are rewritten exactly as a full rebuild writes them.
    """

    try:
        mask_store = open_mask_store(
            refined_group, source_path=_group_source_path(refined_group), prefer="dense"
        )
        roi_count = int(mask_store.n_rows)
    except MaskStoreError:
        roi_count = 0
    source_label_schema = refined_group.attrs.get("label_schema_id")
    summaries: list[ComponentContourSummary] = []
    for component in components:
        component_name = str(component)
        components_group_existing = refined_group.get("components")
        component_group = (
            components_group_existing.get(component_name)
            if isinstance(components_group_existing, zarr.Group)
            else None
        )
        existing_summary = (
            summarize_existing_component_contours(
                component_group, component=component_name, roi_count=roi_count
            )
            if isinstance(component_group, zarr.Group)
            else None
        )
        if existing_summary is not None and not overwrite:
            summaries.append(existing_summary)
            continue
        existing = (
            read_component_contours(component_group, roi_count)
            if rows is not None and isinstance(component_group, zarr.Group)
            else None
        )
        contours, summary = build_component_contours_from_masks(
            refined_group,
            component_name,
            min_points=min_points,
            read_chunk_size=read_chunk_size,
            rows=rows if existing is not None else None,
            existing=existing,
        )
        if summary.status != "computed":
            summaries.append(summary)
            continue
        components_group = refined_group.require_group("components")
        component_group = components_group.require_group(component_name)
        written = write_component_contours(
            component_group,
            contours,
            chunk_rois=chunk_rois,
            component=component_name,
            source_mask_run=source_mask_run,
            source_mask_label_schema_id=str(source_label_schema or ""),
            min_points=min_points,
        )
        summaries.append(written)
    return summaries


def write_refined_subject_sampled_component_contours(
    refined_group: zarr.Group,
    *,
    components: Sequence[str],
    sample_counts: Optional[dict[str, int]] = None,
    source_mask_run: str | None = None,
    row_chunk: int = DEFAULT_SAMPLED_CONTOUR_ROW_CHUNK,
    min_points: int = 2,
    read_chunk_size: int = 256,
    whole_array_shard: bool = False,
) -> list[SampledComponentContourSummary]:
    """Build fixed-K sampled contours directly from authoritative masks."""

    source_label_schema = str(refined_group.attrs.get("label_schema_id") or "")
    resolved_counts = {**DEFAULT_SAMPLED_CONTOUR_COUNTS, **dict(sample_counts or {})}
    summaries: list[SampledComponentContourSummary] = []
    for component in components:
        component_name = str(component)
        sample_count = int(resolved_counts.get(component_name, 64))
        if sample_count <= 0:
            raise ValueError(
                f"Sample count for {component_name!r} must be positive; got {sample_count}."
            )
        contours, contour_summary = build_component_contours_from_masks(
            refined_group,
            component_name,
            min_points=int(min_points),
            read_chunk_size=int(read_chunk_size),
        )
        if contour_summary.status != "computed":
            summaries.append(
                SampledComponentContourSummary(
                    component=component_name,
                    status=contour_summary.status,
                    roi_count=int(contour_summary.roi_count),
                    sample_count=sample_count,
                    row_chunk=max(1, int(row_chunk)),
                    reason=contour_summary.reason,
                )
            )
            continue
        component_group = refined_group.require_group("components").require_group(
            component_name
        )
        summaries.append(
            write_sampled_component_contours(
                component_group,
                contours,
                sample_count=sample_count,
                row_chunk=int(row_chunk),
                component=component_name,
                source_mask_run=source_mask_run,
                source_mask_label_schema_id=source_label_schema,
                min_points=int(min_points),
                whole_array_shard=bool(whole_array_shard),
            )
        )
    return summaries
