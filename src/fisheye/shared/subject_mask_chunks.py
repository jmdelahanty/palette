"""Shared chunk-layout policy for subject-mask stage arrays.

These arrays are usually accessed and edited one ROI at a time, not as tiled
sub-regions of the ROI. Favor full-spatial ROI chunks with modest row depth so
incremental writes remain practical while file counts stay bounded.
"""

from __future__ import annotations

SUBJECT_MASK_STORAGE_ROW_CHUNK = 16
DEFAULT_MASK_PROBS_SHARD_ROIS = 2048
# Raw probability layout policies accepted by inference and its launchers.
# ``published_core_layout_v1`` (owned by fisheye.shared.zarr.subject_mask_storage)
# takes no chunk/shard numbers; the explicit policy keeps the row arguments.
MASK_PROBS_LAYOUT_EXPLICIT = "explicit_chunk_shard_rows_v1"
MASK_PROBS_LAYOUT_PUBLISHED = "published_core_layout_v1"
# Refined dense-mask (finalizer) layout policies. The explicit policy keeps the
# --dense-mask-row-chunk argument (historical drafts); the published policy
# takes every chunk/shard number of the publishable refined arrays from
# fisheye.shared.zarr.subject_mask_storage and divides workers on its shards.
REFINED_MASKS_LAYOUT_EXPLICIT = "explicit_dense_row_chunk_v1"
REFINED_MASKS_LAYOUT_PUBLISHED = "published_core_layout_v1"
REFINED_SUBJECT_MASK_STORAGE_ROW_CHUNK = 128
REFINED_SUBJECT_MASK_BITPACKED_ROW_CHUNK = 512
REFINED_SUBJECT_MASK_BITPACKED_COMPONENT_CHUNK = 4
SUBJECT_MASK_METRIC_ROW_CHUNK = 256
REFINED_SUBJECT_MASK_DASK_CHUNK_ALIGNMENT = "refined_subject_mask_metric_row_chunk"


def whole_array_row_shards(
    chunks: tuple[int, ...] | list[int], total_rows: int
) -> tuple[int, ...]:
    """Return a shard shape that holds every row of a row-chunked array.

    The inner chunks (the read and edit unit) are unchanged; the array is
    stored as one shard object instead of one file per row chunk. A
    whole-array write encodes it once. A later row edit re-encodes the touched
    inner chunk and rewrites that one object, so concurrent writers must not
    share such an array.
    """

    inner = tuple(int(value) for value in chunks)
    if not inner or inner[0] <= 0:
        raise ValueError(f"chunks must have a positive row chunk; got {chunks!r}.")
    rows = max(1, int(total_rows))
    outer_rows = ((rows + inner[0] - 1) // inner[0]) * inner[0]
    return (int(outer_rows), *inner[1:])


def _clamp_positive_chunk(preferred: int, total: int) -> int:
    if preferred <= 0:
        raise ValueError("preferred chunk size must be positive.")
    if total <= 0:
        return 1
    return max(1, min(int(preferred), int(total)))


def subject_mask_storage_chunks(total_rows: int, height: int, width: int) -> tuple[int, int, int, int]:
    """Return canonical chunks for dense subject-mask ROI arrays."""
    return (
        _clamp_positive_chunk(SUBJECT_MASK_STORAGE_ROW_CHUNK, total_rows),
        1,
        max(1, int(height)),
        max(1, int(width)),
    )


def refined_subject_mask_storage_row_chunk(total_rows: int, row_chunk: int | None = None) -> int:
    """Return the row chunk depth for dense refined-subject-mask ROI arrays."""
    preferred = REFINED_SUBJECT_MASK_STORAGE_ROW_CHUNK if row_chunk is None else int(row_chunk)
    return _clamp_positive_chunk(preferred, total_rows)


def subject_mask_metric_row_chunk(total_rows: int) -> int:
    """Return canonical row chunk depth for subject-mask metric arrays."""
    return _clamp_positive_chunk(SUBJECT_MASK_METRIC_ROW_CHUNK, total_rows)


def refined_subject_mask_storage_chunks(
    total_rows: int,
    height: int,
    width: int,
    row_chunk: int | None = None,
) -> tuple[int, int, int, int]:
    """Return canonical chunks for dense refined-subject-mask ROI arrays.

    Refined runs use a component-separated, full-spatial dense layout. The
    default row chunk is larger than raw probability-stage masks because modern
    refined masks are the editable authority surface and are commonly read by
    whole component/row blocks.
    """
    return (
        refined_subject_mask_storage_row_chunk(total_rows, row_chunk),
        1,
        max(1, int(height)),
        max(1, int(width)),
    )


def refined_subject_mask_bitpacked_chunks(
    total_rows: int,
    channel_count: int,
    height: int,
    width: int,
    *,
    row_chunk: int | None = None,
    channel_chunk: int | None = None,
) -> tuple[int, int, int, int]:
    """Return canonical chunks for the derived bitpacked refined-mask cache."""

    preferred_rows = REFINED_SUBJECT_MASK_BITPACKED_ROW_CHUNK if row_chunk is None else int(row_chunk)
    preferred_channels = (
        REFINED_SUBJECT_MASK_BITPACKED_COMPONENT_CHUNK if channel_chunk is None else int(channel_chunk)
    )
    packed_width = (max(1, int(width)) + 7) // 8
    return (
        _clamp_positive_chunk(preferred_rows, total_rows),
        _clamp_positive_chunk(preferred_channels, channel_count),
        max(1, int(height)),
        max(1, int(packed_width)),
    )


def refined_subject_mask_metric_row_chunk(total_rows: int) -> int:
    """Return canonical row chunk depth for refined-subject-mask metric arrays."""
    return subject_mask_metric_row_chunk(total_rows)


def refined_subject_mask_dask_worker_row_chunk(total_rows: int, requested_chunk_size: int) -> int:
    """Return a worker chunk size that cannot split refined-subject metric chunks.

    Refined-subject analysis workers commonly update multiple row-aligned metric
    arrays. Those arrays use ``refined_subject_mask_metric_row_chunk`` on the
    first axis, so Dask worker ranges must be at least one metric chunk and, for
    larger requests, an integer multiple of that physical chunk size.
    """

    requested = max(1, int(requested_chunk_size))
    metric_chunk = refined_subject_mask_metric_row_chunk(total_rows)
    if requested <= metric_chunk:
        return int(metric_chunk)
    return int(((requested + metric_chunk - 1) // metric_chunk) * metric_chunk)
