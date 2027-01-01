"""Seed versioned ROI annotations from reviewed native masks and a named head source.

The source archive and its selectors remain intact. Outputs are independent,
selector-ineligible annotation snapshots using the same tail geometry and editor
as recovered datasets, with native frame/crop identities explicitly preserved.

The three head points (swim_bladder, eye_left, eye_right) that orient the tail
come from the head source the caller names; there is no fallback between them:

- ``keypoints`` (default): a manually approved ``refined_keypoints_runs`` run.
  Its head, snout and fin landmarks are carried by name.
- ``masks``: the pixel centroids of the approved mask run's own
  ``swim_bladder``, ``eye_left`` and ``eye_right`` channels. No keypoint run is
  read; the snout tip is mask-derived and fins start missing.

The point layout is the caller's choice too (``--pose-schema``): the 19-point
``head_tail11_fins_v2`` (default), or the 15-point ``head_tail11_v1``, which
has no pectoral fin points (keypoint runs ``head_tail11_seed_<version>`` and
``head_tail11_edit_<version>``). Both head sources work with both layouts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import zarr

from fisheye.shared.keypoint_motion_authority import (
    keypoint_source_crop_run_from_attributes,
)
from fisheye.shared.recovered_training_review_contract import (
    NATIVE_HEAD_SOURCE_KEYPOINTS,
    NATIVE_HEAD_SOURCE_MASKS,
    NATIVE_HEAD_SOURCES,
    checked_native_head_source,
)
from fisheye.shared.zarr_helpers import (
    archive_metadata_publication_lock,
    consolidate_metadata_capture_expected_warnings,
)
from fisheye.shared.roi_pixel_contract import CropRunDeclaredStateRefusal
from fisheye.shared.subject_mask_seed_validity import (
    MARKED_ABSENT_RULE,
    SeedValidityError,
    marked_absent_matrix,
    refined_run_row_validity,
    refined_run_rows_excluded_for_unnamed_crop_pixels,
    validity_export_rule,
)
from fisheye.shared.zarr_run_completion import is_run_complete
from fisheye.training.mask_tail_keypoints import (
    NO_FINS_SCHEMA_NAME,
    SCHEMA_NAME,
    layout_snout_index,
    recipe_for_schema,
    supervised_mask_pixels,
    unsupervised_derivation_blocks,
    CONTINUOUS_PIXEL_EDGE_POINTS,
    MASK_HEAD_POINT_METHOD,
    checked_point_convention,
    mask_centroid_head_points,
)
from fisheye.training.recover_merged_training_recording import _sha256_array
from fisheye.training.recover_merged_subject_masks import (
    publish_review_payload,
    review_tasks,
    validate_initial_payload,
)
from fisheye.training.recovered_mask_review_payload import (
    build_review_payload,
    refuse_other_layout_version,
    run_paths,
)
from fisheye.training.recovered_subject_mask_source import use_refined_mask_snapshot

MAX_SOURCE_BYTES = 512 * 1024 * 1024
HEAD_LABELS = ("swim_bladder", "eye_left", "eye_right")
# Point layouts a native version can be generated in; the first is the default.
NATIVE_POSE_SCHEMAS = (SCHEMA_NAME, NO_FINS_SCHEMA_NAME)


def checked_native_pose_schema(value):
    """``value`` if it names a native point layout; refuse anything else."""
    if value not in NATIVE_POSE_SCHEMAS:
        raise ValueError(
            f"Unknown native pose schema {value!r}; expected one of "
            + ", ".join(repr(name) for name in NATIVE_POSE_SCHEMAS)
        )
    return value


def _approved(value):
    return isinstance(value, dict) and all(
        value.get(k) == v
        for k, v in (
            ("state", "approved"),
            ("method", "manual"),
            ("intended_use", "training"),
        )
    )


# Crop runs written for detection-review training stores (the training-store
# chain's crop providers) carry no ``detection_source``. They bind their
# refined detection review run (``source_refined_detect_run``) and its row ids
# (``source_refined_row_ids``). There the legacy code follows from the review
# row's source kind exactly as the detection review backend derives it
# (tune/detect_review_backend.py and tune/detect_review.py): 1 for an
# interpolated row, 0 for every other kind.
DETECTION_SOURCE_FROM_SOURCE_KIND_RULE = "refined_detect_source_kind_interpolated_is_1_else_0_v1"
# A mask run made from a promptable mask seed (PR #631) records per-row,
# per-component seed validity; an empty, unedited seed row is not supervision.
# This applies the seed contract's export rule (``seed_valid | edit_applied``)
# through fisheye.shared.subject_mask_seed_validity.refined_run_row_validity.
SEED_VALIDITY_ATTR = "seed_validity"
SEED_SUPERVISION_RULE = "supervised_where_seed_valid_or_edit_applied"


def _bool_matrix_sha256(values):
    import hashlib

    data = np.ascontiguousarray(np.asarray(values, dtype=bool))
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(v) for v in data.shape)).encode("ascii") + b"\0")
    digest.update(data.tobytes(order="C"))
    return digest.hexdigest()


def _crop_detection_source(root, crop, mask_ids):
    """Legacy detection codes of the snapshot rows, and how they were obtained.

    Returns ``(codes, None)`` for a crop run that stores ``detection_source``
    (read exactly as before), and ``(codes, record)`` when the codes are
    derived from the bound review run under
    ``DETECTION_SOURCE_FROM_SOURCE_KIND_RULE``. Anything else is refused.
    """
    if "detection_source" in crop:
        return np.asarray(crop["detection_source"].oindex[mask_ids]), None
    review_run = crop.attrs.get("source_refined_detect_run")
    path = f"refined_detect_runs/{review_run}/instances" if review_run else None
    if (
        not review_run
        or "source_refined_row_ids" not in crop
        or path not in root
        or "source_kind_codes" not in root[path]
        or "refined_row_ids" not in root[path]
    ):
        raise ValueError(
            "The crop run has no detection_source and binds no refined detection "
            "review rows (source_refined_detect_run, source_refined_row_ids, "
            "source_kind_codes) to derive it from"
        )
    instances = root[path]
    code_map = dict(instances.attrs.get("source_kind_code_map") or {})
    if "interpolated" not in code_map:
        raise ValueError(f"{path} declares no source_kind_code_map with 'interpolated'")
    review_rows = np.asarray(instances["refined_row_ids"][:], dtype=np.int64)
    kinds = np.asarray(instances["source_kind_codes"][:])
    if review_rows.shape != kinds.shape or len(np.unique(review_rows)) != len(review_rows):
        raise ValueError(f"{path} row ids are not unique, one per source kind")
    lookup = {int(row): i for i, row in enumerate(review_rows)}
    wanted = np.asarray(crop["source_refined_row_ids"].oindex[mask_ids], dtype=np.int64)
    if any(int(row) not in lookup for row in wanted):
        raise ValueError(f"A crop row names a review row that {path} does not hold")
    row_kinds = kinds[[lookup[int(row)] for row in wanted]]
    codes = (row_kinds == int(code_map["interpolated"])).astype(np.int8)
    record = {
        "rule": DETECTION_SOURCE_FROM_SOURCE_KIND_RULE,
        "refined_detect_instances": path,
        "source_kind_code_map": code_map,
        "row_source_kind_codes_sha256": _sha256_array(row_kinds),
    }
    return codes, record


# Explicit option (``--keep-partially-supervised-rows``): a row with an
# unsupervised mask component stays in the version. Its supervision is recorded
# in the snapshot's ``target_valid_channels``; the points that would be derived
# from an unsupervised component start missing with a reason, as pectoral fins
# and failed tails do. The binding's ``partial_supervision`` lists them.
# Without the option such rows refuse the version.
PARTIAL_SUPERVISION_RULE = "keep_rows_mark_unsupervised_mask_components_v1"
PARTIAL_SUPERVISION_OPTION = "keep_partially_supervised_rows"
_PARTIAL_HINT = (
    " (pass --keep-partially-supervised-rows to keep these rows with the points "
    "that need those components missing)"
)


def _seed_supervision_validity(mask, labels, n):
    """Step 1: the run's rows x components supervision from the shared seed rule.

    ``None`` for a run with no seed validity and no seed in its provenance.
    A seeded run whose validity is missing or inconsistent is refused here
    (``fisheye.shared.subject_mask_seed_validity.refined_run_row_validity``,
    which also follows ``upstream_component_provenance``, so an assembled run
    whose validity was stripped is refused).

    The same call refuses a run whose crop run the crop pixel reader refuses
    (an acquisition-hybrid crop run, or the crop run of a v4 seed): the rows
    cut from the full frame cannot be told from the others. That refusal is
    about the crop run and is raised for a run that was never seeded too, so
    it is reported as what it is and not as missing seed validity. It is
    known by its cause, the reader's ``CropRunDeclaredStateRefusal``.
    """
    try:
        valid = refined_run_row_validity(mask, None, list(labels))
    except SeedValidityError as exc:
        if isinstance(exc.__cause__, CropRunDeclaredStateRefusal):
            raise ValueError(
                "The pixel naming of the mask run's crop run cannot be judged, so the rows "
                "whose crop pixels have no named format cannot be told from the others and "
                f"no version is made from this run until the crop run's metadata is repaired ({exc})"
            ) from exc
        raise ValueError(
            "The mask run was made from a mask seed but carries no valid seed "
            f"validity, so its empty seed rows cannot be told from reviewed ones ({exc})"
        ) from exc
    if valid is not None and valid.shape != (n, len(labels)):
        raise ValueError("Seed validity and edit arrays do not match the mask rows")
    return valid


def _refuse_incomplete_supervision(supervised, labels, excluded=None):
    """Step 2: refuse a run that leaves any row unsupervised, saying why.

    ``excluded`` is the run's ``UnnamedCropRowExclusion``. A row it excludes
    is unsupervised because its crop pixels have no named format, whether or
    not the run was ever seeded; any other unsupervised row is a seed row the
    model left empty and nobody drew. Each kind is named for what it is.
    """
    if supervised.all():
        return
    reasons = []
    unnamed = np.zeros(supervised.shape[0], dtype=bool)
    if excluded is not None and excluded.excluded_row_count:
        unnamed = np.asarray(excluded.excluded_rows, dtype=bool)
        rows = [int(r) for r in np.flatnonzero(unnamed)]
        by_reason = ", ".join(f"{name}: {count}" for name, count in sorted(excluded.excluded_row_reasons.items()))
        reasons.append(
            f"{len(rows)} of {supervised.shape[0]} rows (first rows {rows[:10]}) lie on crop rows whose "
            f"pixels have no named format (crop run {excluded.crop_run}; {by_reason}), so nothing on them "
            "is supervised, whatever was drawn"
        )
    missing = {
        str(labels[c]): [int(r) for r in np.flatnonzero(~supervised[:, c] & ~unnamed)][:10]
        for c in range(len(labels))
        if not (supervised[:, c] | unnamed).all()
    }
    if missing:
        reasons.append(
            "these seed rows were "
            "left empty by the model and nobody drew and applied them "
            f"(component: first rows) {missing}"
        )
    raise ValueError("Partially supervised mask rows are not accepted: " + "; ".join(reasons) + _PARTIAL_HINT)


def _mask_supervision(mask, labels, n, *, keep_partial=False):
    """Per-row, per-channel supervision of the mask snapshot, and its record.

    A run without seed validity keeps today's rule: ``target_valid_channels``
    when present, else every row supervised, with no record. A run made from
    a promptable mask seed is supervised where ``seed_valid | edit_applied``
    (the shared rule of ``fisheye.shared.subject_mask_seed_validity``); one
    that came from a seed but carries no valid validity is refused. With
    ``keep_partial`` an incompletely supervised run is returned, not refused.
    """
    supervised = _seed_supervision_validity(mask, labels, n)
    if supervised is None:
        target_valid = np.ones((n, len(labels)), bool)
        if "target_valid_channels" in mask:
            target_valid = np.asarray(mask["target_valid_channels"][:], dtype=bool)
            if target_valid.shape != (n, len(labels)):
                raise ValueError("Partially supervised mask rows are not accepted")
            if not target_valid.all() and not keep_partial:
                raise ValueError(
                    "Partially supervised mask rows are not accepted" + _PARTIAL_HINT
                )
        return target_valid, None
    # Rows the crop run excludes for unnamed pixels (refined_run_row_validity
    # above already left them out). Recorded only where there are any, so a
    # run without such rows keeps the record it always had.
    excluded = refined_run_rows_excluded_for_unnamed_crop_pixels(mask, None)
    if not keep_partial:
        _refuse_incomplete_supervision(supervised, labels, excluded)
    record = mask.attrs.get(SEED_VALIDITY_ATTR)
    if record is None:
        # No seed validity: the run is restricted by its crop rows alone.
        return supervised, {
            "rule": validity_export_rule(None, excluded, seed_validity=False),
            "rows_excluded_for_unnamed_crop_pixels": excluded.record(),
        }
    seed_valid = np.asarray(mask["seed_valid"][:], dtype=bool)
    edited = np.asarray(mask["edit_applied"][:], dtype=bool)
    supervision = {
        "rule": SEED_SUPERVISION_RULE,
        "seed_validity": dict(record),
        "seed_valid_sha256": _bool_matrix_sha256(seed_valid),
        "edit_applied_sha256": _bool_matrix_sha256(edited),
    }
    # A run that holds an absent mark is supervised by the rule with marks
    # (refined_run_row_validity above already applied it); its record says so.
    # A run without a mark keeps the record it always had.
    marked = marked_absent_matrix(
        mask, stage_group="refined_subject_masks_runs", mask_labels=list(labels), rows=n,
        label=str(getattr(mask, "path", "") or "mask run"),
    )
    if marked is not None:
        supervision["rule"] = MARKED_ABSENT_RULE
        supervision["marked_absent_sha256"] = _bool_matrix_sha256(marked)
    if excluded.excluded_row_count:
        supervision["rule"] = validity_export_rule(marked, excluded)
        supervision["rows_excluded_for_unnamed_crop_pixels"] = excluded.record()
    return supervised, supervision


def _partial_supervision(
    supervised, labels, row_crop_ids, row_frames, *, head_source, pose_schema=SCHEMA_NAME
):
    """The ``partial_supervision`` record: per affected row, what is unsupervised
    and which points are therefore not derived from the masks.

    The rule is the one ``build_review_payload`` applies
    (``unsupervised_derivation_blocks``): with mask-sourced heads a head point
    needs its own component, and the tail and snout need the body frame (all
    three head components) plus ``subject_body`` (and ``swim_bladder`` for the
    tail); with keypoint heads the tail needs ``subject_body`` and
    ``swim_bladder`` and the snout ``subject_body``.
    """
    from fisheye.utils.extend_keypoint_skeleton import _schema_to_attr_payload

    _, schema = _schema_to_attr_payload(pose_schema)
    names = schema["keypoint_labels"]
    snout_index = layout_snout_index(pose_schema)
    rows = []
    not_derived = 0
    for row in np.flatnonzero(~np.asarray(supervised, bool).all(axis=1)):
        missing = {str(labels[c]) for c in np.flatnonzero(~supervised[row])}
        head_blocked, tail_blocked, snout_blocked = unsupervised_derivation_blocks(
            missing, head_source=head_source
        )
        points = (
            [names[i] for i, label in enumerate(HEAD_LABELS) if label in head_blocked]
            + (list(names[3:14]) if tail_blocked else [])
            + ([names[snout_index]] if snout_blocked else [])
        )
        not_derived += len(points)
        rows.append(
            {
                "mask_row": int(row),
                "source_crop_row_id": int(row_crop_ids[row]),
                "frame_index": int(row_frames[row]),
                "unsupervised_components": sorted(missing, key=list(labels).index),
                "points_not_derived": points,
            }
        )
    return {
        "rule": PARTIAL_SUPERVISION_RULE,
        "option": PARTIAL_SUPERVISION_OPTION,
        "row_count": int(len(supervised)),
        "affected_row_count": len(rows),
        "points_not_derived_count": not_derived,
        "rows": rows,
    }


def _row_ids(group, crop_frames):
    ids = np.asarray(group["source_crop_row_ids"][:])
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or len(np.unique(ids)) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= len(crop_frames))
        or not np.array_equal(group["frame_indices"][:], crop_frames[ids])
    ):
        raise ValueError("Invalid or conflicting source crop row/frame identities")
    return ids.astype(np.int64)


def read_native_source(
    archive, *, mask_run, keypoint_run=None, head_source=NATIVE_HEAD_SOURCE_KEYPOINTS,
    keep_partially_supervised_rows=False, pose_schema=SCHEMA_NAME,
):
    """Snapshot one native source; ``head_source`` names where head points come from.

    ``keypoints`` requires ``keypoint_run`` and reads it exactly as before this
    option existed. ``masks`` refuses a ``keypoint_run`` and reads none.
    ``keep_partially_supervised_rows`` keeps rows with an unsupervised mask
    component (recorded in ``target_valid_channels`` and the binding).
    ``pose_schema`` is the layout whose point names the partial-supervision
    record lists; nothing else read here depends on it.
    """
    checked_native_head_source(head_source)
    checked_native_pose_schema(pose_schema)
    if head_source == NATIVE_HEAD_SOURCE_MASKS:
        if keypoint_run is not None:
            raise ValueError(
                "Head source 'masks' reads no keypoint run; do not name one"
            )
        return _read_native_mask_head_source(
            archive, mask_run=mask_run, keep_partial=keep_partially_supervised_rows,
            pose_schema=pose_schema,
        )
    # The native archive contains mutable reviewed labels; consolidated metadata
    # must not hide new groups or current review attrs while taking the snapshot.
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    if root.attrs.get("zarr_purpose") != "training" or not root.attrs.get(
        "recording_id"
    ):
        raise ValueError(
            "A native training archive with recording identity is required"
        )
    for name in (mask_run, keypoint_run):
        if not name or name.startswith(".") or "/" in name:
            raise ValueError("Exact non-hidden run names are required")
    mask = root[f"refined_subject_masks_runs/{mask_run}"]
    if f"refined_keypoints_runs/{keypoint_run}" not in root:
        raise ValueError(
            f"Head source 'keypoints' needs refined_keypoints_runs/{keypoint_run}, "
            "which this archive does not have"
        )
    pose = root[f"refined_keypoints_runs/{keypoint_run}"]
    crop_run = keypoint_source_crop_run_from_attributes(mask.attrs)
    if keypoint_source_crop_run_from_attributes(pose.attrs) != crop_run:
        raise ValueError("Masks and keypoints must bind the same source crop run")
    crop = root[f"crop_runs/{crop_run}"]
    labels = tuple(mask.attrs.get("mask_labels", []))
    point_labels = list(pose.attrs.get("keypoint_labels", []))
    reviews = mask.attrs.get("component_review_statuses", {})
    if (
        not {"subject_body", "swim_bladder"}.issubset(labels)
        or len(set(labels)) != len(labels)
        or not mask.attrs.get("label_schema_id")
        or any(not _approved(reviews.get(name)) for name in labels)
        or not _approved(pose.attrs.get("keypoint_review_status"))
        or not all(is_run_complete(g, legacy_default=False) for g in (mask, pose))
    ):
        raise ValueError(
            "Complete, manually approved training masks and keypoints are required"
        )
    if not set(HEAD_LABELS).issubset(point_labels) or len(set(point_labels)) != len(
        point_labels
    ):
        raise ValueError(
            "Unique named keypoints including all three head landmarks are required"
        )
    frames = np.asarray(crop["frame_indices"][:])
    mask_ids, pose_ids = (_row_ids(g, frames) for g in (mask, pose))
    lookup = {int(row): i for i, row in enumerate(pose_ids)}
    if any(int(row) not in lookup for row in mask_ids):
        raise ValueError("A mask crop row has no matching keypoint row")
    pose_rows = np.array([lookup[int(row)] for row in mask_ids], np.int64)
    n = len(mask_ids)
    images, masks, points = crop["roi_images"], mask["masks_roi"], pose["keypoints_roi"]
    if (
        images.ndim != 3
        or images.dtype != np.uint8
        or images.shape[0] != len(frames)
        or masks.shape != (n, len(labels), *images.shape[1:])
        or masks.dtype != np.uint8
        or points.shape != (len(pose_ids), len(point_labels), 2)
        or points.dtype.kind != "f"
    ):
        raise ValueError(
            "Dense masks, grayscale images, and named keypoint axes disagree"
        )
    size = n * (
        np.prod(images.shape[1:])
        + np.prod(masks.shape[1:])
        + np.prod(points.shape[1:]) * points.dtype.itemsize
    )
    if size > MAX_SOURCE_BYTES:
        raise ValueError(
            "Native snapshot exceeds the bounded 512 MiB source payload limit"
        )
    mask_values = np.asarray(masks[:])
    if np.any(mask_values > 1):
        raise ValueError("Native multilabel masks must contain only binary 0/1 pixels")
    available = np.asarray(mask["available_channels"][:], dtype=bool)
    if available.shape != (len(labels),) or not available.all():
        raise ValueError("Every declared mask channel must be available")
    target_valid, supervision = _mask_supervision(
        mask, labels, n, keep_partial=keep_partially_supervised_rows
    )
    partial = (
        _partial_supervision(
            target_valid, labels, mask_ids, frames[mask_ids],
            head_source=NATIVE_HEAD_SOURCE_KEYPOINTS, pose_schema=pose_schema,
        )
        if keep_partially_supervised_rows
        else None
    )
    detection_source, detection_derivation = _crop_detection_source(root, crop, mask_ids)
    source_points = np.asarray(points.oindex[pose_rows])
    arrays = {
        "roi_images": np.asarray(images.oindex[mask_ids]),
        "masks_roi": mask_values,
        "head_keypoints_roi": source_points[
            :, [point_labels.index(name) for name in HEAD_LABELS]
        ],
        "source_keypoints_roi": source_points,
        "source_pose_local_row": pose_rows,
        "source_training_crop_row_ids": mask_ids,
        "frame_indices": frames[mask_ids],
        "source_bbox_norm_coords": np.asarray(
            crop["bbox_norm_coords"].oindex[mask_ids]
        ),
        "target_valid_channels": target_valid,
        "detection_source": detection_source,
    }
    if arrays["source_bbox_norm_coords"].shape != (n, 4) or arrays[
        "detection_source"
    ].shape != (n,):
        raise ValueError("Native crop metadata axes disagree")
    if "roi_coordinates_full" in crop:
        arrays["source_roi_coordinates_full"] = np.asarray(
            crop["roi_coordinates_full"].oindex[mask_ids]
        )
        if arrays["source_roi_coordinates_full"].shape != (n, 2):
            raise ValueError("Native crop origins must have one xy pair per row")
    binding = {
        "source_kind": "native_reviewed_training_masks_v1",
        "source_archive": str(Path(archive).resolve()),
        "source_metadata_mode": "unconsolidated_mutable_snapshot",
        "recording_id": root.attrs["recording_id"],
        "mask_run": mask_run,
        "keypoint_run": keypoint_run,
        "crop_run": crop_run,
        "mask_run_attrs": dict(mask.attrs),
        "keypoint_run_attrs": dict(pose.attrs),
        "crop_run_attrs": dict(crop.attrs),
        "source_keypoint_labels": point_labels,
        "source_array_sha256": {
            name: _sha256_array(value) for name, value in arrays.items()
        },
        "historical_edit_records": "source_run_retained; no invented per-point edit history",
        "coordinate_projection": "identity_roi_copy; sensor origins retained only as sealed source lineage",
    }
    # Only present when they applied: bindings of crop runs that store
    # detection_source and of masks without seed validity are unchanged.
    if detection_derivation is not None:
        binding["detection_source_derivation"] = detection_derivation
    if supervision is not None:
        binding["mask_supervision"] = supervision
    if partial is not None:
        binding["partial_supervision"] = partial
    return arrays, labels, binding


def _read_native_mask_head_source(
    archive, *, mask_run, keep_partial=False, pose_schema=SCHEMA_NAME
):
    """Snapshot approved masks; head points are their head-channel centroids.

    Every requirement of the keypoint-sourced reader that concerns the masks
    holds here too: a complete run, every component manually approved for
    training, binary pixels, every channel available and no partially
    supervised rows. The run must also carry ``eye_left`` and ``eye_right``.
    """
    root = zarr.open_group(str(archive), mode="r", use_consolidated=False)
    if root.attrs.get("zarr_purpose") != "training" or not root.attrs.get(
        "recording_id"
    ):
        raise ValueError(
            "A native training archive with recording identity is required"
        )
    if not mask_run or mask_run.startswith(".") or "/" in mask_run:
        raise ValueError("Exact non-hidden run names are required")
    mask = root[f"refined_subject_masks_runs/{mask_run}"]
    crop_run = keypoint_source_crop_run_from_attributes(mask.attrs)
    crop = root[f"crop_runs/{crop_run}"]
    labels = tuple(mask.attrs.get("mask_labels", []))
    reviews = mask.attrs.get("component_review_statuses", {})
    if (
        not {"subject_body", "swim_bladder"}.issubset(labels)
        or len(set(labels)) != len(labels)
        or not mask.attrs.get("label_schema_id")
        or any(not _approved(reviews.get(name)) for name in labels)
        or not is_run_complete(mask, legacy_default=False)
    ):
        raise ValueError("Complete, manually approved training masks are required")
    missing = [name for name in HEAD_LABELS if name not in labels]
    if missing:
        raise ValueError(
            "Head source 'masks' needs mask channels "
            + ", ".join(HEAD_LABELS)
            + f"; mask run {mask_run!r} lacks "
            + ", ".join(missing)
        )
    frames = np.asarray(crop["frame_indices"][:])
    mask_ids = _row_ids(mask, frames)
    n = len(mask_ids)
    images, masks = crop["roi_images"], mask["masks_roi"]
    if (
        images.ndim != 3
        or images.dtype != np.uint8
        or images.shape[0] != len(frames)
        or masks.shape != (n, len(labels), *images.shape[1:])
        or masks.dtype != np.uint8
    ):
        raise ValueError("Dense masks and grayscale images disagree")
    size = n * (
        np.prod(images.shape[1:])
        + np.prod(masks.shape[1:])
        + len(HEAD_LABELS) * 2 * np.dtype(np.float32).itemsize
    )
    if size > MAX_SOURCE_BYTES:
        raise ValueError(
            "Native snapshot exceeds the bounded 512 MiB source payload limit"
        )
    mask_values = np.asarray(masks[:])
    if np.any(mask_values > 1):
        raise ValueError("Native multilabel masks must contain only binary 0/1 pixels")
    available = np.asarray(mask["available_channels"][:], dtype=bool)
    if available.shape != (len(labels),) or not available.all():
        raise ValueError("Every declared mask channel must be available")
    target_valid, supervision = _mask_supervision(mask, labels, n, keep_partial=keep_partial)
    partial = (
        _partial_supervision(
            target_valid, labels, mask_ids, frames[mask_ids],
            head_source=NATIVE_HEAD_SOURCE_MASKS, pose_schema=pose_schema,
        )
        if keep_partial
        else None
    )
    detection_source, detection_derivation = _crop_detection_source(root, crop, mask_ids)
    arrays = {
        "roi_images": np.asarray(images.oindex[mask_ids]),
        "masks_roi": mask_values,
        # Never from an unsupervised channel's pixels, even stray ones.
        "head_keypoints_roi": mask_centroid_head_points(
            supervised_mask_pixels(mask_values, target_valid), labels
        ),
        "source_training_crop_row_ids": mask_ids,
        "frame_indices": frames[mask_ids],
        "source_bbox_norm_coords": np.asarray(
            crop["bbox_norm_coords"].oindex[mask_ids]
        ),
        "target_valid_channels": target_valid,
        "detection_source": detection_source,
    }
    if arrays["source_bbox_norm_coords"].shape != (n, 4) or arrays[
        "detection_source"
    ].shape != (n,):
        raise ValueError("Native crop metadata axes disagree")
    if "roi_coordinates_full" in crop:
        arrays["source_roi_coordinates_full"] = np.asarray(
            crop["roi_coordinates_full"].oindex[mask_ids]
        )
        if arrays["source_roi_coordinates_full"].shape != (n, 2):
            raise ValueError("Native crop origins must have one xy pair per row")
    binding = {
        "source_kind": "native_reviewed_training_masks_v1",
        "source_archive": str(Path(archive).resolve()),
        "source_metadata_mode": "unconsolidated_mutable_snapshot",
        "recording_id": root.attrs["recording_id"],
        # No keypoint run is read, so none is named.
        "head_source": NATIVE_HEAD_SOURCE_MASKS,
        "head_point_method": MASK_HEAD_POINT_METHOD,
        "head_point_labels": list(HEAD_LABELS),
        "mask_run": mask_run,
        "crop_run": crop_run,
        "mask_run_attrs": dict(mask.attrs),
        "crop_run_attrs": dict(crop.attrs),
        "source_array_sha256": {
            name: _sha256_array(value) for name, value in arrays.items()
        },
        "historical_edit_records": "source_run_retained; no invented per-point edit history",
        "coordinate_projection": "identity_roi_copy; sensor origins retained only as sealed source lineage",
    }
    # Only present when they applied: bindings of crop runs that store
    # detection_source and of masks without seed validity are unchanged.
    if detection_derivation is not None:
        binding["detection_source_derivation"] = detection_derivation
    if supervision is not None:
        binding["mask_supervision"] = supervision
    if partial is not None:
        binding["partial_supervision"] = partial
    return arrays, labels, binding


def generate_native_mask_review(
    *,
    archive,
    mask_run,
    keypoint_run=None,
    version,
    head_source=NATIVE_HEAD_SOURCE_KEYPOINTS,
    apply=False,
    scratch_root=Path("/tmp"),
    refined_mask_run=None,
    point_convention=CONTINUOUS_PIXEL_EDGE_POINTS,
    keep_partially_supervised_rows=False,
    pose_schema=SCHEMA_NAME,
):
    """Plan, or with ``apply`` publish, one native annotation version.

    ``pose_schema`` names the point layout: ``head_tail11_fins_v2`` (19
    points, the default) or ``head_tail11_v1`` (15 points: the same points in
    the same order without the four pectoral fin points). The 15-point layout
    names its keypoint runs ``head_tail11_seed_<version>`` and
    ``head_tail11_edit_<version>``, exists only in the
    ``continuous_pixel_edge`` convention, and declares ``manual_not_visible``
    in ``keypoint_origin_codes``.

    By default a mask row with any unsupervised component refuses the
    version. With ``keep_partially_supervised_rows`` every row stays: the
    snapshot's ``target_valid_channels`` records what is unsupervised, the
    points derived from those components start missing with a reason, and the
    binding's ``partial_supervision`` lists the rows and points. The plan
    reports the counts.

    Mask-derived points are stored in the stored keypoint convention
    (``continuous_pixel_edge`` recipes). ``point_convention="raster_index"``
    reproduces the historical recipes; it is for compatibility tests and
    reproduction only and is not offered on the command line.

    ``head_source`` must name where the head points come from:
    ``"keypoints"`` (default; needs ``keypoint_run``) or ``"masks"`` (refuses
    ``keypoint_run``). With ``masks`` and ``refined_mask_run``, the head points
    are recomputed from the corrected masks the tail is derived from, and
    ``derivation_head_keypoints_sha256`` binds them.
    """
    checked_native_head_source(head_source)
    checked_point_convention(point_convention)
    checked_native_pose_schema(pose_schema)
    # Refuses a layout/convention pair with no registered recipe.
    recipe_for_schema(pose_schema, point_convention=point_convention)
    no_fins = pose_schema == NO_FINS_SCHEMA_NAME
    archive = Path(archive).resolve()
    paths = run_paths(version, native=True, pose_schema=pose_schema)
    refuse_other_layout_version(archive, version, pose_schema)
    if any((archive / path).exists() for path in paths.values()):
        raise FileExistsError("Native annotation version exists; use a fresh version")

    def read_source():
        arrays, labels, binding = read_native_source(
            archive, mask_run=mask_run, keypoint_run=keypoint_run,
            head_source=head_source,
            keep_partially_supervised_rows=keep_partially_supervised_rows,
            pose_schema=pose_schema,
        )
        if refined_mask_run is not None:
            arrays, binding = use_refined_mask_snapshot(
                archive, refined_mask_run, arrays, labels, binding
            )
            if head_source == NATIVE_HEAD_SOURCE_MASKS:
                # Mask-sourced head points follow the masks the tail uses.
                head = mask_centroid_head_points(
                    supervised_mask_pixels(arrays["masks_roi"], arrays["target_valid_channels"]),
                    labels,
                )
                arrays = {**arrays, "head_keypoints_roi": head}
                binding = {
                    **binding,
                    "derivation_head_keypoints_sha256": _sha256_array(head),
                }
        return arrays, labels, binding

    arrays, labels, binding = read_source()

    def check_source(_root=None):
        _, _, current = read_source()
        if current != binding:
            raise ValueError(
                "Native source identity or reviewed content changed during publication"
            )

    check_source()
    partial = binding.get("partial_supervision")
    if partial is not None and "supervision_from_edits" in binding:
        # Counts after later edits supervised some of the recorded parts.
        partial = _partial_supervision(
            arrays["target_valid_channels"], labels,
            arrays["source_training_crop_row_ids"], arrays["frame_indices"],
            head_source=head_source, pose_schema=pose_schema,
        )
    counts = (
        {
            "partially_supervised_row_count": partial["affected_row_count"],
            "points_not_derived_count": partial["points_not_derived_count"],
        }
        if partial is not None
        else {}
    )
    if not apply:
        return {
            "status": "planned",
            "recording_id": binding["recording_id"],
            "version": version,
            "source_bindings": binding,
            "row_count": len(arrays["roi_images"]),
            **counts,
            "paths": paths,
        }
    with tempfile.TemporaryDirectory(
        prefix="palette-native-mask-review-", dir=scratch_root
    ) as temp:
        local = Path(temp) / "review.zarr"
        root = zarr.open_group(str(local), mode="w", use_consolidated=False)
        root.attrs.update(zarr_purpose="training", recording_id=binding["recording_id"])
        result = build_review_payload(
            root, arrays, labels, binding, version=version, native=True,
            point_convention=point_convention, pose_schema=pose_schema,
        )
        # Release the source buffers before the publisher rechecks their hashes.
        del arrays
        publications = publish_review_payload(
            archive, local, paths, binding, check_source
        )
    check_source()
    with archive_metadata_publication_lock(archive):
        consolidate_metadata_capture_expected_warnings(archive)
    published = zarr.open_group(str(archive), mode="r", use_consolidated=True)
    if any(
        path not in published or not validate_initial_payload(archive / path)["valid"]
        for path in paths.values()
    ):
        raise ValueError("Incomplete native annotation publication")
    tasks = review_tasks(archive, binding["recording_id"], result, version)
    for task in tasks:
        task["dataset_id"] = f"{binding['recording_id']}:native_mask_tail:{version}"
        if task["workflow_kind"] == "keypoints" and no_fins:
            if head_source == NATIVE_HEAD_SOURCE_MASKS:
                task["title"] = "Review mask-derived head, snout, and tail (15 points)"
                task["notes"] = (
                    "Head3 are centroids of the approved swim-bladder and eye masks (no keypoint run was read). Snout tip and tail11 derived from the body mask. Rows with an empty head mask have no head point and no tail."
                )
            else:
                task["title"] = (
                    "Review mask-derived tail and retained head and snout labels (15 points)"
                )
                task["notes"] = (
                    "Existing head and snout landmarks retained by name where finite. Tail11 re-derived as one arc-length sequence."
                )
            task["notes"] += (
                " This layout has no pectoral fin points. Complete missing labels; mark a point that is not visible (for example a tail station outside the crop) with V instead of guessing. The swim bladder and the tail base must be placed for a row to be usable. If the tail base is outside the crop, the row cannot be used: mark the tail points not visible with V and go on to the next crop. Review every crop."
            )
        elif task["workflow_kind"] == "keypoints" and head_source == NATIVE_HEAD_SOURCE_MASKS:
            task["title"] = (
                "Review mask-derived head, snout, and tail; add pectoral fin labels (19 points)"
            )
            task["notes"] = (
                "Head3 are centroids of the approved swim-bladder and eye masks (no keypoint run was read). Snout tip and tail11 derived from the body mask; fins missing. Rows with an empty head mask have no head point and no tail. Complete missing labels and review every crop."
            )
        elif task["workflow_kind"] == "keypoints":
            task["title"] = (
                "Review mask-derived tail and retained head, snout, and fin labels (19 points)"
            )
            task["notes"] = (
                "Existing head, snout, and fin landmarks retained by name where finite. Tail11 re-derived as one arc-length sequence. Complete missing labels and review every crop."
            )
        if task["workflow_kind"] == "keypoints" and counts.get("partially_supervised_row_count"):
            task["notes"] += (
                f" {counts['partially_supervised_row_count']} rows have an unsupervised "
                f"mask component; {counts['points_not_derived_count']} points that need "
                "it start missing (reason mask_component_unsupervised). Place them or "
                "leave the row unusable."
            )
    return {
        "status": "generated",
        "archive": str(archive),
        "recording_id": binding["recording_id"],
        "version": version,
        "source_bindings": binding,
        **result,
        **counts,
        "publications": publications,
        "tasks": tasks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--mask-run", required=True)
    parser.add_argument(
        "--head-source",
        choices=NATIVE_HEAD_SOURCES,
        default=NATIVE_HEAD_SOURCE_KEYPOINTS,
        help="Where the swim_bladder/eye_left/eye_right head points come from: "
        "an approved keypoint run (--keypoint-run), or the centroids of the "
        "approved mask run's own head channels (no keypoint run is read)",
    )
    parser.add_argument(
        "--keypoint-run",
        help="Approved refined_keypoints_runs run; required with --head-source "
        "keypoints, refused with --head-source masks",
    )
    parser.add_argument(
        "--refined-mask-run",
        help="Use corrected dense masks from an earlier native annotation version",
    )
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--pose-schema",
        choices=NATIVE_POSE_SCHEMAS,
        default=SCHEMA_NAME,
        help="Point layout: head_tail11_fins_v2 (19 points, default) or "
        "head_tail11_v1 (15 points: the same without the four pectoral fin "
        "points; keypoint runs head_tail11_seed_VERSION/head_tail11_edit_VERSION)",
    )
    parser.add_argument("--scratch-root", type=Path, default=Path("/tmp"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--keep-partially-supervised-rows",
        action="store_true",
        help="Keep rows with an unsupervised mask component (for example a seed "
        "row nobody drew) instead of refusing: the snapshot records it in "
        "target_valid_channels and the points that need it start missing with a "
        "reason (binding: partial_supervision)",
    )
    args = vars(parser.parse_args(argv))
    if args["head_source"] == NATIVE_HEAD_SOURCE_KEYPOINTS and not args["keypoint_run"]:
        parser.error("--keypoint-run is required with --head-source keypoints")
    if args["head_source"] == NATIVE_HEAD_SOURCE_MASKS and args["keypoint_run"]:
        parser.error("--head-source masks reads no keypoint run; omit --keypoint-run")
    report = args.pop("report")
    if report.exists():
        raise FileExistsError(report)
    result = generate_native_mask_review(**args)
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: result.get(k)
                for k in (
                    "status", "recording_id", "row_count",
                    "partially_supervised_row_count", "points_not_derived_count",
                )
                if k in ("status", "recording_id", "row_count") or k in result
            }
        )
    )


if __name__ == "__main__":
    main()
