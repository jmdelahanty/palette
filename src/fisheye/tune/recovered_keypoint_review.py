"""Crop-only compatibility for recovered training labels with missing sensor origins.

This is a training annotation surface, never a camera-coordinate publication.
The immutable seed retains the original per-landmark origin after manual edits.
"""

from collections.abc import Mapping

import numpy as np

from fisheye.shared.keypoint_origin import (
    MANUAL,
    MANUAL_CODE,
    MANUAL_NOT_VISIBLE,
    MANUAL_NOT_VISIBLE_CODE,
)
from fisheye.shared.keypoint_motion_authority import (
    keypoint_source_crop_run_from_attributes,
)

from fisheye.shared.recovered_training_review_contract import (
    COORDINATE_SYSTEM,
    REVIEW_SCHEMA,
    NATIVE_REVIEW_SCHEMA,
    NATIVE_COORDINATE_SYSTEM,
    NOT_VISIBLE_TRAINING_ROW_POLICY,
    initial_contract_digest,
    review_run_crop_binding_matches,
)


def is_recovered_roi_review(root, refined, crop):
    schema = refined.attrs.get("schema_id")
    if schema not in (REVIEW_SCHEMA, NATIVE_REVIEW_SCHEMA):
        return False
    native = schema == NATIVE_REVIEW_SCHEMA
    coordinate = NATIVE_COORDINATE_SYSTEM if native else COORDINATE_SYSTEM
    domain = "source_crop_frame_index" if native else "legacy_training_sample_row"
    if (
        root.attrs.get("zarr_purpose") != "training"
        or (
            not native
            and root.attrs.get("schema_id")
            != "palette.training.merged_pose_detect_recovery_source.v1"
        )
        or any(
            g.attrs.get("stage_selector_eligible") is not False
            for g in ((crop, refined) if native else (root, crop, refined))
        )
        or crop.attrs.get("schema_id") != schema
        or any(g.attrs.get("coordinate_system") != coordinate for g in (crop, refined))
        or crop.attrs.get("sensor_pixel_origin_available") is not False
        or any(g.attrs.get("frame_index_domain") != domain for g in (crop, refined))
        or not review_run_crop_binding_matches(refined.attrs, crop)
        or keypoint_source_crop_run_from_attributes(refined.attrs)
        != str(crop.path).split("/")[-1]
        or any(
            initial_contract_digest(g) != g.attrs.get("initial_contract_sha256")
            for g in (crop, refined)
        )
        or any(name in refined for name in ("keypoints_img", "keypoints_norm"))
        or "roi_coordinates_full" in crop
        or not np.array_equal(crop["frame_indices"][:], refined["frame_indices"][:])
    ):
        raise ValueError("Invalid recovered crop-only review contract")
    if native:
        binding = crop.attrs.get("source_bindings", {})
        if (
            binding.get("source_kind") != "native_reviewed_training_masks_v1"
            or binding.get("recording_id") != root.attrs.get("recording_id")
            or not binding.get("source_array_sha256")
            or "source_training_crop_row_ids" not in crop
        ):
            raise ValueError("Invalid native crop-only review source binding")
    n, k, dims = refined["keypoints_roi"].shape
    if dims != 2 or n != crop["frame_indices"].shape[0]:
        raise ValueError("Recovered keypoint/crop row axes disagree")
    for name, shape in (
        ("keypoint_origin", (n, k)),
        ("keypoint_manual_edit", (n, k)),
        ("training_eligible", (n,)),
    ):
        if name not in refined or refined[name].shape != shape:
            raise ValueError(f"Recovered review lacks aligned {name}")
    return True


def validate_points_inside_crop(points, image_shape):
    height, width = image_shape[:2]
    if not (
        np.isfinite(points).all()
        and np.all(points >= 0)
        and np.all(points[:, 0] < width)
        and np.all(points[:, 1] < height)
    ):
        raise ValueError("Every training keypoint must be visible inside the crop")


POINT_ORIGIN_ARRAYS = ("keypoint_origin", "keypoint_manual_edit")


def anchored_point_origin_gaps(refined):
    """Why an anchored run's per-point origin cannot be recorded; None if it has none.

    A run without ``keypoint_origin`` and ``keypoint_manual_edit`` records no
    per-point origin, and saves leave it exactly as before. A run with either
    array must carry both, aligned (rows, points) with ``keypoints_roi``, and
    declare ``manual`` with the codebook's code, so a correction is never
    left marked with its old origin. Returns the list of problems (empty when
    edits can be recorded).
    """
    present = [name for name in POINT_ORIGIN_ARRAYS if name in refined]
    if not present:
        return None
    gaps = [f"missing {name}" for name in POINT_ORIGIN_ARRAYS if name not in present]
    expected = tuple(refined["keypoints_roi"].shape[:2])
    for name in present:
        shape = tuple(refined[name].shape)
        if shape != expected:
            gaps.append(f"{name} shape {shape} is not (rows, points) {expected}")
    codes = refined.attrs.get("keypoint_origin_codes")
    declared = codes.get(MANUAL) if isinstance(codes, Mapping) else None
    if declared != MANUAL_CODE:
        gaps.append(
            f"keypoint_origin_codes does not declare {MANUAL}={MANUAL_CODE}"
        )
    return gaps


def not_visible_mark_refusal(refined, *, recovered_roi_only):
    """Why points in ``refined`` cannot be marked not visible; None when they can.

    The mark needs both origin arrays and a run that already declares
    ``manual_not_visible`` in ``keypoint_origin_codes``. The codebook is never
    extended on first use. Crop-only (recovered and native) runs bind it into
    their contract digest, so a crop-only run takes the mark only when all
    three hold:

    - its ``training_row_policy`` is the not-visible one. Only the 15-point
      mask-tail layout (``head_tail11_v1``) is created with it; the 18- and
      19-point layouts declare that every point of a training row is finite,
      and always refuse;
    - its codebook declares the code;
    - both are what its ``initial_contract_sha256`` binds (the digest covers
      ``training_row_policy`` and ``keypoint_origin_codes``), so neither was
      changed on its own after the run was created.

    Limit: the digest is stored on the run, beside the attributes it binds.
    Someone who rewrites the codebook, the row policy and the digest together
    produces a run that every attribute here describes as created for the
    mark, and it is accepted; its saved rows then agree with the row policy it
    declares. Nothing in the run's own attributes can tell that from a real
    one, and this check reads nothing else.
    """
    codes = refined.attrs.get("keypoint_origin_codes")
    declared = codes.get(MANUAL_NOT_VISIBLE) if isinstance(codes, Mapping) else None
    if recovered_roi_only and (
        refined.attrs.get("training_row_policy") != NOT_VISIBLE_TRAINING_ROW_POLICY
        or declared != MANUAL_NOT_VISIBLE_CODE
        or initial_contract_digest(refined) != refined.attrs.get("initial_contract_sha256")
    ):
        return "crop-only runs cannot record a not-visible point"
    if any(name not in refined for name in POINT_ORIGIN_ARRAYS):
        return "this run records no per-point origin"
    if declared != MANUAL_NOT_VISIBLE_CODE:
        return (
            "this run's keypoint_origin_codes does not declare "
            f"{MANUAL_NOT_VISIBLE}={MANUAL_NOT_VISIBLE_CODE}"
        )
    return None


def record_point_edits(refined, row, old_points, new_points, not_visible=()):
    """Only changed landmarks acquire manual origin; untouched seeds keep lineage.

    Points in ``not_visible`` were marked not visible by a person: they take
    ``manual_not_visible`` even when the seed was already NaN.
    """
    dtype = refined["keypoints_roi"].dtype
    new_points = np.asarray(new_points, dtype=dtype)
    changed = ~np.all(
        (old_points == new_points) | (np.isnan(old_points) & np.isnan(new_points)),
        axis=1,
    )
    origins = np.asarray(refined["keypoint_origin"][row]).copy()
    edited = np.asarray(refined["keypoint_manual_edit"][row]).copy()
    origins[changed] = MANUAL_CODE
    edited[changed] = True
    marked = [int(index) for index in not_visible]
    origins[marked] = MANUAL_NOT_VISIBLE_CODE
    edited[marked] = True
    refined["keypoint_origin"][row] = origins
    refined["keypoint_manual_edit"][row] = edited
