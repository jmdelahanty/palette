"""Versioned ROI-only annotation identity for recovered training archives."""

from collections.abc import Mapping

from fisheye.shared.run_provenance import sha256_payload

REVIEW_SCHEMA = "palette.training.recovered_mask_tail_review.v1"
COORDINATE_SYSTEM = "recovered_training_roi_xy"
# Explicit native ROI snapshot contract; historical recovery identities stay fixed.
NATIVE_REVIEW_SCHEMA = "palette.training.native_mask_tail_review.v1"
NATIVE_COORDINATE_SYSTEM = "native_training_roi_xy"
# Where a native payload's three head points (swim_bladder, eye_left,
# eye_right) came from. ``keypoints``: a manually approved named keypoint run.
# ``masks``: centroids of the approved mask run's own head channels; no
# keypoint run is read. Bindings written before this choice existed carry no
# ``head_source`` key and are keypoint-sourced; keypoint-sourced bindings still
# omit the key, so their bytes and digests are unchanged.
# What a version's rows must satisfy to be training rows (the
# ``training_row_policy`` attr, bound by ``initial_contract_digest``). The
# 15-point layout lets a person mark a point not visible, so its rows need
# every point either placed inside the crop or marked; every other layout
# needs every point placed.
TRAINING_ROW_POLICY = "all_points_finite_inside_crop_and_usable"
NOT_VISIBLE_TRAINING_ROW_POLICY = (
    "all_points_finite_inside_crop_or_marked_not_visible_and_usable"
)
NATIVE_HEAD_SOURCE_KEYPOINTS = "keypoints"
NATIVE_HEAD_SOURCE_MASKS = "masks"
NATIVE_HEAD_SOURCES = (NATIVE_HEAD_SOURCE_KEYPOINTS, NATIVE_HEAD_SOURCE_MASKS)
_HEAD_SOURCE_KEY = "head_source"


def checked_native_head_source(value):
    """``value`` if it names a native head source; refuse anything else."""
    if value not in NATIVE_HEAD_SOURCES:
        raise ValueError(
            f"Unknown native head source {value!r}; expected one of "
            + ", ".join(repr(name) for name in NATIVE_HEAD_SOURCES)
        )
    return value


def native_head_source(binding):
    """Head source a native payload's source binding declares.

    A binding without ``head_source`` is keypoint-sourced. A present but
    unknown value is refused rather than read as either source.
    """
    if not isinstance(binding, Mapping) or _HEAD_SOURCE_KEY not in binding:
        return NATIVE_HEAD_SOURCE_KEYPOINTS
    return checked_native_head_source(binding[_HEAD_SOURCE_KEY])


def initial_contract_digest(group):
    """Bind scientific/identity attrs, excluding operational and edit status.

    The initial payload hashes stay fixed when editable annotations change.
    This digest validates their declaration; full initial-content validation
    additionally reads those arrays and is inappropriate after manual edits.
    """
    keys = (
        "schema_id",
        "schema_version",
        "stage_selector_eligible",
        "coordinate_system",
        "frame_index_domain",
        "sensor_pixel_origin_available",
        "row_count",
        "source_bindings",
        "source_crop_run",
        "mask_labels",
        "label_schema_id",
        "method",
        "pose_schema",
        "skeleton_id",
        "keypoint_labels",
        "kpt_shape",
        "keypoint_origin_codes",
        "derivation_recipe",
        "source_subject_mask_run",
        "source_mask_sha256",
        "source_seed_run",
        "training_row_policy",
        "mask_edit_policy",
        "recovery_payload_mutability",
        "recovered_review_qc",
        "initial_array_sha256",
    )
    return sha256_payload({key: group.attrs.get(key) for key in keys})


# Tail-successor format v2: successors reference the existing, immutable crop
# run through ``source_crop_run`` instead of publishing an identity copy. The
# refresh proof binds that crop's contract digest.
REFERENCED_CROP_SUCCESSOR_POLICY = (
    "new_mask_seed_and_review_version_reference_crop_sharded_v2"
)
# Format v3 keeps v2's layout and crop reference, and selects each row's tail
# method by legacy-first, head-anchored fallback (see mask_tail_apply_refresh).
HEAD_ANCHORED_FALLBACK_SUCCESSOR_POLICY = (
    "new_mask_seed_and_review_version_reference_crop_sharded_head_anchored_fallback_v3"
)
REFERENCED_CROP_SUCCESSOR_POLICIES = (
    REFERENCED_CROP_SUCCESSOR_POLICY,
    HEAD_ANCHORED_FALLBACK_SUCCESSOR_POLICY,
)
_REFRESH_PROOF_KEY = "mask_apply_refresh"


def _supplier_binding(binding):
    return {key: value for key, value in binding.items() if key != _REFRESH_PROOF_KEY}


def review_run_crop_binding_matches(run_attrs, crop):
    """Whether ``crop`` supplies the pixels of a review run.

    Copied-crop runs (initial payloads and v1 successors) share the crop's
    exact ``source_bindings``. A v2 successor instead carries its own refresh
    proof, which must name this crop run and bind its contract digest, while
    the underlying supplier declaration stays identical.
    """
    run_binding = run_attrs.get("source_bindings")
    crop_binding = crop.attrs.get("source_bindings")
    if run_binding == crop_binding:
        return True
    if not isinstance(run_binding, Mapping) or not isinstance(crop_binding, Mapping):
        return False
    proof = run_binding.get(_REFRESH_PROOF_KEY)
    crop_name = str(crop.path).rstrip("/").split("/")[-1]
    return (
        isinstance(proof, Mapping)
        and proof.get("policy") in REFERENCED_CROP_SUCCESSOR_POLICIES
        and str(proof.get("source_crop_run") or "").split("/")[-1] == crop_name
        and proof.get("source_crop_contract_sha256") == initial_contract_digest(crop)
        and _supplier_binding(run_binding) == _supplier_binding(crop_binding)
    )
