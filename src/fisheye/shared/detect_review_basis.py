"""Why a box run may be accepted without a review session of its own.

A box run on a training store is normally accepted after a person reviewed it
in the labeling web app. Three other grounds exist, each tied to evidence the
run itself carries. ``accept_detect_review --review-basis`` names one of them,
and this module reads the evidence from the run's record or refuses.

- ``recovered_historical_review``: the boxes are the reviewed boxes of a
  recovered training store, unchanged. They were reviewed before the recovery;
  the recovery admitted them only from a set whose manifest required approved
  boxes. Recorded with method ``manual``, which is how they were reviewed.
- ``derived_from_reviewed_keypoints``: each box is placed by a fixed rule on a
  keypoint a person reviewed. Recorded with method ``algorithmic``.
- ``derived_from_reviewed_masks``: each box is placed by the same rule on the
  centre of a mask a person reviewed. Recorded with method ``algorithmic``.
  Its run carries its own record (``source_mask_anchor``), so a mask-derived
  run has no keypoint record to be accepted on and a keypoint-derived run has
  no mask record. Its evidence needs the mask pixels as they are now, read
  under the row digest rule of ``fisheye.training.mask_derivation_currency``,
  which this layer cannot import: the check is
  ``fisheye.training.mask_centroid_anchor.mask_anchor_basis_evidence``, and
  ``review_basis_evidence`` here refuses the basis and names it.

None claims that a person looked at the run's frames. The review method
vocabulary (``manual``, ``algorithmic``, ``hybrid``, ``spotcheck``) is not
extended; the basis is a separate field of the review status.

Every basis is one entry of ``_REVIEW_BASES`` at the end of this module: its
name, the review method it is recorded with, and the function that checks its
evidence against the run and the store as they are now. A new basis is added
by adding an entry; ``recheck_accepted_review_basis`` is the one function
everything that takes a run for training calls, and it runs whichever check
the run's status names. An unknown basis is refused by name.

A basis holds only for the boxes its tool wrote. A candidate run can be edited
after it is seeded, for example in the box labeling app, and its record would
still describe the boxes as they were. So the run's boxes are read at
acceptance and compared with what the tool wrote: the recovered boxes
themselves for the first basis, the digest the tool recorded when it wrote the
run (``written_boxes``) for the second. A changed, added, removed or reordered
row is refused. A run edited by a person is accepted the normal way, after a
review session.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from fisheye.shared.zarr.materialized_pose_training_source import _sha256_recovered_array
from fisheye.shared.zarr.training_detection_producer_artifact import array_payload_sha256

REVIEW_BASIS_KEY = "review_basis"
REVIEW_BASIS_EVIDENCE_KEY = "review_basis_evidence"
REVIEW_BASIS_RECOVERED_HISTORICAL = "recovered_historical_review"
REVIEW_BASIS_DERIVED_FROM_KEYPOINTS = "derived_from_reviewed_keypoints"
REVIEW_BASIS_DERIVED_FROM_MASKS = "derived_from_reviewed_masks"
# REVIEW_BASES and REVIEW_BASIS_METHOD are read off the table of bases at the
# end of this module.

# Record of ``seed_refined_detect_from_recovered_boxes``.
SOURCE_RECOVERED_BOXES_ATTR = "source_recovered_boxes"
RECOVERED_BOXES_SCHEMA_ID = "palette.refined_detect_recovered_boxes"
RECOVERED_BOXES_SCHEMA_VERSION = 1
RECOVERED_BOXES_SOURCE_PATH = "recovered_sources/detect/bbox_norm_coords"

# Record of ``seed_refined_detect_from_keypoint_anchor``. Version 1 takes its
# keypoints from an approved refined keypoint run; version 2 takes them from a
# recovered store's reviewed pose rows.
SOURCE_KEYPOINT_ANCHOR_ATTR = "source_keypoint_anchor"
ANCHOR_BOXES_SCHEMA_ID = "palette.refined_detect_keypoint_anchor_boxes"
ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE = "recovered_pose_rows"
# Record of ``seed_refined_detect_from_keypoint_anchor --anchor-source masks``:
# the anchor is the centre of a reviewed subject mask, not a keypoint. It is a
# record of its own, with its own schema, so that no reader of the keypoint
# record can take a mask-derived run for a keypoint-derived one.
SOURCE_MASK_ANCHOR_ATTR = "source_mask_anchor"
MASK_ANCHOR_BOXES_SCHEMA_ID = "palette.refined_detect_mask_anchor_boxes"
MASK_ANCHOR_BOXES_SCHEMA_VERSION = 1
ANCHOR_SOURCE_KIND_MASK_CENTROID = "reviewed_subject_mask_centroid"
# Digest of the boxes the anchor tool wrote, kept in its record. A run whose
# record has none was made before the digest existed and cannot be accepted on
# this basis.
WRITTEN_BOXES_KEY = "written_boxes"
WRITTEN_BOXES_DIGEST_RULE = "palette.ndarray_payload.v1"

_TRAINING_USES = {"training", "analysis_and_training"}


class ReviewBasisError(ValueError):
    """The run's record does not support the stated review basis."""


def _record(refined_run: Any, attr: str, schema_id: str) -> Mapping[str, Any]:
    record = refined_run.attrs.get(attr)
    if not isinstance(record, Mapping) or record.get("schema_id") != schema_id:
        raise ReviewBasisError(
            f"The run carries no {schema_id} record ({attr}); it was not made by "
            "the tool this review basis is for."
        )
    return record


def _run_boxes(refined_run: Any) -> tuple[np.ndarray, np.ndarray]:
    """The run's boxes as they are stored now: frame indices and coordinates."""

    instances = refined_run.get("instances") if hasattr(refined_run, "get") else None
    if instances is None or "frame_indices" not in instances or "bbox_norm_coords" not in instances:
        raise ReviewBasisError("The run holds no instances with frame indices and boxes.")
    frames = np.asarray(instances["frame_indices"][:])
    boxes = np.asarray(instances["bbox_norm_coords"][:])
    if frames.ndim != 1 or boxes.shape != (frames.shape[0], 4):
        raise ReviewBasisError(
            f"The run's instances are not one [cx, cy, w, h] box per row "
            f"({frames.shape} frame indices, {boxes.shape} boxes)."
        )
    return frames, boxes


def written_boxes_record(frame_indices: Any, bbox_norm_coords: Any) -> dict[str, Any]:
    """Digest of a run's boxes in row order, independent of their stored dtype."""

    frames = np.asarray(frame_indices)
    boxes = np.asarray(bbox_norm_coords)
    if frames.ndim != 1 or boxes.shape != (frames.shape[0], 4):
        raise ReviewBasisError(
            f"Expected one [cx, cy, w, h] box per frame index "
            f"({frames.shape} frame indices, {boxes.shape} boxes)."
        )
    return {
        "digest_rule": WRITTEN_BOXES_DIGEST_RULE,
        "row_count": int(frames.shape[0]),
        "frame_indices_dtype": "<i8",
        "frame_indices_sha256": array_payload_sha256(np.ascontiguousarray(frames, dtype="<i8")),
        "bbox_norm_coords_dtype": "<f4",
        "bbox_norm_coords_sha256": array_payload_sha256(np.ascontiguousarray(boxes, dtype="<f4")),
    }


def _what_differs(frames: np.ndarray, boxes: np.ndarray, expected_rows: int) -> str:
    if int(frames.shape[0]) != int(expected_rows):
        return f"the run now has {int(frames.shape[0])} rows and the tool wrote {int(expected_rows)}"
    return "a row's frame index or box was changed, or rows were reordered"


def _require_recovered_boxes_unchanged(
    root: Any, refined_run: Any, record: Mapping[str, Any]
) -> dict[str, Any]:
    """The run's boxes are still the store's recovered boxes, row for row."""

    path = RECOVERED_BOXES_SOURCE_PATH
    recorded = root.attrs.get("array_sha256") if root is not None else None
    if (
        record.get("boxes") != path
        or not isinstance(recorded, Mapping)
        or path not in root
        or not record.get("boxes_sha256")
        or recorded.get(path) != record.get("boxes_sha256")
    ):
        raise ReviewBasisError(
            f"The run's record and the store do not name the same {path} digest."
        )
    source = root[path]
    if _sha256_recovered_array(source) != record["boxes_sha256"]:
        raise ReviewBasisError(
            f"{path} no longer matches the digest the recovery recorded."
        )
    recovered = np.asarray(source[:], dtype=np.float32)
    frames, boxes = _run_boxes(refined_run)
    rows = int(recovered.shape[0])
    if (
        int(frames.shape[0]) != rows
        or record.get("box_count") != rows
        or not np.array_equal(frames.astype(np.int64), np.arange(rows, dtype=np.int64))
        or not np.array_equal(boxes.astype(np.float32), recovered)
    ):
        raise ReviewBasisError(
            "The run's boxes are no longer the recovered boxes: "
            f"{_what_differs(frames, boxes, rows)}. The earlier review covers the "
            "recovered boxes only; accept an edited run after a review session."
        )
    return written_boxes_record(frames, boxes)


def _require_written_boxes_unchanged(
    refined_run: Any, record: Mapping[str, Any], *, placed_on: str = "reviewed keypoints"
) -> dict[str, Any]:
    """The run's boxes are still the ones its tool wrote, by the recorded digest.

    ``placed_on`` words the refusal for the record's kind of anchor.
    """

    written = record.get(WRITTEN_BOXES_KEY)
    if (
        not isinstance(written, Mapping)
        or written.get("digest_rule") != WRITTEN_BOXES_DIGEST_RULE
        or not written.get("frame_indices_sha256")
        or not written.get("bbox_norm_coords_sha256")
    ):
        raise ReviewBasisError(
            f"The run's record holds no digest of the boxes its tool wrote "
            f"({WRITTEN_BOXES_KEY}): it was made before that digest was recorded, "
            f"so nothing shows its boxes are still the ones placed on the {placed_on}. "
            "Seed the run again, or accept it after a review session."
        )
    frames, boxes = _run_boxes(refined_run)
    current = written_boxes_record(frames, boxes)
    if current != dict(written) or record.get("box_count") != current["row_count"]:
        raise ReviewBasisError(
            f"The run's boxes are not the boxes its tool placed on the {placed_on}: "
            f"{_what_differs(frames, boxes, int(written.get('row_count', -1)))}. "
            "Accept an edited run after a review session."
        )
    return current


def _recovered_historical(refined_run: Any, root: Any) -> dict[str, Any]:
    record = _record(refined_run, SOURCE_RECOVERED_BOXES_ATTR, RECOVERED_BOXES_SCHEMA_ID)
    gate = str(record.get("review_gate") or "")
    source = record.get("source_detect")
    if (
        record.get("schema_version") != RECOVERED_BOXES_SCHEMA_VERSION
        or record.get(REVIEW_BASIS_KEY) != REVIEW_BASIS_RECOVERED_HISTORICAL
        or record.get("boxes_changed") is not False
        or not gate.startswith("require_approved/")
        or not isinstance(source, Mapping)
        or not source.get("manifest_sha256")
    ):
        raise ReviewBasisError(
            "The run's record does not show unchanged boxes from a merged set "
            "whose manifest required approved boxes."
        )
    current = _require_recovered_boxes_unchanged(root, refined_run, record)
    return {
        "run_record": SOURCE_RECOVERED_BOXES_ATTR,
        "review_gate": gate,
        "source_set_id": source.get("set_id"),
        "source_run_id": source.get("run_id"),
        "source_manifest_sha256": source.get("manifest_sha256"),
        "boxes_sha256": record.get("boxes_sha256"),
        "box_count": record.get("box_count"),
        "boxes_compared_at_acceptance": "equal to " + RECOVERED_BOXES_SOURCE_PATH,
        "boxes_at_acceptance": current,
        "review_happened": "before the recovery; not repeated at acceptance",
    }


def _derived_from_keypoints(refined_run: Any, root: Any = None) -> dict[str, Any]:
    record = _record(refined_run, SOURCE_KEYPOINT_ANCHOR_ATTR, ANCHOR_BOXES_SCHEMA_ID)
    current = _require_written_boxes_unchanged(refined_run, record)
    evidence: dict[str, Any] = {
        "run_record": SOURCE_KEYPOINT_ANCHOR_ATTR,
        "anchor": record.get("anchor"),
        "box_count": record.get("box_count"),
        "boxes_compared_at_acceptance": "equal to the record's " + WRITTEN_BOXES_KEY,
        "boxes_at_acceptance": current,
        "frames_reviewed_at_acceptance": False,
    }
    if record.get("keypoint_source_kind") == ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE:
        review = record.get("keypoint_review")
        check = record.get("placement_check")
        if (
            not isinstance(review, Mapping)
            or str(review.get("pose_review_state") or "").lower() != "approved"
            or str(review.get("pose_review_intended_use") or "").lower() not in _TRAINING_USES
            or not isinstance(check, Mapping)
            or check.get("rows_failed") != 0
            or check.get("rows_checked") != record.get("box_count")
        ):
            raise ReviewBasisError(
                "The run's record does not show keypoints approved for training "
                "with every row passing the placement check."
            )
        evidence.update(
            {
                "keypoint_source": record.get("keypoint_source"),
                "keypoints_sha256": record.get("keypoints_sha256"),
                "keypoint_review": dict(review),
                "placement_check": dict(check),
            }
        )
        return evidence
    status = record.get("keypoints_review_status")
    if (
        not isinstance(status, Mapping)
        or str(status.get("state") or "").lower() != "approved"
        or str(status.get("intended_use") or "").lower() not in _TRAINING_USES
    ):
        raise ReviewBasisError(
            "The run's record does not show a keypoint run approved for training."
        )
    evidence.update(
        {
            "keypoints_run": record.get("keypoints_run"),
            "keypoints_review_status": dict(status),
        }
    )
    return evidence


@dataclass(frozen=True)
class ReviewBasis:
    """One ground on which a run may be accepted without a review session."""

    # The review method an acceptance on this basis is recorded with.
    method: str
    # ``check(refined_run, root)``: the evidence for the basis, read from the
    # run's own record and from the run and the store as they are now, or
    # ``ReviewBasisError`` when they no longer support it.
    check: Callable[[Any, Any], dict[str, Any]]


def _derived_from_masks(refined_run: Any, root: Any = None) -> dict[str, Any]:
    raise ReviewBasisError(
        f"Review basis {REVIEW_BASIS_DERIVED_FROM_MASKS!r} is checked against the mask "
        "pixels as they are now, by "
        "fisheye.training.mask_centroid_anchor.mask_anchor_basis_evidence; "
        "this reader cannot see them and accepts nothing on that basis."
    )


# Every basis, by name. To add one, add an entry; no caller changes.
_REVIEW_BASES: dict[str, ReviewBasis] = {
    REVIEW_BASIS_RECOVERED_HISTORICAL: ReviewBasis(method="manual", check=_recovered_historical),
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS: ReviewBasis(
        method="algorithmic", check=_derived_from_keypoints
    ),
    REVIEW_BASIS_DERIVED_FROM_MASKS: ReviewBasis(method="algorithmic", check=_derived_from_masks),
}
REVIEW_BASES = tuple(_REVIEW_BASES)
REVIEW_BASIS_METHOD = {name: basis.method for name, basis in _REVIEW_BASES.items()}


def _basis(basis: Any) -> ReviewBasis:
    entry = _REVIEW_BASES.get(str(basis))
    if entry is None:
        raise ReviewBasisError(f"Unknown review basis {basis!r}; expected one of {REVIEW_BASES}.")
    return entry


def review_basis_evidence(refined_run: Any, basis: str, *, root: Any) -> dict[str, Any]:
    """The evidence for this basis, or refuse.

    Reads the run's own record, and the run's boxes as they are stored now:
    the basis holds only while they are the boxes the tool wrote. ``root`` is
    the store the run lives in.
    """

    return _basis(basis).check(refined_run, root)


def recheck_accepted_review_basis(
    root: Any, refined_run: Any, status: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Check again the basis an accepted run's review status names, or refuse.

    The one entry for everything that takes an accepted run for training:
    the named-run admission and the crop gate's validator call it. ``status``
    is the run's ``detect_review_status`` (read from the run when omitted).
    Returns ``None`` for a status that names no basis (a run accepted after a
    review session), otherwise the evidence as it is now.

    Refuses (``ReviewBasisError``) a basis this module does not know, a basis
    recorded with another review method than its own, a run whose record or
    boxes no longer support the basis, and a run whose boxes are not the ones
    the status recorded at acceptance (``review_basis_evidence.boxes_at_acceptance``).
    """

    if status is None:
        status = refined_run.attrs.get("detect_review_status")
    if not isinstance(status, Mapping) or status.get(REVIEW_BASIS_KEY) is None:
        return None
    basis = status[REVIEW_BASIS_KEY]
    entry = _basis(basis)
    if status.get("method") != entry.method:
        raise ReviewBasisError(
            f"review basis {basis!r} is not recorded with method {status.get('method')!r}."
        )
    evidence = entry.check(refined_run, root)
    boxes_now = evidence.get("boxes_at_acceptance")
    if boxes_now is not None:
        recorded = status.get(REVIEW_BASIS_EVIDENCE_KEY)
        accepted = recorded.get("boxes_at_acceptance") if isinstance(recorded, Mapping) else None
        if not isinstance(accepted, Mapping) or dict(accepted) != dict(boxes_now):
            raise ReviewBasisError(
                "its boxes are not the boxes recorded when it was accepted "
                f"({REVIEW_BASIS_EVIDENCE_KEY}.boxes_at_acceptance)."
            )
    return evidence


__all__ = [
    "ANCHOR_BOXES_SCHEMA_ID",
    "ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE",
    "ANCHOR_SOURCE_KIND_MASK_CENTROID",
    "MASK_ANCHOR_BOXES_SCHEMA_ID",
    "MASK_ANCHOR_BOXES_SCHEMA_VERSION",
    "RECOVERED_BOXES_SCHEMA_ID",
    "RECOVERED_BOXES_SCHEMA_VERSION",
    "RECOVERED_BOXES_SOURCE_PATH",
    "REVIEW_BASES",
    "REVIEW_BASIS_DERIVED_FROM_KEYPOINTS",
    "REVIEW_BASIS_DERIVED_FROM_MASKS",
    "REVIEW_BASIS_EVIDENCE_KEY",
    "REVIEW_BASIS_KEY",
    "REVIEW_BASIS_METHOD",
    "REVIEW_BASIS_RECOVERED_HISTORICAL",
    "ReviewBasis",
    "ReviewBasisError",
    "SOURCE_KEYPOINT_ANCHOR_ATTR",
    "SOURCE_MASK_ANCHOR_ATTR",
    "SOURCE_RECOVERED_BOXES_ATTR",
    "WRITTEN_BOXES_DIGEST_RULE",
    "WRITTEN_BOXES_KEY",
    "recheck_accepted_review_basis",
    "review_basis_evidence",
    "written_boxes_record",
]
