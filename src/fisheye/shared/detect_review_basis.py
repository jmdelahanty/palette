"""Why a box run may be accepted without a review session of its own.

A box run on a training store is normally accepted after a person reviewed it
in the labeling web app. Two other grounds exist, each tied to evidence the
run itself carries. ``accept_detect_review --review-basis`` names one of them,
and this module reads the evidence from the run's record or refuses.

- ``recovered_historical_review``: the boxes are the reviewed boxes of a
  recovered training store, unchanged. They were reviewed before the recovery;
  the recovery admitted them only from a set whose manifest required approved
  boxes. Recorded with method ``manual``, which is how they were reviewed.
- ``derived_from_reviewed_keypoints``: each box is placed by a fixed rule on a
  keypoint a person reviewed. Recorded with method ``algorithmic``.

Neither claims that a person looked at the run's frames. The review method
vocabulary (``manual``, ``algorithmic``, ``hybrid``, ``spotcheck``) is not
extended; the basis is a separate field of the review status.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from typing import Any, Mapping

REVIEW_BASIS_KEY = "review_basis"
REVIEW_BASIS_EVIDENCE_KEY = "review_basis_evidence"
REVIEW_BASIS_RECOVERED_HISTORICAL = "recovered_historical_review"
REVIEW_BASIS_DERIVED_FROM_KEYPOINTS = "derived_from_reviewed_keypoints"
REVIEW_BASES = (REVIEW_BASIS_RECOVERED_HISTORICAL, REVIEW_BASIS_DERIVED_FROM_KEYPOINTS)
REVIEW_BASIS_METHOD = {
    REVIEW_BASIS_RECOVERED_HISTORICAL: "manual",
    REVIEW_BASIS_DERIVED_FROM_KEYPOINTS: "algorithmic",
}

# Record of ``seed_refined_detect_from_recovered_boxes``.
SOURCE_RECOVERED_BOXES_ATTR = "source_recovered_boxes"
RECOVERED_BOXES_SCHEMA_ID = "palette.refined_detect_recovered_boxes"
RECOVERED_BOXES_SCHEMA_VERSION = 1

# Record of ``seed_refined_detect_from_keypoint_anchor``. Version 1 takes its
# keypoints from an approved refined keypoint run; version 2 takes them from a
# recovered store's reviewed pose rows.
SOURCE_KEYPOINT_ANCHOR_ATTR = "source_keypoint_anchor"
ANCHOR_BOXES_SCHEMA_ID = "palette.refined_detect_keypoint_anchor_boxes"
ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE = "recovered_pose_rows"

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


def _recovered_historical(refined_run: Any) -> dict[str, Any]:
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
    return {
        "run_record": SOURCE_RECOVERED_BOXES_ATTR,
        "review_gate": gate,
        "source_set_id": source.get("set_id"),
        "source_run_id": source.get("run_id"),
        "source_manifest_sha256": source.get("manifest_sha256"),
        "boxes_sha256": record.get("boxes_sha256"),
        "box_count": record.get("box_count"),
        "review_happened": "before the recovery; not repeated at acceptance",
    }


def _derived_from_keypoints(refined_run: Any) -> dict[str, Any]:
    record = _record(refined_run, SOURCE_KEYPOINT_ANCHOR_ATTR, ANCHOR_BOXES_SCHEMA_ID)
    evidence: dict[str, Any] = {
        "run_record": SOURCE_KEYPOINT_ANCHOR_ATTR,
        "anchor": record.get("anchor"),
        "box_count": record.get("box_count"),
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


def review_basis_evidence(refined_run: Any, basis: str) -> dict[str, Any]:
    """The evidence the run's own record gives for this basis, or refuse."""

    if basis == REVIEW_BASIS_RECOVERED_HISTORICAL:
        return _recovered_historical(refined_run)
    if basis == REVIEW_BASIS_DERIVED_FROM_KEYPOINTS:
        return _derived_from_keypoints(refined_run)
    raise ReviewBasisError(f"Unknown review basis {basis!r}; expected one of {REVIEW_BASES}.")


__all__ = [
    "ANCHOR_BOXES_SCHEMA_ID",
    "ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE",
    "RECOVERED_BOXES_SCHEMA_ID",
    "RECOVERED_BOXES_SCHEMA_VERSION",
    "REVIEW_BASES",
    "REVIEW_BASIS_DERIVED_FROM_KEYPOINTS",
    "REVIEW_BASIS_EVIDENCE_KEY",
    "REVIEW_BASIS_KEY",
    "REVIEW_BASIS_METHOD",
    "REVIEW_BASIS_RECOVERED_HISTORICAL",
    "ReviewBasisError",
    "SOURCE_KEYPOINT_ANCHOR_ATTR",
    "SOURCE_RECOVERED_BOXES_ATTR",
    "review_basis_evidence",
]
