"""Bind sampled full-frame detection review to crop-based training surfaces.

The reviewed boxes of a store normally come from a detector run, and the gate
here (``validate_training_detection_review_base``) requires that run. One
other start exists: a box run a person drew from scratch
(``fisheye.shared.refined_detect_from_scratch``), on a store no detector has
run on. The gate accepts such a run without ``detect_runs`` only when the
caller names it and the run verifies as holding nothing from a detector.
Everything else the gate requires is the same for both.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import zarr

from fisheye.shared.detect_review_basis import (
    ReviewBasisError,
    recheck_accepted_review_basis,
)
from fisheye.shared.detect_review_box_binding import (
    BoxBindingError,
    check_box_binding,
    read_box_binding_for_status,
)
from fisheye.shared.refined_detect_from_scratch import (
    FROM_SCRATCH_START_ATTR,
    FROM_SCRATCH_START_KIND,
    FromScratchStartError,
    declares_from_scratch_start,
    require_from_scratch_start,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.training_crop_materialization import (
    BoundTrainingCropMaterialization,
    bind_training_crop_materialization,
)
from fisheye.shared.zarr.training_base_frames import (
    TrainingBaseFramesError,
    require_camera_frames,
)
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.shared.zarr_run_completion import is_run_complete
from fisheye.shared.zarr.detection_frame_supervision import (
    DetectionFrameSupervisionPlan,
    build_detection_frame_supervision_plan,
)

TRAINING_DATASET_COMPOSITION_ATTRIBUTE = "training_dataset_composition"
TRAINING_DATASET_COMPOSITION_SCHEMA_ID = "palette.training_dataset_composition"
TRAINING_DATASET_COMPOSITION_SCHEMA_VERSION = 1
# The record of a store whose boxes were drawn from scratch: no detector run,
# no detector row count, and the digest of the run's from-scratch record.
TRAINING_DATASET_COMPOSITION_FROM_SCRATCH_SCHEMA_VERSION = 2
_SELECTOR_ORDER = ("authoritative_run", "latest_complete", "latest")
SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE = "selector_ineligible_training_candidate"


class TrainingDatasetCompositionError(ValueError):
    """Raised when a training Zarr is not a coherent review dataset."""


@dataclass(frozen=True)
class TrainingDetectionReviewBase:
    archive_path: Path
    frame_count: int
    original_frame_indices: np.ndarray
    # None for a box run drawn from scratch: no detector run exists.
    detect_run_id: str | None
    refined_run_id: str
    refined_review_state: str
    refined_review_intended_use: str
    refined_review_authority_scope: str
    refined_review_status_digest: str
    detect_row_count: int | None
    refined_row_count: int
    refined_bbox_source_dtype: str
    refined_bbox_source_digest: str
    refined_instance_keys: np.ndarray
    refined_frame_indices: np.ndarray
    refined_bbox_norm_coords: np.ndarray
    # Digest of the run's verified from-scratch record; None for a run made
    # from a detector run.
    from_scratch_start_sha256: str | None = None


@dataclass(frozen=True)
class BoundTrainingDatasetComposition:
    archive_path: Path
    crop: BoundTrainingCropMaterialization
    base: TrainingDetectionReviewBase
    binding: Mapping[str, Any]


def _validate_observation_join(
    base: TrainingDetectionReviewBase,
    *,
    keys: np.ndarray,
    source_frames: np.ndarray,
    boxes: np.ndarray,
    label: str,
) -> None:
    local_by_source = {
        int(source_frame): int(local_frame)
        for local_frame, source_frame in enumerate(base.original_frame_indices.tolist())
    }
    refined_by_key = {
        int(key): (int(frame), box)
        for key, frame, box in zip(
            base.refined_instance_keys.tolist(),
            base.refined_frame_indices.tolist(),
            base.refined_bbox_norm_coords,
            strict=True,
        )
    }
    for row, (key, source_frame, box) in enumerate(
        zip(keys.tolist(), source_frames.tolist(), boxes, strict=True)
    ):
        if int(source_frame) not in local_by_source:
            raise TrainingDatasetCompositionError(
                f"{label} row {row} source frame {source_frame} is absent from sampled full frames."
            )
        refined = refined_by_key.get(int(key))
        if refined is None:
            raise TrainingDatasetCompositionError(
                f"{label} row {row} instance_key={key} is absent from refined detection review."
            )
        local_frame, refined_box = refined
        if local_frame != local_by_source[int(source_frame)]:
            raise TrainingDatasetCompositionError(
                f"{label} row {row} frame lineage differs from refined detection review."
            )
        if not np.array_equal(np.asarray(box, dtype=np.float32), refined_box):
            raise TrainingDatasetCompositionError(
                f"{label} row {row} bbox_norm_coords differs from refined detection review."
            )


def _sha256_array(values: np.ndarray) -> str:
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(b"palette.training_dataset_identity.v1\x00")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\x00")
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(array).tobytes(order="C"))
    return digest.hexdigest()


def _selected_run(parent: Any, requested: str | None, *, family: str) -> str:
    if requested is not None:
        candidate = str(requested).strip()
    else:
        candidate = ""
        for attr in _SELECTOR_ORDER:
            value = parent.attrs.get(attr)
            if value is not None and str(value).strip():
                candidate = str(value).strip()
                break
    if not candidate or candidate not in parent:
        raise TrainingDatasetCompositionError(
            f"Training dataset has no selected {family} review run."
        )
    return candidate


def _instances(run: Any, *, family: str) -> Any:
    table = run.get("instances")
    if table is None:
        table = run
    missing = [
        name
        for name in ("frame_indices", "bbox_norm_coords", "instance_key")
        if name not in table
    ]
    if missing:
        raise TrainingDatasetCompositionError(
            f"{family} review run lacks stable multi-instance arrays: {missing}."
        )
    return table


def _read_detection_table(
    run: Any,
    *,
    family: str,
    frame_count: int,
    allow_float64_boxes: bool = False,
    require_key_order: bool = True,
    require_boxes_inside_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Read and check one detection table.

    ``require_key_order`` is the row order a reviewed table must have: by
    frame, then by ``instance_key``. The raw detector table is read without
    it. The detector publisher writes that table in frame order with the
    detector's own order inside a frame, its keys are minted from content, so
    two boxes on one frame are in key order only by chance, and a published
    run is never rewritten. The raw table must still be in frame order.

    ``require_boxes_inside_frame`` is the rule that a whole box lies on the
    frame. Without it a box must still be finite, have positive width and
    height, and have its centre, width and height in [0, 1]; see
    ``read_reviewed_box_table``.
    """

    table = _instances(run, family=family)
    frame_indices = np.asarray(table["frame_indices"][:])
    boxes = np.asarray(table["bbox_norm_coords"][:])
    keys = np.asarray(table["instance_key"][:])
    count = int(frame_indices.shape[0])
    if frame_indices.ndim != 1 or not np.issubdtype(frame_indices.dtype, np.integer):
        raise TrainingDatasetCompositionError(
            f"{family} frame_indices must be one integer vector."
        )
    allowed_box_dtypes = {np.dtype(np.float32)}
    if allow_float64_boxes:
        allowed_box_dtypes.add(np.dtype(np.float64))
    if boxes.shape != (count, 4) or boxes.dtype not in allowed_box_dtypes:
        raise TrainingDatasetCompositionError(
            f"{family} bbox_norm_coords must have shape ({count}, 4) and dtype "
            f"in {sorted(str(dtype) for dtype in allowed_box_dtypes)}."
        )
    boxes_source_dtype = str(boxes.dtype)
    boxes_source_digest = _sha256_array(boxes)
    boxes = np.asarray(boxes, dtype=np.float32)
    if count and require_boxes_inside_frame:
        half = np.float32(0.5)
        if (
            not np.isfinite(boxes).all()
            or np.any(boxes[:, 2:] <= 0)
            or np.any(boxes[:, :2] - boxes[:, 2:] * half < 0)
            or np.any(boxes[:, :2] + boxes[:, 2:] * half > 1)
        ):
            raise TrainingDatasetCompositionError(
                f"{family} bbox_norm_coords must remain finite, positive, and contained after float32 canonicalization."
            )
    elif count and (
        not np.isfinite(boxes).all()
        or np.any(boxes[:, 2:] <= 0)
        or np.any(boxes < 0)
        or np.any(boxes > 1)
    ):
        raise TrainingDatasetCompositionError(
            f"{family} bbox_norm_coords must remain finite, with positive width and "
            "height and every value in [0, 1], after float32 canonicalization."
        )
    if keys.shape != (count,) or keys.dtype != np.dtype(np.uint64):
        raise TrainingDatasetCompositionError(
            f"{family} instance_key must have exact uint64 shape ({count},)."
        )
    if np.unique(keys).shape[0] != count:
        raise TrainingDatasetCompositionError(
            f"{family} instance_key values must be unique."
        )
    if count and (
        int(frame_indices.min()) < 0 or int(frame_indices.max()) >= int(frame_count)
    ):
        raise TrainingDatasetCompositionError(
            f"{family} frame_indices are outside the sampled training frame axis."
        )
    if require_key_order:
        order = (
            np.lexsort((keys, frame_indices)) if count else np.empty(0, dtype=np.int64)
        )
        if count and not np.array_equal(order, np.arange(count, dtype=np.int64)):
            raise TrainingDatasetCompositionError(
                f"{family} rows must be sorted by frame_indices then instance_key."
            )
    elif count and np.any(np.diff(frame_indices.astype(np.int64)) < 0):
        raise TrainingDatasetCompositionError(
            f"{family} rows must be sorted by frame_indices."
        )
    return (
        np.asarray(frame_indices, dtype=np.int64),
        boxes,
        np.asarray(keys, dtype=np.uint64),
        boxes_source_dtype,
        boxes_source_digest,
    )


def read_reviewed_box_table(
    run: Any, *, frame_count: int, boxes_inside_frame: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """A reviewed box run's rows, under the checks of ``validate_training_detection_review_base``.

    Frame indices, boxes as float32, instance keys, the boxes' stored dtype
    and their digest. The rows must have integer frame indices inside the
    store's frame axis, one [cx, cy, w, h] box of float32 or float64 each,
    finite with positive width and height, a unique uint64 ``instance_key``
    each, and be ordered by frame then key.

    ``boxes_inside_frame=True`` adds the crop gate's rule that the whole box
    lies on the frame. ``False`` is for the reviewed boxes of a recovered
    store: a fish at the edge of the dish was boxed with its box running off
    the frame, and those boxes are carried unchanged. They are still required
    to have centre, width and height in [0, 1], which is what the recovery
    tools require of them (``seed_refined_detect_from_recovered_boxes``).
    """

    return _read_detection_table(
        run,
        family="refined-detect",
        frame_count=frame_count,
        allow_float64_boxes=True,
        require_boxes_inside_frame=boxes_inside_frame,
    )


def validate_selector_ineligible_candidate_receipt(
    root: Any,
    *,
    refined_run_id: str,
    review_status: Mapping[str, Any],
    frame_count: int,
    instance_count: int,
    detect_run_id: str | None = None,
) -> DetectionFrameSupervisionPlan:
    """Require a selector-ineligible approval's receipt to match the store now.

    The receipt ``accept_detect_review --selector-ineligible-candidate`` wrote
    must be complete and equal, field for field, to what the store's frame
    decisions and the run's rows give today: the bound frame-decision run must
    exist and digest to the recorded value, the run and the store must still
    be selector-ineligible, and no parent selector may name the run.
    ``frame_count`` is the store's frame axis; ``detect_run_id`` is the
    detector run a sampled store's review was made from, and is omitted for a
    store that has none. Returns the frame plan the receipt was checked against.

    The receipt holds the frame decisions' digest and the row and frame
    counts. It does not hold box coordinates, so this check does not show
    that a box is as it was when the run was approved; that is
    ``require_bound_boxes_if_bound``.
    """

    refined_parent = root["refined_detect_runs"]
    refined_run = refined_parent[refined_run_id]
    receipt = review_status.get("selector_ineligible_candidate_receipt")
    approval = review_status.get("authoritative_approval")
    if not isinstance(receipt, Mapping) or not isinstance(approval, Mapping):
        raise TrainingDatasetCompositionError(
            "Selector-ineligible detection approval lacks its candidate receipt."
        )
    decision_path = f"detect_frame_decision_runs/{refined_run_id}"
    if "instances" not in refined_run:
        # Acceptance writes a receipt only for the instances surface. (Before
        # this check was shared, a run without one failed here on a missing
        # array path; it is still refused.)
        raise TrainingDatasetCompositionError(
            "Selector-ineligible detection approval requires the refined "
            "instances surface."
        )
    table_prefix = f"refined_detect_runs/{refined_run_id}/instances"
    supervision = build_detection_frame_supervision_plan(
        root,
        bbox_path=f"{table_prefix}/bbox_norm_coords",
        frame_indices_path=f"{table_prefix}/frame_indices",
        n_frames=frame_count,
    )
    would_materialize = receipt.get("frame_decision_would_materialize")
    if type(would_materialize) is not bool:
        raise TrainingDatasetCompositionError(
            "Candidate receipt frame_decision_would_materialize must be boolean."
        )
    expected_receipt = {
        "schema_id": "palette.selector_ineligible_detection_review_receipt",
        "schema_version": 1,
        "status": "complete",
        "authority_scope": SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE,
        "source_refined_detect_run": refined_run_id,
        "frame_decision_path": decision_path,
        "frame_decision_digest": supervision.source_decision_digest,
        "frame_decision_would_materialize": would_materialize,
        "frame_count": frame_count,
        "instance_count": int(instance_count),
        "positive_frame_count": supervision.positive_frame_count,
        "negative_frame_count": supervision.negative_frame_count,
        "parent_selectors_updated": False,
        "stage_selector_eligible": False,
        "metadata_mode": "direct_mutable",
    }
    if dict(receipt) != expected_receipt:
        raise TrainingDatasetCompositionError(
            "Selector-ineligible detection approval receipt is stale or malformed."
        )
    if dict(approval) != {
        "status": "deferred_selector_ineligible",
        "reason_code": "CANDIDATE_ONLY",
        "run": refined_run_id,
    }:
        raise TrainingDatasetCompositionError(
            "Selector-ineligible detection approval must defer authoritative selection."
        )
    if (
        root.attrs.get("stage_selector_eligible") is not False
        or refined_run.attrs.get("stage_selector_eligible") is not False
        or root.attrs.get("training_artifact_status")
        not in {"review_complete", "complete"}
    ):
        raise TrainingDatasetCompositionError(
            "Selector-ineligible reviewed training artifacts must remain ineligible "
            "and be review-complete or complete."
        )
    run_names = {refined_run_id}
    parents = [refined_parent]
    if detect_run_id is not None:
        # A recovered store, and a store whose boxes were drawn from scratch,
        # have no detector run; any other sampled store names its own.
        run_names.add(detect_run_id)
        parents.insert(0, root["detect_runs"])
    for parent in parents:
        for selector in _SELECTOR_ORDER:
            if parent.attrs.get(selector) in run_names:
                raise TrainingDatasetCompositionError(
                    "Selector-ineligible review receipt conflicts with a parent selector."
                )
    return supervision


def require_bound_boxes_if_bound(
    refined_run: Any,
    *,
    run_name: str,
    review_status: Mapping[str, Any],
    frame_indices: np.ndarray,
    bbox_norm_coords: np.ndarray,
) -> str | None:
    """Hold the run's boxes against its box binding, when it carries one.

    A run accepted since ``accept_detect_review`` records a box binding, or
    bound later on crop-run evidence, carries
    ``fisheye.shared.detect_review_box_binding``. Its boxes must then be the
    bound boxes and the binding must be of the current review status. A run
    without a binding passes when its status does not say one was written, as
    every run accepted before bindings existed must: for such a run this
    check shows nothing about its boxes. A run without a binding whose status
    says its approval was made with one (``box_binding_schema_version``) is
    refused: the binding was removed. Returns how the binding was made, or
    ``None`` when there is none.
    """

    try:
        binding = read_box_binding_for_status(refined_run, review_status, run_name=run_name)
        if binding is None:
            return None
        return check_box_binding(
            binding,
            run_name=run_name,
            status=review_status,
            frame_indices=frame_indices,
            bbox_norm_coords=bbox_norm_coords,
        )
    except BoxBindingError as exc:
        raise TrainingDatasetCompositionError(str(exc)) from exc


def require_review_basis_still_holds(
    root: Any, refined_run: Any, review_status: Mapping[str, Any], *, run_name: str
) -> None:
    """Check again the review basis an accepted run names, when it names one.

    A run accepted without a review session rests on evidence its own record
    and the store carry (``fisheye.shared.detect_review_basis``). That
    evidence is checked at acceptance; it is checked again here, by the one
    function every consumer uses, so a run whose evidence no longer holds is
    not taken for crops or training. A run accepted after a review session
    names no basis and is not affected.
    """

    try:
        recheck_accepted_review_basis(root, refined_run, review_status)
    except ReviewBasisError as exc:
        raise TrainingDatasetCompositionError(
            f"refined_detect_runs/{run_name}: its review basis no longer holds: {exc}"
        ) from exc


def _from_scratch_start(
    refined_parent: Any, refined_run_id: str | None, *, frame_count: int
) -> dict[str, Any] | None:
    """The verified from-scratch record of the named run, or ``None``.

    ``None`` means the run is not a from-scratch start, and the caller
    applies the full rule: a detector run is required. Only a run the caller
    names is considered; a run found through a selector never is, since a
    from-scratch candidate is never selected. A run that carries the record
    but contradicts it is refused, never passed on to the other rule.
    """

    if refined_parent is None or refined_run_id is None:
        return None
    candidate = str(refined_run_id).strip()
    if not candidate or candidate not in refined_parent:
        return None
    run = refined_parent[candidate]
    if not declares_from_scratch_start(run):
        return None
    if run.attrs.get("stage_selector_eligible") is not False:
        raise TrainingDatasetCompositionError(
            f"Refined detection run {candidate!r} declares a from-scratch start "
            "but is not a selector-ineligible candidate."
        )
    try:
        return require_from_scratch_start(run, frame_count=frame_count)
    except FromScratchStartError as exc:
        raise TrainingDatasetCompositionError(
            f"Refined detection run {candidate!r} does not hold as a from-scratch "
            f"start: {exc}"
        ) from exc


def validate_training_detection_review_base(
    archive: str | Path,
    *,
    detect_run_id: str | None = None,
    refined_run_id: str | None = None,
) -> TrainingDetectionReviewBase:
    """Require sampled pixels plus canonical and refined detection-review rows.

    A store whose named refined run was drawn from scratch has no detector
    run: ``detect_run_id`` must then be ``None``, and the run must verify as
    a from-scratch start. Its rows are read in the order the review writer
    stores them (by frame, then by row id), because a drawn box's key is
    minted from its content and two boxes on one frame are in key order only
    by chance.
    """

    path = Path(archive).expanduser().resolve()
    root = open_zarr_group_direct(path, mode="r")
    if str(root.attrs.get("zarr_purpose") or "").strip().lower() != "training":
        raise TrainingDatasetCompositionError(
            "Detection review composition requires a training-purpose Zarr."
        )
    try:
        require_camera_frames(root, consumer="Crop publication")
    except TrainingBaseFramesError as exc:
        raise TrainingDatasetCompositionError(str(exc)) from exc
    raw = root.get("raw_video")
    if raw is None:
        raise TrainingDatasetCompositionError("Training Zarr lacks raw_video.")
    missing_raw = [
        name
        for name in ("images_full", "images_ds", "original_frame_indices")
        if name not in raw
    ]
    if missing_raw:
        raise TrainingDatasetCompositionError(
            f"Training Zarr lacks first-class full-frame review arrays: {missing_raw}."
        )
    images_full = raw["images_full"]
    images_ds = raw["images_ds"]
    original = np.asarray(raw["original_frame_indices"][:])
    if len(images_full.shape) not in {3, 4} or np.dtype(images_full.dtype) != np.uint8:
        raise TrainingDatasetCompositionError(
            "raw_video/images_full must be rank-3/4 uint8."
        )
    if len(images_ds.shape) not in {3, 4} or np.dtype(images_ds.dtype) != np.uint8:
        raise TrainingDatasetCompositionError(
            "raw_video/images_ds must be rank-3/4 uint8."
        )
    frame_count = int(images_full.shape[0])
    if int(images_ds.shape[0]) != frame_count:
        raise TrainingDatasetCompositionError(
            "images_full and images_ds must share one sampled frame axis."
        )
    if original.shape != (frame_count,) or not np.issubdtype(
        original.dtype, np.integer
    ):
        raise TrainingDatasetCompositionError(
            "raw_video/original_frame_indices must be one integer per sampled frame."
        )
    original = np.asarray(original, dtype=np.int64)
    if frame_count and (
        np.unique(original).shape[0] != frame_count
        or np.any(original[1:] <= original[:-1])
    ):
        raise TrainingDatasetCompositionError(
            "original_frame_indices must be unique and strictly increasing."
        )

    detect_parent = root.get("detect_runs")
    refined_parent = root.get("refined_detect_runs")
    from_scratch = _from_scratch_start(
        refined_parent, refined_run_id, frame_count=frame_count
    )
    detect_id: str | None
    if from_scratch is not None:
        if detect_run_id is not None:
            raise TrainingDatasetCompositionError(
                f"Refined detection run {refined_run_id!r} was drawn from scratch; "
                f"it has no detector run, but {detect_run_id!r} was named."
            )
        detect_id = None
        refined_id = str(refined_run_id).strip()
        reviewed_runs = [("refined-detect", refined_parent[refined_id])]
    else:
        if detect_parent is None or refined_parent is None:
            raise TrainingDatasetCompositionError(
                "Training Zarr must contain detect_runs and refined_detect_runs before crop enrichment."
            )
        detect_id = _selected_run(detect_parent, detect_run_id, family="detect")
        refined_id = _selected_run(
            refined_parent,
            refined_run_id,
            family="refined-detect",
        )
        reviewed_runs = [
            ("detect", detect_parent[detect_id]),
            ("refined-detect", refined_parent[refined_id]),
        ]
    for family, run in reviewed_runs:
        legacy_status_complete = str(run.attrs.get("status") or "").strip().lower() in {
            "complete",
            "completed",
        }
        if not legacy_status_complete and not is_run_complete(
            run, legacy_default=False
        ):
            raise TrainingDatasetCompositionError(
                f"Selected {family} review run is not complete."
            )
    review_status = refined_parent[refined_id].attrs.get("detect_review_status")
    if not isinstance(review_status, Mapping):
        raise TrainingDatasetCompositionError(
            "Refined detection review must be approved before crop enrichment."
        )
    review_state = str(review_status.get("state") or "").strip().lower()
    intended_use = str(review_status.get("intended_use") or "").strip().lower()
    if review_state != "approved" or intended_use not in {
        "training",
        "analysis_and_training",
    }:
        raise TrainingDatasetCompositionError(
            "Refined detection review must be approved for training before crop enrichment."
        )
    authority_scope = str(review_status.get("authority_scope") or "").strip()
    if (
        from_scratch is not None
        and authority_scope != SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE
    ):
        # The candidate receipt below is what shows every frame was decided.
        raise TrainingDatasetCompositionError(
            "A box run drawn from scratch must be accepted as a selector-ineligible "
            "training candidate (accept_detect_review --selector-ineligible-candidate)."
        )
    review_status_digest = canonical_json_sha256(dict(review_status))
    detect_row_count: int | None = None
    if detect_id is not None:
        detect_frames, _detect_boxes, _detect_keys, _detect_dtype, _detect_digest = (
            # Read for its row count only; see ``require_key_order``.
            _read_detection_table(
                detect_parent[detect_id],
                family="detect",
                frame_count=frame_count,
                require_key_order=False,
            )
        )
        detect_row_count = int(detect_frames.shape[0])
    (
        refined_frames,
        refined_boxes,
        refined_keys,
        refined_bbox_source_dtype,
        refined_bbox_source_digest,
    ) = _read_detection_table(
        refined_parent[refined_id],
        family="refined-detect",
        frame_count=frame_count,
        allow_float64_boxes=True,
        require_key_order=from_scratch is None,
    )
    if authority_scope == SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE:
        validate_selector_ineligible_candidate_receipt(
            root,
            refined_run_id=refined_id,
            review_status=review_status,
            frame_count=frame_count,
            instance_count=int(refined_frames.shape[0]),
            detect_run_id=detect_id,
        )
    require_bound_boxes_if_bound(
        refined_parent[refined_id],
        run_name=refined_id,
        review_status=review_status,
        frame_indices=refined_frames,
        bbox_norm_coords=refined_boxes,
    )
    require_review_basis_still_holds(root, refined_parent[refined_id], review_status, run_name=refined_id)
    return TrainingDetectionReviewBase(
        archive_path=path,
        frame_count=frame_count,
        original_frame_indices=original,
        detect_run_id=detect_id,
        refined_run_id=refined_id,
        refined_review_state=review_state,
        refined_review_intended_use=intended_use,
        refined_review_authority_scope=authority_scope,
        refined_review_status_digest=review_status_digest,
        detect_row_count=detect_row_count,
        refined_row_count=int(refined_frames.shape[0]),
        refined_bbox_source_dtype=refined_bbox_source_dtype,
        refined_bbox_source_digest=refined_bbox_source_digest,
        refined_instance_keys=refined_keys,
        refined_frame_indices=refined_frames,
        refined_bbox_norm_coords=refined_boxes,
        from_scratch_start_sha256=(
            str(from_scratch["record_sha256"]) if from_scratch is not None else None
        ),
    )


def validate_training_crop_source_join(
    base: TrainingDetectionReviewBase,
    *,
    source_zarr: str | Path,
    source_crop_run: str,
    source_instance_keys: list[int] | tuple[int, ...] | None = None,
) -> None:
    """Fail before materialization when the source crop cannot join review rows."""

    source = open_zarr_group_direct(Path(source_zarr).expanduser().resolve(), mode="r")
    parent = source.get("crop_runs")
    if parent is None or str(source_crop_run) not in parent:
        raise TrainingDatasetCompositionError(
            f"Source crop run not found: crop_runs/{source_crop_run}."
        )
    run = parent[str(source_crop_run)]
    required = ("instance_key", "bbox_norm_coords")
    missing = [name for name in required if name not in run]
    if missing:
        raise TrainingDatasetCompositionError(
            f"Source crop lacks detection-review join arrays: {missing}."
        )
    frame_name = (
        "source_acquisition_frame_index"
        if "source_acquisition_frame_index" in run
        else "frame_indices"
    )
    if frame_name not in run:
        raise TrainingDatasetCompositionError(
            "Source crop lacks source acquisition frame identity."
        )
    keys = np.asarray(run["instance_key"][:], dtype=np.uint64)
    source_frames = np.asarray(run[frame_name][:], dtype=np.int64)
    boxes = np.asarray(run["bbox_norm_coords"][:], dtype=np.float32)
    if source_instance_keys is not None:
        requested = {int(value) for value in source_instance_keys}
        source_indices = np.asarray(
            [index for index, key in enumerate(keys.tolist()) if int(key) in requested],
            dtype=np.int64,
        )
        observed = {int(keys[index]) for index in source_indices.tolist()}
        missing_keys = sorted(requested - observed)
        if missing_keys:
            raise TrainingDatasetCompositionError(
                f"Requested source instance keys are absent: {missing_keys[:10]}."
            )
        keys = keys[source_indices]
        source_frames = source_frames[source_indices]
        boxes = boxes[source_indices]
    _validate_observation_join(
        base,
        keys=keys,
        source_frames=source_frames,
        boxes=boxes,
        label="Source crop",
    )


def build_training_dataset_composition(
    archive: str | Path,
    *,
    crop_run_id: str,
    detect_run_id: str | None = None,
    refined_run_id: str | None = None,
    require_consolidated_crop: bool = True,
) -> tuple[
    TrainingDetectionReviewBase, BoundTrainingCropMaterialization, dict[str, Any]
]:
    """Build an exact cross-surface receipt and validate all observation joins."""

    base = validate_training_detection_review_base(
        archive,
        detect_run_id=detect_run_id,
        refined_run_id=refined_run_id,
    )
    crop = bind_training_crop_materialization(
        archive,
        run_id=str(crop_run_id),
        require_consolidated=require_consolidated_crop,
    )
    root = open_zarr_group_direct(base.archive_path, mode="r")
    crop_run = root[f"crop_runs/{crop_run_id}"]
    crop_keys = np.asarray(crop_run["instance_key"][:], dtype=np.uint64)
    crop_source_frames = np.asarray(crop_run["source_frame_indices"][:], dtype=np.int64)
    crop_boxes = np.asarray(crop_run["bbox_norm_coords"][:], dtype=np.float32)
    if crop_keys.shape != (crop.row_count,):
        raise TrainingDatasetCompositionError(
            "Crop instance_key length differs from materialized pixels."
        )
    _validate_observation_join(
        base,
        keys=crop_keys,
        source_frames=crop_source_frames,
        boxes=crop_boxes,
        label="Crop",
    )

    payload = {
        "schema_id": TRAINING_DATASET_COMPOSITION_SCHEMA_ID,
        "schema_version": TRAINING_DATASET_COMPOSITION_SCHEMA_VERSION,
        "status": "complete",
        "review_surfaces": {
            "detection": {
                "full_frame_path": "raw_video/images_full",
                "display_frame_path": "raw_video/images_ds",
                "original_frame_indices_path": "raw_video/original_frame_indices",
                "detect_run": base.detect_run_id,
                "refined_detect_run": base.refined_run_id,
                "review_state": base.refined_review_state,
                "review_intended_use": base.refined_review_intended_use,
                "review_authority_scope": base.refined_review_authority_scope,
                "review_status_digest": base.refined_review_status_digest,
                "detect_row_count": base.detect_row_count,
                "refined_row_count": base.refined_row_count,
                "refined_bbox_source_dtype": base.refined_bbox_source_dtype,
                "refined_bbox_source_digest": base.refined_bbox_source_digest,
                "canonical_crop_bbox_dtype": "float32",
                "row_identity": "instance_key",
            },
            "crop": {
                "run": str(crop_run_id),
                "row_count": crop.row_count,
                "roi_shape": list(crop.roi_shape),
                "binding_digest": crop.binding["payload_digest"],
                "source_join": "instance_key_and_original_frame_index_and_bbox_v1",
            },
            "keypoints": {"status": "candidate_finalization_pending"},
            "subject_masks": {"status": "candidate_finalization_pending"},
        },
        "identity_digests": {
            "original_frame_indices": _sha256_array(base.original_frame_indices),
            "refined_instance_keys": _sha256_array(base.refined_instance_keys),
            "crop_instance_keys": _sha256_array(crop_keys),
            "crop_source_frame_indices": _sha256_array(crop_source_frames),
        },
        "stage_selector_eligible": False,
        "registry_activation": "deferred",
    }
    if base.from_scratch_start_sha256 is not None:
        # A store whose boxes were drawn from scratch: detect_run and
        # detect_row_count above are null, and the record says why. Stores
        # with a detector run keep the version 1 record, byte for byte.
        payload["schema_version"] = (
            TRAINING_DATASET_COMPOSITION_FROM_SCRATCH_SCHEMA_VERSION
        )
        payload["review_surfaces"]["detection"]["box_start"] = {
            "kind": FROM_SCRATCH_START_KIND,
            "record": (
                f"refined_detect_runs/{base.refined_run_id}@{FROM_SCRATCH_START_ATTR}"
            ),
            "record_sha256": base.from_scratch_start_sha256,
        }
    return (
        base,
        crop,
        {
            "payload": payload,
            "payload_digest": canonical_json_sha256(payload),
        },
    )


def bind_training_dataset_composition(
    archive: str | Path,
    *,
    crop_run_id: str,
    detect_run_id: str | None = None,
    refined_run_id: str | None = None,
) -> BoundTrainingDatasetComposition:
    """Validate the persisted direct and consolidated composition receipt."""

    path = Path(archive).expanduser().resolve()
    base, crop, expected = build_training_dataset_composition(
        path,
        crop_run_id=crop_run_id,
        detect_run_id=detect_run_id,
        refined_run_id=refined_run_id,
        require_consolidated_crop=True,
    )
    direct = open_zarr_group_direct(path, mode="r")
    persisted = direct.attrs.get(TRAINING_DATASET_COMPOSITION_ATTRIBUTE)
    if not isinstance(persisted, Mapping) or dict(persisted) != expected:
        raise TrainingDatasetCompositionError(
            "Direct training dataset composition receipt is absent or stale."
        )
    consolidated = zarr.open_group(str(path), mode="r", use_consolidated=True)
    consolidated_value = consolidated.attrs.get(TRAINING_DATASET_COMPOSITION_ATTRIBUTE)
    if (
        not isinstance(consolidated_value, Mapping)
        or dict(consolidated_value) != expected
    ):
        raise TrainingDatasetCompositionError(
            "Consolidated training dataset composition receipt is absent or stale."
        )
    return BoundTrainingDatasetComposition(
        archive_path=path,
        crop=crop,
        base=base,
        binding=expected,
    )


__all__ = [
    "BoundTrainingDatasetComposition",
    "TRAINING_DATASET_COMPOSITION_ATTRIBUTE",
    "TRAINING_DATASET_COMPOSITION_FROM_SCRATCH_SCHEMA_VERSION",
    "TRAINING_DATASET_COMPOSITION_SCHEMA_ID",
    "TRAINING_DATASET_COMPOSITION_SCHEMA_VERSION",
    "TrainingDatasetCompositionError",
    "TrainingDetectionReviewBase",
    "bind_training_dataset_composition",
    "build_training_dataset_composition",
    "SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE",
    "read_reviewed_box_table",
    "require_bound_boxes_if_bound",
    "require_review_basis_still_holds",
    "validate_selector_ineligible_candidate_receipt",
    "validate_training_detection_review_base",
    "validate_training_crop_source_join",
]
