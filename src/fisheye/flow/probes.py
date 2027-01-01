"""Named validators and gates for ``fisheye.flow.chain``.

A chain definition names a validator for every step and may name a gate. The
names resolve here and nowhere else, so a definition or a campaign config can
never point the runner at arbitrary code.

A probe is a thin call into a validator Palette already has. It is given the
task values the definition lists for it, opens the evidence itself, and

- returns the evidence digest (64 lowercase hex characters) when the claim
  holds, or
- raises ``ProbeNotSatisfied`` saying why it does not.

Nothing here is written for the runner's convenience: a probe must not decide
anything its underlying validator does not already decide. Adding an entry is
a code change with a test.

Imports of the validators are deferred to the call, so that loading a chain
definition (which only needs the names) stays cheap.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

Probe = Callable[[Mapping[str, str]], str]

# The chain passes the digest a step's gate accepted to that step's validator
# under this key (``fisheye.flow.chain.GATE_EVIDENCE_KEY``).
GATE_EVIDENCE_KEY = "gate_evidence_digest"


class ProbeNotSatisfied(ValueError):
    """The evidence does not (yet) support the claim; the reason is the message."""


def _digest(document: Any) -> str:
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _store(values: Mapping[str, str]) -> Path:
    store = Path(values["training_zarr"])
    if not (store / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"training store is absent: {store}")
    return store


def _open(path: Path) -> Any:
    from fisheye.shared.zarr_helpers import open_zarr_group_direct

    return open_zarr_group_direct(path, mode="r")


# --------------------------------------------------------------------------
# the training-store chain (workflows/chains/training_store.json)


def sampled_training_base(values: Mapping[str, str]) -> str:
    """The store is a published base holding exactly the sealed frame list."""

    from fisheye.shared.sampled_training_frame_list import read_sampled_training_frame_list
    from fisheye.training.training_base_publication import validate_sampled_training_base

    store = _store(values)
    frame_list = Path(values["frame_list"])
    if not frame_list.is_file() or _sha256_file(frame_list) != values["frame_list_sha256"]:
        raise ProbeNotSatisfied(f"the frame list is not the one the task sealed: {frame_list}")
    try:
        report = validate_sampled_training_base(
            store,
            source_frame_count=int(values["source_frame_count"]),
            frame_step=None,
            skip_tail_frames=0,
            frame_list=read_sampled_training_frame_list(frame_list),
        )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ProbeNotSatisfied(f"not a valid sampled training base: {exc}") from exc
    publication = _open(store).attrs.get("sampled_training_base_publication")
    if not isinstance(publication, Mapping) or publication.get("publication_status") != "complete":
        raise ProbeNotSatisfied("the base carries no complete publication record")
    return _digest({"validation": report, "publication": dict(publication),
                    "frame_list_sha256": values["frame_list_sha256"]})


def sampled_training_detection_run(values: Mapping[str, str]) -> str:
    """The detector run binds to the store and was made by the sealed model."""

    from fisheye.shared.zarr.sampled_training_detection_publication import (
        SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR,
        validate_sampled_training_detection_run,
    )

    store = _store(values)
    run_path = store / "detect_runs" / values["detect_run"]
    if not (run_path / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"detector run is absent: {run_path}")
    result = validate_sampled_training_detection_run(run_path, archive=store)
    if not result.get("valid"):
        raise ProbeNotSatisfied("; ".join(result.get("errors") or ["detector run is not valid"]))
    manifest = _open(run_path).attrs[SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR]
    try:
        spec = json.loads(Path(values["detector_model_spec"]).read_text(encoding="utf-8"))
        sealed_model = str(spec["model"]["run_id"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProbeNotSatisfied(f"the sealed model spec is unreadable: {exc}") from exc
    ran_model = str(manifest["payload"]["source_artifact"].get("model_registry_run_id"))
    if ran_model != sealed_model:
        raise ProbeNotSatisfied(
            f"the detector run was made by model {ran_model!r}, not the sealed {sealed_model!r}"
        )
    return str(manifest["payload_digest"])


def refined_detect_review_run(values: Mapping[str, str]) -> str:
    """The review run is well formed and was made from the sealed detector run."""

    from fisheye.utils.validate_refined_detect_run import validate_refined_detect_run

    store = _store(values)
    run_path = store / "refined_detect_runs" / values["refined_run"]
    if not (run_path / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"review run is absent: {run_path}")
    result = validate_refined_detect_run(
        store, refined_family_path="refined_detect_runs", run_name=values["refined_run"]
    )
    if result.get("status") != "ok":
        raise ProbeNotSatisfied("; ".join(result.get("errors") or ["review run is not valid"]))
    if result.get("source_detect_run") != values["detect_run"]:
        raise ProbeNotSatisfied(
            f"the review run was made from {result.get('source_detect_run')!r}, "
            f"not the sealed detector run {values['detect_run']!r}"
        )
    return _digest({key: result[key] for key in (
        "run_name", "source_detect_run", "row_counts", "identity_validation", "validations",
    )})


def _review_evidence(values: Mapping[str, str]) -> tuple[Any, str]:
    from fisheye.shared.zarr.training_dataset_composition import (
        validate_training_detection_review_base,
    )

    store = _store(values)
    try:
        base = validate_training_detection_review_base(
            store, detect_run_id=values["detect_run"], refined_run_id=values["refined_run"]
        )
    except (ValueError, KeyError, OSError) as exc:
        raise ProbeNotSatisfied(str(exc)) from exc
    return base, _digest({
        "detect_run": base.detect_run_id,
        "refined_run": base.refined_run_id,
        "review_status_digest": base.refined_review_status_digest,
        "refined_bbox_source_digest": base.refined_bbox_source_digest,
    })


def detection_review_approved(values: Mapping[str, str]) -> str:
    """Gate: a person's box review of this store is approved for training."""

    return _review_evidence(values)[1]


def _crops_bound_to_review(
    values: Mapping[str, str], review: tuple[Any, str], *, detect_run: str | None
) -> Any:
    """The crop run's composition, bound to the review the gate accepted."""

    from fisheye.shared.zarr.training_crop_materialization import (
        TrainingCropMaterializationError,
    )
    from fisheye.shared.zarr.training_dataset_composition import (
        bind_training_dataset_composition,
    )

    store = _store(values)
    base, evidence = review
    if evidence != values[GATE_EVIDENCE_KEY]:
        raise ProbeNotSatisfied("the store's review changed after the gate accepted it")
    try:
        bound = bind_training_dataset_composition(
            store,
            crop_run_id=values["crop_run"],
            detect_run_id=detect_run,
            refined_run_id=values["refined_run"],
        )
    except (ValueError, KeyError, OSError, TrainingCropMaterializationError) as exc:
        raise ProbeNotSatisfied(f"the crops do not bind to the store's review: {exc}") from exc
    recorded = bound.binding["payload"]["review_surfaces"]["detection"]["review_status_digest"]
    if recorded != base.refined_review_status_digest:
        raise ProbeNotSatisfied("the crops were built from another review")
    return bound


def _require_crop_run_present(values: Mapping[str, str]) -> None:
    store = _store(values)
    if not (store / "crop_runs" / values["crop_run"] / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"crop run is absent: {store / 'crop_runs' / values['crop_run']}")


def training_store_crop_run(values: Mapping[str, str]) -> str:
    """The store's crops bind to the review the gate accepted."""

    _require_crop_run_present(values)
    bound = _crops_bound_to_review(
        values, _review_evidence(values), detect_run=values["detect_run"]
    )
    return str(bound.binding["payload_digest"])


# --------------------------------------------------------------------------
# the mask-seed chain (docs/design/2026-12-20-sam3-mask-seeds)


def promptable_mask_seed_intermediate(values: Mapping[str, str]) -> str:
    """The ``infer`` step's job intermediate belongs to the sealed crop run.

    Row count and every ``source_row_signature`` row equal the crop run's; the
    file's own payload digest holds. Returns the file's sha256.
    """

    from fisheye.segmentation.promptable_mask_seed_intermediate import (
        SeedIntermediateError,
        check_seed_intermediate_against_crop_run,
        read_seed_intermediate,
    )

    store = _store(values)
    crop_run = values["crop_run"]
    if not (store / "crop_runs" / crop_run / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"crop run is absent: {store / 'crop_runs' / crop_run}")
    path = Path(values["seed_intermediate"])
    if not path.is_file():
        raise ProbeNotSatisfied(f"seed intermediate is absent: {path}")
    try:
        intermediate = read_seed_intermediate(path)
        if str(intermediate.header["store_path"]) != str(store):
            raise SeedIntermediateError(
                f"intermediate was made from store {intermediate.header['store_path']!r}, "
                f"not {str(store)!r}"
            )
        check_seed_intermediate_against_crop_run(
            intermediate, _open(store)["crop_runs"][crop_run], crop_run=crop_run
        )
    except (SeedIntermediateError, KeyError, OSError) as exc:
        raise ProbeNotSatisfied(f"not the sealed crop run's seed intermediate: {exc}") from exc
    return intermediate.file_sha256


def subject_mask_seed_run(values: Mapping[str, str]) -> str:
    """The ``seed`` step's ``subject_mask_runs/<run>`` is valid and bound to the sealed model."""

    from fisheye.segmentation.subject_mask_seed_validation import (
        SubjectMaskSeedValidationError,
        validate_subject_mask_seed_run,
    )

    store = _store(values)
    run_path = store / "subject_mask_runs" / values["seed_run"]
    if not (run_path / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"seed run is absent: {run_path}")
    try:
        return validate_subject_mask_seed_run(
            store,
            run=values["seed_run"],
            crop_run=values["crop_run"],
            model_run_id=values["model_run_id"],
            weights_sha256=values["model_weights_sha256"],
            model_status_at_seal=values["model_status_at_seal"],
            score_threshold=float(values["score_threshold"]),
            part_outside_body_max_fraction=float(values["part_outside_body_max_fraction"]),
            base_weights_sha256=values["model_base_weights_sha256"],
            environment_identity_sha256=values["sam3_identity_sha256"],
            prompt_recipe_id=values["prompt_recipe_id"],
            intermediate_path=values["seed_intermediate"],
            crop_pixel_contract=values["crop_pixel_contract"],
            crop_source_compression=values["crop_source_compression"],
            crop_row_naming=values["crop_row_naming"],
            seed_recipe_id=values["seed_recipe_id"],
            trained_on_override=values["trained_on_override"],
            seed_rule_parameters=values["seed_rule_parameters"],
        )
    except (SubjectMaskSeedValidationError, ValueError) as exc:
        raise ProbeNotSatisfied(f"not a valid seed run: {exc}") from exc


def refined_subject_mask_editable_run(values: Mapping[str, str]) -> str:
    """The ``editable_run`` step's run passes the refined contract and carries its seed's validity.

    Calls ``validate_refined_subject_mask_contract`` and
    ``check_editable_run_seed_validity``, and requires the run to name the
    sealed seed run as its source. A seed sealed with the recorded trained-on
    override must have its record on the editable run too, naming the seed;
    an editable run of any other seed must carry none.
    """

    from fisheye.shared.subject_mask_seed_validity import (
        SeedValidityError,
        check_editable_run_seed_validity,
        check_editable_run_trained_on_override,
    )
    from fisheye.utils.validate_refined_subject_mask_contract import (
        validate_refined_subject_mask_contract,
    )

    store = _store(values)
    run, seed_run = values["editable_run"], values["seed_run"]
    run_path = store / "refined_subject_masks_runs" / run
    if not (run_path / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"editable run is absent: {run_path}")
    report = validate_refined_subject_mask_contract(store, run_name=run)
    if not report.get("valid") or report.get("run_name") != run:
        errors = [str(issue.get("message")) for issue in report.get("errors") or []]
        raise ProbeNotSatisfied("; ".join(errors) or f"editable run {run!r} is not valid")
    from fisheye.segmentation.subject_mask_seed_validation import (
        SubjectMaskSeedValidationError,
        require_published_run_view,
    )

    try:
        published_view = require_published_run_view(
            store, stage="refined_subject_masks_runs", run_name=run
        )
    except SubjectMaskSeedValidationError as exc:
        raise ProbeNotSatisfied(f"the editable run is not published: {exc}") from exc
    root = _open(store)
    source = root["refined_subject_masks_runs"][run].attrs.get("source_subject_mask_run")
    if source != seed_run:
        raise ProbeNotSatisfied(
            f"the editable run was made from {source!r}, not the sealed seed run {seed_run!r}"
        )
    try:
        carried = check_editable_run_seed_validity(root, editable_run=run, seed_run=seed_run)
    except SeedValidityError as exc:
        raise ProbeNotSatisfied(f"the editable run does not carry its seed's validity: {exc}") from exc
    try:
        override = check_editable_run_trained_on_override(root, editable_run=run, seed_run=seed_run)
    except SeedValidityError as exc:
        raise ProbeNotSatisfied(
            f"the editable run does not carry its seed's trained-on override: {exc}") from exc
    return _digest({
        # Only for a seed sealed with the override, so every other digest is unchanged.
        **({"trained_on_override": override} if override is not None else {}),
        "run_name": run,
        "seed_run": seed_run,
        "mask_labels": report["mask_labels"],
        "available_components": report["available_components"],
        "warnings": report["warnings"],
        "seed_validity": carried,
        "published_view": published_view,
    })


# --------------------------------------------------------------------------
# the recovered-training-store chain (workflows/chains/recovered_training_store.json)


def recovered_training_frame_base(values: Mapping[str, str]) -> str:
    """The store holds a valid recovered frame base of the sealed camera frame size."""

    from fisheye.shared.zarr.training_base_frames import RECOVERED_BASE_PUBLICATION_ATTR
    from fisheye.training.recovered_training_frame_base import (
        validate_recovered_training_frame_base,
    )

    store = _store(values)
    try:
        report = validate_recovered_training_frame_base(store)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise ProbeNotSatisfied(f"not a valid recovered training frame base: {exc}") from exc
    sealed = [int(values["camera_frame_height"]), int(values["camera_frame_width"])]
    if list(report["camera_frame_shape_hw"]) != sealed:
        raise ProbeNotSatisfied(
            f"the base declares a {report['camera_frame_shape_hw']} camera frame, not the sealed {sealed}"
        )
    record = _open(store).attrs[RECOVERED_BASE_PUBLICATION_ATTR]
    return _digest({"validation": report, "publication": dict(record)})


def _valid_refined_run(store: Path, run: str) -> Any:
    from fisheye.utils.validate_refined_detect_run import validate_refined_detect_run

    run_path = store / "refined_detect_runs" / run
    if not (run_path / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"box run is absent: {run_path}")
    # These runs are seeded from the store's own recovered data, so there is
    # no detector run for the validator to resolve; everything else is checked.
    result = validate_refined_detect_run(
        store, refined_family_path="refined_detect_runs", run_name=run,
        require_source_detect_exists=False,
    )
    if result.get("status") != "ok":
        raise ProbeNotSatisfied("; ".join(result.get("errors") or ["box run is not valid"]))
    return _open(run_path)


def recovered_boxes_run(values: Mapping[str, str]) -> str:
    """The run holds the store's recovered reviewed boxes, unchanged."""

    import numpy as np

    from fisheye.shared.detect_review_basis import (
        RECOVERED_BOXES_SCHEMA_ID,
        SOURCE_RECOVERED_BOXES_ATTR,
    )

    store = _store(values)
    group = _valid_refined_run(store, values["boxes_run"])
    record = group.attrs.get(SOURCE_RECOVERED_BOXES_ATTR)
    if not isinstance(record, Mapping) or record.get("schema_id") != RECOVERED_BOXES_SCHEMA_ID:
        raise ProbeNotSatisfied("the run was not made from the store's recovered boxes")
    root = _open(store)
    recovered = np.asarray(root[str(record["boxes"])][:], dtype=np.float32)
    written = np.asarray(group["instances/bbox_norm_coords"][:], dtype=np.float32)
    if (
        root.attrs.get("array_sha256", {}).get(str(record["boxes"])) != record.get("boxes_sha256")
        or written.shape != recovered.shape
        or not np.array_equal(written, recovered)
    ):
        raise ProbeNotSatisfied("the run's boxes are not the store's recovered boxes")
    return _digest({"record": dict(record), "boxes": int(written.shape[0])})


def recovered_anchor_boxes_run(values: Mapping[str, str]) -> str:
    """The run was seeded from recovered pose rows that all passed the placement check."""

    from fisheye.shared.detect_review_basis import (
        ANCHOR_BOXES_SCHEMA_ID,
        ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE,
        SOURCE_KEYPOINT_ANCHOR_ATTR,
    )

    store = _store(values)
    group = _valid_refined_run(store, values["anchor_run"])
    record = group.attrs.get(SOURCE_KEYPOINT_ANCHOR_ATTR)
    if (
        not isinstance(record, Mapping)
        or record.get("schema_id") != ANCHOR_BOXES_SCHEMA_ID
        or record.get("keypoint_source_kind") != ANCHOR_KEYPOINT_SOURCE_RECOVERED_POSE
    ):
        raise ProbeNotSatisfied("the run was not seeded from the store's recovered pose rows")
    check = record.get("placement_check")
    rows = int(group["instances/frame_indices"].shape[0])
    if (
        record.get("anchor") != values["anchor"]
        or record.get("source_refined_run") != f"refined_detect_runs/{values['boxes_run']}"
        or not isinstance(check, Mapping)
        or check.get("rows_failed") != 0
        or check.get("rows_checked") != rows
        or record.get("box_count") != rows
    ):
        raise ProbeNotSatisfied(
            "the run is not the sealed anchor on the sealed box run with every row "
            "passing the placement check"
        )
    return _digest({"record": dict(record), "boxes": rows})


def _accepted_on_basis(values: Mapping[str, str], *, run_key: str, note_key: str,
                       basis: str, method: str) -> str:
    from fisheye.shared.detect_review_basis import (
        REVIEW_BASIS_EVIDENCE_KEY,
        REVIEW_BASIS_KEY,
        ReviewBasisError,
        review_basis_evidence,
    )
    from fisheye.shared.zarr.detection_frame_supervision import (
        DetectionFrameSupervisionError,
        build_detection_frame_supervision_plan,
    )
    from fisheye.shared.zarr.training_base_frames import read_training_base_frames

    store = _store(values)
    run = values[run_key]
    group = _valid_refined_run(store, run)
    status = group.attrs.get("detect_review_status")
    if not isinstance(status, Mapping):
        raise ProbeNotSatisfied(f"box run {run!r} is not accepted")
    wanted = {
        "state": "approved",
        "intended_use": "training",
        "method": method,
        REVIEW_BASIS_KEY: basis,
        "reviewer": values["reviewer"],
        "notes": values[note_key],
        "authority_scope": "selector_ineligible_training_candidate",
    }
    differing = sorted(key for key, value in wanted.items() if status.get(key) != value)
    if differing:
        raise ProbeNotSatisfied(
            f"box run {run!r} is not accepted as the task sealed it (differs in {differing})"
        )
    root = _open(store)
    try:
        # The record must still support the basis, the boxes must still be the
        # ones the tool wrote, and every frame must have a box.
        review_basis_evidence(group, basis, root=root)
        frames = read_training_base_frames(root)
        plan = build_detection_frame_supervision_plan(
            root,
            bbox_path=f"refined_detect_runs/{run}/instances/bbox_norm_coords",
            frame_indices_path=f"refined_detect_runs/{run}/instances/frame_indices",
            n_frames=frames.frame_count,
        )
    except (ReviewBasisError, DetectionFrameSupervisionError, ValueError, KeyError) as exc:
        raise ProbeNotSatisfied(f"the acceptance of {run!r} does not hold: {exc}") from exc
    receipt = status.get("selector_ineligible_candidate_receipt")
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("status") != "complete"
        or plan.source_decision_digest is None
        or receipt.get("frame_decision_digest") != plan.source_decision_digest
        or plan.positive_frame_count != frames.frame_count
    ):
        raise ProbeNotSatisfied(
            f"the acceptance receipt of {run!r} does not match the store's frame decisions"
        )
    return _digest({"status": dict(status), REVIEW_BASIS_EVIDENCE_KEY: status.get(REVIEW_BASIS_EVIDENCE_KEY)})


def recovered_boxes_accepted(values: Mapping[str, str]) -> str:
    """The recovered boxes are accepted on their historical review, as sealed."""

    return _accepted_on_basis(
        values, run_key="boxes_run", note_key="boxes_acceptance_note",
        basis="recovered_historical_review", method="manual",
    )


def recovered_anchor_boxes_accepted(values: Mapping[str, str]) -> str:
    """The anchor boxes are accepted as derived from reviewed keypoints, as sealed."""

    return _accepted_on_basis(
        values, run_key="anchor_run", note_key="anchor_acceptance_note",
        basis="derived_from_reviewed_keypoints", method="algorithmic",
    )


def recovered_pose_rows_cover_every_frame(values: Mapping[str, str]) -> str:
    """Gate: every frame of the store has a reviewed pose row.

    Acceptance needs a box on every frame, so a store with a frame that has
    no reviewed point takes no anchor run. Such a store waits here.
    """

    import numpy as np

    root = _open(_store(values))
    frames = int(root["recovered_sources/detect/images_ds"].shape[0])
    if "recovered_sources/pose" not in root:
        raise ProbeNotSatisfied(f"the store holds no reviewed pose rows ({frames} frames)")
    rows = np.unique(np.asarray(root["recovered_sources/pose/detect_local_row"][:], dtype=np.int64))
    if not np.array_equal(rows, np.arange(frames, dtype=np.int64)):
        raise ProbeNotSatisfied(
            f"{frames - int(rows.size)} of {frames} frames have no reviewed pose row"
        )
    return _digest({
        "frames": frames,
        "detect_local_row_sha256": root.attrs.get("array_sha256", {}).get(
            "recovered_sources/pose/detect_local_row"
        ),
    })


# --------------------------------------------------------------------------
# the full-frame training-store chain (workflows/chains/full_frame_training_store.json)


def from_scratch_refined_detect_run(values: Mapping[str, str]) -> str:
    """The box run was started from scratch on this store, for the sealed reason.

    Holds before and after a person draws boxes: the run must stay a
    from-scratch run (nothing from a detector in it), not stay empty.
    """

    from fisheye.shared.refined_detect_from_scratch import (
        FromScratchStartError,
        require_from_scratch_start,
    )

    store = _store(values)
    group = _valid_refined_run(store, values["refined_run"])
    root = _open(store)
    if "raw_video" not in root or "images_full" not in root["raw_video"]:
        raise ProbeNotSatisfied("the store holds no raw_video/images_full")
    try:
        start = require_from_scratch_start(
            group, frame_count=int(root["raw_video/images_full"].shape[0])
        )
    except FromScratchStartError as exc:
        raise ProbeNotSatisfied(f"not a from-scratch box run: {exc}") from exc
    if start["record"]["reason"] != values["box_start_reason"]:
        raise ProbeNotSatisfied(
            "the box run was not started for the reason the task sealed"
        )
    return _digest({"run": values["refined_run"], "record": start["record"]})


def _from_scratch_review_evidence(values: Mapping[str, str]) -> tuple[Any, str]:
    from fisheye.shared.refined_detect_from_scratch import declares_from_scratch_start
    from fisheye.shared.zarr.training_dataset_composition import (
        validate_training_detection_review_base,
    )

    store = _store(values)
    run_path = store / "refined_detect_runs" / values["refined_run"]
    if not (run_path / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"box run is absent: {run_path}")
    if not declares_from_scratch_start(_open(run_path)):
        # This chain seals no detector run, so it never binds one by selector.
        raise ProbeNotSatisfied(
            f"box run {values['refined_run']!r} is not a from-scratch start"
        )
    try:
        base = validate_training_detection_review_base(
            store, detect_run_id=None, refined_run_id=values["refined_run"]
        )
    except (ValueError, KeyError, OSError) as exc:
        raise ProbeNotSatisfied(str(exc)) from exc
    if base.from_scratch_start_sha256 is None or base.detect_run_id is not None:
        raise ProbeNotSatisfied(
            f"box run {values['refined_run']!r} is not a from-scratch start"
        )
    return base, _digest({
        "refined_run": base.refined_run_id,
        "box_start_record_sha256": base.from_scratch_start_sha256,
        "review_status_digest": base.refined_review_status_digest,
        "refined_bbox_source_digest": base.refined_bbox_source_digest,
    })


def from_scratch_detection_review_approved(values: Mapping[str, str]) -> str:
    """Gate: a person drew this store's boxes from scratch and the review is approved for training."""

    return _from_scratch_review_evidence(values)[1]


def full_frame_training_store_crop_run(values: Mapping[str, str]) -> str:
    """The crops were cut from the store's full frames at the sealed size, from the accepted review."""

    from fisheye.shared.zarr.training_crop_materialization import (
        SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER,
    )

    _require_crop_run_present(values)
    bound = _crops_bound_to_review(
        values, _from_scratch_review_evidence(values), detect_run=None
    )
    run = _open(_store(values) / "crop_runs" / values["crop_run"])
    provider = run.attrs.get("training_materialization_provider")
    if provider != SAMPLED_TRAINING_IMAGES_FULL_MATERIALIZATION_PROVIDER:
        raise ProbeNotSatisfied(
            f"the crops were made by {provider!r}, not cut from the store's full frames"
        )
    size = int(values["crop_roi_size"])
    if tuple(int(value) for value in bound.crop.roi_shape) != (size, size):
        raise ProbeNotSatisfied(
            f"the crops are {list(bound.crop.roi_shape)} pixels, not the sealed {size} x {size}"
        )
    return str(bound.binding["payload_digest"])


# Step validators: "this step's destination is published and valid".
VALIDATORS: dict[str, Probe] = {
    "sampled_training_base": sampled_training_base,
    "sampled_training_detection_run": sampled_training_detection_run,
    "refined_detect_review_run": refined_detect_review_run,
    "training_store_crop_run": training_store_crop_run,
    "promptable_mask_seed_intermediate": promptable_mask_seed_intermediate,
    "subject_mask_seed_run": subject_mask_seed_run,
    "refined_subject_mask_editable_run": refined_subject_mask_editable_run,
    "recovered_training_frame_base": recovered_training_frame_base,
    "recovered_boxes_run": recovered_boxes_run,
    "recovered_boxes_accepted": recovered_boxes_accepted,
    "recovered_anchor_boxes_run": recovered_anchor_boxes_run,
    "recovered_anchor_boxes_accepted": recovered_anchor_boxes_accepted,
    "from_scratch_refined_detect_run": from_scratch_refined_detect_run,
    "full_frame_training_store_crop_run": full_frame_training_store_crop_run,
}

# Gates: "this recording may proceed", decided from validated evidence in the
# store (for example an accepted review). A gate never waits and is never
# written by the runner.
GATES: dict[str, Probe] = {
    "detection_review_approved": detection_review_approved,
    "recovered_pose_rows_cover_every_frame": recovered_pose_rows_cover_every_frame,
    "from_scratch_detection_review_approved": from_scratch_detection_review_approved,
}


__all__ = ["GATES", "GATE_EVIDENCE_KEY", "Probe", "ProbeNotSatisfied", "VALIDATORS"]
