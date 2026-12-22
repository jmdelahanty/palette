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


def training_store_crop_run(values: Mapping[str, str]) -> str:
    """The store's crops bind to the review the gate accepted."""

    from fisheye.shared.zarr.training_crop_materialization import (
        TrainingCropMaterializationError,
    )
    from fisheye.shared.zarr.training_dataset_composition import (
        bind_training_dataset_composition,
    )

    store = _store(values)
    if not (store / "crop_runs" / values["crop_run"] / "zarr.json").is_file():
        raise ProbeNotSatisfied(f"crop run is absent: {store / 'crop_runs' / values['crop_run']}")
    base, evidence = _review_evidence(values)
    if evidence != values[GATE_EVIDENCE_KEY]:
        raise ProbeNotSatisfied("the store's review changed after the gate accepted it")
    try:
        bound = bind_training_dataset_composition(
            store,
            crop_run_id=values["crop_run"],
            detect_run_id=values["detect_run"],
            refined_run_id=values["refined_run"],
        )
    except (ValueError, KeyError, OSError, TrainingCropMaterializationError) as exc:
        raise ProbeNotSatisfied(f"the crops do not bind to the store's review: {exc}") from exc
    recorded = bound.binding["payload"]["review_surfaces"]["detection"]["review_status_digest"]
    if recorded != base.refined_review_status_digest:
        raise ProbeNotSatisfied("the crops were built from another review")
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
        )
    except (SubjectMaskSeedValidationError, ValueError) as exc:
        raise ProbeNotSatisfied(f"not a valid seed run: {exc}") from exc


def refined_subject_mask_editable_run(values: Mapping[str, str]) -> str:
    """The ``editable_run`` step's run passes the refined contract and carries its seed's validity.

    Calls ``validate_refined_subject_mask_contract`` and
    ``check_editable_run_seed_validity``, and requires the run to name the
    sealed seed run as its source.
    """

    from fisheye.shared.subject_mask_seed_validity import (
        SeedValidityError,
        check_editable_run_seed_validity,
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
    return _digest({
        "run_name": run,
        "seed_run": seed_run,
        "mask_labels": report["mask_labels"],
        "available_components": report["available_components"],
        "warnings": report["warnings"],
        "seed_validity": carried,
    })


# Step validators: "this step's destination is published and valid".
VALIDATORS: dict[str, Probe] = {
    "sampled_training_base": sampled_training_base,
    "sampled_training_detection_run": sampled_training_detection_run,
    "refined_detect_review_run": refined_detect_review_run,
    "training_store_crop_run": training_store_crop_run,
    "promptable_mask_seed_intermediate": promptable_mask_seed_intermediate,
    "subject_mask_seed_run": subject_mask_seed_run,
    "refined_subject_mask_editable_run": refined_subject_mask_editable_run,
}

# Gates: "this recording may proceed", decided from validated evidence in the
# store (for example an accepted review). A gate never waits and is never
# written by the runner.
GATES: dict[str, Probe] = {
    "detection_review_approved": detection_review_approved,
}


__all__ = ["GATES", "GATE_EVIDENCE_KEY", "Probe", "ProbeNotSatisfied", "VALIDATORS"]
