"""Which reviewed box run a detection training set takes its boxes from.

``prepare_detect_training`` normally takes a store's boxes from the refined
run its parent group selects (``authoritative_run``, else a complete
``latest``). A training store can also hold box runs that are approved for
training and deliberately never selected: runs accepted with
``accept_detect_review --selector-ineligible-candidate``, for example the two
runs of a recovered January store (the reviewed boxes, and the same boxes
moved onto the swim bladder). ``prepare_detect_training --refined-run NAME``
names such a run. This module is the one place that decides whether a named
run may be used, and what the manifest and the merged set record about it.

A named run is admitted only if it

- exists in the store and is marked complete;
- holds the refined ``instances`` surface;
- carries a review status that is ``approved`` for training;
- when it is selector-ineligible: carries the acceptance receipt, and that
  receipt equals what the store gives today (the bound frame-decision run
  exists and digests to the recorded value, every frame is decided, the run
  is still selector-ineligible and no selector names it). On a store with
  camera frames the check is ``validate_training_detection_review_base``,
  the crop gate's validator. A recovered frame base has no camera frames and
  no detector run, so that validator refuses it; there the receipt part of
  it, ``validate_selector_ineligible_candidate_receipt``, is applied alone;
- when it was accepted on a review basis: still holds the boxes its tool
  wrote (``fisheye.shared.detect_review_basis``).

The result is a record: the run, the review it was admitted on, the digest of
its review status, its frame decisions, a digest of its boxes and, for a run
a tool placed by rule, that rule. ``prepare_detect_training`` writes the
record into the manifest (``datasets[].box_source``). The merged export
admits the run again, refuses unless the result equals the manifest's record,
and copies the records into ``training_export.box_sources`` in source order.

Design: ``docs/design/2026-12-22-recovered-store-frame-base/README.md``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fisheye.shared.detect_review_basis import (
    REVIEW_BASIS_KEY,
    REVIEW_BASIS_METHOD,
    SOURCE_KEYPOINT_ANCHOR_ATTR,
    SOURCE_RECOVERED_BOXES_ATTR,
    review_basis_evidence,
    written_boxes_record,
)
from fisheye.shared.refined_detect_curation import has_curated_refined_detect_surface
from fisheye.shared.zarr.detection_frame_supervision import (
    build_detection_frame_supervision_plan,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_bytes, canonical_json_sha256
from fisheye.shared.zarr.training_base_frames import (
    RECOVERED_BASE_PUBLICATION_ATTR,
    read_training_base_frames,
)
from fisheye.shared.zarr.training_dataset_composition import (
    SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE,
    validate_selector_ineligible_candidate_receipt,
    validate_training_detection_review_base,
)
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    is_run_selector_eligible,
)

# Manifest: one record per dataset, and what was asked for the whole set.
BOX_SOURCE_KEY = "box_source"
BOX_SOURCE_SELECTION_KEY = "box_source_selection"
# Merged set: ``training_export.box_sources``.
BOX_SOURCES_KEY = "box_sources"
BOX_SOURCE_SCHEMA_ID = "palette.detect_training_box_source"
BOX_SOURCE_SCHEMA_VERSION = 1
BOX_SOURCES_SCHEMA_ID = "palette.detect_training_box_sources"
BOX_SOURCES_SCHEMA_VERSION = 1
SELECTION_NAMED_REFINED_RUN = "named_refined_run"

REFINED_FAMILY = "refined_detect_runs"
# The uses an approval may state, as the crop gate accepts them.
_TRAINING_USES = frozenset({"training", "analysis_and_training"})
_REVIEW_FIELDS = (
    "state",
    "method",
    "intended_use",
    REVIEW_BASIS_KEY,
    "reviewer",
    "timestamp_utc",
    "authority_scope",
    "notes",
)
# What a keypoint-anchor record says about how its boxes were placed.
_ANCHOR_RULE_FIELDS = (
    "schema_id",
    "schema_version",
    "anchor",
    "size_rule",
    "box_size_norm",
    "edge_rule",
    "source_refined_run",
    "row_correspondence",
    "keypoint_source_kind",
    "keypoint_source",
    "keypoints_sha256",
    "keypoints_run",
    "crop_run",
    "crop_origin_rule",
    "box_count",
    "boxes_cut_at_frame_edge",
)
_RECOVERED_RULE_FIELDS = (
    "schema_id",
    "schema_version",
    "boxes",
    "boxes_sha256",
    "boxes_changed",
    "box_count",
    "review_gate",
)


class NamedRefinedRunError(ValueError):
    """The named box run may not be used for training."""


class NamedRefinedRunMissingError(NamedRefinedRunError):
    """The store holds no run of that name."""


def named_run_bbox_path(run_name: str) -> str:
    return f"{REFINED_FAMILY}/{run_name}/instances/bbox_norm_coords"


def _run_component(run_name: Any) -> str:
    name = str(run_name or "").strip()
    if not name or "/" in name or name in {".", ".."}:
        raise NamedRefinedRunError(
            f"A refined run is named by one path component, not {run_name!r}."
        )
    return name


def _box_rule(run: Any) -> dict[str, Any] | None:
    """How a tool placed the run's boxes, from the run's own record."""

    anchor = run.attrs.get(SOURCE_KEYPOINT_ANCHOR_ATTR)
    if isinstance(anchor, Mapping):
        return {
            "record": SOURCE_KEYPOINT_ANCHOR_ATTR,
            **{key: anchor[key] for key in _ANCHOR_RULE_FIELDS if anchor.get(key) is not None},
        }
    recovered = run.attrs.get(SOURCE_RECOVERED_BOXES_ATTR)
    if isinstance(recovered, Mapping):
        rule: dict[str, Any] = {
            "record": SOURCE_RECOVERED_BOXES_ATTR,
            **{
                key: recovered[key]
                for key in _RECOVERED_RULE_FIELDS
                if recovered.get(key) is not None
            },
        }
        source = recovered.get("source_detect")
        if isinstance(source, Mapping):
            for key in ("set_id", "run_id"):
                if source.get(key) is not None:
                    rule[f"source_{key}"] = source[key]
        return rule
    return None


def _source_detect_run(root: Any, run: Any) -> str | None:
    """The detector run behind a box run on a store that has one.

    A reviewed run names it. Boxes a tool placed on keypoints have no detector
    row of their own; their record names the accepted box review they were
    placed from, and that review names the detector run.
    """

    detect_run = run.attrs.get("source_detect_run")
    if not detect_run:
        anchor = run.attrs.get(SOURCE_KEYPOINT_ANCHOR_ATTR)
        source = anchor.get("source_refined_run") if isinstance(anchor, Mapping) else None
        if isinstance(source, str) and source.strip("/") in root:
            detect_run = root[source.strip("/")].attrs.get("source_detect_run")
    return str(detect_run) if detect_run else None


def _candidate_frame_plan(
    root: Any, run: Any, name: str, status: Mapping[str, Any], *, archive_path: Path
) -> Any:
    """Check a selector-ineligible approval against the store; return its frame plan.

    The two kinds of store are told apart as ``accept_detect_review`` tells
    them apart when it writes the receipt.
    """

    if RECOVERED_BASE_PUBLICATION_ATTR in root.attrs:
        # No camera frames and no detector run: the frame axis is the base's
        # downsampled frames, and the receipt is checked on its own.
        frames = read_training_base_frames(root)
        return validate_selector_ineligible_candidate_receipt(
            root,
            refined_run_id=name,
            review_status=status,
            frame_count=frames.frame_count,
            instance_count=int(run["instances"]["frame_indices"].shape[0]),
        )
    base = validate_training_detection_review_base(
        archive_path,
        detect_run_id=_source_detect_run(root, run),
        refined_run_id=name,
    )
    # The validator checked the receipt against this same plan.
    return build_detection_frame_supervision_plan(
        root,
        bbox_path=named_run_bbox_path(name),
        frame_indices_path=f"{REFINED_FAMILY}/{name}/instances/frame_indices",
        n_frames=base.frame_count,
    )


def admit_named_refined_detect_run(
    root: Any, run_name: str, *, archive_path: str | Path
) -> dict[str, Any]:
    """Admit one named box run of one store for training, or refuse.

    ``root`` is the store opened for reading and ``archive_path`` its path.
    Returns the box-source record (module docstring). The record holds no
    path, time of admission or null value, so admitting the same unchanged
    run twice gives equal records.
    """

    name = _run_component(run_name)
    path = f"{REFINED_FAMILY}/{name}"
    parent = root.get(REFINED_FAMILY)
    if parent is None or name not in parent:
        held = sorted(str(key) for key in parent.group_keys()) if parent is not None else []
        raise NamedRefinedRunMissingError(
            f"{path} is not in the store (it holds {held if held else 'no refined detect runs'})."
        )
    run = parent[name]
    if not is_run_complete_in_parent(parent, run, legacy_default=False):
        raise NamedRefinedRunError(f"{path} is not marked complete.")
    instances = run.get("instances")
    if (
        instances is None
        or "bbox_norm_coords" not in instances
        or "frame_indices" not in instances
        or not has_curated_refined_detect_surface(run)
    ):
        raise NamedRefinedRunError(
            f"{path} does not hold the refined instances surface (boxes and frame indices)."
        )
    status = run.attrs.get("detect_review_status")
    if not isinstance(status, Mapping):
        raise NamedRefinedRunError(
            f"{path} carries no review status; accept it with "
            "fisheye.utils.accept_detect_review first."
        )
    state = str(status.get("state") or "").strip().lower()
    intended_use = str(status.get("intended_use") or "").strip().lower()
    if state != "approved" or intended_use not in _TRAINING_USES:
        raise NamedRefinedRunError(
            f"{path} is not approved for training (state {state or None!r}, "
            f"intended use {intended_use or None!r})."
        )
    scope = str(status.get("authority_scope") or "").strip()
    selector_eligible = bool(is_run_selector_eligible(run))
    record: dict[str, Any] = {
        "schema_id": BOX_SOURCE_SCHEMA_ID,
        "schema_version": BOX_SOURCE_SCHEMA_VERSION,
        "selection": SELECTION_NAMED_REFINED_RUN,
        "refined_run": name,
        "bbox_array_path": named_run_bbox_path(name),
        "selector_eligible": selector_eligible,
        "review": {key: status[key] for key in _REVIEW_FIELDS if status.get(key) is not None},
        "review_status_sha256": canonical_json_sha256(dict(status)),
    }
    try:
        if scope == SELECTOR_INELIGIBLE_TRAINING_CANDIDATE_SCOPE:
            plan = _candidate_frame_plan(
                root, run, name, status, archive_path=Path(archive_path)
            )
            if plan.source_decision_run_path is None or plan.source_decision_digest is None:
                raise NamedRefinedRunError("its frame-decision run is absent.")
            receipt = status["selector_ineligible_candidate_receipt"]
            record["candidate_receipt"] = {
                "schema_id": receipt["schema_id"],
                "status": receipt["status"],
                "sha256": canonical_json_sha256(dict(receipt)),
            }
            record["frame_decision"] = {
                "path": str(plan.source_decision_run_path),
                "digest": str(plan.source_decision_digest),
                "frame_count": int(plan.frame_count),
                "positive_frame_count": int(plan.positive_frame_count),
                "negative_frame_count": int(plan.negative_frame_count),
            }
        elif scope or not selector_eligible:
            raise NamedRefinedRunError(
                "a selector-ineligible run is admitted only on an acceptance made with "
                "accept_detect_review --selector-ineligible-candidate "
                f"(authority scope {scope or None!r})."
            )
        basis = status.get(REVIEW_BASIS_KEY)
        if basis is not None:
            if status.get("method") != REVIEW_BASIS_METHOD.get(str(basis)):
                raise NamedRefinedRunError(
                    f"review basis {basis!r} is not recorded with method "
                    f"{status.get('method')!r}."
                )
            # The basis holds only while the run holds the boxes its tool wrote.
            review_basis_evidence(run, str(basis), root=root)
    except NamedRefinedRunError as exc:
        raise NamedRefinedRunError(f"{path}: its approval does not hold: {exc}") from exc
    except (ValueError, KeyError) as exc:
        raise NamedRefinedRunError(f"{path}: its approval does not hold: {exc}") from exc
    record["boxes"] = written_boxes_record(
        np.asarray(instances["frame_indices"][:]), np.asarray(instances["bbox_norm_coords"][:])
    )
    source_detect_run = run.attrs.get("source_detect_run")
    if source_detect_run:
        record["source_detect_run"] = str(source_detect_run)
    rule = _box_rule(run)
    if rule is not None:
        record["box_rule"] = rule
    return record


def manifest_box_source(dataset: Any) -> Mapping[str, Any] | None:
    """The box-source record a manifest dataset carries, if any."""

    extra = getattr(dataset, "model_extra", None)
    if extra is None and isinstance(dataset, Mapping):
        extra = dataset
    value = (extra or {}).get(BOX_SOURCE_KEY)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise NamedRefinedRunError(f"A manifest dataset's {BOX_SOURCE_KEY} must be a mapping.")
    return value


def _differing_fields(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    return sorted(
        key
        for key in set(recorded) | set(current)
        if canonical_json_bytes(recorded.get(key)) != canonical_json_bytes(current.get(key))
    )


def verify_manifest_box_source(
    root: Any, dataset: Any, *, datasets: Sequence[Any], source_zarr: str | Path
) -> None:
    """Export-time check of one manifest dataset's box-source record.

    A dataset without a record is left alone, unless another dataset of the
    same manifest carries one: ``prepare_detect_training --refined-run``
    names the run for every store, so a mixed manifest was edited by hand.
    A dataset with a record has its run admitted again from the store as it
    is now; the export is refused unless the result equals the record.
    """

    recorded = manifest_box_source(dataset)
    if recorded is None:
        if any(manifest_box_source(other) is not None for other in datasets):
            raise NamedRefinedRunError(
                f"{source_zarr}: the manifest records a box source for some datasets "
                "and not for this one; build it again with prepare_detect_training."
            )
        return
    bbox_path = str(getattr(dataset, "bbox_array_path", "")).strip("/")
    labels_path = str(getattr(dataset, "detection_source_path", None) or "").strip("/")
    run_name = recorded.get("refined_run")
    if (
        recorded.get("schema_id") != BOX_SOURCE_SCHEMA_ID
        or recorded.get("schema_version") != BOX_SOURCE_SCHEMA_VERSION
        or recorded.get("selection") != SELECTION_NAMED_REFINED_RUN
        or not isinstance(run_name, str)
        or recorded.get("bbox_array_path") != bbox_path
        or bbox_path != named_run_bbox_path(run_name)
        or labels_path != f"{REFINED_FAMILY}/{run_name}/instances"
    ):
        raise NamedRefinedRunError(
            f"{source_zarr}: the manifest's box-source record does not describe the "
            f"box array ({bbox_path!r}) and label group ({labels_path!r}) the dataset names."
        )
    try:
        current = admit_named_refined_detect_run(root, run_name, archive_path=source_zarr)
    except NamedRefinedRunError as exc:
        raise NamedRefinedRunError(f"{source_zarr}: {exc}") from exc
    differing = _differing_fields(recorded, current)
    if differing:
        raise NamedRefinedRunError(
            f"{source_zarr}: {REFINED_FAMILY}/{run_name} is not as the manifest "
            f"recorded it (differs in {differing}); build the manifest again with "
            "prepare_detect_training."
        )


def require_no_box_sources_for_copy_export(datasets: Sequence[Any]) -> None:
    """Refuse the per-dataset copy export for a manifest that names its box run.

    Only the merged export checks the named run again and records it; the copy
    mode (the exporter's default without ``--merge``) does neither.
    """

    if any(manifest_box_source(dataset) is not None for dataset in datasets):
        raise NamedRefinedRunError(
            "This manifest names its box run (prepare_detect_training --refined-run); "
            "export it with --merge, which checks the run again and records it in the set."
        )


def training_export_box_sources(
    datasets: Sequence[Any], dataset_ids: Sequence[str]
) -> dict[str, Any]:
    """The ``training_export`` entry for the manifest's box-source records.

    Empty when the manifest carries none, so such an export is unchanged.
    ``dataset_ids`` are the export's source ids, in source order.
    """

    records = [manifest_box_source(dataset) for dataset in datasets]
    if all(record is None for record in records):
        return {}
    if any(record is None for record in records) or len(records) != len(dataset_ids):
        raise NamedRefinedRunError(
            "The manifest must record a box source for every source or for none."
        )
    return {
        BOX_SOURCES_KEY: {
            "schema_id": BOX_SOURCES_SCHEMA_ID,
            "schema_version": BOX_SOURCES_SCHEMA_VERSION,
            "verified_at_export": (
                "each run was admitted again from its store and equals the manifest's record"
            ),
            "sources": [
                {"source_index": index, "dataset_id": str(dataset_id), **dict(record)}
                for index, (dataset_id, record) in enumerate(zip(dataset_ids, records))
            ],
        }
    }


__all__ = [
    "BOX_SOURCES_KEY",
    "BOX_SOURCES_SCHEMA_ID",
    "BOX_SOURCES_SCHEMA_VERSION",
    "BOX_SOURCE_KEY",
    "BOX_SOURCE_SCHEMA_ID",
    "BOX_SOURCE_SCHEMA_VERSION",
    "BOX_SOURCE_SELECTION_KEY",
    "NamedRefinedRunError",
    "NamedRefinedRunMissingError",
    "SELECTION_NAMED_REFINED_RUN",
    "admit_named_refined_detect_run",
    "manifest_box_source",
    "named_run_bbox_path",
    "require_no_box_sources_for_copy_export",
    "training_export_box_sources",
    "verify_manifest_box_source",
]
