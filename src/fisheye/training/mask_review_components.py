"""Add source-bound eye and swim-bladder review tasks to a mask review draft.

This additive draft operation preserves existing body edits and selectors. It
copies existing anatomical components; it never infers eye sides or acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import zarr

from fisheye.shared.mask_store import open_mask_store
from fisheye.shared.subject_mask_profile import resolve_subject_mask_source
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    require_runs_parent,
)
from fisheye.training.mask_review_dataset import (
    CROP_RUN,
    SUBJECT_RUN,
    _digest,
    _source,
    _take,
    labeler_tasks,
    review_run_provenance,
    validate_dataset,
)
from fisheye.training.mask_review_evidence import (
    producer_evidence,
    seed_payload_evidence,
)

COMPONENTS = ("eye_left", "eye_right", "swim_bladder")
ANATOMY_SEEDS = "review_anatomy_seeds"
ANATOMY_MASKS = "review_anatomy_masks"


def _source_components(source, plan):
    masks, evidence, _group, _rows = _source_components_with_rows(source, plan)
    return masks, evidence


def _source_components_with_rows(source, plan):
    if source["bound"] is not None:
        group = source["bound"].refined_run
    else:
        parent = source["root"].get("refined_subject_masks_runs")
        candidates = []
        if parent is not None:
            for name in parent.group_keys():
                candidate = parent[name]
                if not is_run_complete_in_parent(
                    parent, candidate, legacy_default=False
                ):
                    continue
                resolved = resolve_subject_mask_source(
                    source["root"], source_mask_path=candidate.path
                )
                if (
                    resolved.source_subject_mask_run == plan["source"]["subject_run"]
                    and resolved.source_crop_run == plan["source"]["crop_run"]
                    and set(COMPONENTS).issubset(resolved.mask_labels)
                ):
                    candidates.append(candidate)
        if len(candidates) != 1:
            raise ValueError(
                "Expected one complete, source-bound anatomical mask supplier"
            )
        group = candidates[0]
    store = open_mask_store(group)
    indices = [store.component_index(name) for name in COMPONENTS]
    available = np.asarray(group["available_channels"][:], dtype=bool)
    if available.ndim != 1 or not np.all(available[indices]):
        raise ValueError("Source anatomical components are unavailable")
    ids = np.asarray(group["source_crop_row_ids"][:], dtype=np.int64)
    wanted = np.asarray([r["source_crop_row"] for r in plan["rows"]], dtype=np.int64)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate anatomical source crop rows")
    order = np.argsort(ids)
    loc = np.searchsorted(ids[order], wanted)
    if np.any(loc >= len(ids)) or not np.array_equal(ids[order[loc]], wanted):
        raise ValueError("Anatomical supplier does not cover selected crop rows")
    rows = order[loc]
    frame_name = (
        "source_acquisition_frame_index"
        if "source_acquisition_frame_index" in group
        else "frame_indices"
    )
    mask_rows = np.asarray([r["source_mask_row"] for r in plan["rows"]], dtype=np.int64)
    if not np.array_equal(_take(group[frame_name], rows), source["frames"][mask_rows]):
        raise ValueError("Anatomical masks do not match frame identities")
    for name in ("instance_key", "source_crop_xywh"):
        if name in group and name in source["crop"]:
            if not np.array_equal(
                _take(group[name], rows), _take(source["crop"][name], wanted)
            ):
                raise ValueError(f"Anatomical masks do not match crop {name}")
    masks = store.read_dense(rows=rows, channels=COMPONENTS)
    evidence = {
        "source_zarr_path": plan["source"]["path"],
        "source_run_path": group.path,
        "source_attrs": dict(group.attrs),
        "source_attrs_digest": canonical_json_sha256(dict(group.attrs)),
        "source_encoding": store.encoding,
        "source_mask_row_ids": rows.tolist(),
        "source_crop_row_ids": wanted.tolist(),
        "selected_masks_sha256": _digest(masks),
        "components": list(COMPONENTS),
    }
    return masks, evidence, group, rows


def add_anatomy_review_components(dataset_path, *, parts=1, assignees=None):
    """Append three pending components; refuse stale sources and existing runs.

    ``parts`` or ``assignees`` split each component's task the way
    ``build_dataset`` split the body task, so a labeler gets the same rows for
    every component.
    """
    output = Path(dataset_path).resolve()
    root = zarr.open_group(str(output), mode="r", use_consolidated=False)
    paths = (
        f"subject_mask_runs/{ANATOMY_SEEDS}",
        f"refined_subject_masks_runs/{ANATOMY_MASKS}",
    )
    if any(path in root for path in paths) or "anatomy_review_extension" in root.attrs:
        raise FileExistsError("Anatomical review extension already exists")
    validate_dataset(output)
    plan = dict(root.attrs["plan"])
    # An impossible split is refused before anything is written.
    labeler_tasks({"task_id": "check"}, plan, parts=parts, assignees=assignees)
    previous_inventory = dict(root.attrs["seed_payload_evidence"])
    source = _source(plan["source"]["path"], plan["source"]["subject_run"])
    if source["identity"] != plan["source"]:
        raise ValueError("Source changed since original review plan")
    masks, evidence, source_group, source_rows = _source_components_with_rows(source, plan)
    crop = root[f"crop_runs/{CROP_RUN}"]
    if (
        masks.shape[0] != len(plan["rows"])
        or masks.shape[2:] != crop["roi_images"].shape[1:]
    ):
        raise ValueError("Anatomical masks do not match review crop shape")
    producer = producer_evidence()
    producer["source_files"]["src/fisheye/training/mask_review_components.py"] = (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    )
    tasks = []
    for component in COMPONENTS:
        tasks.extend(
            labeler_tasks(
                {
                    "task_id": f"mask-review-{plan['source']['recording_id']}-{plan['plan_digest'][:12]}-{component}",
                    "title": f"{component.replace('_', ' ').title()} masks · {len(masks)} examples · {plan['source']['recording_id']}",
                    "workflow_kind": "subject_mask_component",
                    "component_name": component,
                    "recording_id": plan["source"]["recording_id"],
                    "zarr_use": "training",
                    "dataset_id": None,
                    "stage_group": "refined_subject_masks_runs",
                    "run_name": ANATOMY_MASKS,
                    "scope": {
                        "zarr_path": str(output),
                        "crop_run": CROP_RUN,
                        "subject_run": ANATOMY_SEEDS,
                        "refined_run": ANATOMY_MASKS,
                        "component_name": component,
                        "review_method": "manual",
                        "review_intended_use": "training",
                        "auto_advance_on_save": True,
                        "include_all": True,
                    },
                },
                plan,
                parts=parts,
                assignees=assignees,
            )
        )
    report = {
        "schema": "palette.mask_review_anatomy_extension.v1",
        "zarr_path": str(output),
        "row_count": len(masks),
        "components": list(COMPONENTS),
        "source": evidence,
        "producer": producer,
        "tasks": tasks,
        "review_state": "pending",
    }
    staging = output.with_name(f".{output.name}.anatomy-{uuid.uuid4().hex}")
    try:
        draft = zarr.open_group(str(staging), mode="w", use_consolidated=False)
        draft.attrs.update(
            zarr_purpose="training", recording_id=plan["source"]["recording_id"]
        )
        require_runs_parent(draft, "crop_runs")
        shutil.copytree(
            output / "crop_runs" / CROP_RUN, staging / "crop_runs" / CROP_RUN
        )
        raw = require_runs_parent(draft, "subject_mask_runs").create_group(
            ANATOMY_SEEDS
        )
        raw.attrs.update(
            source_crop_run=CROP_RUN,
            mask_labels=list(COMPONENTS),
            method="copied_source_refined_anatomical_components",
            stage_selector_eligible=False,
            source_encoding="dense_uint8_export",
            upstream_source=evidence,
            probability_threshold=0.5,
        )
        original = root[f"subject_mask_runs/{SUBJECT_RUN}"]
        for name, data in {
            "masks_roi": masks,
            "available_channels": np.ones(len(COMPONENTS), dtype=bool),
            "frame_indices": np.asarray(crop["frame_indices"][:]),
            "source_crop_row_ids": np.arange(len(masks), dtype=np.int64),
            "detection_source": np.asarray(original["detection_source"][:]),
            "upstream_source_mask_row_ids": np.asarray(
                evidence["source_mask_row_ids"], dtype=np.int64
            ),
            "upstream_source_crop_row_ids": np.asarray(
                evidence["source_crop_row_ids"], dtype=np.int64
            ),
        }.items():
            raw.create_array(
                name,
                data=data,
                chunks=(1, *data.shape[1:]) if data.ndim == 4 else data.shape,
            )
        # Seed rows that are not valid stay unsupervised in the copy (review finding S1).
        from fisheye.shared.subject_mask_seed_validity import copy_seed_validity

        copy_seed_validity(
            source_group, source_stage="refined_subject_masks_runs",
            source_labels=[str(v) for v in source_group.attrs.get("mask_labels") or []],
            rows=source_rows, components=COMPONENTS, dest_group=raw, label=str(source_group.path),
        )
        from fisheye.shared.zarr_run_completion import (
            mark_run_started,
            mark_run_complete,
        )
        from fisheye.tune.refined_subject_mask_review import prepare_refined_subject_run
        from fisheye.shared.refined_subject_mask_mutation import (
            stamp_refined_subject_mask_editable_draft,
        )

        mark_run_started(raw, run_name=ANATOMY_SEEDS, stage="subject_mask")
        mark_run_complete(
            raw,
            parent_group=draft["subject_mask_runs"],
            run_name=ANATOMY_SEEDS,
            run_provenance=review_run_provenance(
                "fisheye.training.mask_review_components:add_anatomy_review_components",
                plan["source"],
                plan_digest=plan["plan_digest"],
                components=list(COMPONENTS),
                row_count=int(len(masks)),
            ),
        )
        _, refined = prepare_refined_subject_run(
            draft,
            subject_run=ANATOMY_SEEDS,
            refined_run=ANATOMY_MASKS,
            components=list(COMPONENTS),
        )
        refined.group.attrs["stage_selector_eligible"] = False
        stamp_refined_subject_mask_editable_draft(refined.group)
        if not np.array_equal(refined.group["masks_roi"][:], masks):
            raise ValueError("Editable anatomical masks differ from source seeds")
        if any(
            v["state"] != "pending"
            for v in refined.group.attrs["component_review_statuses"].values()
        ):
            raise ValueError("New components must be pending manual review")
        # Recheck the source after materialization before publishing the draft.
        current_masks, current_evidence = _source_components(source, plan)
        if current_evidence != evidence or not np.array_equal(current_masks, masks):
            raise ValueError("Anatomical source changed during materialization")
        from fisheye.shared.zarr_helpers import archive_metadata_publication_lock

        with archive_metadata_publication_lock(output):
            target = zarr.open_group(str(output), mode="a", use_consolidated=False)
            if (
                any(path in target for path in paths)
                or "anatomy_review_extension" in target.attrs
            ):
                raise FileExistsError("Anatomical review extension already exists")
            if target.attrs["seed_payload_evidence"] != previous_inventory:
                raise ValueError("Review inputs changed during materialization")
            validate_dataset(output)
            installed = []
            try:
                for path in paths:
                    os.rename(staging / path, output / path)
                    installed.append(path)
                target = zarr.open_group(str(output), mode="a", use_consolidated=False)
                inventory = seed_payload_evidence(target)
                if {
                    key: inventory.get(key) for key in previous_inventory
                } != previous_inventory:
                    raise ValueError("Original review inputs changed")
                target.attrs.update(
                    seed_payload_evidence=inventory, anatomy_review_extension=report
                )
                validate_dataset(output)
            except BaseException:
                for path in reversed(installed):
                    shutil.rmtree(output / path)
                target.attrs["seed_payload_evidence"] = previous_inventory
                if "anatomy_review_extension" in target.attrs:
                    del target.attrs["anatomy_review_extension"]
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--tasks", default=1, type=int)
    parser.add_argument(
        "--assignees",
        help="Comma-separated labelers; use the same list as for the body task.",
    )
    args = parser.parse_args(argv)
    report = add_anatomy_review_components(
        args.dataset,
        parts=args.tasks,
        assignees=(
            [name.strip() for name in args.assignees.split(",") if name.strip()]
            if args.assignees
            else None
        ),
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "zarr_path": report["zarr_path"],
                "row_count": report["row_count"],
                "components": report["components"],
            }
        )
    )


if __name__ == "__main__":
    main()
