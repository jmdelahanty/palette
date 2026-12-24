"""Build small, traceable mask review datasets through Palette's crop writer.

Selection is triage, never acceptance. Outputs are editable, unreviewed training
candidates. Immutable source manifests remain lineage, not destination authority.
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

from fisheye.labeling.selection.mask_plan import (
    REASON_BOUT,
    MaskSelectionPolicy,
    plan_mask_selection,
)
from fisheye.labeling.selection.mask_source import open_mask_selection_source
from fisheye.labeling.selection.record import validate_selection_record
from fisheye.labeling.selection.swim_bout_rows import load_swim_bout_table
from fisheye.labeling.selection.task_split import split_rows_into_parts, split_task
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.zarr_run_completion import (
    is_run_complete_in_parent,
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)

# v2 plans embed a ``palette.labeling.row_selection`` record. v1 is the
# 2026-10-14 demo grammar, whose three stores stay readable.
SCHEMA = "palette.mask_review_dataset.v2"
SUPPORTED_SCHEMAS = ("palette.mask_review_dataset.v1", SCHEMA)
CROP_RUN = "review_crops"
SUBJECT_RUN = "review_seeds"
REFINED_RUN = "review_masks"


def _digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _take(array, rows):
    return np.asarray(array.oindex[np.asarray(rows, dtype=np.int64)])


def _source(path, subject_run=None):
    """The selection source, plus the lineage a review store copies with it."""
    selected = open_mask_selection_source(path, subject_run)
    root, crop, bound = selected.root, selected.crop, selected.bound
    crop_run = selected.identity["crop_run"]
    if bound is not None:
        policy = crop.attrs["logical_schema"]["crop_policy"]["payload"]["placement"]
        pixel_run = policy.get("origin_authority", {}).get("run_id", crop_run)
        pose_paths = sorted(
            {
                f"{w['assignment']['assignment_keypoint_group']}/{w['assignment']['assignment_keypoints_run']}"
                for w in bound.assignment_keypoint_collection["workers"]
            }
        )
        if len(pose_paths) != 1:
            raise ValueError("This bounded export requires one recording pose supplier")
        pose_path = pose_paths[0]
    else:
        pixel_run = crop_run
        pose_path = None
        kp = root.get("keypoints_runs")
        if kp is not None:
            from fisheye.shared.keypoint_motion_authority import (
                keypoint_source_crop_run_from_attributes,
            )

            candidates = [
                name
                for name in kp.group_keys()
                if keypoint_source_crop_run_from_attributes(kp[name].attrs) == crop_run
                and is_run_complete_in_parent(kp, kp[name], legacy_default=False)
            ]
            if len(candidates) == 1:
                pose_path = f"keypoints_runs/{candidates[0]}"
    return dict(
        selection=selected,
        root=root,
        raw=selected.raw,
        crop=crop,
        crop_rows=selected.crop_rows,
        frames=selected.frames,
        labels=list(selected.labels),
        threshold=selected.threshold,
        bound=bound,
        pose_path=pose_path,
        identity={
            **selected.identity,
            "pixel_crop_run": pixel_run,
            "pose_path": pose_path,
            "pose_attrs_digest": (
                canonical_json_sha256(dict(root[pose_path].attrs))
                if pose_path
                else None
            ),
        },
    )


def _mask_batch(source, rows):
    return source["selection"].read_masks(rows)


def _policy(mode, count, pool_size, full_bouts):
    """The selection policy for one of the builder's three modes."""
    if mode == "mixed":
        return MaskSelectionPolicy(
            count=count, pool_size=pool_size, full_bouts=full_bouts
        )
    off = dict(low_confidence_share="0", area_outlier_share="0")
    if mode == "swim-bouts":
        return MaskSelectionPolicy(
            policy_id="mask_swim_bouts_only_v1",
            count=count,
            pool_size=pool_size,
            full_bouts=full_bouts,
            swim_bout_share="1",
            **off,
        )
    if mode == "uniform":
        return MaskSelectionPolicy(
            policy_id="mask_time_coverage_only_v1",
            count=count,
            pool_size=pool_size,
            full_bouts=0,
            swim_bout_share="0",
            use_swim_bouts=False,
            **off,
        )
    raise ValueError("Unknown selection mode")


def plan_dataset(
    source_path,
    *,
    count=100,
    subject_run=None,
    pixel_policy="source",
    mode="mixed",
    pool_size=512,
    include_full_frames=False,
    full_bouts=2,
):
    """Select rows with ``fisheye.labeling.selection`` and bind what gets copied.

    The plan embeds the selection record and adds digests of the mask, crop and
    pose payloads of the selected rows, so ``build_dataset`` can refuse a source
    that changed after planning.
    """
    policy = _policy(mode, count, pool_size, full_bouts)
    source = _source(source_path, subject_run)
    if pixel_policy not in {"source", "cached"}:
        raise ValueError("Unsupported pixel policy")
    if pixel_policy == "cached" and "roi_images" not in source["crop"]:
        raise ValueError("cached selection requires a materialized crop source")
    record = plan_mask_selection(source["selection"], policy)
    if mode == "swim-bouts" and record["counts"][REASON_BOUT] < count:
        raise ValueError("Not enough distinct swim bouts with matching source frames")
    rows = [
        {
            "source_mask_row": row["source_row"],
            "source_crop_row": row["source_crop_row"],
            "source_frame": row["source_frame"],
            "reason": row["reason"],
            "metrics": row["signals"],
            "swim_bout": row["swim_bout"],
        }
        for row in record["rows"]
    ]
    mask_rows = np.asarray([row["source_mask_row"] for row in rows], dtype=np.int64)
    masks, _ = _mask_batch(source, mask_rows)
    payload = {
        "schema": SCHEMA,
        "source": source["identity"],
        "mode": mode,
        "pixel_policy": pixel_policy,
        "include_full_frames": bool(include_full_frames),
        "rows": rows,
        "selection_record": record,
        "seed_masks_digest": _digest(masks),
    }
    crop_rows = np.asarray([row["source_crop_row"] for row in rows], dtype=np.int64)
    payload["source_crop_payload_digests"] = _selected_payload_digests(
        source["crop"], crop_rows, source["crop"]["frame_indices"].shape[0]
    )
    if source["pose_path"] is not None:
        pose, pose_rows = _pose_rows(source, crop_rows)
        payload["source_pose_payload_digests"] = _selected_payload_digests(
            pose, pose_rows, pose["source_crop_row_ids"].shape[0]
        )
    return {**payload, "plan_digest": plan_digest(payload)}


def plan_digest(plan):
    """Digest of a plan's content, the same whenever the plan is made.

    The embedded selection record's ``provenance`` (creation time, producer
    commit) is left out, as it is from the record's own digest, so planning the
    same source twice gives the same plan digest and the same task id.
    """
    payload = {key: value for key, value in plan.items() if key != "plan_digest"}
    record = payload.get("selection_record")
    if isinstance(record, dict):
        payload["selection_record"] = {
            key: value for key, value in record.items() if key != "provenance"
        }
    return canonical_json_sha256(payload)


def review_run_provenance(command, identity, **params):
    """Finalization provenance for a run copied into a review store."""
    return build_writer_run_provenance(
        command=command,
        params=params,
        input_run_ids={
            "source_zarr_path": identity["path"],
            "source_subject_mask_run": identity["subject_run"],
            "source_crop_run": identity["crop_run"],
            "source_pose_path": identity.get("pose_path"),
        },
    )


def _selected_payload_digests(group, rows, total_rows):
    return {
        name: _digest(_take(group[name], rows))
        for name in sorted(group.array_keys())
        if name not in {"frame_row_offsets", "roi_images"}
        and group[name].ndim
        and group[name].shape[0] == total_rows
    }


def _pose_rows(source, selected_crop_rows):
    pose = source["root"][source["pose_path"]]
    source_rows = np.asarray(pose["source_crop_row_ids"][:], dtype=np.int64)
    if len(np.unique(source_rows)) != len(source_rows):
        raise ValueError("Pose crop-row identity is not unique")
    order = np.argsort(source_rows)
    loc = np.searchsorted(source_rows[order], selected_crop_rows)
    if np.any(loc >= len(order)) or not np.array_equal(
        source_rows[order[loc]], selected_crop_rows
    ):
        raise ValueError("Pose supplier does not cover selected crop rows")
    return pose, order[loc]


def _copy_pose(source, dest, selected_crop_rows):
    path = source["pose_path"]
    if path is None:
        return {"status": "unavailable", "reason": "no_unique_matching_pose_supplier"}
    pose, rows = _pose_rows(source, selected_crop_rows)
    source_rows = np.asarray(pose["source_crop_row_ids"][:])
    if "instance_key" in pose:
        if not np.array_equal(
            _take(pose["instance_key"], rows),
            _take(source["crop"]["instance_key"], selected_crop_rows),
        ):
            raise ValueError("Pose and crop instance keys differ")
    group = require_runs_parent(dest, "keypoints_runs").create_group("review_pose")
    group.attrs.update(
        source_zarr_path=source["identity"]["path"],
        source_run_path=path,
        source_attrs=dict(pose.attrs),
        source_crop_run=CROP_RUN,
        stage_selector_eligible=False,
        keypoint_authority=False,
        artifact_class="sampled_pose_review_context",
        coordinate_system="preserved_source_image_and_roi_coordinates",
    )
    for name in pose.array_keys():
        array = pose[name]
        if (
            name != "frame_row_offsets"
            and array.ndim
            and array.shape[0] == len(source_rows)
        ):
            group.create_array(name, data=_take(array, rows))
    group.create_array("upstream_source_crop_row_ids", data=selected_crop_rows)
    group["source_crop_row_ids"][:] = np.arange(len(rows), dtype=np.int64)
    for key in (
        "keypoint_labels",
        "keypoint_confidence_labels",
        "skeleton",
        "skeleton_id",
        "skeleton_version",
        "skeleton_schema",
    ):
        if key in pose.attrs:
            group.attrs[key] = pose.attrs[key]
    if "frame_indices" in group:
        group.create_array(
            "upstream_source_frame_indices", data=np.asarray(group["frame_indices"][:])
        )
        group["frame_indices"][:] = dest[f"crop_runs/{CROP_RUN}/frame_indices"][:]
    group.attrs["status"] = "complete"
    # The parent came from require_runs_parent, so completion needs provenance.
    # The copy is selector-ineligible and never becomes the parent's latest run.
    mark_run_started(group, run_name="review_pose", stage="keypoints")
    mark_run_complete(
        group,
        parent_group=dest["keypoints_runs"],
        run_name="review_pose",
        run_provenance=review_run_provenance(
            "fisheye.training.mask_review_dataset:_copy_pose",
            source["identity"],
            row_count=int(len(rows)),
        ),
    )
    return {
        "status": "copied",
        "source_run_path": path,
        "destination_run_path": group.path,
        "row_count": len(rows),
    }


def labeler_tasks(task, plan, *, parts=1, assignees=None):
    """One task per labeler on the same store, each limited to different rows.

    Store row ``i`` is ``plan["rows"][i]``, so the split is made on the plan's
    rows: every frame of a whole swim bout stays with one labeler, and each
    selection reason is dealt across them. The same plan and the same
    ``parts`` always give the same rows, so every component's tasks line up.
    """
    if assignees is not None:
        parts = len(assignees)
    if parts == 1 and assignees is None:
        return [task]
    return split_task(
        task, split_rows_into_parts(plan["rows"], parts), assignees=assignees
    )


def build_dataset(plan, output_path, *, parts=1, assignees=None):
    if plan_digest(plan) != plan.get("plan_digest"):
        raise ValueError("Plan digest mismatch")
    from fisheye.training.mask_review_evidence import (
        producer_evidence,
        seed_payload_evidence,
        copy_bound_detection_context,
    )

    producer = producer_evidence()
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(output)
    # An impossible split is refused before anything is written.
    labeler_tasks({"task_id": "check"}, plan, parts=parts, assignees=assignees)
    source = _source(plan["source"]["path"], plan["source"]["subject_run"])
    if source["identity"] != plan["source"]:
        raise ValueError("Source changed since plan")
    rows = np.asarray([r["source_mask_row"] for r in plan["rows"]], dtype=np.int64)
    crop_rows = source["crop_rows"][rows]
    masks, probabilities = _mask_batch(source, rows)
    if _digest(masks) != plan["seed_masks_digest"]:
        raise ValueError("Source mask payload changed since plan")
    if not np.array_equal(crop_rows, [r["source_crop_row"] for r in plan["rows"]]):
        raise ValueError("Source crop identity changed")
    if _selected_payload_digests(
        source["crop"], crop_rows, source["crop"]["frame_indices"].shape[0]
    ) != plan.get("source_crop_payload_digests"):
        raise ValueError("Source crop payload changed since plan")
    if source["pose_path"] is not None:
        pose, pose_rows = _pose_rows(source, crop_rows)
        if _selected_payload_digests(
            pose, pose_rows, pose["source_crop_row_ids"].shape[0]
        ) != plan.get("source_pose_payload_digests"):
            raise ValueError("Source pose payload changed since plan")
    record = validate_selection_record(plan["selection_record"])
    if (
        record["source"] != source["selection"].identity
        or [row["source_row"] for row in record["rows"]] != rows.tolist()
    ):
        raise ValueError("Selection record does not match the plan")
    swim_evidence = record["signals"].get("swim_bouts")
    if swim_evidence is not None:
        table = load_swim_bout_table(source["root"], source["frames"])
        if table is None or table.provenance != swim_evidence:
            raise ValueError("Source swim-bout evidence changed since plan")
    if np.any(crop_rows[1:] <= crop_rows[:-1]):
        raise ValueError("Selected source crop rows must increase")
    staging = output.with_name(f".{output.name}.building-{uuid.uuid4().hex}")
    try:
        root = zarr.open_group(str(staging), mode="w", use_consolidated=False)
        root.attrs.update(
            zarr_purpose="training",
            recording_id=source["identity"]["recording_id"],
            stage_selector_eligible=False,
            # Palette's existing lifecycle attr for training artifacts under
            # review; the store is not training data until that review is done.
            training_artifact_status="review_active",
            mask_review_dataset_schema=SCHEMA,
            source_zarr_path=source["identity"]["path"],
            plan=plan,
        )
        from fisheye.utils.create_clipped_training_zarr import METADATA_ROOT_ATTR_KEYS

        for key in (
            *METADATA_ROOT_ATTR_KEYS,
            "recording_name",
            "recording_path",
            "session_id",
            "camera_serial",
            "camera_serials",
        ):
            if key in source["root"].attrs:
                root.attrs[key] = source["root"].attrs[key]
        root.attrs["upstream_root_attrs"] = dict(source["root"].attrs)
        root.attrs["producer"] = producer
        from fisheye.utils.regenerate_training_crops_pynvvc import (
            regenerate_training_crops_pynvvc,
        )

        materialization = regenerate_training_crops_pynvvc(
            zarr_path=staging,
            source_zarr_path=source["identity"]["path"],
            source_crop_run=source["identity"]["crop_run"],
            source_crop_rows=crop_rows,
            source_pixel_crop_run=source["identity"]["pixel_crop_run"],
            use_source_crop_pixels=True,
            target_crop_run=CROP_RUN,
            cache_copy_batch_rows=8,
            roi_chunk_len=1,
            consolidate_metadata=False,
            source_use_consolidated=source["root"].attrs.get("zarr_purpose")
            != "training",
        )
        root = zarr.open_group(str(staging), mode="a", use_consolidated=False)
        local_frames = source["frames"][rows]
        full_frame_report = None
        if plan.get("include_full_frames", False):
            from fisheye.training.mask_review_frames import copy_selected_full_frames

            local_frames, full_frame_report = copy_selected_full_frames(
                source, root, rows
            )
            crop = root[f"crop_runs/{CROP_RUN}"]
            crop.create_array(
                "upstream_source_frame_indices",
                data=np.asarray(crop["frame_indices"][:]),
            )
            crop["frame_indices"][:] = local_frames
            offsets = np.zeros(
                root["raw_video/images_full"].shape[0] + 1, dtype=np.int64
            )
            offsets[1:] = np.cumsum(
                np.bincount(local_frames, minlength=len(offsets) - 1)
            )
            crop.create_array("frame_row_offsets", data=offsets, overwrite=True)
            if "frame_counts" in crop:
                crop.create_array(
                    "frame_counts",
                    data=np.diff(offsets).astype(crop["frame_counts"].dtype),
                    overwrite=True,
                )
            acquisition_frames = np.asarray(
                root["raw_video/original_frame_indices"][:]
            )[local_frames]
            crop["source_frame_indices"][:] = acquisition_frames
            if "source_acquisition_frame_index" in crop:
                if not np.array_equal(
                    crop["source_acquisition_frame_index"][:], acquisition_frames
                ):
                    raise ValueError(
                        "Full-frame acquisition identity differs from crop source"
                    )
            else:
                crop.create_array(
                    "source_acquisition_frame_index", data=acquisition_frames
                )
            crop.attrs["frame_axis_projection"] = (
                "compact_training_frame_index_with_preserved_acquisition_identity"
            )
            if (
                crop.attrs.get("training_crop_materialization_binding_status")
                == "strict_v1"
            ):
                from fisheye.shared.zarr.training_crop_materialization import (
                    build_training_crop_materialization_binding,
                    TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE,
                )

                crop.attrs[TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE] = (
                    build_training_crop_materialization_binding(crop)
                )
        raw = require_runs_parent(root, "subject_mask_runs").create_group(SUBJECT_RUN)
        raw.attrs.update(
            source_crop_run=CROP_RUN,
            mask_labels=source["labels"],
            method="copied_source_predictions",
            stage_selector_eligible=False,
            source_encoding="dense_uint8_export",
            upstream_source_attrs=dict(source["raw"].attrs),
            upstream_source=source["identity"],
            probability_threshold=source["threshold"],
        )
        for name, data in {
            "masks_roi": masks,
            "available_channels": np.asarray(
                source["raw"]["available_channels"][:], dtype=bool
            ),
            "source_crop_row_ids": np.arange(len(rows), dtype=np.int64),
            "frame_indices": local_frames,
            "upstream_source_mask_row_ids": rows,
            "upstream_source_crop_row_ids": crop_rows,
        }.items():
            raw.create_array(
                name,
                data=data,
                chunks=(1, *data.shape[1:]) if data.ndim == 4 else data.shape,
            )
        # A seed's empty rows stay unsupervised in the copy (review finding S1).
        from fisheye.shared.subject_mask_seed_validity import copy_seed_validity

        copy_seed_validity(
            source["raw"], source_stage="subject_mask_runs", source_labels=source["labels"],
            rows=rows, components=source["labels"], dest_group=raw,
            label=f"subject_mask_runs/{source['identity']['subject_run']}",
        )
        bound_detection_values = copy_bound_detection_context(
            source, root, crop_rows, local_frames
        )
        detection_source = source["raw"].get("detection_source")
        if detection_source is not None:
            detection_values = _take(detection_source, rows)
            detection_policy = "copied_source_mask_lineage"
        elif "detection_source" in source["crop"]:
            detection_values = _take(source["crop"]["detection_source"], crop_rows)
            detection_policy = "copied_source_crop_lineage"
        elif bound_detection_values is not None:
            detection_values = bound_detection_values
            detection_policy = (
                "existing_projection_of_crop_bound_refined_detection_source_kind_codes"
            )
        else:
            # The existing legacy inference writer uses zero for this adapter;
            # exact canonical instance/refined-row provenance is retained above.
            detection_values = np.zeros(len(rows), dtype=np.int8)
            detection_policy = (
                "legacy_inference_default; exact_lineage_in_upstream_source"
            )
        raw.create_array(
            "detection_source", data=np.asarray(detection_values, dtype=np.int8)
        )
        raw.attrs["detection_source_projection"] = detection_policy
        if probabilities is not None:
            raw.create_array(
                "mask_probs_roi",
                data=probabilities.astype(np.float32),
                chunks=(1, *probabilities.shape[1:]),
            )
            raw.attrs["probabilities_encoding"] = "unit_float"
        mark_run_started(raw, run_name=SUBJECT_RUN, stage="subject_mask")
        mark_run_complete(
            raw,
            parent_group=root["subject_mask_runs"],
            run_name=SUBJECT_RUN,
            run_provenance=review_run_provenance(
                "fisheye.training.mask_review_dataset:build_dataset",
                source["identity"],
                plan_digest=plan["plan_digest"],
                selection_digest=record["selection_digest"],
                row_count=int(len(rows)),
            ),
        )
        from fisheye.tune.refined_subject_mask_review import prepare_refined_subject_run
        from fisheye.shared.refined_subject_mask_mutation import (
            stamp_refined_subject_mask_editable_draft,
        )

        _, refined = prepare_refined_subject_run(
            root,
            subject_run=SUBJECT_RUN,
            refined_run=REFINED_RUN,
            components=["subject_body"],
        )
        refined.group.attrs["stage_selector_eligible"] = False
        stamp_refined_subject_mask_editable_draft(refined.group)
        pose = _copy_pose(source, root, crop_rows)
        frame_context = {
            "source_zarr_path": source["identity"]["path"],
            "source_crop_run": source["identity"]["crop_run"],
            "source_frame_indices": source["frames"][rows].tolist(),
            "full_frames": (
                "self_contained"
                if full_frame_report
                else "source_archive_and_recording_video_reference"
            ),
            "full_frame_materialization": full_frame_report,
            "crop_pixels": "self_contained",
            "bounding_boxes": "copied_crop_geometry",
            "pose": pose,
        }
        root.attrs["dataset_chain"] = frame_context
        root.attrs["seed_payload_evidence"] = seed_payload_evidence(root)
        if plan.get("include_full_frames"):
            root.attrs["source_frame_index_sha256"] = hashlib.sha256(
                (staging / "source_frame_index.parquet").read_bytes()
            ).hexdigest()
        root.attrs["status"] = "review_ready_unapproved"
        validate_dataset(staging)
        from fisheye.shared.zarr_helpers import archive_metadata_publication_lock

        with archive_metadata_publication_lock(output):
            if output.exists():
                raise FileExistsError(output)
            os.rename(staging, output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    task = {
        "task_id": f"mask-review-{source['identity']['recording_id']}-{plan['plan_digest'][:12]}",
        "title": f"Fish-body masks · {len(rows)} examples · {source['identity']['recording_id']}",
        "workflow_kind": "subject_mask_component",
        "component_name": "subject_body",
        "recording_id": source["identity"]["recording_id"],
        "zarr_use": "training",
        # This exporter does not register datasets; the exact path is in scope.
        "dataset_id": None,
        "stage_group": "refined_subject_masks_runs",
        "run_name": REFINED_RUN,
        "scope": {
            "zarr_path": str(output),
            "crop_run": CROP_RUN,
            "subject_run": SUBJECT_RUN,
            "refined_run": REFINED_RUN,
            "component_name": "subject_body",
            "review_method": "manual",
            "review_intended_use": "training",
            "auto_advance_on_save": True,
            "include_all": True,
            # Where an admin view finds why each row was selected: store row i
            # is ``plan["rows"][i]`` in the root attribute named here.
            "selection": {
                "schema_id": record["schema_id"],
                "selection_digest": record["selection_digest"],
                "zarr_attr": "plan",
            },
        },
    }
    return {
        "zarr_path": str(output),
        "row_count": len(rows),
        "tasks": labeler_tasks(task, plan, parts=parts, assignees=assignees),
        "dataset_chain": frame_context,
        "plan_digest": plan["plan_digest"],
        "materialization": materialization,
    }


def validate_dataset(path):
    root = zarr.open_group(str(path), mode="r", use_consolidated=False)
    if root.attrs.get("mask_review_dataset_schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("Wrong dataset schema")
    from fisheye.training.mask_review_evidence import seed_payload_evidence

    if seed_payload_evidence(root) != root.attrs["seed_payload_evidence"]:
        raise ValueError("Immutable seed payload digest differs")
    expected_index = root.attrs.get("source_frame_index_sha256")
    if (
        expected_index
        and hashlib.sha256(
            (Path(path) / "source_frame_index.parquet").read_bytes()
        ).hexdigest()
        != expected_index
    ):
        raise ValueError("Full-frame index digest differs")
    n = root[f"subject_mask_runs/{SUBJECT_RUN}/masks_roi"].shape[0]
    if root[f"crop_runs/{CROP_RUN}/roi_images"].shape[0] != n:
        raise ValueError("Crop/mask row counts differ")
    if not np.array_equal(
        root[f"crop_runs/{CROP_RUN}/frame_indices"][:],
        root[f"subject_mask_runs/{SUBJECT_RUN}/frame_indices"][:],
    ):
        raise ValueError("Crop/mask frame identities differ")
    if root.attrs.get("stage_selector_eligible") is not False:
        raise ValueError("Review dataset must remain selector ineligible")
    status = root.attrs.get("training_artifact_status")
    # v1 stores (2026-10-14) predate the lifecycle attr and carry none.
    if root.attrs.get("mask_review_dataset_schema") == SCHEMA and status not in {
        "review_active",
        "review_complete",
    }:
        raise ValueError("Review dataset must be review_active or review_complete")
    if "raw_video/images_full" in root:
        frames = np.asarray(
            root[f"crop_runs/{CROP_RUN}/frame_indices"][:], dtype=np.int64
        )
        acquisition = np.asarray(root["raw_video/original_frame_indices"][:])
        if frames.min() < 0 or frames.max() >= len(acquisition):
            raise ValueError("Crop frames exceed the local full-frame axis")
        if not np.array_equal(
            acquisition[frames], root[f"crop_runs/{CROP_RUN}/source_frame_indices"][:]
        ):
            raise ValueError("Full-frame and crop acquisition identities differ")
    return {
        "row_count": n,
        "seed_payloads_valid": True,
        "training_artifact_status": status,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--subject-run")
    parser.add_argument("--count", default=100, type=int)
    parser.add_argument("--pool-size", default=512, type=int)
    parser.add_argument(
        "--mode", default="mixed", choices=["mixed", "swim-bouts", "uniform"]
    )
    parser.add_argument(
        "--full-bouts",
        default=2,
        type=int,
        help="Whole swim bouts to include, every frame, on top of --count.",
    )
    parser.add_argument(
        "--tasks",
        default=1,
        type=int,
        help="Split the store's task into this many row-disjoint tasks.",
    )
    parser.add_argument(
        "--assignees",
        help="Comma-separated labelers, one task each (sets --tasks).",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--link-full-frames",
        action="store_true",
        help="Keep only crop pixels local; full-frame references remain upstream.",
    )
    args = parser.parse_args(argv)
    plan = plan_dataset(
        args.source,
        subject_run=args.subject_run,
        count=args.count,
        pool_size=args.pool_size,
        mode=args.mode,
        include_full_frames=not args.link_full_frames,
        full_bouts=args.full_bouts,
    )
    assignees = (
        [name.strip() for name in args.assignees.split(",") if name.strip()]
        if args.assignees
        else None
    )
    result = (
        plan
        if args.plan_only
        else build_dataset(plan, args.output, parts=args.tasks, assignees=assignees)
    )
    report = args.output.with_suffix(".review.json")
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(report),
                "rows": len(plan["rows"]),
                "plan_digest": plan["plan_digest"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
