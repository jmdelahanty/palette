"""Run one split subject-mask stage with optional node-local ROI-cache staging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from fisheye.shared.flat_roi_cache import (
    cleanup_staged_flat_roi_cache,
    stage_flat_roi_cache_manifest,
)
from fisheye.shared.subject_mask_chunks import (
    MASK_PROBS_LAYOUT_PUBLISHED,
    REFINED_MASKS_LAYOUT_PUBLISHED,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.refinement.subject_eye_assignment import (
    EYES_UNION_ASSIGNMENT_METHOD,
    EYES_UNION_ASSIGNMENT_METHODS,
)
from fisheye.utils import run_subject_mask_batch_pipeline as pipeline

# Finalization assigns eyes only from a keypoint coordinate successor under
# ``keypoints_runs`` (the direct profile eye angles accept). The former
# refined-keypoint binding produced masks eye angles refuse without a
# rebinding publication, so it is no longer offered here.
ASSIGNMENT_KEYPOINT_GROUPS = ("keypoints_runs",)


def _recording_work_unit_args(manifest_path: Path) -> list[str]:
    path = manifest_path.expanduser().resolve()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read recording work-unit manifest: {path}") from exc
    if not isinstance(document, dict):
        raise ValueError("Recording work-unit manifest must be one JSON object.")
    units = document.get("units")
    if (
        document.get("schema_id") != "palette.subject_mask.expected_work_units"
        or document.get("schema_version") != 1
        or not isinstance(units, list)
        or len(units) != 1
        or document.get("units_digest") != canonical_json_sha256(units)
    ):
        raise ValueError(
            "Recording inference requires one exact digest-bound work unit."
        )
    unit = units[0]
    if not isinstance(unit, dict):
        raise ValueError("Recording work unit must be one JSON object.")
    required = {
        "work_unit_id",
        "work_unit_index",
        "source_clip_id",
        "source_clip_index",
        "frame_start",
        "frame_stop",
        "row_start",
        "row_stop",
    }
    if set(unit) != required or unit.get("work_unit_index") != 0:
        raise ValueError("Recording work-unit fields are not exact.")
    recording_id = str(unit.get("source_clip_id") or "").strip()
    work_unit_id = str(unit.get("work_unit_id") or "").strip()
    if (
        not recording_id
        or not work_unit_id
        or unit.get("source_clip_index") != 0
        or unit.get("frame_start") != 0
        or unit.get("row_start") != 0
    ):
        raise ValueError("Recording work-unit identity or origin is invalid.")
    return [
        "--expected-work-units-manifest",
        str(path),
        "--source-collection-id",
        recording_id,
        "--source-collection-path",
        str(path),
        "--source-clip-id",
        recording_id,
        "--source-clip-index",
        "0",
        "--source-work-unit-id",
        work_unit_id,
        "--source-shard-id",
        work_unit_id,
    ]


def _stage_flat_roi_cache_manifest(
    manifest_path: Path,
    *,
    staging_dir: Path | None,
) -> tuple[Path, dict[str, object]]:
    if staging_dir is None:
        raise ValueError("Subject-mask cache staging requires --roi-cache-staging-dir.")
    return stage_flat_roi_cache_manifest(
        manifest_path,
        staging_dir=staging_dir,
    )


def _pipeline_args(args: argparse.Namespace, *, cache_manifest: Path | None) -> list[str]:
    raw_worker_run = str(
        getattr(args, "raw_worker_run", None)
        or f"subject_masks_unet_registry_{args.run_label}"
    )
    refined_draft_run = str(
        getattr(args, "refined_draft_run", None)
        or f"refined_subject_masks_smart_finalizer_{args.run_label}"
    )
    legacy_crop_run = getattr(args, "crop_run", None)
    pixel_crop_run = getattr(args, "pixel_crop_run", None) or legacy_crop_run
    geometry_crop_run = getattr(args, "geometry_crop_run", None) or legacy_crop_run
    stage_crop_run = pixel_crop_run if args.stage == "inference" else geometry_crop_run
    if not stage_crop_run:
        raise ValueError(
            f"Subject-mask {args.stage} requires its exact crop authority."
        )
    command = [
        str(args.analysis_zarr),
        "--apply",
        "--registry",
        str(args.registry),
        "--run-label",
        args.run_label,
        "--subject-run-name",
        raw_worker_run,
        "--refined-run-name",
        refined_draft_run,
        "--workflow-stage",
        args.stage,
        "--subject-output-parent",
        "subject_mask_shard_runs",
        "--crop-run",
        str(stage_crop_run),
        "--device",
        args.device,
        "--batch-size",
        str(args.batch_size),
        "--mask-probs-dtype",
        "uint8",
        # Raw drafts are written in the published layout from the start; the
        # layout owner (subject_mask_storage) supplies every chunk/shard number.
        "--mask-probs-layout",
        MASK_PROBS_LAYOUT_PUBLISHED,
        "--output-queue-size",
        "2",
        "--model-coverage-class",
        args.model_coverage_class,
        "--model-component-coverage-key",
        args.model_component_coverage_key,
        "--model-label-schema-id",
        args.model_label_schema_id,
        "--model-top-k",
        str(args.model_top_k),
        "--model-require-unique",
        "--roi-cache-policy",
        "never",
        "--profile-timings",
        "--stage-output-to-scratch",
        "--defer-registry-status",
        "--require-production-proof",
        "--metric-level",
        "cheap",
        "--mask-storage",
        "dense_uint8",
        "--mask-rle-validation-mode",
        "invariants",
        "--finalize-chunk-size",
        "256",
        # The refined draft is written in the published layout too; its chunk
        # and shard rows come from the layout owner, not from this launcher.
        "--finalize-mask-layout",
        REFINED_MASKS_LAYOUT_PUBLISHED,
        "--finalize-execution-backend",
        "process_shards",
        "--finalize-num-workers",
        str(args.finalize_num_workers),
        "--finalize-postcompute-backend",
        "process_shards",
        "--write-eye-geometry",
        "--no-write-component-contours",
        "--write-sampled-component-contours",
    ]
    model_set_id = getattr(args, "model_set_id", None)
    model_run_id = getattr(args, "model_run_id", None)
    if bool(model_set_id) != bool(model_run_id):
        raise ValueError(
            "Exact subject-mask model selection requires both --model-set-id "
            "and --model-run-id."
        )
    if model_set_id is not None and model_run_id is not None:
        command.extend(["--model-set-id", str(model_set_id)])
        command.extend(["--model-run-id", str(model_run_id)])
    model_input_size = getattr(args, "model_input_size", None)
    if model_input_size is not None:
        command.extend(["--model-input-size", str(int(model_input_size))])
    command.extend(
        [
            "--model-input-transform",
            str(getattr(args, "model_input_transform", "auto")),
        ]
    )
    if args.progress_dir is not None:
        command.extend(["--progress-dir", str(args.progress_dir)])
    if args.handoff_package_dir is not None:
        command.extend(["--handoff-package-dir", str(args.handoff_package_dir)])
    if args.stage == "inference":
        command.append("--no-assignment-keypoints")
        if geometry_crop_run != pixel_crop_run:
            command.extend(["--geometry-crop-run", str(geometry_crop_run)])
        if cache_manifest is None:
            raise ValueError("Inference requires an ROI-cache manifest.")
        command.extend(["--roi-cache-manifest", str(cache_manifest)])
        command.extend(
            [
                "--source-roi-cache-alias-manifest",
                str(args.roi_cache_manifest),
            ]
        )
        expected_work_units_manifest = getattr(
            args, "expected_work_units_manifest", None
        )
        if expected_work_units_manifest is not None:
            command.extend(
                _recording_work_unit_args(Path(expected_work_units_manifest))
            )
    else:
        group = str(getattr(args, "assignment_keypoint_group", None) or "")
        if group not in ASSIGNMENT_KEYPOINT_GROUPS:
            raise ValueError(
                f"Finalization assignment keypoint group must be one of "
                f"{ASSIGNMENT_KEYPOINT_GROUPS!r}; got {group!r}."
            )
        assignment_run = str(getattr(args, "assignment_keypoints_run", None) or "")
        if not assignment_run:
            raise ValueError("Finalization requires --assignment-keypoints-run.")
        command.extend(
            [
                "--assignment-keypoint-group",
                group,
                "--assignment-keypoints-run",
                assignment_run,
                "--stage-finalization-input-to-scratch",
            ]
        )
        eye_assignment_method = getattr(args, "eye_assignment_method", None)
        if eye_assignment_method not in (None, EYES_UNION_ASSIGNMENT_METHOD):
            command.extend(["--eye-assignment-method", str(eye_assignment_method)])
    return command


def _require_assignment_successor(
    analysis_zarr: Path, *, successor_run: str
) -> dict[str, object]:
    from fisheye.cluster.keypoints.recording_authority import (
        require_assignment_successor,
    )

    return require_assignment_successor(analysis_zarr, successor_run=successor_run)


def _cleanup_staged_cache(staged_manifest: Path) -> None:
    cleanup_staged_flat_roi_cache(staged_manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inference", "finalization"))
    parser.add_argument("--analysis-zarr", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--raw-worker-run")
    parser.add_argument("--refined-draft-run")
    parser.add_argument(
        "--crop-run",
        help=(
            "Legacy common crop authority. Prefer --pixel-crop-run plus "
            "--geometry-crop-run when cached pixels and canonical geometry differ."
        ),
    )
    parser.add_argument(
        "--pixel-crop-run",
        help="Exact crop run bound by the inference ROI-cache manifest.",
    )
    parser.add_argument(
        "--geometry-crop-run",
        help="Exact strict crop-v2 authority used for finalization/publication.",
    )
    parser.add_argument(
        "--assignment-keypoint-group",
        choices=ASSIGNMENT_KEYPOINT_GROUPS,
        help="Finalization only: keypoint parent of the assignment run.",
    )
    parser.add_argument(
        "--assignment-keypoints-run",
        help=(
            "Finalization only: exact keypoint coordinate successor that eye "
            "assignment binds."
        ),
    )
    parser.add_argument(
        "--eye-assignment-method",
        choices=EYES_UNION_ASSIGNMENT_METHODS,
        default=EYES_UNION_ASSIGNMENT_METHOD,
        help="Finalization only: eyes_union assignment method passed to the finalizer.",
    )
    parser.add_argument("--roi-cache-manifest", type=Path)
    parser.add_argument("--expected-work-units-manifest", type=Path)
    parser.add_argument("--roi-cache-staging-dir", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--finalize-num-workers", type=int, default=16)
    parser.add_argument("--model-coverage-class", default="dense_all_components")
    parser.add_argument(
        "--model-component-coverage-key",
        default="body+eyes+swim_bladder",
    )
    parser.add_argument("--model-label-schema-id", default="subject_v1_union")
    parser.add_argument("--model-top-k", type=int, default=5)
    parser.add_argument("--model-set-id")
    parser.add_argument("--model-run-id")
    parser.add_argument("--model-input-size", type=int)
    parser.add_argument(
        "--model-input-transform",
        choices=("auto", "identity", "pad_to_size"),
        default="auto",
    )
    parser.add_argument("--progress-dir", type=Path)
    parser.add_argument("--handoff-package-dir", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (args.pixel_crop_run or args.crop_run):
        raise ValueError("Inference pixel authority requires --pixel-crop-run.")
    if not (args.geometry_crop_run or args.crop_run):
        raise ValueError("Finalization geometry authority requires --geometry-crop-run.")
    if bool(args.model_set_id) != bool(args.model_run_id):
        raise ValueError(
            "--model-set-id and --model-run-id must be provided together."
        )
    if args.stage == "inference" and args.roi_cache_manifest is None:
        raise ValueError("Inference requires --roi-cache-manifest.")
    assignment_admission: dict[str, object] | None = None
    if args.stage == "finalization":
        if not args.assignment_keypoint_group or not args.assignment_keypoints_run:
            raise ValueError(
                "Finalization requires --assignment-keypoint-group and "
                "--assignment-keypoints-run."
            )
        # Read the archive directly (unconsolidated) with a short bounded
        # retry: the successor job may have committed on another node seconds
        # ago. Refuses unless the run is a complete coordinate successor of
        # the currently active keypoint bundle.
        assignment_admission = _require_assignment_successor(
            args.analysis_zarr,
            successor_run=str(args.assignment_keypoints_run),
        )

    staged_manifest: Path | None = None
    staging_details: dict[str, object] = {}
    try:
        if args.stage == "inference":
            assert args.roi_cache_manifest is not None
            staged_manifest, staging_details = _stage_flat_roi_cache_manifest(
                args.roi_cache_manifest,
                staging_dir=args.roi_cache_staging_dir,
            )
        command = _pipeline_args(args, cache_manifest=staged_manifest)
        status = int(pipeline.main(command))
        if args.json:
            print(
                json.dumps(
                    {
                        "stage": args.stage,
                        "status": status,
                        "analysis_zarr": str(args.analysis_zarr),
                        "run_label": args.run_label,
                        "pixel_crop_run": args.pixel_crop_run or args.crop_run,
                        "geometry_crop_run": args.geometry_crop_run or args.crop_run,
                        "assignment_keypoint_group": args.assignment_keypoint_group,
                        "assignment_keypoints_run": args.assignment_keypoints_run,
                        "assignment_keypoint_admission": assignment_admission,
                        "roi_cache_staging": staging_details,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        return status
    finally:
        if staged_manifest is not None:
            _cleanup_staged_cache(staged_manifest)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
