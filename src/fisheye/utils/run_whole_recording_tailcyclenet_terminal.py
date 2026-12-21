#!/usr/bin/env python3
"""Run TailCycleNet on one cache-backed whole recording into terminal evidence.

TailCycleNet runs as a separate program from its pinned environment and is
never imported.  This job authenticates the flat ROI cache on node-local
scratch, applies the one declared model-input mapping, stages the mapped rows
as one lossless video, runs ``tcn infer``, converts the predictions to the
twelve terminal arrays and seals a terminal artifact in the grammar that
``finalize_whole_recording_keypoint_v2`` already reads.  The analysis archive
is never an inference output.

Design: ``docs/design/2026-12-20-tailcyclenet-production-keypoints``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
import zarr

from fisheye.cluster.keypoints.common import validate_crop_run_provider_record
from fisheye.shared.flat_roi_cache import (
    open_flat_roi_cache,
    stage_flat_roi_cache_manifest,
)
from fisheye.shared.pose_inference_failure import (
    POSE_INFERENCE_FAILURE_SCHEMA_ID,
    POSE_INFERENCE_FAILURE_SCHEMA_VERSION,
    pose_inference_failure_code_map_json,
    pose_inference_failure_histogram,
)
from fisheye.shared.pose_schema import schema_from_package
from fisheye.shared.run_provenance import build_writer_run_provenance
from fisheye.shared.tailcyclenet_terminal_adapter import (
    TAILCYCLENET_PIXEL_MAPPING_ID,
    TERMINAL_ARRAY_PATHS,
    apply_limited_to_full_stretch_v1,
    build_tailcyclenet_pose_model_binding,
    build_tailcyclenet_preprocessing,
    build_terminal_keypoint_arrays,
    load_tailcyclenet_predictions,
    pose_schema_labels_and_edges,
    whole_crop_boxes,
)
from fisheye.shared.zarr.benchmark_runtime import sha256_array, sha256_file, utc_now
from fisheye.shared.zarr.manifest_digest import (
    CANONICAL_JSON_DIGEST_ALGORITHM,
    canonical_json_sha256,
)
from fisheye.shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_started,
    require_runs_parent,
)
from fisheye.utils.run_whole_recording_keypoint_terminal import (
    WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_ID,
    WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_VERSION,
    _cache_evidence,
    _publish_terminal_tree,
    _require_node_scratch,
    _stage_crop_shell,
)


TAILCYCLENET_ENV_IDENTITY_SCHEMA = "tailcyclenet.env_identity.v1"
TAILCYCLENET_METHOD = "tailcyclenet"
STAGED_VIDEO_NAME = "mapped_rows.mp4"
STAGED_SESSION_ID = "palette"
STAGED_GROUP_ID = "mapped_rows"
_ENCODE_CHUNK_ROWS = 2048
_FRAME_CHECK_SCRIPT = r'''
import sys
import av
import numpy as np

video, output = sys.argv[1], sys.argv[2]
wanted = [int(value) for value in sys.argv[3:]]
with av.open(video) as container:
    stream = container.streams.video[0]
    frames = int(stream.frames)
    step = 1 / (stream.average_rate * stream.time_base)
    start = stream.start_time or 0
    planes = []
    for index in wanted:
        target = int(round(index * step)) + start
        container.seek(target, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts >= target:
                if frame.pts != target:
                    raise SystemExit(f"frame {index}: decoded pts {frame.pts}, wanted {target}")
                rgb = frame.to_ndarray(format="rgb24")
                if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
                    raise SystemExit(f"frame {index}: decoded channels differ")
                planes.append(rgb[..., 0])
                break
        else:
            raise SystemExit(f"frame {index}: not decoded")
np.savez(output, frames=np.asarray([frames]), indices=np.asarray(wanted), planes=np.stack(planes))
'''


def _environment_identity(environment: Path) -> dict[str, Any]:
    identity_path = environment / "IDENTITY.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if (
        not isinstance(identity, dict)
        or identity.get("schema") != TAILCYCLENET_ENV_IDENTITY_SCHEMA
        or Path(str(identity.get("path") or "")).resolve() != environment
    ):
        raise ValueError(
            "TailCycleNet environment identity is missing or names another path."
        )
    for name in ("tcn", ".pixi/envs/default/bin/ffmpeg", ".pixi/envs/default/bin/python"):
        if not (environment / name).is_file():
            raise FileNotFoundError(f"TailCycleNet environment lacks {name}.")
    return {
        "schema": identity["schema"],
        "repo": identity.get("repo"),
        "commit": identity.get("commit"),
        "version": identity.get("version"),
        "pixi_lock_sha256": identity.get("pixi_lock_sha256"),
        "path": str(environment),
        "identity_sha256": sha256_file(identity_path),
    }


def _frame_check_indices(row_count: int, *, count: int) -> list[int]:
    wanted = max(2, min(int(count), int(row_count)))
    return sorted({int(value) for value in np.linspace(0, row_count - 1, wanted)})


def _encode_mapped_rows(
    *,
    ffmpeg: Path,
    cache: Any,
    row_count: int,
    height: int,
    width: int,
    video: Path,
) -> dict[str, Any]:
    """Map cache rows and stream them into one lossless full-range video."""

    command = [
        str(ffmpeg),
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{width}x{height}",
        "-r",
        "100",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-qp",
        "0",
        "-g",
        "1",
        "-pix_fmt",
        "gray",
        str(video),
    ]
    started = time.perf_counter()
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for start in range(0, row_count, _ENCODE_CHUNK_ROWS):
            rows = np.asarray(cache[start : min(start + _ENCODE_CHUNK_ROWS, row_count)])
            if rows.dtype != np.dtype(np.uint8) or rows.shape[1:] != (height, width):
                raise ValueError("Flat-cache rows changed dtype or shape while staging.")
            process.stdin.write(apply_limited_to_full_stretch_v1(rows).tobytes())
        process.stdin.close()
    except BrokenPipeError:
        pass
    stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
    code = process.wait()
    if code != 0 or not video.is_file():
        raise RuntimeError(f"Lossless staging encode failed ({code}): {stderr[-2000:]}")
    return {
        "container": "mp4",
        "codec": "libx264",
        "qp": 0,
        "keyframe_interval": 1,
        "pixel_format": "gray",
        "color_range": "full",
        "frames": int(row_count),
        "shape_hw": [int(height), int(width)],
        "command": command,
        "encode_seconds": float(time.perf_counter() - started),
        "size_bytes": int(video.stat().st_size),
    }


def _check_staged_frames(
    *,
    python: Path,
    video: Path,
    cache: Any,
    row_count: int,
    indices: Sequence[int],
    workdir: Path,
) -> dict[str, Any]:
    """Decode sampled frames as TailCycleNet does and require exact mapped pixels."""

    script = workdir / "frame_check.py"
    output = workdir / "frame_check.npz"
    script.write_text(_FRAME_CHECK_SCRIPT, encoding="utf-8")
    command = [str(python), "-I", str(script), str(video), str(output)] + [
        str(index) for index in indices
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0 or not output.is_file():
        raise RuntimeError(
            "Staged-frame check could not decode the staged video: "
            f"{(completed.stderr or completed.stdout)[-2000:]}"
        )
    with np.load(output) as decoded:
        frames = int(decoded["frames"][0])
        planes = np.asarray(decoded["planes"])
        seen = [int(value) for value in decoded["indices"]]
    if frames != int(row_count) or seen != [int(index) for index in indices]:
        raise RuntimeError("Staged video frame count differs from the crop rows.")
    for position, index in enumerate(indices):
        expected = apply_limited_to_full_stretch_v1(np.asarray(cache[int(index)]))
        if planes[position].shape != expected.shape or not np.array_equal(
            planes[position], expected
        ):
            raise RuntimeError(
                f"Staged frame {index} differs from the mapped cache row."
            )
    return {
        "decoder": "pyav_to_ndarray_rgb24",
        "checked_frames": [int(index) for index in indices],
        "result": "decoded_equals_mapped_cache_rows_exactly",
    }


def _write_compute_run(
    *,
    local_archive: Path,
    run_id: str,
    arrays: Mapping[str, np.ndarray],
    attrs: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> None:
    root = zarr.open_group(
        str(local_archive), mode="r+", zarr_format=3, use_consolidated=False
    )
    parent = require_runs_parent(root, "keypoint_shard_runs")
    if run_id in parent:
        raise FileExistsError(f"Compute run already exists: {run_id}")
    run = parent.create_group(run_id)
    mark_run_started(run, run_name=run_id, stage="keypoints")
    run.attrs.update({"stage_selector_eligible": False, **dict(attrs)})
    for name in TERMINAL_ARRAY_PATHS:
        values = np.ascontiguousarray(arrays[name])
        chunks = (min(16384, max(1, values.shape[0])),) + tuple(values.shape[1:])
        target = run.create_array(name, shape=values.shape, dtype=values.dtype, chunks=chunks)
        target[...] = values
    mark_run_complete(run, parent_group=parent, run_name=run_id, run_provenance=provenance)


def run_whole_recording_tailcyclenet_terminal(
    *,
    recording_id: str,
    recording_dir: Path,
    analysis_zarr: Path,
    crop_run: str,
    cache_manifest: Path,
    roi_provider_record_sha256: str | None,
    tailcyclenet_env: Path,
    tailcyclenet_dataset_name: str,
    expected_model_path: Path,
    expected_model_sha256: str,
    pose_schema: str,
    terminal_run_id: str,
    terminal_output: Path,
    scratch_root: Path,
    max_ram_gb: int = 48,
    frame_check_count: int = 16,
) -> Mapping[str, Any]:
    archive = analysis_zarr.expanduser().resolve()
    manifest_path = cache_manifest.expanduser().resolve()
    environment = tailcyclenet_env.expanduser().resolve()
    model_path = expected_model_path.expanduser().resolve()
    output = terminal_output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Terminal artifact already exists: {output}")

    cache_binding = _cache_evidence(manifest_path)
    row_count, height, width = (int(value) for value in cache_binding["shape"])
    if np.dtype(cache_binding["dtype"]) != np.dtype(np.uint8):
        raise ValueError("TailCycleNet staging requires a uint8 flat ROI cache.")
    if height % 2 or width % 2:
        raise ValueError(
            "Lossless staging requires even crop dimensions; refusing to pad or resize."
        )
    identity = _environment_identity(environment)
    observed_model_sha256 = sha256_file(model_path)
    if observed_model_sha256 != str(expected_model_sha256):
        raise ValueError("TailCycleNet model bytes differ from the expected SHA-256.")
    schema = schema_from_package(pose_schema)
    labels, _edges = pose_schema_labels_and_edges(schema)
    binding = build_tailcyclenet_pose_model_binding(
        model_sha256=observed_model_sha256,
        pose_schema=schema,
        tailcyclenet_dataset_name=tailcyclenet_dataset_name,
    )

    scratch = _require_node_scratch(scratch_root) / f"tailcyclenet_{uuid.uuid4().hex}"
    scratch.mkdir(parents=True, exist_ok=False)
    try:
        local_archive = _stage_crop_shell(
            archive, crop_run=crop_run, destination=scratch / "compute"
        )
        roi_provider = validate_crop_run_provider_record(
            analysis_zarr=local_archive,
            crop_run=crop_run,
            expected_record_sha256=roi_provider_record_sha256,
        )
        crop = zarr.open_group(str(local_archive), mode="r", use_consolidated=False)[
            f"crop_runs/{crop_run}"
        ]
        if int(crop["instance_key"].shape[0]) != row_count:
            raise ValueError("Flat ROI cache row count differs from the crop run.")

        staged_manifest, staging = stage_flat_roi_cache_manifest(
            manifest_path, staging_dir=scratch / "cache"
        )
        staging_copy = staging.get("copy") if isinstance(staging, Mapping) else None
        if (
            not isinstance(staging_copy, Mapping)
            or staging_copy.get("verification") != "single_pass_copy_stream_sha256_v1"
            or staging_copy.get("source_sha256") != cache_binding["payload_sha256"]
            or staging_copy.get("staged_sha256") != cache_binding["payload_sha256"]
        ):
            raise RuntimeError("Node-local cache staging was not authenticated.")
        cache_binding["staging_verification"] = dict(staging)
        cache = open_flat_roi_cache(
            staged_manifest,
            expected_archive_path=archive,
            expected_crop_run=crop_run,
            expected_shape=(row_count, height, width),
        )
        staging_dir = scratch / "staged"
        staging_dir.mkdir()
        video = staging_dir / STAGED_VIDEO_NAME
        try:
            staged_input = _encode_mapped_rows(
                ffmpeg=environment / ".pixi/envs/default/bin/ffmpeg",
                cache=cache,
                row_count=row_count,
                height=height,
                width=width,
                video=video,
            )
            staged_input["frame_check"] = _check_staged_frames(
                python=environment / ".pixi/envs/default/bin/python",
                video=video,
                cache=cache,
                row_count=row_count,
                indices=_frame_check_indices(row_count, count=frame_check_count),
                workdir=staging_dir,
            )
        finally:
            cache.close()
        staged_input["mapping"] = TAILCYCLENET_PIXEL_MAPPING_ID

        boxes = staging_dir / "boxes.npz"
        np.savez(
            boxes,
            **{
                f"{STAGED_SESSION_ID}/{video.stem}": whole_crop_boxes(
                    row_count, crop_width=width, crop_height=height
                )
            },
        )
        prediction_dir = scratch / "pred"
        command = [
            str(environment / "tcn"),
            "infer",
            "--pose",
            str(model_path),
            "--videos",
            str(video),
            "--session-id",
            STAGED_SESSION_ID,
            "--boxes",
            str(boxes),
            "--dataset-name",
            str(tailcyclenet_dataset_name),
            "--max-animals",
            "1",
            "--max-ram",
            str(int(max_ram_gb)),
            "--out",
            str(prediction_dir),
        ]
        inference_started = time.perf_counter()
        completed = subprocess.run(command, cwd=str(scratch))
        inference_seconds = float(time.perf_counter() - inference_started)
        if completed.returncode != 0:
            raise RuntimeError(f"tcn infer failed with exit code {completed.returncode}.")
        prediction_hashes = {
            name: sha256_file(prediction_dir / name)
            for name in ("points2d.pq", "windows.pq", "groups.pq", "session.toml")
        }
        predictions = load_tailcyclenet_predictions(
            prediction_dir, expected_frames=row_count, keypoint_labels=labels
        )
        arrays = build_terminal_keypoint_arrays(
            predictions,
            keypoint_labels=labels,
            instance_key=np.asarray(crop["instance_key"][:]),
            frame_indices=np.asarray(crop["frame_indices"][:]),
            source_acquisition_frame_index=np.asarray(
                crop["source_acquisition_frame_index"][:]
            ),
            roi_coordinates_full=np.asarray(crop["roi_coordinates_full"][:]),
            roi_sizes_full=np.asarray(crop["roi_sizes_full"][:]),
        )
        if tuple(int(v) for v in np.asarray(crop["roi_sizes_full"][0])) != (width, height):
            raise ValueError("Crop size differs from the flat ROI cache rows.")

        builder = cache_binding["builder"]
        preprocessing = build_tailcyclenet_preprocessing(
            cache_manifest_sha256=cache_binding["manifest_sha256"],
            cache_payload_sha256=cache_binding["payload_sha256"],
            source_pixel_dtype=cache_binding["dtype"],
            source_pixel_shape=cache_binding["shape"],
            source_pixel_contract=(
                builder.get("pixel_contract") if isinstance(builder, Mapping) else None
            ),
            roi_provider=roi_provider,
            staged_input=staged_input,
            tailcyclenet_identity=identity,
            command=command,
            dataset_name=tailcyclenet_dataset_name,
        ).as_manifest()
        success = arrays["detection_success"]
        histogram = pose_inference_failure_histogram(arrays["pose_failure_codes"])
        _write_compute_run(
            local_archive=local_archive,
            run_id=terminal_run_id,
            arrays=arrays,
            attrs={
                "method": TAILCYCLENET_METHOD,
                "keypoint_labels": labels,
                "keypoint_confidence_labels": labels,
                "skeleton_id": schema.name,
                "kpt_shape": [len(labels), 2],
                "model_path": str(model_path),
                "model_sha256": observed_model_sha256,
                "source_crop_run": crop_run,
                "coordinate_contract_mode": "legacy_noncanonical",
                "pose_failure_code_histogram": histogram,
                "tailcyclenet": identity,
                "window_outcome_histogram": dict(predictions.window_outcome_histogram),
                "inference_duration_seconds": inference_seconds,
            },
            provenance=build_writer_run_provenance(
                command="fisheye.utils.run_whole_recording_tailcyclenet_terminal",
                params={
                    "recording_id": recording_id,
                    "crop_run": crop_run,
                    "terminal_run_id": terminal_run_id,
                    "model_sha256": observed_model_sha256,
                    "tailcyclenet_commit": identity.get("commit"),
                    "tailcyclenet_dataset_name": tailcyclenet_dataset_name,
                },
                input_run_ids={"crop_run": crop_run},
                cwd=Path.cwd(),
            ),
        )
        payload = {
            "status": "complete",
            "created_at_utc": utc_now(),
            "recording_id": recording_id,
            "recording_dir": str(recording_dir.expanduser().resolve()),
            "analysis_zarr": str(archive),
            "crop_run": crop_run,
            "terminal_run_id": terminal_run_id,
            "terminal_group_path": f"keypoint_terminal_runs/{terminal_run_id}",
            "row_count": int(row_count),
            "terminal_success_count": int(np.count_nonzero(success)),
            "terminal_failure_count": int(success.size - np.count_nonzero(success)),
            "pose_failure_codes": {
                "schema_id": POSE_INFERENCE_FAILURE_SCHEMA_ID,
                "schema_version": POSE_INFERENCE_FAILURE_SCHEMA_VERSION,
                "array_path": "pose_failure_codes",
                "dtype": "uint8",
                "code_map": pose_inference_failure_code_map_json(),
                "histogram": histogram,
                "success_alignment": "code_zero_iff_detection_success_true",
                "public_raw_v2_array": False,
            },
            "source_array_hashes": {
                name: sha256_array(arrays[name]) for name in TERMINAL_ARRAY_PATHS
            },
            "cache": cache_binding,
            "roi_provider": dict(roi_provider) if roi_provider is not None else None,
            "model": {
                "set_id": None,
                "run_id": None,
                "path": str(model_path),
                "sha256": observed_model_sha256,
                "pose_model_schema_binding": dict(binding),
                "pose_model_schema_binding_digest": canonical_json_sha256(binding),
                "method": TAILCYCLENET_METHOD,
                "tailcyclenet": identity,
                "tailcyclenet_dataset_name": str(tailcyclenet_dataset_name),
                "prediction_file_sha256": prediction_hashes,
                "window_outcome_histogram": dict(predictions.window_outcome_histogram),
                "inference_seconds": inference_seconds,
            },
            "preprocessing": preprocessing,
            "row_terminal_semantics": (
                "every_crop_row_present_with_exact_pose_failure_code_v2"
            ),
            "selector_eligible": False,
            "registry_registered": False,
            "production_state_changes": [],
        }
        receipt = {
            "schema_id": WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_ID,
            "schema_version": WHOLE_RECORDING_KEYPOINT_TERMINAL_SCHEMA_VERSION,
            "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
            "payload_digest": canonical_json_sha256(payload),
            "payload": payload,
        }
        _publish_terminal_tree(
            local_archive=local_archive,
            source_run=terminal_run_id,
            destination=output,
            receipt=receipt,
        )
        return receipt
    finally:
        if scratch.exists():
            shutil.rmtree(scratch)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--recording-dir", type=Path, required=True)
    parser.add_argument("--analysis-zarr", type=Path, required=True)
    parser.add_argument("--crop-run", required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--roi-provider-record-sha256")
    parser.add_argument("--tailcyclenet-env", type=Path, required=True)
    parser.add_argument("--tailcyclenet-dataset-name", required=True)
    parser.add_argument("--expected-model-path", type=Path, required=True)
    parser.add_argument("--expected-model-sha256", required=True)
    parser.add_argument("--pose-schema", required=True)
    parser.add_argument("--terminal-run-id", required=True)
    parser.add_argument("--terminal-output", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--max-ram-gb", type=int, default=48)
    parser.add_argument("--frame-check-count", type=int, default=16)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    receipt = run_whole_recording_tailcyclenet_terminal(
        recording_id=args.recording_id,
        recording_dir=args.recording_dir,
        analysis_zarr=args.analysis_zarr,
        crop_run=args.crop_run,
        cache_manifest=args.cache_manifest,
        roi_provider_record_sha256=args.roi_provider_record_sha256,
        tailcyclenet_env=args.tailcyclenet_env,
        tailcyclenet_dataset_name=args.tailcyclenet_dataset_name,
        expected_model_path=args.expected_model_path,
        expected_model_sha256=args.expected_model_sha256,
        pose_schema=args.pose_schema,
        terminal_run_id=args.terminal_run_id,
        terminal_output=args.terminal_output,
        scratch_root=args.scratch_root,
        max_ram_gb=args.max_ram_gb,
        frame_check_count=args.frame_check_count,
    )
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
