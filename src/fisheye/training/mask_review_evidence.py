"""Evidence for small mask-review exports; no acceptance or authority changes."""

import hashlib
import importlib.metadata
import sys
from pathlib import Path

import numpy as np

from fisheye.shared.system_metadata import get_git_info
from fisheye.shared.zarr.subject_mask_validation_receipt import streaming_array_sha256


def producer_evidence():
    repo = Path(__file__).resolve().parents[3]
    paths = [
        "src/fisheye/training/mask_review_dataset.py",
        "src/fisheye/training/mask_review_frames.py",
        "src/fisheye/training/mask_review_evidence.py",
        "src/fisheye/utils/regenerate_training_crops_pynvvc.py",
        "src/fisheye/utils/create_clipped_training_zarr.py",
        "src/fisheye/shared/crop_image_source.py",
        "src/fisheye/shared/zarr/training_crop_materialization.py",
    ]
    versions = {}
    for package in ["numpy", "zarr", "torch", "PyNvVideoCodec", "pyarrow"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "git": get_git_info(repo),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "versions": versions,
        "source_files": {
            p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in paths
        },
    }


def seed_payload_evidence(root):
    """Hash immutable review inputs with the existing bounded digest owner."""
    result = {}

    def visit(group):
        for _name, array in group.arrays():
            result[array.path] = {
                "sha256": streaming_array_sha256(
                    array, row_bytes_budget=32 * 1024 * 1024
                ),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
        for _name, child in group.groups():
            visit(child)

    for family in [
        "raw_video",
        "crop_runs",
        "subject_mask_runs",
        "keypoints_runs",
        "source_context",
    ]:
        if family in root:
            visit(root[family])
    return result


def copy_bound_detection_context(source, root, crop_rows, local_frames):
    """Preserve source detector fields without creating a detection authority."""
    crop = source["crop"]
    snapshot = (
        crop.attrs.get("run_manifest", {})
        .get("payload", {})
        .get("source_refined_snapshot")
    )
    if not snapshot:
        return None
    source_path = f"refined_detect_runs/{snapshot['run_id']}"
    detector = source["root"][source_path]
    manifest = detector.attrs.get("run_manifest")
    from fisheye.shared.zarr.refined_detection_manifest import (
        validate_refined_detection_run_manifest,
    )

    if not manifest or validate_refined_detection_run_manifest(manifest):
        raise ValueError("Invalid crop-bound refined detection manifest")
    if manifest["payload_digest"] != snapshot["run_manifest_digest"]:
        raise ValueError("Detection snapshot differs from crop source binding")
    instances = detector["instances"]
    ids = np.asarray(instances["refined_row_ids"][:])
    wanted = np.asarray(crop["source_refined_row_ids"].oindex[crop_rows])
    order = np.argsort(ids)
    positions = np.searchsorted(ids[order], wanted)
    if np.any(positions >= len(ids)) or not np.array_equal(
        ids[order[positions]], wanted
    ):
        raise ValueError("Selected crop lacks exact source refined-row identities")
    rows = order[positions]
    for name in ["instance_key", "bbox_img_xyxy", "bbox_norm_coords", "centers_img_xy"]:
        if not np.array_equal(
            instances[name].oindex[rows], crop[name].oindex[crop_rows]
        ):
            raise ValueError(f"Detection and crop identities differ: {name}")
    target = root.create_group("source_context/refined_detections")
    target.attrs.update(
        source_run_path=source_path,
        source_snapshot=snapshot,
        source_manifest=manifest,
        stage_selector_eligible=False,
        role="copied_upstream_detection_context_not_detection_authority",
    )
    for name, array in instances.arrays():
        if name != "frame_row_offsets" and array.shape[0] == len(ids):
            target.create_array(name, data=np.asarray(array.oindex[rows]))
    target.create_array(
        "upstream_frame_indices", data=np.asarray(target["frame_indices"][:])
    )
    target["frame_indices"][:] = local_frames
    from fisheye.shared.refined_detect_curation import (
        _build_detection_source_from_source_kind_codes,
    )

    return _build_detection_source_from_source_kind_codes(
        target["source_kind_codes"][:]
    )
