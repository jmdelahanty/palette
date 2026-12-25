#!/usr/bin/env python3
"""Measure a pose model's real network extent and its deployable ROI profiles.

Runs the model on held-out labelled validation crops from its own training
export and writes a ``palette.pose_network_geometry_measurement`` receipt.
``fisheye.utils.build_pose_model_input_contract`` turns that receipt into the
model's input contract.

Read-only for every input.  The only write is the receipt (``--apply``), which
refuses to replace a different existing file.  Inference runs on ``--device``
(default ``cpu``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Optional, Sequence

import numpy as np
import yaml

from fisheye.shared.pose_network_geometry_measurement import (
    MEASUREMENT_FILENAME,
    build_measurement_receipt,
    measure_native_profile,
    measure_network_candidate,
    sha256_array_bytes,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.merged_keypoint_visibility import (
    VISIBILITY_NO_POSITION,
    read_keypoint_visibility,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_atomic(path: Path, document: dict[str, Any]) -> None:
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"Refusing to replace a different receipt: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def sampled_labels(group: Any, keypoints_path: str, rows: Sequence[int]) -> list[np.ndarray]:
    """The labels (points, 2) float64 of the sampled rows, NaN where a point has no position.

    ``group`` is the merged training set, ``keypoints_path`` its keypoint
    array. A point whose ``keypoint_visibility`` is 0 (a point marked not
    visible, or any point of a box-only row) is not a label: it comes back
    NaN in both coordinates, which the measurement skips, whatever the set
    stores there. A set without the array is returned as stored.
    """

    keypoints = group[keypoints_path]
    labels = [np.asarray(keypoints[int(row)], dtype=np.float64)[:, :2].copy() for row in rows]
    visibility = read_keypoint_visibility(
        group[keypoints_path.rpartition("/")[0]],
        rows=int(keypoints.shape[0]),
        points=int(keypoints.shape[1]),
        where=keypoints_path,
    )
    if visibility is not None:
        for label, row in zip(labels, rows, strict=True):
            label[visibility[int(row)] == VISIBILITY_NO_POSITION] = np.nan
    return labels


def _square(value: int) -> tuple[int, int]:
    return int(value), int(value)


def _make_predictor(model: Any, *, device: str, conf: float, iou: float, batch: int):
    import torch

    def predict(
        images: Sequence[np.ndarray], network_hw: tuple[int, int], mode: str
    ) -> list[Optional[np.ndarray]]:
        out: list[Optional[np.ndarray]] = []
        for start in range(0, len(images), batch):
            chunk = images[start : start + batch]
            if mode == "tensor":
                stacked = np.stack(chunk).astype(np.float32) / np.float32(255.0)
                source: Any = (
                    torch.from_numpy(stacked)[:, None, :, :].repeat(1, 3, 1, 1)
                )
                if tuple(stacked.shape[1:]) != tuple(network_hw):
                    raise ValueError("Tensor input must already be at network extent.")
            elif mode == "numpy-list":
                source = [np.repeat(image[..., None], 3, axis=2) for image in chunk]
            else:
                raise ValueError(f"Unsupported input mode {mode!r}.")
            results = model.predict(
                source,
                imgsz=int(network_hw[0]),
                conf=conf,
                iou=iou,
                max_det=1,
                device=device,
                verbose=False,
            )
            for result in results:
                if result.boxes is None or len(result.boxes) == 0:
                    out.append(None)
                else:
                    out.append(result.keypoints.xy[0].detach().cpu().numpy())
        return out

    return predict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-package-root", type=Path, required=True)
    parser.add_argument("--model-set-id", required=True)
    parser.add_argument("--model-run-id", required=True)
    parser.add_argument("--weights-relative-path", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--training-manifest-relative-path", type=Path, required=True)
    parser.add_argument("--training-report-relative-path", type=Path, required=True)
    parser.add_argument("--training-args-relative-path", type=Path, default=Path("args.yaml"))
    parser.add_argument(
        "--network-candidate",
        type=int,
        action="append",
        default=[],
        help="Square network extent to test (repeatable). The recorded args imgsz "
        "and the training ROI extent are always included.",
    )
    parser.add_argument(
        "--native-shape",
        type=int,
        action="append",
        required=True,
        help="Square native ROI extent a deployment submits (repeatable).",
    )
    parser.add_argument(
        "--input-mode",
        choices=("tensor", "numpy-list"),
        action="append",
        help="Runtime adapter(s) to measure native profiles with (default: tensor).",
    )
    parser.add_argument("--sample-rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        help=f"Receipt path (default: <package>/{MEASUREMENT_FILENAME}).",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import zarr
    import torch
    from ultralytics import YOLO

    root = args.model_package_root.expanduser().resolve()
    paths = {
        "weights": root / args.weights_relative_path,
        "training_manifest": root / args.training_manifest_relative_path,
        "training_report": root / args.training_report_relative_path,
        "training_args": root / args.training_args_relative_path,
    }
    for role, path in paths.items():
        if not path.resolve().is_file() or root not in path.resolve().parents:
            raise SystemExit(f"{role} is missing or outside the package: {path}")
    hashes = {role: _sha256_file(path) for role, path in paths.items()}

    manifest = json.loads(paths["training_manifest"].read_text(encoding="utf-8"))
    report = yaml.load(paths["training_report"].read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    train_args = yaml.load(paths["training_args"].read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    if manifest.get("task") != "pose" or manifest.get("set_id") != args.model_set_id:
        raise SystemExit("Training manifest task or set_id differs from the requested model.")
    datasets = manifest.get("datasets") or []
    if len(datasets) != 1:
        raise SystemExit("Measurement requires exactly one (merged) training dataset.")
    dataset = datasets[0]
    zarr_path = str(dataset["zarr_path"])
    keypoints_path = str(dataset["keypoints_array_path"])
    roi_path = f"crop_runs/{dataset['source_crop_run']}/roi_images"

    group = zarr.open_group(zarr_path, mode="r", use_consolidated=False)
    rois = group[roi_path]
    val = np.sort(np.asarray(group["splits/val_indices"][:], dtype=np.int64))
    rng = np.random.default_rng(int(args.seed))
    count = min(int(args.sample_rows), int(val.size))
    rows = [int(r) for r in np.sort(rng.choice(val, size=count, replace=False))]
    images = [np.asarray(rois[r], dtype=np.uint8) for r in rows]
    labels = sampled_labels(group, keypoints_path, rows)
    source_shape = tuple(int(v) for v in images[0].shape[:2])
    if any(tuple(image.shape) != source_shape for image in images):
        raise SystemExit("Training crops do not share one ROI shape.")

    model = YOLO(str(paths["weights"]))
    stride = int(max(int(s) for s in model.model.stride))
    predict = _make_predictor(
        model, device=args.device, conf=float(args.conf), iou=float(args.iou), batch=int(args.batch)
    )

    args_imgsz = int(train_args["imgsz"])
    report_imgsz = int(report["training_params"]["imgsz"])
    candidate_sizes = sorted({args_imgsz, *source_shape[:1], *args.network_candidate})
    network_candidates = []
    for size in candidate_sizes:
        stats = measure_network_candidate(
            predict, images, labels, network_shape_hw=_square(size)
        )
        network_candidates.append(
            {"network_shape_hw": list(_square(size)), "stats": stats.to_json()}
        )
        print(f"network {size}: {stats.to_json()}", flush=True)

    from fisheye.shared.pose_network_geometry_measurement import (
        DEFAULT_POLICY,
        select_network,
    )

    selected = select_network(network_candidates, DEFAULT_POLICY)
    modes = args.input_mode or ["tensor"]
    native_profiles = []
    for native in sorted(set(args.native_shape)):
        native_hw = _square(native)
        # Candidates: the smallest stride-aligned extent that holds the native
        # ROI (identity when already aligned) and the measured network extent.
        aligned = _square(-(-native // stride) * stride)
        options = sorted({aligned, selected})
        for submitted in options:
            if submitted[0] < native:
                continue
            for mode in modes:
                stats = measure_native_profile(
                    predict,
                    images,
                    labels,
                    native_shape_hw=native_hw,
                    submitted_shape_hw=submitted,
                    network_shape_hw=submitted,
                    input_mode=mode,
                )
                native_profiles.append(
                    {
                        "native_shape_hw": list(native_hw),
                        "submitted_shape_hw": list(submitted),
                        "network_shape_hw": list(submitted),
                        "input_mode": mode,
                        "stats": stats.to_json(),
                    }
                )
                print(f"native {native} -> {submitted[0]} {mode}: {stats.to_json()}", flush=True)

    receipt = build_measurement_receipt(
        model={
            "set_id": args.model_set_id,
            "run_id": args.model_run_id,
            "weights_sha256": hashes["weights"],
        },
        training_evidence_sha256={
            role: hashes[role]
            for role in ("training_manifest", "training_report", "training_args")
        },
        recorded_imgsz={"training_args": args_imgsz, "training_report": report_imgsz},
        training_source_shape_hw=source_shape,
        model_stride=stride,
        dataset={
            "zarr_path": zarr_path,
            "keypoints_array_path": keypoints_path,
            "roi_images_array_path": roi_path,
            "split": "val",
            "split_row_count": int(val.size),
            "seed": int(args.seed),
            "sampled_rows": rows,
            "sampled_rows_sha256": canonical_json_sha256(rows),
            "sampled_pixels_sha256": sha256_array_bytes(images),
            "sampled_labels_sha256": sha256_array_bytes(labels),
        },
        runtime={
            "ultralytics_version": importlib.metadata.version("ultralytics"),
            "torch_version": torch.__version__,
            "device": str(args.device),
            "conf": float(args.conf),
            "iou": float(args.iou),
            "max_det": 1,
        },
        network_candidates=network_candidates,
        native_profiles=native_profiles,
    )
    payload = receipt["payload"]
    summary = {
        "selected_network_shape_hw": payload["selected_network_shape_hw"],
        "recorded_imgsz": payload["recorded_imgsz"],
        "reference_error_millipx": payload["reference_error_millipx"],
        "native_profiles": [
            {k: p[k] for k in ("native_shape_hw", "submitted_shape_hw", "input_mode", "status")}
            | {"median_error_millipx": p["stats"]["median_error_millipx"]}
            for p in payload["native_profiles"]
        ],
        "payload_digest": receipt["payload_digest"],
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0
    output = (args.output or root / MEASUREMENT_FILENAME).expanduser().resolve()
    _write_atomic(output, receipt)
    print(json.dumps({"output": str(output), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
