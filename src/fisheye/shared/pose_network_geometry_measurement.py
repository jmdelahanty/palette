"""Measured network geometry for pose models whose recorded ``imgsz`` is untrusted.

A model's ``args.yaml`` ``imgsz`` is what the trainer was asked for, not
necessarily what the network saw: the 2026-05-20 pose model records
``imgsz: 256`` but was trained on 512 x 512 native crops and finds no fish at
256.  This module turns a measurement on the model's own labelled validation
crops into a digest-bound receipt that states:

* which network extent the model was trained at (the candidate whose
  keypoint error against the reviewed labels is lowest among candidates that
  detect the fish on enough rows); and
* for each native ROI extent a deployment may submit, which exact
  native -> submitted -> network profile is accepted (zero-pad only, never a
  resize or crop of native pixels), and which are rejected.

The receipt records raw per-candidate statistics plus the fixed decision
policy.  Every accept/reject decision is recomputed from those statistics on
validation, so a receipt whose statuses were edited fails closed.

This module has no model, torch, or zarr dependency.  The measuring command
(``fisheye.utils.measure_pose_network_geometry``) supplies a predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from fisheye.shared.model_input_transform import resolve_model_input_transform
from fisheye.shared.zarr.manifest_digest import (
    CANONICAL_JSON_DIGEST_ALGORITHM,
    canonical_json_sha256,
)


MEASUREMENT_SCHEMA_ID = "palette.pose_network_geometry_measurement"
MEASUREMENT_SCHEMA_VERSION = 1
MEASUREMENT_FILENAME = "pose_network_geometry_measurement.json"
MEASUREMENT_EVIDENCE_ID = "pose_network_geometry_measurement_v1"
WINDOW_POLICY = "native_window_centered_on_label_mean_clamped_inside_training_crop_v1"
ERROR_METRIC = (
    "median_over_labelled_keypoints_of_euclidean_error_native_px_on_detected_rows"
)
INPUT_MODES = ("numpy-list", "tensor")

# Fixed decision policy.  Changing these values is a policy change and must
# bump MEASUREMENT_SCHEMA_VERSION.
DEFAULT_POLICY: dict[str, int] = {
    # A candidate must detect the fish on at least this fraction of rows
    # (per mille).
    "min_detection_per_mille": 980,
    # A native profile is acceptable when its median error is within this
    # ratio (per mille) of the selected training-geometry error.
    "max_error_ratio_per_mille": 1250,
}


class PoseNetworkGeometryError(ValueError):
    """Raised when a geometry measurement is missing, stale, or inconsistent."""


def _fail(message: str) -> None:
    raise PoseNetworkGeometryError(message)


def _exact_fields(value: Any, *, fields: set[str], field: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        _fail(f"{field} does not use the exact controlled field set.")
    return dict(value)


def _shape(value: Any, *, field: str) -> tuple[int, int]:
    if (
        type(value) is not list
        or len(value) != 2
        or any(type(item) is not int or item <= 0 for item in value)
    ):
        _fail(f"{field} must be an exact positive [height, width] list.")
    return int(value[0]), int(value[1])


def _nonneg_int(value: Any, *, field: str) -> int:
    if type(value) is not int or value < 0:
        _fail(f"{field} must be a nonnegative exact integer.")
    return int(value)


def _sha256(value: Any, *, field: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        _fail(f"{field} must be one lowercase SHA-256 digest.")
    return value


def _text(value: Any, *, field: str) -> str:
    if type(value) is not str or not value or value.strip() != value:
        _fail(f"{field} must be one nonempty canonical string.")
    return value


# ---------------------------------------------------------------------------
# Measurement


Predictor = Callable[
    [Sequence[np.ndarray], tuple[int, int], str],
    Sequence[Optional[np.ndarray]],
]
"""``predict(submitted_uint8_images, network_hw, input_mode)``.

Each image is a 2-D uint8 luma array at the submitted extent.  The return is
one ``(K, 2)`` keypoint array per image, in submitted-image pixel
coordinates, or ``None`` when no pose was detected.
"""


@dataclass(frozen=True)
class CandidateStats:
    detected_rows: int
    total_rows: int
    median_error_millipx: Optional[int]
    p95_error_millipx: Optional[int]

    def to_json(self) -> dict[str, Any]:
        return {
            "detected_rows": self.detected_rows,
            "total_rows": self.total_rows,
            "median_error_millipx": self.median_error_millipx,
            "p95_error_millipx": self.p95_error_millipx,
        }


def native_window_origin(
    label_xy: np.ndarray,
    *,
    source_shape_hw: tuple[int, int],
    native_shape_hw: tuple[int, int],
) -> tuple[int, int]:
    """Top-left (y, x) of a native window centred on the labelled fish."""

    finite = label_xy[np.isfinite(label_xy).all(axis=1)]
    if finite.size == 0:
        _fail("A measured row has no finite labelled keypoint.")
    cx, cy = finite.mean(axis=0)
    source_h, source_w = source_shape_hw
    native_h, native_w = native_shape_hw
    if native_h > source_h or native_w > source_w:
        _fail("A native window cannot exceed the training crop.")
    x0 = int(np.clip(int(round(float(cx))) - native_w // 2, 0, source_w - native_w))
    y0 = int(np.clip(int(round(float(cy))) - native_h // 2, 0, source_h - native_h))
    return y0, x0


def _stats(
    predictions: Sequence[Optional[np.ndarray]],
    labels: Sequence[np.ndarray],
    offsets_xy: Sequence[tuple[float, float]],
) -> CandidateStats:
    errors: list[np.ndarray] = []
    detected = 0
    for pred, label, (ox, oy) in zip(predictions, labels, offsets_xy, strict=True):
        if pred is None:
            continue
        pred = np.asarray(pred, dtype=np.float64)
        if pred.shape != label.shape:
            _fail(
                f"Predicted keypoints {pred.shape} differ from labels {label.shape}."
            )
        detected += 1
        native = pred + np.array([ox, oy], dtype=np.float64)
        err = np.linalg.norm(native - label, axis=1)
        errors.append(err[np.isfinite(err)])
    if detected == 0:
        return CandidateStats(0, len(labels), None, None)
    flat = np.concatenate(errors) if errors else np.zeros(0)
    if flat.size == 0:
        return CandidateStats(detected, len(labels), None, None)
    return CandidateStats(
        detected_rows=detected,
        total_rows=len(labels),
        median_error_millipx=int(round(float(np.median(flat)) * 1000)),
        p95_error_millipx=int(round(float(np.percentile(flat, 95)) * 1000)),
    )


def measure_network_candidate(
    predict: Predictor,
    images: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    *,
    network_shape_hw: tuple[int, int],
) -> CandidateStats:
    """Submit whole training crops; the runtime resizes to the network extent."""

    predictions = predict(list(images), network_shape_hw, "numpy-list")
    return _stats(predictions, labels, [(0.0, 0.0)] * len(images))


def measure_native_profile(
    predict: Predictor,
    images: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    *,
    native_shape_hw: tuple[int, int],
    submitted_shape_hw: tuple[int, int],
    network_shape_hw: tuple[int, int],
    input_mode: str,
) -> CandidateStats:
    """Cut a native window around each labelled fish, zero-pad, and predict."""

    source_shape = tuple(int(v) for v in images[0].shape[:2])
    transform = resolve_model_input_transform(
        native_shape_hw,
        mode="identity" if native_shape_hw == submitted_shape_hw else "pad_to_size",
        model_hw=submitted_shape_hw,
    )
    submitted: list[np.ndarray] = []
    offsets: list[tuple[float, float]] = []
    for image, label in zip(images, labels, strict=True):
        y0, x0 = native_window_origin(
            label, source_shape_hw=source_shape, native_shape_hw=native_shape_hw
        )
        window = np.ascontiguousarray(
            image[y0 : y0 + native_shape_hw[0], x0 : x0 + native_shape_hw[1]]
        )
        submitted.append(transform.apply_numpy_luma_batch(window[None, ...])[0])
        offsets.append(
            (float(x0 - transform.pad_left), float(y0 - transform.pad_top))
        )
    predictions = predict(submitted, network_shape_hw, input_mode)
    return _stats(predictions, labels, offsets)


# ---------------------------------------------------------------------------
# Decisions (recomputed on validation)


def _passes_detection(stats: Mapping[str, Any], policy: Mapping[str, int]) -> bool:
    total = int(stats["total_rows"])
    return (
        total > 0
        and stats["median_error_millipx"] is not None
        and int(stats["detected_rows"]) * 1000
        >= int(policy["min_detection_per_mille"]) * total
    )


def select_network(
    candidates: Sequence[Mapping[str, Any]],
    policy: Mapping[str, int],
) -> tuple[int, int]:
    passing = [c for c in candidates if _passes_detection(c["stats"], policy)]
    if not passing:
        _fail("No network candidate detects the fish on enough validation rows.")
    best = min(int(c["stats"]["median_error_millipx"]) for c in passing)
    winners = [c for c in passing if int(c["stats"]["median_error_millipx"]) == best]
    if len(winners) != 1:
        _fail("Network candidates tie on error; the measurement is ambiguous.")
    return tuple(winners[0]["network_shape_hw"])  # type: ignore[return-value]


def decide_native_profiles(
    profiles: Sequence[Mapping[str, Any]],
    *,
    reference_error_millipx: int,
    policy: Mapping[str, int],
) -> list[str]:
    """Return 'accepted'/'rejected' for each profile, in input order."""

    limit = reference_error_millipx * int(policy["max_error_ratio_per_mille"])
    eligible = [
        _passes_detection(p["stats"], policy)
        and int(p["stats"]["median_error_millipx"]) * 1000 <= limit
        for p in profiles
    ]
    statuses = ["rejected"] * len(profiles)
    by_native: dict[tuple[int, int], list[int]] = {}
    for index, profile in enumerate(profiles):
        by_native.setdefault(tuple(profile["native_shape_hw"]), []).append(index)
    for indexes in by_native.values():
        ok = [i for i in indexes if eligible[i]]
        if not ok:
            continue
        best = min(int(profiles[i]["stats"]["median_error_millipx"]) for i in ok)
        winners = [
            i for i in ok if int(profiles[i]["stats"]["median_error_millipx"]) == best
        ]
        if len(winners) != 1:
            _fail("Native profiles tie on error; the measurement is ambiguous.")
        statuses[winners[0]] = "accepted"
    return statuses


# ---------------------------------------------------------------------------
# Receipt


def build_measurement_receipt(
    *,
    model: Mapping[str, str],
    training_evidence_sha256: Mapping[str, str],
    recorded_imgsz: Mapping[str, Any],
    training_source_shape_hw: tuple[int, int],
    model_stride: int,
    dataset: Mapping[str, Any],
    runtime: Mapping[str, Any],
    network_candidates: Sequence[Mapping[str, Any]],
    native_profiles: Sequence[Mapping[str, Any]],
    policy: Mapping[str, int] = DEFAULT_POLICY,
) -> dict[str, Any]:
    """Assemble a receipt and fill in every derived decision."""

    selected = select_network(network_candidates, policy)
    reference = next(
        int(c["stats"]["median_error_millipx"])
        for c in network_candidates
        if tuple(c["network_shape_hw"]) == selected
    )
    statuses = decide_native_profiles(
        native_profiles, reference_error_millipx=reference, policy=policy
    )
    payload = {
        "model": dict(model),
        "training_evidence_sha256": dict(training_evidence_sha256),
        "recorded_imgsz": dict(recorded_imgsz),
        "training_source_shape_hw": list(training_source_shape_hw),
        "model_stride": int(model_stride),
        "dataset": dict(dataset),
        "runtime": dict(runtime),
        "policy": dict(policy),
        "error_metric": ERROR_METRIC,
        "window_policy": WINDOW_POLICY,
        "network_candidates": [
            {
                "network_shape_hw": list(c["network_shape_hw"]),
                "stats": dict(c["stats"]),
            }
            for c in network_candidates
        ],
        "selected_network_shape_hw": list(selected),
        "reference_error_millipx": reference,
        "native_profiles": [
            {
                "native_shape_hw": list(p["native_shape_hw"]),
                "submitted_shape_hw": list(p["submitted_shape_hw"]),
                "network_shape_hw": list(p["network_shape_hw"]),
                "input_mode": p["input_mode"],
                "stats": dict(p["stats"]),
                "status": status,
            }
            for p, status in zip(native_profiles, statuses, strict=True)
        ],
    }
    receipt = {
        "schema_id": MEASUREMENT_SCHEMA_ID,
        "schema_version": MEASUREMENT_SCHEMA_VERSION,
        "digest_algorithm": CANONICAL_JSON_DIGEST_ALGORITHM,
        "payload_digest": canonical_json_sha256(payload),
        "payload": payload,
    }
    validate_measurement_receipt(receipt)
    return receipt


_STATS_FIELDS = {
    "detected_rows",
    "total_rows",
    "median_error_millipx",
    "p95_error_millipx",
}


def _validate_stats(value: Any, *, field: str) -> dict[str, Any]:
    stats = _exact_fields(value, fields=_STATS_FIELDS, field=field)
    total = _nonneg_int(stats["total_rows"], field=f"{field}.total_rows")
    detected = _nonneg_int(stats["detected_rows"], field=f"{field}.detected_rows")
    if total == 0 or detected > total:
        _fail(f"{field} row counts are invalid.")
    for key in ("median_error_millipx", "p95_error_millipx"):
        if stats[key] is not None:
            _nonneg_int(stats[key], field=f"{field}.{key}")
    if (stats["median_error_millipx"] is None) != (stats["p95_error_millipx"] is None):
        _fail(f"{field} error statistics must both be present or both be null.")
    return stats


@dataclass(frozen=True)
class MeasuredGeometry:
    payload_digest: str
    set_id: str
    run_id: str
    weights_sha256: str
    training_evidence_sha256: Mapping[str, str]
    recorded_args_imgsz: int
    recorded_report_imgsz: int
    training_source_shape_hw: tuple[int, int]
    network_shape_hw: tuple[int, int]
    model_stride: int
    ultralytics_version: str
    native_profiles: tuple[Mapping[str, Any], ...]


def validate_measurement_receipt(document: Any) -> MeasuredGeometry:
    """Validate a receipt and recompute every decision it records."""

    top = _exact_fields(
        document,
        fields={
            "schema_id",
            "schema_version",
            "digest_algorithm",
            "payload_digest",
            "payload",
        },
        field="pose network geometry measurement",
    )
    if (
        top["schema_id"] != MEASUREMENT_SCHEMA_ID
        or top["schema_version"] != MEASUREMENT_SCHEMA_VERSION
        or top["digest_algorithm"] != CANONICAL_JSON_DIGEST_ALGORITHM
    ):
        _fail("Pose network geometry measurement schema identity is unsupported.")
    payload = _exact_fields(
        top["payload"],
        fields={
            "model",
            "training_evidence_sha256",
            "recorded_imgsz",
            "training_source_shape_hw",
            "model_stride",
            "dataset",
            "runtime",
            "policy",
            "error_metric",
            "window_policy",
            "network_candidates",
            "selected_network_shape_hw",
            "reference_error_millipx",
            "native_profiles",
        },
        field="measurement payload",
    )
    digest = _sha256(top["payload_digest"], field="measurement payload_digest")
    if digest != canonical_json_sha256(payload):
        _fail("Pose network geometry measurement payload digest is stale.")

    model = _exact_fields(
        payload["model"],
        fields={"set_id", "run_id", "weights_sha256"},
        field="measurement model",
    )
    evidence = _exact_fields(
        payload["training_evidence_sha256"],
        fields={"training_manifest", "training_report", "training_args"},
        field="measurement training_evidence_sha256",
    )
    for role, value in evidence.items():
        _sha256(value, field=f"training_evidence_sha256.{role}")
    recorded = _exact_fields(
        payload["recorded_imgsz"],
        fields={"training_args", "training_report"},
        field="measurement recorded_imgsz",
    )
    args_imgsz = recorded["training_args"]
    report_imgsz = recorded["training_report"]
    if type(args_imgsz) is not int or args_imgsz <= 0:
        _fail("recorded_imgsz.training_args must be a positive exact integer.")
    if type(report_imgsz) is not int or report_imgsz <= 0:
        _fail("recorded_imgsz.training_report must be a positive exact integer.")
    source_shape = _shape(
        payload["training_source_shape_hw"], field="training_source_shape_hw"
    )
    stride = payload["model_stride"]
    if type(stride) is not int or stride <= 0:
        _fail("Measurement model_stride must be a positive exact integer.")
    dataset = _exact_fields(
        payload["dataset"],
        fields={
            "zarr_path",
            "keypoints_array_path",
            "roi_images_array_path",
            "split",
            "split_row_count",
            "seed",
            "sampled_rows",
            "sampled_rows_sha256",
            "sampled_pixels_sha256",
            "sampled_labels_sha256",
        },
        field="measurement dataset",
    )
    rows = dataset["sampled_rows"]
    if type(rows) is not list or not rows or any(type(r) is not int for r in rows):
        _fail("Measurement sampled_rows must be a nonempty list of integers.")
    if dataset["sampled_rows_sha256"] != canonical_json_sha256(rows):
        _fail("Measurement sampled_rows digest is stale.")
    if dataset["split"] != "val":
        _fail("Geometry must be measured on the held-out validation split.")
    for key in ("sampled_pixels_sha256", "sampled_labels_sha256"):
        _sha256(dataset[key], field=f"dataset.{key}")
    runtime = _exact_fields(
        payload["runtime"],
        fields={"ultralytics_version", "torch_version", "device", "conf", "iou", "max_det"},
        field="measurement runtime",
    )
    ultralytics_version = _text(
        runtime["ultralytics_version"], field="runtime.ultralytics_version"
    )
    policy = _exact_fields(
        payload["policy"], fields=set(DEFAULT_POLICY), field="measurement policy"
    )
    if policy != DEFAULT_POLICY:
        _fail("Measurement policy differs from schema version 1's fixed policy.")
    if payload["error_metric"] != ERROR_METRIC or payload["window_policy"] != WINDOW_POLICY:
        _fail("Measurement metric or window policy is unsupported.")

    candidates = payload["network_candidates"]
    if type(candidates) is not list or not candidates:
        _fail("Measurement network_candidates must be a nonempty list.")
    seen: set[tuple[int, int]] = set()
    for index, candidate in enumerate(candidates):
        record = _exact_fields(
            candidate,
            fields={"network_shape_hw", "stats"},
            field=f"network_candidates[{index}]",
        )
        shape = _shape(record["network_shape_hw"], field="candidate network_shape_hw")
        if shape in seen:
            _fail("Network candidates must be unique.")
        seen.add(shape)
        if shape[0] % stride or shape[1] % stride:
            _fail("Network candidates must align to the model stride.")
        stats = _validate_stats(record["stats"], field=f"network_candidates[{index}].stats")
        if stats["total_rows"] != len(rows):
            _fail("Network candidate row count differs from the sampled rows.")
    if (args_imgsz, args_imgsz) not in seen:
        _fail("The recorded args imgsz must be measured as a network candidate.")
    selected = select_network(candidates, policy)
    if list(selected) != payload["selected_network_shape_hw"]:
        _fail("Recorded selected network shape disagrees with the measurements.")
    reference = next(
        int(c["stats"]["median_error_millipx"])
        for c in candidates
        if tuple(c["network_shape_hw"]) == selected
    )
    if payload["reference_error_millipx"] != reference:
        _fail("Recorded reference error disagrees with the selected candidate.")

    profiles = payload["native_profiles"]
    if type(profiles) is not list or not profiles:
        _fail("Measurement native_profiles must be a nonempty list.")
    keys: set[tuple[Any, ...]] = set()
    for index, profile in enumerate(profiles):
        record = _exact_fields(
            profile,
            fields={
                "native_shape_hw",
                "submitted_shape_hw",
                "network_shape_hw",
                "input_mode",
                "stats",
                "status",
            },
            field=f"native_profiles[{index}]",
        )
        native = _shape(record["native_shape_hw"], field="native_shape_hw")
        submitted = _shape(record["submitted_shape_hw"], field="submitted_shape_hw")
        network = _shape(record["network_shape_hw"], field="network_shape_hw")
        if record["input_mode"] not in INPUT_MODES:
            _fail("Native profile input_mode is unsupported.")
        if native[0] > source_shape[0] or native[1] > source_shape[1]:
            _fail("A native profile cannot exceed the training crop.")
        if submitted[0] < native[0] or submitted[1] < native[1]:
            _fail("Native profiles may pad but never crop or shrink native pixels.")
        if submitted != network:
            _fail("Measured native profiles submit exactly the network extent.")
        if network[0] % stride or network[1] % stride:
            _fail("Native profile network extent must align to the model stride.")
        key = (native, submitted, network, record["input_mode"])
        if key in keys:
            _fail("Native profiles must be unique.")
        keys.add(key)
        stats = _validate_stats(record["stats"], field=f"native_profiles[{index}].stats")
        if stats["total_rows"] != len(rows):
            _fail("Native profile row count differs from the sampled rows.")
    expected = decide_native_profiles(
        profiles, reference_error_millipx=reference, policy=policy
    )
    if [p["status"] for p in profiles] != expected:
        _fail("Recorded native profile statuses disagree with the measurements.")

    return MeasuredGeometry(
        payload_digest=digest,
        set_id=_text(model["set_id"], field="model.set_id"),
        run_id=_text(model["run_id"], field="model.run_id"),
        weights_sha256=_sha256(model["weights_sha256"], field="model.weights_sha256"),
        training_evidence_sha256=evidence,
        recorded_args_imgsz=int(args_imgsz),
        recorded_report_imgsz=int(report_imgsz),
        training_source_shape_hw=source_shape,
        network_shape_hw=selected,
        model_stride=int(stride),
        ultralytics_version=ultralytics_version,
        native_profiles=tuple(profiles),
    )


def sha256_array_bytes(arrays: Sequence[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype.str).encode("ascii"))
        digest.update(repr(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


__all__ = [
    "CandidateStats",
    "DEFAULT_POLICY",
    "MEASUREMENT_EVIDENCE_ID",
    "MEASUREMENT_FILENAME",
    "MEASUREMENT_SCHEMA_ID",
    "MEASUREMENT_SCHEMA_VERSION",
    "MeasuredGeometry",
    "PoseNetworkGeometryError",
    "build_measurement_receipt",
    "decide_native_profiles",
    "measure_native_profile",
    "measure_network_candidate",
    "native_window_origin",
    "select_network",
    "sha256_array_bytes",
    "validate_measurement_receipt",
]
