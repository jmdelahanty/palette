"""Opt-in eye-mask quality gate for eye_angle_analysis.v6 and .v7.

Fixture: the shared v6/v7 eye-angle sources (``tmv6.build_v6_source``,
``tv7``'s eye-geometry writer) whose stub refined run is replaced by the
manifest and row-identity arrays of a real published refined core member;
a real raw member; and a real quality run computed by the existing quality
publisher (raw-agreement recipe unless stated) over that refined member, in a
standalone selector-ineligible quality store or copied into the recording.

Rows: CUT (one raw blob cut in two: both eyes proposed unusable) and SHAVED
(the left eye kept too little of its raw blob: left only); every other row is
clean.  Rows 2 and 7 have an unusable subject-shape body frame (keypoint
fallback) and stay valid.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from fisheye.analysis import eye_angle_analysis as eye_writer
from fisheye.analysis.eye_angle_io import (
    EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    EyeAngleIOError,
    _require_eye_angle_payload_contract,
    load_eye_angle_run_tables,
)
from fisheye.analysis.eye_angle_kernel import _smooth_signal
from fisheye.analysis_workflows.materializers import eye_angles as mod
from fisheye.analytics_exports.eye_trace_samples import bind_eye_trace_source
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.benchmark_runtime import sha256_array
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    publish_selector_ineligible_subject_mask_core_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_producer import (
    SUBJECT_V1_LR_COMPONENTS,
    SubjectV1LrObservationQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_publication import (
    publish_selector_ineligible_subject_mask_quality_snapshot,
)
from fisheye.shared.zarr.subject_mask_quality_raw_agreement import (
    SubjectV1LrRawAgreementQualityPolicy,
)
from fisheye.shared.zarr.subject_mask_quality_raw_source import (
    SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS,
)
from fisheye.shared.zarr.subject_mask_quality_schema import (
    SubjectMaskQualitySourceReference,
)
from fisheye.shared.zarr.subject_mask_quality_verdicts import (
    build_subject_mask_quality_eye_verdict_record,
    exact_subject_mask_quality_run_name,
    resolve_subject_mask_quality_eye_verdicts,
    validate_subject_mask_quality_eye_verdict_record,
)
from fisheye.shared.zarr.subject_mask_schema import (
    SubjectMaskComponentRegistry,
    derive_subject_mask_frame_row_offsets,
    derive_subject_mask_metrics,
)
from tests.unit.fisheye import test_eye_angle_materializer as tm
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6
from tests.unit.fisheye import test_eye_angle_method_v7 as tv7
from tests.unit.fisheye import test_subject_mask_quality_raw_binding as rb

V5 = eye_writer.EYE_ANGLE_METHOD_VERSION_V5
V6 = eye_writer.EYE_ANGLE_METHOD_VERSION_V6
V7 = eye_writer.EYE_ANGLE_METHOD_VERSION_V7
ROWS = 11
# Writer chunks are 3 rows: [0-2] [3-5] [6-8] [9-10].  SHAVED starts a chunk,
# SHAVED_RIGHT ends one and CUT sits in the middle of one.  (v7's synthetic
# eye-geometry ellipses fail on rows 1, 2 and 4, so gated rows avoid them.)
CUT = 7
SHAVED = 3
SHAVED_RIGHT = 5
LEFT_BIT = int(eye_writer.REASON_LEFT_EYE_MASK_QUALITY_UNUSABLE)
RIGHT_BIT = int(eye_writer.REASON_RIGHT_EYE_MASK_QUALITY_UNUSABLE)
REFINED_RUN = "refined_masks_1"
RAW_RUN = "raw_001"
QUALITY_RUN = "quality_raw_001"
H, W = rb.H, rb.W
KEYS = np.arange(1, ROWS + 1, dtype=np.uint64)
FRAMES = np.arange(ROWS, dtype=np.int64)
# v6 fixture: rows 9 and 10 are two detections of frame 9.
FRAMES_MULTI = np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9], dtype=np.int64)
_NARROW = (
    "instance_key",
    "source_crop_row_ids",
    "source_acquisition_frame_index",
    "frame_row_offsets",
    "available_channels",
)
_SOURCE_PATHS = ("masks_roi", *_NARROW)

LEFT_CHANNELS = (
    "left_deg",
    "left_signed_deg",
    "left_eye_angle_deg",
    "left_minor_signed_deg",
    "left_gaze_deg",
    "left_gaze_signed_deg",
    "left_nasal_gaze_deg",
)
RIGHT_CHANNELS = tuple(name.replace("left", "right") for name in LEFT_CHANNELS)
TWO_EYE_CHANNELS = (
    "vergence_deg",
    "vergence_signed_deg",
    "vergence_eye_angle_deg",
    "vergence_minor_signed_deg",
    "vergence_gaze_deg",
    "version_deg",
    "version_gaze_deg",
    "mean_eye_vergence_gaze_deg",
)
CENTROID_CHANNELS = ("left_centroid_deg", "right_centroid_deg", "vergence_centroid_deg")


@pytest.fixture(autouse=True)
def _no_registry(monkeypatch):
    monkeypatch.setattr(eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False)
    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", lambda *a, **k: False)


# ---------------------------------------------------------------------------
# Real refined, raw and quality members for ROWS rows.
# ---------------------------------------------------------------------------


def _surfaces() -> tuple[np.ndarray, np.ndarray]:
    shaved = rb._plane(rb.BLOB_A)
    shaved[4, 4:10] = 0
    shaved_right = rb._plane(rb.BLOB_B)
    shaved_right[4, 14:20] = 0
    masks = np.zeros((ROWS, 4, H, W), dtype=np.uint8)
    probabilities = np.zeros((ROWS, 3, H, W), dtype=np.uint8)
    for row in range(ROWS):
        left, right = rb._plane(rb.BLOB_A), rb._plane(rb.BLOB_B)
        if row == CUT:
            left, right = rb._plane(rb.A_LEFT_HALF), rb._plane(rb.A_RIGHT_HALF)
        elif row == SHAVED:
            left = shaved
        elif row == SHAVED_RIGHT:
            right = shaved_right
        masks[row, rb.BODY, 1:23, 1:23] = 1
        masks[row, rb.LEFT] = left
        masks[row, rb.RIGHT] = right
        masks[row, rb.BLADDER, 18:20, 10:12] = 1
        probabilities[row, 0] = masks[row, rb.BODY] * np.uint8(230)
        probabilities[row, 1] = rb._plane(rb.BLOB_A, rb.BLOB_B) * np.uint8(200)
        probabilities[row, 2] = masks[row, rb.BLADDER] * np.uint8(240)
    return masks, probabilities


def _common(n_channels: int, keys: np.ndarray = KEYS, frames: np.ndarray = FRAMES) -> dict[str, np.ndarray]:
    return {
        "source_crop_row_ids": np.arange(ROWS, dtype=np.int64),
        "instance_key": keys,
        "source_acquisition_frame_index": frames,
        "frame_row_offsets": derive_subject_mask_frame_row_offsets(frames, n_frames=ROWS),
        "source_crop_xywh": np.tile(np.asarray([[0, 0, W, H]], np.float32), (ROWS, 1)),
        "available_channels": np.ones((n_channels,), dtype=bool),
    }


def _crop(keys: np.ndarray = KEYS, frames: np.ndarray = FRAMES) -> dict[str, np.ndarray]:
    common = _common(4, keys, frames)
    return {
        "instance_key": keys,
        "source_acquisition_frame_index": frames,
        "source_crop_xywh": common["source_crop_xywh"],
    }


def publish_raw(root: Path, *, frames: np.ndarray = FRAMES):
    _, probabilities = _surfaces()
    metrics = derive_subject_mask_metrics((probabilities >= 128).astype(np.uint8))
    arrays = {
        **_common(3, KEYS, frames),
        **{f"metrics/{name}": value for name, value in metrics.items()},
        "mask_probs_roi": probabilities,
        "metrics/prob_max": np.max(probabilities, axis=(2, 3)).astype(np.float32) / 255.0,
    }
    return publish_selector_ineligible_subject_mask_core_snapshot(
        arrays,
        source_crop_arrays=_crop(KEYS, frames),
        source_manifest={"schema_id": "pytest.raw_source", "run_id": RAW_RUN},
        n_frames=ROWS,
        components=SubjectMaskComponentRegistry(rb.RAW_LABELS),
        destination=root / f"{RAW_RUN}.zarr",
        run_id=RAW_RUN,
        kind="raw_probability_uint8",
        source_run_path=f"subject_mask_shard_runs/{RAW_RUN}",
        created_by="pytest",
    )


def publish_refined(
    root: Path,
    *,
    keys: np.ndarray = KEYS,
    run_id: str = REFINED_RUN,
    frames: np.ndarray = FRAMES,
    variant: str = "pytest.refined_source",
    masks: np.ndarray | None = None,
):
    if masks is None:
        masks, _ = _surfaces()
    metrics = derive_subject_mask_metrics(masks)
    arrays = {
        **_common(4, keys, frames),
        **{f"metrics/{name}": value for name, value in metrics.items()},
        "masks_roi": masks,
    }
    return publish_selector_ineligible_subject_mask_core_snapshot(
        arrays,
        source_crop_arrays=_crop(keys, frames),
        source_manifest={"schema_id": variant, "run_id": run_id},
        n_frames=ROWS,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        destination=root / f"{run_id}.zarr",
        run_id=run_id,
        kind="refined_dense_core",
        source_run_path=f"refined_subject_mask_shard_runs/{run_id}",
        created_by="pytest",
    )


def _refined_run(publication) -> zarr.Group:
    return rb._open_run(publication, "refined_subject_masks_runs")


def publish_quality(
    root: Path,
    refined,
    raw,
    *,
    run_id: str = QUALITY_RUN,
    default: bool = False,
    policy: Any = None,
):
    refined_run = _refined_run(refined)
    source = SubjectMaskQualitySourceReference(
        run_name=refined.run_id,
        manifest_digest=canonical_json_sha256(refined.manifest),
        dense_array_values_sha256=sha256_array(np.asarray(refined_run["masks_roi"][...])),
        component_registry_digest=canonical_json_sha256(
            SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS).as_manifest()
        ),
        source_array_values_sha256={
            path: sha256_array(np.asarray(refined_run[path][...])) for path in _SOURCE_PATHS
        },
    )
    shadow = root / "quality"
    raw_run = rb._open_run(raw, "subject_mask_runs")
    return publish_selector_ineligible_subject_mask_quality_snapshot(
        {path: refined_run[path] for path in _SOURCE_PATHS},
        n_frames=ROWS,
        components=SubjectMaskComponentRegistry(SUBJECT_V1_LR_COMPONENTS),
        source=source,
        source_manifest=refined.manifest,
        destination=shadow / f"{run_id}.zarr",
        run_id=run_id,
        shadow_root=shadow,
        policy=(
            policy
            if policy is not None
            else SubjectV1LrObservationQualityPolicy()
            if default
            else SubjectV1LrRawAgreementQualityPolicy()
        ),
        source_compute_block_bytes=4 * H * W,
        created_by="pytest",
        **(
            {}
            if default
            else {
                "raw_source_arrays": {
                    path: raw_run[path] for path in SUBJECT_MASK_QUALITY_RAW_SOURCE_ARRAY_PATHS
                },
                "raw_source_manifest": raw.manifest,
            }
        ),
    )


def install_members(source: Path, refined, raw) -> None:
    """Put the real refined manifest and row arrays (and raw manifest) in the recording."""

    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    group = root.require_group(f"refined_subject_masks_runs/{REFINED_RUN}")
    real = _refined_run(refined)
    for name in _NARROW:
        if name in group:
            del group[name]
        group.create_array(name, data=np.asarray(real[name][...]))
    group.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = copy.deepcopy(refined.manifest)
    raw_group = root.require_group(f"subject_mask_runs/{RAW_RUN}")
    raw_group.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = copy.deepcopy(raw.manifest)
    zarr.consolidate_metadata(str(source))


def copy_quality_into(source: Path, quality) -> None:
    """Import the standalone quality run into the recording (as a bundle import would)."""

    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root.require_group("subject_mask_quality_runs")
    shutil.copytree(
        quality.output_path / "subject_mask_quality_runs" / quality.run_id,
        source / "subject_mask_quality_runs" / quality.run_id,
    )
    zarr.consolidate_metadata(str(source))


class Members:
    def __init__(
        self,
        tmp_path: Path,
        *,
        default: bool = False,
        frames: np.ndarray = FRAMES,
        policy: Any = None,
    ) -> None:
        upstream = tmp_path / "upstream"
        self.raw = publish_raw(upstream, frames=frames)
        self.refined = publish_refined(upstream, frames=frames)
        self.quality = publish_quality(
            upstream, self.refined, self.raw, default=default, policy=policy
        )

    @property
    def store(self) -> str:
        return str(self.quality.output_path)


def seal_bundle_binding(source: Path, refined_manifest: dict) -> None:
    """Make shape_1 a bundle-sourced subject shape sealing ``refined_manifest``."""

    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    shape = root["analysis/subject_shape_runs/shape_1"]
    record = {
        "authorities": {
            "refined_run_path": f"/refined_subject_masks_runs/{REFINED_RUN}",
            "refined_manifest_payload_digest": refined_manifest["payload_digest"],
        }
    }
    shape.attrs[eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_ATTR] = record
    shape.attrs[eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_DIGEST_ATTR] = (
        eye_writer._canonical_json_sha256(record)
    )
    zarr.consolidate_metadata(str(source))


# Distinct ellipses per eye (left 6x2, right 5x3.5), so a column holding one
# eye's ellipse can be told from the other's.
LEFT_MAJOR, RIGHT_MAJOR = 6.0, 5.0


def _build_v6_base(monkeypatch, source: Path, frames: np.ndarray) -> None:
    """``tmv6.build_v6_source`` with per-eye ellipses and chosen frame indices."""

    tm._build_source(source, rows=ROWS)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    shape = root["analysis/subject_shape_runs/shape_1"]
    for component, values in (
        ("eye_left", [1.0, 1.0, LEFT_MAJOR, 2.0, 80.0]),
        ("eye_right", [1.0, -1.0, RIGHT_MAJOR, 3.5, 100.0]),
    ):
        shape[f"components/{component}/ellipse_params"][:] = np.tile(
            np.asarray(values, np.float32), (ROWS, 1)
        )
    if not np.array_equal(frames, FRAMES):
        for path in (
            "keypoints_runs/kp_raw_1/source_acquisition_frame_index",
            "refined_keypoints_runs/kp_refined_1/frame_indices",
        ):
            root[path][:] = frames
        original = tm._fixture_temporal_authority

        def temporal(values, **kwargs):
            del values
            return original(np.asarray(frames, np.int64), **kwargs)

        monkeypatch.setattr(tm, "_fixture_temporal_authority", temporal)
    tmv6.add_body_frame_and_refined_run(root, rows=ROWS)
    tmv6.accept_v6_publication(monkeypatch, source)
    zarr.consolidate_metadata(str(source))


def build_gated_v6_source(
    tmp_path: Path,
    monkeypatch,
    *,
    default: bool = False,
    policy: Any = None,
    bundle_sourced: bool = True,
):
    source = tmp_path / "source.zarr"
    _build_v6_base(monkeypatch, source, FRAMES_MULTI)
    tv7.install_published_evidence_seam(monkeypatch)
    members = Members(tmp_path, default=default, frames=FRAMES_MULTI, policy=policy)
    install_members(source, members.refined, members.raw)
    if bundle_sourced:
        seal_bundle_binding(source, members.refined.manifest)
    return source, members


def build_gated_v7_source(
    tmp_path: Path,
    monkeypatch,
    *,
    record_pixel_digest: bool = True,
    pixel_provider: dict[str, Any] | None = None,
):
    """``record_pixel_digest=False`` makes the eye-geometry run a
    ``pixels_unverified_candidate`` (its mask run recorded no pixel digest).
    ``pixel_provider`` is the run's sealed provider record; absent, the
    standard ``verified_pixel_reader`` record (as #611's v7 fixture writes)."""

    source = tmp_path / "source.zarr"
    _build_v6_base(monkeypatch, source, FRAMES)
    tv7.install_published_evidence_seam(monkeypatch)
    members = Members(tmp_path)
    original = tv7._publish_refined_run

    def publish_then_install(root, refined_run, **kwargs):
        original(root, refined_run, **kwargs)
        group = root[f"refined_subject_masks_runs/{refined_run}"]
        real = _refined_run(members.refined)
        for name in _NARROW:
            if name in group:
                del group[name]
            group.create_array(name, data=np.asarray(real[name][...]))
        group.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = copy.deepcopy(
            members.refined.manifest
        )

    monkeypatch.setattr(tv7, "_publish_refined_run", publish_then_install)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    tv7.write_eye_geometry_run(
        root,
        rows=ROWS,
        record_pixel_digest=record_pixel_digest,
        pixel_provider=pixel_provider,
    )
    raw_group = root.require_group(f"subject_mask_runs/{RAW_RUN}")
    raw_group.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = copy.deepcopy(members.raw.manifest)
    zarr.consolidate_metadata(str(source))
    seal_bundle_binding(source, members.refined.manifest)
    return source, members


def run_writer(
    source: Path,
    run_name: str,
    method: str,
    *extra: str,
    backend: str = "serial_driver",
) -> zarr.Group:
    argv = [
        str(source),
        "--subject-shape-run",
        "shape_1",
        "--keypoint-run",
        "kp_raw_1",
        "--run-name",
        run_name,
        "--fps",
        "100",
        "--chunk-size",
        "3",
        "--smoothing-window",
        "3",
        "--quiet",
        "--eye-angle-method-version",
        method,
        "--execution-backend",
        backend,
        "--scheduler",
        "single-threaded",
        *(("--eye-geometry-run", tv7.GEOMETRY_RUN) if method == V7 else ()),
        *extra,
    ]
    eye_writer.run(eye_writer.build_parser().parse_args(argv))
    return zarr.open_group(str(source), mode="r", use_consolidated=False)[
        f"analysis/eye_angle_runs/{run_name}"
    ]


def gate_args(members: Members, *, run: str = QUALITY_RUN) -> tuple[str, ...]:
    return ("--mask-quality-run", run, "--mask-quality-store", members.store)


def _resolve(source: Path, method: str, **kwargs):
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    return eye_writer._resolve_eye_angle_inputs(
        root,
        subject_shape_run="shape_1",
        refined_subject_run=None,
        keypoint_run="kp_raw_1",
        method_version=method,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Gated output
# ---------------------------------------------------------------------------


def window_of(run) -> int:
    return int(run.attrs["angle_smoothing_window_detections"])


def _decoded(run) -> dict[str, np.ndarray]:
    from fisheye.shared.detect_reason_codec import decode_reason_bytes

    out = tmv6._decoded_outputs(run)
    names = list(decode_reason_bytes(run["median_channel_index/name"][:]))
    for table, prefix in (("roi_angles_median", "roi_angles"), ("frame_angles_median", "frame_angles")):
        values = np.asarray(run[table][:])
        for column, name in enumerate(names):
            out[f"{prefix}/{name}"] = values[:, column]
    return out


FALLBACK_BIT = int(eye_writer.REASON_BODY_FRAME_KEYPOINT_FALLBACK)
_BODY_FRAME_KEYS = ("origin_xy", "forward_axis_xy", "left_axis_xy", "heading_deg", "valid")


def _assert_gated_rows_use_keypoint_frame(
    source: Path,
    method: str,
    gated,
    plain,
    gated_rows: list[int],
    resolve_kwargs: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Every gated row's frame, heading, centroid angles and surviving-eye
    angles equal the keypoint-frame arithmetic on the run's own inputs; every
    other row's frame is the ungated run's.  Returns the expected body-frame
    row counts, which must equal the persisted gate block's."""

    from fisheye.analysis.eye_angle_kernel import (
        _process_chunk_with_body_frame,
        _supplied_body_frame_usable,
        _v6_supplied_origin_xy,
    )
    from fisheye.pose.body_frame import compute_keypoint_body_frame

    g, p = _decoded(gated), _decoded(plain)
    reasons = g["roi_qa/reason_codes"].astype(np.uint16)
    plain_reasons = p["roi_qa/reason_codes"].astype(np.uint16)
    rows = np.zeros(reasons.shape[0], dtype=bool)
    rows[gated_rows] = True
    assert np.array_equal(rows, (reasons & (LEFT_BIT | RIGHT_BIT)) != 0)
    context = _resolve(source, method, **(resolve_kwargs or {}))
    snap = eye_writer._load_eye_angle_chunk_input_snapshot(
        context, start_row=0, stop_row=int(reasons.shape[0])
    )
    usable = np.stack([(reasons & LEFT_BIT) == 0, (reasons & RIGHT_BIT) == 0], axis=1)
    keypoint_frame = compute_keypoint_body_frame(
        snap.keypoints_roi,
        keypoint_indices=context.keypoint_indices,
        detection_success=snap.detection_success,
    )
    expected = _process_chunk_with_body_frame(
        snap.ellipse_params,
        snap.ellipse_success,
        snap.keypoints_roi,
        snap.detection_success,
        keypoint_indices=context.keypoint_indices,
        body_frame=keypoint_frame,
        eye_mask_usable=usable,
    )
    supplied_usable = _supplied_body_frame_usable(
        origin_xy=_v6_supplied_origin_xy(
            snap.keypoints_roi, keypoint_indices=context.keypoint_indices
        ),
        forward_axis_xy=snap.body_frame_forward_axis_xy,
        left_axis_xy=snap.body_frame_left_axis_xy,
        valid=snap.body_frame_axis_valid,
    )
    for key in _BODY_FRAME_KEYS:
        observed = g[f"support/body_frame/{key}"]
        np.testing.assert_array_equal(
            observed[rows],
            np.asarray(getattr(keypoint_frame, key))[rows],
            err_msg=key,
        )
        np.testing.assert_array_equal(
            observed[~rows], p[f"support/body_frame/{key}"][~rows], err_msg=key
        )
    for name in CENTROID_CHANNELS:
        np.testing.assert_array_equal(
            g[f"roi_angles/{name}"][rows], getattr(expected, name)[rows], err_msg=name
        )
        np.testing.assert_array_equal(
            g[f"roi_angles/{name}"][~rows], p[f"roi_angles/{name}"][~rows], err_msg=name
        )
    for eye, channels in ((0, LEFT_CHANNELS), (1, RIGHT_CHANNELS)):
        for name in channels:
            np.testing.assert_array_equal(
                g[f"roi_angles/{name}"][rows], getattr(expected, name)[rows], err_msg=name
            )
    # Every gated row carries the fallback bit; the reason codes otherwise
    # differ from the ungated run only by the gate bits.
    assert ((reasons[rows] & FALLBACK_BIT) != 0).all()
    np.testing.assert_array_equal(
        reasons[~rows] & ~np.uint16(LEFT_BIT | RIGHT_BIT), plain_reasons[~rows]
    )
    np.testing.assert_array_equal(
        reasons[rows] & ~np.uint16(LEFT_BIT | RIGHT_BIT | FALLBACK_BIT),
        plain_reasons[rows] & ~np.uint16(FALLBACK_BIT),
    )
    counts = {
        "switched_from_supplied_frame": int(np.count_nonzero(rows & supplied_usable)),
        "supplied_frame_already_unusable": int(np.count_nonzero(rows & ~supplied_usable)),
    }
    gate = dict(gated.attrs)["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert gate["body_frame_row_counts"] == counts
    return counts


def _assert_gated_against_ungated(
    gated,
    plain,
    *,
    source: Path,
    method: str,
    distinct_eye_ellipses: bool = True,
    resolve_kwargs: dict[str, Any] | None = None,
) -> None:
    g = _decoded(gated)
    p = _decoded(plain)
    reasons = g["roi_qa/reason_codes"].astype(np.uint16)
    plain_reasons = p["roi_qa/reason_codes"].astype(np.uint16)
    gated_rows = [CUT, SHAVED, SHAVED_RIGHT]
    # The ungated run sees every gated row as a valid two-eye row.
    assert p["roi_qa/valid_frame"][gated_rows].all()
    assert not (plain_reasons & (LEFT_BIT | RIGHT_BIT)).any()

    # Fused pair (mid-chunk): both eyes gated.
    assert reasons[CUT] & LEFT_BIT and reasons[CUT] & RIGHT_BIT
    for name in ("valid_left", "valid_right", "valid_frame"):
        assert not g[f"roi_qa/{name}"][CUT]
    for name in (*LEFT_CHANNELS, *RIGHT_CHANNELS, *TWO_EYE_CHANNELS):
        assert np.isnan(g[f"roi_angles/{name}"][CUT]), name
    # One eye unusable (chunk start: left; chunk end: right): the other eye
    # is kept but measured on the keypoint frame (checked below), two-eye
    # quantities NaN.
    for row, gated_eye, kept_eye, bit, other_bit in (
        (SHAVED, LEFT_CHANNELS, RIGHT_CHANNELS, LEFT_BIT, RIGHT_BIT),
        (SHAVED_RIGHT, RIGHT_CHANNELS, LEFT_CHANNELS, RIGHT_BIT, LEFT_BIT),
    ):
        assert reasons[row] & bit and not reasons[row] & other_bit
        assert not g["roi_qa/valid_frame"][row]
        for name in gated_eye + TWO_EYE_CHANNELS:
            assert np.isnan(g[f"roi_angles/{name}"][row]), name
        for name in kept_eye:
            assert np.isfinite(g[f"roi_angles/{name}"][row]), name
    assert not g["roi_qa/valid_left"][SHAVED] and g["roi_qa/valid_right"][SHAVED]
    assert g["roi_qa/valid_left"][SHAVED_RIGHT] and not g["roi_qa/valid_right"][SHAVED_RIGHT]
    # Gated rows take the keypoint frame (SHAVED and SHAVED_RIGHT switch from a
    # usable supplied frame; the fixture's supplied frame is invalid on CUT).
    counts = _assert_gated_rows_use_keypoint_frame(
        source, method, gated, plain, gated_rows, resolve_kwargs
    )
    assert counts == {"switched_from_supplied_frame": 2, "supplied_frame_already_unusable": 1}
    # The fixture's supplied heading differs from the keypoint heading, so the
    # switch is observable on the switched rows.
    for row in (SHAVED, SHAVED_RIGHT):
        assert (
            g["support/body_frame/heading_deg"][row] != p["support/body_frame/heading_deg"][row]
        )

    # support/ellipse_* hold the last valid eye of the row (right, else left).
    support = {
        name: (
            np.asarray(gated[f"support/{name}"][:]),
            np.asarray(plain[f"support/{name}"][:]),
        )
        for name in ("ellipse_major", "ellipse_minor", "ellipse_ratio")
    }
    for name, (gv, pv) in support.items():
        assert np.isnan(gv[CUT]), name
        assert gv[SHAVED] == pv[SHAVED], name  # right still valid: unchanged
    if distinct_eye_ellipses:
        assert support["ellipse_major"][1][SHAVED_RIGHT] == RIGHT_MAJOR
        assert support["ellipse_major"][0][SHAVED_RIGHT] == LEFT_MAJOR

    keep = np.asarray([row not in gated_rows for row in range(ROWS)])
    for key, values in p.items():
        if not key.startswith(("roi_angles/", "roi_qa/", "roi_vectors/")):
            continue
        name = key.split("/", 1)[1]
        if key == "roi_qa/reason_codes":
            continue
        if any(token in name for token in ("_smoothed", "_delta", "_speed", "_accel", "_median")):
            continue
        # Base channels of unaffected rows are identical.
        np.testing.assert_array_equal(g[key][keep], values[keep], err_msg=key)
    for name in ("ellipse_major", "ellipse_minor", "ellipse_ratio"):
        gv, pv = support[name]
        np.testing.assert_array_equal(gv[keep], pv[keep], err_msg=name)
    # Centroid variants are re-derived from the (switched) base channels.
    for name in CENTROID_CHANNELS:
        smoothed_key = f"roi_angles/{name}_smoothed"
        np.testing.assert_allclose(
            g[smoothed_key],
            _smooth_signal(g[f"roi_angles/{name}"].astype(np.float32), window_of(gated)),
            equal_nan=True,
            err_msg=smoothed_key,
        )

    # The variants checked below are really stored (no vacuous skips).
    for key in (
        "roi_angles/left_deg_smoothed",
        "roi_angles/left_deg_median",
        "roi_angles/vergence_deg_smoothed",
        "roi_angles/vergence_deg_median",
        "frame_angles/left_deg_smoothed",
        "frame_angles/left_deg_median",
    ):
        assert key in g, key
    # Smoothed and median variants: NaN on gated rows; gated rows are not neighbours.
    window = int(gated.attrs["angle_smoothing_window_detections"])
    for name, rows in (
        *((name, [CUT, SHAVED]) for name in LEFT_CHANNELS),
        *((name, [CUT, SHAVED_RIGHT]) for name in RIGHT_CHANNELS),
        *((name, gated_rows) for name in TWO_EYE_CHANNELS),
    ):
        for variant in ("_smoothed", "_median"):
            key = f"roi_angles/{name}{variant}"
            if key not in g:
                continue
            assert np.isnan(g[key][rows]).all(), key
        smoothed_key = f"roi_angles/{name}_smoothed"
        if smoothed_key in g:
            expected = _smooth_signal(g[f"roi_angles/{name}"].astype(np.float32), window)
            expected[rows] = np.nan
            np.testing.assert_allclose(g[smoothed_key], expected, equal_nan=True, err_msg=name)
    # Frame rows carry the same gate (gated rows are single-detection frames).
    frame_reasons = g["frame_qa/reason_codes"].astype(np.uint16)
    assert frame_reasons[CUT] & LEFT_BIT and frame_reasons[CUT] & RIGHT_BIT
    assert frame_reasons[SHAVED_RIGHT] & RIGHT_BIT
    for name, rows in (("left_deg", [CUT, SHAVED]), ("right_deg", [CUT, SHAVED_RIGHT]), ("vergence_deg", gated_rows)):
        for variant in ("", "_smoothed", "_median"):
            key = f"frame_angles/{name}{variant}"
            if key in g:
                assert np.isnan(g[key][rows]).all(), key


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_gated_v6_direct_run(tmp_path, monkeypatch, backend) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    plain = run_writer(source, "eye_plain", V6)
    gated = run_writer(source, "eye_gated", V6, *gate_args(members), backend=backend)
    _assert_gated_against_ungated(gated, plain, source=source, method=V6)
    attrs = dict(gated.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    assert attrs["method_version"] == V6
    assert attrs["stage_selector_eligible"] is False
    assert attrs["source_mask_quality_run"] == QUALITY_RUN
    assert "source_mask_quality_run" not in plain.attrs
    assert {int(k): v for k, v in attrs["reason_code_map"].items()} == (
        eye_writer.REASON_CODE_MAP_V6_MASK_QUALITY_GATED
    )
    source_block = attrs["eye_angle_source_contracts"]["mask_quality"]
    record = source_block["quality_run"]
    assert record["run_name"] == QUALITY_RUN
    assert record["profile_id"] == "subject_v1_lr_raw_agreement_observation_local"
    assert record["quality_store"] == str(Path(members.store).resolve())
    assert record["refined_source"]["manifest_payload_digest"] == (
        members.refined.manifest["payload_digest"]
    )
    assert record["refined_source_arrays_verified"] == list(_NARROW)
    gate = attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert gate["gated_row_counts"] == {
        "eye_left": 2,
        "eye_right": 2,
        "either_eye": 3,
        "both_eyes": 1,
    }
    # Rows 9 and 10 are two detections of frame 9: frame NaN, multi bit.
    frame_reasons = np.asarray(_decoded(gated)["frame_qa/reason_codes"]).astype(np.uint16)
    assert frame_reasons[9] & int(eye_writer.REASON_MULTI_DETECTION)
    assert np.isnan(_decoded(gated)["frame_angles/left_deg"][9])
    assert gate["observation_verdict_used"] is False
    # The ungated twin keeps every grammar of the ungated v6 run.
    assert "mask_quality" not in plain.attrs["eye_angle_source_contracts"]
    assert {int(k): v for k, v in plain.attrs["reason_code_map"].items()} == (
        eye_writer.REASON_CODE_MAP_V6
    )


@pytest.mark.parametrize("backend", ["serial_driver", "dask_worker_chunks"])
def test_gated_v7_direct_run(tmp_path, monkeypatch, backend) -> None:
    source, members = build_gated_v7_source(tmp_path, monkeypatch)
    plain = run_writer(source, "eye_plain", V7)
    gated = run_writer(source, "eye_gated", V7, *gate_args(members), backend=backend)
    # v7 ellipses come from the eye-geometry run (same axis lengths per eye).
    _assert_gated_against_ungated(gated, plain, source=source, method=V7, distinct_eye_ellipses=False)
    attrs = dict(gated.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    assert attrs["method_version"] == V7
    assert set(attrs["eye_angle_source_contracts"]) >= {"ellipse_source", "mask_quality"}
    # A gated v7 run carries the current (moment-equivalent) v7 array-schema
    # text and eye-geometry descriptor, exactly as the ungated v7 run does.
    schema = {entry["path"]: entry for entry in attrs["eye_angle_array_schema"]["arrays"]}
    plain_schema = {
        entry["path"]: entry for entry in dict(plain.attrs)["eye_angle_array_schema"]["arrays"]
    }
    for path in ("support/ellipse_major", "support/ellipse_minor", "support/ellipse_ratio"):
        assert "moment-equivalent" in schema[path]["fill_semantics"], path
        assert not schema[path]["fill_semantics"].startswith("finite positive fitted"), path
        assert schema[path] == plain_schema[path], path
    assert attrs["eye_angle_array_schema"] == dict(plain.attrs)["eye_angle_array_schema"]
    assert (
        attrs["eye_angle_source_contracts"]["ellipse_source"]
        == dict(plain.attrs)["eye_angle_source_contracts"]["ellipse_source"]
    )
    compared = attrs["eye_angle_source_contracts"]["mask_quality"]["refined_binding"][
        "compared_with"
    ]
    assert [item["sealed_by"] for item in compared] == [
        eye_writer.EYE_ANGLE_MASK_QUALITY_SEALED_BY_SUBJECT_SHAPE,
        eye_writer.EYE_ANGLE_MASK_QUALITY_SEALED_BY_EYE_GEOMETRY,
    ]
    # Verified eye-geometry pixels are admitted by default, and the gated
    # algorithm contract carries the v7 pixel admission exactly as the
    # ungated one does, beside the gate block; the persisted-contract rebuild
    # reproduces both.
    contract = attrs["eye_angle_algorithm_contract"]
    pixels = contract["ellipse_input"]["eye_geometry_pixels"]
    assert pixels == dict(plain.attrs)["eye_angle_algorithm_contract"]["ellipse_input"][
        "eye_geometry_pixels"
    ]
    assert pixels["pixels_verified"] is True
    assert pixels["pixels_verified_required"] is True
    assert pixels["allow_unverified_eye_geometry_pixels"] is False
    # A standard run: the eye-geometry fixture records the verified pixel
    # reader, so no provider opt-in is needed or recorded.
    assert pixels["pixel_provider"] == STANDARD_PROVIDER
    assert pixels["pixel_provider_standard_required"] is True
    assert pixels["allow_custom_eye_geometry_pixel_provider"] is False
    admission = attrs["eye_angle_source_contracts"]["ellipse_source"]["admission"]
    assert admission["pixel_provider_standard_required"] is True
    assert admission["allow_custom_eye_geometry_pixel_provider"] is False
    assert "mask_quality_gate" in contract
    assert eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(attrs) == contract


STANDARD_PROVIDER = {"kind": "verified_pixel_reader", "factory": None}
CUSTOM_PROVIDER = dict(tv7.CUSTOM_PROVIDER)
UNVERIFIED_FLAG = eye_writer.EYE_ANGLE_V7_ALLOW_UNVERIFIED_PIXELS_FLAG
UNVERIFIED_MESSAGE = (
    r"'pixels_unverified_candidate' eye-geometry run.*--allow-unverified-eye-geometry-pixels"
)
CUSTOM_PROVIDER_FLAG = eye_writer.EYE_ANGLE_V7_ALLOW_CUSTOM_PIXEL_PROVIDER_FLAG
CUSTOM_PROVIDER_MESSAGE = tv7.CUSTOM_REFUSAL
_UNVERIFIED_PIXELS_RULE = (
    "an eye-geometry run whose crop pixels were not verified against the "
    "digest mask inference recorded is refused unless "
    "--allow-unverified-eye-geometry-pixels is given"
)
_PIXEL_PROVIDER_RULE = (
    "an eye-geometry run whose pixels came from a custom pixel provider (not "
    "the verified pixel reader the producer builds itself) is refused unless "
    "--allow-custom-eye-geometry-pixel-provider is given"
)
# The two independent v7 eye-geometry admissions the gate must honour:
# (source builder kwargs, refusal, opt-in flag, opt-in keyword, the
# eye_geometry_pixels record the admitted run must carry).
_V7_PIXEL_ADMISSIONS = {
    "unverified_pixels": (
        {"record_pixel_digest": False},
        UNVERIFIED_MESSAGE,
        UNVERIFIED_FLAG,
        "allow_unverified_eye_geometry_pixels",
        {
            "pixels_verified": False,
            "candidate_status": "pixels_unverified_candidate",
            "pixels_verified_required": False,
            "allow_unverified_eye_geometry_pixels": True,
            "rule": _UNVERIFIED_PIXELS_RULE,
            # The fixture's provider is the standard one.
            "pixel_provider": STANDARD_PROVIDER,
            "pixel_provider_standard_required": True,
            "allow_custom_eye_geometry_pixel_provider": False,
            "pixel_provider_rule": _PIXEL_PROVIDER_RULE,
        },
    ),
    "custom_provider": (
        # Verified digests: only the provider is non-standard.
        {"pixel_provider": CUSTOM_PROVIDER},
        CUSTOM_PROVIDER_MESSAGE,
        CUSTOM_PROVIDER_FLAG,
        "allow_custom_eye_geometry_pixel_provider",
        {
            "pixels_verified": True,
            "candidate_status": "pixels_verified_candidate",
            "pixels_verified_required": True,
            "allow_unverified_eye_geometry_pixels": False,
            "rule": _UNVERIFIED_PIXELS_RULE,
            "pixel_provider": CUSTOM_PROVIDER,
            "pixel_provider_standard_required": False,
            "allow_custom_eye_geometry_pixel_provider": True,
            "pixel_provider_rule": _PIXEL_PROVIDER_RULE,
        },
    ),
}


@pytest.mark.parametrize("admission_case", sorted(_V7_PIXEL_ADMISSIONS))
def test_gated_v7_pixel_admission_refused_by_default_and_admitted_by_opt_in(
    tmp_path, monkeypatch, admission_case
) -> None:
    """The gate neither bypasses nor replaces the v7 eye-geometry pixel
    admissions: a gated v7 run over an unverified-pixel or a custom-provider
    eye-geometry run is refused unless that admission's own opt-in is given,
    in the direct writer and the materializer, and the opt-in reaches the
    gated path and is recorded beside the gate block."""

    builder_kwargs, refusal, flag, keyword, expected_pixels = _V7_PIXEL_ADMISSIONS[
        admission_case
    ]
    source, members = build_gated_v7_source(tmp_path, monkeypatch, **builder_kwargs)
    zarr.consolidate_metadata(str(source))
    # Direct writer, gated, no opt-in: refused before anything is written
    # (serial driver and per-chunk workers).
    for backend in ("serial_driver", "dask_worker_chunks"):
        with pytest.raises(ValueError, match=refusal):
            run_writer(source, "eye_gated", V7, *gate_args(members), backend=backend)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "eye_gated" not in (root.get("analysis/eye_angle_runs") or {})
    plan_args = dict(
        run_name="eye_gated_m",
        eye_angle_method_version=V7,
        mask_quality_run=QUALITY_RUN,
        mask_quality_store=members.store,
        eye_geometry_run=tv7.GEOMETRY_RUN,
        **tmv6._MATERIALIZE_ARGS,
    )
    # Materializer plan, gated, no opt-in: refused.
    with pytest.raises(ValueError, match=refusal):
        mod.build_eye_angle_materialization_plan(
            source, scratch_root=tmp_path / "scratch_refused", **plan_args
        )
    if admission_case == "custom_provider":
        # The other admission's opt-in does not admit a custom provider.
        with pytest.raises(ValueError, match=refusal):
            run_writer(source, "eye_gated", V7, *gate_args(members), UNVERIFIED_FLAG)
        with pytest.raises(ValueError, match=refusal):
            mod.build_eye_angle_materialization_plan(
                source,
                scratch_root=tmp_path / "scratch_refused_other",
                allow_unverified_eye_geometry_pixels=True,
                **plan_args,
            )

    # Direct writer with the opt-in: admitted, gated and recorded.
    plain = run_writer(source, "eye_plain", V7, flag)
    gated = run_writer(source, "eye_gated", V7, *gate_args(members), flag)
    gated_dask = run_writer(
        source, "eye_gated_dask", V7, *gate_args(members), flag, backend="dask_worker_chunks"
    )
    _assert_gated_against_ungated(
        gated,
        plain,
        source=source,
        method=V7,
        distinct_eye_ellipses=False,
        resolve_kwargs={keyword: True},
    )
    attrs = dict(gated.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    assert attrs["stage_selector_eligible"] is False
    contract = attrs["eye_angle_algorithm_contract"]
    assert contract["ellipse_input"]["eye_geometry_pixels"] == expected_pixels
    assert contract["ellipse_input"]["eye_geometry_pixels"] == (
        dict(plain.attrs)["eye_angle_algorithm_contract"]["ellipse_input"]["eye_geometry_pixels"]
    )
    assert "mask_quality_gate" in contract
    assert eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(attrs) == contract
    ellipse_source = attrs["eye_angle_source_contracts"]["ellipse_source"]
    assert ellipse_source["pixel_provider"] == expected_pixels["pixel_provider"]
    assert ellipse_source["source_authority"]["pixel_provider"] == expected_pixels["pixel_provider"]
    admission = ellipse_source["admission"]
    assert admission[keyword] is True
    assert admission["pixels_verified_required"] is expected_pixels["pixels_verified_required"]
    assert admission["pixel_provider_standard_required"] is (
        expected_pixels["pixel_provider_standard_required"]
    )
    assert ellipse_source == dict(plain.attrs)["eye_angle_source_contracts"]["ellipse_source"]
    dask_attrs = dict(gated_dask.attrs)
    assert dask_attrs["eye_angle_source_contracts"]["ellipse_source"] == ellipse_source
    assert dask_attrs["eye_angle_algorithm_contract"] == contract
    # The persisted admission cannot be rewritten to claim the default.
    forged = {
        **attrs,
        "eye_angle_source_contracts": {
            **attrs["eye_angle_source_contracts"],
            "ellipse_source": {
                **ellipse_source,
                "admission": {
                    **admission,
                    keyword: False,
                    **(
                        {"pixel_provider_standard_required": True}
                        if admission_case == "custom_provider"
                        else {"pixels_verified_required": True}
                    ),
                },
            },
        },
    }
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(forged) != ()

    # Materializer with the opt-in: the plan seals it, apply passes it to the
    # gated writer, and the materialized run equals the direct gated run.
    plan = mod.build_eye_angle_materialization_plan(
        source, scratch_root=tmp_path / "scratch_plan", **{keyword: True}, **plan_args
    )
    payload = plan.to_receipt_payload()
    assert payload[keyword] is True
    other = (
        "allow_custom_eye_geometry_pixel_provider"
        if keyword == "allow_unverified_eye_geometry_pixels"
        else "allow_unverified_eye_geometry_pixels"
    )
    assert other not in payload
    assert payload["mask_quality_run"] == QUALITY_RUN
    assert plan.staged_input_integrity_receipt["schema_version"] == 5
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan
    # Plan reuse cannot drop the opt-in from a gated plan.
    with pytest.raises(ValueError):
        mod.EyeAngleMaterializationPlan.from_json(
            {k: v for k, v in payload.items() if k != keyword}
        )
    # The gated staged receipt (v5) seals the eye-geometry authority with its
    # provider record; staged resolution of the gated plan needs the opt-in.
    authority = plan.staged_input_integrity_receipt["eye_geometry_run_authority"]
    assert authority["pixel_provider"] == expected_pixels["pixel_provider"]
    assert authority == ellipse_source["source_authority"]
    mod.stage_eye_angle_sources(plan, copy_backend="python", check_capacity=False)
    staged = dict(
        subject_shape_run="shape_1",
        keypoint_run="kp_raw_1",
        staged_input_integrity_receipt=plan.staged_input_integrity_receipt,
        source_physical_profile=mod.SOURCE_PHYSICAL_PROFILE_RECEIPT_BOUND_STAGED_SUBSET,
        verify_staged_payload=False,
        method_version=V7,
        eye_geometry_run=tv7.GEOMETRY_RUN,
        mask_quality_run=QUALITY_RUN,
        mask_quality_store=members.store,
    )
    with pytest.raises(ValueError, match=refusal):
        mod._resolve_source_plan(plan.staged_zarr, **staged)
    mod._resolve_source_plan(plan.staged_zarr, **{keyword: True}, **staged)
    # The sealed authority the gate compares cannot be swapped in the gated
    # receipt for one naming another provider or another refined member, even
    # with the authority resealed (receipt digest) and the receipt resealed
    # too (the nested authority digest is unbound).
    other_provider = (
        STANDARD_PROVIDER if admission_case == "custom_provider" else CUSTOM_PROVIDER
    )
    other_refined = {
        **authority["refined_source"],
        "run_manifest_payload_digest": "2" * 64,
    }
    for forged_authority in (
        {**authority, "pixel_provider": dict(other_provider)},
        {**authority, "refined_source": other_refined},
    ):
        forged_receipt = copy.deepcopy(dict(plan.staged_input_integrity_receipt))
        forged_receipt["eye_geometry_run_authority"] = tv7._resign(forged_authority)
        for receipt, message in (
            (forged_receipt, "receipt is unsupported or stale"),
            (tv7._resign(forged_receipt), "authority is invalid, tampered or unbound"),
        ):
            with pytest.raises(ValueError, match=message):
                mod._resolve_source_plan(
                    plan.staged_zarr,
                    **{keyword: True},
                    **{**staged, "staged_input_integrity_receipt": receipt},
                )
    result = _materialize(source, tmp_path, V7, members, **{keyword: True})
    assert result["status"] == "complete"
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    materialized = root["analysis/eye_angle_runs/eye_gated_m"]
    m_attrs = dict(materialized.attrs)
    assert m_attrs["stage_selector_eligible"] is False
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(m_attrs) == ()
    assert m_attrs["eye_angle_algorithm_contract"]["ellipse_input"][
        "eye_geometry_pixels"
    ] == expected_pixels
    assert m_attrs["eye_angle_algorithm_contract"]["mask_quality_gate"] == (
        contract["mask_quality_gate"]
    )
    assert eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(m_attrs) == (
        m_attrs["eye_angle_algorithm_contract"]
    )
    assert m_attrs["eye_angle_source_contracts"]["ellipse_source"]["admission"] == admission
    assert m_attrs["eye_angle_source_contracts"]["mask_quality"] == (
        attrs["eye_angle_source_contracts"]["mask_quality"]
    )
    m_out, g_out = _decoded(materialized), _decoded(gated)
    for name, values in g_out.items():
        np.testing.assert_array_equal(m_out[name], values, err_msg=name)


_COPY_BACKENDS = [
    "python",
    pytest.param(
        "rsync",
        marks=pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync is not on PATH"),
    ),
]


@pytest.mark.parametrize("copy_backend", _COPY_BACKENDS)
@pytest.mark.parametrize("method", [V6, V7])
def test_gated_materializer_with_in_archive_quality_run(
    tmp_path, monkeypatch, method, copy_backend
) -> None:
    builder = build_gated_v6_source if method == V6 else build_gated_v7_source
    source, members = builder(tmp_path, monkeypatch)
    geometry = {"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}
    copy_quality_into(source, members.quality)
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch_plan",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=QUALITY_RUN,
        **geometry,
        **tmv6._MATERIALIZE_ARGS,
    )
    receipt = plan.staged_input_integrity_receipt
    assert receipt["schema_version"] == (4 if method == V6 else 5)
    assert plan.source_contracts["mask_quality"]["quality_run"]["quality_store"] == (
        "recording_archive"
    )
    assert "mask_quality_store" not in plan.to_receipt_payload()
    assert receipt["mask_quality_source"]["run_name"] == QUALITY_RUN
    assert "eye_mask_quality_usable" in receipt["logical_inputs"]
    payload = plan.to_receipt_payload()
    assert payload["mask_quality_run"] == QUALITY_RUN
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan
    with pytest.raises(ValueError, match="mask_quality_run"):
        mod.EyeAngleMaterializationPlan.from_json(
            {k: v for k, v in payload.items() if k != "mask_quality_run"}
        )
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=QUALITY_RUN,
        **geometry,
        copy_backend=copy_backend,
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    materialized = root["analysis/eye_angle_runs/eye_gated_m"]
    assert materialized.attrs["stage_selector_eligible"] is False
    assert root["analysis/eye_angle_runs"].attrs.get("latest") != "eye_gated_m"
    direct = run_writer(source, "eye_gated_d", method, "--mask-quality-run", QUALITY_RUN)
    m_out = tmv6._decoded_outputs(materialized)
    for name, values in tmv6._decoded_outputs(direct).items():
        np.testing.assert_array_equal(m_out[name], values, err_msg=name)
    assert (
        materialized.attrs["eye_angle_source_contracts"]["mask_quality"]
        == direct.attrs["eye_angle_source_contracts"]["mask_quality"]
    )
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(
        dict(materialized.attrs)
    ) == ()


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _default_policy_digest(profile_id: str, version: int = 1) -> str:
    from fisheye.shared.zarr.subject_mask_quality_recipes import (
        resolve_subject_mask_quality_recipe,
    )

    recipe = resolve_subject_mask_quality_recipe(profile_id, version)
    return recipe.profile(recipe.default_policy()).policy_digest


def test_allow_list_pins_each_recipe_to_its_registered_default_policy() -> None:
    assert eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES
    for profile_id, version, policy_digest in eye_writer.EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES:
        # Every entry is version 1 except body-containment version 2.
        assert version == 1 or (
            profile_id
            == "subject_v1_lr_eye_pair_connectivity_body_containment_observation_local"
            and version == 2
        )
        assert policy_digest == _default_policy_digest(profile_id, version)
    assert (
        _default_policy_digest("subject_v1_lr_raw_agreement_observation_local")
        == "55fac4469ee194b4e5a74ae93e6c795637f9306e81fac4887eb07465be4d6384"
    )


def test_admitted_recipe_with_other_thresholds_is_refused(tmp_path, monkeypatch) -> None:
    lenient = SubjectV1LrRawAgreementQualityPolicy(
        shaved_eye_unusable_kept_fraction=0.01,
        shaved_eye_recorded_kept_fraction=0.02,
    )
    source, members = build_gated_v6_source(tmp_path, monkeypatch, policy=lenient)
    expected = _default_policy_digest("subject_v1_lr_raw_agreement_observation_local")
    observed = members.quality.manifest["payload"]["logical_schema"]["profile"]["policy_digest"]
    assert observed != expected
    with pytest.raises(ValueError) as excinfo:
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    message = str(excinfo.value)
    assert f"was run with policy digest {observed}" in message
    assert f"admits only policy digest {expected}" in message


def test_default_recipe_and_unlisted_recipes_are_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch, default=True)
    with pytest.raises(ValueError, match="default recipe cannot tell a fused eye pair"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    # (A real non-raw-bound admitted run is covered end to end by
    # test_end_to_end_connectivity_quality_from_the_real_driver.)
    # An admitted list without the run's recipe refuses it.
    monkeypatch.setattr(
        eye_writer,
        "EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES",
        frozenset({("some_other_recipe", 1, "0" * 64)}),
    )
    with pytest.raises(ValueError, match="not in the admitted list"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)


def test_selector_and_empty_names_and_v5_are_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    for name in ("latest", "latest_complete", "authoritative_run", "", "  ", "a/b"):
        with pytest.raises(ValueError, match="selector|not one exact"):
            exact_subject_mask_quality_run_name(name)
        with pytest.raises(ValueError, match="selector|not one exact"):
            _resolve(source, V6, mask_quality_run=name, mask_quality_store=members.store)
    with pytest.raises(ValueError, match="applies only to"):
        _resolve(source, V5, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    with pytest.raises(ValueError, match="applies only to"):
        run_writer(source, "eye_v5_gated", V5, *gate_args(members))
    with pytest.raises(ValueError, match="applies only to"):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=tmp_path / "s",
            run_name="x",
            mask_quality_run=QUALITY_RUN,
            **tmv6._MATERIALIZE_ARGS,
        )
    with pytest.raises(ValueError, match="without --mask-quality-run"):
        _resolve(source, V6, mask_quality_store=members.store)


def test_quality_run_bound_to_another_refined_member_is_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    other = publish_refined(
        tmp_path / "other", run_id=REFINED_RUN, frames=FRAMES_MULTI, variant="pytest.other"
    )
    assert other.manifest["payload_digest"] != members.refined.manifest["payload_digest"]
    other_quality = publish_quality(tmp_path / "other", other, members.raw)
    # Recording unchanged: the other member's quality run binds a refined
    # manifest the recording does not hold.
    with pytest.raises(ValueError, match="source manifest digest mismatch"):
        _resolve(
            source, V6, mask_quality_run=QUALITY_RUN,
            mask_quality_store=str(other_quality.output_path),
        )


def test_refined_member_swapped_in_place_is_refused(tmp_path, monkeypatch) -> None:
    """The recording's refined run is replaced in place by another member after
    the subject shape was made; a quality run of the new member is refused
    because the subject shape sealed the original member's digest."""

    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    other = publish_refined(
        tmp_path / "other", run_id=REFINED_RUN, frames=FRAMES_MULTI, variant="pytest.other"
    )
    other_quality = publish_quality(tmp_path / "other", other, members.raw)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    root[f"refined_subject_masks_runs/{REFINED_RUN}"].attrs[
        SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE
    ] = copy.deepcopy(other.manifest)
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError) as excinfo:
        _resolve(
            source, V6, mask_quality_run=QUALITY_RUN,
            mask_quality_store=str(other_quality.output_path),
        )
    message = str(excinfo.value)
    assert "do not bind the same refined mask run" in message
    assert eye_writer.EYE_ANGLE_MASK_QUALITY_SEALED_BY_SUBJECT_SHAPE in message
    assert members.refined.manifest["payload_digest"] in message


def test_non_bundle_subject_shape_is_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch, bundle_sourced=False)
    with pytest.raises(ValueError, match="seals no refined member.*needs a bundle-sourced"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    with pytest.raises(ValueError, match="seals no refined member"):
        run_writer(source, "eye_gated", V6, *gate_args(members))
    # The ungated run is unaffected.
    run_writer(source, "eye_plain", V6)


def test_refined_path_mismatch_is_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    other = publish_refined(tmp_path / "renamed", run_id="refined_masks_2", frames=FRAMES_MULTI)
    renamed_quality = publish_quality(tmp_path / "renamed", other, members.raw)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    group = root.require_group("refined_subject_masks_runs/refined_masks_2")
    real = _refined_run(other)
    for name in _NARROW:
        group.create_array(name, data=np.asarray(real[name][...]))
    group.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = copy.deepcopy(other.manifest)
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match="do not bind the same refined mask run"):
        _resolve(
            source, V6, mask_quality_run=QUALITY_RUN,
            mask_quality_store=str(renamed_quality.output_path),
        )


def test_row_identity_mismatch_is_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    verdicts = resolve_subject_mask_quality_eye_verdicts(
        root, QUALITY_RUN, quality_store=members.store
    )
    verdicts.require_row_identity(
        instance_key=KEYS, source_acquisition_frame_index=FRAMES_MULTI
    )
    with pytest.raises(ValueError, match="instance_key differs"):
        verdicts.require_row_identity(
            instance_key=KEYS[::-1].copy(), source_acquisition_frame_index=FRAMES_MULTI
        )
    with pytest.raises(ValueError, match="source_acquisition_frame_index differs"):
        verdicts.require_row_identity(
            instance_key=KEYS, source_acquisition_frame_index=FRAMES_MULTI + 1
        )
    with pytest.raises(ValueError, match="rows"):
        verdicts.require_row_identity(
            instance_key=KEYS[:-1], source_acquisition_frame_index=FRAMES_MULTI[:-1]
        )
    # Through the writer: keypoint rows that are not the quality rows are refused
    # (here already by the canonical keypoint/subject-shape row alignment).
    context = _resolve(source, V6)
    writable = zarr.open_group(str(source), mode="a", use_consolidated=False)
    keys = writable[f"{context.kp_group_path}/instance_key"]
    keys[:] = np.asarray(keys[:])[::-1].copy()
    with pytest.raises(ValueError, match="instance_key"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)


def test_refined_narrow_array_digest_mismatch_is_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    group = root[f"refined_subject_masks_runs/{REFINED_RUN}"]
    offsets = np.asarray(group["source_crop_row_ids"][:])
    group["source_crop_row_ids"][:] = offsets[::-1].copy()
    with pytest.raises(ValueError, match="source_crop_row_ids digest"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)


def test_incomplete_and_tampered_quality_runs_are_refused(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    store = Path(members.store)
    run = zarr.open_group(str(store / "subject_mask_quality_runs" / QUALITY_RUN), mode="a")
    # Tampered verdicts after sealing: the decoded-content audit refuses.
    usable = np.asarray(run["proposed_component_usable"][:])
    tampered = usable.copy()
    tampered[0, :] = ~tampered[0, :]
    run["proposed_component_usable"][:] = tampered
    with pytest.raises(ValueError, match="content differs from decoded arrays"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    run["proposed_component_usable"][:] = usable
    _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    run.attrs["palette_run_completion_status"] = "running"
    with pytest.raises(ValueError, match="not complete"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    with pytest.raises(ValueError, match="absent"):
        _resolve(source, V6, mask_quality_run="quality_missing", mask_quality_store=members.store)


NO_FRAME_UNGATED = 2  # the fixture's supplied frame is invalid on rows 2 and 7


def _drop_swim_bladder_keypoint(monkeypatch, rows: tuple[int, ...]) -> None:
    """Writer-path seam: the snapshot the kernel reads has a NaN swim-bladder
    keypoint on ``rows`` (global row numbers), so the keypoint frame is
    invalid there; the eye midpoint (the v6 origin) stays finite."""

    import dataclasses

    original = eye_writer._load_eye_angle_chunk_input_snapshot

    def load(context, *, start_row, stop_row):
        snapshot = original(context, start_row=start_row, stop_row=stop_row)
        local = [row - start_row for row in rows if start_row <= row < stop_row]
        if not local:
            return snapshot
        keypoints = np.array(snapshot.keypoints_roi, copy=True)
        keypoints[local, int(context.keypoint_indices["swim_bladder"])] = np.nan
        keypoints.setflags(write=False)
        return dataclasses.replace(snapshot, keypoints_roi=keypoints)

    monkeypatch.setattr(eye_writer, "_load_eye_angle_chunk_input_snapshot", load)


def test_no_frame_rows_base_nan_and_filtered_variants_of_ungated_channels(
    tmp_path, monkeypatch
) -> None:
    """What the sealed text must state: on a row with no body frame every base
    angle is NaN; filtered variants of the gated eye's and two-eye channels
    are re-masked to NaN on gated rows; filtered variants of the other
    channels (head-centroid angles, the surviving eye) are filled from finite
    neighbours by the temporal operators, exactly as on an ungated run's
    no-frame row."""

    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    _drop_swim_bladder_keypoint(monkeypatch, (NO_FRAME_UNGATED, SHAVED))
    plain = run_writer(source, "eye_plain", V6)
    gated = run_writer(source, "eye_gated", V6, *gate_args(members))
    g, p = _decoded(gated), _decoded(plain)
    # Ungated run: row 2 (supplied invalid, keypoint frame invalid) has no
    # frame; SHAVED keeps its usable supplied frame.
    assert not p["support/body_frame/valid"][NO_FRAME_UNGATED]
    assert p["support/body_frame/valid"][SHAVED]
    # Gated run: SHAVED (left eye gated, supplied frame usable) takes the
    # invalid keypoint frame, so it has no frame either.
    assert not g["support/body_frame/valid"][SHAVED]
    assert np.isnan(g["support/body_frame/heading_deg"][SHAVED])
    assert g["roi_qa/reason_codes"][SHAVED] & FALLBACK_BIT
    for run, row in ((p, NO_FRAME_UNGATED), (g, NO_FRAME_UNGATED), (g, SHAVED)):
        for name in (*CENTROID_CHANNELS, *LEFT_CHANNELS, *RIGHT_CHANNELS, *TWO_EYE_CHANNELS):
            assert np.isnan(run[f"roi_angles/{name}"][row]), (row, name)
        # Ungated channels: filtered variants filled from finite neighbours.
        kept = (*CENTROID_CHANNELS, *(RIGHT_CHANNELS if run is g and row == SHAVED else ()))
        if row == NO_FRAME_UNGATED:
            kept = (*CENTROID_CHANNELS, *LEFT_CHANNELS, *RIGHT_CHANNELS, *TWO_EYE_CHANNELS)
        for name in kept:
            key = f"roi_angles/{name}_smoothed"
            if key in run:
                assert np.isfinite(run[key][row]), (row, key)
    # Gated eye and two-eye channels: re-masked NaN in every filtered variant.
    for name in (*LEFT_CHANNELS, *TWO_EYE_CHANNELS):
        for variant in ("_smoothed", "_median"):
            key = f"roi_angles/{name}{variant}"
            if key in g:
                assert np.isnan(g[key][SHAVED]), key
    # The surviving right eye's median keeps its own NaN-aware rule (a NaN
    # input sample stays NaN), unlike its boxcar.
    assert np.isnan(g["roi_angles/right_deg_median"][SHAVED])
    assert np.isfinite(g["roi_angles/right_deg_smoothed"][SHAVED])
    assert np.isfinite(g["roi_angles/left_centroid_deg_smoothed"][SHAVED])
    # Delta of the base sample is NaN, its boxcar delta is finite; speed uses
    # the eye validity, so it is NaN; the median keeps the NaN sample NaN.
    for run, row in ((p, NO_FRAME_UNGATED), (g, SHAVED)):
        assert np.isnan(run["roi_angles/left_centroid_delta_deg"][row])
        assert np.isfinite(run["roi_angles/left_centroid_delta_deg_smoothed"][row])
        assert np.isnan(run["roi_angles/right_speed_deg_s"][row])
        assert np.isnan(run["roi_angles/right_deg_median"][row])
        if "roi_angles/left_centroid_deg_median" in run:
            assert np.isnan(run["roi_angles/left_centroid_deg_median"][row])


def test_gate_grammar_must_match_its_reason_map(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    plain = dict(run_writer(source, "eye_plain", V6).attrs)
    gated = dict(run_writer(source, "eye_gated", V6, *gate_args(members)).attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(plain) == ()
    # Gated map without the gate contract.
    errors = eye_writer.validate_eye_angle_persisted_contract_manifests(
        dict(plain, reason_code_map=gated["reason_code_map"])
    )
    assert any("v6 reason-code map" in error for error in errors)
    # Gate contract with the plain map.
    errors = eye_writer.validate_eye_angle_persisted_contract_manifests(
        dict(gated, reason_code_map=plain["reason_code_map"])
    )
    assert any("mask-quality-gated" in error for error in errors)
    # Gate block without its source block (and the reverse).
    no_source = copy.deepcopy(gated)
    del no_source["eye_angle_source_contracts"]["mask_quality"]
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(no_source)
    no_gate = copy.deepcopy(gated)
    del no_gate["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(no_gate)
    # A gate on a v5-labelled run is refused.
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(
        dict(gated, method_version=V5)
    )
    # Tampered gate counts are refused (rebuilt from the sealed record).
    tampered = copy.deepcopy(gated)
    tampered["eye_angle_algorithm_contract"]["mask_quality_gate"]["gated_row_counts"][
        "eye_left"
    ] = 0
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(tampered)
    # Body-frame row counts: present, exact, and covering the sealed
    # either_eye count exactly once.
    gate = gated["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert gate["body_frame_row_counts"] == {
        "switched_from_supplied_frame": 2,
        "supplied_frame_already_unusable": 1,
    }
    for edit in (
        lambda counts: counts.update(switched_from_supplied_frame=3),
        lambda counts: counts.update(supplied_frame_already_unusable=-1),
        lambda counts: counts.pop("switched_from_supplied_frame"),
        lambda counts: counts.update(extra=0),
        lambda counts: counts.update(switched_from_supplied_frame=True),
    ):
        drifted = copy.deepcopy(gated)
        edit(drifted["eye_angle_algorithm_contract"]["mask_quality_gate"]["body_frame_row_counts"])
        errors = eye_writer.validate_eye_angle_persisted_contract_manifests(drifted)
        assert any("body_frame_row_counts" in error for error in errors), errors
    missing = copy.deepcopy(gated)
    del missing["eye_angle_algorithm_contract"]["mask_quality_gate"]["body_frame_row_counts"]
    assert any(
        "body_frame_row_counts" in error
        for error in eye_writer.validate_eye_angle_persisted_contract_manifests(missing)
    )
    # The corrected body-frame text is rebuilt, not free text.
    edited = copy.deepcopy(gated)
    edited["eye_angle_algorithm_contract"]["mask_quality_gate"]["ungated_channels"][
        "body_frame_statement"
    ] = "the body frame and heading_deg are not gated by this rule"
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(edited)
    # Only the gated contract changes: the ungated body-frame block is the
    # gated one except for the two fallback sentences that name the gate.
    gated_frame = copy.deepcopy(gated["eye_angle_algorithm_contract"]["body_frame"])
    plain_frame = plain["eye_angle_algorithm_contract"]["body_frame"]
    assert "eye-mask quality gate" in gated_frame["fallback"]["applies_when"]
    assert plain_frame["fallback"]["applies_when"] == "supplied axes are not usable for the row"
    for key in ("applies_when", "reason_bit_set_when"):
        gated_frame["fallback"][key] = plain_frame["fallback"][key]
    assert gated_frame == plain_frame
    assert "body_frame_row_counts" not in json.dumps(plain)


def test_verdict_record_round_trip_and_tamper(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    record = build_subject_mask_quality_eye_verdict_record(
        root, QUALITY_RUN, quality_store=members.store
    )
    assert validate_subject_mask_quality_eye_verdict_record(record) == record
    reopened = resolve_subject_mask_quality_eye_verdicts(
        root, QUALITY_RUN, sealed_record=record, validate_live=False,
        quality_store=members.store,
    )
    usable = reopened.eye_usable(0, ROWS)
    assert usable.shape == (ROWS, 2)
    assert not usable[CUT].any() and list(usable[SHAVED]) == [False, True]
    assert list(usable[SHAVED_RIGHT]) == [True, False]
    assert usable.sum() == 2 * ROWS - 4
    tampered = dict(record, row_count=ROWS + 1)
    with pytest.raises(ValueError, match="tampered|stale"):
        validate_subject_mask_quality_eye_verdict_record(tampered)


# ---------------------------------------------------------------------------
# Downstream readers
# ---------------------------------------------------------------------------


def _activate(source: Path, run_name: str) -> None:
    """Test-only: mark a gated run selector eligible to exercise eligible readers."""

    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    parent.attrs.update({"latest": run_name, "latest_complete": run_name})
    parent[run_name].attrs["stage_selector_eligible"] = True
    zarr.consolidate_metadata(str(source))


@pytest.mark.parametrize("method", [V6, V7])
def test_readers_accept_a_gated_run(tmp_path, monkeypatch, method) -> None:
    builder = build_gated_v6_source if method == V6 else build_gated_v7_source
    source, members = builder(tmp_path, monkeypatch)
    gated = run_writer(source, "eye_gated", method, *gate_args(members))
    zarr.consolidate_metadata(str(source))
    reasons = np.asarray(tmv6._decoded_outputs(gated)["roi_qa/reason_codes"]).astype(np.uint16)
    # Payload validation used by every eye_angle_io reader.
    _require_eye_angle_payload_contract(gated, legacy_compatibility=False)

    # Eye-trace export (selector-ineligible canary binding): reason bits pass through.
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    binding = bind_eye_trace_source(
        root,
        zarr_path=source,
        eye_angle_run="eye_gated",
        authority_profile_id=EYE_ANGLE_AUTHORITY_PROFILE_SELECTOR_INELIGIBLE_CANARY_V1,
    )
    assert binding["source_method_version"] == method

    # Runtime verification of the persisted run (canary profile).
    from fisheye.analysis_workflows.execution_profiles import (
        SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    from fisheye.analysis_workflows.runtime_verification import (
        verify_persisted_stage_output,
    )

    verified = verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run="eye_gated",
        dependency_runs={"subject_shape": "shape_1"},
        execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    assert verified.available is True, verified.reason

    # Eligible readers refuse the candidate as such, then read it once activated.
    with pytest.raises(EyeAngleIOError):
        load_eye_angle_run_tables(root, run_name="eye_gated")
    _activate(source, "eye_gated")
    root = zarr.open_group(str(source), mode="r", use_consolidated=True)
    tables = load_eye_angle_run_tables(root, run_name="eye_gated")
    roi_reasons = np.asarray(tables.qa_roi["reason_codes"]).astype(np.uint16)
    np.testing.assert_array_equal(roi_reasons, reasons)
    from fisheye.analysis.eye_angle_io import load_eye_gaze_frame_series

    series, _meta = load_eye_gaze_frame_series(
        root,
        eye_angle_run="eye_gated",
        eye_angle_family="gaze",
        frames=np.arange(int(tables.attrs["num_frames"]), dtype=np.int64),
        allowed_families=("gaze",),
    )
    # Gated frames are NaN in the gaze series bout summaries read.
    assert np.isnan(series["left_gaze_deg"][[CUT, SHAVED]]).all()
    assert np.isnan(series["vergence_gaze_deg"][[CUT, SHAVED]]).all()
    assert np.isfinite(series["right_gaze_deg"][SHAVED])
    assert {int(k): v for k, v in tables.attrs["reason_code_map"].items()} == (
        eye_writer.REASON_CODE_MAP_V6_MASK_QUALITY_GATED
    )


# ---------------------------------------------------------------------------
# Materializer with the quality run in a separate store
# ---------------------------------------------------------------------------


def _file_digests(root: Path) -> dict[str, str]:
    import hashlib

    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _materialize(
    source: Path,
    tmp_path: Path,
    method: str,
    members: Members,
    copy_backend: str = "python",
    **extra,
):
    return tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch_m",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=QUALITY_RUN,
        mask_quality_store=members.store,
        copy_backend=copy_backend,
        apply=True,
        check_capacity=False,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
        **extra,
    )


@pytest.mark.parametrize("copy_backend", _COPY_BACKENDS)
@pytest.mark.parametrize("method", [V6, V7])
def test_gated_materializer_with_separate_quality_store(
    tmp_path, monkeypatch, method, copy_backend
) -> None:
    builder = build_gated_v6_source if method == V6 else build_gated_v7_source
    source, members = builder(tmp_path, monkeypatch)
    zarr.consolidate_metadata(str(source))
    store = Path(members.store)
    store_before = _file_digests(store)
    recording_before = _file_digests(source)

    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch_plan",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=QUALITY_RUN,
        mask_quality_store=members.store,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
    )
    receipt = plan.staged_input_integrity_receipt
    assert receipt["schema_version"] == (4 if method == V6 else 5)
    payload = plan.to_receipt_payload()
    store_record = payload["mask_quality_store"]
    assert store_record["store"] == str(store.resolve())
    assert all(
        item["relative_path"].startswith(f"subject_mask_quality_runs/")
        for item in store_record["physical_files"]
    )
    assert not any(
        path.startswith("subject_mask_quality_runs/") for path in plan.selected_arrays
    )
    sealed = plan.source_contracts["mask_quality"]["quality_run"]
    assert sealed["quality_store"] == str(store.resolve())
    assert mod.EyeAngleMaterializationPlan.from_json(payload) == plan
    for broken in (
        {k: v for k, v in payload.items() if k != "mask_quality_store"},
        {**payload, "mask_quality_store": {**store_record, "store": "/elsewhere/q.zarr"}},
    ):
        with pytest.raises(ValueError):
            mod.EyeAngleMaterializationPlan.from_json(broken)

    result = _materialize(source, tmp_path, method, members, copy_backend=copy_backend)
    assert result["status"] == "complete"
    assert result["staging"]["copy_backend"] == copy_backend
    assert result["staging"]["inventory"]["valid"] is True
    assert result["staging"]["inventory"]["mtime_mismatches"] == []
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    materialized = parent["eye_gated_m"]
    # Never selector eligible: pointers untouched.
    assert materialized.attrs["stage_selector_eligible"] is False
    assert parent.attrs.get("latest") is None and parent.attrs.get("latest_complete") is None
    gate = materialized.attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert "never selector eligible" in gate["selector_eligibility"]
    assert (
        materialized.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"][
            "quality_store"
        ]
        == str(store.resolve())
    )
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(
        dict(materialized.attrs)
    ) == ()

    # The quality store was opened read-only: byte-identical.
    assert _file_digests(store) == store_before
    # The recording: every pre-existing file is byte-identical except the
    # consolidated root and eye-angle family metadata the publication rewrites;
    # new files are only the new run.
    recording_after = _file_digests(source)
    rewritten = {"zarr.json", "analysis/zarr.json", "analysis/eye_angle_runs/zarr.json"}
    for path, digest in recording_before.items():
        if path not in rewritten:
            assert recording_after.get(path) == digest, path
    for path in set(recording_after) - set(recording_before):
        assert path.startswith("analysis/eye_angle_runs/") and (
            path.startswith("analysis/eye_angle_runs/eye_gated_m/")
            or path in rewritten
        ), path

    # Same values as the direct writer reading the separate store.
    direct = run_writer(source, "eye_gated_d", method, *gate_args(members))
    assert direct.attrs["stage_selector_eligible"] is False
    m_out = _decoded(materialized)
    for name, values in _decoded(direct).items():
        np.testing.assert_array_equal(m_out[name], values, err_msg=name)
    assert (
        materialized.attrs["eye_angle_source_contracts"]["mask_quality"]
        == direct.attrs["eye_angle_source_contracts"]["mask_quality"]
    )


def test_plan_reuse_refuses_another_store_or_run(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    zarr.consolidate_metadata(str(source))
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_gated_m",
        eye_angle_method_version=V6,
        mask_quality_run=QUALITY_RUN,
        mask_quality_store=members.store,
        **tmv6._MATERIALIZE_ARGS,
    )
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    other_store = tmp_path / "other_store.zarr"
    shutil.copytree(members.store, other_store)
    for request, message in (
        ({"mask_quality_run": QUALITY_RUN, "mask_quality_store": str(other_store)}, "mask_quality_store differs"),
        ({"mask_quality_run": QUALITY_RUN}, "mask_quality_store differs"),
        ({"mask_quality_run": "quality_other", "mask_quality_store": members.store}, "mask_quality_run differs"),
        ({}, "mask_quality_(run|store) differs"),
    ):
        with pytest.raises(ValueError, match=message):
            mod.materialize_eye_angles(
                source,
                scratch_root=tmp_path / "scratch",
                run_name="eye_gated_m",
                apply=True,
                admission_receipt=receipt,
                copy_backend="python",
                check_capacity=False,
                eye_angle_method_version=V6,
                **tmv6._MATERIALIZE_ARGS,
                **request,
            )


def test_quality_store_without_a_quality_run_is_refused_plainly(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    message = "--mask-quality-store was given without --mask-quality-run"
    # Direct writer CLI.
    with pytest.raises(ValueError, match=message):
        run_writer(source, "eye_store_only", V6, "--mask-quality-store", members.store)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert "analysis/eye_angle_runs/eye_store_only" not in root
    # Materializer plan (the materializer CLI's path) and its CLI entry point.
    with pytest.raises(ValueError, match=message):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=tmp_path / "scratch",
            run_name="eye_store_only",
            eye_angle_method_version=V6,
            mask_quality_store=members.store,
            **tmv6._MATERIALIZE_ARGS,
        )
    with pytest.raises(ValueError, match=message):
        mod.main(
            [
                str(source),
                "--scratch-root",
                str(tmp_path / "scratch_cli"),
                "--run-name",
                "eye_store_only",
                "--subject-shape-run",
                "shape_1",
                "--keypoint-run",
                "kp_raw_1",
                "--eye-angle-method-version",
                V6,
                "--mask-quality-store",
                members.store,
            ]
        )


def test_store_missing_run_missing_and_store_inside_recording(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    zarr.consolidate_metadata(str(source))
    inside = source / "nested_quality.zarr"
    cases = (
        ({"mask_quality_run": QUALITY_RUN, "mask_quality_store": str(tmp_path / "nope.zarr")}, "is absent"),
        ({"mask_quality_run": "quality_missing", "mask_quality_store": members.store}, "is absent"),
        ({"mask_quality_run": QUALITY_RUN, "mask_quality_store": str(source)}, "overlaps"),
        ({"mask_quality_run": QUALITY_RUN, "mask_quality_store": str(inside)}, "overlaps"),
    )
    shutil.copytree(members.store, inside)
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            mod.build_eye_angle_materialization_plan(
                source,
                scratch_root=tmp_path / "scratch",
                run_name="eye_x",
                eye_angle_method_version=V6,
                **tmv6._MATERIALIZE_ARGS,
                **kwargs,
            )
        argv = ["--mask-quality-run", kwargs["mask_quality_run"], "--mask-quality-store", kwargs["mask_quality_store"]]
        with pytest.raises(ValueError, match=message):
            run_writer(source, "eye_x", V6, *argv)
    shutil.rmtree(inside)
    with pytest.raises(ValueError, match="without --mask-quality-run"):
        mod.build_eye_angle_materialization_plan(
            source,
            scratch_root=tmp_path / "scratch",
            run_name="eye_x",
            eye_angle_method_version=V6,
            mask_quality_store=members.store,
            **tmv6._MATERIALIZE_ARGS,
        )


def test_direct_gated_run_never_moves_selectors(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    plain = run_writer(source, "eye_plain", V6)
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    # The ungated v6 direct run is selector eligible and selected.
    assert plain.attrs["stage_selector_eligible"] is True
    assert parent.attrs.get("latest") == "eye_plain"
    gated = run_writer(source, "eye_gated", V6, *gate_args(members))
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    parent = root["analysis/eye_angle_runs"]
    assert gated.attrs["stage_selector_eligible"] is False
    assert parent.attrs.get("latest") == "eye_plain"
    assert parent.attrs.get("latest_complete") == "eye_plain"
    help_text = eye_writer.build_parser().format_help()
    assert "never selector eligible" in " ".join(help_text.split())


def test_bundle_sourced_subject_shape_with_another_refined_binding_is_refused(
    tmp_path, monkeypatch
) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    shape = root["analysis/subject_shape_runs/shape_1"]
    record = {
        "authorities": {
            "refined_run_path": f"/refined_subject_masks_runs/{REFINED_RUN}",
            "refined_manifest_payload_digest": "0" * 64,
        }
    }
    shape.attrs[eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_ATTR] = record
    shape.attrs[eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_DIGEST_ATTR] = (
        eye_writer._canonical_json_sha256(record)
    )
    zarr.consolidate_metadata(str(source))
    with pytest.raises(ValueError, match="subject_shape_source_binding.authorities: refined run"):
        _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    # A matching bundle binding is admitted and recorded as compared.
    record["authorities"]["refined_manifest_payload_digest"] = members.refined.manifest[
        "payload_digest"
    ]
    shape.attrs[eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_ATTR] = record
    shape.attrs[eye_writer.SUBJECT_SHAPE_SOURCE_BINDING_DIGEST_ATTR] = (
        eye_writer._canonical_json_sha256(record)
    )
    zarr.consolidate_metadata(str(source))
    context = _resolve(source, V6, mask_quality_run=QUALITY_RUN, mask_quality_store=members.store)
    assert [
        item["sealed_by"]
        for item in context.mask_quality_contract["refined_binding"]["compared_with"]
    ] == ["subject_shape.subject_shape_source_binding.authorities"]


def test_dask_workers_refuse_verdicts_that_differ_from_the_driver(tmp_path, monkeypatch) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    original = eye_writer._driver_mask_quality_chunk_digests

    def wrong(context, chunks):
        digests = original(context, chunks)
        return ["0" * 64, *digests[1:]]

    monkeypatch.setattr(eye_writer, "_driver_mask_quality_chunk_digests", wrong)
    with pytest.raises(ValueError, match="differ from the verdicts the driver admitted"):
        run_writer(source, "eye_gated", V6, *gate_args(members), backend="dask_worker_chunks")
    # Workers do not re-run the publication audit.
    calls: list[str] = []
    monkeypatch.setattr(eye_writer, "_driver_mask_quality_chunk_digests", original)
    from fisheye.shared.zarr import subject_mask_quality_verdicts as verdicts_mod

    real_build = verdicts_mod.build_subject_mask_quality_eye_verdict_record

    def counting(*args, **kwargs):
        calls.append("build")
        return real_build(*args, **kwargs)

    monkeypatch.setattr(verdicts_mod, "build_subject_mask_quality_eye_verdict_record", counting)
    run_writer(source, "eye_gated2", V6, *gate_args(members), backend="dask_worker_chunks")
    # Driver admission + the driver's final re-verification only.
    assert len(calls) == 2


def _reseal(record: dict) -> dict:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    record["record_sha256"] = canonical_json_sha256(body)
    return record


def _rebuilt(attrs: dict) -> dict:
    """Re-seal the algorithm contract from the (tampered) source contracts, so
    only the strict grammar and the run's facts can refuse it."""

    try:
        attrs["eye_angle_algorithm_contract"] = (
            eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(attrs)
        )
    except ValueError:
        pass
    return attrs


@pytest.mark.parametrize("method", [V6, V7])
def test_persisted_gate_grammar_is_checked_against_code_and_run_facts(
    tmp_path, monkeypatch, method
) -> None:
    import json

    builder = build_gated_v6_source if method == V6 else build_gated_v7_source
    source, members = builder(tmp_path, monkeypatch)
    plain = json.loads(json.dumps(dict(run_writer(source, "eye_plain", method).attrs)))
    gated = json.loads(
        json.dumps(dict(run_writer(source, "eye_gated", method, *gate_args(members)).attrs))
    )
    validate = eye_writer.validate_eye_angle_persisted_contract_manifests
    assert validate(gated) == () and validate(plain) == ()

    def case(mutate) -> dict:
        attrs = copy.deepcopy(gated)
        mutate(attrs, attrs["eye_angle_source_contracts"]["mask_quality"])
        return _rebuilt(attrs)

    def record_edit(edit):
        def mutate(attrs, block):
            edit(block["quality_run"])
            _reseal(block["quality_run"])
        return mutate

    def default_recipe(attrs, block):
        block["quality_run"]["profile_id"] = "subject_v1_lr_observation_local"
        block["quality_run"]["policy_digest"] = _default_policy_digest(
            "subject_v1_lr_observation_local"
        )
        _reseal(block["quality_run"])
        block["admitted_recipe"] = [
            "subject_v1_lr_observation_local",
            1,
            block["quality_run"]["policy_digest"],
        ]

    def lenient_policy(attrs, block):
        block["quality_run"]["policy_digest"] = "1" * 64
        _reseal(block["quality_run"])
        block["admitted_recipe"][2] = "1" * 64

    def refined_elsewhere(attrs, block):
        block["quality_run"]["refined_source"]["run_name"] = "other"
        block["quality_run"]["refined_source"]["run_path"] = "refined_subject_masks_runs/other"
        _reseal(block["quality_run"])
        block["refined_binding"]["refined_run_path"] = "refined_subject_masks_runs/other"
        for item in block["refined_binding"]["compared_with"]:
            item["refined_run_path"] = "refined_subject_masks_runs/other"

    def row_count_999(attrs, block):
        record = block["quality_run"]
        record["row_count"] = 999
        for entry in record["arrays"].values():
            entry["shape"][0] = 999
        _reseal(record)
        block["row_identity_check"]["row_count"] = 999

    def ellipse_digest(attrs, block):
        authority = attrs["eye_angle_source_contracts"]["ellipse_source"]["source_authority"]
        authority["refined_source"]["run_manifest_payload_digest"] = "2" * 64

    cases = {
        "default_recipe_self_admitted": default_recipe,
        "admitted_recipe_with_other_policy": lenient_policy,
        "binding_extra_field": lambda a, b: b["refined_binding"].update(extra="x"),
        "compared_with_empty": lambda a, b: b["refined_binding"].update(compared_with=[]),
        "compared_with_live_label": lambda a, b: b["refined_binding"]["compared_with"][0].update(
            sealed_by="subject_shape.refined_eye_assignment_evidence"
        ),
        "compared_with_other_digest": lambda a, b: b["refined_binding"]["compared_with"][0].update(
            refined_manifest_payload_digest="3" * 64
        ),
        "subject_shape_path": lambda a, b: b["refined_binding"].update(
            subject_shape_run_path="analysis/subject_shape_runs/other"
        ),
        "row_identity_fields": lambda a, b: b.update(
            row_identity_check={"row_count": b["row_identity_check"]["row_count"]}
        ),
        "row_identity_arrays": lambda a, b: b["row_identity_check"].update(
            compared_with_arrays=["x", "y"]
        ),
        "refined_path_not_run_source": refined_elsewhere,
        "row_count_999": row_count_999,
        "counts_negative": record_edit(
            lambda r: r["eye_unusable_row_counts"].update(eye_left=-5)
        ),
        "counts_over_rows": record_edit(
            lambda r: r["eye_unusable_row_counts"].update(eye_right=10**6)
        ),
        "counts_inconsistent": record_edit(
            lambda r: r["eye_unusable_row_counts"].update(either_eye=1)
        ),
        "counts_fields": record_edit(
            lambda r: r.update(eye_unusable_row_counts={"eye_left": 0, "eye_right": 0})
        ),
        "raw_source_absent_on_v4": record_edit(lambda r: r.update(raw_source=None)),
        "raw_source_on_v2": record_edit(lambda r: r.update(manifest_schema_version=2)),
        "store_not_a_path": record_edit(lambda r: r.update(quality_store="not a path")),
        "store_relative": record_edit(lambda r: r.update(quality_store="relative/q.zarr")),
        "verified_arrays_unknown": record_edit(
            lambda r: r.update(refined_source_arrays_verified=[1, 2])
        ),
        "verified_arrays_repeated": record_edit(
            lambda r: r.update(refined_source_arrays_verified=["instance_key", "instance_key"])
        ),
        "refined_source_extra": record_edit(lambda r: r["refined_source"].update(extra=1)),
    }
    if method == V7:
        cases["eye_geometry_sealed_digest"] = ellipse_digest
    for name, mutate in cases.items():
        assert validate(case(mutate)), name
    # The gate block's counts cannot drift from the sealed record.
    drifted = copy.deepcopy(gated)
    drifted["eye_angle_algorithm_contract"]["mask_quality_gate"]["gated_row_counts"]["eye_left"] = 0
    assert validate(drifted)
    # The flat attribute names the sealed run exactly on gated runs only.
    assert validate({k: v for k, v in gated.items() if k != "source_mask_quality_run"})
    assert validate(dict(gated, source_mask_quality_run="some_other"))
    assert validate(dict(plain, source_mask_quality_run="x"))

    # Readers refuse a tampered persisted run too.
    from fisheye.analysis_workflows.execution_profiles import (
        SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    from fisheye.analysis_workflows.runtime_verification import (
        verify_persisted_stage_output,
    )

    tampered = case(default_recipe)
    writable = zarr.open_group(str(source), mode="a", use_consolidated=False)
    writable["analysis/eye_angle_runs/eye_gated"].attrs.update(tampered)
    zarr.consolidate_metadata(str(source))
    run = zarr.open_group(str(source), mode="r", use_consolidated=False)[
        "analysis/eye_angle_runs/eye_gated"
    ]
    with pytest.raises(EyeAngleIOError):
        _require_eye_angle_payload_contract(run, legacy_compatibility=False)
    verified = verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run="eye_gated",
        dependency_runs={"subject_shape": "shape_1"},
        execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    assert verified.available is False


def test_serial_driver_refuses_verdicts_that_differ_from_its_admission(
    tmp_path, monkeypatch
) -> None:
    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    original = eye_writer._driver_mask_quality_chunk_digests

    def wrong(context, chunks):
        digests = original(context, chunks)
        return [*digests[:2], "0" * 64, *digests[3:]]

    monkeypatch.setattr(eye_writer, "_driver_mask_quality_chunk_digests", wrong)
    with pytest.raises(ValueError, match="differ from the verdicts the driver admitted"):
        run_writer(source, "eye_gated", V6, *gate_args(members))


# ---------------------------------------------------------------------------
# End to end: an existing recording, the real quality driver, the real gate.
# Nothing on the admission path is patched (allow-list, recipe registry and
# validators are the shipped ones).
# ---------------------------------------------------------------------------

CONNECTIVITY_ID = "subject_v1_lr_eye_pair_connectivity_observation_local"
CONNECTIVITY_POLICY_DIGEST = (
    "00f38496bb11f31ec84eb2df45781c260ef0a698459332abf12f279c5bffc345"
)
CONNECTIVITY_FLAG = 8192
E2E_FUSED = 7  # one blob cut by a line into eye_left and eye_right (mid-chunk)
E2E_EMPTY_LEFT = 3  # eye_left stored empty (chunk start)
E2E_QUALITY_RUN = "quality_conn_e2e_001"
E2E_PRODUCING_COMMIT = "c0ffee" + "0" * 34
E2E_PRODUCER_IDENTITY = {
    "git_sha": E2E_PRODUCING_COMMIT,
    "git_short_sha": E2E_PRODUCING_COMMIT[:7],
    "git_dirty": False,
    "code_identity_source": "git",
}


def _e2e_masks() -> np.ndarray:
    masks = np.zeros((ROWS, 4, H, W), dtype=np.uint8)
    for row in range(ROWS):
        left, right = rb._plane(rb.BLOB_A), rb._plane(rb.BLOB_B)
        if row == E2E_FUSED:
            left, right = rb._plane(rb.A_LEFT_HALF), rb._plane(rb.A_RIGHT_HALF)
        elif row == E2E_EMPTY_LEFT:
            left = np.zeros((H, W), dtype=np.uint8)
        masks[row, rb.BODY, 1:23, 1:23] = 1
        masks[row, rb.LEFT] = left
        masks[row, rb.RIGHT] = right
        masks[row, rb.BLADDER, 18:20, 10:12] = 1
    return masks


def build_e2e_source(
    tmp_path: Path,
    monkeypatch,
    method: str,
    *,
    import_quality: bool = False,
    alternate_recipe: str | None = None,
):
    """An existing recording (its refined member is a real published core run,
    in no bundle) plus a quality run made by the real driver CLI in a separate
    store below a shadow root.

    ``import_quality`` also imports that run into the recording with the real
    ``import --apply``, right after the driver: the v7 eye-geometry fixture
    writer below adds fixture attributes to the refined member, after which it
    no longer passes the core-publication validation the import requires (the
    gate binds only its manifest and row-identity arrays).

    ``alternate_recipe`` also has the driver compute a second, different run
    under the same name with that recipe, in ``tmp_path / "shadow_alt"`` (a
    replacement for tests that swap the run under its name).
    """

    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver

    source = tmp_path / "source.zarr"
    _build_v6_base(monkeypatch, source, FRAMES)
    refined = publish_refined(tmp_path / "upstream", masks=_e2e_masks())
    member = source / "refined_subject_masks_runs" / REFINED_RUN
    shutil.rmtree(member)
    shutil.copytree(
        refined.output_path / "refined_subject_masks_runs" / REFINED_RUN, member
    )
    zarr.consolidate_metadata(str(source))
    # The v6 refined eye-assignment evidence normally comes from the
    # production source-validation sidecar, which a bare core member lacks.
    # This seam sits on that evidence, not on the quality gate's admission.
    tv7.install_published_evidence_seam(monkeypatch)
    scratch = tmp_path / "scratch_quality"
    scratch.mkdir()
    # The driver refuses a dirty producing tree and records the producing
    # commit; pin a clean identity for the driver call only (as the driver's
    # own tests do), so this test does not depend on the state of the
    # checkout that runs it.  The eye-angle writers below are not patched.
    from fisheye.shared import run_provenance

    def clean_identity(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return dict(E2E_PRODUCER_IDENTITY)

    with monkeypatch.context() as pinned:
        pinned.setattr(driver, "git_identity", clean_identity)
        pinned.setattr(run_provenance, "git_identity", clean_identity)
        status = driver.main(
            [
                "apply",
                "--analysis-zarr",
                str(source),
                "--refined-run",
                REFINED_RUN,
                "--quality-recipe",
                CONNECTIVITY_ID,
                "--output-run",
                E2E_QUALITY_RUN,
                "--output-root",
                str(tmp_path / "shadow"),
                "--scratch-root",
                str(scratch),
                "--json",
            ]
        )
        if alternate_recipe is not None:
            alternate_scratch = tmp_path / "scratch_quality_alt"
            alternate_scratch.mkdir()
            assert driver.main(
                [
                    "apply",
                    "--analysis-zarr",
                    str(source),
                    "--refined-run",
                    REFINED_RUN,
                    "--quality-recipe",
                    alternate_recipe,
                    "--output-run",
                    E2E_QUALITY_RUN,
                    "--output-root",
                    str(tmp_path / "shadow_alt"),
                    "--scratch-root",
                    str(alternate_scratch),
                    "--json",
                ]
            ) == 0
    assert status == 0
    store = tmp_path / "shadow" / f"{E2E_QUALITY_RUN}.zarr"
    if import_quality:
        import_e2e_quality_run(tmp_path, source)
    if method == V7:
        original = tv7._publish_refined_run
        real = zarr.open_group(str(member), mode="r", use_consolidated=False)
        real_arrays = {name: np.asarray(real[name][...]) for name in _NARROW}
        real_manifest = copy.deepcopy(dict(real.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE]))

        def publish_then_restore(root, refined_run, **kwargs):
            original(root, refined_run, **kwargs)
            group = root[f"refined_subject_masks_runs/{refined_run}"]
            for name, values in real_arrays.items():
                if name in group:
                    del group[name]
                group.create_array(name, data=values)
            group.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = real_manifest

        monkeypatch.setattr(tv7, "_publish_refined_run", publish_then_restore)
        root = zarr.open_group(str(source), mode="a", use_consolidated=False)
        tv7.write_eye_geometry_run(root, rows=ROWS)
    seal_bundle_binding(source, refined.manifest)
    return source, store


@pytest.mark.parametrize("method", [V6, V7])
def test_end_to_end_connectivity_quality_from_the_real_driver(
    tmp_path, monkeypatch, method
) -> None:
    source, store = build_e2e_source(tmp_path, monkeypatch, method)
    quality = zarr.open_group(
        str(store / "subject_mask_quality_runs" / E2E_QUALITY_RUN),
        mode="r",
        use_consolidated=False,
    )
    flags = np.asarray(quality["observation_quality_flags"][:]).astype(np.uint16)
    usable = np.asarray(quality["proposed_component_usable"][:], dtype=bool)
    assert flags[E2E_FUSED] & CONNECTIVITY_FLAG
    assert not usable[E2E_FUSED, 1] and not usable[E2E_FUSED, 2]
    # The one-eye-empty row is not flagged by the connectivity rule ...
    assert not flags[E2E_EMPTY_LEFT] & CONNECTIVITY_FLAG
    # ... but the existing (base) flags of the same recipe propose the empty
    # eye unusable (missing component), so the per-eye gate does act there.
    assert not usable[E2E_EMPTY_LEFT, 1] and usable[E2E_EMPTY_LEFT, 2]
    others = [row for row in range(ROWS) if row not in (E2E_FUSED, E2E_EMPTY_LEFT)]
    assert usable[others][:, [1, 2]].all()
    # The driver's run carries its producing-code binding (run_provenance),
    # and the gate below admits such a run.
    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver

    producer = driver.quality_run_producer(quality)
    assert producer["producing_commit"] == E2E_PRODUCING_COMMIT
    assert producer["producing_commit_dirty"] is False

    store_before = _file_digests(store)
    zarr.consolidate_metadata(str(source))
    recording_before = _file_digests(source)
    gate = ("--mask-quality-run", E2E_QUALITY_RUN, "--mask-quality-store", str(store))
    plain = run_writer(source, "eye_plain", method)
    gated = run_writer(source, "eye_gated", method, *gate)
    g, p = _decoded(gated), _decoded(plain)
    reasons = g["roi_qa/reason_codes"].astype(np.uint16)

    # Fused row: every mask-derived family of both eyes NaN, both bits set.
    assert reasons[E2E_FUSED] & LEFT_BIT and reasons[E2E_FUSED] & RIGHT_BIT
    assert p["roi_qa/valid_frame"][E2E_FUSED] and not g["roi_qa/valid_frame"][E2E_FUSED]
    for base in (*LEFT_CHANNELS, *RIGHT_CHANNELS, *TWO_EYE_CHANNELS):
        for variant in ("", "_smoothed", "_median"):
            for table in ("roi_angles", "frame_angles"):
                key = f"{table}/{base}{variant}"
                if key in g:
                    assert np.isnan(g[key][E2E_FUSED]), key
    # One-eye-empty row: only the base-flagged left eye is gated.
    assert reasons[E2E_EMPTY_LEFT] & LEFT_BIT and not reasons[E2E_EMPTY_LEFT] & RIGHT_BIT
    for name in RIGHT_CHANNELS:
        assert np.isfinite(g[f"roi_angles/{name}"][E2E_EMPTY_LEFT]), name
    # Both gated rows take the keypoint frame; the surviving right eye of the
    # one-eye-empty row is measured on it.
    _assert_gated_rows_use_keypoint_frame(
        source, method, gated, plain, sorted([E2E_FUSED, E2E_EMPTY_LEFT])
    )
    for name in LEFT_CHANNELS + TWO_EYE_CHANNELS:
        assert np.isnan(g[f"roi_angles/{name}"][E2E_EMPTY_LEFT]), name
    # Every other row: base channels identical to the ungated run.
    keep = np.asarray([row in others for row in range(ROWS)])
    for key, values in p.items():
        name = key.split("/", 1)[1]
        if not key.startswith(("roi_angles/", "roi_qa/", "roi_vectors/")) or any(
            token in name for token in ("_smoothed", "_delta", "_speed", "_accel", "_median")
        ):
            continue
        np.testing.assert_array_equal(g[key][keep], values[keep], err_msg=key)

    attrs = dict(gated.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    block = attrs["eye_angle_source_contracts"]["mask_quality"]
    assert block["admitted_recipe"] == [CONNECTIVITY_ID, 1, CONNECTIVITY_POLICY_DIGEST]
    record = block["quality_run"]
    assert (record["profile_id"], record["profile_version"], record["policy_digest"]) == (
        CONNECTIVITY_ID,
        1,
        CONNECTIVITY_POLICY_DIGEST,
    )
    assert record["raw_source"] is None and record["manifest_schema_version"] == 2
    assert record["quality_store"] == str(store.resolve())
    gate_block = attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
    assert gate_block["recipe"] == {
        "profile_id": CONNECTIVITY_ID,
        "profile_version": 1,
        "policy_digest": CONNECTIVITY_POLICY_DIGEST,
    }
    assert gate_block["gated_row_counts"] == {
        "eye_left": 2,
        "eye_right": 1,
        "either_eye": 2,
        "both_eyes": 1,
    }
    assert attrs["stage_selector_eligible"] is False

    # The materializer, plan then apply, with the same separate store.
    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch_m",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=E2E_QUALITY_RUN,
        mask_quality_store=str(store),
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    materialized = root["analysis/eye_angle_runs/eye_gated_m"]
    assert materialized.attrs["stage_selector_eligible"] is False
    m_out = _decoded(materialized)
    for name, values in g.items():
        np.testing.assert_array_equal(m_out[name], values, err_msg=name)
    assert (
        materialized.attrs["eye_angle_source_contracts"]["mask_quality"] == block
    )

    # The quality store is untouched; the recording only gained the new runs.
    assert _file_digests(store) == store_before
    recording_after = _file_digests(source)
    rewritten = {"zarr.json", "analysis/zarr.json", "analysis/eye_angle_runs/zarr.json"}
    for path, digest in recording_before.items():
        if path not in rewritten:
            assert recording_after.get(path) == digest, path
    for path in set(recording_after) - set(recording_before):
        assert path.startswith("analysis/eye_angle_runs/"), path

    # The persisted run is refused once its recipe is off the code allow-list
    # (patched only after the run, never on its admission path).
    monkeypatch.setattr(eye_writer, "EYE_ANGLE_MASK_QUALITY_GATE_ADMITTED_RECIPES", frozenset())
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs)


def test_driver_run_provenance_is_bound_through_the_quality_manifest(
    tmp_path, monkeypatch
) -> None:
    """The verdict record carries no producing-code fields of its own; the
    driver's run_provenance attribute is bound through the quality manifest
    (its metadata declarations), which the admission validates.  A copy of
    the driver's store is admitted; the same copy with run_provenance edited
    (direct and consolidated metadata both rewritten) is refused."""

    source, store = build_e2e_source(tmp_path, monkeypatch, V6)
    zarr.consolidate_metadata(str(source))
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    copied = tmp_path / "copied" / store.name
    shutil.copytree(store, copied)
    record = build_subject_mask_quality_eye_verdict_record(
        root, E2E_QUALITY_RUN, quality_store=copied
    )
    assert record["quality_store"] == str(copied.resolve())
    run = zarr.open_group(
        str(copied / "subject_mask_quality_runs" / E2E_QUALITY_RUN),
        mode="a",
        use_consolidated=False,
    )
    provenance = copy.deepcopy(dict(run.attrs["run_provenance"]))
    provenance["git_sha"] = "d" * 40
    run.attrs["run_provenance"] = provenance
    zarr.consolidate_metadata(str(copied))
    with pytest.raises(
        ValueError, match="fails publication validation.*metadata digest mismatch"
    ):
        build_subject_mask_quality_eye_verdict_record(
            root, E2E_QUALITY_RUN, quality_store=copied
        )


@pytest.mark.parametrize("copy_backend", _COPY_BACKENDS)
@pytest.mark.parametrize("in_recording", [False, True])
def test_staging_copies_the_quality_run_exactly(
    tmp_path, monkeypatch, copy_backend, in_recording
) -> None:
    """Staging alone (the ungated rsync test's pattern): every staged file,
    from the recording and from the quality store, has the planned size and
    mtime, the staged metadata digests equal the plan's, and the staged
    verdicts equal the sealed receipt."""

    source, members = build_gated_v6_source(tmp_path, monkeypatch)
    store_kwargs = {} if in_recording else {"mask_quality_store": members.store}
    if in_recording:
        copy_quality_into(source, members.quality)
    zarr.consolidate_metadata(str(source))
    store_before = _file_digests(Path(members.store))
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch",
        run_name="eye_gated_m",
        eye_angle_method_version=V6,
        mask_quality_run=QUALITY_RUN,
        **store_kwargs,
        **tmv6._MATERIALIZE_ARGS,
    )
    staging = mod.stage_eye_angle_sources(plan, copy_backend=copy_backend, check_capacity=False)
    assert staging["status"] == "complete"
    assert staging["copy_backend"] == copy_backend
    assert staging["inventory"]["valid"] is True
    assert staging["inventory"]["mtime_mismatches"] == []
    assert staging["source_revision_audit"]["status"] == "current"
    if in_recording:
        assert plan.mask_quality_physical_files == ()
        staged_quality = [
            item for item in plan.physical_files
            if item.relative_path.startswith("subject_mask_quality_runs/")
        ]
        assert staged_quality
    else:
        assert plan.mask_quality_physical_files
        quality_inventory = mod._validate_file_inventory(
            plan.staged_zarr, plan.mask_quality_physical_files
        )
        assert quality_inventory["valid"] is True
        assert quality_inventory["mtime_mismatches"] == []
        assert mod._metadata_content_digest(
            plan.staged_zarr, plan.mask_quality_physical_files
        ) == plan.mask_quality_metadata_sha256
        # Only the planned files were copied from the store: no store root,
        # no other quality arrays.
        staged_family = {
            path.relative_to(plan.staged_zarr).as_posix()
            for path in (plan.staged_zarr / "subject_mask_quality_runs").rglob("*")
            if path.is_file()
        }
        assert staged_family == {
            item.relative_path for item in plan.mask_quality_physical_files
        }
    # The staged verdicts are the receipt-bound worker input.
    staged = eye_writer._resolve_eye_angle_inputs(
        zarr.open_group(str(plan.staged_zarr), mode="r", use_consolidated=False),
        subject_shape_run="shape_1",
        refined_subject_run=None,
        keypoint_run="kp_raw_1",
        method_version=V6,
        mask_quality_run=QUALITY_RUN,
        _staged_subject_shape_authority=(
            eye_writer._staged_subject_shape_authority_from_input_receipt(
                plan.staged_input_integrity_receipt
            )
        ),
        _staged_keypoint_authority=eye_writer._staged_keypoint_authority_from_input_receipt(
            plan.staged_input_integrity_receipt
        ),
        _staged_mask_quality_record=(
            eye_writer._staged_mask_quality_record_from_input_receipt(
                plan.staged_input_integrity_receipt
            )
        ),
        _verify_staged_payload=False,
    )
    eye_writer._validate_staged_eye_angle_input_integrity_receipt(
        staged, plan.staged_input_integrity_receipt, verify_payload=True
    )
    assert _file_digests(Path(members.store)) == store_before


# ---------------------------------------------------------------------------
# A driver quality run imported into the recording, then named without a store
# ---------------------------------------------------------------------------


def import_e2e_quality_run(tmp_path: Path, source: Path) -> None:
    """``publish_refined_member_quality import --apply`` (the real CLI, nothing
    patched): the standalone driver run becomes subject_mask_quality_runs/<run>
    in the recording; the standalone store stays as it was."""

    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver

    argv = [
        "import",
        "--analysis-zarr",
        str(source),
        "--refined-run",
        REFINED_RUN,
        "--output-run",
        E2E_QUALITY_RUN,
        "--output-root",
        str(tmp_path / "shadow"),
        "--json",
    ]
    store = tmp_path / "shadow" / f"{E2E_QUALITY_RUN}.zarr"
    store_before = _file_digests(store)
    assert driver.main([*argv, "--apply"]) == 0
    assert _file_digests(store) == store_before
    # The in-recording run validates in place (no --output-root).
    validated = driver.validate_refined_member_quality(
        analysis_zarr=source,
        refined_run=REFINED_RUN,
        quality_recipe=None,
        quality_recipe_version=None,
        output_run=E2E_QUALITY_RUN,
        output_root=None,
    )
    assert validated["status"] == "valid"
    assert validated["destination"]["in_recording"] is True


def _assert_fused_row_gated(run) -> None:
    g = _decoded(run)
    reasons = g["roi_qa/reason_codes"].astype(np.uint16)
    assert reasons[E2E_FUSED] & LEFT_BIT and reasons[E2E_FUSED] & RIGHT_BIT
    for name in ("valid_left", "valid_right", "valid_frame"):
        assert not g[f"roi_qa/{name}"][E2E_FUSED], name
    for base in (*LEFT_CHANNELS, *RIGHT_CHANNELS, *TWO_EYE_CHANNELS):
        for variant in ("", "_smoothed", "_median"):
            for table in ("roi_angles", "frame_angles"):
                key = f"{table}/{base}{variant}"
                if key in g:
                    assert np.isnan(g[key][E2E_FUSED]), key


@pytest.mark.parametrize("copy_backend", _COPY_BACKENDS)
@pytest.mark.parametrize("method", [V6, V7])
def test_imported_driver_quality_run_gates_direct_and_materialized_runs_without_a_store(
    tmp_path, monkeypatch, method, copy_backend
) -> None:
    """Driver ``apply`` into a standalone store, ``import --apply`` into the
    recording, then gated runs name the run with --mask-quality-run alone.
    The admission path is unpatched: the gate reads the imported run from the
    recording and seals it as the recording-archive store."""

    from fisheye.shared.zarr.subject_mask_quality_verdicts import (
        QUALITY_STORE_RECORDING_ARCHIVE,
    )

    source, _store = build_e2e_source(tmp_path, monkeypatch, method, import_quality=True)
    zarr.consolidate_metadata(str(source))
    recording_before = _file_digests(source)
    run_prefix = f"subject_mask_quality_runs/{E2E_QUALITY_RUN}/"
    assert any(path.startswith(run_prefix) for path in recording_before)

    gated = run_writer(source, "eye_gated", method, "--mask-quality-run", E2E_QUALITY_RUN)
    attrs = dict(gated.attrs)
    assert eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    block = attrs["eye_angle_source_contracts"]["mask_quality"]
    assert block["admitted_recipe"] == [CONNECTIVITY_ID, 1, CONNECTIVITY_POLICY_DIGEST]
    record = block["quality_run"]
    assert record["quality_store"] == QUALITY_STORE_RECORDING_ARCHIVE
    assert record["run_path"] == f"subject_mask_quality_runs/{E2E_QUALITY_RUN}"
    assert validate_subject_mask_quality_eye_verdict_record(record) == record
    assert attrs["stage_selector_eligible"] is False
    _assert_fused_row_gated(gated)

    # Materializer: the in-recording run is staged from the recording's own
    # inventory (its verdict array and ancestor group metadata), not from a
    # separate store's.
    plan = mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / "scratch_plan",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=E2E_QUALITY_RUN,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
    )
    assert plan.mask_quality_store is None
    assert plan.mask_quality_physical_files == ()
    assert "mask_quality_store" not in plan.to_receipt_payload()
    staged_quality = {
        item.relative_path
        for item in plan.physical_files
        if item.relative_path.startswith("subject_mask_quality_runs/")
    }
    verdict_prefix = f"{run_prefix}{eye_writer.SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY}/"
    assert "subject_mask_quality_runs/zarr.json" in staged_quality
    assert f"{run_prefix}zarr.json" in staged_quality
    assert any(path.startswith(verdict_prefix) for path in staged_quality)
    assert all(
        path in {"subject_mask_quality_runs/zarr.json", f"{run_prefix}zarr.json"}
        or path.startswith(verdict_prefix)
        for path in staged_quality
    ), staged_quality
    assert (
        plan.source_contracts["mask_quality"]["quality_run"]["quality_store"]
        == QUALITY_STORE_RECORDING_ARCHIVE
    )

    result = tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / "scratch_m",
        run_name="eye_gated_m",
        eye_angle_method_version=method,
        mask_quality_run=E2E_QUALITY_RUN,
        copy_backend=copy_backend,
        apply=True,
        check_capacity=False,
        **({"eye_geometry_run": tv7.GEOMETRY_RUN} if method == V7 else {}),
        **tmv6._MATERIALIZE_ARGS,
    )
    assert result["status"] == "complete"
    assert result["staging"]["copy_backend"] == copy_backend
    assert result["staging"]["inventory"]["valid"] is True
    assert result["staging"]["inventory"]["mtime_mismatches"] == []
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    materialized = root["analysis/eye_angle_runs/eye_gated_m"]
    assert materialized.attrs["stage_selector_eligible"] is False
    assert materialized.attrs["eye_angle_source_contracts"]["mask_quality"] == block
    m_out = _decoded(materialized)
    for name, values in _decoded(gated).items():
        np.testing.assert_array_equal(m_out[name], values, err_msg=name)
    _assert_fused_row_gated(materialized)

    # Pre-existing recording files (the imported quality run included) are
    # byte-identical except the root and eye-angle family metadata the
    # publications rewrite; new files are only under analysis/eye_angle_runs.
    recording_after = _file_digests(source)
    rewritten = {"zarr.json", "analysis/zarr.json", "analysis/eye_angle_runs/zarr.json"}
    for path, digest in recording_before.items():
        if path not in rewritten:
            assert recording_after.get(path) == digest, path
    for path in set(recording_after) - set(recording_before):
        assert path.startswith("analysis/eye_angle_runs/"), path


@pytest.mark.parametrize("method", [V6, V7])
def test_imported_and_standalone_quality_runs_give_the_same_gate(
    tmp_path, monkeypatch, method
) -> None:
    """The same driver run, read from the recording after import and from its
    standalone store: identical outputs, identical verdict records apart from
    the store identity and the record's self-digest over it."""

    from fisheye.shared.zarr.subject_mask_quality_verdicts import (
        QUALITY_STORE_RECORDING_ARCHIVE,
    )

    source, store = build_e2e_source(tmp_path, monkeypatch, method, import_quality=True)
    imported = run_writer(source, "eye_imported", method, "--mask-quality-run", E2E_QUALITY_RUN)
    standalone = run_writer(
        source,
        "eye_standalone",
        method,
        "--mask-quality-run",
        E2E_QUALITY_RUN,
        "--mask-quality-store",
        str(store),
    )
    i_out, s_out = _decoded(imported), _decoded(standalone)
    assert set(i_out) == set(s_out)
    for name, values in s_out.items():
        np.testing.assert_array_equal(i_out[name], values, err_msg=name)

    i_attrs, s_attrs = dict(imported.attrs), dict(standalone.attrs)
    i_block = i_attrs["eye_angle_source_contracts"]["mask_quality"]
    s_block = s_attrs["eye_angle_source_contracts"]["mask_quality"]
    i_record, s_record = i_block["quality_run"], s_block["quality_run"]
    assert i_record["quality_store"] == QUALITY_STORE_RECORDING_ARCHIVE
    assert s_record["quality_store"] == str(store.resolve())
    assert set(i_record) == set(s_record)
    differing = {key for key in i_record if i_record[key] != s_record[key]}
    # record_sha256 is the record's digest over its other fields, so it
    # follows quality_store.
    assert differing == {"quality_store", "record_sha256"}
    assert {k: v for k, v in i_block.items() if k != "quality_run"} == {
        k: v for k, v in s_block.items() if k != "quality_run"
    }
    assert (
        i_attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
        == s_attrs["eye_angle_algorithm_contract"]["mask_quality_gate"]
    )
    # The same verdicts, read straight from each location.
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    in_recording = np.asarray(
        root[f"subject_mask_quality_runs/{E2E_QUALITY_RUN}/proposed_component_usable"][:]
    )
    in_store = np.asarray(
        zarr.open_group(str(store), mode="r", use_consolidated=False)[
            f"subject_mask_quality_runs/{E2E_QUALITY_RUN}/proposed_component_usable"
        ][:]
    )
    np.testing.assert_array_equal(in_recording, in_store)


def test_runtime_verification_of_gated_v7_from_an_imported_quality_run(
    tmp_path, monkeypatch
) -> None:
    """``verify_persisted_stage_output`` accepts a gated v7 run that used an
    imported quality run, and refuses it once its sealed eye-geometry run is
    replaced under the same name (the live eye-geometry check applies to gated
    v7 as to ungated v7)."""

    from fisheye.analysis_workflows.execution_profiles import (
        SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    from fisheye.analysis_workflows.runtime_verification import (
        verify_persisted_stage_output,
    )
    from fisheye.shared import eye_geometry_run_contract as contract
    from fisheye.shared.eye_geometry_run_contract import (
        eye_geometry_run_path,
        validate_eye_geometry_run,
    )

    source, _store = build_e2e_source(tmp_path, monkeypatch, V7, import_quality=True)
    gated = run_writer(source, "eye_gated", V7, "--mask-quality-run", E2E_QUALITY_RUN)
    assert gated.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"][
        "quality_store"
    ] == "recording_archive"
    zarr.consolidate_metadata(str(source))

    def verify():
        return verify_persisted_stage_output(
            source,
            "eye_angles",
            requested_run="eye_gated",
            dependency_runs={"subject_shape": "shape_1"},
            execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
        )

    accepted = verify()
    assert accepted.available is True, accepted.reason

    # Replace the eye-geometry run under the same name: a valid run written by
    # the same fixture writer, by another publication owner.  The refined
    # member is left as it is.
    run_path = eye_geometry_run_path(tv7.GEOMETRY_RUN)
    sealed_owner = gated.attrs["eye_angle_source_contracts"]["ellipse_source"][
        "source_authority"
    ]["source_contract_attrs"][contract.EYE_GEOMETRY_OWNER_ATTR]
    shutil.rmtree(source.joinpath(*run_path.split("/")))
    zarr.consolidate_metadata(str(source))
    original_create = tv7.create_eye_geometry_run_group

    def create_by_another_owner(*args: Any, **kwargs: Any):
        kwargs["owner_uuid"] = "fedcba9876543210fedcba9876543210"
        return original_create(*args, **kwargs)

    with monkeypatch.context() as replacing:
        replacing.setattr(tv7, "_publish_refined_run", lambda *a, **k: None)
        replacing.setattr(tv7, "create_eye_geometry_run_group", create_by_another_owner)
        root = zarr.open_group(str(source), mode="a", use_consolidated=False)
        tv7.write_eye_geometry_run(root, rows=ROWS)
    zarr.consolidate_metadata(str(source))
    live = zarr.open_group(str(source), mode="r", use_consolidated=False)
    assert validate_eye_geometry_run(live, tv7.GEOMETRY_RUN, verify_payload=False) == ()
    assert live[run_path].attrs[contract.EYE_GEOMETRY_OWNER_ATTR] != sealed_owner

    refused = verify()
    assert refused.available is False
    assert (
        f"eye_angle_analysis.v7 sealed eye-geometry source {run_path} is not current "
        "against the archive"
    ) in (refused.reason or "")


# ---------------------------------------------------------------------------
# Runtime verification re-checks the sealed quality run (metadata level)
# ---------------------------------------------------------------------------


ALTERNATE_RECIPE = "subject_v1_lr_observation_local"


def _verify_gated(source: Path, run: str = "eye_gated"):
    from fisheye.analysis_workflows.execution_profiles import (
        SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )
    from fisheye.analysis_workflows.runtime_verification import (
        verify_persisted_stage_output,
    )

    return verify_persisted_stage_output(
        source,
        "eye_angles",
        requested_run=run,
        dependency_runs={"subject_shape": "shape_1"},
        execution_profile_id=SELECTOR_INELIGIBLE_CANARY_EXECUTION_PROFILE_ID,
    )


def _assert_refused(source: Path, *fragments: str) -> None:
    refused = _verify_gated(source)
    assert refused.available is False
    for fragment in fragments:
        assert fragment in (refused.reason or ""), refused.reason


def _replace_tree(target: Path, replacement: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(replacement, target)


def _rewrite_attrs(group_dir: Path, archive: Path, edit) -> None:
    group = zarr.open_group(str(group_dir), mode="a", use_consolidated=False)
    attrs = copy.deepcopy(dict(group.attrs))
    edit(attrs)
    group.attrs.put(attrs)
    zarr.consolidate_metadata(str(archive))


QUALITY_RUN_PATH = f"subject_mask_quality_runs/{E2E_QUALITY_RUN}"


@pytest.mark.parametrize("method", [V6, V7])
def test_runtime_verification_rechecks_an_in_recording_quality_run(
    tmp_path, monkeypatch, method
) -> None:
    """A gated run that used an imported quality run verifies; deleting the run
    (with or without re-consolidating), replacing it under its name by another
    valid run, editing its run_manifest without its digest, or changing the
    refined member's manifest afterwards is each refused."""

    source, _store = build_e2e_source(
        tmp_path, monkeypatch, method, import_quality=True, alternate_recipe=ALTERNATE_RECIPE
    )
    run_writer(source, "eye_gated", method, "--mask-quality-run", E2E_QUALITY_RUN)
    zarr.consolidate_metadata(str(source))
    run_dir = source / QUALITY_RUN_PATH
    backup = tmp_path / "quality_backup"
    shutil.copytree(run_dir, backup)

    def restore() -> None:
        _replace_tree(run_dir, backup)
        zarr.consolidate_metadata(str(source))
        accepted = _verify_gated(source)
        assert accepted.available is True, accepted.reason

    accepted = _verify_gated(source)
    assert accepted.available is True, accepted.reason
    missing = f"{method} sealed eye-mask quality run {QUALITY_RUN_PATH} is missing"
    stale = f"{method} sealed eye-mask quality run {QUALITY_RUN_PATH} is not current"

    # Deleted; the stale consolidated map still lists it the first time.
    shutil.rmtree(run_dir)
    _assert_refused(source, missing)
    zarr.consolidate_metadata(str(source))
    _assert_refused(source, missing)
    restore()

    # Replaced under the same name by a different valid run.
    alternate = tmp_path / "shadow_alt" / f"{E2E_QUALITY_RUN}.zarr" / QUALITY_RUN_PATH
    alternate_manifest = zarr.open_group(str(alternate), mode="r", use_consolidated=False).attrs[
        "run_manifest"
    ]
    assert alternate_manifest != zarr.open_group(
        str(run_dir), mode="r", use_consolidated=False
    ).attrs["run_manifest"]
    _replace_tree(run_dir, alternate)
    zarr.consolidate_metadata(str(source))
    _assert_refused(source, stale, "eye-mask quality run manifest changed")
    restore()

    # run_manifest edited without its digests (direct and consolidated).
    def tamper_manifest(attrs: dict) -> None:
        attrs["run_manifest"]["payload"]["run_id_note"] = "edited"

    _rewrite_attrs(run_dir, source, tamper_manifest)
    _assert_refused(source, stale, "eye-mask quality run manifest changed")
    restore()

    # Another run attribute edited in direct metadata only: the publication
    # validator's direct/consolidated declaration comparison refuses it.
    zarr.open_group(str(run_dir), mode="a", use_consolidated=False).attrs[
        "artifact_class"
    ] = "edited"
    _assert_refused(
        source,
        stale,
        "publication metadata: subject-mask quality metadata validation failed: "
        "Direct and consolidated metadata differ",
    )
    # Re-consolidated: the declarations no longer match the sealed manifest.
    zarr.consolidate_metadata(str(source))
    _assert_refused(
        source, stale, "publication metadata: subject-mask quality metadata digest mismatch"
    )
    restore()

    # The refined member's manifest changed after the gated run.
    refined_dir = source / "refined_subject_masks_runs" / REFINED_RUN
    refined_backup = copy.deepcopy(
        dict(zarr.open_group(str(refined_dir), mode="r", use_consolidated=False).attrs)
    )

    def edit_refined(attrs: dict) -> None:
        attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE]["payload"]["edited"] = True

    _rewrite_attrs(refined_dir, source, edit_refined)
    refined_stale = (
        f"refined member refined_subject_masks_runs/{REFINED_RUN} run_manifest no "
        "longer reproduces the sealed digests"
    )
    if method == V6:
        _assert_refused(source, stale, refined_stale)
    else:
        # v7's eye-geometry re-check binds the same refined member and runs
        # first, so it reports the change; the quality check refuses it too.
        _assert_refused(source, "sealed eye-geometry source")
        from fisheye.shared.zarr.subject_mask_quality_verdicts import (
            validate_live_subject_mask_quality_eye_verdict_record,
        )

        gated = zarr.open_group(str(source), mode="r", use_consolidated=False)[
            "analysis/eye_angle_runs/eye_gated"
        ]
        record = gated.attrs["eye_angle_source_contracts"]["mask_quality"]["quality_run"]
        with pytest.raises(ValueError, match=refined_stale):
            validate_live_subject_mask_quality_eye_verdict_record(
                zarr.open_group(str(source), mode="r"), record
            )
    _rewrite_attrs(refined_dir, source, lambda attrs: (attrs.clear(), attrs.update(refined_backup)))
    assert _verify_gated(source).available is True


@pytest.mark.parametrize("method", [V6, V7])
def test_runtime_verification_rechecks_a_separate_store_quality_run(
    tmp_path, monkeypatch, method
) -> None:
    """The sealed absolute store path is the store: a run replaced inside it is
    refused, and so is the store once deleted (the message names the path)."""

    source, store = build_e2e_source(
        tmp_path, monkeypatch, method, alternate_recipe=ALTERNATE_RECIPE
    )
    run_writer(
        source,
        "eye_gated",
        method,
        "--mask-quality-run",
        E2E_QUALITY_RUN,
        "--mask-quality-store",
        str(store),
    )
    zarr.consolidate_metadata(str(source))
    accepted = _verify_gated(source)
    assert accepted.available is True, accepted.reason
    where = f"{QUALITY_RUN_PATH} in quality store {store.resolve()}"

    run_dir = store / QUALITY_RUN_PATH
    backup = tmp_path / "quality_backup"
    shutil.copytree(run_dir, backup)
    _replace_tree(
        run_dir, tmp_path / "shadow_alt" / f"{E2E_QUALITY_RUN}.zarr" / QUALITY_RUN_PATH
    )
    zarr.consolidate_metadata(str(store))
    _assert_refused(
        source,
        f"{method} sealed eye-mask quality run {where} is not current",
        "eye-mask quality run manifest changed",
    )
    _replace_tree(run_dir, backup)
    zarr.consolidate_metadata(str(store))
    assert _verify_gated(source).available is True

    # Deleted (the probe that once still verified).
    moved = tmp_path / "moved_store.zarr"
    shutil.move(str(store), str(moved))
    _assert_refused(
        source,
        f"{method} sealed eye-mask quality run {where} is missing",
        f"the gated run is bound to quality store {store.resolve()}, which is absent",
    )


@pytest.mark.parametrize("method", [V6, V7])
def test_runtime_verification_of_the_quality_run_reads_no_array_data(
    tmp_path, monkeypatch, method
) -> None:
    """Every chunk file of the in-recording quality run is emptied, so every
    array read fails; runtime verification still passes."""

    source, _store = build_e2e_source(tmp_path, monkeypatch, method, import_quality=True)
    run_writer(source, "eye_gated", method, "--mask-quality-run", E2E_QUALITY_RUN)
    zarr.consolidate_metadata(str(source))
    run_dir = source / QUALITY_RUN_PATH
    emptied = 0
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "zarr.json":
            path.write_bytes(b"")
            emptied += 1
    assert emptied > 0
    run = zarr.open_group(str(run_dir), mode="r", use_consolidated=False)
    names = [name for name, _ in run.arrays()]
    assert eye_writer.SUBJECT_MASK_QUALITY_EYE_VERDICT_ARRAY in names
    for name in names:
        with pytest.raises(Exception):
            np.asarray(run[name][...])
    verified = _verify_gated(source)
    assert verified.available is True, verified.reason


def test_runtime_verification_does_not_catch_changed_verdict_bytes_but_admission_does(
    tmp_path, monkeypatch
) -> None:
    """The pinned limit of the metadata-level check: verdict bytes changed after
    sealing pass runtime verification; the full admission and the quality
    driver's validate refuse them."""

    from fisheye.cluster.subject_masks import publish_refined_member_quality as driver

    source, _store = build_e2e_source(tmp_path, monkeypatch, V6, import_quality=True)
    run_writer(source, "eye_gated", V6, "--mask-quality-run", E2E_QUALITY_RUN)
    zarr.consolidate_metadata(str(source))
    writable = zarr.open_group(str(source), mode="a", use_consolidated=False)
    verdicts = writable[f"{QUALITY_RUN_PATH}/proposed_component_usable"]
    values = np.asarray(verdicts[...])
    values[0, 1] = not values[0, 1]
    verdicts[...] = values

    assert _verify_gated(source).available is True
    root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    with pytest.raises(ValueError, match="content differs from decoded arrays"):
        resolve_subject_mask_quality_eye_verdicts(root, E2E_QUALITY_RUN, validate_live=True)
    with pytest.raises(driver.RefinedMemberQualityRefusal):
        driver.validate_refined_member_quality(
            analysis_zarr=source,
            refined_run=REFINED_RUN,
            quality_recipe=None,
            quality_recipe_version=None,
            output_run=E2E_QUALITY_RUN,
            output_root=None,
        )
