"""Eye geometry end to end: verified pixels -> producer -> contract -> eye angles v7.

What is real and what is a fixture
----------------------------------
Real (production code, unpatched): the hybrid crop run read through
``CropImageSource`` (FFV1 acquisition crop videos decoded on the CPU by
``PyAvLumaFrameReader``, supplemental rows from a payload-verified flat ROI
cache, or every row from an explicit flat ROI cache), the contract's digest
trace, ``EyeGeometryPixelReader`` behind ``EyeGeometryPixelReaderProvider``
(the command line's default provider), the producer's write path
(``write_eye_geometry_run``: recipe C, whole-shard writes, sealing), the
contract validator and authority, and the eye-angle materializer's v7
plan/stage/apply/publish path.

Fixtures: the recording store is synthetic (written here); the producer's
source resolution is replaced by a hand-built ``ResolvedEyeGeometrySource``
(offsets from the refined run's ``source_crop_xywh``), because the real
resolver needs a published refined core manifest and coordinate surfaces.
The subject-shape run is the v6 materializer test fixture (body frame plus a
synthetic coordinate publication accepted by ``accept_v6_publication``), not
a run of the subject-shape producer.  v6's version-2 refined eye-assignment
evidence comes from the v7 tests' seam on
``eye_geometry_source._published_refined_eye_assignment``: building a really
published refined run (bundle publication) would bring a strict crop whose
pixels are GPU-only, so the pixel chain here could not be served on the CPU.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_geometry_runs as producer
import fisheye.shared.eye_geometry_run_contract as contract
from fisheye.analysis_workflows.materializers import eye_angles as mod
from fisheye.shared.eye_geometry_pixel_provider import EyeGeometryPixelSourceContext
from fisheye.shared.eye_geometry_pixel_source import (
    EyeGeometryPixelDigestMismatchError,
    eye_geometry_pixel_reader_provider_factory,
    roi_in_frame_mask,
)
from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_FLAT_ROI_CACHE,
    DECODE_BACKEND_PYAV_CPU_LUMA,
    EYE_GEOMETRY_COMPONENT_ORDER,
    build_refined_source_binding,
    encode_eye_geometry_reasons,
    eye_geometry_run_path,
    validate_eye_geometry_run,
)
from fisheye.shared.hybrid_crop_provider import HYBRID_CROP_RUN_SCHEMA_ID
from fisheye.shared.mask_geometry import (
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1,
    measure_mask_ellipse_darkness_weighted,
)
from fisheye.shared.mask_store import open_mask_store
from fisheye.shared.roi_pixel_contract import (
    SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
    SOURCE_PIXELS_RAW_CAMERA_VIDEO,
    orange_mono_pynvvc_luma_hybrid_pixel_contract,
    orange_mono_pynvvc_luma_pixel_contract,
)
from fisheye.shared.subject_mask_attempt import build_subject_mask_scientific_identity
from fisheye.shared.subject_shape_coordinate_publication import project_subject_shape_ellipses
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.subject_mask_core_publication import (
    SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE,
    SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
)
from tests.unit.fisheye import test_eye_angle_materializer as tm
from tests.unit.fisheye import test_eye_angle_materializer_v6 as tmv6
from tests.unit.fisheye import test_eye_angle_method_v7 as tv7
from tests.unit.fisheye.test_eye_geometry_pixel_source import (
    CROP,
    _reseal_flat_cache,
    _write_flat_cache,
)

ROWS = tv7.ROWS  # the v6/v7 fixture's subject-shape rows
ROI_H, ROI_W = 24, 32
FRAME_H, FRAME_W = 60, 80
REFINED_RUN = tv7.REFINED_RUN
RAW_RUN_PATH = "subject_mask_runs/raw_e2e"
RUN_NAME = "eye_geometry_2026-12-21_18-00-00"
LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
SUPPLEMENTAL_ROW = 4
RECIPE = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1


@pytest.fixture(autouse=True)
def _no_registry(monkeypatch):
    monkeypatch.setattr(tv7.eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False)
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *a, **k: pytest.fail("a v7 publication emitted a registry update"),
    )


# ---------------------------------------------------------------------------
# Synthetic recording: crop run with CPU-readable pixels, raw and refined runs
# ---------------------------------------------------------------------------


def _disk(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.mgrid[:ROI_H, :ROI_W]
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0


def _scene(seed: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    origins = np.asarray([(20 + row % 5, 15 + row % 4) for row in range(ROWS)], dtype=np.int32)
    origins[1] = (-6, 10)   # left edge: zero padding beside the left eye
    origins[9] = (55, 40)   # right/bottom edge
    in_frame = roi_in_frame_mask(origins, (ROI_H, ROI_W), (FRAME_H, FRAME_W))
    pixels = np.zeros((ROWS, ROI_H, ROI_W), np.uint8)
    masks = np.zeros((ROWS, len(LABELS), ROI_H, ROI_W), np.uint8)
    for row in range(ROWS):
        jitter = 0.4 * (row % 3)
        left_mask = _disk(11 + jitter, 10, 3.4, 2.6)
        right_mask = _disk(11, 21 - jitter, 2.8, 3.6)
        image = rng.normal(165.0, 5.0, (ROI_H, ROI_W))
        image[_disk(11 + jitter, 10, 2.8, 2.0 + 0.1 * row)] -= 95
        image[_disk(11, 21 - jitter, 2.2, 3.0)] -= 85
        masks[row, 0, 5:20, 6:27] = 1
        masks[row, 1] = left_mask
        masks[row, 2] = right_mask
        pixels[row] = np.clip(np.rint(image), 1, 255).astype(np.uint8) * in_frame[row]
    return {"origins": origins, "in_frame": in_frame, "pixels": pixels, "masks": masks}


def _write_ffv1(path: Path, frames: list[np.ndarray]) -> None:
    import av

    container = av.open(str(path), "w")
    stream = container.add_stream("ffv1", rate=30)
    stream.width, stream.height, stream.pix_fmt = ROI_W, ROI_H, "yuv420p"
    chroma = np.full((ROI_H // 2, ROI_W), 128, np.uint8)
    for luma in frames:
        frame = av.VideoFrame.from_ndarray(np.concatenate([luma, chroma]), format="yuv420p")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()


def _write_crop_run(root: Any, archive: Path, scene: dict[str, np.ndarray], keys: np.ndarray) -> None:
    """Hybrid crop: two FFV1 crop-video members plus one supplemental flat-cache row."""

    kind = np.zeros(ROWS, np.int8)
    kind[SUPPLEMENTAL_ROW] = 1
    member = np.where(np.arange(ROWS) < ROWS // 2, 0, 1).astype(np.int32)
    video_frame = np.full(ROWS, -1, np.int64)
    supplemental_row = np.full(ROWS, -1, np.int64)
    frames: list[list[np.ndarray]] = [[], []]
    for row in range(ROWS):
        if kind[row]:
            supplemental_row[row] = 0
            continue
        m = int(member[row])
        video_frame[row] = len(frames[m])
        frames[m].append(scene["pixels"][row])
    members = []
    for m in range(2):
        video = archive.parent / f"e2e_clip_{m}_crop.mkv"
        _write_ffv1(video, frames[m])
        members.append(
            {
                "member_index": m,
                "crop_video": {
                    "path": str(video),
                    "size_bytes": video.stat().st_size,
                    "mtime_ns": video.stat().st_mtime_ns,
                },
            }
        )
    crop = root.require_group(f"crop_runs/{CROP}")
    authority = {"authority": "fixture", "height": FRAME_H, "width": FRAME_W}
    record = {
        "schema_id": "palette.roi_pixel_provider_record.v1",
        "schema_version": 1,
        "crop_run": CROP,
        "frame_shape_authority": authority,
        "frame_shape": [FRAME_H, FRAME_W],
    }
    crop.attrs.update(
        {
            "schema_id": HYBRID_CROP_RUN_SCHEMA_ID,
            "crop_storage_mode": "geometry_only",
            "source_pixels": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
            "roi_pixel_provider": SOURCE_PIXELS_HYBRID_ACQUISITION_FULL_FRAME,
            "roi_pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract(),
            "roi_size": [ROI_H, ROI_W],
            "source_media_profile": "rolling_clip_collection_v1",
            "source_media_members": members,
            "provider_record": record,
            "provider_record_sha256": canonical_json_sha256(record),
            "source_full_frame_shape_authority": authority,
            "crop_signature": "e2e-signature",
            "crop_revision": 1,
        }
    )
    for name, values in {
        "instance_key": keys,
        "frame_indices": np.arange(ROWS, dtype=np.int64),
        "roi_coordinates_full": scene["origins"],
        "source_crop_video_frame_indices": video_frame,
        "source_crop_video_member_indices": member,
        "source_pixel_kind_codes": kind,
        "supplemental_cache_row_indices": supplemental_row,
    }.items():
        crop.create_array(name, data=values)
    manifest = _write_flat_cache(
        archive.parent,
        "e2e_supplemental",
        pixels=scene["pixels"][[SUPPLEMENTAL_ROW]],
        archive=archive,
        crop_group=crop,
        contract=orange_mono_pynvvc_luma_pixel_contract(source_pixels=SOURCE_PIXELS_RAW_CAMERA_VIDEO),
    )
    crop.attrs["supplemental_roi_cache_manifest"] = str(manifest)


def _write_mask_chain(root: Any, scene: dict[str, np.ndarray], keys: np.ndarray, *, record_digest: bool) -> None:
    """Raw run that consumed the crop pixels; refined run (the v7 fixture's shape) derived from it."""

    digest = _sha(scene["pixels"])
    raw = root.require_group(RAW_RUN_PATH)
    pixels: dict[str, Any] = {
        "decoded_shape": [ROWS, ROI_H, ROI_W],
        "pixel_contract": orange_mono_pynvvc_luma_hybrid_pixel_contract(),
    }
    if record_digest:
        pixels["decoded_pixels_sha256"] = digest
    raw_identity = build_subject_mask_scientific_identity(
        stage_kind="raw_subject_mask",
        model={"role": "fixture"},
        crop={"run_id": CROP},
        pixels=pixels,
        row_identity={"row_count": ROWS},
        inference_contract={"segmenter": "fixture"},
        schema_version=1,
    )
    raw.attrs["subject_mask_scientific_identity"] = raw_identity
    if record_digest:
        raw.attrs["source_roi_pixels_sha256"] = digest
    raw.create_array("instance_key", data=keys)
    raw.create_array("source_crop_row_ids", data=np.arange(ROWS, dtype=np.int64))

    refined = root[f"refined_subject_masks_runs/{REFINED_RUN}"]
    row_arrays = {
        "instance_key": keys,
        "source_crop_row_ids": np.arange(ROWS, dtype=np.int64),
        "source_acquisition_frame_index": np.arange(ROWS, dtype=np.int64),
        "frame_row_offsets": np.arange(ROWS + 1, dtype=np.int64),
    }
    for name, values in row_arrays.items():
        refined.create_array(name, data=values, chunks=values.shape)
    xywh = np.column_stack([scene["origins"], np.tile([ROI_W, ROI_H], (ROWS, 1))]).astype(np.float32)
    refined.create_array("source_crop_xywh", data=xywh)
    refined.create_array("masks_roi", data=scene["masks"], chunks=(ROWS, 1, ROI_H, ROI_W))
    refined.attrs["mask_labels"] = list(LABELS)
    payload = {
        "run_id": REFINED_RUN,
        "arrays": {name: canonical_json_sha256(values.tolist()) for name, values in row_arrays.items()},
    }
    refined.attrs[SUBJECT_MASK_CORE_RUN_MANIFEST_ATTRIBUTE] = {
        "schema_id": SUBJECT_MASK_CORE_RUN_MANIFEST_SCHEMA_ID,
        "schema_version": 5,
        "payload": payload,
        "payload_digest": canonical_json_sha256(payload),
    }
    refined.attrs["eyes_union_assignment_summary"] = {
        "assignment_method": tv7.COMPONENT_METHOD,
        "assignment_parameters": {"minimum_pair_area_ratio": 0.3},
    }
    refined.attrs["subject_mask_scientific_identity"] = build_subject_mask_scientific_identity(
        stage_kind="refined_subject_mask",
        model={"role": "deterministic_refinement_policy"},
        crop={"run_id": CROP},
        pixels={
            "semantic_input": "raw_subject_mask_surface",
            "source_input_binding": {"run_path": RAW_RUN_PATH, "scientific_identity_digest": raw_identity["digest"]},
        },
        row_identity={"row_count": ROWS},
        inference_contract={
            "method": "fixture",
            "component_sources_and_policies": {
                "eye_left": {"assignment_method": tv7.COMPONENT_METHOD},
                "eye_right": {"assignment_method": tv7.COMPONENT_METHOD},
            },
        },
        schema_version=1,
    )


def build_recording(monkeypatch, source: Path, *, record_digest: bool = True) -> dict[str, np.ndarray]:
    tmv6.build_v6_source(monkeypatch, source, rows=ROWS)
    tv7.install_published_evidence_seam(monkeypatch)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    keys = np.asarray(root[f"{tm._SHAPE_RUN_PATH}/instance_key"][:], dtype=np.uint64)
    scene = _scene()
    _write_crop_run(root, source, scene, keys)
    _write_mask_chain(root, scene, keys, record_digest=record_digest)
    zarr.consolidate_metadata(str(source))
    return scene


def _resolved(root: Any, source: Path) -> producer.ResolvedEyeGeometrySource:
    """Fixture for the producer's resolver (see the module docstring)."""

    path = f"refined_subject_masks_runs/{REFINED_RUN}"
    store = open_mask_store(root[path], source_path=path, prefer="dense")
    offsets = np.asarray(root[path]["source_crop_xywh"][:, :2], dtype=np.float64)
    return producer.ResolvedEyeGeometrySource(
        source_root=root,
        source_zarr_path=source.resolve(),
        refined_run_name=REFINED_RUN,
        subject_mask_bundle_id=None,
        row_count=int(store.n_rows),
        roi_shape_hw=tuple(store.shape_hw),
        mask_encoding=store.encoding,
        eye_channel_indices=(store.component_index("eye_left"), store.component_index("eye_right")),
        source_camera_offsets_xy=offsets,
        refined_binding=build_refined_source_binding(root, REFINED_RUN),
    )


def _produce(source: Path, output_root: Any, source_root: Any, **reader_options: Any) -> dict[str, Any]:
    resolved = _resolved(source_root, source)
    context = EyeGeometryPixelSourceContext(
        source_zarr_path=resolved.source_zarr_path,
        refined_run_name=resolved.refined_run_name,
        refined_run_path=resolved.refined_run_path,
        subject_mask_bundle_id=None,
        row_count=resolved.row_count,
        roi_shape_hw=resolved.roi_shape_hw,
    )
    provider = eye_geometry_pixel_reader_provider_factory(max_block_rows=3, **reader_options)(context)
    try:
        return producer.write_eye_geometry_run(
            resolved,
            output_root=output_root,
            pixel_provider=provider,
            recipe_id=DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
            run_name=RUN_NAME,
            compute_rows=4,
            command="pytest eye geometry end to end",
        )
    finally:
        provider.close()


def _expected_arrays(scene: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Recipe C applied directly to the same pixels and masks, centres translated."""

    offsets = scene["origins"].astype(np.float64)
    out: dict[str, np.ndarray] = {}
    for index, component in enumerate(EYE_GEOMETRY_COMPONENT_ORDER):
        params = np.full((ROWS, 5), np.nan, np.float32)
        success = np.zeros(ROWS, bool)
        reasons: list[str | None] = []
        for row in range(ROWS):
            result = measure_mask_ellipse_darkness_weighted(
                scene["pixels"][row],
                scene["masks"][row, 1 + index],
                scene["masks"][row, 2 - index],
                scene["in_frame"][row],
                RECIPE,
            )
            success[row] = result.success
            if result.success:
                params[row] = result.ellipse
            reasons.append(result.failure_reason)
        base = f"components/{component}"
        out[f"{base}/ellipse_params"] = project_subject_shape_ellipses(params, offsets, success)
        out[f"{base}/ellipse_success"] = success
        out[f"{base}/failure_reason_bytes"] = encode_eye_geometry_reasons(reasons)
    return out


def _counting(monkeypatch) -> dict[str, int]:
    counts = {"validate_eye_geometry_run": 0, "trace_pixel_digest_scopes": 0, "array_payload_sha256": 0}
    for name in ("validate_eye_geometry_run", "trace_pixel_digest_scopes", "array_payload_sha256"):
        original = getattr(contract, name)

        def spy(*args: Any, __name: str = name, __original: Any = original, **kwargs: Any) -> Any:
            counts[__name] += 1
            return __original(*args, **kwargs)

        monkeypatch.setattr(contract, name, spy)
    return counts


def _apply_v7(source: Path, tmp_path: Path, run_name: str = "eye_v7") -> dict[str, Any]:
    return tm._apply_receipt_bound_eye_angles(
        source,
        scratch_root=tmp_path / f"scratch_{run_name}",
        run_name=run_name,
        eye_angle_method_version=tv7.V7,
        eye_geometry_run=RUN_NAME,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )


# ---------------------------------------------------------------------------
# The verified chain
# ---------------------------------------------------------------------------


def test_verified_pixels_through_producer_contract_and_v7(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    scene = build_recording(monkeypatch, source)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)

    summary = _produce(source, root, root)
    assert summary["candidate_status"] == "pixels_verified_candidate"
    assert summary["pixels_verified"] is True
    assert summary["decode_backend"] == DECODE_BACKEND_PYAV_CPU_LUMA
    assert validate_eye_geometry_run(root, RUN_NAME) == ()
    run = root[eye_geometry_run_path(RUN_NAME)]
    pixel_source = dict(run.attrs)["eye_geometry_scientific_identity"]["pixel_source"]
    assert pixel_source["comparisons"] == [
        {
            "row_start": 0,
            "row_stop": ROWS,
            "mask_run_path": RAW_RUN_PATH,
            "mask_run_recorded_pixels_sha256": _sha(scene["pixels"]),
            "consumed_pixels_sha256": _sha(scene["pixels"]),
        }
    ]
    assert pixel_source["crop_run_reference"]["run_id"] == CROP

    # Values: exactly recipe C on the same pixels and masks.
    expected = _expected_arrays(scene)
    for path, values in expected.items():
        stored = np.asarray(run[path][...])
        assert stored.dtype == values.dtype and stored.tobytes() == values.tobytes(), path
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        success = expected[f"components/{component}/ellipse_success"]
        assert success.sum() >= ROWS - 2, component  # most rows measure; edge rows may fail honestly
    zarr.consolidate_metadata(str(source))

    counts = _counting(monkeypatch)
    result = _apply_v7(source, tmp_path)
    assert result["status"] == "complete"
    validations_per_apply = dict(counts)

    v7_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    v7_run = v7_root["analysis/eye_angle_runs/eye_v7"]
    assert v7_run.attrs["stage_selector_eligible"] is False
    parent = dict(v7_root["analysis/eye_angle_runs"].attrs)
    assert "eye_v7" not in {parent.get("latest"), parent.get("latest_complete")}
    contracts = dict(v7_run.attrs)["eye_angle_source_contracts"]
    ellipse_source = contracts["ellipse_source"]
    assert ellipse_source["run_name"] == RUN_NAME
    assert ellipse_source["recipe_sha256"] == RECIPE.digest
    assert ellipse_source["pixels_verified"] is True
    assert ellipse_source["candidate_status"] == "pixels_verified_candidate"
    assert ellipse_source["selector_eligible"] is False
    assert [c["ellipse_source_contract"]["ellipse_recipe_sha256"] for c in ellipse_source["components"]] == [
        RECIPE.digest,
        RECIPE.digest,
    ]

    # The v6 body frame fed the same recipe-C ellipses gives byte-identical output.
    twin = tmp_path / "twin" / "analysis.zarr"
    monkeypatch.setattr(mod, "emit_eye_angle_stage_completion", lambda *a, **k: True)
    tv7.build_v6_twin_with_ellipses(monkeypatch, twin, expected)
    twin_result = tm._apply_receipt_bound_eye_angles(
        twin,
        scratch_root=tmp_path / "twin_scratch",
        run_name="eye_v6",
        eye_angle_method_version=tv7.V6,
        copy_backend="python",
        apply=True,
        check_capacity=False,
        **tmv6._MATERIALIZE_ARGS,
    )
    assert twin_result["status"] == "complete"
    v6_run = zarr.open_group(str(twin), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v6"]
    v7_arrays = tv7._all_arrays(v7_run)
    v6_arrays = tv7._all_arrays(v6_run)
    assert list(v7_arrays) == list(v6_arrays)
    for name, values in v6_arrays.items():
        assert v7_arrays[name].tobytes() == values.tobytes(), name

    # Cost evidence for the report: full validations during one v7 plan+apply.
    print("v7 plan+apply contract calls:", validations_per_apply)
    assert validations_per_apply["validate_eye_geometry_run"] >= 1
    assert validations_per_apply["trace_pixel_digest_scopes"] == validations_per_apply["validate_eye_geometry_run"]


def test_flat_cache_standalone_output_and_one_pixel_change(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    scene = build_recording(monkeypatch, source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    cache = _write_flat_cache(
        tmp_path,
        "e2e_main",
        pixels=scene["pixels"],
        archive=source.resolve(),
        crop_group=source_root[f"crop_runs/{CROP}"],
        contract=orange_mono_pynvvc_luma_hybrid_pixel_contract(),
    )

    # Explicit flat ROI cache, standalone output store; validated with source_root.
    output = tmp_path / "out.zarr"
    out_root = zarr.open_group(str(output), mode="a", use_consolidated=False)
    summary = _produce(source, out_root, source_root, flat_roi_cache_manifests=[cache])
    assert summary["candidate_status"] == "pixels_verified_candidate"
    assert summary["decode_backend"] == DECODE_BACKEND_FLAT_ROI_CACHE
    assert validate_eye_geometry_run(out_root, RUN_NAME, source_root=source_root) == ()
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    expected = _expected_arrays(scene)
    run = out_root[eye_geometry_run_path(RUN_NAME)]
    for path, values in expected.items():
        assert np.asarray(run[path][...]).tobytes() == values.tobytes(), path
    assert "analysis" not in source_root or "eye_geometry_runs" not in source_root["analysis"]

    # One pixel changed in the (re-sealed) cache: the reader's digest no longer
    # matches the one inference recorded, the producer aborts, nothing is sealed.
    tampered = scene["pixels"].copy()
    tampered[6, 12, 12] ^= 1
    _reseal_flat_cache(cache, tampered)
    failed_output = tmp_path / "out_tampered.zarr"
    failed_root = zarr.open_group(str(failed_output), mode="a", use_consolidated=False)
    with pytest.raises(EyeGeometryPixelDigestMismatchError):
        _produce(source, failed_root, source_root, flat_roi_cache_manifests=[cache])
    failed = zarr.open_group(str(failed_output), mode="r", use_consolidated=False)[eye_geometry_run_path(RUN_NAME)]
    attrs = dict(failed.attrs)
    assert attrs["palette_run_completion_status"] == "failed"
    assert "eye_geometry_scientific_identity" not in attrs
    assert "eye_geometry_run_manifest" not in attrs
    assert "run_incomplete" in {i.code for i in validate_eye_geometry_run(failed_root, RUN_NAME, source_root=source_root)}


def test_mask_run_without_digest_seals_unverified_and_v7_records_it(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source, record_digest=False)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    summary = _produce(source, root, root)
    assert summary["candidate_status"] == "pixels_unverified_candidate"
    identity = dict(root[eye_geometry_run_path(RUN_NAME)].attrs)["eye_geometry_scientific_identity"]
    assert identity["pixel_source"]["unverified_reason"] == "mask_run_records_no_pixel_digest"
    assert identity["pixel_source"]["decode_backend"] == DECODE_BACKEND_PYAV_CPU_LUMA
    assert validate_eye_geometry_run(root, RUN_NAME) == ()
    zarr.consolidate_metadata(str(source))
    result = _apply_v7(source, tmp_path)
    assert result["status"] == "complete"
    v7_run = zarr.open_group(str(source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    ellipse_source = dict(v7_run.attrs)["eye_angle_source_contracts"]["ellipse_source"]
    assert ellipse_source["pixels_verified"] is False
    assert ellipse_source["candidate_status"] == "pixels_unverified_candidate"
    assert v7_run.attrs["stage_selector_eligible"] is False


def test_unservable_rows_refuse_the_run_before_anything_is_written(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    Path(source_root[f"crop_runs/{CROP}"].attrs["supplemental_roi_cache_manifest"]).unlink()
    output = tmp_path / "never.zarr"
    with pytest.raises(ValueError, match=rf"{ROWS} of {ROWS} rows .*pixel_source_open_failed"):
        _produce(source, None, source_root)
    assert not output.exists()
