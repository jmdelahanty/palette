"""Eye geometry end to end: verified pixels -> producer -> import -> eye angles v7.

The supported route is exercised with no hand consolidation anywhere between
the producer and v7: the producer writes a STANDALONE store, ``import``
publishes the validated run into the recording archive (atomic publication,
root consolidation as its final visibility step), and the v7 materializer
plans, stages and publishes from the archive as it stands.

What is real and what is a fixture
----------------------------------
Real (production code, unpatched): the hybrid crop run read through
``CropImageSource`` (acquisition crop-video members with stat identity,
supplemental rows from a payload-verified flat ROI cache, or every row from
an explicit flat ROI cache), the contract's digest
trace, ``EyeGeometryPixelReader`` behind ``EyeGeometryPixelReaderProvider``
(the command line's default provider), the producer's write path
(``write_eye_geometry_run``: recipe C, whole-shard writes, sealing), the
contract validator and authority, and the eye-angle materializer's v7
plan/stage/apply/publish path.

Fixtures: the recording store is synthetic (written here), and so are the
crop "videos": ``.npy`` luma frames read by ``SyntheticLumaFrameReader``,
injected through ``acquisition_crop_reader_factory`` (it declares the
injected-reader decode backend, which the run records).  The production
decoder (``CropImageSource``'s PyNvVC reader) is not exercised here and is
refused by an autouse fixture.  The producer's
source resolution is replaced by a hand-built ``ResolvedEyeGeometrySource``
(offsets from the refined run's ``source_crop_xywh``), because the real
resolver needs a published refined core manifest and coordinate surfaces.
In the main chain the raw mask run's recorded pixel digest is computed by the
real inference hashing path (``infer_unet_subject_masks._write_subject_mask_outputs``
over ``CropImageSource`` with the same injected reader and a stand-in model):
the digest grammar, row order and dtype are inference's own.  Real decode is
not covered here (``verify-pixels`` checks it on a real recording).
The subject-shape run is the v6 materializer test fixture (body frame plus a
synthetic coordinate publication accepted by ``accept_v6_publication``), not
a run of the subject-shape producer.  v6's version-2 refined eye-assignment
evidence comes from the v7 tests' seam on
``eye_geometry_source._published_refined_eye_assignment``: building a really
published refined run (bundle publication) would bring a strict crop whose
pixels come from full-frame camera video, which the eye-geometry reader
refuses to serve.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

import fisheye.analysis.eye_geometry_runs as producer
import fisheye.shared.atomic_run_publisher as publisher
import fisheye.shared.eye_geometry_run_contract as contract
from fisheye.analysis_workflows.materializers import eye_angles as mod
from fisheye.shared.eye_geometry_pixel_provider import EyeGeometryPixelSourceContext
from fisheye.shared.eye_geometry_pixel_source import (
    EyeGeometryPixelDigestMismatchError,
    eye_geometry_pixel_reader_provider_factory,
    roi_in_frame_mask,
)
import fisheye.shared.crop_image_source as crop_mod
from fisheye.shared.crop_image_source import CropImageSource
from fisheye.shared.eye_geometry_run_contract import (
    DECODE_BACKEND_FLAT_ROI_CACHE,
    DECODE_BACKEND_INJECTED_FRAME_READER,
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
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2,
    DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID,
    STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE,
    STORED_POINT_CONVENTION_KEY,
    measure_mask_ellipse_darkness_weighted,
    raster_index_points_to_pixel_edge,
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
from tests.unit.fisheye.eye_geometry_synthetic_frames import SyntheticLumaFrameReader, write_synthetic_video
from tests.unit.fisheye.eye_geometry_run_fixture import (
    PRE_RELEASE_ELLIPSE_DESCRIPTOR,
    pre_release_descriptor_writer,
    restamp_record,
)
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


PRODUCING_COMMIT = "c" * 40


@pytest.fixture(autouse=True)
def _no_registry(monkeypatch):
    monkeypatch.setattr(tv7.eye_writer, "emit_eye_angle_stage_completion", lambda *a, **k: False)
    monkeypatch.setattr(
        mod,
        "emit_eye_angle_stage_completion",
        lambda *a, **k: pytest.fail("a v7 publication emitted a registry update"),
    )
    # The producer seals the commit it runs from; pin a clean one so the
    # chain does not depend on this checkout's state (the dirty case has its
    # own test).
    _producer_identity(monkeypatch, dirty=False)
    # No GPU decoder in these tests: every default-reader path (verify-pixels
    # and the command line) gets the synthetic reader injected.
    monkeypatch.setattr(crop_mod, "PynvvcLumaRgbReader", _refuse_pynvvc)
    original_options = producer.default_pixel_reader_options
    monkeypatch.setattr(
        producer,
        "default_pixel_reader_options",
        lambda **kwargs: original_options(
            **{"acquisition_crop_reader_factory": SyntheticLumaFrameReader, **kwargs}
        ),
    )


def _refuse_pynvvc(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("A PyNvVC decoder was constructed in a non-GPU test.")


def _producer_identity(monkeypatch, *, dirty: bool) -> None:
    monkeypatch.setattr(
        producer,
        "git_identity",
        lambda **_kwargs: {"git_sha": PRODUCING_COMMIT, "git_short_sha": "cccccccc", "git_dirty": dirty},
    )


# ---------------------------------------------------------------------------
# Synthetic recording: crop run with synthetic crop videos, raw and refined runs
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


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).hexdigest()


def _write_crop_run(root: Any, archive: Path, scene: dict[str, np.ndarray], keys: np.ndarray) -> None:
    """Hybrid crop: two synthetic crop-video members plus one supplemental flat-cache row."""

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
        video = archive.parent / f"e2e_clip_{m}_crop.synthetic.npy"
        write_synthetic_video(video, frames[m])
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


def inference_pixel_digest(root: Any, archive: Path) -> str:
    """The pixel digest mask inference records, computed by inference's own code.

    ``_write_subject_mask_outputs`` hashes every ``read_slice`` block of the
    crop source in row order (uint8, C order) into ``input_pixels_sha256``;
    a stand-in model replaces the U-Net (outputs are discarded).
    """

    import torch

    from fisheye.segmentation import infer_unet_subject_masks as infer

    class _Model(torch.nn.Module):
        def forward(self, imgs: torch.Tensor) -> torch.Tensor:
            batch, _channels, height, width = imgs.shape
            return torch.zeros((batch, len(LABELS), height, width), dtype=torch.float32)

    crop_source = CropImageSource.open(
        root,
        crop_run=CROP,
        zarr_path=archive,
        roi_cache_policy="never",
        acquisition_crop_reader_factory=SyntheticLumaFrameReader,
    )
    digest = hashlib.sha256()
    try:
        infer._write_subject_mask_outputs(
            zarr.open_group(store={}, mode="w"),
            _Model(),
            crop_source,
            batch_size=5,
            device=torch.device("cpu"),
            mask_labels=LABELS,
            mask_probs_chunk_rois=4,
            mask_probs_shard_rois=None,
            mask_probs_dtype="uint8",
            write_masks_roi=False,
            async_output=False,
            output_queue_size=2,
            model_input_transform=infer.resolve_model_input_transform((ROI_H, ROI_W)),
            show_progress=False,
            console=infer.Console(),
            timing_profiler=None,
            input_pixels_sha256=digest,
        )
    finally:
        crop_source.close()
    return digest.hexdigest()


def _write_mask_chain(
    root: Any,
    scene: dict[str, np.ndarray],
    keys: np.ndarray,
    *,
    record_digest: bool,
    digest: str | None = None,
) -> None:
    """Raw run that consumed the crop pixels; refined run (the v7 fixture's shape) derived from it."""

    digest = _sha(scene["pixels"]) if digest is None else digest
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


def build_recording(
    monkeypatch,
    source: Path,
    *,
    record_digest: bool = True,
    digest_from_inference: bool = False,
    seed: int = 3,
) -> dict[str, np.ndarray]:
    """Synthetic recording; its metadata is consolidated once, as published.

    With ``digest_from_inference`` the raw run records the digest computed by
    the real inference hashing path (``inference_pixel_digest``).
    """

    tmv6.build_v6_source(monkeypatch, source, rows=ROWS)
    tv7.install_published_evidence_seam(monkeypatch)
    root = zarr.open_group(str(source), mode="a", use_consolidated=False)
    keys = np.asarray(root[f"{tm._SHAPE_RUN_PATH}/instance_key"][:], dtype=np.uint64)
    scene = _scene(seed)
    _write_crop_run(root, source, scene, keys)
    digest = inference_pixel_digest(root, source.resolve()) if digest_from_inference else None
    scene["inference_digest"] = digest
    _write_mask_chain(root, scene, keys, record_digest=record_digest, digest=digest)
    # The recording as published: one immutable consolidated generation.  No
    # test consolidates again between the producer and v7.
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


def _produce(
    source: Path,
    output_root: Any,
    source_root: Any,
    *,
    recipe_id: str = DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID,
    **reader_options: Any,
) -> dict[str, Any]:
    resolved = _resolved(source_root, source)
    context = EyeGeometryPixelSourceContext(
        source_zarr_path=resolved.source_zarr_path,
        refined_run_name=resolved.refined_run_name,
        refined_run_path=resolved.refined_run_path,
        subject_mask_bundle_id=None,
        row_count=resolved.row_count,
        roi_shape_hw=resolved.roi_shape_hw,
    )
    reader_options.setdefault("acquisition_crop_reader_factory", SyntheticLumaFrameReader)
    provider = eye_geometry_pixel_reader_provider_factory(max_block_rows=3, **reader_options)(context)
    try:
        return producer.write_eye_geometry_run(
            resolved,
            output_root=output_root,
            pixel_provider=provider,
            # The test builds the verified pixel reader itself, as apply does.
            pixel_provider_record=contract.build_pixel_provider_record("verified_pixel_reader"),
            recipe_id=recipe_id,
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


def _plan_v7(source: Path, tmp_path: Path, run_name: str = "eye_v7", **kwargs: Any):
    return mod.build_eye_angle_materialization_plan(
        source,
        scratch_root=tmp_path / f"scratch_{run_name}",
        run_name=run_name,
        eye_angle_method_version=tv7.V7,
        eye_geometry_run=RUN_NAME,
        **tmv6._MATERIALIZE_ARGS,
        **kwargs,
    )


def _apply_v7(source: Path, tmp_path: Path, run_name: str = "eye_v7", **kwargs: Any) -> dict[str, Any]:
    """v7 plan, admission receipt and apply on the archive as it stands.

    Unlike ``tm._apply_receipt_bound_eye_angles`` this does not consolidate
    the archive first: the imported run must already be visible.
    """

    plan = _plan_v7(source, tmp_path, run_name, **kwargs)
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    return mod.apply_eye_angle_materialization_plan(receipt, copy_backend="python", check_capacity=False)


def _standalone(tmp_path: Path, name: str = "standalone.zarr") -> tuple[Path, Any]:
    output = tmp_path / name
    return output, zarr.open_group(str(output), mode="a", use_consolidated=False)


def _import(source: Path, output: Path, **kwargs: Any) -> dict[str, Any]:
    return producer.import_eye_geometry_run(source, standalone_zarr_path=output, run_name=RUN_NAME, **kwargs)


def _run_dir(store: Path) -> Path:
    return store.joinpath(*eye_geometry_run_path(RUN_NAME).split("/"))


def _archive_state(path: Path) -> Any:
    return publisher.tree_inventory(path, hash_content=True)


# ---------------------------------------------------------------------------
# The verified chain
# ---------------------------------------------------------------------------


def test_verified_pixels_through_producer_import_and_v7(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    scene = build_recording(monkeypatch, source, digest_from_inference=True)
    # Inference's own hashing path yields exactly the reader's digest grammar.
    assert scene["inference_digest"] == _sha(scene["pixels"])
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    archive_before = _archive_state(source)

    # (1) Producer, standalone store only; the recording is not written.
    output, out_root = _standalone(tmp_path)
    summary = _produce(source, out_root, source_root)
    assert summary["candidate_status"] == "pixels_verified_candidate"
    assert summary["pixels_verified"] is True
    assert summary["decode_backend"] == DECODE_BACKEND_INJECTED_FRAME_READER
    assert summary["output_mode"] == "standalone_output_store"
    assert _archive_state(source) == archive_before
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    run = out_root[eye_geometry_run_path(RUN_NAME)]
    pixel_source = dict(run.attrs)["eye_geometry_scientific_identity"]["pixel_source"]
    assert pixel_source["comparisons"] == [
        {
            "row_start": 0,
            "row_stop": ROWS,
            "mask_run_path": RAW_RUN_PATH,
            "mask_run_recorded_pixels_sha256": scene["inference_digest"],
            "consumed_pixels_sha256": scene["inference_digest"],
        }
    ]
    assert pixel_source["crop_run_reference"]["run_id"] == CROP
    assert dict(run.attrs)["eye_geometry_scientific_identity"]["pixel_provider"] == STANDARD_PROVIDER
    # The supplemental cache's payload SHA-256 was recorded and verified.
    params = dict(run.attrs)["run_provenance"]["params"]
    assert [item["status"] for item in params["pixel_cache_payload_authentication"]] == [
        "payload_sha256_verified"
    ]

    # Values: exactly recipe C on the same pixels and masks.
    expected = _expected_arrays(scene)
    for path, values in expected.items():
        stored = np.asarray(run[path][...])
        assert stored.dtype == values.dtype and stored.tobytes() == values.tobytes(), path
    for component in EYE_GEOMETRY_COMPONENT_ORDER:
        success = expected[f"components/{component}/ellipse_success"]
        assert success.sum() >= ROWS - 2, component  # most rows measure; edge rows may fail honestly

    # (2) Import: dry description writes nothing; apply publishes it.
    described = producer.plan_eye_geometry_run_import(source, standalone_zarr_path=output, run_name=RUN_NAME)
    assert described["mutates_archive"] is False and described["selectors_touched"] == []
    assert described["parent_groups_to_create"] == ["analysis/eye_geometry_runs"]
    assert described["producing_commit"] == PRODUCING_COMMIT
    assert _archive_state(source) == archive_before
    imported = _import(source, output)
    assert imported["status"] == "imported" and imported["selector_eligible"] is False
    assert imported["content_sha256"] == described["content_sha256"]
    # The imported run's bytes are the standalone run's bytes.
    standalone_bytes = publisher.tree_inventory(_run_dir(output), hash_content=True)
    archive_bytes = publisher.tree_inventory(_run_dir(source), hash_content=True)
    assert archive_bytes.files == standalone_bytes.files
    assert archive_bytes.content_sha256 == standalone_bytes.content_sha256
    # Visible from the archive root alone, in both metadata views, with no
    # selector, latest or registry entry touched.
    for consolidated in (False, True):
        view = zarr.open_group(str(source), mode="r", use_consolidated=consolidated)
        assert validate_eye_geometry_run(view, RUN_NAME) == ()
        parent = dict(view["analysis/eye_geometry_runs"].attrs)
        assert not {"latest", "latest_complete", "authoritative_run"} & set(parent)
        assert view[eye_geometry_run_path(RUN_NAME)].attrs["stage_selector_eligible"] is False
    assert (
        contract.build_eye_geometry_run_authority(
            zarr.open_group(str(source), mode="r", use_consolidated=True), RUN_NAME
        )
        == contract.build_eye_geometry_run_authority(out_root, RUN_NAME, source_root=source_root)
    )

    # (3) v7 on the archive as it stands (no consolidation by the test).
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
    assert ellipse_source["producer"]["producing_commit"] == PRODUCING_COMMIT
    assert ellipse_source["producer"]["producing_commit_dirty"] is False
    assert ellipse_source["pixel_provider"] == STANDARD_PROVIDER
    assert ellipse_source["admission"]["pixel_provider_standard_required"] is True
    assert ellipse_source["admission"]["allow_custom_eye_geometry_pixel_provider"] is False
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


def _produce_and_import(tmp_path: Path, monkeypatch, name: str, recipe_id: str) -> Path:
    """One synthetic recording (fixed seed) through producer and import."""

    source = tmp_path / name / "rec" / "analysis.zarr"
    source.parent.mkdir(parents=True)
    build_recording(monkeypatch, source, digest_from_inference=True)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path / name)
    assert _produce(source, out_root, source_root, recipe_id=recipe_id)["status"] == "complete"
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    assert _import(source, output)["status"] == "imported"
    for consolidated in (False, True):
        view = zarr.open_group(str(source), mode="r", use_consolidated=consolidated)
        assert validate_eye_geometry_run(view, RUN_NAME) == ()
    return source


def test_v2_recipe_through_producer_and_import_is_v1_with_pixel_edge_centres(tmp_path: Path, monkeypatch) -> None:
    """v2 and v1 runs of the same recording: the stored centres differ by
    exactly 0.5 px, everything else is equal, and v7 computes byte-identical
    eye angles from either (it never reads centres)."""

    v1_source = _produce_and_import(tmp_path, monkeypatch, "v1", DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID)
    v2_source = _produce_and_import(tmp_path, monkeypatch, "v2", DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID)

    v1_run = zarr.open_group(str(v1_source), mode="r")[eye_geometry_run_path(RUN_NAME)]
    v2_run = zarr.open_group(str(v2_source), mode="r")[eye_geometry_run_path(RUN_NAME)]
    for path in contract.EYE_GEOMETRY_ARRAY_PATHS:
        left, right = np.asarray(v1_run[path][...]), np.asarray(v2_run[path][...])
        if not path.endswith("/ellipse_params"):
            assert left.dtype == right.dtype and left.tobytes() == right.tobytes(), path
            continue
        assert right[:, 2:].tobytes() == left[:, 2:].tobytes(), path
        finite = np.isfinite(left[:, 0])
        assert finite.sum() >= ROWS - 2 and np.array_equal(finite, np.isfinite(right[:, 0])), path
        np.testing.assert_array_equal(right[finite, :2], raster_index_points_to_pixel_edge(left[finite, :2]))
    identity = dict(v2_run.attrs)["eye_geometry_scientific_identity"]
    assert identity["recipe"]["recipe_id"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID
    assert identity["recipe"]["recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest
    assert identity["recipe"]["record"][STORED_POINT_CONVENTION_KEY] == STORED_POINT_CONVENTION_CONTINUOUS_PIXEL_EDGE

    assert _apply_v7(v1_source, tmp_path / "v1")["status"] == "complete"
    assert _apply_v7(v2_source, tmp_path / "v2")["status"] == "complete"
    v1_v7 = zarr.open_group(str(v1_source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    v2_v7 = zarr.open_group(str(v2_source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    v1_arrays, v2_arrays = tv7._all_arrays(v1_v7), tv7._all_arrays(v2_v7)
    assert list(v1_arrays) == list(v2_arrays) and v1_arrays
    assert np.isfinite(v1_arrays["support/ellipse_major"]).any()  # ellipses reached the angles
    for name, values in v1_arrays.items():
        assert v2_arrays[name].dtype == values.dtype and v2_arrays[name].tobytes() == values.tobytes(), name
    ellipse_source = dict(v2_v7.attrs)["eye_angle_source_contracts"]["ellipse_source"]
    assert ellipse_source["recipe_id"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID
    assert ellipse_source["recipe_sha256"] == DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest
    assert [c["ellipse_source_contract"]["ellipse_recipe_sha256"] for c in ellipse_source["components"]] == [
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest,
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2.digest,
    ]
    assert dict(v1_v7.attrs)["eye_angle_source_contracts"]["ellipse_source"]["recipe_sha256"] == (
        DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V1.digest
    )
    verified = tv7._verify_v7(v2_source)
    assert verified.available is True, verified.reason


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
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    summary = _produce(source, out_root, source_root)
    assert summary["candidate_status"] == "pixels_unverified_candidate"
    identity = dict(out_root[eye_geometry_run_path(RUN_NAME)].attrs)["eye_geometry_scientific_identity"]
    assert identity["pixel_source"]["unverified_reason"] == "mask_run_records_no_pixel_digest"
    assert identity["pixel_source"]["decode_backend"] == DECODE_BACKEND_INJECTED_FRAME_READER
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    assert _import(source, output)["pixels_verified"] is False
    # v7 refuses an unverified-pixel run by default ...
    with pytest.raises(ValueError, match="pixels_unverified_candidate.*--allow-unverified-eye-geometry-pixels"):
        _plan_v7(source, tmp_path)
    # ... and admits it only with the explicit, recorded opt-in.
    result = _apply_v7(source, tmp_path, allow_unverified_eye_geometry_pixels=True)
    assert result["status"] == "complete"
    v7_run = zarr.open_group(str(source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    ellipse_source = dict(v7_run.attrs)["eye_angle_source_contracts"]["ellipse_source"]
    assert ellipse_source["pixels_verified"] is False
    assert ellipse_source["candidate_status"] == "pixels_unverified_candidate"
    assert ellipse_source["admission"]["allow_unverified_eye_geometry_pixels"] is True
    assert ellipse_source["admission"]["pixels_verified_required"] is False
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


# ---------------------------------------------------------------------------
# Import refusals and failure atomicity
# ---------------------------------------------------------------------------


def _produced(tmp_path: Path, monkeypatch, **build: Any) -> tuple[Path, Path, Any]:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source, **build)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    _produce(source, out_root, source_root)
    return source, output, out_root


def test_import_refuses_a_run_that_validates_against_another_recording(tmp_path: Path, monkeypatch) -> None:
    source, output, _out_root = _produced(tmp_path, monkeypatch)
    other = tmp_path / "other" / "analysis.zarr"
    other.parent.mkdir()
    # Same layout and row keys, different pixels and raw identity.
    build_recording(monkeypatch, other, seed=11)
    before = _archive_state(other)
    for call in (
        lambda: producer.plan_eye_geometry_run_import(other, standalone_zarr_path=output, run_name=RUN_NAME),
        lambda: _import(other, output),
    ):
        with pytest.raises(producer.EyeGeometryImportError, match="does not validate against recording"):
            call()
    assert _archive_state(other) == before
    # Into its own recording it imports.
    assert _import(source, output)["status"] == "imported"


def test_import_refuses_a_tampered_standalone_run(tmp_path: Path, monkeypatch) -> None:
    source, output, out_root = _produced(tmp_path, monkeypatch)
    before = _archive_state(source)
    params = out_root[f"{eye_geometry_run_path(RUN_NAME)}/components/eye_left/ellipse_params"]
    values = np.asarray(params[...])
    values[0, 0] += 1.0
    params[...] = values
    with pytest.raises(producer.EyeGeometryImportError, match="does not validate against recording.*manifest"):
        _import(source, output)
    assert _archive_state(source) == before


def test_import_refuses_an_existing_target_name(tmp_path: Path, monkeypatch) -> None:
    source, output, _out_root = _produced(tmp_path, monkeypatch)
    # Through the command line: the dry description writes nothing, --apply publishes.
    before = _archive_state(source)
    cli = ["import", str(source), "--output-zarr", str(output), "--run-name", RUN_NAME, "--json"]
    assert producer.main(cli) == 0
    assert _archive_state(source) == before
    assert producer.main([*cli, "--apply"]) == 0
    assert producer.main(["validate", str(source), "--run-name", RUN_NAME, "--json"]) == 0
    after_first = _archive_state(source)
    for call in (
        lambda: producer.plan_eye_geometry_run_import(source, standalone_zarr_path=output, run_name=RUN_NAME),
        lambda: _import(source, output),
    ):
        with pytest.raises(producer.EyeGeometryImportError, match="already exists .* never replaces"):
            call()
    assert _archive_state(source) == after_first


def test_failed_copy_leaves_the_archive_unchanged(tmp_path: Path, monkeypatch) -> None:
    source, output, _out_root = _produced(tmp_path, monkeypatch)
    before = _archive_state(source)
    original = publisher._copy_tree

    def corrupting_copy(src: Path, dst: Path, *, backend: str) -> None:
        original(src, dst, backend=backend)
        victim = next(path for path in sorted(dst.rglob("*")) if path.is_file() and path.name != "zarr.json")
        payload = bytearray(victim.read_bytes())
        payload[0] ^= 0xFF
        victim.write_bytes(bytes(payload))

    monkeypatch.setattr(publisher, "_copy_tree", corrupting_copy)
    with pytest.raises(RuntimeError, match="content digest differs"):
        _import(source, output)
    # Nothing visible: identical bytes, no hidden sibling, no new parent group.
    assert _archive_state(source) == before
    assert not (source / "analysis" / "eye_geometry_runs").exists()
    monkeypatch.setattr(publisher, "_copy_tree", original)
    assert _import(source, output)["status"] == "imported"


def test_failure_after_rename_leaves_a_refused_failed_tombstone(tmp_path: Path, monkeypatch) -> None:
    source, output, _out_root = _produced(tmp_path, monkeypatch)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected visibility failure")

    monkeypatch.setattr(producer, "validate_direct_consolidated_subtree", broken)
    with pytest.raises(RuntimeError, match="injected visibility failure"):
        _import(source, output)
    for consolidated in (False, True):
        view = zarr.open_group(str(source), mode="r", use_consolidated=consolidated)
        run = view[eye_geometry_run_path(RUN_NAME)]
        assert run.attrs["palette_run_completion_status"] == "failed"
        assert run.attrs["stage_selector_eligible"] is False
        assert validate_eye_geometry_run(view, RUN_NAME) != ()
    with pytest.raises(ValueError, match="not a complete, valid eye-geometry run"):
        _plan_v7(source, tmp_path)


def test_dirty_producer_is_refused_by_v7_unless_explicitly_overridden(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    _producer_identity(monkeypatch, dirty=True)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    _produce(source, out_root, source_root)
    _import(source, output)
    with pytest.raises(ValueError, match="produced from a dirty tree"):
        _plan_v7(source, tmp_path)
    plan = _plan_v7(source, tmp_path, allow_dirty_eye_geometry_producer=True)
    assert plan.to_json()["allow_dirty_eye_geometry_producer"] is True
    producer_block = plan.source_contracts["ellipse_source"]["producer"]
    assert producer_block == {
        "producing_commit": PRODUCING_COMMIT,
        "producing_commit_dirty": True,
        "fisheye_version": producer_block["fisheye_version"],
    }
    # The override is part of the receipt-bound plan; the plan round-trips.
    receipt = mod.build_eye_angle_materialization_admission_receipt(plan)
    reparsed = mod.EyeAngleMaterializationPlan.from_json(receipt["payload"])
    assert reparsed.allow_dirty_eye_geometry_producer is True
    # A receipt payload that drops the override is refused at admission.
    payload = dict(receipt["payload"])
    del payload["allow_dirty_eye_geometry_producer"]
    with pytest.raises(ValueError, match="dirty tree"):
        mod.EyeAngleMaterializationPlan.from_json(payload)
    result = mod.apply_eye_angle_materialization_plan(receipt, copy_backend="python", check_capacity=False)
    assert result["status"] == "complete"


def test_supplement_without_payload_sha_is_produced_verified_and_recorded(tmp_path: Path, monkeypatch) -> None:
    """The 10-17 walkthrough supplement records ``array.sha256: null``; the run still verifies."""

    import json

    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    manifest = Path(source_root[f"crop_runs/{CROP}"].attrs["supplemental_roi_cache_manifest"])
    document = json.loads(manifest.read_text())
    document["array"]["sha256"] = None
    manifest.write_text(json.dumps(document))
    output, out_root = _standalone(tmp_path)
    summary = _produce(source, out_root, source_root)
    assert summary["pixels_verified"] is True
    params = dict(out_root[eye_geometry_run_path(RUN_NAME)].attrs)["run_provenance"]["params"]
    [entry] = params["pixel_cache_payload_authentication"]
    assert entry["cache_role"] == "hybrid_supplemental_flat_roi_cache"
    assert entry["payload_sha256_recorded"] is False and entry["rows_served"] == 1
    assert entry["status"] == "payload_sha256_absent_rows_covered_by_recorded_scope_digest"
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()


def test_verify_pixels_serves_every_row_and_writes_only_its_report(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    scene = build_recording(monkeypatch, source)
    resolved = _resolved(zarr.open_group(str(source), mode="r", use_consolidated=False), source)
    monkeypatch.setattr(
        producer,
        "resolve_eye_geometry_producer_source",
        lambda source_root, **_kwargs: producer.ResolvedEyeGeometrySource(
            **{**resolved.__dict__, "source_root": source_root}
        ),
    )
    before = _archive_state(source)
    report = tmp_path / "reports" / "verify.json"
    for refused in (source / "inside.json", tmp_path / "store.zarr" / "r.json"):
        with pytest.raises(producer.EyeGeometryProducerError, match="Report path"):
            producer.verify_eye_geometry_pixels(source, subject_mask_bundle_id="b", report_path=refused)
    result = producer.verify_eye_geometry_pixels(
        source, subject_mask_bundle_id="b", block_rows=5, report_path=report
    )
    assert result["status"] == "verified" and result["writes"] == [str(report.resolve())]
    [scope] = result["scopes"]
    assert scope["rows_served"] == ROWS and scope["matches"] is True
    assert scope["recorded_pixels_sha256"] == scope["consumed_pixels_sha256"] == _sha(scene["pixels"])
    assert scope["seconds"] >= 0 and scope["error"] is None
    assert result["pixel_source"]["decode_backend"] == DECODE_BACKEND_INJECTED_FRAME_READER
    assert _archive_state(source) == before
    assert sorted(path.name for path in report.parent.iterdir()) == ["verify.json"]

    # A changed supplemental row (re-sealed cache) is reported per scope, exit 1.
    manifest = Path(zarr.open_group(str(source), mode="r")[f"crop_runs/{CROP}"].attrs["supplemental_roi_cache_manifest"])
    changed = scene["pixels"][[SUPPLEMENTAL_ROW]].copy()
    changed[0, 10, 10] ^= 1
    _reseal_flat_cache(manifest, changed)
    result = producer.verify_eye_geometry_pixels(source, subject_mask_bundle_id="b")
    assert result["status"] == "mismatch" and result["failed_scope_count"] == 1
    assert result["scopes"][0]["matches"] is False
    assert "EyeGeometryPixelDigestMismatchError" in result["scopes"][0]["error"]
    assert producer.main(["verify-pixels", str(source), "--subject-mask-bundle-id", "b", "--json"]) == 1


# ---------------------------------------------------------------------------
# Which pixel provider made the run: recorded by apply, enforced by v7
# ---------------------------------------------------------------------------

STANDARD_PROVIDER = {"kind": "verified_pixel_reader", "factory": None}


def custom_e2e_provider_factory(context: EyeGeometryPixelSourceContext) -> Any:
    """A ``--pixel-provider`` factory that returns the verified reader: its
    digests match, yet the run records a custom provider (what apply was handed)."""

    return eye_geometry_pixel_reader_provider_factory(
        acquisition_crop_reader_factory=SyntheticLumaFrameReader, max_block_rows=3
    )(context)


CUSTOM_SPEC = f"{__name__}:custom_e2e_provider_factory"


def _patch_producer_resolution(monkeypatch, source: Path) -> None:
    resolved = _resolved(zarr.open_group(str(source), mode="r", use_consolidated=False), source)
    monkeypatch.setattr(
        producer,
        "resolve_eye_geometry_producer_source",
        lambda source_root, **_kwargs: producer.ResolvedEyeGeometrySource(
            **{**resolved.__dict__, "source_root": source_root}
        ),
    )


def _cli_apply(source: Path, output: Path, *extra: str) -> int:
    return producer.main(
        [
            "apply", str(source), "--subject-mask-bundle-id", "b", "--run-name", RUN_NAME,
            "--recipe-id", DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID, "--output-zarr", str(output),
            "--compute-rows", "4", "--json", *extra,
        ]
    )


def test_cli_apply_records_the_standard_provider_and_v7_admits_it_by_default(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    _patch_producer_resolution(monkeypatch, source)
    output = tmp_path / "standard.zarr"
    assert _cli_apply(source, output) == 0
    identity = dict(zarr.open_group(str(output), mode="r")[eye_geometry_run_path(RUN_NAME)].attrs)[
        "eye_geometry_scientific_identity"
    ]
    assert identity["pixel_provider"] == STANDARD_PROVIDER
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    assert _import(source, output)["pixel_provider"] == STANDARD_PROVIDER
    plan = _plan_v7(source, tmp_path)
    contract_block = plan.source_contracts["ellipse_source"]
    assert contract_block["pixel_provider"] == STANDARD_PROVIDER
    assert contract_block["admission"]["allow_custom_eye_geometry_pixel_provider"] is False


def test_custom_provider_run_with_matching_digests_is_refused_by_v7_unless_allowed(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    _patch_producer_resolution(monkeypatch, source)
    output = tmp_path / "custom.zarr"
    assert _cli_apply(source, output, "--pixel-provider", CUSTOM_SPEC) == 0
    run = zarr.open_group(str(output), mode="r")[eye_geometry_run_path(RUN_NAME)]
    identity = dict(run.attrs)["eye_geometry_scientific_identity"]
    # The digests match (the factory returns the verified reader) ...
    assert identity["pixel_source"]["pixels_verified"] is True
    assert dict(run.attrs)["eye_geometry_candidate_status"] == "pixels_verified_candidate"
    # ... but the run records what apply was handed.
    assert identity["pixel_provider"] == {"kind": "custom", "factory": CUSTOM_SPEC}
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    imported = _import(source, output)
    assert imported["pixel_provider"] == {"kind": "custom", "factory": CUSTOM_SPEC}
    with pytest.raises(ValueError, match=r"custom pixel provider .*--allow-custom-eye-geometry-pixel-provider"):
        _plan_v7(source, tmp_path)
    result = _apply_v7(source, tmp_path, allow_custom_eye_geometry_pixel_provider=True)
    assert result["status"] == "complete"
    v7_run = zarr.open_group(str(source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    attrs = dict(v7_run.attrs)
    ellipse_source = attrs["eye_angle_source_contracts"]["ellipse_source"]
    assert ellipse_source["pixel_provider"] == {"kind": "custom", "factory": CUSTOM_SPEC}
    assert ellipse_source["admission"]["allow_custom_eye_geometry_pixel_provider"] is True
    assert ellipse_source["admission"]["allow_unverified_eye_geometry_pixels"] is False
    pixels = attrs["eye_angle_algorithm_contract"]["ellipse_input"]["eye_geometry_pixels"]
    assert pixels["allow_custom_eye_geometry_pixel_provider"] is True
    assert tv7.eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    assert v7_run.attrs["stage_selector_eligible"] is False
    # The imported eye-geometry run still validates.
    assert validate_eye_geometry_run(zarr.open_group(str(source), mode="r"), RUN_NAME) == ()


NO_PROVIDER = "records no pixel provider: it was written before"


def test_run_without_or_with_an_edited_provider_record_is_refused_at_validate_and_import(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    _produce(source, out_root, source_root)
    run = out_root[eye_geometry_run_path(RUN_NAME)]
    original = dict(dict(run.attrs)["eye_geometry_scientific_identity"])
    before = _archive_state(source)

    # Removed (as the code before the record wrote it), identity and manifest resealed.
    restamp_record(
        run,
        "eye_geometry_scientific_identity",
        {k: v for k, v in original.items() if k != "pixel_provider"},
    )
    contract.stamp_eye_geometry_run_manifest(run)
    issues = producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME)
    assert [issue.code for issue in issues] == [contract.EYE_GEOMETRY_NO_PIXEL_PROVIDER_RECORD_ISSUE]
    assert NO_PROVIDER in issues[0].message and "must be re-made" in issues[0].message
    capsys.readouterr()
    assert producer.main(["validate", str(source), "--run-name", RUN_NAME, "--output-zarr", str(output), "--json"]) == 1
    assert NO_PROVIDER in capsys.readouterr().out
    for call in (
        lambda: producer.plan_eye_geometry_run_import(source, standalone_zarr_path=output, run_name=RUN_NAME),
        lambda: _import(source, output),
    ):
        with pytest.raises(producer.EyeGeometryImportError, match=NO_PROVIDER):
            call()

    # Edited outside the closed vocabulary, resealed.
    restamp_record(
        run,
        "eye_geometry_scientific_identity",
        {**original, "pixel_provider": {"kind": "verified_pixel_reader_v2", "factory": None}},
    )
    contract.stamp_eye_geometry_run_manifest(run)
    assert "pixel_provider_invalid" in {
        issue.code for issue in producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME)
    }
    with pytest.raises(producer.EyeGeometryImportError, match="pixel_provider_invalid"):
        _import(source, output)
    # Edited (standard relabelled custom) without resealing: the digest fails.
    run.attrs["eye_geometry_scientific_identity"] = {
        **original,
        "pixel_provider": {"kind": "custom", "factory": CUSTOM_SPEC},
    }
    assert "scientific_identity_digest_mismatch" in {
        issue.code for issue in producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME)
    }
    assert _archive_state(source) == before

    # Restored exactly: valid again and importable.
    restamp_record(run, "eye_geometry_scientific_identity", original)
    contract.stamp_eye_geometry_run_manifest(run)
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()
    assert _import(source, output)["status"] == "imported"


# ---------------------------------------------------------------------------
# Runs written with the pre-release ellipse descriptor
# ---------------------------------------------------------------------------

PRE_RELEASE = "pre-release eye-geometry descriptor"


def test_pre_release_descriptor_run_is_refused_at_validate_import_and_v7(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A run written by the pre-release code (descriptor saying "full axis
    lengths" with no moment/not-fitted statement) is refused everywhere with a
    message naming the cause; there is no compatibility reading."""

    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    with pre_release_descriptor_writer(monkeypatch):
        _produce(source, out_root, source_root)
    run = out_root[eye_geometry_run_path(RUN_NAME)]
    identity = dict(run.attrs)["eye_geometry_scientific_identity"]
    assert identity["coordinates"]["ellipse_descriptor"] == PRE_RELEASE_ELLIPSE_DESCRIPTOR

    # validate (function and command line, standalone mode).
    issues = producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME)
    assert [issue.code for issue in issues] == [contract.EYE_GEOMETRY_PRE_RELEASE_DESCRIPTOR_ISSUE]
    assert PRE_RELEASE in issues[0].message and "must be re-made" in issues[0].message
    capsys.readouterr()
    assert producer.main(["validate", str(source), "--run-name", RUN_NAME, "--output-zarr", str(output), "--json"]) == 1
    assert PRE_RELEASE in capsys.readouterr().out

    # import (dry description and apply): refused, the recording untouched.
    before = _archive_state(source)
    for call in (
        lambda: producer.plan_eye_geometry_run_import(source, standalone_zarr_path=output, run_name=RUN_NAME),
        lambda: _import(source, output),
    ):
        with pytest.raises(producer.EyeGeometryImportError, match=PRE_RELEASE):
            call()
    assert _archive_state(source) == before

    # A pre-release run already imported (by the pre-release code) and a v7
    # plan sealed then: v7 plan and apply both refuse it.
    with pre_release_descriptor_writer(monkeypatch):
        assert _import(source, output)["status"] == "imported"
        sealed_plan = _plan_v7(source, tmp_path, run_name="eye_v7_old")
        sealed_receipt = mod.build_eye_angle_materialization_admission_receipt(sealed_plan)
    capsys.readouterr()
    assert producer.main(["validate", str(source), "--run-name", RUN_NAME, "--json"]) == 1
    assert PRE_RELEASE in capsys.readouterr().out
    with pytest.raises(ValueError, match=PRE_RELEASE):
        _plan_v7(source, tmp_path, run_name="eye_v7_new")
    with pytest.raises(ValueError, match=PRE_RELEASE):
        mod.apply_eye_angle_materialization_plan(
            sealed_receipt, copy_backend="python", check_capacity=False
        )
    parent = zarr.open_group(str(source), mode="r", use_consolidated=False).get("analysis/eye_angle_runs")
    assert parent is None or "eye_v7_old" not in parent and "eye_v7_new" not in parent


# ---------------------------------------------------------------------------
# Producing-code identity: the git bound and the reason an unknown one is refused
# ---------------------------------------------------------------------------


def test_producer_reads_the_producing_code_identity_with_the_long_git_bound(
    tmp_path: Path, monkeypatch
) -> None:
    """The sealed commit and the completion run_provenance both ask git with 60 s."""

    from fisheye.shared import run_provenance

    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    bounds: dict[str, list[Any]] = {"producer": [], "run_provenance": []}

    def recorder(name: str) -> Any:
        def identity(**kwargs: Any) -> dict[str, Any]:
            bounds[name].append(kwargs.get("git_timeout_seconds"))
            return {"git_sha": PRODUCING_COMMIT, "git_short_sha": "cccccccc", "git_dirty": False}

        return identity

    monkeypatch.setattr(producer, "git_identity", recorder("producer"))
    monkeypatch.setattr(run_provenance, "git_identity", recorder("run_provenance"))
    assert producer.PRODUCING_CODE_GIT_TIMEOUT_SECONDS == 60.0
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    summary = _produce(source, out_root, source_root)
    assert summary["status"] == "complete"
    assert bounds == {"producer": [60.0], "run_provenance": [60.0]}
    execution = dict(out_root[eye_geometry_run_path(RUN_NAME)].attrs)["eye_geometry_execution"]
    assert execution["producing_commit"] == PRODUCING_COMMIT
    assert execution["producing_commit_dirty"] is False
    assert producer.validate_standalone_eye_geometry_run(source, output, RUN_NAME) == ()


@pytest.mark.parametrize("failing_call", ["rev-parse", "status"])
def test_producer_refuses_an_unknown_producing_code_identity_with_its_reason(
    tmp_path: Path, monkeypatch, failing_call: str
) -> None:
    """Real ``git_identity`` with git simulated: a timed-out call is refused by
    name, with the bound, before any run group is created."""

    import subprocess

    from fisheye.shared import run_provenance

    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    timeouts: list[Any] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        timeouts.append(kwargs.get("timeout"))
        if command[1] == failing_call:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        stdout = "" if command[1] == "status" else PRODUCING_COMMIT
        if "--short" in command:
            stdout = PRODUCING_COMMIT[:9]
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    # The real ``git_identity`` (not the autouse pin), with git simulated.
    monkeypatch.setattr(producer, "git_identity", run_provenance.git_identity)
    monkeypatch.setattr(run_provenance.system_metadata, "image_identity_for", lambda _cwd: None)
    monkeypatch.setattr(run_provenance.subprocess, "run", fake_run)
    if failing_call == "status":
        reason = (
            rf"commit '{PRODUCING_COMMIT}', dirty None; git_dirty_unavailable_reason: "
            r"Command .*status.* timed out after 60\.0 seconds"
        )
    else:
        reason = (
            r"commit None, dirty False; git_unavailable_reason: "
            r"Command .*rev-parse.* timed out after 60\.0 seconds"
        )
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    with pytest.raises(
        producer.EyeGeometryProducerError,
        match=(
            r"^The producing commit and its dirty state must be known to seal an "
            rf"eye-geometry run \({reason}; each git call is bounded by 60 s\)\.$"
        ),
    ):
        _produce(source, out_root, source_root)
    assert timeouts == [60.0, 60.0, 60.0]
    assert eye_geometry_run_path(RUN_NAME) not in out_root


# ---------------------------------------------------------------------------
# Runtime verification of a finished v7 run against the live eye-geometry run
# ---------------------------------------------------------------------------


def _v7_from_imported_run(tmp_path: Path, monkeypatch) -> Path:
    source = tmp_path / "rec" / "analysis.zarr"
    source.parent.mkdir()
    build_recording(monkeypatch, source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    output, out_root = _standalone(tmp_path)
    _produce(source, out_root, source_root)
    assert _import(source, output)["status"] == "imported"
    assert _apply_v7(source, tmp_path)["status"] == "complete"
    return source


def _remove_imported_run(source: Path) -> None:
    import shutil

    shutil.rmtree(_run_dir(source))
    zarr.consolidate_metadata(str(source))


def _sealed_ellipse_source(source: Path) -> dict[str, Any]:
    run = zarr.open_group(str(source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    return dict(run.attrs)["eye_angle_source_contracts"]["ellipse_source"]


def test_runtime_verification_accepts_a_current_v7_eye_geometry_source(tmp_path: Path, monkeypatch) -> None:
    source = _v7_from_imported_run(tmp_path, monkeypatch)
    attrs = dict(zarr.open_group(str(source), mode="r")["analysis/eye_angle_runs/eye_v7"].attrs)
    authority = tv7.eye_writer.v7_ellipse_source_authority_from_attrs(attrs)
    assert authority == _sealed_ellipse_source(source)["source_authority"]
    verified = tv7._verify_v7(source)
    assert verified.available is True, verified.reason


def test_runtime_verification_accepts_a_v7_run_stored_before_v2_was_admitted(tmp_path: Path, monkeypatch) -> None:
    """A v7 run written while v7 admitted only v1 (its stored source contract
    lists only the v1 id) is still read and verified as current."""

    with monkeypatch.context() as patch:
        patch.setattr(
            tv7.eye_writer,
            "EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS",
            frozenset({DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID}),
        )
        source = _v7_from_imported_run(tmp_path, monkeypatch)
    assert DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_V2_ID in tv7.eye_writer.EYE_ANGLE_V7_ADMITTED_EYE_GEOMETRY_RECIPE_IDS
    stored = _sealed_ellipse_source(source)
    assert stored["admission"]["admitted_recipe_ids"] == [DARKNESS_WEIGHTED_EYE_GEOMETRY_RECIPE_ID]
    attrs = dict(zarr.open_group(str(source), mode="r")["analysis/eye_angle_runs/eye_v7"].attrs)
    assert tv7.eye_writer.v7_ellipse_source_authority_from_attrs(attrs) == stored["source_authority"]
    verified = tv7._verify_v7(source)
    assert verified.available is True, verified.reason


def test_runtime_verification_refuses_v7_after_its_eye_geometry_run_is_replaced(
    tmp_path: Path, monkeypatch
) -> None:
    """v7 made from run R; R removed and a different run imported under the
    same name: the old v7 run is refused as not current."""

    source = _v7_from_imported_run(tmp_path, monkeypatch)
    sealed_owner = _sealed_ellipse_source(source)["source_authority"]["source_contract_attrs"][
        contract.EYE_GEOMETRY_OWNER_ATTR
    ]
    _remove_imported_run(source)
    source_root = zarr.open_group(str(source), mode="r", use_consolidated=False)
    replacement, replacement_root = _standalone(tmp_path, "replacement.zarr")
    _produce(source, replacement_root, source_root)
    assert _import(source, replacement)["status"] == "imported"
    live = zarr.open_group(str(source), mode="r")
    assert validate_eye_geometry_run(live, RUN_NAME) == ()
    assert dict(live[eye_geometry_run_path(RUN_NAME)].attrs)[contract.EYE_GEOMETRY_OWNER_ATTR] != sealed_owner

    refused = tv7._verify_v7(source)
    assert refused.available is False
    assert (
        f"eye_angle_analysis.v7 sealed eye-geometry source analysis/eye_geometry_runs/{RUN_NAME} "
        "is not current against the archive: Sealed eye-geometry run authority is not current: "
        "authority_stale"
    ) in (refused.reason or "")


def test_runtime_verification_refuses_v7_whose_eye_geometry_run_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    source = _v7_from_imported_run(tmp_path, monkeypatch)
    _remove_imported_run(source)
    refused = tv7._verify_v7(source)
    assert refused.available is False
    assert (
        f"eye_angle_analysis.v7 sealed eye-geometry source analysis/eye_geometry_runs/{RUN_NAME} "
        "is missing from the archive."
    ) in (refused.reason or "")


def _rewrite_v7_consistently(source: Path, ellipse_source: dict[str, Any]) -> None:
    """Rewrite ellipse_source and the algorithm contract rebuilt from it, so the
    run's own manifest checks still pass."""

    run = zarr.open_group(str(source), mode="r", use_consolidated=False)["analysis/eye_angle_runs/eye_v7"]
    attrs = dict(run.attrs)
    attrs["eye_angle_source_contracts"] = {**attrs["eye_angle_source_contracts"], "ellipse_source": ellipse_source}
    attrs["eye_angle_algorithm_contract"] = tv7.eye_writer.expected_eye_angle_algorithm_contract_from_run_attrs(attrs)
    assert tv7.eye_writer.validate_eye_angle_persisted_contract_manifests(attrs) == ()
    tv7._rewrite_run_attrs(
        source,
        "eye_v7",
        {name: attrs[name] for name in ("eye_angle_source_contracts", "eye_angle_algorithm_contract")},
    )


def test_runtime_verification_refuses_a_consistently_rewritten_v7_ellipse_source(
    tmp_path: Path, monkeypatch
) -> None:
    source = _v7_from_imported_run(tmp_path, monkeypatch)
    original = _sealed_ellipse_source(source)
    custom = {"kind": "custom", "factory": CUSTOM_SPEC}
    custom_admission = {
        **original["admission"],
        "pixel_provider_standard_required": False,
        "allow_custom_eye_geometry_pixel_provider": True,
    }

    # (a) ellipse_source and the algorithm contract say "custom provider"; the
    # sealed authority still says the verified reader.
    _rewrite_v7_consistently(source, {**original, "pixel_provider": custom, "admission": custom_admission})
    refused = tv7._verify_v7(source)
    assert refused.available is False
    assert "differs from its sealed eye-geometry run authority in ['pixel_provider']" in (refused.reason or "")

    # (b) The sealed authority rewritten too (self-digest re-signed): it no
    # longer matches the live eye-geometry run.
    authority = {k: v for k, v in original["source_authority"].items() if k != "record_sha256"}
    authority["pixel_provider"] = custom
    authority["record_sha256"] = canonical_json_sha256(authority)
    _rewrite_v7_consistently(
        source,
        {**original, "pixel_provider": custom, "admission": custom_admission, "source_authority": authority},
    )
    refused = tv7._verify_v7(source)
    assert refused.available is False
    assert "is not current against the archive" in (refused.reason or "")
    assert "authority_stale" in (refused.reason or "")

    # (c) The pixel-verification status rewritten in ellipse_source alone.
    _rewrite_v7_consistently(
        source,
        {
            **original,
            "pixels_verified": False,
            "candidate_status": "pixels_unverified_candidate",
            "admission": {
                **original["admission"],
                "pixels_verified_required": False,
                "allow_unverified_eye_geometry_pixels": True,
            },
        },
    )
    refused = tv7._verify_v7(source)
    assert refused.available is False
    assert "['candidate_status', 'pixels_verified']" in (refused.reason or "")

    # Restored, it verifies again.
    _rewrite_v7_consistently(source, original)
    assert tv7._verify_v7(source).available is True


def test_runtime_verification_of_v7_reads_no_eye_geometry_array_data(tmp_path: Path, monkeypatch) -> None:
    """Every chunk/shard file of the imported eye-geometry run is emptied, so
    any array read fails (checked for every array); runtime verification of
    the v7 run still passes, and no content hash or scope trace is run."""

    source = _v7_from_imported_run(tmp_path, monkeypatch)
    emptied = 0
    for path in sorted(_run_dir(source).rglob("*")):
        if path.is_file() and path.name != "zarr.json":
            path.write_bytes(b"")
            emptied += 1
    assert emptied > 0
    live = zarr.open_group(str(source), mode="r")
    run = live[eye_geometry_run_path(RUN_NAME)]
    array_paths = contract.EYE_GEOMETRY_ARRAY_PATHS
    for relative in array_paths:
        with pytest.raises(Exception):
            np.asarray(run[relative][...])
    counts = _counting(monkeypatch)
    verified = tv7._verify_v7(source)
    assert verified.available is True, verified.reason
    assert counts == {"validate_eye_geometry_run": 1, "trace_pixel_digest_scopes": 0, "array_payload_sha256": 0}


def test_runtime_verification_does_not_catch_corrupted_eye_geometry_bytes_but_validate_does(
    tmp_path: Path, monkeypatch
) -> None:
    """The pinned limit of the metadata-level check: array bytes changed after
    sealing pass v7 runtime verification; the full eye-geometry validate
    refuses them."""

    source = _v7_from_imported_run(tmp_path, monkeypatch)
    writable = zarr.open_group(str(source), mode="a", use_consolidated=False)
    params = writable[f"{eye_geometry_run_path(RUN_NAME)}/components/eye_left/weight_sum"]
    values = np.asarray(params[...])
    values[0] = values[0] + 1.0 if np.isfinite(values[0]) else 1.0
    params[...] = values

    assert tv7._verify_v7(source).available is True
    live = zarr.open_group(str(source), mode="r")
    assert validate_eye_geometry_run(live, RUN_NAME, verify_payload=False) == ()
    assert "manifest_stale" in {issue.code for issue in validate_eye_geometry_run(live, RUN_NAME)}
    assert producer.main(["validate", str(source), "--run-name", RUN_NAME, "--json"]) == 1


def test_runtime_verification_refuses_a_manifest_attr_tampered_without_its_digest(
    tmp_path: Path, monkeypatch
) -> None:
    source = _v7_from_imported_run(tmp_path, monkeypatch)
    writable = zarr.open_group(str(source), mode="a", use_consolidated=False)
    run = writable[eye_geometry_run_path(RUN_NAME)]
    manifest = dict(run.attrs[contract.EYE_GEOMETRY_MANIFEST_ATTR])
    manifest["owner_uuid"] = "f" * 32
    run.attrs[contract.EYE_GEOMETRY_MANIFEST_ATTR] = manifest
    zarr.consolidate_metadata(str(source))

    live = zarr.open_group(str(source), mode="r")
    assert "manifest_digest_mismatch" in {
        issue.code for issue in validate_eye_geometry_run(live, RUN_NAME, verify_payload=False)
    }
    refused = tv7._verify_v7(source)
    assert refused.available is False
    assert (
        f"sealed eye-geometry source analysis/eye_geometry_runs/{RUN_NAME} is not current against "
        "the archive: Sealed eye-geometry run authority is not current: authority_source_invalid."
    ) in (refused.reason or "")
