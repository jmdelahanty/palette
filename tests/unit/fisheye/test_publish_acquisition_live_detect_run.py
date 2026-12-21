"""Plan-first publication of a canonical detect run from the live crop ledger."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.shared.acquisition_realtime_products import write_realtime_products_record
from fisheye.shared.acquisition_video_streams import (
    write_acquisition_video_stream_inventory,
)
from fisheye.shared.zarr.canonical_detection_manifest import (
    CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_ID,
    require_active_coordinate_canonical_detection,
    validate_canonical_detection_run_manifest,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.utils import publish_acquisition_live_detect_run as live


RECORDING = "source_recording_live_publication_fixture"
CAMERA = "2010093"
WIDTH = 640
HEIGHT = 480
ENGINE = "e" * 64
WEIGHTS = "f" * 64
ONNX = "d" * 64
RUN_ID = "detect_acquisition_live_fixture"

# (detection xywh or None for a failed crop, confidence)
ROWS = (
    ((100.0, 120.0, 20.0, 30.0), 0.81),
    ((102.0, 121.0, 20.0, 30.0), 0.83),
    (None, 0.0),
    ((104.0, 122.0, 22.0, 28.0), 0.77),
    ((106.0, 123.0, 22.0, 28.0), 0.79),
    ((108.0, 124.0, 22.0, 28.0), 0.80),
)

_HEADER = (
    "recording_frame_id,local_frame_id,camera_frame_id,has_detection,blank_frame,"
    "detection_confidence,crop_x,crop_y,crop_w,crop_h,detection_x,detection_y,"
    "detection_w,detection_h,crop_video_frame_index,crop_state,crop_rect_valid,"
    "crop_rect_coordinate_space,crop_rect_layout,crop_rect_semantics,"
    "detection_rect_valid,detection_rect_coordinate_space,detection_rect_layout,"
    "detection_rect_semantics,detection_source,selection_policy,"
    "session_crop_video_frame_index\n"
)


def _csv(rows) -> str:
    lines = [_HEADER]
    for index, (box, confidence) in enumerate(rows):
        frame_id = index + 1
        if box is None:
            lines.append(
                f"{frame_id},{10 + index},{10 + index},0,1,0,0,0,0,0,0,0,0,0,{index},"
                "blank_no_detection,0,full_frame_pixels,xywh_top_left,"
                "actual_clamped_source_roi,0,full_frame_pixels,xywh_top_left,"
                "selected_postprocessed_model_detection,none,"
                f"largest_detection_by_confidence,{index}\n"
            )
            continue
        x, y, w, h = box
        cx = max(0, int(x + w / 2) - 192)
        cy = max(0, int(y + h / 2) - 192)
        lines.append(
            f"{frame_id},{10 + index},{10 + index},1,0,{confidence},{cx},{cy},384,384,"
            f"{x},{y},{w},{h},{index},detected_crop,1,full_frame_pixels,xywh_top_left,"
            "actual_clamped_source_roi,1,full_frame_pixels,xywh_top_left,"
            "selected_postprocessed_model_detection,model,"
            f"largest_detection_by_confidence,{index}\n"
        )
    return "".join(lines)


def _realtime_sha256(record: dict) -> str:
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _realtime_record(
    *, n_frames: int, camera: str = CAMERA, backend: str = "tensorrt"
) -> dict:
    model = {
        "models_key_kind": "detect",
        "schema": "detect_model_v1",
        "schemas_tried": ["detect_model_v1"],
        "model_id": "detect_fixture_int8",
        "engine_path": "/rig/detect_fixture_int8.engine",
        "engine_sha256": ENGINE,
        "engine_bytes": 1234,
        "weights_sha256": WEIGHTS,
        "onnx_sha256": ONNX,
        "gpu_id": 0,
        "backend": backend,
        "engine_manifest": {"precision": "int8", "engine_sha256_matches": True},
    }
    record = {
        "schema_id": "palette.acquisition_realtime_products",
        "schema_version": 1,
        "camera_id": camera,
        "declared": True,
        "producer_schema": {
            "schema_id": "orange.recording_realtime_products",
            "schema_version": 1,
        },
        "products": {
            "detections": {
                "status": "present",
                "files": [],
                "line_schema": {"schema_id": "orange.yolo_event", "schema_version": 3},
                "frame_identity_key": "frame.recording_frame_id",
                "row_count": n_frames,
                "first_recording_frame_id": 1,
                "last_recording_frame_id": n_frames,
                "model_ref": {
                    "enabled": True,
                    "engine_sha256": ENGINE,
                    "weights_sha256": WEIGHTS,
                    "model_id": "detect_fixture_int8",
                },
                "model": model,
            },
            "pose": {"status": "absent", "files": []},
        },
        "crop_files": [],
        "acquisition_files": [],
    }
    record["record_sha256"] = _realtime_sha256(record)
    return record


def _store(
    tmp_path: Path,
    *,
    rows=ROWS,
    camera_frames: int | None = None,
    realtime_camera: str = CAMERA,
    realtime_backend: str = "tensorrt",
) -> dict[str, object]:
    recording_dir = tmp_path / "recording"
    crop_dir = recording_dir / "cams" / "acquisition"
    crop_dir.mkdir(parents=True)
    video = crop_dir / f"Cam{CAMERA}_crop.mp4"
    video.write_bytes(b"crop video bytes")
    metadata = crop_dir / f"Cam{CAMERA}_crop_meta.csv"
    metadata.write_text(_csv(rows), encoding="utf-8")
    manifest = {
        "camera_id": CAMERA,
        "video_streams": {
            "schema_id": "orange_runtime_video_streams_v1",
            "frame_clock": "recording_frame_id",
            "streams": {
                "crop": {
                    "output_kind": "crop",
                    "camera_id": CAMERA,
                    "stream_id": f"{CAMERA}_crop",
                    "video": str(video.relative_to(recording_dir)),
                    "metadata": str(metadata.relative_to(recording_dir)),
                    "frame_clock": "recording_frame_id",
                    "video_pixel_coordinate_space": "crop_frame_pixels",
                    "source_geometry_coordinate_space": "full_frame_pixels",
                    "frame_count": len(rows),
                    "width": 384,
                    "height": 384,
                }
            },
        },
    }
    archive = recording_dir / "zarr" / "recording_analysis.zarr"
    root = zarr.open_group(str(archive), mode="w", zarr_format=3)
    root.attrs.update({"recording_id": RECORDING, "camera_id": CAMERA})
    write_acquisition_video_stream_inventory(
        root, recording_dir, manifest, imported_at_utc="2026-12-01T12:00:00+00:00"
    )
    n_frames = len(rows) if camera_frames is None else camera_frames
    frame_record = {
        "schema_id": "palette.acquisition_camera_frame",
        "schema_version": 2,
        "recording_id": RECORDING,
        "camera_id": CAMERA,
        "width_px": WIDTH,
        "height_px": HEIGHT,
        "source_total_frames": n_frames,
        "frame_count": n_frames,
        "canonicalization": "canonical_json_sort_keys_v1",
    }
    frames = root.require_group(f"analysis/acquisition_camera_frames/{CAMERA}")
    frames.attrs.update(
        {
            "acquisition_camera_frame": frame_record,
            "acquisition_camera_frame_sha256": canonical_json_sha256(frame_record),
        }
    )
    raw = root.require_group("raw_video")
    raw.attrs["acquisition_authority_publication_status"] = {
        "status": "published_canonical_v1",
        "authority_path": f"analysis/acquisition_camera_frames/{CAMERA}",
    }
    record = _realtime_record(
        n_frames=len(rows), camera=realtime_camera, backend=realtime_backend
    )
    write_realtime_products_record(root, record)
    stream = zarr.open_group(
        str(archive), mode="r", use_consolidated=False
    )["analysis/acquisition_video_streams/streams/crop"]
    return {
        "archive": archive,
        "ledger_sha256": stream.attrs["canonical_ledger_record_sha256"],
        "ledger_run": stream.attrs["canonical_ledger_run"],
        "realtime_sha256": record["record_sha256"],
        "frame_record_sha256": canonical_json_sha256(frame_record),
    }


def _tree_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


def _plan(store, tmp_path: Path, **kwargs):
    result_json = tmp_path / "results" / "plan.json"
    argv = [
        "--analysis-zarr",
        str(store["archive"]),
        "--recording-identity",
        kwargs.pop("recording_identity", RECORDING),
        "--ledger-record-sha256",
        kwargs.pop("ledger_sha256", store["ledger_sha256"]),
        "--realtime-products-record-sha256",
        kwargs.pop("realtime_sha256", store["realtime_sha256"]),
        "--run-id",
        kwargs.pop("run_id", RUN_ID),
        "--scratch-root",
        str(tmp_path / "scratch"),
        "--result-json",
        str(result_json),
        *kwargs.pop("extra", []),
    ]
    assert not kwargs
    code = live.main(argv)
    return code, json.loads(result_json.read_text(encoding="utf-8"))


def test_plan_mode_is_read_only_and_reports_the_binding(tmp_path: Path) -> None:
    store = _store(tmp_path)
    before = _tree_digest(store["archive"])
    code, result = _plan(store, tmp_path)
    assert code == 0
    assert _tree_digest(store["archive"]) == before
    assert not (tmp_path / "scratch").exists()
    assert result["mode"] == "plan"
    assert result["status"] == "ready"
    assert result["refusals"] == []
    assert result["detection_rows"] == 5
    assert result["failed_crop_frame_count"] == 1
    assert result["n_frames"] == 6
    assert result["model_artifact"]["sha256"] == ENGINE
    assert result["model_artifact"]["weights_sha256"] == WEIGHTS
    assert result["model_artifact"]["onnx_sha256"] == ONNX
    assert result["publication_mode"] == "selector_ineligible"
    assert result["registry_updated"] is False
    assert result["metadata_read_mode"] == "direct_unconsolidated"


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"ledger_sha256": "0" * 64}, "ledger_record_digest_mismatch"),
        ({"realtime_sha256": "0" * 64}, "realtime_products_digest_mismatch"),
        ({"recording_identity": "other"}, "recording_identity_mismatch"),
    ],
)
def test_plan_refuses_mismatched_inputs(tmp_path: Path, kwargs, code) -> None:
    store = _store(tmp_path)
    exit_code, result = _plan(store, tmp_path, **kwargs)
    assert exit_code == 2
    assert result["status"] == "refused"
    assert [item["code"] for item in result["refusals"]] == [code]


def test_plan_refuses_a_stale_ledger_record(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run = zarr.open_group(
        str(store["archive"]), mode="a", use_consolidated=False
    )[
        "analysis/acquisition_video_streams/streams/crop/ledger_runs/"
        + str(store["ledger_run"])
    ]
    record = dict(run.attrs["record"])
    record["row_count"] = 999
    run.attrs["record"] = record
    _code, result = _plan(store, tmp_path)
    assert [item["code"] for item in result["refusals"]] == ["ledger_record_stale"]


def test_plan_refuses_extent_and_camera_mismatch(tmp_path: Path) -> None:
    store = _store(tmp_path / "extent", camera_frames=7)
    _code, result = _plan(store, tmp_path / "extent")
    assert [item["code"] for item in result["refusals"]] == [
        "ledger_row_count_mismatch"
    ]
    store = _store(tmp_path / "camera", realtime_camera="2010094")
    _code, result = _plan(store, tmp_path / "camera")
    assert [item["code"] for item in result["refusals"]] == ["camera_mismatch"]
    store = _store(tmp_path / "backend", realtime_backend="onnxruntime")
    _code, result = _plan(store, tmp_path / "backend")
    assert [item["code"] for item in result["refusals"]] == [
        "model_backend_unsupported"
    ]


def test_apply_publishes_selector_ineligible_canonical_run(tmp_path: Path) -> None:
    store = _store(tmp_path)
    code, result = _plan(store, tmp_path, extra=["--apply"])
    assert code == 0, result
    assert result["status"] == "complete"
    assert result["publication"]["selector_eligible"] is False
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=True)
    family = root["detect_runs"]
    assert family.attrs.get("latest") is None
    run = family[RUN_ID]
    manifest = run.attrs["run_manifest"]
    assert validate_canonical_detection_run_manifest(manifest) == ()
    payload = manifest["payload"]
    assert payload["source_evidence_kind"] == "acquisition_live_detection"
    evidence = payload["source_evidence"]
    assert evidence["schema_id"] == CANONICAL_DETECTION_ACQUISITION_LIVE_SOURCE_SCHEMA_ID
    assert evidence["model_artifact"]["sha256"] == ENGINE
    assert evidence["acquisition_crop_ledger"]["record_sha256"] == store["ledger_sha256"]
    assert evidence["realtime_products"]["record_sha256"] == store["realtime_sha256"]
    assert evidence["source_frame_authority"]["record_sha256"] == (
        store["frame_record_sha256"]
    )
    assert evidence["coordinate_convention"]["correction_applied"] == "none"
    assert evidence["row_selection"]["failed_crop_frame_count"] == 1
    assert payload["publication"]["stage_selector_eligible"] is False
    np.testing.assert_array_equal(run["instances/frame_indices"][:], [0, 1, 3, 4, 5])
    with pytest.raises(ValueError, match="not the latest selector"):
        require_active_coordinate_canonical_detection(
            root, group_path=f"detect_runs/{RUN_ID}"
        )


def test_apply_activate_selects_the_run_when_no_detection_is_active(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    code, result = _plan(store, tmp_path, extra=["--apply", "--activate"])
    assert code == 0, result
    assert result["publication"]["selector_eligible"] is True
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=True)
    manifest = require_active_coordinate_canonical_detection(
        root,
        group_path=f"detect_runs/{RUN_ID}",
        expected_manifest_digest=result["publication"]["run_manifest_digest"],
    )
    assert manifest["payload"]["source_evidence_kind"] == "acquisition_live_detection"


def test_activation_is_refused_beside_an_active_detection_family(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    code, first = _plan(store, tmp_path, extra=["--apply", "--activate"])
    assert code == 0, first
    before = _tree_digest(store["archive"])
    code, result = _plan(
        store,
        tmp_path,
        run_id="detect_acquisition_live_second",
        extra=["--apply", "--activate"],
    )
    assert code == 2
    assert [item["code"] for item in result["refusals"]] == ["active_detection_family"]
    assert _tree_digest(store["archive"]) == before

    # Selector-ineligible beside the active run is allowed and leaves it active.
    code, beside = _plan(
        store,
        tmp_path,
        run_id="detect_acquisition_live_beside",
        extra=["--apply"],
    )
    assert code == 0, beside
    assert beside["publication_mode"] == "selector_ineligible_beside_active"
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=True)
    assert root["detect_runs"].attrs["latest"] == RUN_ID


def test_apply_refuses_an_existing_run_id(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert _plan(store, tmp_path, extra=["--apply"])[0] == 0
    code, result = _plan(store, tmp_path, extra=["--apply"])
    assert code == 2
    assert [item["code"] for item in result["refusals"]] == ["run_id_exists"]


def test_all_blank_ledger_publishes_a_valid_empty_run(tmp_path: Path) -> None:
    store = _store(tmp_path, rows=((None, 0.0), (None, 0.0)))
    code, result = _plan(store, tmp_path, extra=["--apply"])
    assert code == 0, result
    assert result["detection_rows"] == 0
    assert result["failed_crop_frame_count"] == 2
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=True)
    assert root[f"detect_runs/{RUN_ID}/instances/frame_indices"].shape == (0,)


def test_result_json_inside_the_archive_is_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(SystemExit):
        live.main(
            [
                "--analysis-zarr",
                str(store["archive"]),
                "--recording-identity",
                RECORDING,
                "--ledger-record-sha256",
                str(store["ledger_sha256"]),
                "--realtime-products-record-sha256",
                str(store["realtime_sha256"]),
                "--run-id",
                RUN_ID,
                "--scratch-root",
                str(tmp_path / "scratch"),
                "--result-json",
                str(Path(store["archive"]) / "plan.json"),
            ]
        )


def test_registry_writes_are_reported_disabled_by_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PALETTE_DISABLE_REGISTRY_WRITES", "1")
    store = _store(tmp_path)
    _code, result = _plan(store, tmp_path)
    assert result["registry_writes_disabled"] is True
    assert result["registry_updated"] is False


def test_tampered_live_evidence_fails_manifest_validation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert _plan(store, tmp_path, extra=["--apply"])[0] == 0
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=False)
    manifest = copy.deepcopy(dict(root[f"detect_runs/{RUN_ID}"].attrs["run_manifest"]))
    evidence = manifest["payload"]["source_evidence"]
    evidence["coordinate_convention"]["correction_applied"] = "offline_offset"
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    assert validate_canonical_detection_run_manifest(manifest)
    manifest = copy.deepcopy(dict(root[f"detect_runs/{RUN_ID}"].attrs["run_manifest"]))
    manifest["payload"]["source_evidence"]["row_selection"]["failed_crop_frame_count"] = 0
    manifest["payload_digest"] = canonical_json_sha256(manifest["payload"])
    assert any(
        "failed_crop_frame_count" in error
        for error in validate_canonical_detection_run_manifest(manifest)
    )


def test_kind_switching_readers_have_a_decided_answer_for_live_runs(
    tmp_path: Path,
) -> None:
    from fisheye.shared import subject_position_detection_source as source
    from fisheye.shared.zarr.canonical_detection_activation import (
        canonical_detection_lineage_equivalent_runs,
    )
    from fisheye.utils.finalize_crimson_canonical_v3_companion import (
        _require_equal_contract,
    )

    store = _store(tmp_path)
    code, result = _plan(store, tmp_path, extra=["--apply", "--activate"])
    assert code == 0, result
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=False)
    manifest = dict(root[f"detect_runs/{RUN_ID}"].attrs["run_manifest"])

    # Subject position accepts the live kind exactly like a native run.
    kind, _evidence = source._require_manifest_binding(  # noqa: SLF001
        manifest, run_path=f"detect_runs/{RUN_ID}"
    )
    assert kind == "acquisition_live_detection"
    # A live run is never a legacy-conversion successor.
    assert canonical_detection_lineage_equivalent_runs(
        store["archive"], RUN_ID
    ) == frozenset({RUN_ID})
    # The crimson benchmark companion stays native-only.
    with pytest.raises(ValueError, match="native detection evidence"):
        _require_equal_contract({**manifest, "schema_version": 2}, manifest)


def test_activation_guard_also_holds_under_the_publication_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    assert _plan(store, tmp_path, extra=["--apply", "--activate"])[0] == 0
    # Simulate a race: the plan saw no active family, but one exists at publish.
    monkeypatch.setattr(
        live,
        "inspect_detect_family",
        lambda _root: {"present": True, "runs": [RUN_ID], "active_attrs": {}, "active": False},
    )
    code, result = _plan(
        store,
        tmp_path,
        run_id="detect_acquisition_live_race",
        extra=["--apply", "--activate"],
    )
    assert code == 2
    assert [item["code"] for item in result["refusals"]] == ["active_detection_family"]
    root = zarr.open_group(str(store["archive"]), mode="r", use_consolidated=False)
    assert "detect_acquisition_live_race" not in root["detect_runs"]
    assert root["detect_runs"].attrs["latest"] == RUN_ID


def test_unpatched_downstream_chain_consumes_the_live_run(tmp_path: Path) -> None:
    """Publish + activate, then detect quality, refinement and finalization."""

    from fisheye.refinement.detect_quality_collection import (
        run_collection_detect_quality,
    )
    from fisheye.refinement.refine_detect import create_refined_run
    from fisheye.utils.finalize_recording_refined_detection_v1 import (
        finalize_recording_refined_detection_v1,
    )

    store = _store(tmp_path)
    root = zarr.open_group(str(store["archive"]), mode="a", use_consolidated=False)
    root.attrs["experiment_setup"] = {"setup_type": "single_dish", "total_expected_fish": 1}
    # Real intake stores carry the source-video extent on the root.
    root.attrs["source_video_metadata"] = {"width": WIDTH, "height": HEIGHT}
    code, result = _plan(store, tmp_path, extra=["--apply", "--activate"])
    assert code == 0, result
    digest = result["publication"]["run_manifest_digest"]
    archive = Path(store["archive"])
    source = f"detect_runs/{RUN_ID}"

    run_collection_detect_quality(
        zarr_path=archive,
        source_group_path=source,
        output_run="quality_live",
        jump_threshold=100,
        threshold_mode="pixels",
        shard_rows=4,
        row_chunk_rows=2,
        frame_chunk_rows=2,
        work_dir=tmp_path / "quality_traces",
        apply=True,
        require_active_canonical_source=True,
        expected_source_manifest_digest=digest,
    )
    quality = zarr.open_group(str(archive), mode="r", use_consolidated=False)[
        "detect_quality_runs/quality_live"
    ]
    np.testing.assert_array_equal(
        quality["instance_key"][:],
        zarr.open_group(str(archive), mode="r", use_consolidated=False)[
            f"{source}/instances/instance_key"
        ][:],
    )

    create_refined_run(
        str(archive),
        detect_run=RUN_ID,
        quality_group_path="detect_quality_runs/quality_live",
        refined_run_name="refined_working",
        registered_gate_requirement="off",
        require_active_canonical_source=True,
        expected_source_manifest_digest=digest,
        stage_selector_eligible=False,
    )
    scratch = tmp_path / "finalize_scratch"
    scratch.mkdir()
    final = finalize_recording_refined_detection_v1(
        analysis_zarr=archive,
        canonical_detect_run=RUN_ID,
        working_refined_run="refined_working",
        output_run="refined_final",
        recording_identity=RECORDING,
        registered_gate_requirement="off",
        registered_gate_run=None,
        selection_policy_id="manual_review_only_v1",
        scratch_root=scratch,
        require_active_canonical_source=True,
        expected_source_manifest_digest=digest,
    )
    assert final["status"] == "complete"
    assert final["raw_detection_unchanged"] is True
