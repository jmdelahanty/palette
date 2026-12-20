"""Realtime boxes in the recording's Zarr become an unreviewed run on a base."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from fisheye.shared import acquisition_realtime_products as realtime_products
from fisheye.shared.acquisition_video_streams import write_acquisition_video_stream_inventory
from fisheye.shared.zarr.detect_frame_decisions import (
    FRAME_REVIEW_CONTRACT_ATTR,
    FRAME_REVIEW_CONTRACT_ID,
)
from fisheye.shared.zarr.detection_frame_supervision import (
    build_detection_frame_supervision_plan,
)
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import import_refined_detect_boxes as box_import
from fisheye.utils import import_sampled_training_pynvvc as import_mod
from fisheye.utils import seed_refined_detect_from_realtime_ledger as seed

RECORDING_ID = "source_recording_0123abcd"
FRAME_HW = (400, 800)
SOURCE_FRAMES = [0, 3, 6, 9]  # every third frame of a ten-frame video

_HEADER = (
    "recording_frame_id,local_frame_id,camera_frame_id,timestamp,timestamp_sys,"
    "has_detection,blank_frame,detection_confidence,crop_x,crop_y,crop_w,crop_h,"
    "detection_x,detection_y,detection_w,detection_h,crop_video_frame_index,"
    "crop_state,crop_rect_valid,crop_rect_coordinate_space,crop_rect_layout,"
    "crop_rect_semantics,detection_rect_valid,detection_rect_coordinate_space,"
    "detection_rect_layout,detection_rect_semantics,detection_source,selection_policy,"
    "session_crop_video_frame_index\n"
)
# What the realtime detector logged on each frame: confidence and [x, y, w, h]
# in full-frame pixels, or None where it found nothing.
_DETECTIONS: dict[int, tuple[float, float, float, float, float] | None] = {
    0: (0.8, 100.0, 120.0, 20.0, 30.0),
    1: (0.9, 110.0, 120.0, 20.0, 30.0),
    2: (0.9, 120.0, 120.0, 20.0, 30.0),
    3: None,
    4: (0.9, 140.0, 120.0, 20.0, 30.0),
    5: (0.9, 150.0, 120.0, 20.0, 30.0),
    6: (0.9, 790.0, 10.0, 20.0, 20.0),  # runs 10 px past the right edge
    7: (0.9, 170.0, 120.0, 20.0, 30.0),
    8: (0.9, 180.0, 120.0, 20.0, 30.0),
    9: (0.7, 400.0, 200.0, 40.0, 10.0),
}


class _Reader:
    def __init__(self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0) -> None:
        self.source_height, self.source_width = FRAME_HW

    def iter_frames(self):
        for index in range(10):
            yield torch.full(FRAME_HW, index, dtype=torch.uint8)

    def close(self) -> None:
        pass


def _published_base(folder: Path, monkeypatch) -> Path:
    """A base built by the real importer, then marked published."""

    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "full.mp4"
    video.write_bytes(b"placeholder")
    config = folder / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  downsampled:\n    size: [20, 20]\n"
        "    recipe: rig_detector_letterbox_v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    zarr_path = folder / "recording_training.zarr"
    import_mod.import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=zarr_path,
        source_frame_count=10,
        frame_step=3,
        config_path=config,
        require_cuda=False,
        reader_factory=_Reader,
        allow_unproven_recipe=True,
    )
    root = zarr.open_group(str(zarr_path), mode="r+", use_consolidated=False)
    root.attrs.update(
        {
            "recording_id": RECORDING_ID,
            "training_artifact_status": "awaiting_detection_review",
            "stage_selector_eligible": False,
            "registry_activation": "deferred",
            "sampled_training_base_publication": {"publication_status": "complete"},
        }
    )
    return zarr_path


def _crop_meta_text(frames: int = 10, *, layout: str = "xywh_top_left") -> str:
    lines = [_HEADER]
    for frame in range(frames):
        detection = _DETECTIONS[frame]
        tail = f"full_frame_pixels,{layout},selected_postprocessed_model_detection"
        if detection is None:
            lines.append(
                f"{frame + 1},{frame},{frame},0,0,0,1,0,0,0,0,0,0,0,0,0,{frame},"
                "blank_no_detection,0,full_frame_pixels,xywh_top_left,"
                f"actual_clamped_source_roi,0,{tail},none,largest,{frame}\n"
            )
            continue
        confidence, x, y, w, h = detection
        lines.append(
            f"{frame + 1},{frame},{frame},0,0,1,0,{confidence},5,6,384,384,"
            f"{x},{y},{w},{h},{frame},detected_crop,1,full_frame_pixels,"
            f"xywh_top_left,actual_clamped_source_roi,1,{tail},model,largest,{frame}\n"
        )
    return "".join(lines)


def _realtime_record(**model: object) -> dict[str, object]:
    record: dict[str, object] = {
        "schema_id": realtime_products.RECORD_SCHEMA_ID,
        "schema_version": realtime_products.RECORD_SCHEMA_VERSION,
        "camera_id": "2010093",
        "products": {
            "detections": {
                "status": "present",
                "model": {
                    "model_id": "detect_v004",
                    "engine_sha256": "e" * 64,
                    "weights_sha256": "f" * 64,
                    "backend": "tensorrt",
                    **model,
                },
            }
        },
    }
    record["record_sha256"] = realtime_products._canonical_sha256(record)
    return record


def _recording_zarr(
    folder: Path,
    *,
    frames: int = 10,
    layout: str = "xywh_top_left",
    recording_id: str = RECORDING_ID,
    frame_hw: tuple[int, int] = FRAME_HW,
    record: dict[str, object] | None = None,
    with_record: bool = True,
) -> Path:
    """An analysis Zarr whose crop ledger was written by the real intake code."""

    recording_dir = folder / "recording"
    crop_dir = recording_dir / "derived" / "external_crop_recorder"
    crop_dir.mkdir(parents=True)
    (crop_dir / "crop.mp4").write_bytes(b"immutable crop video")
    (crop_dir / "crop_meta.csv").write_text(
        _crop_meta_text(frames, layout=layout), encoding="utf-8"
    )
    manifest: dict[str, object] = {
        "camera_id": "2010093",
        "video_streams": {
            "schema_id": "orange_runtime_video_streams_v1",
            "frame_clock": "recording_frame_id",
            "streams": {
                "crop": {
                    "output_kind": "crop",
                    "camera_id": "2010093",
                    "stream_id": "2010093_crop",
                    "video": "derived/external_crop_recorder/crop.mp4",
                    "metadata": "derived/external_crop_recorder/crop_meta.csv",
                    "frame_clock": "recording_frame_id",
                    "video_pixel_coordinate_space": "crop_frame_pixels",
                    "source_geometry_coordinate_space": "full_frame_pixels",
                    "frame_count": frames,
                    "width": 384,
                    "height": 384,
                }
            },
        },
    }
    (recording_dir / "recording_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    zarr_path = folder / "recording_analysis.zarr"
    root = zarr.open_group(str(zarr_path), mode="w", zarr_format=3)
    root.attrs.update(
        {
            "recording_id": recording_id,
            "source_video_metadata": {"height": frame_hw[0], "width": frame_hw[1]},
        }
    )
    write_acquisition_video_stream_inventory(
        root, recording_dir, manifest, imported_at_utc="2026-11-05T23:09:04+00:00"
    )
    if with_record:
        realtime_products.write_realtime_products_record(
            root, record if record is not None else _realtime_record()
        )
    return zarr_path


def _pair(tmp_path: Path, monkeypatch, **recording: object) -> tuple[Path, Path]:
    folder = tmp_path / "zarr"
    return _published_base(folder, monkeypatch), _recording_zarr(folder, **recording)


def _tree(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def test_dry_run_reports_the_boxes_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    training, analysis = _pair(tmp_path, monkeypatch)
    before = _tree(training), _tree(analysis)

    report = seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed")

    assert report["status"] == "would_write"
    # The recording's Zarr beside the base is found without being named.
    assert report["analysis_zarr_path"] == str(analysis.resolve())
    assert (report["boxes"], report["frames"]) == (2, 4)
    assert report["frames_without_box"] == {
        "frame_not_in_ledger": 0,
        "no_realtime_detection": 1,
        "box_leaves_camera_frame": 1,
    }
    assert report["detector"]["model_id"] == "detect_v004"
    assert (_tree(training), _tree(analysis)) == before


def test_realtime_boxes_arrive_with_their_confidence_as_an_unreviewed_run(
    tmp_path: Path, monkeypatch
) -> None:
    training, analysis = _pair(tmp_path, monkeypatch)
    recording_before = _tree(analysis)

    report = seed.seed_refined_detect_from_realtime_ledger(
        training, analysis_zarr=analysis, run_name="refined_seed", apply=True
    )

    assert report["status"] == "written"
    root = zarr.open_group(str(training), mode="r", use_consolidated=False)
    parent = root["refined_detect_runs"]
    run = parent["refined_seed"]
    instances = run["instances"]
    # Source frames 0 and 9 are stored rows 0 and 3. Frame 3 had no detection
    # and frame 6's box leaves the frame, so neither gets a box.
    assert instances["frame_indices"][:].tolist() == [0, 3]
    np.testing.assert_allclose(
        instances["bbox_norm_coords"][:],
        [
            [110.0 / 800.0, 135.0 / 400.0, 20.0 / 800.0, 30.0 / 400.0],
            [420.0 / 800.0, 205.0 / 400.0, 40.0 / 800.0, 10.0 / 400.0],
        ],
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        instances["confidence_scores"][:], [0.8, 0.7], rtol=0, atol=1e-6
    )
    keys = instances["instance_key"][:]
    assert np.unique(keys).shape[0] == 2 and not np.any(keys == 0)
    assert instances["manual_edit_flags"][:].tolist() == [False, False]
    assert instances["source_detect_row_index"][:].tolist() == [-1, -1]
    reasons = [bytes(row).rstrip(b"\x00").decode() for row in instances["reason_bytes"][:]]
    assert reasons == ["realtime_ledger_seed_unreviewed"] * 2
    assert instances.attrs["bbox_norm_reference_space"] == "source_image"
    assert instances.attrs["bbox_norm_reference_width"] == 800
    assert instances.attrs["bbox_norm_reference_height"] == 400

    # A complete candidate that no selector points at, with no review claimed.
    assert run.attrs[RUN_COMPLETION_STATUS_ATTR] == RUN_STATUS_COMPLETE
    assert run.attrs["stage_selector_eligible"] is False
    for selector in ("latest", "latest_complete", "authoritative_run"):
        assert selector not in parent.attrs
    assert "detect_review_status" not in run.attrs
    assert FRAME_REVIEW_CONTRACT_ATTR not in run.attrs
    assert "detect_frame_decision_runs" not in root
    assert root.attrs["training_artifact_status"] == "awaiting_detection_review"

    # The run says which ledger and which detector its boxes came from.
    recording = zarr.open_group(str(analysis), mode="r", use_consolidated=False)
    stream = recording["analysis/acquisition_video_streams/streams/crop"]
    record = run.attrs["source_realtime_detection_ledger"]
    assert record["ledger_run"] == stream.attrs["canonical_ledger_run"]
    assert record["ledger_record_sha256"] == stream.attrs["canonical_ledger_record_sha256"]
    assert record["recording_id"] == RECORDING_ID
    assert record["detection_rect_coordinate_space"] == ["full_frame_pixels"]
    assert record["detection_rect_layout"] == ["xywh_top_left"]
    assert record["detection_source"] == ["model"]
    assert record["detector"] == {
        "model_id": "detect_v004",
        "engine_sha256": "e" * 64,
        "weights_sha256": "f" * 64,
        "backend": "tensorrt",
        "realtime_products_record_sha256": _realtime_record()["record_sha256"],
    }
    assert record["box_count"] == 2
    assert record["frames_without_box"]["box_leaves_camera_frame"] == 1
    assert record["review_state"] == "unreviewed_candidate"
    artifacts = run.attrs["run_provenance"]["input_artifacts"]
    assert [item["role"] for item in artifacts] == ["acquisition_crop_ledger"]
    assert artifacts[0]["sha256"] == record["ledger_record_sha256"]

    assert _tree(analysis) == recording_before


def test_the_run_needs_review_before_training_can_use_it(tmp_path: Path, monkeypatch) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch)
    seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)

    # The labeling web app opens the candidate by name and stamps its contract.
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    session = backend.resolve_review_context(str(training), refined_run="refined_seed", include_all=True)
    assert session.review_axis == "frame_instances"
    assert session.total_frames == 4

    root = zarr.open_group(str(training), mode="r", use_consolidated=False)
    assert (
        root["refined_detect_runs/refined_seed"].attrs[FRAME_REVIEW_CONTRACT_ATTR]
        == FRAME_REVIEW_CONTRACT_ID
    )
    # Two frames have no box and no decision, so the training frame check refuses.
    with pytest.raises(ValueError):
        build_detection_frame_supervision_plan(
            root,
            bbox_path="refined_detect_runs/refined_seed/instances/bbox_norm_coords",
            frame_indices_path="refined_detect_runs/refined_seed/instances/frame_indices",
            n_frames=4,
        )


def test_a_base_frame_the_ledger_does_not_cover_gets_no_box(tmp_path: Path, monkeypatch) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch, frames=8)

    report = seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed")

    # Source frame 9 is past the ledger's last row.
    assert report["boxes"] == 1
    assert report["frames_without_box"] == {
        "frame_not_in_ledger": 1,
        "no_realtime_detection": 1,
        "box_leaves_camera_frame": 1,
    }


@pytest.mark.parametrize(
    ("recording", "reason"),
    [
        ({"recording_id": "source_recording_other"}, "but the training base is for"),
        ({"frame_hw": (400, 600)}, "full frame is 400x600"),
        ({"layout": "xyxy_corners"}, "not declared as xywh_top_left in full_frame_pixels"),
        ({"with_record": False}, "no realtime-products record"),
        ({"record": _realtime_record(model_id="")}, "does not identify the detector"),
        ({"record": _realtime_record(engine_sha256=None)}, "does not identify the detector"),
    ],
)
def test_a_recording_zarr_that_cannot_vouch_for_the_boxes_is_refused(
    tmp_path: Path, monkeypatch, recording: dict[str, object], reason: str
) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch, **recording)

    with pytest.raises(ValueError, match=reason):
        seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)
    assert "refined_detect_runs" not in zarr.open_group(str(training), mode="r", use_consolidated=False)


def test_a_recording_zarr_without_a_complete_ledger_is_refused(tmp_path: Path, monkeypatch) -> None:
    training, analysis = _pair(tmp_path, monkeypatch)
    recording = zarr.open_group(str(analysis), mode="r+", use_consolidated=False)
    stream = recording["analysis/acquisition_video_streams/streams/crop"]
    stream.attrs["canonical_ledger_status"] = "incomplete"

    with pytest.raises(ValueError, match="no complete canonical ledger"):
        seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)


@pytest.mark.parametrize(
    ("attrs", "reason"),
    [
        ({"sampled_training_base_publication": None}, "not a published sampled training base"),
        ({"stage_selector_eligible": True}, "not a selector-ineligible training candidate"),
    ],
)
def test_only_a_published_unaccepted_base_takes_realtime_boxes(
    tmp_path: Path, monkeypatch, attrs: dict[str, object], reason: str
) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch)
    root = zarr.open_group(str(training), mode="r+", use_consolidated=False)
    for name, value in attrs.items():
        if value is None:
            del root.attrs[name]
        else:
            root.attrs[name] = value

    with pytest.raises(ValueError, match=reason):
        seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)
    assert "refined_detect_runs" not in zarr.open_group(str(training), mode="r", use_consolidated=False)


def test_the_recording_zarr_must_be_named_when_the_folder_does_not_settle_it(
    tmp_path: Path, monkeypatch
) -> None:
    training, analysis = _pair(tmp_path, monkeypatch)
    zarr.open_group(str(analysis.parent / "other_analysis.zarr"), mode="w", zarr_format=3)

    with pytest.raises(ValueError, match="Expected exactly one"):
        seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed")
    report = seed.seed_refined_detect_from_realtime_ledger(
        training, analysis_zarr=analysis, run_name="refined_seed"
    )
    assert report["status"] == "would_write"


def test_an_existing_run_name_is_refused(tmp_path: Path, monkeypatch) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch)
    seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)

    with pytest.raises(ValueError, match="already exists"):
        seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)


def test_a_failed_write_leaves_no_partial_run(tmp_path: Path, monkeypatch) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch)

    def failing_writer(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(box_import, "write_curated_refined_detect_surfaces", failing_writer)
    with pytest.raises(RuntimeError, match="disk full"):
        seed.seed_refined_detect_from_realtime_ledger(training, run_name="refined_seed", apply=True)
    assert "refined_detect_runs" not in zarr.open_group(str(training), mode="r", use_consolidated=False)


def test_the_command_is_a_dry_run_unless_apply_is_given(tmp_path: Path, monkeypatch, capsys) -> None:
    training, _analysis = _pair(tmp_path, monkeypatch)

    assert seed.main([str(training), "--run-name", "refined_seed"]) == 0
    assert '"status": "would_write"' in capsys.readouterr().out
    assert seed.main([str(training), "--run-name", "refined_seed", "--apply"]) == 0
    assert '"status": "written"' in capsys.readouterr().out
