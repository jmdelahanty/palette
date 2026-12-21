"""A training store's detector run made from the rig's own realtime boxes."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pytest
import torch
import zarr

from fisheye.refinement import refine_detect
from fisheye.shared import acquisition_realtime_products as realtime_products
from fisheye.shared import atomic_run_publisher
from fisheye.shared.acquisition_video_streams import write_acquisition_video_stream_inventory
from fisheye.shared.zarr.sampled_training_detection_publication import (
    SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR,
    validate_sampled_training_detection_run,
)
from fisheye.utils import detect_from_realtime_ledger as tool
from fisheye.utils import import_sampled_training_pynvvc as import_mod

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


ARTIFACT = "detect_artifact_live_v1"
DETECT_RUN = "detect_live_v1"


@pytest.fixture
def scratch():
    """Node scratch that is not below /tmp, as on a cluster node."""

    try:
        path = Path(tempfile.mkdtemp(prefix="palette-realtime-detect-test-", dir="/var/tmp"))
    except OSError:
        pytest.skip("no writable local folder outside /tmp to stand in for node scratch")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _run(store: Path, scratch: Path, **changes) -> dict:
    arguments = dict(
        scratch_root=scratch, artifact_run_id=ARTIFACT, detect_run_id=DETECT_RUN,
        apply=True, argv=["test"],
    )
    arguments.update(changes)
    return tool.detect_from_realtime_ledger(store, **arguments)


def test_a_dry_run_reports_the_boxes_and_writes_nothing(tmp_path: Path, monkeypatch, scratch) -> None:
    store, recording = _pair(tmp_path, monkeypatch)
    before = (_tree(store), _tree(recording))

    result = _run(store, scratch, apply=False)

    assert result["mode"] == "dry_run"
    plan = result["plan"]
    # The store holds recording frames 0, 3, 6, 9. Frame 3 had no detection and
    # frame 6's box runs past the right edge.
    assert plan["frames"] == 4 and plan["boxes"] == 2
    assert plan["frames_without_box"] == {
        "frame_not_in_ledger": 0, "no_realtime_detection": 1, "box_leaves_camera_frame": 1,
    }
    assert plan["producer"]["detector"]["model_id"] == "detect_v004"
    assert (_tree(store), _tree(recording)) == before
    assert list(scratch.iterdir()) == []


def test_realtime_boxes_become_the_stores_detector_run(tmp_path: Path, monkeypatch, scratch) -> None:
    store, recording = _pair(tmp_path, monkeypatch)
    recording_before = _tree(recording)

    result = _run(store, scratch)

    assert result["status"] == "complete"
    # The recording's Zarr is only ever read.
    assert _tree(recording) == recording_before
    run_path = store / "detect_runs" / DETECT_RUN
    assert validate_sampled_training_detection_run(run_path, archive=store)["valid"]
    instances = zarr.open_group(str(run_path), mode="r", use_consolidated=False)["instances"]
    # One box on stored frames 0 and 3 (recording frames 0 and 9), with the
    # detector's own confidence and the ledger's rectangle, unclipped.
    assert instances["frame_indices"][:].tolist() == [0, 3]
    assert instances["source_acquisition_frame_index"][:].tolist() == [0, 9]
    assert np.allclose(instances["scores"][:], [0.8, 0.7])
    assert np.allclose(
        instances["bbox_img_xyxy"][:],
        [[100.0, 120.0, 120.0, 150.0], [400.0, 200.0, 440.0, 210.0]],
        atol=1e-3,
    )
    assert instances["frame_row_offsets"][:].tolist() == [0, 1, 1, 1, 2]
    # The bound run says where its boxes came from.
    run = zarr.open_group(str(run_path), mode="r", use_consolidated=False)
    producer = run.attrs[SAMPLED_TRAINING_DETECTION_RUN_MANIFEST_ATTR]["payload"][
        "source_artifact"
    ]["producer"]
    assert producer["kind"] == "acquisition_realtime_detector"
    assert producer["analysis_zarr"] == str(recording)
    assert producer["detector"] == {
        "model_id": "detect_v004", "engine_sha256": "e" * 64,
        "weights_sha256": "f" * 64, "backend": "tensorrt",
    }
    assert producer["declared"]["detection_rect_layout"] == ["xywh_top_left"]
    assert producer["rows_omitted"] == {
        "frame_not_in_ledger": 0, "no_realtime_detection": 1, "box_leaves_camera_frame": 1,
    }
    assert len(producer["ledger_record_sha256"]) == 64
    # Nothing is selected, and scratch is left empty.
    root = zarr.open_group(str(store), mode="r", use_consolidated=False)
    for parent in ("detection_artifact_runs", "detect_runs"):
        for selector in ("latest", "latest_complete", "authoritative_run"):
            assert selector not in root[parent].attrs
    assert list(scratch.iterdir()) == []


def test_the_review_run_is_then_made_as_for_any_detector_run(
    tmp_path: Path, monkeypatch, scratch, capsys
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    _run(store, scratch)

    refine_detect.create_refined_run(
        zarr_path=str(store), detect_run=DETECT_RUN, config={"refine_detect": {}},
        per_frame_top_k=1, refined_run_name="review_live_v1",
        stage_selector_eligible=False, emit_completion_status=False,
    )

    review = zarr.open_group(str(store), mode="r", use_consolidated=False)[
        "refined_detect_runs/review_live_v1"
    ]
    assert review.attrs["source_detect_run"] == DETECT_RUN
    assert review["instances/frame_indices"][:].tolist() == [0, 3]
    capsys.readouterr()


def test_a_retry_binds_the_output_an_earlier_attempt_published(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    # First attempt: the output is published, then the job dies before binding.
    monkeypatch.setattr(
        tool, "build_and_publish_sampled_training_detection",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("node lost")),
    )
    with pytest.raises(RuntimeError, match="node lost"):
        _run(store, scratch)
    assert (store / "detection_artifact_runs" / ARTIFACT).is_dir()
    assert not (store / "detect_runs" / DETECT_RUN).exists()
    monkeypatch.undo()

    # Without the retry option the leftover output is refused, as before.
    with pytest.raises(FileExistsError, match="artifact run already exists"):
        _run(store, scratch)
    result = _run(store, scratch, reuse_artifact_if_present=True)

    assert result["artifact_publication"] == {"status": "reused_existing_immutable_artifact"}
    assert validate_sampled_training_detection_run(
        store / "detect_runs" / DETECT_RUN, archive=store
    )["valid"]


def test_a_retry_refuses_an_output_made_from_another_ledger(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    monkeypatch.setattr(
        tool, "build_and_publish_sampled_training_detection",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("node lost")),
    )
    with pytest.raises(RuntimeError):
        _run(store, scratch)
    monkeypatch.undo()
    real_plan = tool.plan_realtime_detection

    def other_ledger(*args, **kwargs):
        plan = real_plan(*args, **kwargs)
        plan["producer"] = {**plan["producer"], "ledger_record_sha256": "0" * 64}
        return plan

    monkeypatch.setattr(tool, "plan_realtime_detection", other_ledger)
    with pytest.raises(ValueError, match="made from another ledger"):
        _run(store, scratch, reuse_artifact_if_present=True)
    assert not (store / "detect_runs" / DETECT_RUN).exists()


@pytest.mark.parametrize(
    ("field", "change", "named"),
    [
        ("_confidence", lambda v: v * np.float32(0.5), "scores"),
        ("_boxes", lambda v: v + 1e-6, "bbox_norm_coords"),
        ("_frame_indices", lambda v: np.asarray([1, 3], dtype=np.int32), "frame_indices"),
    ],
)
def test_a_retry_refuses_an_output_whose_rows_differ_although_its_source_record_matches(
    tmp_path: Path, monkeypatch, scratch, field: str, change, named: str
) -> None:
    """An earlier version of the tool may have chosen or converted boxes differently."""

    store, _recording = _pair(tmp_path, monkeypatch)
    monkeypatch.setattr(
        tool, "build_and_publish_sampled_training_detection",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("node lost")),
    )
    with pytest.raises(RuntimeError):
        _run(store, scratch)
    monkeypatch.undo()
    real_plan = tool.plan_realtime_detection

    def same_source_other_rows(*args, **kwargs):
        plan = real_plan(*args, **kwargs)
        plan[field] = change(plan[field])  # the producer record is untouched
        return plan

    monkeypatch.setattr(tool, "plan_realtime_detection", same_source_other_rows)
    with pytest.raises(ValueError, match=f"output's {named} differ"):
        _run(store, scratch, reuse_artifact_if_present=True)
    assert not (store / "detect_runs" / DETECT_RUN).exists()


@pytest.mark.parametrize("failing", ["write_training_store_detection_artifact", "publish_detection_artifact_run"])
def test_a_failure_before_the_output_lands_leaves_the_store_as_it_was(
    tmp_path: Path, monkeypatch, scratch, failing: str
) -> None:
    store, recording = _pair(tmp_path, monkeypatch)
    before = (_tree(store), _tree(recording))
    monkeypatch.setattr(
        tool, failing, lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk went away"))
    )

    with pytest.raises(OSError, match="disk went away"):
        _run(store, scratch)

    assert (_tree(store), _tree(recording)) == before
    assert list(scratch.iterdir()) == []
    monkeypatch.undo()
    # Nothing was left that would block a clean second attempt.
    assert _run(store, scratch)["status"] == "complete"


def test_every_box_the_tool_keeps_is_one_the_writer_accepts() -> None:
    """Edge-touching boxes: 'inside the frame' has one definition, the writer's."""

    rng = np.random.default_rng(20261221)
    width, height, count = 4512, 1792, 20000
    w = rng.uniform(5.0, 200.0, count)
    h = rng.uniform(5.0, 200.0, count)
    # Half the boxes end exactly on the right or bottom edge.
    x = np.where(rng.random(count) < 0.5, width - w, rng.uniform(0.0, width - 200.0, count))
    y = np.where(rng.random(count) < 0.5, height - h, rng.uniform(0.0, height - 200.0, count))
    xyxy = np.stack([x, y, x + w, y + h], axis=1)

    kept = tool.boxes_inside_frame(xyxy, width=width, height=height)

    boxes = tool.bbox_img_xyxy_to_norm_cxcywh(xyxy[kept], width=width, height=height)
    assert kept.sum() > count // 2
    # The writer's test, verbatim.
    assert (boxes[:, 0] - boxes[:, 2] / 2.0 >= 0.0).all()
    assert (boxes[:, 1] - boxes[:, 3] / 2.0 >= 0.0).all()
    assert (boxes[:, 0] + boxes[:, 2] / 2.0 <= 1.0).all()
    assert (boxes[:, 1] + boxes[:, 3] / 2.0 <= 1.0).all()
    # Boxes that really leave the frame, and non-finite ones, are never kept.
    outside = np.asarray(
        [[-1.0, 0.0, 10.0, 10.0], [0.0, 0.0, width + 0.5, 10.0], [0.0, np.nan, 5.0, 5.0]]
    )
    assert not tool.boxes_inside_frame(outside, width=width, height=height).any()


def test_a_store_frame_the_ledger_does_not_cover_gets_no_box(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch, frames=9)

    result = _run(store, scratch)

    assert result["plan"]["frames_without_box"]["frame_not_in_ledger"] == 1
    assert result["plan"]["boxes"] == 1


def test_a_store_where_the_detector_found_nothing_still_gets_a_valid_empty_run(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    monkeypatch.setitem(_DETECTIONS, 0, None)
    monkeypatch.setitem(_DETECTIONS, 9, None)
    shutil.rmtree(store.parent / "recording")
    shutil.rmtree(store.parent / "recording_analysis.zarr")
    _recording_zarr(store.parent)

    result = _run(store, scratch)

    assert result["plan"]["boxes"] == 0
    assert validate_sampled_training_detection_run(
        store / "detect_runs" / DETECT_RUN, archive=store
    )["valid"]


@pytest.mark.parametrize(
    ("recording", "message"),
    [
        ({"with_record": False}, "no realtime-products record"),
        ({"record": {"engine_sha256": ""}}, "does not identify the detector"),
        ({"layout": "xyxy"}, "not declared as xywh_top_left"),
        ({"recording_id": "source_recording_other"}, "but the training store is for"),
        ({"recording_id": ""}, "does not name its recording"),
        ({"frame_hw": (300, 800)}, "but the training store holds 400x800 frames"),
    ],
)
def test_a_recording_that_cannot_vouch_for_the_boxes_is_refused(
    tmp_path: Path, monkeypatch, scratch, recording: dict, message: str
) -> None:
    if "record" in recording:
        recording = {"record": _realtime_record(**recording["record"])}
    store, _recording = _pair(tmp_path, monkeypatch, **recording)
    before = _tree(store)

    with pytest.raises(ValueError, match=message):
        _run(store, scratch)

    assert _tree(store) == before


def test_only_a_selector_ineligible_store_takes_realtime_boxes(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    root = zarr.open_group(str(store), mode="r+", use_consolidated=False)
    del root.attrs["stage_selector_eligible"]
    with pytest.raises(ValueError, match="selector-ineligible training store"):
        _run(store, scratch)


def test_the_recording_zarr_must_be_named_when_the_folder_does_not_settle_it(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, recording = _pair(tmp_path, monkeypatch)
    shutil.copytree(recording, recording.with_name("second_analysis.zarr"))
    with pytest.raises(ValueError, match="Name the recording's Zarr with --analysis-zarr"):
        _run(store, scratch)
    assert _run(store, scratch, analysis_zarr=recording)["status"] == "complete"


def test_existing_run_names_and_shared_scratch_are_refused(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="bounded node-local directory"):
        _run(store, Path("/tmp"))
    _run(store, scratch)
    with pytest.raises(FileExistsError, match="detect run already exists"):
        _run(store, scratch, artifact_run_id="another_artifact")


def test_the_command_is_a_dry_run_unless_apply_is_given(
    tmp_path: Path, monkeypatch, scratch, capsys
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    base = [str(store), "--scratch-root", str(scratch), "--artifact-run-id", ARTIFACT,
            "--detect-run-id", DETECT_RUN]

    assert tool.main(base) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry_run"
    assert not (store / "detect_runs").exists()

    assert tool.main([*base, "--apply"]) == 0
    assert "2 realtime boxes on 4 frames" in capsys.readouterr().out
    assert (store / "detect_runs" / DETECT_RUN).is_dir()


def _fail_after_the_rename_into(monkeypatch, family: str) -> None:
    """The node is lost just after a run folder lands in the store.

    The atomic publisher renames a hidden copy into place and then finishes the
    run. This stops it between the two, for run folders below ``family`` only.
    """

    real_replace = atomic_run_publisher.os.replace

    def replace_then_fail(source, destination, *args, **kwargs):
        real_replace(source, destination, *args, **kwargs)
        if Path(destination).parent.name == family and Path(destination).is_dir():
            raise OSError("node lost after the rename")

    monkeypatch.setattr(atomic_run_publisher.os, "replace", replace_then_fail)


def test_an_output_import_that_fails_partway_is_recovered_under_a_new_output_name(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    _fail_after_the_rename_into(monkeypatch, "detection_artifact_runs")
    with pytest.raises(OSError, match="node lost after the rename"):
        _run(store, scratch)
    monkeypatch.undo()

    # The output folder is in the store, marked failed, and is never bound.
    left = zarr.open_group(
        str(store / "detection_artifact_runs" / ARTIFACT), mode="r", use_consolidated=False
    )
    assert left.attrs["palette_run_completion_status"] == "failed"
    assert left.attrs["stage_selector_eligible"] is False
    assert not (store / "detect_runs" / DETECT_RUN).exists()
    assert list(scratch.iterdir()) == []

    # Neither a plain retry nor the retry option gets past it.
    with pytest.raises(FileExistsError, match="artifact run already exists"):
        _run(store, scratch)
    with pytest.raises(ValueError, match="not complete"):
        _run(store, scratch, reuse_artifact_if_present=True)
    assert not (store / "detect_runs" / DETECT_RUN).exists()

    # Recovery: the same request under a new output name.
    result = _run(store, scratch, artifact_run_id=f"{ARTIFACT}_retry1")
    assert result["status"] == "complete"
    assert validate_sampled_training_detection_run(
        store / "detect_runs" / DETECT_RUN, archive=store
    )["valid"]


def test_a_detector_run_import_that_fails_partway_is_recovered_under_a_new_run_name(
    tmp_path: Path, monkeypatch, scratch
) -> None:
    store, _recording = _pair(tmp_path, monkeypatch)
    _fail_after_the_rename_into(monkeypatch, "detect_runs")
    with pytest.raises(OSError, match="node lost after the rename"):
        _run(store, scratch)
    monkeypatch.undo()

    # The output is complete; the detector run made from it is marked failed.
    left = zarr.open_group(
        str(store / "detect_runs" / DETECT_RUN), mode="r", use_consolidated=False
    )
    assert left.attrs["palette_run_completion_status"] == "failed"
    assert left.attrs["stage_selector_eligible"] is False
    assert not validate_sampled_training_detection_run(
        store / "detect_runs" / DETECT_RUN, archive=store
    )["valid"]

    with pytest.raises(FileExistsError, match="detect run already exists"):
        _run(store, scratch)
    with pytest.raises(FileExistsError, match="detect run already exists"):
        _run(store, scratch, reuse_artifact_if_present=True)

    # Recovery: bind the output that did land, under a new detector run name.
    retried = f"{DETECT_RUN}_retry1"
    result = _run(store, scratch, detect_run_id=retried, reuse_artifact_if_present=True)
    assert result["artifact_publication"] == {"status": "reused_existing_immutable_artifact"}
    assert validate_sampled_training_detection_run(
        store / "detect_runs" / retried, archive=store
    )["valid"]


def test_the_help_says_how_to_recover_from_a_failed_folder() -> None:
    text = tool._parser().format_help()
    assert "marked failed" in text
    assert "new --artifact-run-id" in text and "new --detect-run-id" in text
