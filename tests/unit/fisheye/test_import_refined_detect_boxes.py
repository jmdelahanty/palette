"""A table of boxes becomes an unreviewed candidate run on a published base."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from fisheye.shared.zarr.detect_frame_decisions import (
    FRAME_REVIEW_CONTRACT_ATTR,
    FRAME_REVIEW_CONTRACT_ID,
)
from fisheye.shared.zarr.detection_frame_supervision import (
    build_detection_frame_supervision_plan,
)
from fisheye.shared.zarr.training_image_storage import source_to_stored_boxes
from fisheye.shared.zarr_run_completion import (
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)
from fisheye.tune import detect_review_backend as backend
from fisheye.utils import import_refined_detect_boxes as box_import
from fisheye.utils import import_sampled_training_pynvvc as import_mod

RECORDING_ID = "2026_12_06_17_24_56_Cam2010095"
FRAME_HW = (56, 141)  # the lane camera's 1792 x 4512 over 32
SOURCE_FRAMES = [0, 3, 6, 9]  # every third frame of a ten-frame video


class _LaneReader:
    def __init__(self, video_path: Path, *, start_frame: int = 0, gpu_id: int = 0) -> None:
        self.source_height, self.source_width = FRAME_HW

    def iter_frames(self):
        for index in range(10):
            yield torch.full(FRAME_HW, index, dtype=torch.uint8)

    def close(self) -> None:
        pass


def _published_lane_base(tmp_path: Path, monkeypatch) -> Path:
    """A lane-camera base built by the real importer, then marked published."""

    video = tmp_path / "lane.mp4"
    video.write_bytes(b"placeholder")
    config = tmp_path / "import.yaml"
    config.write_text(
        "import:\n  resolutions: both\n  downsampled:\n    size: [20, 20]\n"
        "    recipe: rig_detector_letterbox_v1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(import_mod, "probe_video_colorimetry_attrs", lambda path: {})
    zarr_path = tmp_path / f"{RECORDING_ID}_training.zarr"
    import_mod.import_sampled_training_pynvvc(
        video_path=video,
        zarr_path=zarr_path,
        source_frame_count=10,
        frame_step=3,
        config_path=config,
        require_cuda=False,
        reader_factory=_LaneReader,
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


def _document(**overrides: object) -> dict[str, object]:
    document: dict[str, object] = {
        "schema_id": "palette.refined_detect_box_table",
        "schema_version": 1,
        "recording_id": RECORDING_ID,
        "source_frame_shape_hw": list(FRAME_HW),
        "bbox_format": "cxcywh_normalized_to_source_frame",
        "origin": {
            "method": "background_subtraction_head_proposal",
            "description": "One 141 px box centred on the proposed head position.",
            "produced_at_utc": "2026-12-06T23:10:00+00:00",
            "produced_by": "tools/build_palm3_frames.py",
            "inputs": [{"path": "/data/frames/palm3_2010095.csv", "sha256": "ab" * 32}],
        },
        "prior_review": {
            "reviewer": "delahantyj",
            "reviewed_at_utc": "2026-12-09T05:00:00+00:00",
            "evidence": "labeling tasks on the earlier review archive",
        },
        # Deliberately not in frame order.
        "boxes": [
            {"source_frame_index": 9, "bbox_norm": [0.80, 0.50, 0.03125, 0.0787]},
            {"source_frame_index": 0, "bbox_norm": [0.20, 0.25, 0.03125, 0.0787]},
            {"source_frame_index": 6, "bbox_norm": [0.60, 0.75, 0.03125, 0.0787], "class_id": 0},
            {"source_frame_index": 3, "bbox_norm": [0.40, 0.50, 0.03125, 0.0787]},
        ],
    }
    document.update(overrides)
    return document


def _table(tmp_path: Path, document: object | None = None) -> Path:
    path = tmp_path / "boxes.json"
    path.write_text(json.dumps(_document() if document is None else document), encoding="utf-8")
    return path


def _tree(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def test_dry_run_reports_the_boxes_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    before = _tree(zarr_path)

    report = box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), run_name="refined_import")

    assert report["status"] == "would_write"
    assert (report["boxes"], report["frames"]) == (4, 4)
    assert (report["frames_with_boxes"], report["frames_without_boxes"]) == (4, 0)
    assert report["max_boxes_per_frame"] == 1
    assert _tree(zarr_path) == before


def test_boxes_arrive_unchanged_as_an_unreviewed_candidate_run(tmp_path: Path, monkeypatch) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    table_path = _table(tmp_path)

    report = box_import.import_refined_detect_boxes(zarr_path, table_path, run_name="refined_import", apply=True)

    assert report["status"] == "written"
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    parent = root["refined_detect_runs"]
    run = parent["refined_import"]
    instances = run["instances"]
    # Source frames 0, 3, 6, 9 are stored rows 0..3; boxes follow their frames.
    assert instances["frame_indices"][:].tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(
        instances["bbox_norm_coords"][:],
        np.asarray(
            [
                [0.20, 0.25, 0.03125, 0.0787],
                [0.40, 0.50, 0.03125, 0.0787],
                [0.60, 0.75, 0.03125, 0.0787],
                [0.80, 0.50, 0.03125, 0.0787],
            ]
        ),
    )
    keys = instances["instance_key"][:]
    assert keys.dtype == np.dtype("uint64")
    assert np.unique(keys).shape[0] == 4 and not np.any(keys == 0)
    assert instances["instance_key_origin_codes"][:].tolist() == [1, 1, 1, 1]
    assert instances["source_kind_codes"][:].tolist() == [1, 1, 1, 1]
    assert instances["manual_edit_flags"][:].tolist() == [False] * 4
    assert instances["source_detect_row_index"][:].tolist() == [-1] * 4
    reasons = [bytes(row).rstrip(b"\x00").decode() for row in instances["reason_bytes"][:]]
    assert reasons == ["box_table_import_unreviewed"] * 4

    # Boxes are recorded against the camera frame, not the padded 20x20 image.
    assert instances.attrs["bbox_norm_reference_space"] == "source_image"
    assert instances.attrs["bbox_norm_reference_width"] == 141
    assert instances.attrs["bbox_norm_reference_height"] == 56

    # A complete candidate that no selector points at, with no review claimed.
    assert run.attrs[RUN_COMPLETION_STATUS_ATTR] == RUN_STATUS_COMPLETE
    assert run.attrs["stage_selector_eligible"] is False
    for selector in ("latest", "latest_complete", "authoritative_run"):
        assert selector not in parent.attrs
    assert "detect_review_status" not in run.attrs
    assert FRAME_REVIEW_CONTRACT_ATTR not in run.attrs
    assert "detect_frame_decision_runs" not in root
    assert root.attrs["training_artifact_status"] == "awaiting_detection_review"

    record = run.attrs["source_box_table"]
    assert record["sha256"] == hashlib.sha256(table_path.read_bytes()).hexdigest()
    assert record["box_count"] == 4
    assert record["review_state"] == "unreviewed_candidate"
    assert record["origin"]["method"] == "background_subtraction_head_proposal"
    assert record["prior_review_note"]["reviewer"] == "delahantyj"
    artifacts = run.attrs["run_provenance"]["input_artifacts"]
    assert [item["role"] for item in artifacts] == ["box_table"]
    assert artifacts[0]["sha256"] == record["sha256"]


def test_imported_boxes_land_on_the_frame_inside_the_padded_training_image(
    tmp_path: Path, monkeypatch
) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), run_name="refined_import", apply=True)

    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    transform = root["raw_video"].attrs["downsample_transform"]
    boxes = root["refined_detect_runs/refined_import/instances/bbox_norm_coords"][:]
    stored = source_to_stored_boxes(boxes, transform)

    # A 56x141 frame fills the width of a 20x20 image and about 8 of its rows.
    # Every centre must sit in that band, not in the grey padding above or below.
    centre_rows = stored[:, 1] * 20.0
    assert np.all(centre_rows > 6.0) and np.all(centre_rows < 14.0)
    np.testing.assert_allclose(stored[:, 0], boxes[:, 0], atol=0.03)


def test_the_run_needs_review_before_training_can_use_it(tmp_path: Path, monkeypatch) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    document = _document()
    document["boxes"] = document["boxes"][:3]  # source frame 3 gets no box
    box_import.import_refined_detect_boxes(
        zarr_path, _table(tmp_path, document), run_name="refined_import", apply=True
    )

    # The labeling web app opens the candidate by name and stamps its contract.
    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    session = backend.resolve_review_context(str(zarr_path), refined_run="refined_import", include_all=True)
    assert session.review_axis == "frame_instances"
    assert session.total_frames == 4

    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    assert (
        root["refined_detect_runs/refined_import"].attrs[FRAME_REVIEW_CONTRACT_ATTR]
        == FRAME_REVIEW_CONTRACT_ID
    )
    # One frame has no box and no decision, so the training frame check refuses.
    with pytest.raises(ValueError):
        build_detection_frame_supervision_plan(
            root,
            bbox_path="refined_detect_runs/refined_import/instances/bbox_norm_coords",
            frame_indices_path="refined_detect_runs/refined_import/instances/frame_indices",
            n_frames=4,
        )


def test_once_opened_for_review_a_fully_boxed_run_passes_the_training_frame_check(
    tmp_path: Path, monkeypatch
) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), run_name="refined_import", apply=True)
    paths = {
        "bbox_path": "refined_detect_runs/refined_import/instances/bbox_norm_coords",
        "frame_indices_path": "refined_detect_runs/refined_import/instances/frame_indices",
        "n_frames": 4,
    }

    # Straight after import the run carries no frame-review contract, so the
    # frame check treats it as legacy positive-only data, not as reviewed.
    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    assert build_detection_frame_supervision_plan(root, **paths).source_decision_run_path is None
    assert FRAME_REVIEW_CONTRACT_ATTR not in root["refined_detect_runs/refined_import"].attrs

    monkeypatch.setattr(backend.detect_review_mod, "get_environment_info", lambda **_kwargs: {})
    backend.resolve_review_context(str(zarr_path), refined_run="refined_import", include_all=True)

    root = zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)
    plan = build_detection_frame_supervision_plan(root, **paths)
    assert (plan.frame_count, plan.instance_count) == (4, 4)
    assert (plan.positive_frame_count, plan.negative_frame_count) == (4, 0)


def _changed(path: list[str], value: object) -> dict[str, object]:
    document = copy.deepcopy(_document())
    target = document
    for key in path[:-1]:
        target = target[key]  # type: ignore[assignment,index]
    if value is _DROP:
        del target[path[-1]]  # type: ignore[arg-type]
    else:
        target[path[-1]] = value  # type: ignore[index]
    return document


_DROP = object()


@pytest.mark.parametrize(
    "document,reason",
    [
        (_changed(["schema_id"], "something.else"), "must declare schema_id"),
        (_changed(["schema_version"], 2), "must declare schema_version 1"),
        (_changed(["bbox_format"], "xyxy_pixels"), "must declare bbox_format"),
        (_changed(["recording_id"], ""), "must state the recording_id"),
        (_changed(["source_frame_shape_hw"], [56]), "source_frame_shape_hw as"),
        (_changed(["origin"], _DROP), "origin must be a JSON object"),
        (_changed(["origin", "method"], _DROP), "origin must state 'method'"),
        (_changed(["origin", "produced_by"], " "), "origin must state 'produced_by'"),
        (_changed(["origin", "inputs"], [{"path": "/x"}]), "origin input must state 'sha256'"),
        (_changed(["prior_review", "evidence"], _DROP), "prior_review must state 'evidence'"),
        (_changed(["extra"], 1), "unknown fields"),
        (_changed(["boxes"], []), "holds no boxes"),
        (_changed(["boxes", 0, "bbox_norm"], [0.5, 0.5, 0.1]), "bbox_norm as four numbers"),
        (_changed(["boxes", 0, "bbox_norm"], [0.5, 1.2, 0.1, 0.1]), "not normalised to"),
        (_changed(["boxes", 0, "bbox_norm"], [0.5, 0.5, 0.0, 0.1]), "no width or no height"),
        (_changed(["boxes", 0, "source_frame_index"], -1), "non-negative source_frame_index"),
        (_changed(["boxes", 0, "class_id"], -2), "invalid class_id"),
        (_changed(["boxes", 0], _document()["boxes"][1]), "same box twice"),  # type: ignore[index]
    ],
)
def test_a_malformed_box_table_is_refused(
    tmp_path: Path, monkeypatch, document: dict[str, object], reason: str
) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    before = _tree(zarr_path)

    with pytest.raises(ValueError, match=reason):
        box_import.import_refined_detect_boxes(
            zarr_path, _table(tmp_path, document), run_name="refined_import", apply=True
        )
    assert _tree(zarr_path) == before


@pytest.mark.parametrize(
    "document,reason",
    [
        (_changed(["recording_id"], "2026_12_06_17_24_56_Cam2010096"), "is for recording"),
        (_changed(["source_frame_shape_hw"], [640, 640]), "camera frame is 56x141"),
        (_changed(["boxes", 0, "source_frame_index"], 7), "does not hold, starting with \\[7\\]"),
    ],
)
def test_a_box_table_for_another_archive_is_refused(
    tmp_path: Path, monkeypatch, document: dict[str, object], reason: str
) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    before = _tree(zarr_path)

    with pytest.raises(ValueError, match=reason):
        box_import.import_refined_detect_boxes(
            zarr_path, _table(tmp_path, document), run_name="refined_import", apply=True
        )
    assert _tree(zarr_path) == before


@pytest.mark.parametrize(
    "attrs,reason",
    [
        ({"sampled_training_base_publication": None}, "not a published sampled training base"),
        ({"zarr_purpose": "analysis"}, "not a published sampled training base"),
        ({"stage_selector_eligible": True}, "not a selector-ineligible training candidate"),
    ],
)
def test_only_a_published_unaccepted_base_takes_imported_boxes(
    tmp_path: Path, monkeypatch, attrs: dict[str, object], reason: str
) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    root = zarr.open_group(str(zarr_path), mode="r+", use_consolidated=False)
    for name, value in attrs.items():
        if value is None:
            del root.attrs[name]
        else:
            root.attrs[name] = value

    with pytest.raises(ValueError, match=reason):
        box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), apply=True)
    assert "refined_detect_runs" not in zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)


def test_an_existing_run_name_is_refused(tmp_path: Path, monkeypatch) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), run_name="refined_import", apply=True)

    with pytest.raises(ValueError, match="already exists"):
        box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), run_name="refined_import", apply=True)


def test_a_failed_write_leaves_no_partial_run(tmp_path: Path, monkeypatch) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)

    def failing_writer(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(box_import, "write_curated_refined_detect_surfaces", failing_writer)
    with pytest.raises(RuntimeError, match="disk full"):
        box_import.import_refined_detect_boxes(zarr_path, _table(tmp_path), run_name="refined_import", apply=True)
    assert "refined_detect_runs" not in zarr.open_group(str(zarr_path), mode="r", use_consolidated=False)


def test_the_command_is_a_dry_run_unless_apply_is_given(tmp_path: Path, monkeypatch, capsys) -> None:
    zarr_path = _published_lane_base(tmp_path, monkeypatch)
    table_path = _table(tmp_path)

    assert box_import.main([str(zarr_path), str(table_path), "--run-name", "refined_import"]) == 0
    assert '"status": "would_write"' in capsys.readouterr().out
    assert box_import.main([str(zarr_path), str(table_path), "--run-name", "refined_import", "--apply"]) == 0
    assert '"status": "written"' in capsys.readouterr().out
