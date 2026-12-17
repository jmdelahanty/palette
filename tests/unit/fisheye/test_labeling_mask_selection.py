"""Mask row selection: signals, whole swim bouts, the record and the task manifest."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.labeling.selection import mask_plan
from fisheye.labeling.selection.__main__ import main as selection_main
from fisheye.labeling.selection.mask_plan import (
    REASON_AREA_OUTLIER,
    REASON_BOUT,
    REASON_COVERAGE,
    REASON_FULL_BOUT,
    REASON_LOW_CONFIDENCE,
    MaskSelectionPolicy,
    plan_mask_selection,
)
from fisheye.labeling.selection.mask_source import open_mask_selection_source
from fisheye.labeling.selection.mask_tasks import mask_task_manifest
from fisheye.labeling.selection.record import (
    read_selection_record,
    seal_selection_record,
    validate_selection_record,
    write_selection_record,
)
from fisheye.labeling.selection.swim_bout_rows import (
    SwimBoutTable,
    full_bout_rows,
    load_swim_bout_table,
    sampled_bout_rows,
)
from fisheye.shared.zarr_run_completion import mark_run_complete, mark_run_started

N = 60
# One row per acquisition frame, with a hole after row 39 (frames 140-149 missing).
FRAMES = np.concatenate([np.arange(100, 140), np.arange(150, 170)]).astype(np.int64)
ROI = 16


def _masks() -> np.ndarray:
    masks = np.zeros((N, 1, ROI, ROI), dtype=np.uint8)
    masks[:, 0, 4:10, 4:10] = 1  # 36 px everywhere
    masks[7, 0] = 0  # empty mask
    masks[21, 0, 0:14, 0:14] = 1  # 196 px, far too large
    masks[33, 0, 4:6, 4:6] = 0  # 32 px, slightly small
    return masks


def _build_source(tmp_path, *, probabilities: bool = False, stored_area=None):
    path = tmp_path / "source_training.zarr"
    root = zarr.open_group(str(path), mode="w", use_consolidated=False)
    root.attrs.update(recording_id="recording-a", zarr_purpose="training")
    crop = root.create_group("crop_runs/crop")
    crop.attrs.update(
        crop_storage_mode="materialized", roi_size=[ROI, ROI], width=64, height=64
    )
    rng = np.random.default_rng(0)
    crop.create_array(
        "roi_images", data=rng.integers(0, 255, (N, ROI, ROI), dtype=np.uint8)
    )
    crop.create_array("frame_indices", data=FRAMES)
    crop.create_array("detection_source", data=np.ones(N, dtype=np.int8))
    masks = _masks()
    run = root.create_group("subject_mask_runs/raw")
    run.attrs.update(
        source_crop_run="crop", mask_labels=["subject_body"], method="fixture"
    )
    run.create_array("masks_roi", data=masks)
    run.create_array("available_channels", data=np.asarray([True]))
    run.create_array("source_crop_row_ids", data=np.arange(N, dtype=np.int64))
    run.create_array("frame_indices", data=FRAMES)
    run.create_array("detection_source", data=np.ones(N, dtype=np.int8))
    if probabilities:
        run.attrs["probabilities_encoding"] = "linear_uint8_0_255"
        probs = np.where(masks != 0, 230, 10).astype(np.uint8)
        # Rows 12 and 50 are the least confident, 12 lowest.
        probs[12][masks[12] != 0] = 140
        probs[50][masks[50] != 0] = 170
        run.create_array("mask_probs_roi", data=probs)
    if stored_area is not None:
        run.create_group("metrics").create_array(
            "area_px", data=np.asarray(stored_area, dtype=np.float32).reshape(N, 1)
        )
    mark_run_started(run, run_name="raw", stage="subject_mask")
    mark_run_complete(run, parent_group=root["subject_mask_runs"], run_name="raw")
    return path


@pytest.fixture
def source_path(tmp_path):
    return _build_source(tmp_path)


def _bout_table(*bouts: tuple[int, int, int, int, bool]) -> SwimBoutTable:
    table = np.asarray(
        list(bouts),
        dtype=[
            ("bout_id", "i4"),
            ("start_frame", "i8"),
            ("peak_frame", "i8"),
            ("end_frame", "i8"),
            ("gap_censored", "?"),
        ],
    )
    return SwimBoutTable(bouts=table, provenance={"run": "fixture_bouts"})


BOUTS = _bout_table(
    (1, 102, 104, 107, False),  # rows 2-7
    (2, 110, 113, 116, True),  # tracking gap inside the bout
    (3, 118, 120, 123, False),  # rows 18-23
    (4, 136, 138, 152, False),  # crosses the hole in the frames
    (5, 150, 153, 156, False),  # rows 40-46
    (6, 158, 159, 159, False),  # two frames: too short
    (7, 160, 163, 166, False),  # rows 50-56
)


def _snapshot(path) -> dict[str, bytes]:
    return {
        str(file.relative_to(path)): file.read_bytes()
        for file in sorted(path.rglob("*"))
        if file.is_file()
    }


# --- source -----------------------------------------------------------------


def test_source_reports_identity_and_reads_nothing_but(source_path):
    before = _snapshot(source_path)
    source = open_mask_selection_source(source_path)
    assert source.editable is True
    assert source.row_count == N
    assert source.labels == ("subject_body",)
    assert source.frames.tolist() == FRAMES.tolist()
    assert source.identity["subject_run"] == "raw"
    assert source.identity["crop_run"] == "crop"
    assert source.identity["recording_id"] == "recording-a"
    assert source.identity["frame_array"] == "frame_indices"
    assert source.stored_area_px(np.arange(3), "subject_body") is None
    masks, probabilities = source.read_masks(np.asarray([0, 7]))
    assert probabilities is None
    assert masks[:, 0].sum(axis=(1, 2)).tolist() == [36, 0]
    with pytest.raises(ValueError, match="not in this mask run"):
        source.component_index("swim_bladder")
    assert _snapshot(source_path) == before


def test_source_refuses_a_wrong_row_join_and_an_incomplete_run(tmp_path):
    path = _build_source(tmp_path)
    root = zarr.open_group(str(path), mode="a", use_consolidated=False)
    root["subject_mask_runs/raw/frame_indices"][5] = 999
    # The shared row-lineage check refuses this join before the selection code
    # reaches its own comparison; either way the source does not open.
    with pytest.raises(ValueError, match="frame"):
        open_mask_selection_source(path)
    root["subject_mask_runs/raw/frame_indices"][5] = FRAMES[5]
    assert open_mask_selection_source(path).row_count == N

    draft = root.create_group("subject_mask_runs/draft")
    draft.attrs.update(source_crop_run="crop", mask_labels=["subject_body"])
    with pytest.raises(ValueError, match="not complete"):
        open_mask_selection_source(path, "draft")
    with pytest.raises(ValueError, match="existing subject_run"):
        open_mask_selection_source(path, "missing")


# --- policy -----------------------------------------------------------------


def test_default_policy_is_the_october_mix_plus_two_whole_bouts():
    policy = MaskSelectionPolicy()
    assert policy.count == 100 and policy.full_bouts == 2
    assert policy.quotas() == {
        REASON_BOUT: 50,
        REASON_LOW_CONFIDENCE: 25,
        REASON_AREA_OUTLIER: 20,
    }
    # Exact fractions: no float rounding at awkward counts.
    assert MaskSelectionPolicy(count=15).quotas()[REASON_AREA_OUTLIER] == 3
    assert MaskSelectionPolicy(count=3).quotas() == {
        REASON_BOUT: 1,
        REASON_LOW_CONFIDENCE: 0,
        REASON_AREA_OUTLIER: 1,
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"count": 0}, "count must be a positive integer"),
        ({"pool_size": 0}, "pool_size must be a positive integer"),
        ({"full_bouts": -1}, "full_bouts must be a nonnegative integer"),
        ({"full_bout_min_frames": 9, "full_bout_max_frames": 4}, "exceeds"),
        ({"swim_bout_share": "3/4", "low_confidence_share": "1/2"}, "sum to at most 1"),
    ],
)
def test_policy_refuses_impossible_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MaskSelectionPolicy(**kwargs)


# --- bouts ------------------------------------------------------------------


def test_whole_bouts_are_complete_and_skip_unusable_bouts():
    bouts = full_bout_rows(BOUTS, FRAMES, bout_count=9, min_frames=5, max_frames=12)
    # Bout 2 has a tracking gap, 4 crosses missing frames, 6 is too short.
    assert [bout["bout_id"] for bout in bouts] == [1, 3, 5, 7]
    for bout in bouts:
        frames = FRAMES[bout["rows"]]
        assert frames.tolist() == list(
            range(bout["start_frame"], bout["end_frame"] + 1)
        )
    assert bouts[2]["rows"].tolist() == list(range(40, 47))
    # A length cap below the bouts' seven frames leaves none.
    assert full_bout_rows(BOUTS, FRAMES, bout_count=2, min_frames=5, max_frames=5) == []


def test_two_whole_bouts_come_from_inside_the_recording():
    picked = full_bout_rows(BOUTS, FRAMES, bout_count=2, min_frames=5, max_frames=12)
    # Four qualify (1, 3, 5, 7); the two chosen are not the first and last.
    assert [bout["bout_id"] for bout in picked] == [3, 5]
    one = full_bout_rows(BOUTS, FRAMES, bout_count=1, min_frames=5, max_frames=12)
    assert len(one) == 1 and one[0]["bout_id"] in {3, 5}
    assert (
        full_bout_rows(BOUTS, FRAMES, bout_count=0, min_frames=5, max_frames=12) == []
    )


def test_sampled_bout_rows_rotate_onset_peak_and_end():
    sampled = sampled_bout_rows(BOUTS, FRAMES, 99)
    by_bout = {info["bout_id"]: (row, info["phase"]) for row, info in sampled.items()}
    assert by_bout[1] == (2, "start")
    assert by_bout[2] == (13, "peak")
    assert by_bout[3] == (23, "end")
    assert by_bout[4] == (36, "start")
    assert by_bout[5] == (43, "peak")
    assert by_bout[7] == (50, "start")
    assert len(sampled_bout_rows(BOUTS, FRAMES, 2)) == 2
    # A bout whose chosen frame has no row is skipped, not moved to a neighbour.
    missing = _bout_table((1, 141, 143, 145, False))
    assert sampled_bout_rows(missing, FRAMES, 5) == {}


def test_a_source_without_bout_runs_has_no_bout_table(source_path):
    source = open_mask_selection_source(source_path)
    assert load_swim_bout_table(source.root, source.frames) is None


# --- plan -------------------------------------------------------------------


def test_plan_without_bouts_or_probabilities_fills_from_area_and_coverage(
    source_path,
):
    before = _snapshot(source_path)
    source = open_mask_selection_source(source_path)
    record = plan_mask_selection(source, MaskSelectionPolicy(count=10))
    assert record["counts"] == {
        REASON_FULL_BOUT: 0,
        REASON_BOUT: 0,
        REASON_LOW_CONFIDENCE: 0,
        REASON_AREA_OUTLIER: 2,
        REASON_COVERAGE: 8,
    }
    rows = record["rows"]
    assert [row["source_row"] for row in rows] == sorted(
        {row["source_row"] for row in rows}
    )
    outliers = {
        row["source_row"]: row for row in rows if row["reason"] == REASON_AREA_OUTLIER
    }
    # The empty mask and the oversized mask are the two furthest from typical.
    assert set(outliers) == {7, 21}
    assert outliers[7]["signals"]["area_px"] == 0
    assert outliers[21]["signals"]["area_px"] == 196
    assert outliers[21]["source_frame"] == int(FRAMES[21])
    assert record["signals"]["area_source"] == "mask_pixels"
    assert record["signals"]["area_reference_px"] == 36.0
    assert record["signals"]["swim_bouts"] is None
    assert record["policy"]["spread_rule"] == "nearest_rank_linspace_v1"
    assert record["source"] == source.identity
    validate_selection_record(record)
    # Same source and policy: same selection, whenever it is run.
    again = plan_mask_selection(source, MaskSelectionPolicy(count=10))
    assert again["selection_digest"] == record["selection_digest"]
    assert _snapshot(source_path) == before


def test_plan_ranks_low_confidence_from_stored_probabilities(tmp_path):
    source = open_mask_selection_source(_build_source(tmp_path, probabilities=True))
    record = plan_mask_selection(source, MaskSelectionPolicy(count=8))
    low = [row for row in record["rows"] if row["reason"] == REASON_LOW_CONFIDENCE]
    assert [row["source_row"] for row in low] == [12, 50]
    confidence = {
        row["source_row"]: row["signals"]["foreground_mean_probability"] for row in low
    }
    assert confidence[12] == pytest.approx(140 / 255)
    assert confidence[50] == pytest.approx(170 / 255)
    # The empty mask has no foreground, so it has no confidence to rank.
    empty = next(row for row in record["rows"] if row["source_row"] == 7)
    assert empty["signals"]["foreground_mean_probability"] is None
    assert empty["reason"] == REASON_AREA_OUTLIER


def test_plan_uses_stored_area_when_the_run_has_it(tmp_path):
    stored = np.full(N, 36.0)
    stored[44] = 900.0  # only the stored metric says row 44 is an outlier
    source = open_mask_selection_source(_build_source(tmp_path, stored_area=stored))
    record = plan_mask_selection(
        source, MaskSelectionPolicy(count=5, area_outlier_share="1/5")
    )
    assert record["signals"]["area_source"] == "stored_metrics"
    outliers = [r for r in record["rows"] if r["reason"] == REASON_AREA_OUTLIER]
    assert [r["source_row"] for r in outliers] == [44]
    assert outliers[0]["signals"]["area_px"] == 900


def test_plan_adds_whole_bouts_on_top_of_the_count(source_path, monkeypatch):
    monkeypatch.setattr(mask_plan, "load_swim_bout_table", lambda root, frames: BOUTS)
    source = open_mask_selection_source(source_path)
    policy = MaskSelectionPolicy(count=12, full_bout_max_frames=12)
    record = plan_mask_selection(source, policy)
    counts = record["counts"]
    assert counts[REASON_FULL_BOUT] == 13  # bouts 3 (rows 18-23) and 5 (rows 40-46)
    assert sum(counts.values()) - counts[REASON_FULL_BOUT] == 12
    assert len(record["rows"]) == 25
    whole = [row for row in record["rows"] if row["reason"] == REASON_FULL_BOUT]
    assert [row["source_row"] for row in whole] == [*range(18, 24), *range(40, 47)]
    assert {row["swim_bout"]["phase"] for row in whole} == {"whole_bout"}
    assert {row["swim_bout"]["bout_id"] for row in whole} == {3, 5}
    assert all(row["signals"]["area_px"] is not None for row in whole)
    assert [bout["bout_id"] for bout in record["signals"]["whole_bouts"]] == [3, 5]
    assert [bout["row_count"] for bout in record["signals"]["whole_bouts"]] == [6, 7]
    # Sampled bout frames fill their share from bouts not already taken whole.
    sampled = [row for row in record["rows"] if row["reason"] == REASON_BOUT]
    assert 0 < len(sampled) <= policy.quotas()[REASON_BOUT]
    assert all(row["swim_bout"]["phase"] in {"start", "peak", "end"} for row in sampled)
    assert record["signals"]["swim_bouts"] == {"run": "fixture_bouts"}

    off = plan_mask_selection(
        source, MaskSelectionPolicy(count=12, use_swim_bouts=False)
    )
    assert off["counts"][REASON_FULL_BOUT] == 0 and off["counts"][REASON_BOUT] == 0
    assert len(off["rows"]) == 12


def test_plan_refuses_more_rows_than_the_source_has(source_path):
    source = open_mask_selection_source(source_path)
    with pytest.raises(ValueError, match="60 rows"):
        plan_mask_selection(source, MaskSelectionPolicy(count=61))
    with pytest.raises(ValueError, match="not in this mask run"):
        plan_mask_selection(source, MaskSelectionPolicy(count=5, component="eye_left"))


def test_plan_reaches_the_count_when_the_pool_is_used_up(source_path, monkeypatch):
    monkeypatch.setattr(mask_plan, "load_swim_bout_table", lambda root, frames: BOUTS)
    source = open_mask_selection_source(source_path)
    # A 20-row pool, mostly consumed by whole bouts and ranked rules.
    policy = MaskSelectionPolicy(count=20, pool_size=20, full_bout_max_frames=12)
    record = plan_mask_selection(source, policy)
    counts = record["counts"]
    assert sum(counts.values()) - counts[REASON_FULL_BOUT] == 20


# --- record -----------------------------------------------------------------


def test_record_is_written_once_and_detects_tampering(source_path, tmp_path):
    record = plan_mask_selection(
        open_mask_selection_source(source_path), MaskSelectionPolicy(count=6)
    )
    path = write_selection_record(record, tmp_path / "selection.json")
    assert read_selection_record(path) == json.loads(json.dumps(record))
    with pytest.raises(FileExistsError):
        write_selection_record(record, path)

    tampered = json.loads(path.read_text())
    tampered["rows"][0]["source_row"] += 1
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_selection_record(tampered)
    # Provenance (time, producer commit) is outside the digest by design.
    restamped = {**record, "provenance": {"created_at_utc": "later"}}
    assert (
        validate_selection_record(restamped)["selection_digest"]
        == (record["selection_digest"])
    )
    with pytest.raises(ValueError, match="Not a labeling row-selection record"):
        validate_selection_record({"schema_id": "something.else"})
    with pytest.raises(ValueError, match="unique and ascending"):
        validate_selection_record(
            seal_selection_record({"rows": [{"source_row": 4}, {"source_row": 2}]})
        )
    with pytest.raises(ValueError, match="must list its rows"):
        validate_selection_record(seal_selection_record({"rows": []}))


# --- task manifest ----------------------------------------------------------


def test_manifest_opens_the_real_mask_editor_on_exactly_the_selected_rows(
    source_path, tmp_path
):
    from fisheye.labeling.web_manifests import _parse_task_manifest
    from fisheye.labeling.web_runtimes import _get_subject_mask_runtime

    record = plan_mask_selection(
        open_mask_selection_source(source_path), MaskSelectionPolicy(count=9)
    )
    record_path = write_selection_record(record, tmp_path / "selection.json")
    manifest = mask_task_manifest(record, record_path=record_path, priority=3)
    selected = [row["source_row"] for row in record["rows"]]
    task = manifest["tasks"][0]
    assert task["scope"]["target_roi_indices"] == selected
    assert task["scope"]["selection"] == {
        "schema_id": "palette.labeling.row_selection",
        "record_path": str(record_path),
        "selection_digest": record["selection_digest"],
    }
    assert task["task_id"].endswith(record["selection_digest"][:12])

    manifest_path = tmp_path / "tasks.json"
    manifest_path.write_text(json.dumps(manifest))
    parsed = _parse_task_manifest(str(manifest_path))
    assert parsed[0]["task_id"] == task["task_id"]

    state = SimpleNamespace(
        subject_mask_sessions={}, config=SimpleNamespace(background_apply_effects=False)
    )
    runtime = _get_subject_mask_runtime(
        state, {**task, "session_id": "session-a", "user": "labeler-a"}
    )
    assert runtime.roi_indices.tolist() == selected
    assert runtime.component_name == "subject_body"


def test_manifest_is_refused_for_a_read_only_source_or_a_tampered_record(
    source_path, tmp_path
):
    source = open_mask_selection_source(source_path)
    record = plan_mask_selection(source, MaskSelectionPolicy(count=6))
    read_only = seal_selection_record(
        {
            **{k: v for k, v in record.items() if k != "source"},
            "source": {**record["source"], "editable": False},
        }
    )
    with pytest.raises(ValueError, match="read-only analysis zarr"):
        mask_task_manifest(read_only, record_path=tmp_path / "selection.json")
    tampered = {**record, "rows": record["rows"][:-1]}
    with pytest.raises(ValueError, match="digest mismatch"):
        mask_task_manifest(tampered, record_path=tmp_path / "selection.json")


# --- command ----------------------------------------------------------------


def test_command_writes_record_and_manifest_and_never_overwrites(
    source_path, tmp_path, capsys
):
    before = _snapshot(source_path)
    output, tasks = tmp_path / "selection.json", tmp_path / "tasks.json"
    argv = [
        "plan-masks",
        "--source",
        str(source_path),
        "--count",
        "7",
        "--output",
        str(output),
        "--tasks-output",
        str(tasks),
    ]
    assert selection_main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    record = read_selection_record(output)
    assert summary["row_count"] == 7 == len(record["rows"])
    assert summary["selection_digest"] == record["selection_digest"]
    assert summary["source_editable"] is True and summary["swim_bouts"] is False
    written = json.loads(tasks.read_text())["tasks"][0]
    assert written["scope"]["target_roi_indices"] == [
        row["source_row"] for row in record["rows"]
    ]
    assert _snapshot(source_path) == before

    kept = output.read_bytes()
    with pytest.raises(FileExistsError):
        selection_main(argv)
    assert output.read_bytes() == kept
