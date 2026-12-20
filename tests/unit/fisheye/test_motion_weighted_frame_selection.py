from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fisheye.shared.sampled_training_frame_list import (
    read_sampled_training_frame_list_document,
    validate_sampled_training_frame_list,
)
from fisheye.training.motion_weighted_frame_selection import (
    MOTION_WEIGHTED_SELECTION_METHOD_ID,
    MotionWeightedSelectionParameters,
    select_motion_weighted_frames,
)
from fisheye.utils import select_motion_weighted_training_frames as cli

PARAMS = MotionWeightedSelectionParameters(
    moving_count=30,
    still_count=15,
    min_segment_frames=300,
    min_gap_frames=33,
)

# Rows of the synthetic recording where the detection is not on the fish.
SHORT_FALSE = (2000, 2040)  # 40 confident frames on a speck far away
LONG_FALSE = (5000, 5600)  # 600 unconfident frames on a speck far away
BLANK = (7000, 7003)
ROWS = 9000


def _recording() -> dict[str, np.ndarray]:
    """A fish that rests and swims in bouts, with the detection leaving it twice."""

    rng = np.random.default_rng(7)
    velocity = np.zeros((ROWS, 2))
    for start in range(100, ROWS - 100, 150):  # a 30-frame bout every 1.5 s
        heading = rng.uniform(0, 2 * np.pi)
        velocity[start : start + 30] = 6.0 * np.array(
            [np.cos(heading), np.sin(heading)]
        )
    centre = 2000.0 + np.cumsum(velocity, axis=0) + rng.normal(0, 0.8, (ROWS, 2))
    confidence = np.full(ROWS, 0.8)
    centre[SHORT_FALSE[0] : SHORT_FALSE[1]] = (500.0, 500.0)
    centre[LONG_FALSE[0] : LONG_FALSE[1]] = (500.0, 500.0)
    confidence[LONG_FALSE[0] : LONG_FALSE[1]] = 0.45
    usable = np.ones(ROWS, dtype=bool)
    usable[BLANK[0] : BLANK[1]] = False
    return {
        "frame_indices": np.arange(ROWS, dtype=np.int64),
        "has_usable_detection": usable,
        "centre_xy": centre,
        "detection_confidence": confidence,
    }


def _breaks(recording: dict[str, np.ndarray], max_step_px: float) -> np.ndarray:
    """Rows i where row i and row i + 1 do not belong together."""

    centre = recording["centre_xy"]
    usable = recording["has_usable_detection"]
    step = np.hypot(*(centre[1:] - centre[:-1]).T)
    return np.flatnonzero(
        ~usable[1:]
        | ~usable[:-1]
        | (step > max_step_px)
        | (np.diff(recording["frame_indices"]) != 1)
    )


def test_no_chosen_frame_is_near_a_jump_or_on_the_other_object() -> None:
    recording = _recording()

    selection = select_motion_weighted_frames(**recording, parameters=PARAMS)

    chosen = np.asarray(selection.source_frame_indices)
    breaks = _breaks(recording, PARAMS.max_step_px)
    assert selection.counts["jump_steps"] == 4  # out and back, twice
    for frame in chosen.tolist():
        # The 16 frames each side hold no jump, no blank frame, no gap.
        assert not np.any((breaks >= frame - 16) & (breaks < frame + 16))
        assert not SHORT_FALSE[0] <= frame < SHORT_FALSE[1]
        assert not LONG_FALSE[0] <= frame < LONG_FALSE[1]
    assert chosen.min() >= 16 and chosen.max() <= ROWS - 1 - 16


def test_a_long_confident_stay_on_another_object_is_the_limit_of_the_rule() -> None:
    # Documented limit: only length and confidence separate the fish from
    # something else. A long, confident stay elsewhere is taken as the fish.
    recording = _recording()
    recording["detection_confidence"][LONG_FALSE[0] : LONG_FALSE[1]] = 0.8

    selection = select_motion_weighted_frames(**recording, parameters=PARAMS)

    assert selection.counts["accepted_segments"] == 5


def test_the_classes_counts_spacing_and_order_are_as_asked() -> None:
    recording = _recording()

    selection = select_motion_weighted_frames(**recording, parameters=PARAMS)

    chosen = np.asarray(selection.source_frame_indices)
    centre = recording["centre_xy"]
    assert np.all(np.diff(chosen) >= PARAMS.min_gap_frames)
    assert selection.counts["moving_selected"] == 30
    assert selection.counts["still_selected"] == 15
    assert selection.motion_classes.count("moving") == 30
    assert selection.motion_classes.count("still") == 15
    for frame, label, score in zip(
        chosen.tolist(), selection.motion_classes, selection.motion_scores_px
    ):
        expected = float(np.hypot(*(centre[frame + 5] - centre[frame - 5])))
        assert score == pytest.approx(expected, abs=1e-3)
        assert label == ("moving" if expected > 12.0 else "still")
    # Spread through the recording, not bunched at one end.
    for low, high in ((0, 3000), (3000, 6000), (6000, 9000)):
        moving = [
            frame
            for frame, label in zip(chosen.tolist(), selection.motion_classes)
            if label == "moving" and low <= frame < high
        ]
        assert len(moving) >= 5
    validate_sampled_training_frame_list(
        list(selection.source_frame_indices), source_frame_count=ROWS, skip_tail_frames=0
    )


def test_the_same_input_gives_the_same_frames_and_a_seed_changes_the_pick() -> None:
    recording = _recording()

    first = select_motion_weighted_frames(**recording, parameters=PARAMS)
    again = select_motion_weighted_frames(**recording, parameters=PARAMS)
    reseeded = select_motion_weighted_frames(
        **recording,
        parameters=MotionWeightedSelectionParameters(
            **{**PARAMS.__dict__, "seed": 1}
        ),
    )

    assert first == again
    assert reseeded.source_frame_indices != first.source_frame_indices
    # The seed changes which eligible frames are picked, not which are eligible.
    for key in ("candidate_rows", "moving_candidate_rows", "accepted_segments"):
        assert reseeded.counts[key] == first.counts[key]


def test_a_still_fish_gives_fewer_moving_frames_and_says_so() -> None:
    rng = np.random.default_rng(3)
    centre = 1000.0 + rng.normal(0, 0.8, (2000, 2))
    centre[900:930] += np.linspace(0, 180, 30)[:, None]  # one bout
    centre[930:] += 180.0

    selection = select_motion_weighted_frames(
        frame_indices=np.arange(2000),
        has_usable_detection=np.ones(2000, dtype=bool),
        centre_xy=centre,
        detection_confidence=np.full(2000, 0.8),
        parameters=PARAMS,
    )

    assert 0 < selection.counts["moving_selected"] < 30
    assert selection.counts["still_selected"] == 15


def test_a_gap_in_the_frame_numbering_ends_a_segment() -> None:
    recording = _recording()
    recording["frame_indices"] = recording["frame_indices"].copy()
    recording["frame_indices"][4000:] += 50  # 50 frames never reached the table

    selection = select_motion_weighted_frames(**recording, parameters=PARAMS)

    for frame in selection.source_frame_indices:
        assert not 4000 - 16 <= frame < 4050 + 16


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"detection_confidence": np.full(ROWS, np.nan)}, "no recorded confidence"),
        ({"has_usable_detection": np.zeros(ROWS, dtype=bool)}, "No frame can be chosen"),
        ({"frame_indices": np.zeros(ROWS, dtype=np.int64)}, "strictly increasing"),
        ({"centre_xy": np.zeros((ROWS, 3))}, "one entry per row"),
    ],
)
def test_inputs_that_cannot_be_judged_are_refused(
    change: dict[str, np.ndarray], reason: str
) -> None:
    recording = {**_recording(), **change}

    with pytest.raises(ValueError, match=reason):
        select_motion_weighted_frames(**recording, parameters=PARAMS)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"moving_count": 0, "still_count": 0}, "at least one frame"),
        ({"moving_count": -1}, "must not be negative"),
        ({"moving_count": 2.5}, "whole number"),
        ({"context_half_window_frames": 3}, "at least motion_half_window_frames"),
        ({"min_segment_frames": 20}, "2 \\* context_half_window_frames \\+ 1"),
        ({"max_step_px": 0.0}, "positive number"),
        ({"moving_threshold_px": 5000.0}, "never be exceeded"),
        ({"min_segment_median_confidence": 1.5}, "within 0 to 1"),
        ({"min_gap_frames": 0}, "min_gap_frames"),
    ],
)
def test_parameters_that_make_no_sense_are_refused(
    change: dict[str, object], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        MotionWeightedSelectionParameters(**{**PARAMS.__dict__, **change}).validated()


def _write_crop_meta(path: Path, recording: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "recording_frame_id",
                "stream_frame_id",
                "has_detection",
                "blank_frame",
                "detection_confidence",
                "crop_x",
                "crop_y",
                "crop_w",
                "crop_h",
                "detection_x",
                "detection_y",
                "detection_w",
                "detection_h",
                "crop_video_frame_index",
            ]
        )
        for row in range(recording["frame_indices"].shape[0]):
            x, y = recording["centre_xy"][row]
            usable = bool(recording["has_usable_detection"][row])
            writer.writerow(
                [
                    int(recording["frame_indices"][row]) + 1,
                    5000 + row,
                    int(usable),
                    int(not usable),
                    repr(float(recording["detection_confidence"][row])),
                    int(x) - 192,
                    int(y) - 192,
                    384,
                    384,
                    repr(float(x) - 60.0),
                    repr(float(y) - 70.0),
                    120.0,
                    140.0,
                    row,
                ]
            )


def _cli_args(crop_meta: Path, output: Path) -> list[str]:
    return [
        "--crop-meta",
        str(crop_meta),
        "--source-frame-count",
        str(ROWS),
        "--output",
        str(output),
        "--moving-count",
        "30",
        "--still-count",
        "15",
        "--min-segment-frames",
        "300",
    ]


def test_the_tool_writes_a_version_2_list_that_says_how_it_was_made(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    recording = _recording()
    crop_meta = tmp_path / "Cam1_crop_meta.csv"
    _write_crop_meta(crop_meta, recording)
    output = tmp_path / "lists" / "frames.json"

    assert cli.main(_cli_args(crop_meta, output)) == 0

    document = read_sampled_training_frame_list_document(output)
    expected = select_motion_weighted_frames(**recording, parameters=PARAMS)
    assert document.schema_version == 2
    assert document.source_frame_indices == expected.source_frame_indices
    selection = document.selection
    assert selection["method_id"] == MOTION_WEIGHTED_SELECTION_METHOD_ID
    assert selection["method_version"] == 1
    assert selection["parameters"] == PARAMS.__dict__
    assert selection["counts"] == expected.counts
    assert selection["frame_motion_class"] == list(expected.motion_classes)
    assert len(selection["frame_motion_score_px"]) == len(document.source_frame_indices)
    assert selection["source"] == {
        "crop_meta_path": str(crop_meta.resolve()),
        "crop_meta_sha256": hashlib.sha256(crop_meta.read_bytes()).hexdigest(),
        "crop_meta_row_count": ROWS,
        "source_frame_count": ROWS,
    }
    printed = json.loads(capsys.readouterr().out)
    assert printed["selected_frame_count"] == 45
    assert not list(output.parent.glob(".*"))


def test_the_tool_does_not_replace_an_existing_list(tmp_path: Path) -> None:
    crop_meta = tmp_path / "Cam1_crop_meta.csv"
    _write_crop_meta(crop_meta, _recording())
    output = tmp_path / "frames.json"
    output.write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        cli.main(_cli_args(crop_meta, output))

    assert output.read_text(encoding="utf-8") == "keep me"


def test_the_tool_refuses_a_list_the_video_is_too_short_for(tmp_path: Path) -> None:
    crop_meta = tmp_path / "Cam1_crop_meta.csv"
    _write_crop_meta(crop_meta, _recording())
    args = _cli_args(crop_meta, tmp_path / "frames.json")
    args[args.index("--source-frame-count") + 1] = "4000"

    with pytest.raises(ValueError, match="last frame that may be selected is 3999"):
        cli.main(args)

    assert not (tmp_path / "frames.json").exists()


def test_crop_metadata_without_confidence_is_refused(tmp_path: Path) -> None:
    recording = _recording()
    crop_meta = tmp_path / "Cam1_crop_meta.csv"
    _write_crop_meta(crop_meta, recording)
    rows = list(csv.reader(crop_meta.open(encoding="utf-8")))
    column = rows[0].index("detection_confidence")
    with crop_meta.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(
            [value for index, value in enumerate(row) if index != column]
            for row in rows
        )

    with pytest.raises(ValueError, match="no recorded confidence"):
        cli.main(_cli_args(crop_meta, tmp_path / "frames.json"))
