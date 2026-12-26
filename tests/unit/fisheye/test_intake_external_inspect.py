"""``inspect-external``: read-only report on a recording from another Orange.

docs/design/2026-12-24-external-orange-intake, rollout step 1. The fixture is
shaped like what branch ``rob_minimal`` writes: ``Cam<serial>.mp4`` and
``Cam<serial>_meta.csv`` in one folder, and nothing else. The video bytes are
a placeholder; the container probe is supplied by the test, so no media tool
is needed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from fisheye.intake import __main__ as intake_cli
from fisheye.intake import inspect_external
from fisheye.intake.external import (
    CAMERA_EPOCH_STATUS,
    INSPECTION_SCHEMA,
    MEANING,
    MISSING_REASON,
    ORIGIN_MEASURED,
    ORIGIN_MISSING,
    ORIGIN_SOURCE_FILE,
    UNRECOGNISED_FILES_LISTED,
    WRITES,
)
from fisheye.intake.outcomes import EXIT_DONE, EXIT_REFUSED, IntakeRefused
from fisheye.shared.external_producer_profiles import (
    EARLIEST_PLAUSIBLE_WALL_CLOCK_NS,
    ORANGE_ROB_MINIMAL_V1,
    PRODUCER_PROFILES,
    UnknownProducerProfile,
    producer_profile,
)
from fisheye.shared.recording_transfer_snapshot import CONTROL_DIR, MARKER_NAME

REPO = Path(__file__).resolve().parents[3]
PROFILE = "orange_rob_minimal_v1"
SERIAL = "2002743"
ROWS = 40
HEADER = "frame_id,timestamp,timestamp_sys,ptp_offset"
# The first row of the real recording this route was designed on.
CAMERA_T0 = 1794438357568400662
SYSTEM_T0 = 6069184673954
STEP_NS = 33_333_400


def _rows(count: int = ROWS) -> list[list[int]]:
    return [[i, CAMERA_T0 + i * STEP_NS, SYSTEM_T0 + i * STEP_NS, -480] for i in range(count)]


def _write_table(path: Path, rows: list[list[int]], header: str = HEADER) -> None:
    path.write_text(header + "\n" + "".join(",".join(map(str, row)) + "\n" for row in rows))


def _folder(tmp_path: Path, rows: list[list[int]] | None = None, *, header: str = HEADER,
            name: str = "2026_11_11_18_05_57") -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / f"Cam{SERIAL}.mp4").write_bytes(b"placeholder video bytes")
    _write_table(folder / f"Cam{SERIAL}_meta.csv", _rows() if rows is None else rows, header)
    return folder


def _probe(frames: int = ROWS, fps: float | None = 30.0):
    def probe(_path: Path) -> dict:
        return {
            "width": 6400, "height": 6400, "total_frames": frames, "fps": fps,
            "codec": "hevc", "pix_fmt": "yuv420p", "video_color_range": "tv",
        }
    return probe


def _codes(inspection) -> list[str]:
    return [problem["code"] for problem in inspection.to_json()["problems"]]


def _listing(folder: Path) -> list[tuple[str, int, int]]:
    return sorted(
        (str(path.relative_to(folder.parent)), path.stat().st_size, path.stat().st_mtime_ns)
        for path in folder.parent.rglob("*")
    )


# ------------------------------------------------------------ the profile


def test_the_profile_states_what_rob_minimal_writes() -> None:
    profile = producer_profile(PROFILE)
    assert profile is ORANGE_ROB_MINIMAL_V1 and list(PRODUCER_PROFILES) == [PROFILE]
    assert ",".join(profile.frame_table_header) == HEADER
    assert [column.name for column in profile.columns] == list(profile.frame_table_header)
    assert profile.video_name(SERIAL) == f"Cam{SERIAL}.mp4"
    assert profile.frame_table_name(SERIAL) == f"Cam{SERIAL}_meta.csv"
    assert profile.keyframe_name(SERIAL) == f"Cam{SERIAL}_keyframe.csv"
    assert profile.video_name_pattern.fullmatch(f"Cam{SERIAL}.mp4").group("serial") == SERIAL
    assert profile.video_name_pattern.fullmatch(f"Cam{SERIAL}_meta.csv") is None
    # The exact source this profile was read from; a new source is a new profile.
    assert profile.source_commit == "34d0021260ce8ef690004f34bd078de2e7ee7a33"
    assert (profile.source_repository, profile.source_branch) == (
        "moments-behavior/orange", "rob_minimal",
    )
    described = profile.to_json()
    assert described["selection"] == "chosen_by_the_person_starting_the_import_not_proven"
    # Every rule the inspection applies is stated in the report.
    assert described["rules"] == {
        "camera_serial_pattern": "[0-9A-Za-z-]+",
        "system_timestamp_exclusive_max_ns": EARLIEST_PLAUSIBLE_WALL_CLOCK_NS,
        "camera_step_tolerance_fraction": 0.5,
        "camera_rate_tolerance_fraction": 0.01,
    }
    assert {column["value"] for column in described["columns"]} == {"integer"}
    # The statement the sealed route's clock path would get wrong for this producer.
    system = next(column for column in profile.columns if column.name == "timestamp_sys")
    assert "CLOCK_MONOTONIC_RAW" in system.meaning and "not a date" in system.meaning
    assert "CLOCK_REALTIME" not in json.dumps(described)


def test_the_profile_states_what_the_producer_does_to_pixels() -> None:
    """Read from rob_minimal at the profile's commit: src/gpu_video_encoder.cpp:31
    and :188-193, src/video_capture.cpp:31. The range is not established, and
    the name a store records is this producer's own, never the lab Orange's."""

    pixels = producer_profile(PROFILE).to_json()["pixels"]

    assert pixels == {
        "pixel_contract_name": "orange_rob_minimal_abgr_encoder_luma_uint8_v1",
        "encoder_input_format": "NV_ENC_BUFFER_FORMAT_ABGR",
        "mono_frame_path": "single_channel_frame_copied_to_four_channels",
        "colour_frame_path": "bayer_frame_debayered_to_rgba",
        "frame_path_selected_by": "camera_config.color",
        "frame_path_kept_in_the_recording": False,
        "contract_frame_path": "mono_frame_path",
        "contract_frame_path_evidence": "chroma_planes_neutral_measured_at_import",
        "luma_conversion": "by_the_hardware_encoder_from_the_four_channel_buffer",
        "colour_range_set_by_producer": False,
        "luma_range_mapping": "not_established",
        "stored_values": "decoded_luma_plane_as_recorded_no_range_change",
        "source": (
            "src/gpu_video_encoder.cpp:31 (encoder input), :188-193 (the two frame "
            "paths); src/video_capture.cpp:31 (camera_config.color)"
        ),
    }
    name = pixels["pixel_contract_name"]
    assert "full" not in name and "limited" not in name
    # The lab Orange's labels, which a store of this producer must never carry.
    stated = json.dumps(pixels)
    for lab_label in ("orange_mono_pynvvc_luma", "orange.camera.mono8", "0_255", "full_range"):
        assert lab_label not in stated


def test_every_profile_names_a_pixel_contract() -> None:
    for profile in PRODUCER_PROFILES.values():
        assert profile.pixels.pixel_contract_name.strip() == profile.pixels.pixel_contract_name
        assert profile.pixels.pixel_contract_name
        assert profile.pixels.contract_frame_path in ("mono_frame_path", "colour_frame_path")


def test_there_is_no_default_profile_and_no_guessing(tmp_path: Path) -> None:
    with pytest.raises(UnknownProducerProfile, match="orange_rob_minimal_v1"):
        producer_profile("orange")
    with pytest.raises(UnknownProducerProfile):
        inspect_external(_folder(tmp_path), "orange", probe_video=_probe())


# ------------------------------------------------------------ a folder that fits


def test_a_rob_minimal_shaped_folder_fits_and_every_fact_names_its_origin(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    document = inspect_external(folder, PROFILE, probe_video=_probe()).to_json()

    assert document["schema"] == INSPECTION_SCHEMA
    assert document["fits_profile"] is True and document["problems"] == []
    assert document["writes"] == WRITES == "nothing_in_the_inspected_folder_or_any_store"
    # A fit is not an admission, and the report says so itself.
    assert document["meaning"] == MEANING and "not an admission" in MEANING
    assert document["symbolic_links"] == "not_followed"
    assert document["sealed_route_check"] == "names_in_the_folder_itself_only"
    assert document["dated_folder_name"] == folder.name
    assert document["unrecognised_files"] == []
    assert document["producer_profile"]["profile_id"] == PROFILE

    (camera,) = document["cameras"]
    assert camera["camera_serial"] == SERIAL and camera["keyframe_file"] is None
    facts = camera["facts"]

    video = facts["video"]
    assert video["origin"] == ORIGIN_MEASURED
    assert video["value"]["size_bytes"] == len(b"placeholder video bytes")
    assert video["value"]["frame_count"] == ROWS
    assert video["value"]["frame_count_source"] == "container_metadata_not_a_decode"
    assert (video["value"]["codec"], video["value"]["width"], video["value"]["color_range"]) == (
        "hevc", 6400, "tv",
    )
    # A 794 GB video is not read unless asked for.
    assert video["value"]["sha256"] is None
    assert video["value"]["sha256_status"] == "not_measured_by_this_inspection"

    assert facts["camera_serial"] == {
        "origin": ORIGIN_SOURCE_FILE, "value": SERIAL, "source": f"file name Cam{SERIAL}.mp4",
    }
    table = facts["frame_table"]
    assert table["origin"] == ORIGIN_SOURCE_FILE and table["value"]["header"] == HEADER
    assert table["value"]["sha256"] == hashlib.sha256(
        (folder / f"Cam{SERIAL}_meta.csv").read_bytes()
    ).hexdigest()
    assert table["value"]["column_values"] == {
        "rows": ROWS,
        "row_width_mismatches": 0,
        "blank_values": dict.fromkeys(HEADER.split(","), 0),
        "values_not_an_integer": dict.fromkeys(HEADER.split(","), 0),
        "parseable": True,
    }

    continuity = facts["frame_continuity"]
    assert continuity["origin"] == ORIGIN_MEASURED
    assert continuity["value"]["frame_table_rows"] == ROWS
    assert continuity["value"]["rows_equal_video_frames"] is True
    assert (continuity["value"]["first_frame_id"], continuity["value"]["last_frame_id"]) == (0, ROWS - 1)
    assert continuity["value"]["frame_id_gaps"] == 0
    assert continuity["value"]["camera_step_ns"]["steps_outside_tolerance"] == 0
    assert continuity["value"]["camera_step_ns"]["median"] == STEP_NS
    # The reference is the video's frame rate, not the table's own median.
    assert continuity["value"]["camera_step_ns"]["nominal_frame_period"] == pytest.approx(1e9 / 30.0)
    assert continuity["value"]["camera_step_ns"]["nominal_source"] == "video_container_frame_rate"
    assert continuity["value"]["system_timestamps_missing"] == 0
    assert continuity["value"]["system_timestamp_minimum_ns"] == SYSTEM_T0
    assert continuity["value"]["system_timestamp_decreasing_steps"] == 0
    assert continuity["value"]["system_timestamp_maximum_ns"] < EARLIEST_PLAUSIBLE_WALL_CLOCK_NS

    start = facts["recording_start"]
    assert start["origin"] == ORIGIN_SOURCE_FILE
    assert start["value"] == {
        "first_camera_timestamp_ns": CAMERA_T0, "epoch_status": CAMERA_EPOCH_STATUS,
    }


def test_what_the_producer_does_not_write_is_missing_with_a_reason(tmp_path: Path) -> None:
    facts = inspect_external(_folder(tmp_path), PROFILE, probe_video=_probe()).to_json()[
        "cameras"
    ][0]["facts"]
    for name in ("acquisition_session_id", "camera_settings", "orange_version", "rig", "arena",
                 "dish", "subject", "experiment_context"):
        fact = facts[name]
        assert fact["origin"] == ORIGIN_MISSING and fact["reason"] == MISSING_REASON, name
        assert "value" not in fact, name  # never an empty field a reader could take for a default
    assert facts["experiment_context"]["experiment_context_status"] == "absent"
    # Step 1 mints nothing: the session id is reported as missing, not invented.
    assert "mints" in facts["acquisition_session_id"]["note"]


def test_the_inspection_writes_nothing(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    before = _listing(folder)
    inspect_external(folder, PROFILE, probe_video=_probe(), hash_video=True)
    inspect_external(folder, PROFILE, probe_video=_probe(ROWS + 1))  # a refused folder too
    assert _listing(folder) == before


def test_the_video_checksum_is_measured_only_when_asked(tmp_path: Path) -> None:
    video = inspect_external(_folder(tmp_path), PROFILE, probe_video=_probe(), hash_video=True).to_json()[
        "cameras"
    ][0]["facts"]["video"]["value"]
    assert video["sha256"] == hashlib.sha256(b"placeholder video bytes").hexdigest()
    assert video["sha256_status"] == "measured"


def test_files_the_profile_does_not_name_are_listed_and_not_a_problem(tmp_path: Path) -> None:
    folder = _folder(tmp_path, name="forSomeone")
    (folder / "imaging-params.png").write_bytes(b"png")
    (folder / f"Cam{SERIAL}_keyframe.csv").write_text("0\n")
    document = inspect_external(folder, PROFILE, probe_video=_probe()).to_json()
    assert document["fits_profile"] is True
    assert document["unrecognised_files"] == ["imaging-params.png"]
    assert document["dated_folder_name"] is None
    assert document["cameras"][0]["keyframe_file"] == f"Cam{SERIAL}_keyframe.csv"


def test_two_cameras_in_one_folder_are_reported_separately(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (folder / "Cam2002744.mp4").write_bytes(b"second")
    _write_table(folder / "Cam2002744_meta.csv", _rows())
    document = inspect_external(folder, PROFILE, probe_video=_probe()).to_json()
    assert [camera["camera_serial"] for camera in document["cameras"]] == [SERIAL, "2002744"]
    assert document["fits_profile"] is True


# ------------------------------------------------------------ folders that do not fit


def _gap(rows):
    del rows[10]  # the encoder queue refused a frame: frame_id jumps 9 -> 11
    return rows


def _camera_drop(rows):
    for row in rows[20:]:
        row[1] += STEP_NS  # the camera dropped a frame: one doubled step, no frame_id gap
    return rows


def _date_like_system_clock(rows):
    for row in rows:
        row[2] = CAMERA_T0 + row[0] * STEP_NS  # a wall-clock date, as the lab's own Orange writes
    return rows


def _from_one(rows):
    for row in rows:
        row[0] += 1
    return rows


def _blank(column: int, every: int = 1):
    def mutate(rows):
        for row in rows[::every]:
            row[column] = ""
        return rows
    return mutate


def _system_clock(value):
    def mutate(rows):
        for row in rows:
            row[2] = value(row[0])
        return rows
    return mutate


def _one_nanosecond_apart(rows):
    for row in rows:
        row[1] = CAMERA_T0 + row[0]
    return rows


def _camera_at_25_per_second(rows):
    for row in rows:
        row[1] = CAMERA_T0 + row[0] * 40_000_000
    return rows


def _text_in(column: int):
    def mutate(rows):
        for row in rows:
            row[column] = "hello"
        return rows
    return mutate


def _two_extra_values(rows):
    return [row + [7, 8] for row in rows]


def _written_as(column: int, text):
    def mutate(rows):
        for row in rows:
            row[column] = text(row[column])
        return rows
    return mutate


@pytest.mark.parametrize(
    "mutate, frames, codes",
    [
        (lambda rows: rows, ROWS + 1, ["frame_count_mismatch"]),
        # timestamp_sys must behave as the profile says: a counter since
        # start-up, in every row, never negative, never going back.
        (_blank(2), ROWS, ["frame_table_value_missing", "system_timestamp_missing"]),
        (_blank(2, every=2), ROWS, ["frame_table_value_missing", "system_timestamp_missing"]),
        (_system_clock(lambda _i: -5), ROWS, ["system_timestamp_negative"]),
        (_system_clock(lambda i: SYSTEM_T0 - i * STEP_NS), ROWS, ["system_timestamp_decreases"]),
        # The camera step is judged against the video's frame rate.
        (_one_nanosecond_apart, ROWS, ["camera_rate_differs_from_video_frame_rate"]),
        (_camera_at_25_per_second, ROWS, ["camera_rate_differs_from_video_frame_rate"]),
        # Every column the profile states is checked, not only the three published.
        (_text_in(3), ROWS, ["frame_table_value_not_an_integer"]),
        (_blank(3), ROWS, ["frame_table_value_missing"]),
        (_blank(1), ROWS, ["frame_table_value_missing", "camera_timestamp_missing"]),
        (_two_extra_values, ROWS, ["frame_table_row_width_mismatch"]),
        # An integer is what the producer writes: digits with an optional minus
        # sign. Forms only Python's int() takes are another producer's.
        (_written_as(3, lambda value: f"+{abs(value)}"), ROWS, ["frame_table_value_not_an_integer"]),
        (_written_as(3, lambda value: "-4_80"), ROWS, ["frame_table_value_not_an_integer"]),
        (_written_as(3, lambda value: f" {value}"), ROWS, ["frame_table_value_not_an_integer"]),
        (_written_as(0, lambda value: f"0{value}" if value else "00"), ROWS,
         ["frame_table_value_not_an_integer"]),
        # A frame the encoder refused is missing from the table and the video
        # alike: the counter skips and the camera step across it doubles.
        (_gap, ROWS - 1, ["frame_id_gap", "camera_timestamp_step_out_of_tolerance"]),
        (_camera_drop, ROWS, ["camera_timestamp_step_out_of_tolerance"]),
        (_date_like_system_clock, ROWS, ["system_timestamp_is_a_date"]),
        (_from_one, ROWS, ["frame_id_does_not_start_at_zero"]),
        (lambda rows: [], 0, ["frame_table_empty"]),
    ],
)
def test_a_frame_table_that_breaks_a_continuity_rule_does_not_fit(
    tmp_path: Path, mutate, frames, codes
) -> None:
    inspection = inspect_external(
        _folder(tmp_path, mutate(_rows())), PROFILE, probe_video=_probe(frames)
    )
    assert _codes(inspection) == codes
    assert inspection.fits_profile is False
    assert inspection.to_json()["problems"][0]["camera"] == SERIAL


def test_a_header_the_profile_does_not_write_is_refused_not_parsed(tmp_path: Path) -> None:
    folder = _folder(tmp_path, header="recording_frame_id,timestamp,timestamp_sys")
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["frame_table_header_mismatch"]
    facts = inspection.to_json()["cameras"][0]["facts"]
    assert "frame_continuity" not in facts and "recording_start" not in facts


def test_a_video_without_its_frame_table_does_not_fit(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (folder / f"Cam{SERIAL}_meta.csv").unlink()
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["frame_table_missing"]
    assert inspection.to_json()["cameras"][0]["facts"]["frame_table"]["origin"] == ORIGIN_MISSING


def test_a_frame_table_without_its_video_does_not_fit(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    _write_table(folder / "Cam999_meta.csv", _rows())
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["camera_file_without_video"]
    assert inspection.to_json()["problems"][0]["camera"] == "999"


def test_a_folder_with_no_camera_video_does_not_fit(tmp_path: Path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "notes.txt").write_text("nothing here")
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["no_camera_video"] and inspection.to_json()["cameras"] == []


def test_a_video_the_probe_cannot_read_does_not_fit(tmp_path: Path) -> None:
    inspection = inspect_external(_folder(tmp_path), PROFILE, probe_video=lambda _path: {})
    assert _codes(inspection) == [
        "video_unreadable", "video_frame_count_unknown", "video_frame_rate_unknown",
    ]


def test_a_video_that_states_no_frame_rate_does_not_fit(tmp_path: Path) -> None:
    inspection = inspect_external(_folder(tmp_path), PROFILE, probe_video=_probe(fps=None))
    assert _codes(inspection) == ["video_frame_rate_unknown"]


# A file that cannot be read is a property of the folder, the same on every
# attempt: a problem in the report (exit 65), never a failed run (exit 1).


def test_a_frame_table_that_is_not_utf8_is_a_problem_in_the_report(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.write_bytes(table.read_bytes() + b"40,\xff\xfe,1,-480\n")
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["frame_table_unreadable"]
    assert "frame_continuity" not in inspection.to_json()["cameras"][0]["facts"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_frame_table_that_cannot_be_opened_is_a_problem_in_the_report(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.chmod(0)
    try:
        inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    finally:
        table.chmod(0o644)
    assert _codes(inspection) == ["frame_table_unreadable"]
    assert inspection.to_json()["cameras"][0]["facts"]["frame_table"]["value"]["file"] == table.name


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_video_that_cannot_be_opened_is_a_problem_with_or_without_the_checksum(
    tmp_path: Path,
) -> None:
    folder = _folder(tmp_path)
    video = folder / f"Cam{SERIAL}.mp4"
    video.chmod(0)
    try:
        hashed = inspect_external(folder, PROFILE, probe_video=_probe(), hash_video=True)
    finally:
        video.chmod(0o644)
    assert _codes(hashed) == ["video_unreadable"]
    value = hashed.to_json()["cameras"][0]["facts"]["video"]["value"]
    assert value["sha256"] is None and value["sha256_status"] == "unreadable"


def test_a_first_line_with_no_line_end_is_read_only_so_far(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (folder / f"Cam{SERIAL}_meta.csv").write_bytes(b"x" * 9000)
    header = inspect_external(folder, PROFILE, probe_video=_probe()).to_json()[
        "cameras"
    ][0]["facts"]["frame_table"]["value"]["header"]
    assert header == "x" * 200 + "...(no line end in the first 4096 bytes)"


def test_a_long_first_line_that_ends_is_echoed_cut_short(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    table = folder / f"Cam{SERIAL}_meta.csv"
    table.write_text("y" * 3000 + "\n0,1,2,3\n")
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["frame_table_header_mismatch"]
    header = inspection.to_json()["cameras"][0]["facts"]["frame_table"]["value"]["header"]
    assert header == "y" * 200 + "..."


def test_a_long_first_line_is_reported_cut_short(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (folder / f"Cam{SERIAL}_meta.csv").write_bytes(b"x" * 5_000_000)
    document = inspect_external(folder, PROFILE, probe_video=_probe()).to_json()
    assert [problem["code"] for problem in document["problems"]] == ["frame_table_header_mismatch"]
    assert len(json.dumps(document)) < 20_000


def test_a_long_list_of_other_files_is_counted_and_cut_short(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    for index in range(UNRECOGNISED_FILES_LISTED + 25):
        (folder / f"other_{index:04d}.txt").write_text("")
    document = inspect_external(folder, PROFILE, probe_video=_probe()).to_json()
    assert document["fits_profile"] is True
    assert len(document["unrecognised_files"]) == UNRECOGNISED_FILES_LISTED
    assert document["unrecognised_file_count"] == UNRECOGNISED_FILES_LISTED + 25


@pytest.mark.parametrize("linked", [".mp4", "_meta.csv", "_keyframe.csv"])
def test_a_camera_file_that_is_a_symbolic_link_is_reported_and_not_read(
    tmp_path: Path, linked: str
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    folder = _folder(tmp_path)
    target = outside / f"Cam{SERIAL}{linked}"
    inside = folder / f"Cam{SERIAL}{linked}"
    if inside.exists():
        shutil.move(inside, target)
    else:
        target.write_text("0\n")
    inside.symlink_to(target)

    def probe(_path: Path) -> dict:
        raise AssertionError("a linked camera's video must not be probed")

    inspection = inspect_external(folder, PROFILE, probe_video=probe, hash_video=True)
    assert _codes(inspection) == ["camera_file_is_a_symbolic_link"]
    (camera,) = inspection.to_json()["cameras"]
    assert camera["facts"] == {} and camera["not_inspected"] == "camera_file_is_a_symbolic_link"


@pytest.mark.parametrize("name", [MARKER_NAME, CONTROL_DIR, "recording_session.json"])
def test_a_sealed_recording_belongs_on_the_sealed_route(tmp_path: Path, name: str) -> None:
    folder = _folder(tmp_path)
    if name == CONTROL_DIR:
        (folder / name).mkdir()
    else:
        (folder / name).write_text("{}")
    inspection = inspect_external(folder, PROFILE, probe_video=_probe())
    assert _codes(inspection) == ["belongs_on_the_sealed_route"]
    assert name in inspection.to_json()["problems"][0]["detail"]


def test_a_path_that_is_not_a_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IntakeRefused) as refused:
        inspect_external(tmp_path / "absent", PROFILE, probe_video=_probe())
    assert refused.value.code == "external_source_not_a_folder"


# ------------------------------------------------------------ the command line


def _main(capfd, monkeypatch, *argv: str, frames: int = ROWS) -> tuple[int, dict | None]:
    monkeypatch.setattr(
        "fisheye.shared.import_video_metadata.probe_ffprobe_video_metadata", _probe(frames)
    )
    # The retired store is refused by every command that needs a destination:
    # this one never asks for it.
    monkeypatch.setenv("PALETTE_RECORDINGS_ROOT", "/nvme1/recordings")
    code = intake_cli.main(list(argv))
    out = capfd.readouterr().out
    return code, (json.loads(out) if out else None)


def test_cli_prints_the_report_and_exits_0_when_the_folder_fits(tmp_path, capfd, monkeypatch) -> None:
    code, document = _main(capfd, monkeypatch, "inspect-external", str(_folder(tmp_path)),
                           "--producer-profile", PROFILE)
    assert code == EXIT_DONE
    assert document["schema"] == INSPECTION_SCHEMA and document["fits_profile"] is True


def test_cli_prints_the_report_and_exits_65_when_it_does_not(tmp_path, capfd, monkeypatch) -> None:
    code, document = _main(capfd, monkeypatch, "inspect-external", str(_folder(tmp_path)),
                           "--producer-profile", PROFILE, frames=ROWS + 3)
    assert code == EXIT_REFUSED
    assert document["schema"] == INSPECTION_SCHEMA and document["fits_profile"] is False
    assert [problem["code"] for problem in document["problems"]] == ["frame_count_mismatch"]


def test_cli_refuses_a_missing_folder_with_exit_65(tmp_path, capfd, monkeypatch) -> None:
    code, document = _main(capfd, monkeypatch, "inspect-external", str(tmp_path / "absent"),
                           "--producer-profile", PROFILE)
    assert code == EXIT_REFUSED
    assert document["schema"] == "palette.intake.error.v1"
    assert document["error"] == "external_source_not_a_folder"


@pytest.mark.parametrize(
    "argv",
    [
        ["inspect-external"],
        ["inspect-external", "somewhere"],  # no profile: there is no default
    ],
)
def test_cli_usage_errors_exit_2(argv, capfd) -> None:
    with pytest.raises(SystemExit) as exited:
        intake_cli.main(argv)
    assert exited.value.code == 2 and capfd.readouterr().out == ""


def test_the_help_names_every_profile_without_loading_the_profiles_module(capfd) -> None:
    assert intake_cli._KNOWN_PRODUCER_PROFILES == tuple(sorted(PRODUCER_PROFILES))
    with pytest.raises(SystemExit) as exited:
        intake_cli.main(["inspect-external", "--help"])
    shown = capfd.readouterr().out
    assert exited.value.code == 0
    assert all(name in shown for name in PRODUCER_PROFILES)
    assert "writes nothing in the inspected folder" in " ".join(shown.split())


def test_an_unknown_profile_is_refused_before_any_reader_is_loaded() -> None:
    code = (
        "import sys\n"
        "from fisheye.intake.external import inspect_external\n"
        "from fisheye.shared.external_producer_profiles import UnknownProducerProfile\n"
        "try:\n"
        "    inspect_external('.', 'orange')\n"
        "except UnknownProducerProfile:\n"
        "    loaded = [m for m in ('cupy', 'cv2', 'zarr', 'fisheye.shared.import_video_metadata',\n"
        "                          'fisheye.shared.acquisition_frame_clock') if m in sys.modules]\n"
        "    sys.exit(1 if loaded else 0)\n"
        "sys.exit(2)\n"
    )
    result = subprocess.run([str(REPO / "scripts/py"), "-c", code], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr


def test_the_package_offers_both_inspection_names_on_first_use() -> None:
    import fisheye.intake as package
    from fisheye.intake import ExternalInspection
    from fisheye.intake.external import ExternalInspection as owner

    assert ExternalInspection is owner and package.inspect_external is inspect_external
    assert {"ExternalInspection", "inspect_external"} <= set(dir(package))
    with pytest.raises(AttributeError):
        package.no_such_name


def test_cli_refuses_an_unknown_profile_and_lists_the_known_ones(tmp_path, capfd, monkeypatch) -> None:
    code, document = _main(capfd, monkeypatch, "inspect-external", str(_folder(tmp_path)),
                           "--producer-profile", "orange")
    assert code == EXIT_REFUSED
    assert document["error"] == "unknown_producer_profile"
    assert PROFILE in json.dumps(document)


def test_cli_reports_an_unreadable_table_with_exit_65_not_a_failed_run(tmp_path, capfd, monkeypatch) -> None:
    folder = _folder(tmp_path)
    (folder / f"Cam{SERIAL}_meta.csv").write_bytes(HEADER.encode() + b"\n0,\xff,1,-480\n")
    code, document = _main(capfd, monkeypatch, "inspect-external", str(folder),
                           "--producer-profile", PROFILE, frames=1)
    assert code == EXIT_REFUSED and document["schema"] == INSPECTION_SCHEMA
    assert [problem["code"] for problem in document["problems"]] == ["frame_table_unreadable"]


def test_the_command_writes_nothing_anywhere_it_could(tmp_path: Path) -> None:
    """Run the real command in a process whose working, home and temporary
    folders are empty, with the real media probe on a placeholder video. The
    inspected folder is unchanged, the working and temporary folders stay
    empty, and no file appears in the home folder.

    One thing does appear there on a machine with the GPU array library: its
    own empty cache folder, made when the shared frame-table and video readers
    import it, as in every Palette command. It is pinned here so that anything
    more is caught."""

    folder = _folder(tmp_path)
    places = {name: tmp_path / name for name in ("cwd", "home", "tmp")}
    for place in places.values():
        place.mkdir()
    before = sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                    for path in folder.iterdir())
    environment = {
        **os.environ,
        "HOME": str(places["home"]), "TMPDIR": str(places["tmp"]),
        "XDG_CACHE_HOME": str(places["home"] / ".cache"),
        "PALETTE_RECORDINGS_ROOT": "/nvme1/recordings",
    }
    result = subprocess.run(
        [str(REPO / "scripts/py"), "-m", "fisheye.intake", "inspect-external", str(folder),
         "--producer-profile", PROFILE, "--hash-video"],
        capture_output=True, text=True, timeout=300, cwd=places["cwd"], env=environment,
    )
    document = json.loads(result.stdout)
    # A placeholder is not a video: the real probe says so and the folder does not fit.
    assert result.returncode == EXIT_REFUSED, result.stderr
    assert "video_unreadable" in [problem["code"] for problem in document["problems"]]
    assert sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                  for path in folder.iterdir()) == before
    assert list(places["cwd"].iterdir()) == [] and list(places["tmp"].iterdir()) == []
    in_home = sorted(str(path.relative_to(places["home"])) for path in places["home"].rglob("*"))
    assert in_home in ([], [".cupy", ".cupy/kernel_cache"]), in_home


def test_the_sealed_route_imports_without_the_inspection_modules() -> None:
    """An error in this read-only command's modules must not stop the cron's
    subcommands: neither the package nor its command line loads them."""

    code = (
        "import sys, fisheye.intake, fisheye.intake.__main__ as cli\n"
        "cli._parser()\n"
        "loaded = [m for m in ('fisheye.intake.external',\n"
        "                      'fisheye.shared.external_producer_profiles') if m in sys.modules]\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    result = subprocess.run([str(REPO / "scripts/py"), "-c", code], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr


def test_importing_the_intake_package_stays_light() -> None:
    """The cron's ``discover`` imports this package; the inspection's video and
    frame-table readers must not be loaded with it."""

    code = (
        "import sys, fisheye.intake\n"
        "heavy = [m for m in ('cv2', 'zarr', 'fisheye.shared.import_video_metadata',\n"
        "                     'fisheye.shared.acquisition_frame_clock') if m in sys.modules]\n"
        "sys.exit(1 if heavy else 0)\n"
    )
    result = subprocess.run([str(REPO / "scripts/py"), "-c", code], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
