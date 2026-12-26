"""The sealed route's frame clock, pinned byte for byte.

These digests were captured at 28f1b02f5, before the clock owner gained a
loader for recordings made with another Orange version
(docs/design/2026-12-24-external-orange-intake, rollout step 2). They are the
proof that the new loader changed nothing for the lab's own Orange: the record
and its sha256 under schema v1 and v2, for each kind of camera surface the
sealed route produces.

One case captured then is no longer a record: a table with the other Orange's
columns, read by the sealed route with no producer profile, used to publish
under the lab Orange's statements (v1 06e675b25514..., v2 d7cbe63b0942...).
That record was false for its producer, and the sealed route now refuses the
table. This is a deliberate tightening, tested at the end of this file; no
lab frame table has those columns (1,635 tables read on 2026-12-25 in the
recording store and the folders beside it; their distinct headers are listed
in LAB_FRAME_TABLE_HEADERS).

A digest here changes only when the sealed route's persisted clock grammar
changes, which needs its own versioned decision.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys

import pytest
import zarr

from fisheye.shared import acquisition_frame_clock as clock
from fisheye.shared.acquisition_frame_clock import (
    AcquisitionFrameClockError,
    acquisition_frame_clock_sha256,
    acquisition_frame_clock_source_sha256,
    import_acquisition_frame_clock,
    load_acquisition_frame_clock_source,
)
from fisheye.shared.external_producer_profiles import PRODUCER_PROFILES
from tests.unit.fisheye.test_acquisition_frame_clock_v2 import (
    CAMERA,
    _declaration,
    _recording,
)

# The record binds each source file's modification time, so the fixture files
# get a fixed one.
FIXED_MTIME_NS = 1_700_000_000_000_000_000

# The statement the sealed route records for ``timestamp_sys``: true for the
# lab's Orange, which reads CLOCK_REALTIME.
SEALED_SYSTEM_SURFACE = {
    "source_field": "timestamp_sys",
    "source_api": "clock_gettime(CLOCK_REALTIME)",
    "producer": "orange_acquisition_thread",
    "capture_point": "immediately_after_EVT_CameraGetFrame_returns",
    "clock_role": "host_wall_clock",
    "clock_domain": "host_CLOCK_REALTIME",
    "unit": "nanosecond",
    "time_reference_kind": "absolute_epoch",
    "origin": "1970-01-01T00:00:00_UTC",
    "timescale": "POSIX_UTC_excluding_leap_seconds",
    "semantic_status": "producer_declared_by_orange_code",
    "validity_array": "system_timestamp_valid",
}

ROB_MINIMAL_SERIAL = "2002743"
ROB_MINIMAL_ROWS = 4


def _fix_mtimes(recording: Path) -> None:
    for path in sorted(recording.rglob("*")):
        if path.is_file():
            os.utime(path, ns=(FIXED_MTIME_NS, FIXED_MTIME_NS))


def _passthrough(tmp_path: Path) -> tuple[Path, Path, str, int]:
    recording, video = _recording(tmp_path, block=None, ptp_summary=False)
    return recording, video, CAMERA, 4


def _inferred_tai(tmp_path: Path) -> tuple[Path, Path, str, int]:
    recording, video = _recording(tmp_path, block=None, ptp_summary=True)
    return recording, video, CAMERA, 4


def _orange_declared(tmp_path: Path) -> tuple[Path, Path, str, int]:
    recording, video = _recording(tmp_path, block=_declaration(), ptp_summary=True)
    return recording, video, CAMERA, 4


def _rob_minimal_shaped(tmp_path: Path) -> tuple[Path, Path, str, int]:
    """The other Orange's files, read by the sealed route with no profile."""

    recording = tmp_path / "recording"
    recording.mkdir()
    video = recording / f"Cam{ROB_MINIMAL_SERIAL}.mp4"
    video.write_bytes(b"video")
    rows = [
        f"{index},{1794438357568400662 + index * 33_333_400},"
        f"{6069184673954 + index * 33_333_400},-480\n"
        for index in range(ROB_MINIMAL_ROWS)
    ]
    video.with_name(f"Cam{ROB_MINIMAL_SERIAL}_meta.csv").write_text(
        "frame_id,timestamp,timestamp_sys,ptp_offset\n" + "".join(rows)
    )
    return recording, video, ROB_MINIMAL_SERIAL, ROB_MINIMAL_ROWS


# case -> (fixture, camera surface status, {schema version: record sha256})
GOLDEN = {
    "passthrough": (
        _passthrough,
        "producer_passthrough_epoch_not_established",
        {
            1: "1c0f560d1430844e610ffc0ff5a7bfad26d865f0c560c2fd1201aa84360b67fd",
            2: "c7c5c79257f43c104fb8228027bbae8d4365ec5065595ae99a7f9bdc9f92a884",
        },
    ),
    "inferred_tai": (
        _inferred_tai,
        "inferred_from_recording_evidence_not_sdk_declared",
        {
            1: "dde4b7f8eef619096405e70477aa2e96a024a95df3c84da4e565a852b8d66d15",
            2: "77f10ad99d86d0a7f2804c9317fd02e3eb2045b8e06273c07d3fe763d045d04a",
        },
    ),
    "orange_declared": (
        _orange_declared,
        "producer_declared_by_orange_ptp_time_properties",
        {
            1: "dde4b7f8eef619096405e70477aa2e96a024a95df3c84da4e565a852b8d66d15",
            2: "34d8cf9262d2a00164f10aad9348d62adcebc339b22d1fc3a8386e44c26a7a62",
        },
    ),
}

# Every distinct header of a lab frame table read on 2026-12-25: the 1,026
# full-frame and crop tables in the recording store, and 609 more in staging,
# staging_hold, old_videos and the scratch and smoke folders beside it. None is
# a producer profile's. (The only tables there with a profile's columns are the
# six in the two folders of recordings made with the other Orange.)
_CROP_COLUMNS = (
    "camera_frame_id,timestamp,timestamp_sys,has_detection,blank_frame,detection_confidence,"
    "crop_x,crop_y,crop_w,crop_h,detection_x,detection_y,detection_w,detection_h"
)
_RECT_COLUMNS = (
    ",crop_video_frame_index,crop_state,crop_rect_valid,crop_rect_coordinate_space,"
    "crop_rect_layout,crop_rect_semantics,detection_rect_valid,"
    "detection_rect_coordinate_space,detection_rect_layout,detection_rect_semantics,"
    "detection_source,selection_policy"
)
LAB_FRAME_TABLE_HEADERS = (
    "frame_id,timestamp,timestamp_sys",
    "frame_id,timestamp,timestamp_sys,recording_frame_id,local_frame_id,gop_index,"
    "frame_index_within_gop,source_gpu_id,assigned_gpu_id,assigned_shard_id,bytes",
    "recording_frame_id,local_frame_id," + _CROP_COLUMNS,
    "recording_frame_id,local_frame_id," + _CROP_COLUMNS + _RECT_COLUMNS,
    "recording_frame_id,local_frame_id," + _CROP_COLUMNS + _RECT_COLUMNS
    + ",session_crop_video_frame_index",
    "recording_frame_id,stream_frame_id," + _CROP_COLUMNS + _RECT_COLUMNS
    + ",session_crop_video_frame_index",
    "recording_frame_id,timestamp,timestamp_sys,stream_frame_id,gop_index,position_in_gop,"
    "source_gpu_id,assigned_gpu_id,assigned_shard_id,bytes",
)


def _source(tmp_path: Path, case: str):
    fixture, _status, _digests = GOLDEN[case]
    recording, video, camera_id, frames = fixture(tmp_path)
    _fix_mtimes(recording)
    source = load_acquisition_frame_clock_source(
        recording, camera_id=camera_id, video_path=video, expected_frame_count=frames
    )
    assert source is not None
    return recording, video, camera_id, frames, source


@pytest.mark.parametrize("case", sorted(GOLDEN))
@pytest.mark.parametrize("version", [1, 2])
def test_the_sealed_route_record_is_byte_for_byte_what_it_was(
    tmp_path: Path, case: str, version: int
) -> None:
    _fixture, status, digests = GOLDEN[case]
    *_rest, source = _source(tmp_path, case)

    record = clock._validate_record(clock._build_record(source, version))

    assert acquisition_frame_clock_sha256(record) == digests[version]
    assert acquisition_frame_clock_source_sha256(source, schema_version=version) == digests[version]
    assert record["clock_surfaces"]["system_timestamp_ns"] == SEALED_SYSTEM_SURFACE
    camera = record["clock_surfaces"]["camera_timestamp_ns"]
    # v1 never reads Orange's declaration: it records its own inference.
    expected = status
    if version == 1 and case == "orange_declared":
        expected = "inferred_from_recording_evidence_not_sdk_declared"
    assert camera["semantic_status"] == expected
    assert record["source"]["kind"] == "orange_camera_metadata_csv"
    assert source.system_timestamp_valid.all()


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_the_sealed_route_publishes_that_record(tmp_path: Path, case: str) -> None:
    _fixture, _status, digests = GOLDEN[case]
    recording, video, camera_id, frames, _source_ = _source(tmp_path, case)
    root = zarr.open_group(str(recording / "zarr" / "a.zarr"), mode="a", zarr_format=3)

    resolved = import_acquisition_frame_clock(
        root, recording_dir=recording, camera_id=camera_id, video_path=video,
        expected_frame_count=frames,
    )

    assert resolved is not None
    assert resolved.record_sha256 == digests[2]
    assert resolved.run_name == f"acquisition_frame_clock_{digests[2][:16]}"
    assert resolved.record["clock_surfaces"]["system_timestamp_ns"] == SEALED_SYSTEM_SURFACE


# ------------------------------------------------------------ the deliberate tightening


def _declare_in_manifest(recording: Path, video: Path) -> None:
    table = video.with_name(f"{video.stem}_meta.csv")
    declared = table.with_name("declared_clock.csv")
    table.rename(declared)
    (recording / "recording_manifest.json").write_text(json.dumps({
        "video_streams": {"streams": {"full": {
            "video": video.name, "frame_clock_metadata": declared.name,
        }}},
    }))


@pytest.mark.parametrize("declared_in_manifest", [False, True])
def test_the_sealed_route_refuses_a_table_with_another_oranges_columns(
    tmp_path: Path, declared_in_manifest: bool
) -> None:
    """Before, this table published with ``timestamp_sys`` stated as a wall
    clock. Both ways the sealed route finds a CSV refuse it, and nothing is
    published."""

    recording, video, camera_id, frames = _rob_minimal_shaped(tmp_path)
    if declared_in_manifest:
        _declare_in_manifest(recording, video)
    root = zarr.open_group(str(recording / "zarr" / "a.zarr"), mode="a", zarr_format=3)

    with pytest.raises(AcquisitionFrameClockError, match="orange_rob_minimal_v1"):
        load_acquisition_frame_clock_source(
            recording, camera_id=camera_id, video_path=video, expected_frame_count=frames
        )
    with pytest.raises(AcquisitionFrameClockError, match="another Orange version"):
        import_acquisition_frame_clock(
            root, recording_dir=recording, camera_id=camera_id, video_path=video,
            expected_frame_count=frames,
        )
    assert "analysis" not in root


def test_the_refusal_reads_the_columns_as_the_parser_does(tmp_path: Path) -> None:
    """The parser strips the names, so spaces around them do not get past."""

    recording, video, camera_id, frames = _rob_minimal_shaped(tmp_path)
    table = video.with_name(f"{video.stem}_meta.csv")
    lines = table.read_text().splitlines(keepends=True)
    table.write_text(" frame_id , timestamp, timestamp_sys ,ptp_offset \r\n" + "".join(lines[1:]))

    with pytest.raises(AcquisitionFrameClockError, match="orange_rob_minimal_v1"):
        load_acquisition_frame_clock_source(
            recording, camera_id=camera_id, video_path=video, expected_frame_count=frames
        )


@pytest.mark.parametrize("columns", [
    ("frame_id", "timestamp", "timestamp_sys", "ptp_offset", "extra"),
    ("frame_id", "timestamp", "timestamp_sys", "ptp_offset_ns"),
    ("frame_id", "timestamp", "ptp_offset", "timestamp_sys"),
    ("frame_id", "timestamp", "timestamp_sys", "PTP_OFFSET"),
])
def test_only_the_exact_columns_of_a_profile_are_refused(
    tmp_path: Path, columns: tuple[str, ...]
) -> None:
    recording, video, camera_id, frames = _rob_minimal_shaped(tmp_path)
    table = video.with_name(f"{video.stem}_meta.csv")
    rows = [dict(zip(("frame_id", "timestamp", "timestamp_sys", "ptp_offset"), line.split(",")))
            for line in table.read_text().splitlines()[1:]]
    table.write_text(",".join(columns) + "\n" + "".join(
        ",".join(row.get(name, "0") for name in columns) + "\n" for row in rows
    ))

    # Names are compared in order and with their case: these still load with
    # the lab Orange's statements, exactly as before this refusal existed.
    source = load_acquisition_frame_clock_source(
        recording, camera_id=camera_id, video_path=video, expected_frame_count=frames
    )
    assert source is not None and source.source_kind == "orange_camera_metadata_csv"


def test_no_producer_profile_has_the_columns_of_a_lab_frame_table() -> None:
    """A profile whose columns equalled a lab form would make the sealed route
    refuse the lab's own recordings. Such a producer needs another way to be
    told apart, decided before its profile is added."""

    assert [len(header.split(",")) for header in LAB_FRAME_TABLE_HEADERS] == [3, 11, 16, 28, 29, 29, 10]
    profile_headers = {",".join(profile.frame_table_header) for profile in PRODUCER_PROFILES.values()}
    assert profile_headers and not profile_headers & set(LAB_FRAME_TABLE_HEADERS)


@pytest.mark.parametrize("header", LAB_FRAME_TABLE_HEADERS)
def test_no_lab_frame_table_header_is_refused_as_another_oranges(
    tmp_path: Path, header: str
) -> None:
    table = tmp_path / "Cam1_meta.csv"
    table.write_text(header + "\n")
    clock._refuse_external_producer_frame_table(table)


# ------------------------------------------------------------ the sealed route stands alone

PROFILES_MODULE = "fisheye.shared.external_producer_profiles"


def test_the_refused_columns_are_the_profiles_own() -> None:
    """The clock module holds its own copy so the sealed route never loads
    the profiles. The copy may not drift from them."""

    assert dict(clock.EXTERNAL_PRODUCER_FRAME_TABLE_COLUMNS) == {
        tuple(profile.frame_table_header): profile.profile_id
        for profile in PRODUCER_PROFILES.values()
    }


@pytest.mark.parametrize("case", sorted(GOLDEN))
def test_the_sealed_route_never_loads_the_profiles_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A fault in the profiles module must not stop a lab import. ``None`` in
    ``sys.modules`` makes any import of the module raise."""

    monkeypatch.setitem(sys.modules, PROFILES_MODULE, None)
    with pytest.raises(ImportError):
        importlib.import_module(PROFILES_MODULE)

    recording, video, camera_id, frames, source = _source(tmp_path, case)
    assert acquisition_frame_clock_source_sha256(source, schema_version=2) == GOLDEN[case][2][2]
    root = zarr.open_group(str(recording / "zarr" / "a.zarr"), mode="a", zarr_format=3)
    resolved = import_acquisition_frame_clock(
        root, recording_dir=recording, camera_id=camera_id, video_path=video,
        expected_frame_count=frames,
    )
    assert resolved.record_sha256 == GOLDEN[case][2][2]


def test_the_sealed_route_refuses_the_columns_without_the_profiles_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, PROFILES_MODULE, None)
    recording, video, camera_id, frames = _rob_minimal_shaped(tmp_path)

    with pytest.raises(AcquisitionFrameClockError, match="orange_rob_minimal_v1"):
        load_acquisition_frame_clock_source(
            recording, camera_id=camera_id, video_path=video, expected_frame_count=frames
        )
