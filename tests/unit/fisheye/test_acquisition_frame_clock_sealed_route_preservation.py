"""The sealed route's frame clock, pinned byte for byte.

These digests were captured at 28f1b02f5, before the clock owner gained a
loader for recordings made with another Orange version
(docs/design/2026-12-24-external-orange-intake, rollout step 2). They are the
proof that the new loader changed nothing for the lab's own Orange: the record
and its sha256 under schema v1 and v2, for each kind of camera surface the
sealed route produces, and for a table shaped like the other Orange's when it
is read with no producer profile.

A digest here changes only when the sealed route's persisted clock grammar
changes, which needs its own versioned decision.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import zarr

from fisheye.shared import acquisition_frame_clock as clock
from fisheye.shared.acquisition_frame_clock import (
    acquisition_frame_clock_sha256,
    acquisition_frame_clock_source_sha256,
    import_acquisition_frame_clock,
    load_acquisition_frame_clock_source,
)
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
    "rob_minimal_shaped_without_a_profile": (
        _rob_minimal_shaped,
        "producer_passthrough_epoch_not_established",
        {
            1: "06e675b2551489eaf6e607952ec66c50a1d550c61983c03ffdbed30a7acce215",
            2: "d7cbe63b0942a5b1890d7cb012d0f455ac0f09fb49a017a1a523e79199b6dcb0",
        },
    ),
}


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
