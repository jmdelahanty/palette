"""The frame clock of a recording made with another Orange version.

docs/design/2026-12-24-external-orange-intake, section 5 and rollout step 2:
the published clock takes its column meanings from the producer profile. The
camera timestamps are the camera clock with its epoch not established, the
system column is not published, and nothing about the sealed route changes
(``test_acquisition_frame_clock_sealed_route_preservation.py`` pins that).
"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import zarr

from fisheye.shared import acquisition_frame_clock as clock
from fisheye.shared.acquisition_frame_clock import (
    EXTERNAL_FRAME_TABLE_SOURCE_KIND,
    MISSING_TIMESTAMP_SENTINEL,
    AcquisitionFrameClockError,
    acquisition_frame_clock_sha256,
    acquisition_frame_clock_source_sha256,
    camera_tai_minus_utc,
    import_acquisition_frame_clock,
    load_acquisition_frame_clock_source,
    load_external_acquisition_frame_clock_source,
    load_published_acquisition_frame_clock,
    publish_acquisition_frame_clock,
    resolve_acquisition_frame_clock,
)
from fisheye.shared.external_producer_profiles import (
    ORANGE_ROB_MINIMAL_V1,
    PRODUCER_PROFILES,
    UnknownProducerProfile,
)
from tests.unit.fisheye.test_acquisition_frame_clock import _write_ptp_summary
from tests.unit.fisheye.test_acquisition_frame_clock_sealed_route_preservation import (
    SEALED_SYSTEM_SURFACE,
    _fix_mtimes,
    _rob_minimal_shaped,
)

REPO = Path(__file__).resolve().parents[3]
PROFILE = "orange_rob_minimal_v1"
SERIAL = "2002743"
ROWS = 40
HEADER = "frame_id,timestamp,timestamp_sys,ptp_offset"
# The first row of the real recording this route was designed on.
CAMERA_T0 = 1794438357568400662
SYSTEM_T0 = 6069184673954
STEP_NS = 33_333_400

# What the published record states for this class, verbatim.
CAMERA_SURFACE = {
    "source_field": "timestamp",
    "source_api": "Emergent::CEmergentFrame.timestamp",
    "producer": "camera_firmware_via_emergent_esdk",
    "orange_transformation": "none",
    "clock_role": "camera_embedded_frame_time",
    "clock_domain": "camera_hardware_clock",
    "unit": "nanosecond",
    "time_reference_kind": "device_defined_unknown_epoch",
    "origin": "unspecified",
    "timescale": "unspecified",
    "semantic_status": "producer_passthrough_epoch_not_established",
    "validity_array": "camera_timestamp_valid",
}
SYSTEM_SURFACE = {
    "source_field": "timestamp_sys",
    "source_api": "clock_gettime(CLOCK_MONOTONIC_RAW)",
    "producer": "orange_acquisition_thread",
    "capture_point": "after_EVT_CameraGetFrame_returns_and_the_PtpOffset_read",
    "clock_role": "host_monotonic_counter",
    "clock_domain": "host_CLOCK_MONOTONIC_RAW",
    "unit": "nanosecond",
    "time_reference_kind": "elapsed_time_since_host_start_up",
    "origin": "host_start_up_instant_not_recorded",
    "timescale": "none_not_a_calendar_time",
    "semantic_status": "producer_profile_declared_values_not_published",
    "validity_array": "system_timestamp_valid",
}


def _rows(count: int = ROWS, *, camera_t0: int = CAMERA_T0, system_t0: int = SYSTEM_T0,
          first_frame_id: int = 0) -> list[list[int]]:
    return [
        [first_frame_id + i, camera_t0 + i * STEP_NS, system_t0 + i * STEP_NS, -480]
        for i in range(count)
    ]


def _recording(tmp_path: Path, rows: list[list[int]] | None = None, *,
               header: str = HEADER) -> tuple[Path, Path]:
    recording = tmp_path / "recording"
    recording.mkdir(parents=True)
    (recording / f"Cam{SERIAL}.mp4").write_bytes(b"placeholder video bytes")
    table = recording / f"Cam{SERIAL}_meta.csv"
    table.write_text(
        header + "\n"
        + "".join(",".join(map(str, row)) + "\n" for row in (_rows() if rows is None else rows))
    )
    return recording, table


def _load(recording: Path, table: Path, *, profile: str = PROFILE, frames: int = ROWS,
          camera_id: str = SERIAL):
    return load_external_acquisition_frame_clock_source(
        recording, camera_id=camera_id, frame_table_path=table,
        producer_profile_id=profile, expected_frame_count=frames,
    )


def _root(recording: Path):
    return zarr.open_group(str(recording / "zarr" / "a.zarr"), mode="a", zarr_format=3)


# ------------------------------------------------------------ the profile owns the meaning


def test_the_profile_states_both_clock_surfaces() -> None:
    profile = ORANGE_ROB_MINIMAL_V1
    camera, system = profile.camera_timestamp_clock, profile.system_timestamp_clock
    # The camera statement is the one the sealed route already makes when it
    # cannot show the camera's epoch.
    assert {**camera.statement(), "validity_array": "camera_timestamp_valid"} == CAMERA_SURFACE
    assert CAMERA_SURFACE == clock._device_defined_camera_semantics(
        "producer_passthrough_epoch_not_established"
    )
    assert {**system.statement(), "validity_array": "system_timestamp_valid"} == SYSTEM_SURFACE
    assert camera.values_published is True and system.values_published is False
    described = profile.to_json()["frame_clock"]
    assert described["camera_timestamp_ns"] == {
        **camera.statement(), "values_published": True,
        "source": "src/video_capture.cpp:234-235, 280",
    }
    assert described["system_timestamp_ns"] == {
        **system.statement(), "values_published": False,
        "source": "src/video_capture.cpp:245-247",
    }
    assert "CLOCK_REALTIME" not in json.dumps(profile.to_json())


# ------------------------------------------------------------ a table that publishes


def test_a_rob_minimal_table_publishes_under_the_profiles_meanings(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    root = _root(recording)

    resolved = publish_acquisition_frame_clock(root, _load(recording, table))

    record = resolved.record
    assert (record["schema_id"], record["schema_version"]) == (
        "palette.acquisition_frame_clock.v2", 2,
    )
    assert (resolved.camera_id, resolved.row_count) == (SERIAL, ROWS)
    surfaces = record["clock_surfaces"]

    # The system surface is the profile's statement, and it is true of this producer.
    system = surfaces["system_timestamp_ns"]
    assert system == SYSTEM_SURFACE
    assert system != SEALED_SYSTEM_SURFACE
    stated = json.dumps(system)
    for false_for_this_producer in ("CLOCK_REALTIME", "host_wall_clock", "epoch", "1970", "UTC"):
        assert false_for_this_producer not in stated
    # The design's enforcement line: never CLOCK_REALTIME for this class.
    assert "CLOCK_REALTIME" not in json.dumps(record)

    # No system value is published: every row is not valid and holds the sentinel.
    run = root[resolved.group_path]
    assert not run["system_timestamp_valid"][:].any()
    assert run["system_timestamp_valid"][:].dtype == np.dtype(np.bool_)
    np.testing.assert_array_equal(
        run["system_timestamp_ns"][:], np.full(ROWS, MISSING_TIMESTAMP_SENTINEL, dtype=np.int64)
    )
    assert record["missing_timestamp_sentinel"] == int(MISSING_TIMESTAMP_SENTINEL)
    assert SYSTEM_T0 not in run["system_timestamp_ns"][:]

    # The camera surface: the camera clock, epoch not established, no offset.
    camera = surfaces["camera_timestamp_ns"]
    assert camera == {
        **CAMERA_SURFACE, "semantic_authority": "palette_inferred", "tai_minus_utc_seconds": None,
    }
    assert camera["semantic_status"] == "producer_passthrough_epoch_not_established"
    assert run["camera_timestamp_valid"][:].all()
    np.testing.assert_array_equal(
        run["camera_timestamp_ns"][:], [CAMERA_T0 + i * STEP_NS for i in range(ROWS)]
    )
    np.testing.assert_array_equal(run["recording_frame_id"][:], np.arange(ROWS))
    np.testing.assert_array_equal(run["parent_frame_index"][:], np.arange(ROWS))

    # Nothing is lost: the frame table is named with its size and checksum.
    data = table.read_bytes()
    assert record["source"] == {
        "kind": EXTERNAL_FRAME_TABLE_SOURCE_KIND,
        "locator": f"Cam{SERIAL}_meta.csv",
        "size_bytes": len(data),
        "mtime_ns": table.stat().st_mtime_ns,
    }
    evidence = record["clock_semantic_evidence"]
    assert evidence["frame_table"] == {
        "locator": f"Cam{SERIAL}_meta.csv",
        "size_bytes": len(data),
        "sha256": sha256(data).hexdigest(),
        "header": HEADER.split(","),
    }
    assert evidence["columns_kept_in_the_frame_table_only"] == ["timestamp_sys", "ptp_offset"]
    assert evidence["system_timestamp_values"] == "not_published_every_row_marked_not_valid"
    # The profile is recorded as chosen, with the source it was read from.
    assert evidence["producer_profile"] == {
        "profile_id": PROFILE,
        "source_repository": "moments-behavior/orange",
        "source_branch": "rob_minimal",
        "source_commit": "34d0021260ce8ef690004f34bd078de2e7ee7a33",
        "selection": "chosen_by_the_person_starting_the_import_not_proven",
    }
    assert evidence["column_meanings"] == "external_producer_profile"
    # No inference was made, and the lab Orange's declaration files were absent.
    assert evidence["camera_ptp_semantics_inferred"] is False
    assert evidence["camera_timescale_inference"] == "not_attempted_for_a_producer_profile"
    assert evidence["orange_declaration"] == {
        "present": False, "used": False, "reason": "no_recording_session_json",
        "manifest": None, "clock_key": None, "recording_started_at_utc": None,
    }
    assert evidence["palette_cross_check"] is None
    assert evidence["ptp_status_readback"]["present"] is False
    assert evidence["ptp_status_readback"]["stable_slave"] is None


def test_the_existing_validator_and_readers_accept_the_record(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    root = _root(recording)
    source = _load(recording, table)
    resolved = publish_acquisition_frame_clock(root, source)

    # The persisted grammar is the sealed route's: both record versions pass
    # the unchanged validator, and the published one is the v2 record.
    for version in (1, 2):
        record = clock._validate_record(clock._build_record(source, version))
        assert set(record) == set(resolved.record)
        assert record["clock_surfaces"]["system_timestamp_ns"] == SYSTEM_SURFACE
        assert acquisition_frame_clock_source_sha256(
            source, schema_version=version
        ) == acquisition_frame_clock_sha256(record)
    assert acquisition_frame_clock_source_sha256(source) == resolved.record_sha256
    assert clock._validate_record(resolved.record, resolved.record_sha256) == resolved.record

    assert resolve_acquisition_frame_clock(root) == resolved
    reopened = zarr.open_group(
        str(recording / "zarr" / "a.zarr"), mode="r", zarr_format=3, use_consolidated=False
    )
    assert resolve_acquisition_frame_clock(reopened) == resolved
    assert root.attrs["acquisition_frame_clock_sha256"] == resolved.record_sha256
    assert root.attrs["acquisition_frame_clock_available"] is True

    # No relation between the camera timestamps and UTC is claimed.
    assert camera_tai_minus_utc(resolved) == {"seconds": None, "authority": None}

    published, read_back = load_published_acquisition_frame_clock(root, recording_dir=recording)
    assert published == resolved
    assert read_back.source_path == table.resolve()
    assert read_back.source_kind == EXTERNAL_FRAME_TABLE_SOURCE_KIND
    assert not read_back.system_timestamp_valid.any()
    np.testing.assert_array_equal(read_back.camera_timestamp_ns, source.camera_timestamp_ns)


def test_publishing_the_same_table_twice_selects_the_same_run(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    first = publish_acquisition_frame_clock(_root(recording), _load(recording, table))

    again = publish_acquisition_frame_clock(_root(recording), _load(recording, table))

    assert again == first and again.record_sha256 == first.record_sha256
    parent = _root(recording)["analysis/acquisition_frame_clock_runs"]
    assert list(parent.group_keys()) == [first.run_name]
    assert first.run_name == f"acquisition_frame_clock_{first.record_sha256[:16]}"


# ------------------------------------------------------------ no inference, whatever the numbers


def _tai_like_rows() -> list[list[int]]:
    """Numbers the sealed route reads as a TAI camera beside a wall-clock host:
    a date in ``timestamp_sys`` and a camera 37 s ahead of it."""

    system_t0 = 1_784_662_711_195_121_161
    return _rows(camera_t0=system_t0 + 36_990_853_682, system_t0=system_t0)


def test_numbers_that_look_like_tai_do_not_upgrade_the_camera_surface(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path, _tai_like_rows())

    resolved = publish_acquisition_frame_clock(_root(recording), _load(recording, table))

    camera = resolved.record["clock_surfaces"]["camera_timestamp_ns"]
    assert camera["semantic_status"] == "producer_passthrough_epoch_not_established"
    assert (camera["timescale"], camera["origin"]) == ("unspecified", "unspecified")
    assert camera["tai_minus_utc_seconds"] is None
    assert camera_tai_minus_utc(resolved) == {"seconds": None, "authority": None}
    assert resolved.record["clock_surfaces"]["system_timestamp_ns"] == SYSTEM_SURFACE
    assert resolved.record["clock_semantic_evidence"]["camera_ptp_semantics_inferred"] is False
    assert not _root(recording)[resolved.group_path]["system_timestamp_valid"][:].any()


def test_the_lab_oranges_ptp_evidence_is_refused_not_used(tmp_path: Path) -> None:
    video = f"Cam{SERIAL}.mp4"
    # The sealed route infers TAI from exactly these files and numbers when
    # the table has the lab Orange's columns ...
    lab, _table = _recording(
        tmp_path / "lab", [row[:3] for row in _tai_like_rows()],
        header="frame_id,timestamp,timestamp_sys",
    )
    _write_ptp_summary(lab, camera_id=SERIAL)
    sealed = load_acquisition_frame_clock_source(
        lab, camera_id=SERIAL, video_path=lab / video, expected_frame_count=ROWS
    )
    assert sealed.clock_surfaces["camera_timestamp_ns"]["timescale"] == "IEEE-1588_PTP_TAI"

    # ... and the external loader does not read them: a recording that carries
    # them is not this producer's. With this producer's columns as well, the
    # recording is neither route's and no clock is published for it.
    recording, table = _recording(tmp_path / "mixed", _tai_like_rows())
    _write_ptp_summary(recording, camera_id=SERIAL)
    with pytest.raises(AcquisitionFrameClockError, match="belongs to the sealed route"):
        _load(recording, table)
    with pytest.raises(AcquisitionFrameClockError, match="another Orange version"):
        load_acquisition_frame_clock_source(
            recording, camera_id=SERIAL, video_path=recording / video, expected_frame_count=ROWS
        )


def test_a_recording_with_the_lab_oranges_session_manifest_is_refused(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    (recording / "recording_session.json").write_text("{}")
    with pytest.raises(AcquisitionFrameClockError, match="belongs to the sealed route"):
        _load(recording, table)


# ------------------------------------------------------------ no default, no guessing


def test_an_unknown_profile_is_refused_and_there_is_no_default(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    with pytest.raises(UnknownProducerProfile, match="orange_rob_minimal_v1"):
        _load(recording, table, profile="orange")
    with pytest.raises(UnknownProducerProfile):
        _load(recording, table, profile="")
    parameter = inspect.signature(load_external_acquisition_frame_clock_source).parameters[
        "producer_profile_id"
    ]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize(
    "header",
    [
        "recording_frame_id,timestamp,timestamp_sys",  # the lab Orange's table
        "frame_id,timestamp,timestamp_sys",
        "frame_id,timestamp,timestamp_sys,ptp_offset,extra",
        "frame_id,timestamp_sys,timestamp,ptp_offset",
        "frame_id, timestamp, timestamp_sys, ptp_offset",
    ],
)
def test_a_table_whose_header_is_not_the_profiles_is_refused(tmp_path: Path, header: str) -> None:
    recording, table = _recording(tmp_path, header=header)
    with pytest.raises(AcquisitionFrameClockError, match="producer profile orange_rob_minimal_v1"):
        _load(recording, table)
    assert not (recording / "zarr").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # Publishing the counter needs a versioned change to the clock record.
        ({"system_timestamp_clock": replace(
            ORANGE_ROB_MINIMAL_V1.system_timestamp_clock, values_published=True)},
         "must not publish its system timestamps"),
        ({"camera_timestamp_clock": replace(
            ORANGE_ROB_MINIMAL_V1.camera_timestamp_clock, values_published=False)},
         "must publish its camera timestamps"),
        ({"system_timestamp_clock": replace(
            ORANGE_ROB_MINIMAL_V1.system_timestamp_clock, source_field="ptp_offset")},
         "the frame-clock parser does not read"),
    ],
)
def test_a_profile_this_record_cannot_state_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict, message: str
) -> None:
    recording, table = _recording(tmp_path)
    monkeypatch.setitem(PRODUCER_PROFILES, "other_v1", replace(
        ORANGE_ROB_MINIMAL_V1, profile_id="other_v1", **change
    ))
    with pytest.raises(AcquisitionFrameClockError, match=message):
        _load(recording, table, profile="other_v1")


# ------------------------------------------------------------ the clock owner's existing rules


def test_the_existing_source_rules_still_refuse(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    with pytest.raises(AcquisitionFrameClockError, match="row count does not match"):
        _load(recording, table, frames=ROWS + 1)
    for frames in (0, -1, None, float(ROWS)):
        with pytest.raises(AcquisitionFrameClockError, match="positive exact frame count"):
            _load(recording, table, frames=frames)
    with pytest.raises(AcquisitionFrameClockError, match="exact camera_id"):
        _load(recording, table, camera_id=f" {SERIAL}")
    outside = tmp_path / "elsewhere_meta.csv"
    outside.write_bytes(table.read_bytes())
    with pytest.raises(AcquisitionFrameClockError, match="inside the recording"):
        _load(recording, outside)
    with pytest.raises(AcquisitionFrameClockError, match="inside the recording"):
        _load(recording, recording / "absent_meta.csv")


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_rows()[:10] + _rows()[11:], "zero-based video-frame domain"),  # a frame_id gap
        (_rows(first_frame_id=1), "zero-based video-frame domain"),  # not counted from 0
        (_rows()[:5] + [[5, CAMERA_T0, SYSTEM_T0, -480]] + _rows()[6:], "must be monotonic"),
    ],
)
def test_a_table_the_clock_record_cannot_describe_is_refused(
    tmp_path: Path, rows: list[list[int]], message: str
) -> None:
    recording, table = _recording(tmp_path, rows)
    with pytest.raises(AcquisitionFrameClockError, match=message):
        _load(recording, table, frames=len(rows))


def test_a_table_that_changes_while_it_is_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording, table = _recording(tmp_path)
    parse = clock.parse_acquisition_frame_clock_csv

    def parse_then_touch(path):
        parsed = parse(path)
        stat = Path(path).stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        return parsed

    monkeypatch.setattr(clock, "parse_acquisition_frame_clock_csv", parse_then_touch)
    with pytest.raises(AcquisitionFrameClockError, match="changed while it was being read"):
        _load(recording, table)


def test_a_table_that_cannot_be_decoded_is_a_refusal_not_a_crash(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path)
    table.write_bytes(table.read_bytes() + b"40,\xff\xfe,1,-480\n")

    with pytest.raises(AcquisitionFrameClockError, match="could not be read: UnicodeDecodeError"):
        _load(recording, table, frames=ROWS + 1)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_table_that_cannot_be_opened_is_a_refusal_not_a_crash(tmp_path: Path) -> None:
    """The read-error arm of the loader's own refusal: a table whose
    permissions forbid reading it."""

    recording, table = _recording(tmp_path)
    table.chmod(0)
    try:
        with pytest.raises(AcquisitionFrameClockError, match="could not be read: PermissionError"):
            _load(recording, table)
    finally:
        table.chmod(0o644)


def test_a_table_whose_read_fails_part_way_is_a_refusal_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same arm when the file opens and a later read fails (an I/O error
    on the store): refused with the loader's error, whatever the user."""

    recording, table = _recording(tmp_path)

    def failing_parse(_path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(clock, "parse_acquisition_frame_clock_csv", failing_parse)
    with pytest.raises(AcquisitionFrameClockError, match="could not be read: OSError"):
        _load(recording, table)


def test_an_empty_table_is_refused(tmp_path: Path) -> None:
    recording, table = _recording(tmp_path, [])
    with pytest.raises(AcquisitionFrameClockError, match="no data rows"):
        _load(recording, table, frames=1)


# ------------------------------------------------------------ the sealed route refuses the table


def test_the_sealed_route_refuses_the_table_and_the_external_loader_reads_it(
    tmp_path: Path,
) -> None:
    """The same table read with no profile used to get the lab Orange's
    statement, false for this producer. The sealed route now refuses its
    columns; only the external loader, with the profile named, reads it."""

    recording, video, camera_id, frames = _rob_minimal_shaped(tmp_path)
    table = video.with_name(f"{video.stem}_meta.csv")

    with pytest.raises(AcquisitionFrameClockError, match=PROFILE):
        load_acquisition_frame_clock_source(
            recording, camera_id=camera_id, video_path=video, expected_frame_count=frames
        )
    with pytest.raises(AcquisitionFrameClockError, match="another Orange version"):
        import_acquisition_frame_clock(
            _root(recording), recording_dir=recording, camera_id=camera_id, video_path=video,
            expected_frame_count=frames,
        )
    assert "analysis" not in _root(recording)

    external = _load(recording, table, frames=frames, camera_id=camera_id)
    assert external.clock_surfaces["system_timestamp_ns"] == SYSTEM_SURFACE
    assert external.clock_surfaces["system_timestamp_ns"] != SEALED_SYSTEM_SURFACE


# ------------------------------------------------------------ neither route replaces the other


def _both_forms(tmp_path: Path) -> tuple[Path, Path, Path, str, int]:
    """One recording holding a lab-form table beside the video (what the sealed
    route finds) and the other Orange's table under another name. The column
    refusal does not see this; the publisher's refusal is what holds."""

    recording, video, camera_id, frames = _rob_minimal_shaped(tmp_path)
    conventional = video.with_name(f"{video.stem}_meta.csv")
    external_table = recording / "other_orange_frame_table.csv"
    conventional.rename(external_table)
    lines = external_table.read_text().splitlines()
    conventional.write_text(
        "frame_id,timestamp,timestamp_sys\n"
        + "".join(",".join(line.split(",")[:3]) + "\n" for line in lines[1:])
    )
    _fix_mtimes(recording)
    return recording, video, external_table, camera_id, frames


def test_a_sealed_route_import_cannot_replace_a_published_external_clock(tmp_path: Path) -> None:
    """Without this refusal a later sealed-route import into the same store
    would select a second clock stating the start-up counter as a wall clock."""

    recording, video, table, camera_id, frames = _both_forms(tmp_path)
    first = publish_acquisition_frame_clock(
        _root(recording), _load(recording, table, frames=frames, camera_id=camera_id)
    )

    with pytest.raises(AcquisitionFrameClockError, match="never replace each other"):
        import_acquisition_frame_clock(
            _root(recording), recording_dir=recording, camera_id=camera_id, video_path=video,
            expected_frame_count=frames,
        )

    selected = resolve_acquisition_frame_clock(_root(recording))
    assert selected.record_sha256 == first.record_sha256
    assert selected.record["source"]["kind"] == EXTERNAL_FRAME_TABLE_SOURCE_KIND
    assert selected.record["clock_surfaces"]["system_timestamp_ns"] == SYSTEM_SURFACE
    # The same external source still replays read-only.
    again = publish_acquisition_frame_clock(
        _root(recording), _load(recording, table, frames=frames, camera_id=camera_id)
    )
    assert again.record_sha256 == first.record_sha256


def test_an_external_source_cannot_replace_a_published_sealed_route_clock(tmp_path: Path) -> None:
    recording, video, table, camera_id, frames = _both_forms(tmp_path)
    sealed = import_acquisition_frame_clock(
        _root(recording), recording_dir=recording, camera_id=camera_id, video_path=video,
        expected_frame_count=frames,
    )
    assert sealed.record["clock_surfaces"]["system_timestamp_ns"] == SEALED_SYSTEM_SURFACE

    with pytest.raises(AcquisitionFrameClockError, match="never replace each other"):
        publish_acquisition_frame_clock(
            _root(recording), _load(recording, table, frames=frames, camera_id=camera_id)
        )
    assert resolve_acquisition_frame_clock(_root(recording)).record_sha256 == sealed.record_sha256


# ------------------------------------------------------------ imports stay light


def test_the_profiles_module_stays_stdlib_only_and_the_clock_loads_it_late() -> None:
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import fisheye.shared.external_producer_profiles\n"
        "heavy = sorted(m for m in set(sys.modules) - before\n"
        "               if m.split('.')[0] in ('numpy', 'zarr', 'cv2', 'pyarrow'))\n"
        "sys.exit(1 if heavy else 0)\n"
    )
    result = subprocess.run([str(REPO / "scripts/py"), "-c", code], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    code = (
        "import sys, fisheye.shared.acquisition_frame_clock\n"
        "sys.exit(1 if 'fisheye.shared.external_producer_profiles' in sys.modules else 0)\n"
    )
    result = subprocess.run([str(REPO / "scripts/py"), "-c", code], capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
