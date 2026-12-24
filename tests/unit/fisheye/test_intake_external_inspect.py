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
from pathlib import Path
import subprocess
import sys

import pytest

from fisheye.intake import __main__ as intake_cli
from fisheye.intake import inspect_external
from fisheye.intake.external import (
    CAMERA_EPOCH_STATUS,
    INSPECTION_SCHEMA,
    MISSING_REASON,
    ORIGIN_MEASURED,
    ORIGIN_MISSING,
    ORIGIN_SOURCE_FILE,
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


def _probe(frames: int = ROWS):
    def probe(_path: Path) -> dict:
        return {
            "width": 6400, "height": 6400, "total_frames": frames, "fps": 30.0,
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
    assert len(profile.source_commit) == 40
    described = profile.to_json()
    assert described["selection"] == "chosen_by_the_person_starting_the_import_not_proven"
    # The statement the sealed route's clock path would get wrong for this producer.
    system = next(column for column in profile.columns if column.name == "timestamp_sys")
    assert "CLOCK_MONOTONIC_RAW" in system.meaning and "not a date" in system.meaning
    assert "CLOCK_REALTIME" not in json.dumps(described)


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
    assert document["writes"] == "none"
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

    continuity = facts["frame_continuity"]
    assert continuity["origin"] == ORIGIN_MEASURED
    assert continuity["value"]["frame_table_rows"] == ROWS
    assert continuity["value"]["rows_equal_video_frames"] is True
    assert (continuity["value"]["first_frame_id"], continuity["value"]["last_frame_id"]) == (0, ROWS - 1)
    assert continuity["value"]["frame_id_gaps"] == 0
    assert continuity["value"]["camera_step_ns"]["steps_outside_tolerance"] == 0
    assert continuity["value"]["camera_step_ns"]["median"] == STEP_NS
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


@pytest.mark.parametrize(
    "mutate, frames, codes",
    [
        (lambda rows: rows, ROWS + 1, ["frame_count_mismatch"]),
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
    assert _codes(inspection) == ["video_unreadable", "video_frame_count_unknown"]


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
        ["inspect-external", "somewhere", "--producer-profile", "orange"],
    ],
)
def test_cli_usage_errors_exit_2(argv, capfd) -> None:
    with pytest.raises(SystemExit) as exited:
        intake_cli.main(argv)
    assert exited.value.code == 2 and capfd.readouterr().out == ""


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
