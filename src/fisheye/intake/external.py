"""Read-only inspection of a recording made with another Orange version.

``inspect_external`` answers one question for one folder: what would Palette
record about this recording, and does the folder fit the chosen producer
profile? It opens files for reading only. It writes nothing in the inspected
folder, claims nothing, mints no identity and touches neither the recording
store nor the registry. (The shared frame-table and video readers it uses
import the GPU array library, which on an account where it has never run makes
its own empty cache folder in the home directory, as in every Palette command
that loads them. Nothing else is created anywhere.)

Every fact is reported with one of three origins (design section 3):

- ``measured_by_palette``: Palette measured it from the bytes;
- ``read_from_source_file``: taken from the producer's file, with that file's
  checksum;
- ``missing``: the producer does not write it. Stored as missing with a
  reason, never as an empty field a reader could take for a default.

A folder that fits matches the profile's file names, header, column values and
continuity rules. A fit is not an admission: nothing is imported, identified
or registered, and a later import step makes its own checks. Symbolic links
are not followed: a camera file that is a link is reported and not read. The
sealed-route check looks at the names in the folder itself, not below it.

Design: docs/design/2026-12-24-external-orange-intake.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from fisheye.intake.outcomes import IntakeRefused
from fisheye.shared.external_intake_record import EXTERNAL_ORIGIN_MEASURED
from fisheye.shared.external_producer_profiles import (
    ExternalProducerProfile,
    producer_profile,
)
from fisheye.shared.recording_transfer_snapshot import CONTROL_DIR, MARKER_NAME

# The frame-table parser, the video probe and the checksum helper are imported
# where they are used: they pull in numpy, OpenCV and zarr, and importing
# ``fisheye.intake`` must stay as light as the cron's ``discover`` needs.

INSPECTION_SCHEMA = "palette.intake.external_inspection.v1"

ORIGIN_MEASURED = EXTERNAL_ORIGIN_MEASURED
ORIGIN_SOURCE_FILE = "read_from_source_file"
ORIGIN_MISSING = "missing"
MISSING_REASON = "not_written_by_this_producer"

# The status Palette already uses for a camera timestamp whose epoch it cannot
# show (shared/acquisition_frame_clock.py, _clock_semantics).
CAMERA_EPOCH_STATUS = "producer_passthrough_epoch_not_established"

# Files that mean the folder is a sealed transfer-v2 recording: it belongs on
# the sealed route and this route refuses it.
SEALED_ROUTE_NAMES = (MARKER_NAME, CONTROL_DIR, "recording_session.json")

# <YYYY_MM_DD_HH_MM_SS>, the folder name the producer gives a recording.
_DATED_FOLDER = re.compile(r"\d{4}(?:_\d{2}){5}")

# A header longer than this is not this producer's; it is reported cut short.
_HEADER_READ_BYTES = 4096
_HEADER_ECHO_CHARS = 200
# Names of files the profile does not describe, listed up to this many.
UNRECOGNISED_FILES_LISTED = 200

MEANING = (
    "fits_profile says whether the folder matches the chosen producer profile: file names, "
    "frame-table header, column values and the continuity rules. It is not an admission. "
    "Nothing was imported, identified or registered."
)

WRITES = "nothing_in_the_inspected_folder_or_any_store"

# What the producer's code writes for an integer: decimal digits with an
# optional minus sign and no leading zero. Python's int() also takes a plus
# sign, digit-group underscores and padding, which the producer never writes.
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")

VideoProbe = Callable[[Path], Mapping[str, Any]]


@dataclass(frozen=True)
class ExternalInspection:
    """What Palette would record about one folder, and whether it fits."""

    document: dict[str, Any]

    @property
    def fits_profile(self) -> bool:
        return bool(self.document["fits_profile"])

    def to_json(self) -> dict[str, Any]:
        return self.document


def _missing(note: str | None = None, **extra: Any) -> dict[str, Any]:
    fact: dict[str, Any] = {"origin": ORIGIN_MISSING, "reason": MISSING_REASON}
    if note:
        fact["note"] = note
    fact.update(extra)
    return fact


def _header_of(path: Path) -> str:
    """The first line, read up to a fixed length and echoed cut short."""

    with path.open("rb") as handle:
        head = handle.read(_HEADER_READ_BYTES)
    line, newline, _rest = head.partition(b"\n")
    text = line.decode("utf-8", errors="replace").rstrip("\r")
    if not newline and len(head) == _HEADER_READ_BYTES:
        return text[:_HEADER_ECHO_CHARS] + "...(no line end in the first 4096 bytes)"
    return text if len(text) <= _HEADER_ECHO_CHARS else text[:_HEADER_ECHO_CHARS] + "..."


def _column_values(
    path: Path, profile: ExternalProducerProfile, *, problem: Callable[[str, str], None]
) -> dict[str, Any]:
    """Check every value of every column the profile states; return the counts.

    The shared frame-clock parser reads only the columns it publishes. This
    pass reads them all: each row must hold exactly the header's columns and
    each value must be of the kind the profile states.
    """

    names = profile.frame_table_header
    blank = dict.fromkeys(names, 0)
    wrong = dict.fromkeys(names, 0)
    first: dict[tuple[str, str], int] = {}
    width_mismatches, first_width, rows = 0, None, 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # the header, already compared exactly
        for row_number, row in enumerate(reader):
            rows += 1
            if len(row) != len(names):
                width_mismatches += 1
                first_width = row_number if first_width is None else first_width
                continue
            for name, value in zip(names, row):
                if value == "":
                    blank[name] += 1
                    first.setdefault((name, "blank"), row_number)
                    continue
                if _INTEGER.fullmatch(value) is None:
                    wrong[name] += 1
                    first.setdefault((name, "wrong"), row_number)
    if width_mismatches:
        problem(
            "frame_table_row_width_mismatch",
            f"{width_mismatches} row(s) do not hold exactly {len(names)} values; "
            f"the first is row {first_width}",
        )
    for name in names:
        if blank[name]:
            problem(
                "frame_table_value_missing",
                f"column {name} is blank in {blank[name]} row(s); the first is row "
                f"{first[(name, 'blank')]}: profile {profile.profile_id} writes it in every row",
            )
        if wrong[name]:
            problem(
                "frame_table_value_not_an_integer",
                f"column {name} is not an integer in {wrong[name]} row(s); the first is row "
                f"{first[(name, 'wrong')]}",
            )
    return {
        "rows": rows,
        "row_width_mismatches": width_mismatches,
        "blank_values": blank,
        "values_not_an_integer": wrong,
        "parseable": not width_mismatches and not any(wrong.values()),
    }


def _continuity(
    table: Any,
    profile: ExternalProducerProfile,
    *,
    video_frame_count: int | None,
    video_frame_rate: float | None,
    problem: Callable[[str, str], None],
) -> dict[str, Any]:
    """Measure the three continuity rules of design section 5 on one table."""

    import numpy as np

    ids = np.asarray(table.recording_frame_id, dtype=np.int64)
    rows = int(ids.shape[0])
    measured: dict[str, Any] = {"frame_table_rows": rows, "video_frame_count": video_frame_count}
    if rows == 0:
        problem("frame_table_empty", "the frame table has a header and no rows")
        return measured

    # Rule 1: one row per video frame.
    if video_frame_count is None:
        problem("video_frame_count_unknown", "the video's container states no frame count")
    elif video_frame_count != rows:
        problem(
            "frame_count_mismatch",
            f"the frame table has {rows} rows and the video has {video_frame_count} frames",
        )
    measured["rows_equal_video_frames"] = video_frame_count == rows

    # Rule 2: the producer's frame counter is complete.
    steps = np.diff(ids)
    gaps = int(np.count_nonzero(steps != 1))
    measured.update(first_frame_id=int(ids[0]), last_frame_id=int(ids[-1]), frame_id_gaps=gaps)
    if int(ids[0]) != 0:
        problem("frame_id_does_not_start_at_zero", f"the first frame_id is {int(ids[0])}")
    if gaps:
        first = int(np.flatnonzero(steps != 1)[0])
        problem(
            "frame_id_gap",
            f"{gaps} step(s) of frame_id are not 1; the first is after row {first} "
            f"({int(ids[first])} to {int(ids[first + 1])}): the encoder queue refused a frame",
        )

    # Rule 3: the camera dropped no frame. The reference is the video's own
    # nominal frame period, not a statistic of the table being judged.
    camera_valid = np.asarray(table.camera_timestamp_valid, dtype=bool)
    missing_camera = int(np.count_nonzero(~camera_valid))
    measured["camera_timestamps_missing"] = missing_camera
    nominal = 1e9 / video_frame_rate if video_frame_rate and video_frame_rate > 0 else None
    if nominal is None:
        problem("video_frame_rate_unknown", "the video's container states no frame rate")
    if missing_camera:
        problem("camera_timestamp_missing", f"{missing_camera} row(s) have no camera timestamp")
    elif rows > 1:
        camera_steps = np.diff(np.asarray(table.camera_timestamp_ns, dtype=np.int64))
        median = float(np.median(camera_steps))
        step: dict[str, Any] = {
            "minimum": int(camera_steps.min()),
            "median": median,
            "maximum": int(camera_steps.max()),
            "nominal_frame_period": nominal,
            "nominal_source": "video_container_frame_rate",
            "tolerance_fraction": profile.camera_step_tolerance_fraction,
            "rate_tolerance_fraction": profile.camera_rate_tolerance_fraction,
        }
        measured["camera_step_ns"] = step
        if int(camera_steps.min()) <= 0:
            problem("camera_timestamp_not_increasing", "camera timestamps do not strictly increase")
        elif nominal is not None:
            tolerance = profile.camera_step_tolerance_fraction
            low, high = nominal * (1.0 - tolerance), nominal * (1.0 + tolerance)
            outside_mask = (camera_steps < low) | (camera_steps > high)
            outside = int(np.count_nonzero(outside_mask))
            step["steps_outside_tolerance"] = outside
            step["median_over_nominal"] = median / nominal
            rate = profile.camera_rate_tolerance_fraction
            if abs(median - nominal) > nominal * rate:
                problem(
                    "camera_rate_differs_from_video_frame_rate",
                    f"the median camera timestamp step is {median:.0f} ns and the video's "
                    f"frame rate ({video_frame_rate:g} per second) gives {nominal:.0f} ns",
                )
            elif outside:
                first = int(np.flatnonzero(outside_mask)[0])
                problem(
                    "camera_timestamp_step_out_of_tolerance",
                    f"{outside} camera timestamp step(s) lie outside {low:.0f}..{high:.0f} ns; "
                    f"the first is after row {first} ({int(camera_steps[first])} ns): "
                    "the camera dropped or repeated a frame",
                )

    # The profile's statement about timestamp_sys: a counter since start-up,
    # in every row, never negative, never decreasing, never a date.
    system_valid = np.asarray(table.system_timestamp_valid, dtype=bool)
    missing_system = int(np.count_nonzero(~system_valid))
    measured["system_timestamps_missing"] = missing_system
    if missing_system:
        problem("system_timestamp_missing", f"{missing_system} row(s) have no timestamp_sys")
    else:
        system = np.asarray(table.system_timestamp_ns, dtype=np.int64)
        smallest, largest = int(system.min()), int(system.max())
        decreasing = int(np.count_nonzero(np.diff(system) < 0)) if rows > 1 else 0
        measured.update(
            system_timestamp_minimum_ns=smallest,
            system_timestamp_maximum_ns=largest,
            system_timestamp_decreasing_steps=decreasing,
        )
        if smallest < 0:
            problem("system_timestamp_negative", f"timestamp_sys goes down to {smallest} ns")
        if decreasing:
            first = int(np.flatnonzero(np.diff(system) < 0)[0])
            problem(
                "system_timestamp_decreases",
                f"timestamp_sys decreases at {decreasing} step(s); the first is after row {first}",
            )
        if largest >= profile.system_timestamp_exclusive_max_ns:
            problem(
                "system_timestamp_is_a_date",
                f"timestamp_sys reaches {largest} ns, which is a date; profile "
                f"{profile.profile_id} writes time since start-up",
            )
    return measured


def _inspect_camera(
    folder: Path,
    serial: str,
    profile: ExternalProducerProfile,
    *,
    hash_video: bool,
    probe_video: VideoProbe,
    problems: list[dict[str, Any]],
) -> dict[str, Any]:
    import numpy as np

    from fisheye.shared.acquisition_frame_clock import (
        AcquisitionFrameClockError,
        parse_acquisition_frame_clock_csv,
    )
    from fisheye.shared.refined_subject_mask_encoded_chunks import sha256_file

    def problem(code: str, detail: str) -> None:
        problems.append({"code": code, "camera": serial, "detail": detail})

    video_path = folder / profile.video_name(serial)
    table_path = folder / profile.frame_table_name(serial)
    keyframe_path = folder / profile.keyframe_name(serial)

    links = [path.name for path in (video_path, table_path, keyframe_path) if path.is_symlink()]
    if links:
        problem(
            "camera_file_is_a_symbolic_link",
            f"{', '.join(links)}: a link is not the delivered file; it was not followed or read",
        )
        return {
            "camera_serial": serial,
            "keyframe_file": None,
            "not_inspected": "camera_file_is_a_symbolic_link",
            "facts": {},
        }

    try:
        probed = dict(probe_video(video_path))
    except OSError as exc:
        probed = {}
        problem("video_unreadable", f"{video_path.name} could not be read: {exc}")
    else:
        if not probed:
            problem("video_unreadable", f"{video_path.name} could not be probed")
    video_frame_count = probed.get("total_frames")
    video_sha256, sha256_status = None, "not_measured_by_this_inspection"
    if hash_video:
        try:
            video_sha256, sha256_status = sha256_file(video_path), "measured"
        except OSError as exc:
            sha256_status = "unreadable"
            problem("video_unreadable", f"{video_path.name} could not be read: {exc}")
    video: dict[str, Any] = {
        "file": video_path.name,
        "size_bytes": int(video_path.stat().st_size),
        "sha256": video_sha256,
        "sha256_status": sha256_status,
        "codec": probed.get("codec"),
        "width": probed.get("width"),
        "height": probed.get("height"),
        "frame_rate": probed.get("fps"),
        "frame_count": video_frame_count,
        "frame_count_source": "container_metadata_not_a_decode",
        "pixel_format": probed.get("pix_fmt"),
        "color_range": probed.get("video_color_range"),
    }

    facts: dict[str, Any] = {
        "video": {"origin": ORIGIN_MEASURED, "value": video},
        "camera_serial": {
            "origin": ORIGIN_SOURCE_FILE,
            "value": serial,
            "source": f"file name {video_path.name}",
        },
    }

    table = None
    if not table_path.is_file():
        problem("frame_table_missing", f"{table_path.name} is not in the folder")
        facts["frame_table"] = _missing(f"{table_path.name} is not in the folder")
    else:
        expected = ",".join(profile.frame_table_header)
        try:
            header = _header_of(table_path)
            described: dict[str, Any] = {
                "file": table_path.name,
                "size_bytes": int(table_path.stat().st_size),
                "sha256": sha256_file(table_path),
                "header": header,
            }
            facts["frame_table"] = {"origin": ORIGIN_SOURCE_FILE, "value": described}
            if header != expected:
                problem(
                    "frame_table_header_mismatch",
                    f"{table_path.name} begins {header!r}; profile {profile.profile_id} "
                    f"writes {expected!r}",
                )
            else:
                columns = _column_values(table_path, profile, problem=problem)
                described["column_values"] = columns
                if columns["parseable"]:
                    table = parse_acquisition_frame_clock_csv(table_path)
        except (OSError, UnicodeError, csv.Error, AcquisitionFrameClockError) as exc:
            # A table that cannot be read is a property of the folder, the same
            # on every attempt: a problem in the report, not a failed run.
            problem("frame_table_unreadable", f"{table_path.name}: {exc}")
            facts.setdefault(
                "frame_table",
                {"origin": ORIGIN_SOURCE_FILE, "value": {"file": table_path.name}},
            )

    if table is not None:
        facts["frame_continuity"] = {
            "origin": ORIGIN_MEASURED,
            "value": _continuity(
                table, profile,
                video_frame_count=video_frame_count,
                video_frame_rate=probed.get("fps"),
                problem=problem,
            ),
        }
        rows = int(np.asarray(table.recording_frame_id).shape[0])
        if rows and bool(np.asarray(table.camera_timestamp_valid)[0]):
            facts["recording_start"] = {
                "origin": ORIGIN_SOURCE_FILE,
                "value": {
                    "first_camera_timestamp_ns": int(np.asarray(table.camera_timestamp_ns)[0]),
                    "epoch_status": CAMERA_EPOCH_STATUS,
                },
                "note": "not a date Palette can state; never written to the registry's started_utc",
            }

    facts.update(
        acquisition_session_id=_missing("Palette mints one at import (design section 4)"),
        camera_settings=_missing(),
        orange_version=_missing("the chosen producer profile is recorded separately"),
        rig=_missing(),
        arena=_missing(),
        dish=_missing(),
        subject=_missing(),
        experiment_context=_missing(experiment_context_status="absent"),
    )
    return {
        "camera_serial": serial,
        "keyframe_file": keyframe_path.name if keyframe_path.is_file() else None,
        "facts": facts,
    }


def inspect_external(
    source_dir: str | Path,
    producer_profile_id: str,
    *,
    hash_video: bool = False,
    probe_video: VideoProbe | None = None,
) -> ExternalInspection:
    """Report what Palette would record about ``source_dir``; write nothing.

    ``hash_video`` reads every video once to measure its checksum, which takes
    a long time for a large file; without it the checksum is reported as not
    measured. ``probe_video`` defaults to the shared ffprobe reader. An unknown
    profile raises ``UnknownProducerProfile``; a path that is not a folder is
    refused.
    """

    # The profile is checked before any reader is loaded: an unknown name is
    # refused without importing the video and frame-table code.
    profile = producer_profile(producer_profile_id)
    if probe_video is None:
        from fisheye.shared.import_video_metadata import probe_ffprobe_video_metadata

        probe_video = probe_ffprobe_video_metadata
    folder = Path(source_dir)
    if not folder.is_dir():
        raise IntakeRefused(
            f"external source is not a folder: {folder}", code="external_source_not_a_folder"
        )

    problems: list[dict[str, Any]] = []
    entries = sorted(folder.iterdir(), key=lambda path: path.name)
    names = {path.name for path in entries}

    sealed = sorted(names.intersection(SEALED_ROUTE_NAMES))
    if sealed:
        problems.append(
            {
                "code": "belongs_on_the_sealed_route",
                "camera": None,
                "detail": f"the folder holds {', '.join(sealed)}: a sealed recording is taken in "
                "by the sealed route, not this one",
            }
        )

    pattern = profile.video_name_pattern
    serials = sorted(
        match.group("serial")
        for path in entries
        if (path.is_file() or path.is_symlink()) and (match := pattern.fullmatch(path.name))
    )
    if not serials:
        problems.append(
            {
                "code": "no_camera_video",
                "camera": None,
                "detail": f"no file named {profile.video_name('<serial>')} in the folder",
            }
        )

    recognised: set[str] = set()
    for serial in serials:
        recognised.update(
            (profile.video_name(serial), profile.frame_table_name(serial), profile.keyframe_name(serial))
        )
    for name in sorted(names - recognised):
        for suffix in (profile.frame_table_suffix, profile.keyframe_suffix):
            if name.startswith(profile.file_prefix) and name.endswith(suffix):
                problems.append(
                    {
                        "code": "camera_file_without_video",
                        "camera": name[len(profile.file_prefix) : -len(suffix)],
                        "detail": f"{name} has no matching video in the folder",
                    }
                )

    cameras = [
        _inspect_camera(
            folder, serial, profile,
            hash_video=hash_video, probe_video=probe_video, problems=problems,
        )
        for serial in serials
    ]
    unrecognised = sorted(names - recognised - set(SEALED_ROUTE_NAMES))
    return ExternalInspection(
        {
            "schema": INSPECTION_SCHEMA,
            "source_dir": str(folder),
            "producer_profile": profile.to_json(),
            "dated_folder_name": folder.name if _DATED_FOLDER.fullmatch(folder.name) else None,
            "cameras": cameras,
            "unrecognised_files": unrecognised[:UNRECOGNISED_FILES_LISTED],
            "unrecognised_file_count": len(unrecognised),
            "problems": problems,
            "fits_profile": not problems,
            "meaning": MEANING,
            "sealed_route_check": "names_in_the_folder_itself_only",
            "symbolic_links": "not_followed",
            "writes": WRITES,
        }
    )


__all__ = [
    "CAMERA_EPOCH_STATUS",
    "ExternalInspection",
    "INSPECTION_SCHEMA",
    "MEANING",
    "MISSING_REASON",
    "ORIGIN_MEASURED",
    "ORIGIN_MISSING",
    "ORIGIN_SOURCE_FILE",
    "SEALED_ROUTE_NAMES",
    "UNRECOGNISED_FILES_LISTED",
    "WRITES",
    "inspect_external",
]
