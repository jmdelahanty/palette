"""Read-only inspection of a recording made with another Orange version.

``inspect_external`` answers one question for one folder: what would Palette
record about this recording, and does the folder fit the chosen producer
profile? It opens files for reading only. It writes nothing, claims nothing,
mints no identity and touches neither the recording store nor the registry.

Every fact is reported with one of three origins (design section 3):

- ``measured_by_palette``: Palette measured it from the bytes;
- ``read_from_source_file``: taken from the producer's file, with that file's
  checksum;
- ``missing``: the producer does not write it. Stored as missing with a
  reason, never as an empty field a reader could take for a default.

Design: docs/design/2026-12-24-external-orange-intake.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from fisheye.intake.outcomes import IntakeRefused
from fisheye.shared.external_producer_profiles import (
    ExternalProducerProfile,
    producer_profile,
)
from fisheye.shared.recording_transfer_snapshot import CONTROL_DIR, MARKER_NAME

# The frame-table parser, the video probe and the checksum helper are imported
# where they are used: they pull in numpy, OpenCV and zarr, and importing
# ``fisheye.intake`` must stay as light as the cron's ``discover`` needs.

INSPECTION_SCHEMA = "palette.intake.external_inspection.v1"

ORIGIN_MEASURED = "measured_by_palette"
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
    with path.open("rb") as handle:
        return handle.readline().decode("utf-8", errors="replace").rstrip("\r\n")


def _continuity(
    table: Any,
    profile: ExternalProducerProfile,
    *,
    video_frame_count: int | None,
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

    # Rule 3: the camera dropped no frame.
    camera_valid = np.asarray(table.camera_timestamp_valid, dtype=bool)
    missing_camera = int(np.count_nonzero(~camera_valid))
    measured["camera_timestamps_missing"] = missing_camera
    if missing_camera:
        problem("camera_timestamp_missing", f"{missing_camera} row(s) have no camera timestamp")
    elif rows > 1:
        camera_steps = np.diff(np.asarray(table.camera_timestamp_ns, dtype=np.int64))
        median = float(np.median(camera_steps))
        tolerance = profile.camera_step_tolerance_fraction
        low, high = median * (1.0 - tolerance), median * (1.0 + tolerance)
        outside = int(np.count_nonzero((camera_steps < low) | (camera_steps > high)))
        measured["camera_step_ns"] = {
            "minimum": int(camera_steps.min()),
            "median": median,
            "maximum": int(camera_steps.max()),
            "tolerance_fraction": tolerance,
            "steps_outside_tolerance": outside,
        }
        if median <= 0 or int(camera_steps.min()) <= 0:
            problem("camera_timestamp_not_increasing", "camera timestamps do not strictly increase")
        elif outside:
            first = int(np.flatnonzero((camera_steps < low) | (camera_steps > high))[0])
            problem(
                "camera_timestamp_step_out_of_tolerance",
                f"{outside} camera timestamp step(s) lie outside {low:.0f}..{high:.0f} ns; "
                f"the first is after row {first} ({int(camera_steps[first])} ns): "
                "the camera dropped or repeated a frame",
            )

    # The profile's statement about timestamp_sys: a counter, never a date.
    system_valid = np.asarray(table.system_timestamp_valid, dtype=bool)
    if bool(system_valid.any()):
        largest = int(np.asarray(table.system_timestamp_ns, dtype=np.int64)[system_valid].max())
        measured["system_timestamp_maximum_ns"] = largest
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

    probed = dict(probe_video(video_path))
    if not probed:
        problem("video_unreadable", f"{video_path.name} could not be probed")
    video_frame_count = probed.get("total_frames")
    video: dict[str, Any] = {
        "file": video_path.name,
        "size_bytes": int(video_path.stat().st_size),
        "sha256": sha256_file(video_path) if hash_video else None,
        "sha256_status": "measured" if hash_video else "not_measured_by_this_inspection",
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
        header = _header_of(table_path)
        expected = ",".join(profile.frame_table_header)
        facts["frame_table"] = {
            "origin": ORIGIN_SOURCE_FILE,
            "value": {
                "file": table_path.name,
                "size_bytes": int(table_path.stat().st_size),
                "sha256": sha256_file(table_path),
                "header": header,
            },
        }
        if header != expected:
            problem(
                "frame_table_header_mismatch",
                f"{table_path.name} begins {header!r}; profile {profile.profile_id} writes {expected!r}",
            )
        else:
            try:
                table = parse_acquisition_frame_clock_csv(table_path)
            except AcquisitionFrameClockError as exc:
                problem("frame_table_unreadable", str(exc))

    if table is not None:
        facts["frame_continuity"] = {
            "origin": ORIGIN_MEASURED,
            "value": _continuity(table, profile, video_frame_count=video_frame_count, problem=problem),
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

    if probe_video is None:
        from fisheye.shared.import_video_metadata import probe_ffprobe_video_metadata

        probe_video = probe_ffprobe_video_metadata

    profile = producer_profile(producer_profile_id)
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
        if path.is_file() and (match := pattern.fullmatch(path.name))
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
    return ExternalInspection(
        {
            "schema": INSPECTION_SCHEMA,
            "source_dir": str(folder),
            "producer_profile": profile.to_json(),
            "dated_folder_name": folder.name if _DATED_FOLDER.fullmatch(folder.name) else None,
            "cameras": cameras,
            "unrecognised_files": sorted(names - recognised - set(SEALED_ROUTE_NAMES)),
            "problems": problems,
            "fits_profile": not problems,
            "writes": "none",
        }
    )


__all__ = [
    "CAMERA_EPOCH_STATUS",
    "ExternalInspection",
    "INSPECTION_SCHEMA",
    "MISSING_REASON",
    "ORIGIN_MEASURED",
    "ORIGIN_MISSING",
    "ORIGIN_SOURCE_FILE",
    "SEALED_ROUTE_NAMES",
    "inspect_external",
]
