"""``import_external``: take in one folder recorded with another Orange version.

The external route of intake (docs/design/2026-12-24-external-orange-intake,
rollout step 3). One folder holds a video and a frame table per camera and no
sealed marker; the person who starts the import names the producer profile.
Each camera becomes one recording in the store root the caller names. Nothing
is registered: no registry is opened and no registration gateway is called.

Order of operations (the claim comes before any side effect):

1. read only: inspect the folder against the profile, check the checkout,
   mint each camera's identity from its frame-table checksum, check the
   store root and the attempt's run directory;
2. take one intake lock per recording, or raise :class:`IntakeHeld` having
   created nothing;
3. under the locks, for every camera not yet imported: inspect the folder
   again, measure the chroma planes, hash every file, and require that no
   file changed since the inspection read it;
4. link the files into the store (a copy only across filesystems), write the
   manifest, the analysis Zarr, the frame clock and the import receipt, and
   verify the receipt against what is in the store;
5. only after every camera's receipt is verified, retire the source names.

The profile's rules are enforced here, not left to a separate inspection:
step 3 runs ``inspect_external`` in this code path and step 4 links a file
only when its checksum is the one the inspection read (the frame table) or
when its identity on disk did not move between the inspection and the hash
(the video). The frame clock is published from the store's copy and must name
the same frame-table checksum.

The owners keep what they own: ``utils.import_recording_analysis`` writes the
archive, the video metadata and the acquisition frame record,
``shared.acquisition_frame_clock`` loads and publishes the clock,
``shared.recording_import_receipt`` publishes the receipt and the organizer's
file helpers link, verify and retire files. This module sequences them and
owns the manifest, the intake class and the ``external_intake`` record.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, Callable, Mapping

from fisheye.intake import delivery
from fisheye.intake.delivery import claim, require_live_destination_root
from fisheye.intake.external import (
    MISSING_REASON,
    ORIGIN_MEASURED,
    ORIGIN_MISSING,
    SEALED_ROUTE_NAMES,
    VideoProbe,
    inspect_external,
)
from fisheye.intake.outcomes import IntakeHeld, IntakeRefused, classify_organizer_failure
from fisheye.shared.external_producer_profiles import (
    PROFILE_SELECTION,
    ExternalProducerProfile,
    UnknownProducerProfile,
    producer_profile,
)
from fisheye.shared.external_intake_record import (
    EXTERNAL_CHROMA_METHOD,
    EXTERNAL_CHROMA_NEUTRAL_TOLERANCE,
    EXTERNAL_CHROMA_NEUTRAL_VALUE,
    EXTERNAL_DELIVERY_ATTR,
    EXTERNAL_INTAKE_RECORD_ATTR,
    EXTERNAL_INTAKE_RECORD_SCHEMA,
    EXTERNAL_RECORDING_CONTEXT_ORIGIN_ATTR,
    EXTERNAL_ROUTE_DEFAULT_ORIGIN,
)
from fisheye.shared.intake_class import (
    INTAKE_CLASS_ATTR,
    INTAKE_CLASS_EXTERNAL,
    PRODUCER_PROFILE_ID_ATTR,
)
from fisheye.shared.json_safety import write_json_atomic
from fisheye.shared.recording_import_receipt import (
    EXTERNAL_RECORDING_IMPORT_PRODUCER_ID,
    RecordingImportReceipt,
    RecordingImportReceiptError,
    publish_recording_import_receipt,
    recording_import_receipt_paths,
)
from fisheye.shared.recording_transfer_snapshot import (
    TransferSnapshotError,
    carry_digest,
    digest_memo,
    file_ref,
    strict_json,
)
from fisheye.shared.source_recording_identity import (
    SESSION_ID_MINTING_ATTR,
    SESSION_ID_MINTING_PROFILE,
    SOURCE_RECORDING_ID_MAPPING_PROFILE,
    SOURCE_RECORDING_ID_MAPPING_PROFILE_ATTR,
    SOURCE_RECORDING_IDENTITY_PROFILE,
    SOURCE_RECORDING_IDENTITY_PROFILE_ATTR,
    SourceRecordingIdentity,
    minted_session_id,
    recording_id_from_session_camera,
)
from fisheye.shared.zarr.manifest_digest import canonical_json_sha256

# zarr, numpy, the recording import owner, the clock module and the identity
# collector are imported where they are used, as in ``external.py``.

RESULT_SCHEMA = "palette.intake.external_import.v1"
STATUS_SCHEMA = "palette.intake.external_import_status.v1"
STATUS_NAME = "external_import.status.json"
VERIFICATION_SCHEMA = "palette.intake.external_import_verification.v1"

# The record of what this import took in, kept on the analysis Zarr root. The
# import receipt binds its digest (``producer.config_sha256``). The names and
# the chroma rule's fixed values are owned by
# ``fisheye.shared.external_intake_record``, where a reader that may not
# import this module (the registry's verifier, the training base step) finds
# them; the names below are kept as this module's public names.
RECORD_ATTR = EXTERNAL_INTAKE_RECORD_ATTR
RECORD_SCHEMA = EXTERNAL_INTAKE_RECORD_SCHEMA

# The cameras of one folder each get their own session id; this field links
# them (design section 4).
DELIVERY_ATTR = EXTERNAL_DELIVERY_ATTR
DELIVERY_SCHEMA = "palette.external_delivery.v1"

EXTERNAL_IMPORT_LOCK_KIND = ".external_import.lock"

# The recording manifest's operator form, as ``intake_video_only_recording``
# writes it. Free or embedded is the route's default (decided 2026-12-25) and
# is recorded as a default, never as somebody's declaration.
MANIFEST_ARTIFACT_SCHEMA_ID = "video_only_v1"
ROUTE_DEFAULT_CONTEXT = {
    "recording_type": "behavior",
    "recording_subtype": "free",
    "behavior_mode": "free",
}
RECORDING_CONTEXT_ORIGIN_ATTR = EXTERNAL_RECORDING_CONTEXT_ORIGIN_ATTR
ROUTE_DEFAULT_ORIGIN = EXTERNAL_ROUTE_DEFAULT_ORIGIN

MATERIALIZED_BY_LINK = "hard_link"
MATERIALIZED_BY_COPY = "copy_across_filesystems"

# The lab Orange's PTP summary. The external clock loader refuses a recording
# that carries it; only camera files are linked into the store, so the import
# refuses the folder itself.
_LAB_CLOCK_SUMMARY_NAME = "ptp_sync_summary.json"

_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH

# Chroma: the profile's pixel contract describes the monochrome frame path,
# and the recording does not say which path ran. A monochrome frame copied to
# four equal channels has no colour, so both chroma planes hold the neutral
# value in every sample. The tolerance is zero: the one recording measured
# (2026-12-24) held 128 in every chroma sample of six frames.
CHROMA_METHOD = EXTERNAL_CHROMA_METHOD
CHROMA_NEUTRAL_VALUE = EXTERNAL_CHROMA_NEUTRAL_VALUE
CHROMA_NEUTRAL_TOLERANCE = EXTERNAL_CHROMA_NEUTRAL_TOLERANCE
CHROMA_SAMPLE_FRACTIONS = (0.0, 0.5, 0.95)
# 8-bit planar 4:2:0, the only layouts the default measurement reads.
CHROMA_PIXEL_FORMATS = ("yuv420p", "yuvj420p")

NOT_DONE_BY_THIS_IMPORT = (
    "registry_row_and_registration",
    "dish_geometry",
    "any_behavior_run",
    "metazebrobot_lookup_or_usage_link",
)

ChromaMeasure = Callable[[Path, Mapping[str, Any]], Mapping[str, Any]]


class ExternalImportVerificationError(ValueError):
    """A store recording is not what its external import receipt binds."""


@dataclass(frozen=True)
class ExternalImportResult:
    """What one ``import_external`` call did, per camera."""

    document: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return self.document


@dataclass(frozen=True)
class _PlannedFile:
    role: str  # "video", "frame_table" or "keyframes"
    name: str  # the file's name in the source folder
    relative_path: str  # where it goes, relative to the recording folder


@dataclass(frozen=True)
class _CameraPlan:
    serial: str
    identity: SourceRecordingIdentity
    frame_table_sha256: str
    recording_name: str
    recording_dir: Path
    zarr_path: Path
    files: tuple[_PlannedFile, ...]

    def file(self, role: str) -> _PlannedFile | None:
        return next((item for item in self.files if item.role == role), None)

    @property
    def lock_plan(self) -> dict[str, str]:
        # The organizer's lock is named by a sha256; a recording id is one.
        return {
            "destination_root": str(self.recording_dir.parent),
            "snapshot_id": "sha256:" + self.identity.recording_id.rsplit("_", 1)[-1],
        }


class _RecordingProbe:
    """The video probe, remembering what it returned for each file."""

    def __init__(self, probe: VideoProbe):
        self._probe = probe
        self.seen: dict[str, dict[str, Any]] = {}

    def __call__(self, path: Path) -> Mapping[str, Any]:
        result = dict(self._probe(path))
        self.seen[Path(path).name] = result
        return result


class _StoreInode:
    """Proves a source name is the already verified store file: the same inode."""

    def __init__(self, store_file: Path):
        self._store_file = store_file

    def proves(self, path: Path, expected: Mapping[str, Any]) -> bool:
        try:
            here, there = path.lstat(), self._store_file.lstat()
        except OSError:
            return False
        return (
            stat.S_ISREG(here.st_mode)
            and (here.st_dev, here.st_ino) == (there.st_dev, there.st_ino)
            and here.st_size == expected["size_bytes"]
        )


# ------------------------------------------------------------ before the claim


def _validated_store_root(store_root: Path | str | None) -> Path:
    """The store root the caller named; there is no default and none is made."""

    if store_root is None or not str(store_root):
        raise IntakeRefused(
            "import-external needs the store root named; there is no default",
            code="external_store_root_required",
        )
    root = Path(os.path.abspath(Path(store_root)))
    if any(path.is_symlink() for path in (root, *root.parents)):
        raise IntakeRefused(
            f"store root {root} contains a symbolic link", code="external_store_root_is_a_link"
        )
    # Decided from the path alone, so the answer does not depend on whether
    # the retired store happens to be mounted on this machine.
    require_live_destination_root(root)
    if not root.is_dir():
        raise IntakeRefused(
            f"store root {root} is not an existing folder; the import does not create it",
            code="external_store_root_missing",
        )
    if "recordings" not in {part.casefold() for part in root.parts}:
        # The identity owner's rule for every source recording
        # (registry/recording_identity_authority._resolve_regular_source_target).
        raise IntakeRefused(
            f"store root {root} is not beneath a folder named 'recordings'",
            code="external_store_root_not_under_recordings",
        )
    # The lab's store is where the sealed route writes: the built-in root and
    # the root PALETTE_RECORDINGS_ROOT names, when it names one. Both are
    # resolved: the store root named here holds no symbolic link (above), so
    # a lab root given through a link must be compared by where it leads.
    lab_roots = {Path(os.path.realpath(delivery.DEFAULT_DESTINATION_ROOT))}
    try:
        lab_roots.add(Path(os.path.realpath(delivery.default_destination_root())))
    except IntakeRefused:
        pass  # the variable names the retired store, which is refused above
    if any(live in root.parents for live in lab_roots):
        # The lab's store itself is a store root (since the first-import step:
        # the registry marks the class, and the import declares its frame-count
        # proof). A folder inside it is not: a recording there would sit one
        # level too deep for everything that lists the store.
        raise IntakeRefused(
            f"store root {root} is a folder inside the lab's recording store; name "
            "the store itself, or a store outside it",
            code="external_store_root_inside_the_lab_store",
        )
    return root


def _source_folder(source_dir: Path | str) -> Path:
    folder = Path(source_dir)
    try:
        is_folder = folder.is_dir()
    except OSError as exc:
        raise IntakeRefused(
            f"external source could not be read: {exc}", code="external_source_unreadable"
        ) from exc
    if not is_folder:
        raise IntakeRefused(
            f"external source is not a folder: {folder}", code="external_source_not_a_folder"
        )
    # The organizer's file helpers refuse a path through a link; a folder that
    # is a link, or sits below one, is entered by its real path.
    return folder.resolve()


def _overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _fitting_inspection(
    folder: Path, profile: ExternalProducerProfile, probe: VideoProbe
) -> dict[str, Any]:
    """Inspect the folder; refuse unless it fits the profile. Reads only."""

    try:
        names = {path.name for path in folder.iterdir()}
        document = inspect_external(folder, profile.profile_id, probe_video=probe).to_json()
    except OSError as exc:
        # An unreadable folder or video is a property of what was delivered.
        raise IntakeRefused(
            f"external source could not be read: {exc}", code="external_source_unreadable"
        ) from exc
    problems = list(document["problems"])
    if _LAB_CLOCK_SUMMARY_NAME in names:
        problems.append(
            {
                "code": "belongs_on_the_sealed_route",
                "camera": None,
                "detail": f"the folder holds {_LAB_CLOCK_SUMMARY_NAME}, the lab Orange's clock "
                "summary: its frame clock is not a producer profile's",
            }
        )
    if problems:
        codes = sorted({problem["code"] for problem in problems})
        raise IntakeRefused(
            f"{folder} does not fit producer profile {profile.profile_id}: {', '.join(codes)}",
            code="external_folder_does_not_fit_profile",
            details={
                "producer_profile_id": profile.profile_id,
                "problem_codes": codes,
                "problems": problems,
            },
        )
    return document


def _clean_checkout() -> dict[str, Any]:
    """This checkout's commit; a receipt names it, so it must be clean."""

    from fisheye.intake.importing import _importer_checkout

    code = _importer_checkout()
    sha, dirty = code.get("git_sha"), code.get("git_dirty")
    if sha is None or dirty is None:
        raise RuntimeError("the importer checkout's git identity is unavailable; retry")
    if dirty is not False or type(sha) is not str or len(sha) != 40:
        raise IntakeRefused(
            "import-external requires a clean commit-pinned Palette checkout",
            code="external_import_dirty_checkout",
        )
    return {"git_sha": sha, "git_dirty": False}


def _table_sha256(camera: Mapping[str, Any]) -> str:
    return camera["facts"]["frame_table"]["value"]["sha256"]


def _delivery(document: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    cameras = sorted(
        (
            {"camera_serial": camera["camera_serial"], "frame_table_sha256": _table_sha256(camera)}
            for camera in document["cameras"]
        ),
        key=lambda item: item["camera_serial"],
    )
    delivery_id = canonical_json_sha256({"schema_id": DELIVERY_SCHEMA, "cameras": cameras})
    return {
        "schema_id": DELIVERY_SCHEMA,
        "delivery_id": f"external_delivery_{delivery_id}",
        "camera_ids": [camera["camera_serial"] for camera in cameras],
        "source_folder_name": folder.name,
        "dated_folder_name": document["dated_folder_name"],
    }


def _plan_cameras(
    document: Mapping[str, Any], *, store: Path, profile: ExternalProducerProfile
) -> list[_CameraPlan]:
    plans = []
    for camera in document["cameras"]:
        serial = camera["camera_serial"]
        table_sha256 = _table_sha256(camera)
        session = minted_session_id(camera_serial=serial, frame_table_sha256=table_sha256)
        identity = SourceRecordingIdentity.from_mapping(
            {
                SOURCE_RECORDING_IDENTITY_PROFILE_ATTR: SOURCE_RECORDING_IDENTITY_PROFILE,
                "recording_id": recording_id_from_session_camera(
                    session_uuid=session, camera_id=serial
                ),
                "session_uuid": session,
                "camera_id": serial,
                SOURCE_RECORDING_ID_MAPPING_PROFILE_ATTR: SOURCE_RECORDING_ID_MAPPING_PROFILE,
                SESSION_ID_MINTING_ATTR: {
                    "profile": SESSION_ID_MINTING_PROFILE,
                    "camera_serial": serial,
                    "frame_table_sha256": table_sha256,
                },
            }
        )
        # The sealed route's folder form: <session id>_Cam<camera id>.
        name = f"{session}_Cam{serial}"
        files = [
            _PlannedFile("video", profile.video_name(serial), f"cams/{profile.video_name(serial)}"),
            _PlannedFile(
                "frame_table",
                profile.frame_table_name(serial),
                f"cams/{profile.frame_table_name(serial)}",
            ),
        ]
        if camera["keyframe_file"] is not None:
            files.append(
                _PlannedFile("keyframes", camera["keyframe_file"], f"cams/{camera['keyframe_file']}")
            )
        plans.append(
            _CameraPlan(
                serial=serial,
                identity=identity,
                frame_table_sha256=table_sha256,
                recording_name=name,
                recording_dir=store / name,
                zarr_path=store / name / "zarr" / f"{name}_analysis.zarr",
                files=tuple(files),
            )
        )
    return sorted(plans, key=lambda plan: plan.identity.recording_id)


def _refuse_source_files_of_another_owner(folder: Path, cameras: list[_CameraPlan]) -> None:
    """A linked file keeps its owner, who could make it writable again.

    Design section 9: the file in the store must not be changeable afterwards
    by whoever recorded it, so the import refuses or copies. It refuses: a
    copy of a video of this size is what the design decided against.
    """

    foreign = []
    try:
        for camera in cameras:
            for item in camera.files:
                info = (folder / item.name).lstat()
                if info.st_uid != os.geteuid():
                    foreign.append(item.name)
    except OSError as exc:
        raise IntakeRefused(
            f"external source could not be read: {exc}", code="external_source_unreadable"
        ) from exc
    if foreign:
        raise IntakeRefused(
            f"{', '.join(sorted(foreign))} belong to another user, who could change them "
            "after they are linked into the store; have the files handed over first",
            code="external_source_owned_by_another_user",
            details={"files": sorted(foreign)},
        )


def _refuse_source_files_with_another_name(folder: Path, cameras: list[_CameraPlan]) -> None:
    """A file with a second hard link stays reachable, and changeable, under it.

    Design section 9: the file in the store must not be changeable afterwards
    through a name outside the store. A source file whose only other name is
    its own store file (what an interrupted import leaves) is this import's.
    """

    linked = []
    try:
        for camera in cameras:
            for item in camera.files:
                info = (folder / item.name).lstat()
                if info.st_nlink <= 1:
                    continue
                try:
                    there = (camera.recording_dir / item.relative_path).lstat()
                except FileNotFoundError:
                    there = None
                own_store_file = (
                    there is not None
                    and (there.st_dev, there.st_ino) == (info.st_dev, info.st_ino)
                    and info.st_nlink == 2
                )
                if not own_store_file:
                    linked.append(item.name)
    except OSError as exc:
        raise IntakeRefused(
            f"external source could not be read: {exc}", code="external_source_unreadable"
        ) from exc
    if linked:
        raise IntakeRefused(
            f"{', '.join(sorted(linked))} have another hard link outside the store, under "
            "which the stored file could still be changed; remove the other name first",
            code="external_source_has_another_hard_link",
            details={"files": sorted(linked)},
        )


def _validated_outputs(
    folder: Path, store: Path, run_dir: Path | str, status_path: Path | str | None
) -> tuple[Path, Path]:
    """Check (never create) the attempt's run directory and status file."""

    selected_run = Path(os.path.abspath(Path(run_dir)))
    if any(path.is_symlink() for path in (selected_run, *selected_run.parents)):
        raise IntakeRefused("run directory contains a symbolic link")
    if _overlap(selected_run, folder) or _overlap(selected_run, store):
        raise IntakeRefused("run directory must be separate from the source and the store")
    if selected_run.exists():
        raise IntakeRefused(f"run directory already exists: {selected_run}")
    selected = Path(os.path.abspath(Path(status_path or selected_run / STATUS_NAME)))
    if any(path.is_symlink() for path in (selected, *selected.parents)):
        raise IntakeRefused("status path contains a symbolic link")
    if selected.is_relative_to(folder) or selected.is_relative_to(store):
        raise IntakeRefused("status path would write into the source or the store")
    if selected.exists():
        raise IntakeRefused("status destination already exists")
    if selected.is_relative_to(selected_run) and selected != selected_run / STATUS_NAME:
        raise IntakeRefused("custom status path overlaps the run directory")
    return selected_run, selected


# ------------------------------------------------------------------ chroma


def measure_chroma_planes(video_path: Path, probed: Mapping[str, Any]) -> dict[str, Any]:
    """Decode a few frames in the video's own pixel format; report the chroma range.

    ``ffmpeg`` writes each frame as raw planes with no conversion (the output
    pixel format is the stream's own), and the U and V planes are read as they
    are. One frame is taken at each of ``CHROMA_SAMPLE_FRACTIONS`` of the
    container's duration: decoding starts at the keyframe at or before that
    time and the frame at that time is the one read. A container that states
    no duration gives one sample, the first frame. Only 8-bit planar 4:2:0
    is read. A video that cannot be decoded is refused;
    a missing ``ffmpeg`` is a fault of this computer and is raised as one.
    """

    import numpy as np

    pixel_format = probed.get("pix_fmt")
    width, height = probed.get("width"), probed.get("height")
    duration = probed.get("duration_seconds")
    if pixel_format not in CHROMA_PIXEL_FORMATS:
        raise IntakeRefused(
            f"{video_path.name} has pixel format {pixel_format!r}; the chroma measurement "
            f"reads only {', '.join(CHROMA_PIXEL_FORMATS)}",
            code="external_video_pixel_format_not_supported",
        )
    if type(width) is not int or type(height) is not int or width < 2 or height < 2:
        raise IntakeRefused(
            f"{video_path.name} states no frame size", code="external_video_undecodable"
        )
    luma = width * height
    chroma_shape = ((height + 1) // 2, (width + 1) // 2)
    chroma = chroma_shape[0] * chroma_shape[1]
    samples = []
    for fraction in CHROMA_SAMPLE_FRACTIONS:
        seconds = float(duration) * fraction if duration else 0.0
        command = [
            "ffmpeg", "-v", "error", "-nostdin", "-ss", f"{seconds:.3f}", "-i", str(video_path),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", str(pixel_format), "-",
        ]
        try:
            done = subprocess.run(command, check=False, capture_output=True)
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is not installed here; chroma was not measured") from exc
        if done.returncode != 0 or len(done.stdout) != luma + 2 * chroma:
            raise IntakeRefused(
                f"{video_path.name} could not be decoded at {seconds:.3f} s "
                f"({len(done.stdout)} bytes; {done.stderr.decode(errors='replace')[-300:]!r})",
                code="external_video_undecodable",
            )
        planes = np.frombuffer(done.stdout, dtype=np.uint8, offset=luma)
        u_plane, v_plane = planes[:chroma], planes[chroma:]
        samples.append(
            {
                "at_fraction_of_duration": fraction,
                "at_seconds": round(seconds, 3),
                "u_minimum": int(u_plane.min()),
                "u_maximum": int(u_plane.max()),
                "v_minimum": int(v_plane.min()),
                "v_maximum": int(v_plane.max()),
            }
        )
        if not duration:
            break  # no duration to place the other samples in
    return {
        "method": CHROMA_METHOD,
        "pixel_format": pixel_format,
        "frames_sampled": len(samples),
        "samples": samples,
        "minimum": min(min(s["u_minimum"], s["v_minimum"]) for s in samples),
        "maximum": max(max(s["u_maximum"], s["v_maximum"]) for s in samples),
    }


def _neutral_chroma(
    video: Path, probed: Mapping[str, Any], measure: ChromaMeasure, profile: ExternalProducerProfile
) -> dict[str, Any]:
    """Measure the chroma planes and refuse a video that carries colour."""

    measurement = json.loads(json.dumps(dict(measure(video, probed))))
    low, high, frames = (
        measurement.get("minimum"), measurement.get("maximum"), measurement.get("frames_sampled"),
    )
    if not all(type(value) is int for value in (low, high, frames)) or frames < 1:
        raise RuntimeError("the chroma measurement returned no minimum, maximum and frame count")
    neutral = (
        low >= CHROMA_NEUTRAL_VALUE - CHROMA_NEUTRAL_TOLERANCE
        and high <= CHROMA_NEUTRAL_VALUE + CHROMA_NEUTRAL_TOLERANCE
    )
    record = {
        "origin": ORIGIN_MEASURED,
        "value": {
            **measurement,
            "neutral_value": CHROMA_NEUTRAL_VALUE,
            "tolerance": CHROMA_NEUTRAL_TOLERANCE,
            "planes_neutral": neutral,
        },
        "meaning": "neutral chroma planes in the sampled frames mean the producer's "
        "monochrome frame path; frames that were not sampled were not measured",
    }
    if not neutral:
        raise IntakeRefused(
            f"{video.name} carries colour in its chroma planes ({low} to {high}; neutral is "
            f"{CHROMA_NEUTRAL_VALUE}): pixel contract {profile.pixels.pixel_contract_name} "
            "describes the monochrome frame path only",
            code="external_video_chroma_not_neutral",
            details={"chroma": record["value"]},
        )
    return record


# ------------------------------------------------------------ under the claim


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    info = path.lstat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _source_changed(detail: str) -> IntakeRefused:
    return IntakeRefused(
        f"the source changed while it was imported: {detail}",
        code="external_source_changed_during_import",
    )


def _measure_sources(
    folder: Path,
    cameras: list[_CameraPlan],
    profile: ExternalProducerProfile,
    *,
    probe_video: VideoProbe,
    measure_chroma: ChromaMeasure,
) -> dict[str, dict[str, Any]]:
    """Inspect, measure and hash the cameras about to be imported.

    The inspection and the chroma measurement come first because they are
    cheap; the checksum of a large video takes hours. What ties them to the
    bytes that are linked: the frame table's checksum is the inspection's, and
    no file's identity on disk (device, inode, size, modification and change
    time) may differ between before the inspection and after the hash.
    """

    try:
        before = {
            item.name: _signature(folder / item.name)
            for camera in cameras
            for item in camera.files
        }
        probe = _RecordingProbe(probe_video)
        gate = _fitting_inspection(folder, profile, probe)
        inspected = {camera["camera_serial"]: camera for camera in gate["cameras"]}
        measured: dict[str, dict[str, Any]] = {}
        for camera in cameras:
            found = inspected.get(camera.serial)
            if found is None or _table_sha256(found) != camera.frame_table_sha256:
                raise _source_changed(f"camera {camera.serial}'s frame table is another file now")
            if (found["keyframe_file"] is not None) != (camera.file("keyframes") is not None):
                raise _source_changed(f"camera {camera.serial}'s keyframe file came or went")
            video = camera.file("video")
            probed = probe.seen[video.name]
            chroma = _neutral_chroma(folder / video.name, probed, measure_chroma, profile)
            refs = {item.role: file_ref(folder, item.name) for item in camera.files}
            if refs["frame_table"]["sha256"] != camera.frame_table_sha256:
                raise _source_changed(f"{camera.file('frame_table').name} has another checksum")
            measured[camera.serial] = {
                "facts": found["facts"], "probed": probed, "chroma": chroma, "refs": refs,
            }
        after = {name: _signature(folder / name) for name in before}
    except OSError as exc:
        raise IntakeRefused(
            f"external source could not be read: {exc}", code="external_source_unreadable"
        ) from exc
    moved = sorted(name for name in before if before[name] != after[name])
    if moved:
        raise _source_changed(f"{', '.join(moved)} moved between the inspection and the checksum")
    return measured


def _materialize(folder: Path, camera: _CameraPlan, refs: Mapping[str, Mapping[str, Any]],
                 restore: list[tuple[Path, int, tuple[int, int]]]) -> dict[str, dict[str, Any]]:
    """Link the camera's files into the store, read-only; say which were copied."""

    from fisheye.utils.organize_transfer_recordings import _materialize_file

    files: dict[str, dict[str, Any]] = {}
    for item in camera.files:
        source, destination = folder / item.name, camera.recording_dir / item.relative_path
        ref = refs[item.role]
        observed = source.lstat()
        restore.append((source, stat.S_IMODE(observed.st_mode), (observed.st_dev, observed.st_ino)))
        _materialize_file(source, destination, ref)
        current = destination.lstat()
        if current.st_mode & _WRITE_BITS:
            # The organizer's helper clears the write bits of videos only.
            os.chmod(destination, stat.S_IMODE(current.st_mode) & ~_WRITE_BITS)
            carry_digest(current, destination.lstat(), destination.name)
        final = destination.lstat()
        if final.st_uid != os.geteuid() or final.st_mode & _WRITE_BITS:
            raise IntakeRefused(
                f"{destination} would stay changeable by another user or is still writable",
                code="external_store_file_not_protected",
            )
        linked = (final.st_dev, final.st_ino) == (observed.st_dev, observed.st_ino)
        files[item.role] = {
            "relative_path": item.relative_path,
            "source_name": item.name,
            "size_bytes": ref["size_bytes"],
            "sha256": ref["sha256"],
            "mtime_ns": final.st_mtime_ns,
            "materialization": MATERIALIZED_BY_LINK if linked else MATERIALIZED_BY_COPY,
        }
    return files


def _restore_source_modes(restore: list[tuple[Path, int, tuple[int, int]]]) -> None:
    """After a failed import, give a linked source file its mode back."""

    for source, mode, identity in restore:
        try:
            info = source.lstat()
            if stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == identity:
                if stat.S_IMODE(info.st_mode) != mode:
                    os.chmod(source, mode)
        except OSError as exc:
            print(f"Source mode not restored for {source}: {exc}", file=sys.stderr)


def _manifest(
    camera: _CameraPlan, delivery_record: Mapping[str, Any], profile: ExternalProducerProfile
) -> dict[str, Any]:
    return {
        **camera.identity.manifest_fields(),
        "recording_name": camera.recording_name,
        **ROUTE_DEFAULT_CONTEXT,
        RECORDING_CONTEXT_ORIGIN_ATTR: ROUTE_DEFAULT_ORIGIN,
        "artifact_schema_id": MANIFEST_ARTIFACT_SCHEMA_ID,
        INTAKE_CLASS_ATTR: INTAKE_CLASS_EXTERNAL,
        PRODUCER_PROFILE_ID_ATTR: profile.profile_id,
        DELIVERY_ATTR: dict(delivery_record),
        "video_streams": {
            "streams": {
                "full": {
                    # The registry's views select a recording's video by
                    # this word; without it the stream row exists and the
                    # views show no video path.
                    "output_kind": "full",
                    "video": camera.file("video").relative_path,
                    "frame_clock_metadata": camera.file("frame_table").relative_path,
                }
            }
        },
    }


def _write_manifest(camera: _CameraPlan, manifest: Mapping[str, Any]) -> None:
    path = camera.recording_dir / "recording_manifest.json"
    if path.is_symlink():
        raise IntakeRefused(f"{path} is a symbolic link", code="external_store_manifest_differs")
    if path.exists():
        if strict_json(path) != json.loads(json.dumps(manifest)):
            raise IntakeRefused(
                f"{path} exists and is not this import's manifest; the store recording is "
                "left as it is",
                code="external_store_manifest_differs",
            )
        return
    write_json_atomic(path, dict(manifest), overwrite=False)


def _record(
    camera: _CameraPlan,
    profile: ExternalProducerProfile,
    *,
    delivery_record: Mapping[str, Any],
    files: Mapping[str, Mapping[str, Any]],
    measured: Mapping[str, Any],
    clock: Any,
    authority: Mapping[str, Any],
    frame_count_proof: Mapping[str, Any],
) -> dict[str, Any]:
    """Every fact this import took in, with its origin (design section 3)."""

    facts = json.loads(json.dumps(measured["facts"]))
    video = facts["video"]["value"]
    video.update(sha256=files["video"]["sha256"], sha256_status="measured")
    if "keyframes" not in files:
        files = {
            **files,
            "keyframes": {
                "origin": ORIGIN_MISSING,
                "reason": "not_in_the_delivered_folder",
            },
        }
    record = {
        "schema_id": RECORD_SCHEMA,
        INTAKE_CLASS_ATTR: INTAKE_CLASS_EXTERNAL,
        PRODUCER_PROFILE_ID_ATTR: profile.profile_id,
        "producer_profile": profile.to_json(),
        "producer_profile_selection": PROFILE_SELECTION,
        "identity": camera.identity.manifest_fields(),
        "delivery": dict(delivery_record),
        "files": files,
        "facts": facts,
        "recording_context": {**ROUTE_DEFAULT_CONTEXT, "origin": ROUTE_DEFAULT_ORIGIN},
        "pixels": {
            "pixel_contract_name": profile.pixels.pixel_contract_name,
            "container_colour_range_tag": {
                "origin": ORIGIN_MEASURED,
                "value": video.get("color_range"),
                "source": "video_container_metadata_not_a_decode",
            },
            "chroma": measured["chroma"],
        },
        "dish_geometry": {"origin": ORIGIN_MISSING, "reason": MISSING_REASON},
        "frame_clock": {
            "record_sha256": clock.record_sha256,
            "source_kind": clock.record["source"]["kind"],
            "frame_table_sha256": camera.frame_table_sha256,
            "row_count": clock.row_count,
        },
        "acquisition_frame": {
            "ref": authority["frame_record_ref"],
            "sha256": authority["frame_record_sha256"],
        },
        # Where the declared frame-count proof is, and its digest. The proof
        # record itself is on the frame domain's node; through this entry the
        # import receipt binds it.
        "frame_count_proof": dict(frame_count_proof),
        "not_done_by_this_import": list(NOT_DONE_BY_THIS_IMPORT),
    }
    return json.loads(json.dumps(record))


def _publish_frame_count_proof(
    camera: _CameraPlan,
    *,
    frame: Any,
    clock: Any,
    container_frame_count: Any,
    frame_table_rows: int,
    video_sha256: str,
) -> dict[str, Any]:
    """Declare what stands behind the frame count, and read the declaration back.

    No detector has decoded this video. What the import established is that
    three descriptions of it give one number: the container's frame count
    (ffprobe's stream ``nb_frames``, the reading the inspection judged), the
    data rows of the frame table, whose ids the clock loader found to be
    exactly 0..n-1, and the frame domain record's count. That is declared in
    one digest-stamped record on the frame domain's node
    (``fisheye.shared.acquisition_frame_count_proof``); it is not a decoded
    count and the record says so. The record is then read back through the
    reader every consumer uses, against the published clock, so an import
    never leaves a proof its own readers would refuse.
    """

    import zarr

    from fisheye.shared.acquisition_frame_count_proof import (
        ACQUISITION_FRAME_COUNT_PROOF_ATTR,
        CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES,
        AcquisitionFrameCountProofError,
        acquisition_frame_count_proof_record,
        require_declared_frame_count_proof,
    )
    from fisheye.shared.coordinate_record import stamp_and_bind_persisted_coordinate_record

    node_path = frame.record_ref[1:].partition("@")[0]
    root = zarr.open_group(str(camera.zarr_path), mode="r+", zarr_format=3, use_consolidated=False)
    video = dict(root.attrs)["source_video_metadata"]
    table = camera.file("frame_table").relative_path
    try:
        record = acquisition_frame_count_proof_record(
            source_total_frames=frame.record.source_total_frames,
            container_frame_count=container_frame_count,
            frame_table_row_count=frame_table_rows,
            frame_record_ref=frame.record_ref,
            frame_record_sha256=frame.record_sha256,
            source_video_locator=video.get("locator"),
            source_video_fingerprint=video.get("file_fingerprint"),
            source_video_sha256=video_sha256,
            container_frame_count_method=CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES,
            frame_table_relative_path=table,
            frame_table_sha256=camera.frame_table_sha256,
        )
    except AcquisitionFrameCountProofError as exc:
        raise IntakeRefused(
            f"nothing stands behind the frame count of {camera.identity.recording_id}: {exc}",
            code="external_frame_count_not_provable",
        ) from exc
    stamp_and_bind_persisted_coordinate_record(
        root[node_path], record, attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR
    )
    reread = zarr.open_group(str(camera.zarr_path), mode="r", zarr_format=3, use_consolidated=False)
    try:
        declared = require_declared_frame_count_proof(
            reread[node_path],
            recording_dir=camera.recording_dir,
            frame_record_ref=frame.record_ref,
            frame_record_sha256=frame.record_sha256,
            video=dict(reread.attrs)["source_video_metadata"],
            total_frames=video.get("total_frames"),
            clock_row_count=clock.row_count,
            clock_source_kind=clock.record["source"]["kind"],
            clock_frame_table_sha256=clock.record["clock_semantic_evidence"]["frame_table"][
                "sha256"
            ],
        )
    except AcquisitionFrameCountProofError as exc:
        raise RuntimeError(
            f"the frame-count proof this import wrote does not read back: {exc}"
        ) from exc
    if declared["source_video_sha256"] != video_sha256:
        raise RuntimeError("the frame-count proof read back names another video checksum")
    return {
        "proof": declared["proof"],
        "record_sha256": declared["record_sha256"],
        "attr": ACQUISITION_FRAME_COUNT_PROOF_ATTR,
        "node": node_path,
    }


def _import_camera(
    folder: Path,
    camera: _CameraPlan,
    profile: ExternalProducerProfile,
    *,
    delivery_record: Mapping[str, Any],
    measured: Mapping[str, Any],
    code: Mapping[str, Any],
    restore: list[tuple[Path, int, tuple[int, int]]],
) -> None:
    """Write one camera's recording into the store, up to its published receipt."""

    import zarr

    from fisheye.registry.recording_identity_authority import (
        collect_regular_source_recording_identity,
    )
    from fisheye.shared.acquisition_frame_clock import (
        load_external_acquisition_frame_clock_source,
        publish_acquisition_frame_clock,
    )
    from fisheye.shared.pixel_frame_authority import load_persisted_acquisition_camera_authority
    from fisheye.utils.import_recording_analysis import (
        RecordingAnalysisPlan,
        _consolidate_current_source_publication,
        apply_video_metadata,
        ensure_analysis_archive,
    )

    files = _materialize(folder, camera, measured["refs"], restore)
    _write_manifest(camera, _manifest(camera, delivery_record, profile))
    plan = RecordingAnalysisPlan(
        recording_dir=camera.recording_dir,
        h5_path=None,
        cam_video=camera.recording_dir / camera.file("video").relative_path,
        zarr_path=camera.zarr_path,
    )
    ensure_analysis_archive(plan)
    root = zarr.open_group(str(camera.zarr_path), mode="r+", zarr_format=3, use_consolidated=False)
    for name, value in (
        (INTAKE_CLASS_ATTR, INTAKE_CLASS_EXTERNAL),
        (PRODUCER_PROFILE_ID_ATTR, profile.profile_id),
        # behavior / free / free on this root is the route's default, not a
        # fact the producer declared; a reader of root attributes must see so.
        (RECORDING_CONTEXT_ORIGIN_ATTR, ROUTE_DEFAULT_ORIGIN),
    ):
        # Written once; a root that states another value is not this route's.
        if root.attrs.get(name) is None:
            root.attrs[name] = value
        elif root.attrs[name] != value:
            raise IntakeRefused(
                f"{camera.zarr_path} already states {name}={root.attrs[name]!r}",
                code="external_store_root_differs",
            )
    # The container reading the inspection judged is the one written.
    authority = apply_video_metadata(plan, overwrite=False, container_metadata=measured["probed"])

    root = zarr.open_group(str(camera.zarr_path), mode="r+", zarr_format=3, use_consolidated=False)
    _ownership, frame = load_persisted_acquisition_camera_authority(
        root, expected_camera_id=camera.serial
    )
    rows = measured["facts"]["frame_continuity"]["value"]["frame_table_rows"]
    if frame.record.source_total_frames != rows:
        raise IntakeRefused(
            f"the acquisition frame record states {frame.record.source_total_frames} frames "
            f"and the frame table has {rows} rows",
            code="external_frame_record_differs_from_frame_table",
        )
    source = load_external_acquisition_frame_clock_source(
        camera.recording_dir,
        camera_id=camera.serial,
        frame_table_path=camera.file("frame_table").relative_path,
        producer_profile_id=profile.profile_id,
        expected_frame_count=rows,
    )
    if source.clock_semantic_evidence["frame_table"]["sha256"] != camera.frame_table_sha256:
        raise _source_changed("the store's frame table is not the one that was inspected")
    clock = publish_acquisition_frame_clock(root, source)

    # Before the record and the receipt, so that the receipt binds it.
    frame_count_proof = _publish_frame_count_proof(
        camera, frame=frame, clock=clock,
        container_frame_count=measured["probed"].get("total_frames"),
        frame_table_rows=rows, video_sha256=files["video"]["sha256"],
    )

    record = _record(
        camera, profile, delivery_record=delivery_record, files=files, measured=measured,
        clock=clock, authority=authority, frame_count_proof=frame_count_proof,
    )
    root = zarr.open_group(str(camera.zarr_path), mode="r+", zarr_format=3, use_consolidated=False)
    root.attrs[RECORD_ATTR] = record
    _consolidate_current_source_publication(plan, crop_ledger_sha256=None)

    if _clean_checkout() != dict(code):
        raise RuntimeError("the Palette checkout changed during the import")
    # The receipt states that the store holds these files. Check that first:
    # a linked file could have been changed through its source name since its
    # checksum was taken. The digest memo answers for a file whose identity on
    # disk has not moved, so an unchanged video is not read again.
    for item in files.values():
        stored = camera.recording_dir / item["relative_path"]
        info = stored.lstat()
        # A linked file has two names until its source name is retired (the
        # store's and the source's); a copied one has the store's only. One
        # more is a name made since the check before the lock, under which the
        # stored file could be changed after the receipt.
        names = 2 if item["materialization"] == MATERIALIZED_BY_LINK else 1
        if info.st_nlink != names:
            raise IntakeRefused(
                f"{item['relative_path']} has {info.st_nlink} names and this import gave it "
                f"{names}: another hard link was made during the import; remove it first",
                code="external_source_has_another_hard_link",
                details={"files": [item["source_name"]]},
            )
        if info.st_mode & _WRITE_BITS:
            raise _source_changed(f"{item['relative_path']} became writable in the store")
        if file_ref(camera.recording_dir, item["relative_path"])["sha256"] != item["sha256"]:
            raise _source_changed(
                f"{item['relative_path']} in the store no longer has the checksum that was taken"
            )
    receipt = RecordingImportReceipt.create(
        producer_id=EXTERNAL_RECORDING_IMPORT_PRODUCER_ID,
        producer_git_sha=code["git_sha"],
        producer_git_dirty=False,
        # The receipt's grammar is closed. The record's digest stands where the
        # sealed route puts its option digest, and through it the receipt binds
        # the intake class, the profile, every file's sha256 (the video's full
        # checksum among them), link or copy, the chroma measurement and the
        # clock.
        config_sha256=canonical_json_sha256(record),
        target_relative_path=camera.zarr_path.relative_to(camera.recording_dir).as_posix(),
        identity_claim=collect_regular_source_recording_identity(camera.zarr_path),
        acquisition_ownership_ref=authority["ownership_record_ref"],
        acquisition_ownership_sha256=authority["ownership_record_sha256"],
        acquisition_frame_ref=authority["frame_record_ref"],
        acquisition_frame_sha256=authority["frame_record_sha256"],
    )
    publish_recording_import_receipt(camera.zarr_path, receipt)


def verify_external_import(zarr_path: Path | str, *, hash_files: bool = True) -> dict[str, Any]:
    """Check one store recording against its external import receipt. Reads only.

    The check itself is the registry's ``verify_external_recording_import``,
    which is also what the registry runs before it writes a row for the
    recording: the identity claim is collected from the manifest and the Zarr
    root; there must be exactly one receipt, issued by this route; the
    receipt must match the live identity and acquisition authority; the
    ``external_intake`` record must be the one the receipt binds and must
    agree with the manifest and the root; every file must be in place,
    read-only and of the recorded size, with the recorded sha256
    (``hash_files``) or, without a full read, the recorded modification time;
    and the published clock must be the record's and must rebuild from the
    store's frame table.
    """

    from fisheye.registry.recording_identity_authority import (
        RecordingIdentityAuthorityError,
        verify_external_recording_import,
    )

    def fail(message: str) -> ExternalImportVerificationError:
        return ExternalImportVerificationError(f"{zarr_path}: {message}")

    resolved = Path(zarr_path).resolve()
    try:
        claim_evidence, receipt, recording_dir, record = verify_external_recording_import(
            resolved, hash_files=hash_files
        )
    except ExternalImportVerificationError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RecordingIdentityAuthorityError) as exc:
        # The caller tells a store that could not be read (retry) from one that
        # does not verify (refusal) by the cause. The registry's verifier wraps
        # a read failure in its own error, so the read failure is looked for
        # along the chain of causes.
        cause: BaseException | None = exc
        while cause is not None and not isinstance(cause, OSError):
            cause = cause.__cause__
        raise fail(f"{type(exc).__name__}: {exc}") from (cause or exc)
    return {
        "schema": VERIFICATION_SCHEMA,
        "zarr_path": str(resolved),
        "recording_dir": str(recording_dir),
        "recording_id": claim_evidence.identity.recording_id,
        "session_uuid": claim_evidence.identity.session_uuid,
        "camera_id": claim_evidence.identity.camera_id,
        "receipt_sha256": receipt.receipt_sha256,
        "receipt_path": str(recording_import_receipt_paths(resolved)[0]),
        "producer_git_sha": receipt.producer_git_sha,
        "external_intake_record_sha256": receipt.config_sha256,
        "video_sha256": record["files"]["video"]["sha256"],
        "delivery": record["delivery"],
        "files": record["files"],
        "files_checked_by": "sha256" if hash_files else "size_and_modification_time",
    }


def _has_receipt(camera: _CameraPlan) -> bool:
    return camera.zarr_path.is_dir() and bool(recording_import_receipt_paths(camera.zarr_path))


def _source_name_is_a_store_file(folder: Path, camera: _CameraPlan) -> bool:
    """Whether a source name of the camera is the same file as its store file."""

    for item in camera.files:
        try:
            here = (folder / item.name).lstat()
            there = (camera.recording_dir / item.relative_path).lstat()
        except OSError:
            continue
        if (here.st_dev, here.st_ino) == (there.st_dev, there.st_ino):
            return True
    return False


def _plan_retirement(
    folder: Path, camera: _CameraPlan, verified: Mapping[str, Any], *, replay: bool
) -> tuple[list[tuple[Path, dict[str, Any], list[int], Path | None]], list[str]]:
    """Decide which source names of one verified recording go; change nothing.

    On a replay a source name is retired only when it is the store's own file
    (the same inode): that finishes a retirement an earlier attempt did not.
    Another copy of an imported recording is left where it lies; its frame
    table is the imported one (the ids come from its checksum) and its video
    is compared by size only.
    """

    retire, left = [], []
    for item in camera.files:
        source = folder / item.name
        stored = verified["files"].get(item.role)
        if stored is None or "relative_path" not in stored:
            left.append(item.name)
            continue
        store_file = Path(verified["recording_dir"]) / stored["relative_path"]
        info, kept = source.lstat(), store_file.lstat()
        if info.st_size != stored["size_bytes"]:
            raise IntakeRefused(
                f"{item.name} is not the file imported as {camera.identity.recording_id} "
                "(another size); nothing was retired",
                code="external_source_differs_from_imported_recording",
            )
        same_inode = (info.st_dev, info.st_ino) == (kept.st_dev, kept.st_ino)
        if replay and not same_inode:
            left.append(item.name)
            continue
        expected = {
            "path": item.name, "sha256": stored["sha256"], "size_bytes": stored["size_bytes"],
        }
        signature = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
        retire.append((source, expected, signature, store_file if same_inode else None))
    return retire, left


def _require_one_name_per_store_file(verified: Mapping[str, Any]) -> None:
    named_twice = sorted(
        stored["relative_path"]
        for stored in verified["files"].values()
        if "relative_path" in stored
        and (Path(verified["recording_dir"]) / stored["relative_path"]).lstat().st_nlink != 1
    )
    if named_twice:
        raise IntakeRefused(
            f"{verified['recording_id']} IS imported (its receipt is written and its source "
            f"names are retired), and its store files {', '.join(named_twice)} still have "
            "another name outside the store: a hard link was made during the import. Do "
            "not run import-external for it again (its folder is empty now and no longer "
            "fits the profile): remove the other name, then run register-external, which "
            "refuses the recording until each store file has one name",
            code="external_source_has_another_hard_link",
            details={
                "files": named_twice,
                "recording_imported": True,
                "recording_id": verified["recording_id"],
            },
        )


def _leftover_source_names(folder: Path, store: Path) -> dict[Path, list[tuple[Path, Path]]]:
    """Names in ``folder`` that are a store file of an external recording.

    By store recording folder; found by inode, so nothing is read. These are
    what an attempt leaves when it stops between two retirements: the store
    holds the recording with its receipt, and part of its source names still
    stand in the delivered folder, which then no longer fits the profile.
    """

    names: dict[tuple[int, int], Path] = {}
    for path in sorted(folder.iterdir()):
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            names[(info.st_dev, info.st_ino)] = path
    found: dict[Path, list[tuple[Path, Path]]] = {}
    if names:
        for store_file in sorted(store.glob("external_session_*/cams/*")):
            try:
                info = store_file.lstat()
            except OSError:
                continue
            source = names.get((info.st_dev, info.st_ino))
            if source is not None and stat.S_ISREG(info.st_mode):
                found.setdefault(store_file.parent.parent, []).append((source, store_file))
    return found


def _finish_interrupted_retirement(
    folder: Path,
    store: Path,
    profile: ExternalProducerProfile,
    *,
    run_dir: Path | str,
    status_path: Path | str | None,
) -> ExternalImportResult | None:
    """Retire the source names an earlier attempt left; None when there are none.

    Called when the folder does not fit the profile. A name is retired only
    when it is the store's own file (the same inode) of a recording that has
    its receipt, carries the name the import recorded for it, and the
    recording verifies with every file read in full; and only when the folder
    is the one folder the import recorded for all the recordings named in it
    (one delivery, and its recorded folder name). A folder that holds such
    names and is not that folder is refused and nothing is removed. Anything
    else in the folder is left as it is.
    """

    from fisheye.intake.importing import _Status
    from fisheye.utils.organize_transfer_recordings import _retire_source_file

    leftovers = _leftover_source_names(folder, store)
    # A store folder without a readable receipt is not an import of this
    # route; a name of one of its files is left as it is, like any other name.
    zarrs = {
        recording_dir: zarr_path
        for recording_dir in leftovers
        if _has_readable_receipt(
            zarr_path := recording_dir / "zarr" / f"{recording_dir.name}_analysis.zarr"
        )
    }
    if not zarrs:
        return None
    selected_run, selected_status = _validated_outputs(folder, store, run_dir, status_path)
    code = _clean_checkout()
    payload: dict[str, Any] = {
        "schema_id": STATUS_SCHEMA,
        "status": "failed",
        "source_dir": str(folder),
        "store_root": str(store),
        PRODUCER_PROFILE_ID_ATTR: profile.profile_id,
        INTAKE_CLASS_ATTR: INTAKE_CLASS_EXTERNAL,
        "importer": code,
        "registry": None,
        "execution": {"digest_memo": None},
    }
    status = None
    with ExitStack() as job:
        memo = job.enter_context(digest_memo())
        try:
            verifiers, recordings = [], []
            # The recording id names the lock; it is read before the lock
            # and the recording is verified in full under it.
            cheaply = {
                recording_dir: _verified_in_store(zarr_path, hash_files=False)
                for recording_dir, zarr_path in sorted(zarrs.items())
            }
            _require_the_delivered_folder(folder, leftovers, cheaply)
            for recording_dir, named in cheaply.items():
                try:
                    verify, _descriptor = job.enter_context(
                        claim(
                            {
                                "destination_root": str(recording_dir.parent),
                                "snapshot_id": "sha256:"
                                + named["recording_id"].rsplit("_", 1)[-1],
                            },
                            kind=EXTERNAL_IMPORT_LOCK_KIND,
                        )
                    )
                except IntakeHeld as exc:
                    raise IntakeHeld(
                        f"external recording {named['recording_id']} is held by another "
                        "live import",
                        lock_path=exc.lock_path,
                        holder=exc.holder,
                    ) from exc
                verifiers.append(verify)
            selected_run.mkdir(parents=True, exist_ok=False)
            status = _Status(selected_status, payload)
            plans, fully = [], {}
            for recording_dir, zarr_path in sorted(zarrs.items()):
                proof = fully[recording_dir] = _verified_in_store(zarr_path, hash_files=True)
                by_path = {
                    stored["relative_path"]: stored
                    for stored in proof["files"].values()
                    if "relative_path" in stored
                }
                retire = []
                for source, store_file in leftovers[recording_dir]:
                    stored = by_path.get(store_file.relative_to(recording_dir).as_posix())
                    if stored is None or stored["source_name"] != source.name:
                        raise IntakeRefused(
                            f"{source.name} is another name of {store_file}, and not the "
                            "source name its import recorded; remove it",
                            code="external_source_has_another_hard_link",
                            details={"files": [source.name]},
                        )
                    info = source.lstat()
                    retire.append(
                        (
                            source,
                            {"path": source.name, "sha256": stored["sha256"],
                             "size_bytes": stored["size_bytes"]},
                            [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns],
                            store_file,
                        )
                    )
                plans.append((proof, retire))
            _require_the_delivered_folder(folder, leftovers, fully)
            for verify in verifiers:
                verify()
            for _proof, retire in plans:
                for source, expected, signature, store_file in retire:
                    _retire_source_file(
                        source, expected, signature, identity=_StoreInode(store_file)
                    )
            for proof, retire in plans:
                _require_one_name_per_store_file(proof)
                recordings.append(
                    {
                        "camera_serial": proof["camera_id"],
                        "state": "already_imported",
                        "recording_id": proof["recording_id"],
                        "session_uuid": proof["session_uuid"],
                        "recording_dir": proof["recording_dir"],
                        "zarr_path": proof["zarr_path"],
                        "receipt_sha256": proof["receipt_sha256"],
                        "receipt_path": proof["receipt_path"],
                        "producer_git_sha": proof["producer_git_sha"],
                        "external_intake_record_sha256": proof["external_intake_record_sha256"],
                        "video_sha256": proof["video_sha256"],
                        "files": proof["files"],
                        "files_checked_by": proof["files_checked_by"],
                        "source_names_retired": [entry[0].name for entry in retire],
                        "source_names_left": [],
                        "source_names_left_because": None,
                    }
                )
            document = {
                "schema": RESULT_SCHEMA,
                "status": "already_imported",
                "finished_interrupted_retirement": True,
                "source_dir": str(folder),
                "store_root": str(store),
                INTAKE_CLASS_ATTR: INTAKE_CLASS_EXTERNAL,
                PRODUCER_PROFILE_ID_ATTR: profile.profile_id,
                "producer_profile_selection": PROFILE_SELECTION,
                "recordings": recordings,
                "names_left_in_source": sorted(path.name for path in folder.iterdir()),
                "registered": False,
                "not_done_by_this_import": list(NOT_DONE_BY_THIS_IMPORT),
                "run_dir": str(selected_run),
                "status_path": str(selected_status),
            }
            payload["execution"]["digest_memo"] = memo.report()
            payload.update(status="complete", result=document)
            status.publish()
            return ExternalImportResult(document)
        except BaseException as exc:
            payload["error"] = str(exc)
            payload["execution"]["digest_memo"] = memo.report()
            if status is not None:
                try:
                    status.publish()
                except Exception as status_exc:
                    print(f"Status not written: {status_exc}", file=sys.stderr)
            raise


def _has_readable_receipt(zarr_path: Path) -> bool:
    try:
        return zarr_path.is_dir() and bool(recording_import_receipt_paths(zarr_path))
    except RecordingImportReceiptError:
        return False


def _require_the_delivered_folder(
    folder: Path,
    leftovers: Mapping[Path, list[tuple[Path, Path]]],
    verified: Mapping[Path, Mapping[str, Any]],
) -> None:
    """Refuse unless ``folder`` is the one folder these recordings came in.

    The finishing step removes names, so it acts only on the folder an
    import recorded: every recording named there must be of one delivery,
    and that delivery's recorded folder name must be this folder's. A second
    name someone made elsewhere on purpose is never removed.
    """

    deliveries = {proof["delivery"]["delivery_id"] for proof in verified.values()}
    recorded = sorted({proof["delivery"]["source_folder_name"] for proof in verified.values()})
    if len(deliveries) == 1 and recorded == [folder.name]:
        return
    names = sorted(
        source.name for recording_dir in verified for source, _file in leftovers[recording_dir]
    )
    recording_ids = sorted(proof["recording_id"] for proof in verified.values())
    raise IntakeRefused(
        f"{folder} holds other names ({', '.join(names)}) of store files of "
        f"{', '.join(recording_ids)}, and it is not the one folder they were delivered in "
        f"(recorded folder name: {', '.join(recorded)}; deliveries: {len(deliveries)}). "
        "Nothing was removed. If this is the delivered folder under a new name, give it "
        "its recorded name back and run again. Otherwise remove these names by hand if "
        "they are not wanted: register-external refuses a recording whose store file "
        "has a second name",
        code="external_folder_is_not_the_delivered_folder",
        details={
            "names": names,
            "recording_ids": recording_ids,
            "recorded_source_folder_names": recorded,
        },
    )


def _verified_in_store(zarr_path: Path, *, hash_files: bool) -> dict[str, Any]:
    """``verify_external_import`` with a failure turned into the import's outcomes."""

    try:
        return verify_external_import(zarr_path, hash_files=hash_files)
    except ExternalImportVerificationError as exc:
        if isinstance(exc.__cause__, OSError):
            raise RuntimeError(f"the store could not be read: {exc}") from exc
        raise IntakeRefused(
            f"the store recording at {zarr_path} does not verify: {exc}",
            code="external_store_recording_fails_verification",
        ) from exc


def _import_under_claim(
    folder: Path,
    cameras: list[_CameraPlan],
    profile: ExternalProducerProfile,
    *,
    delivery_record: Mapping[str, Any],
    probe_video: VideoProbe,
    measure_chroma: ChromaMeasure,
    code: Mapping[str, Any],
    verify_claims: Callable[[], None],
) -> list[dict[str, Any]]:
    from fisheye.utils.organize_transfer_recordings import _retire_source_file

    replayed = {camera.serial for camera in cameras if _has_receipt(camera)}
    verified: dict[str, dict[str, Any]] = {}
    for camera in cameras:
        if camera.serial not in replayed:
            continue
        # Imported before. When a source name is still the store's own file,
        # an earlier attempt published the receipt and did not finish, so its
        # last check (every file by checksum) may never have passed: this run
        # makes it before it retires that name. Otherwise nothing of the
        # folder is retired and the video is not read again.
        try:
            verified[camera.serial] = verify_external_import(
                camera.zarr_path, hash_files=_source_name_is_a_store_file(folder, camera)
            )
        except ExternalImportVerificationError as exc:
            if isinstance(exc.__cause__, OSError):
                raise RuntimeError(f"the store could not be read: {exc}") from exc
            raise IntakeRefused(
                f"the store already holds {camera.identity.recording_id} and it does not "
                f"verify: {exc}",
                code="external_store_recording_fails_verification",
            ) from exc

    fresh = [camera for camera in cameras if camera.serial not in replayed]
    restore: dict[str, list[tuple[Path, int, tuple[int, int]]]] = {
        camera.serial: [] for camera in fresh
    }
    try:
        measured = (
            _measure_sources(
                folder, fresh, profile, probe_video=probe_video, measure_chroma=measure_chroma
            )
            if fresh
            else {}
        )
        for camera in fresh:
            verify_claims()
            _import_camera(
                folder, camera, profile, delivery_record=delivery_record,
                measured=measured[camera.serial], code=code, restore=restore[camera.serial],
            )
            # Read back from the store with every file hashed (the digest memo
            # answers for a file whose identity has not moved since its read).
            verified[camera.serial] = verify_external_import(camera.zarr_path, hash_files=True)
    except BaseException:
        # A camera with a published receipt is imported and stays read-only.
        # The others' source files get their modes back: the source is as it
        # was, and what was written to the store is kept for the next attempt.
        for camera in fresh:
            if not _has_receipt(camera):
                _restore_source_modes(restore[camera.serial])
        raise

    # Every camera of the folder is verified in the store. Decide every
    # retirement before the first source name goes.
    try:
        plans = {
            camera.serial: _plan_retirement(
                folder, camera, verified[camera.serial], replay=camera.serial in replayed
            )
            for camera in cameras
        }
    except OSError as exc:
        raise IntakeRefused(
            f"external source could not be read: {exc}", code="external_source_unreadable"
        ) from exc
    verify_claims()
    for camera in cameras:
        for source, expected, signature, store_file in plans[camera.serial][0]:
            _retire_source_file(
                source, expected, signature,
                identity=_StoreInode(store_file) if store_file is not None else None,
            )

    # Every source name of a store file is gone now, so each store file has
    # one name. A second one was made after the read-back that preceded the
    # receipt; the file could still be changed through it.
    for camera in cameras:
        _require_one_name_per_store_file(verified[camera.serial])

    recordings = []
    for camera in cameras:
        proof = verified[camera.serial]
        retire, left = plans[camera.serial]
        recordings.append(
            {
                "camera_serial": camera.serial,
                "state": "already_imported" if camera.serial in replayed else "imported",
                "recording_id": camera.identity.recording_id,
                "session_uuid": camera.identity.session_uuid,
                SESSION_ID_MINTING_ATTR: camera.identity.session_id_minting.as_dict(),
                "recording_dir": proof["recording_dir"],
                "zarr_path": proof["zarr_path"],
                "receipt_sha256": proof["receipt_sha256"],
                "receipt_path": proof["receipt_path"],
                "producer_git_sha": proof["producer_git_sha"],
                "external_intake_record_sha256": proof["external_intake_record_sha256"],
                "video_sha256": proof["video_sha256"],
                "files": proof["files"],
                "files_checked_by": proof["files_checked_by"],
                "source_names_retired": [entry[0].name for entry in retire],
                "source_names_left": left,
                "source_names_left_because": (
                    "another_copy_of_an_imported_recording_video_compared_by_size_only"
                    if left and camera.serial in replayed
                    else None
                ),
            }
        )
    return recordings


def import_external(
    source_dir: Path | str,
    producer_profile_id: str,
    *,
    store_root: Path | str,
    run_dir: Path | str,
    status_path: Path | str | None = None,
    probe_video: VideoProbe | None = None,
    measure_chroma: ChromaMeasure | None = None,
) -> ExternalImportResult:
    """Import one folder recorded with another Orange version into ``store_root``.

    Idempotent: importing the same recording again gives the same ids and
    changes nothing in the store. ``run_dir`` must not exist. Raises
    :class:`IntakeRefused` (65) for input that cannot be taken in,
    :class:`IntakeHeld` (75) when another live import holds one of the
    folder's recordings, anything else (1) for a failure worth retrying.
    No registry is opened and nothing is registered.

    ``probe_video`` defaults to the shared ffprobe reader and
    ``measure_chroma`` to :func:`measure_chroma_planes`; both exist to be
    replaced in tests.
    """

    try:
        profile = producer_profile(producer_profile_id)
    except UnknownProducerProfile as exc:
        raise IntakeRefused(str(exc), code="unknown_producer_profile") from exc
    store = _validated_store_root(store_root)
    folder = _source_folder(source_dir)
    if _overlap(folder, store):
        raise IntakeRefused(
            "the source folder and the store root must be separate",
            code="external_source_inside_store",
        )
    if probe_video is None:
        from fisheye.shared.import_video_metadata import probe_ffprobe_video_metadata

        probe_video = probe_ffprobe_video_metadata
    measure_chroma = measure_chroma or measure_chroma_planes

    try:
        document = _fitting_inspection(folder, profile, probe_video)
    except IntakeRefused as refusal:
        if refusal.code != "external_folder_does_not_fit_profile":
            raise
        # An attempt that stopped between two retirements leaves a folder that
        # no longer fits: finish that retirement; otherwise the refusal stands.
        finished = _finish_interrupted_retirement(
            folder, store, profile, run_dir=run_dir, status_path=status_path
        )
        if finished is None:
            raise
        return finished
    code = _clean_checkout()
    try:
        cameras = _plan_cameras(document, store=store, profile=profile)
    except ValueError as exc:
        raise IntakeRefused(f"no identity could be minted: {exc}") from exc
    _refuse_source_files_of_another_owner(folder, cameras)
    _refuse_source_files_with_another_name(folder, cameras)
    selected_run, selected_status = _validated_outputs(folder, store, run_dir, status_path)
    delivery_record = _delivery(document, folder)

    payload: dict[str, Any] = {
        "schema_id": STATUS_SCHEMA,
        "status": "failed",
        "source_dir": str(folder),
        "store_root": str(store),
        PRODUCER_PROFILE_ID_ATTR: profile.profile_id,
        INTAKE_CLASS_ATTR: INTAKE_CLASS_EXTERNAL,
        DELIVERY_ATTR: delivery_record,
        "recording_ids": [camera.identity.recording_id for camera in cameras],
        "importer": code,
        "registry": None,
        "execution": {"digest_memo": None},
    }
    from fisheye.intake.importing import _Status

    status = None
    with ExitStack() as job:
        memo = job.enter_context(digest_memo())
        verifiers = []
        for camera in cameras:
            try:
                verify, _descriptor = job.enter_context(
                    claim(camera.lock_plan, kind=EXTERNAL_IMPORT_LOCK_KIND)
                )
                verifiers.append(verify)
            except IntakeHeld as exc:
                raise IntakeHeld(
                    f"external recording {camera.identity.recording_id} is held by another "
                    "live import",
                    lock_path=exc.lock_path,
                    holder=exc.holder,
                ) from exc

        def verify_claims() -> None:
            for verify in verifiers:
                verify()

        try:
            selected_run.mkdir(parents=True, exist_ok=False)
            status = _Status(selected_status, payload)
            try:
                recordings = _import_under_claim(
                    folder, cameras, profile, delivery_record=delivery_record,
                    probe_video=probe_video, measure_chroma=measure_chroma, code=code,
                    verify_claims=verify_claims,
                )
            except TransferSnapshotError as exc:
                classified = classify_organizer_failure(exc)
                if classified is exc:
                    raise
                raise classified from exc
            imported = [item for item in recordings if item["state"] == "imported"]
            document = {
                "schema": RESULT_SCHEMA,
                "status": "imported" if imported else "already_imported",
                "source_dir": str(folder),
                "store_root": str(store),
                INTAKE_CLASS_ATTR: INTAKE_CLASS_EXTERNAL,
                PRODUCER_PROFILE_ID_ATTR: profile.profile_id,
                "producer_profile_selection": PROFILE_SELECTION,
                DELIVERY_ATTR: delivery_record,
                "recordings": recordings,
                "names_left_in_source": sorted(path.name for path in folder.iterdir()),
                "registered": False,
                "not_done_by_this_import": list(NOT_DONE_BY_THIS_IMPORT),
                "run_dir": str(selected_run),
                "status_path": str(selected_status),
            }
            payload["execution"]["digest_memo"] = memo.report()
            payload.update(status="complete", result=document)
            status.publish()
            return ExternalImportResult(document)
        except BaseException as exc:
            payload["error"] = str(exc)
            payload["execution"]["digest_memo"] = memo.report()
            if status is not None:
                try:
                    status.publish()
                except Exception as status_exc:
                    print(f"Status not written: {status_exc}", file=sys.stderr)
            raise


__all__ = [
    "CHROMA_METHOD",
    "CHROMA_NEUTRAL_TOLERANCE",
    "CHROMA_NEUTRAL_VALUE",
    "CHROMA_PIXEL_FORMATS",
    "CHROMA_SAMPLE_FRACTIONS",
    "DELIVERY_ATTR",
    "DELIVERY_SCHEMA",
    "EXTERNAL_IMPORT_LOCK_KIND",
    "ExternalImportResult",
    "ExternalImportVerificationError",
    "MATERIALIZED_BY_COPY",
    "MATERIALIZED_BY_LINK",
    "NOT_DONE_BY_THIS_IMPORT",
    "RECORD_ATTR",
    "RECORD_SCHEMA",
    "RECORDING_CONTEXT_ORIGIN_ATTR",
    "RESULT_SCHEMA",
    "ROUTE_DEFAULT_CONTEXT",
    "ROUTE_DEFAULT_ORIGIN",
    "STATUS_NAME",
    "STATUS_SCHEMA",
    "import_external",
    "measure_chroma_planes",
    "verify_external_import",
]
