"""A declared frame count for a single video that no detector has decoded.

A single-video recording says how many frames its video has in
``source_video_metadata.total_frames``, and its acquisition frame domain
(``external_video_sequential_frame_index_v1``) numbers them from 0. Something
must stand behind that number before frames are chosen by index.

For a recording with a detection run, that is the run's full decode: the
detector decoded the whole video, counted the frames and probed for the end
(``detection_acquisition_frame_mapping`` with an exact-count
``decode_domain_proof``). This module is for a recording with no detection
run: the intake that took the video in declares how it established the count,
in one digest-stamped record beside the frame domain record:

    analysis/acquisition_camera_frames/<camera_id>
        @acquisition_frame_count_proof
        @acquisition_frame_count_proof_sha256

One method is known, ``container_frame_count_equals_contiguous_frame_table_rows_v1``:
the video container's own frame count equals the row count of the recording's
frame table, whose frame ids are contiguous from 0. ``frame_table.row_count``
counts data rows; the header is not a row. The container count is read by a
named method from a closed set (``CONTAINER_FRAME_COUNT_METHODS``); today
``ffprobe_stream_nb_frames``, the video stream's ``nb_frames`` as ffprobe
reports it.

What this is not: a decoded count. It says two independent descriptions of
the video agree. It does not show that a decoder returns exactly that many
frames; only a full decode does. A consumer that needs a decoded count must
keep requiring the detection run's proof.

The record is bound to the frame domain record, to the video's locator and
fingerprint, to the video file's own SHA-256 and to the frame table by SHA-256,
so it stops verifying when any of them is replaced. The video's SHA-256 is
required: the fingerprint is not stable when the file is moved, and an intake
moves the video into the store, so the checksum is the binding that survives.
The reader re-hashes the frame table. It does not parse it. What the intake
declared about the table is instead held against the recording's published
frame clock, whose rows a validator did parse. The caller resolves the clock
(``fisheye.shared.acquisition_frame_clock.resolve_acquisition_frame_clock(root,
required=True)``) and passes two values from it:

- ``clock_row_count`` (required): the reader refuses unless it equals
  ``frame_table.row_count``. Callers pass the resolved clock's ``row_count``.
- ``clock_frame_table_sha256`` (optional): the SHA-256 of the file the clock
  was built from. When given, the reader refuses unless it equals
  ``frame_table.sha256``. A clock built by the sealed-route loaders describes
  its source file by kind, locator, size and mtime and carries no SHA-256, so
  for such a clock a caller has nothing to pass. A clock built from an external
  producer's frame table (source kind ``external_producer_frame_table_csv``)
  records the table's SHA-256 in its ``clock_semantic_evidence``; for that
  kind a caller must pass it and refuse the recording when the clock has none.
  That rule is the caller's: this module does not know clock kinds.

This module never resolves the clock and does not import the clock module, and
the proof is not bound to a clock digest: a clock republished with the same
rows leaves the proof valid.

What the clock stands for depends on what built it:

- any published clock: its publisher parsed its source table and refused
  unless ``parent_frame_index`` is exactly 0..row_count-1 and
  ``recording_frame_id`` rises by one per row; the resolver re-verifies the
  published record and array digests on every read;
- a clock built by the sealed-route loaders: the first frame id of its source
  may be 0 or 1 (camera-metadata CSV) or any value (recording frame index), so
  such a clock does not show that the table's ids start at 0;
- a clock built from an external producer's frame table
  (``load_external_acquisition_frame_clock_source``): the table's own
  ``frame_id`` column is the parent frame index. The loader refuses unless it
  is exactly 0..n-1 and n is the frame count the caller gave; the publisher
  refuses again unless it is exactly 0..n-1 (it is given no count). For such
  a clock the cross-check below makes
  ``first_frame_id`` 0 and ``frame_ids_contiguous`` validator-checked, provided
  the table checksum is passed too. It does not show that the count the caller
  gave is the container's; that is the other half this record declares.

What is checked:

- the record's digest, its keys, schema and method;
- its bindings to the frame domain record and to the video's locator,
  fingerprint and ``total_frames``;
- that the container count and the table's row count both equal
  ``total_frames``, and that the table's row count equals the published
  clock's;
- that the frame table file is inside the recording and has the declared
  SHA-256;
- with ``clock_frame_table_sha256``, that the clock was built from that same
  file.

What is not checked:

- the frame table is not parsed here. Without ``clock_frame_table_sha256``,
  equal row counts show that the clock and the declared table have the same
  number of rows, not that they are the same table;
- ``first_frame_id`` 0 stays the intake's declaration unless the clock was
  built from an external producer's frame table and its table checksum was
  passed (see above);
- the container's frame count is not read again;
- the video is not hashed; its checksum must be recorded and well formed;
- nothing is decoded.

One writer: the intake that admits the recording builds and stamps this record
(``acquisition_frame_count_proof_record``). Nothing else outside tests should.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from fisheye.shared.coordinate_record import (
    CoordinateRecordError,
    bind_persisted_coordinate_record,
)
from fisheye.shared.source_video_metadata import SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE

ACQUISITION_FRAME_COUNT_PROOF_ATTR = "acquisition_frame_count_proof"
ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID = "palette.acquisition_frame_count_proof"
ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION = 1
PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS = (
    "container_frame_count_equals_contiguous_frame_table_rows_v1"
)
SUPPORTED_DECLARED_FRAME_COUNT_PROOFS = frozenset(
    {PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS}
)
# How the container's frame count was read. A closed set: a new way of
# counting is a new entry here, decided with the intake that writes the record.
CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES = "ffprobe_stream_nb_frames"
CONTAINER_FRAME_COUNT_METHODS = frozenset({CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES})

_REQUIRED = frozenset(
    {
        "schema_id",
        "schema_version",
        "proof",
        "decoded_count",
        "source_total_frames",
        "acquisition_camera_frame",
        "source_video_locator",
        "source_video_fingerprint",
        "source_video_sha256",
        "container_frame_count",
        "frame_table",
    }
)
# ``method_details``: whatever else the intake records about how it counted
# (tool, version, command); not interpreted here.
_OPTIONAL = frozenset({"method_details"})
_FRAME_TABLE_FIELDS = frozenset(
    {"locator", "sha256", "row_count", "first_frame_id", "frame_ids_contiguous"}
)
_CONTAINER_FIELDS = frozenset({"value", "method"})
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AcquisitionFrameCountProofError(ValueError):
    """The recording's declared frame-count proof is absent or does not hold."""


def acquisition_frame_count_proof_record(
    *,
    source_total_frames: int,
    frame_record_ref: str,
    frame_record_sha256: str,
    source_video_locator: Mapping[str, Any],
    source_video_fingerprint: Mapping[str, Any],
    source_video_sha256: str,
    container_frame_count_method: str,
    frame_table_relative_path: str,
    frame_table_sha256: str,
    method_details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The record an intake stamps once it has compared the two counts itself.

    Stamp it with ``stamp_and_bind_persisted_coordinate_record(node, record,
    attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)`` on the node that holds the
    frame domain record.
    """

    total = int(source_total_frames)
    record: dict[str, Any] = {
        "schema_id": ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID,
        "schema_version": ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION,
        "proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "decoded_count": False,
        "source_total_frames": total,
        "acquisition_camera_frame": {
            "record_ref": str(frame_record_ref),
            "record_sha256": str(frame_record_sha256),
        },
        "source_video_locator": dict(source_video_locator),
        "source_video_fingerprint": dict(source_video_fingerprint),
        "source_video_sha256": str(source_video_sha256),
        "container_frame_count": {
            "value": total,
            "method": str(container_frame_count_method),
        },
        "frame_table": {
            "locator": {
                "kind": SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE,
                "relative_path": str(frame_table_relative_path),
            },
            "sha256": str(frame_table_sha256),
            "row_count": total,
            "first_frame_id": 0,
            "frame_ids_contiguous": True,
        },
    }
    if method_details is not None:
        record["method_details"] = dict(method_details)
    return record


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _whole(value: Any) -> bool:
    return type(value) is int


def require_declared_frame_count_proof(
    node: Any,
    *,
    recording_dir: Path,
    frame_record_ref: str,
    frame_record_sha256: str,
    video: Mapping[str, Any],
    total_frames: int,
    clock_row_count: int,
    clock_frame_table_sha256: str | None = None,
) -> dict[str, str]:
    """Verify the declared proof on ``node``; return its method and digest.

    ``node`` is the group that holds the frame domain record. ``video`` is the
    recording's ``source_video_metadata``. ``clock_row_count`` is the row count
    of the recording's published frame clock, and ``clock_frame_table_sha256``
    the SHA-256 of the file that clock was built from when the clock records
    one; the caller reads both from the resolved clock (see the module
    docstring). Refuses with the first thing that does not hold.
    """

    # The clock values are the caller's to supply. A missing or mistyped one is
    # a caller error, never a way to skip the cross-check.
    if not _whole(clock_row_count):
        raise TypeError(
            "clock_row_count must be the published frame clock's row count as an "
            f"int, not {clock_row_count!r}."
        )
    if clock_frame_table_sha256 is not None and not isinstance(clock_frame_table_sha256, str):
        raise TypeError(
            "clock_frame_table_sha256 must be a SHA-256 hex string or None, not "
            f"{clock_frame_table_sha256!r}."
        )
    where = ACQUISITION_FRAME_COUNT_PROOF_ATTR
    if where not in dict(node.attrs):
        raise AcquisitionFrameCountProofError(
            f"the recording declares no frame-count proof ({where})."
        )
    try:
        bound = bind_persisted_coordinate_record(node, attr_name=where)
    except (CoordinateRecordError, KeyError, TypeError, ValueError) as exc:
        raise AcquisitionFrameCountProofError(f"{where} does not verify: {exc}") from exc
    record = bound.record
    keys = set(record)
    if not _REQUIRED <= keys or keys - _REQUIRED - _OPTIONAL:
        raise AcquisitionFrameCountProofError(
            f"{where} must hold exactly {sorted(_REQUIRED)} and optionally "
            f"{sorted(_OPTIONAL)}; missing {sorted(_REQUIRED - keys)}, "
            f"unknown {sorted(keys - _REQUIRED - _OPTIONAL)}."
        )
    if (
        record["schema_id"] != ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID
        or record["schema_version"] != ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION
    ):
        raise AcquisitionFrameCountProofError(
            f"{where} is not {ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID} version "
            f"{ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION}."
        )
    proof = record["proof"]
    if proof not in SUPPORTED_DECLARED_FRAME_COUNT_PROOFS:
        raise AcquisitionFrameCountProofError(
            f"{where}.proof is {proof!r}, not a known method "
            f"({', '.join(sorted(SUPPORTED_DECLARED_FRAME_COUNT_PROOFS))})."
        )
    if record["decoded_count"] is not False:
        raise AcquisitionFrameCountProofError(
            f"{where}.decoded_count must be false: this method compares the "
            "container's count with the frame table and decodes nothing."
        )
    expected = {
        "source_total_frames": int(total_frames),
        "acquisition_camera_frame": {
            "record_ref": frame_record_ref,
            "record_sha256": frame_record_sha256,
        },
        "source_video_locator": video.get("locator"),
        "source_video_fingerprint": video.get("file_fingerprint"),
    }
    for name, value in expected.items():
        if record[name] != value:
            raise AcquisitionFrameCountProofError(
                f"{where}.{name} is {record[name]!r}, expected {value!r}."
            )
    container = record["container_frame_count"]
    if (
        not isinstance(container, Mapping)
        or set(container) != _CONTAINER_FIELDS
        or not _whole(container["value"])
        or not isinstance(container["method"], str)
    ):
        raise AcquisitionFrameCountProofError(
            f"{where}.container_frame_count must hold a whole-number value and "
            "the method that read it."
        )
    if container["method"] not in CONTAINER_FRAME_COUNT_METHODS:
        raise AcquisitionFrameCountProofError(
            f"{where}.container_frame_count.method {container['method']!r} is not a "
            f"known method ({sorted(CONTAINER_FRAME_COUNT_METHODS)})."
        )
    if container["value"] != int(total_frames):
        raise AcquisitionFrameCountProofError(
            f"{where}: the container's frame count is {container['value']}, but "
            f"source_video_metadata.total_frames is {int(total_frames)}."
        )
    table = record["frame_table"]
    if not isinstance(table, Mapping) or set(table) != _FRAME_TABLE_FIELDS:
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table must hold exactly {sorted(_FRAME_TABLE_FIELDS)}."
        )
    if table["row_count"] != int(total_frames) or not _whole(table["row_count"]):
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table has {table['row_count']!r} rows, but "
            f"source_video_metadata.total_frames is {int(total_frames)}."
        )
    if table["first_frame_id"] != 0 or table["frame_ids_contiguous"] is not True:
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table's frame ids are not declared contiguous from 0."
        )
    locator = table["locator"]
    relative = locator.get("relative_path") if isinstance(locator, Mapping) else None
    if (
        not isinstance(locator, Mapping)
        or locator.get("kind") != SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE
        or not isinstance(relative, str)
        or not relative
        or PurePosixPath(relative).is_absolute()
        or ".." in PurePosixPath(relative).parts
    ):
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table.locator must be a recording-relative path."
        )
    recording = Path(recording_dir).resolve()
    table_path = (recording / relative).resolve()
    if not table_path.is_relative_to(recording) or not table_path.is_file():
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table is not a file inside the recording: {relative}"
        )
    declared = table["sha256"]
    if not isinstance(declared, str) or not _SHA256.fullmatch(declared):
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table.sha256 is not 64 lowercase hex characters."
        )
    actual = _sha256_file(table_path)
    if actual != declared:
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table {relative} has sha256 {actual}, "
            f"not the declared {declared}."
        )
    # The intake's declaration about the table, held against the clock a
    # validator built from parsed rows.
    if table["row_count"] != clock_row_count:
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table is declared to have {table['row_count']} rows, "
            f"but the recording's published frame clock has {clock_row_count}."
        )
    if clock_frame_table_sha256 is not None and clock_frame_table_sha256 != declared:
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table is declared with sha256 {declared}, but the "
            "recording's published frame clock was built from a file with sha256 "
            f"{clock_frame_table_sha256}."
        )
    video_sha256 = record["source_video_sha256"]
    if not isinstance(video_sha256, str) or not _SHA256.fullmatch(video_sha256):
        raise AcquisitionFrameCountProofError(
            f"{where}.source_video_sha256 is not 64 lowercase hex characters."
        )
    details = record.get("method_details")
    if details is not None and not isinstance(details, Mapping):
        raise AcquisitionFrameCountProofError(f"{where}.method_details must be an object.")
    return {"proof": str(proof), "record_sha256": bound.record_sha256}


__all__ = [
    "ACQUISITION_FRAME_COUNT_PROOF_ATTR",
    "ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID",
    "ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION",
    "AcquisitionFrameCountProofError",
    "CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES",
    "CONTAINER_FRAME_COUNT_METHODS",
    "PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS",
    "SUPPORTED_DECLARED_FRAME_COUNT_PROOFS",
    "acquisition_frame_count_proof_record",
    "require_declared_frame_count_proof",
]
