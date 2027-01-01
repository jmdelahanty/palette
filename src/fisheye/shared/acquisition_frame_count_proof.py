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

What this is not: a decoded count. It says two descriptions of the video
agree. It does not show that a decoder returns exactly that many frames; only
a full decode does. A consumer that needs a decoded count must keep requiring
the detection run's proof.

One fact has one form. Every count (``source_total_frames``,
``container_frame_count.value``, ``frame_table.row_count``) is a plain integer
of at least 1, never a float or a boolean, and the three are equal.
``schema_version`` is the integer 1, ``first_frame_id`` the integer 0,
``frame_ids_contiguous`` exactly true and ``decoded_count`` exactly false. The
frame table's locator holds exactly ``kind`` and ``relative_path``, and the
path is spelled one way: segments joined by ``/``, none empty, ``.`` or
``..``, no backslash. The builder and the reader hold a record to these rules
through the same function, so what one writes the other accepts and nothing
else.

What the record is bound to, and how far:

- The frame domain record, by reference and digest, and the video's locator
  and fingerprint as ``source_video_metadata`` holds them. The reader compares
  all three with what the caller read from the recording, so the record stops
  verifying when any of them is replaced. The locator and the fingerprint
  must be non-empty objects, in the record and in the caller's metadata: a
  record made for metadata that had neither is refused.
- The frame table, by SHA-256. The reader hashes the file again on every
  read, so the record stops verifying when the table is replaced.
- The video file's own SHA-256 is carried, not checked. This reader never
  reads the video: it requires the checksum to be recorded and well formed
  and returns it. A video replaced or deleted under an unchanged locator and
  fingerprint is not noticed here, and a recorded checksum that is not the
  file's is accepted. Hashing the video is one full sequential read of a file
  that can be hundreds of GB. That is the job of whoever is about to rely on
  the video's bytes; a consumer that has not hashed the video (a sealing
  command included, unless it says it does) has not verified it. The checksum
  is required in the record because the fingerprint is not stable when the
  file is moved, and an intake moves the video into the store, so the
  checksum is the identity that survives the move.

The reader does not parse the frame table. What the intake declared about the
table is instead held against the recording's published frame clock, whose
rows a validator did parse. The caller resolves the clock
(``fisheye.shared.acquisition_frame_clock.resolve_acquisition_frame_clock(root,
required=True)``) and passes three values from it:

- ``clock_row_count`` (required): the resolved clock's ``row_count``. The
  reader refuses unless it equals ``frame_table.row_count``.
- ``clock_source_kind`` (required): the published clock record's
  ``source.kind``, read from the resolved record and never typed by hand. It
  must be one of the kinds the clock module writes (``CLOCK_SOURCE_KINDS``);
  any other string, a near-miss spelling included, is refused, so a kind this
  module does not know cannot quietly get the weaker check. It decides
  whether the next value may be left out.
- ``clock_frame_table_sha256``: the SHA-256 of the file the clock was built
  from. When given, the reader refuses unless it equals
  ``frame_table.sha256``. A clock built by the sealed-route loaders describes
  its source file by kind, locator, size and mtime and carries no SHA-256, so
  for such a clock there is nothing to pass and only the row count is held. A
  clock built from an external producer's frame table (source kind
  ``external_producer_frame_table_csv``, since #696) records the table's
  SHA-256 in its ``clock_semantic_evidence.frame_table.sha256``; for that
  kind the reader refuses when the value is not passed.

The reader returns which of the two cross-checks it applied
(``clock_cross_check``: ``row_count_only`` or
``row_count_and_frame_table_sha256``), so a consumer can record it.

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
- a clock built by ``load_external_acquisition_frame_clock_source`` (#696)
  from an external producer's frame table: the table's own ``frame_id``
  column is the parent frame index. That loader refuses unless it is exactly
  0..n-1 and n is the frame count the caller gave; the publisher refuses
  again unless it is exactly 0..n-1 (it is given no count). For such a clock
  the cross-check makes ``first_frame_id`` 0 and ``frame_ids_contiguous``
  validator-checked, because the table checksum is held too. It does not show
  that the count the caller gave is the container's; that is the other half
  this record declares.

What is checked:

- the record's digest, its keys, schema, method and the form of every value;
- that the container count and the table's row count both equal
  ``source_total_frames``;
- its bindings to the frame domain record and to the video's locator,
  fingerprint and ``total_frames`` as the caller read them;
- that the frame table file is inside the recording, is not the video, and
  has the declared SHA-256;
- that the table's row count equals the published clock's, and, for a clock
  built from an external producer's frame table or whenever the caller passes
  the clock's table checksum, that the clock was built from that same file.

What is not checked, and the limits of what the record shows:

- the video is not read. See above: the checksum is carried, not verified;
- the container's frame count is not read again;
- nothing is decoded;
- the frame table is not parsed here. Against a sealed-route clock the record
  is held to the row count only: equal row counts show that the clock and the
  declared table have the same number of rows, not that they are the same
  table, and ``first_frame_id`` 0 stays the intake's declaration. A table
  that really holds 13 rows with ids 7..19 but is declared as 40 rows from 0
  is accepted with a clock of 40 rows and no checksum;
- on the existing import path ``source_video_metadata.total_frames`` is
  itself ffprobe's ``nb_frames``, so "the container count equals
  ``total_frames``" can compare one reading with itself. The independent
  evidence is the frame table and the clock;
- ``nb_frames`` is what the container's header says. It can be wrong for a
  truncated MP4 whose header precedes the data, it ignores edit lists, and
  Matroska and fragmented MP4 do not have it.

``method_details`` is optional and carries no claim: it is whatever else the
intake records about how it counted (tool, version, command) and nothing
reads it. None of its own keys may be a field name of this record, at any
depth of the record (``decoded_count``, ``row_count``, ``value``, ``sha256``
and the rest), so it cannot look like a second statement of what the record
declares. Values nested inside it are not inspected.

One writer: the intake that admits the recording builds and stamps this record
(``acquisition_frame_count_proof_record``). Nothing else outside tests should.
"""

from __future__ import annotations

import copy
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

# The ``source.kind`` values a published frame clock can carry, as
# ``fisheye.shared.acquisition_frame_clock`` writes them: the two sealed-route
# loaders, and (#696, ``EXTERNAL_FRAME_TABLE_SOURCE_KIND``) a clock built from
# an external producer's frame table. They are spelled here rather than
# imported because this module must not import the clock module; a test holds
# this set equal to the kinds the clock module's source writes, so a new clock
# kind fails that test until it is placed here on purpose.
CLOCK_SOURCE_KIND_ORANGE_CAMERA_METADATA_CSV = "orange_camera_metadata_csv"
CLOCK_SOURCE_KIND_RECORDING_FRAME_INDEX_PARQUET = "recording_frame_index_parquet"
CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE = "external_producer_frame_table_csv"
CLOCK_SOURCE_KINDS = frozenset(
    {
        CLOCK_SOURCE_KIND_ORANGE_CAMERA_METADATA_CSV,
        CLOCK_SOURCE_KIND_RECORDING_FRAME_INDEX_PARQUET,
        CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE,
    }
)
# Which cross-check against the published clock the reader applied.
CLOCK_CROSS_CHECK_ROW_COUNT_ONLY = "row_count_only"
CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256 = "row_count_and_frame_table_sha256"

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
_FRAME_RECORD_FIELDS = frozenset({"record_ref", "record_sha256"})
_FRAME_TABLE_FIELDS = frozenset(
    {"locator", "sha256", "row_count", "first_frame_id", "frame_ids_contiguous"}
)
_LOCATOR_FIELDS = frozenset({"kind", "relative_path"})
_CONTAINER_FIELDS = frozenset({"value", "method"})
# Every field name of the record, at any depth. ``method_details`` may use
# none of them as a key.
_RECORD_FIELD_NAMES = (
    _REQUIRED
    | _OPTIONAL
    | _FRAME_RECORD_FIELDS
    | _FRAME_TABLE_FIELDS
    | _LOCATOR_FIELDS
    | _CONTAINER_FIELDS
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AcquisitionFrameCountProofError(ValueError):
    """The recording's declared frame-count proof is absent or does not hold."""


def _whole(value: Any) -> bool:
    """A plain integer: not a boolean, not a float that happens to be whole."""

    return type(value) is int


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _non_empty_object(value: Any) -> bool:
    return isinstance(value, Mapping) and len(value) > 0


def _require_count(value: Any, *, name: str) -> None:
    if not _whole(value) or value < 1:
        raise AcquisitionFrameCountProofError(
            f"{name} must be a whole number of at least 1, not {value!r}."
        )


def _require_record_content(record: Any) -> None:
    """Hold a record to the grammar: everything that can be judged from the record alone.

    The builder runs this on what it built and the reader on what it read, so
    the two cannot drift. What needs the recording (the caller's bindings, the
    frame table file, the clock) is the reader's.
    """

    where = ACQUISITION_FRAME_COUNT_PROOF_ATTR
    if not isinstance(record, Mapping):
        raise AcquisitionFrameCountProofError(f"{where} must be an object.")
    keys = set(record)
    if not _REQUIRED <= keys or keys - _REQUIRED - _OPTIONAL:
        raise AcquisitionFrameCountProofError(
            f"{where} must hold exactly {sorted(_REQUIRED)} and optionally "
            f"{sorted(_OPTIONAL)}; missing {sorted(_REQUIRED - keys)}, "
            f"unknown {sorted(keys - _REQUIRED - _OPTIONAL)}."
        )
    if (
        record["schema_id"] != ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID
        or not _whole(record["schema_version"])
        or record["schema_version"] != ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION
    ):
        raise AcquisitionFrameCountProofError(
            f"{where} is not {ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID} version "
            f"{ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION}."
        )
    proof = record["proof"]
    if not isinstance(proof, str) or proof not in SUPPORTED_DECLARED_FRAME_COUNT_PROOFS:
        raise AcquisitionFrameCountProofError(
            f"{where}.proof is {proof!r}, not a known method "
            f"({', '.join(sorted(SUPPORTED_DECLARED_FRAME_COUNT_PROOFS))})."
        )
    if record["decoded_count"] is not False:
        raise AcquisitionFrameCountProofError(
            f"{where}.decoded_count must be false: this method compares the "
            "container's count with the frame table and decodes nothing."
        )
    total = record["source_total_frames"]
    _require_count(total, name=f"{where}.source_total_frames")
    frame = record["acquisition_camera_frame"]
    if (
        not isinstance(frame, Mapping)
        or set(frame) != _FRAME_RECORD_FIELDS
        or not isinstance(frame["record_ref"], str)
        or not frame["record_ref"]
        or not _is_sha256(frame["record_sha256"])
    ):
        raise AcquisitionFrameCountProofError(
            f"{where}.acquisition_camera_frame must hold exactly the frame domain "
            "record's record_ref and its record_sha256 (64 lowercase hex characters)."
        )
    for name in ("source_video_locator", "source_video_fingerprint"):
        if not _non_empty_object(record[name]):
            raise AcquisitionFrameCountProofError(
                f"{where}.{name} must be a non-empty object, not {record[name]!r}."
            )
    if not _is_sha256(record["source_video_sha256"]):
        raise AcquisitionFrameCountProofError(
            f"{where}.source_video_sha256 is not 64 lowercase hex characters."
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
    _require_count(container["value"], name=f"{where}.container_frame_count.value")
    if container["value"] != total:
        raise AcquisitionFrameCountProofError(
            f"{where}: the container's frame count is {container['value']}, but "
            f"source_total_frames is {total}."
        )
    table = record["frame_table"]
    if not isinstance(table, Mapping) or set(table) != _FRAME_TABLE_FIELDS:
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table must hold exactly {sorted(_FRAME_TABLE_FIELDS)}."
        )
    _require_count(table["row_count"], name=f"{where}.frame_table.row_count")
    if table["row_count"] != total:
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table has {table['row_count']} rows, but "
            f"source_total_frames is {total}."
        )
    if (
        not _whole(table["first_frame_id"])
        or table["first_frame_id"] != 0
        or table["frame_ids_contiguous"] is not True
    ):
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
    if set(locator) != _LOCATOR_FIELDS:
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table.locator must hold exactly {sorted(_LOCATOR_FIELDS)}; "
            f"unknown {sorted(set(locator) - _LOCATOR_FIELDS)}."
        )
    if (
        "\\" in relative
        or "\x00" in relative
        or any(part in ("", ".") for part in relative.split("/"))
    ):
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table.locator.relative_path {relative!r} is not in its "
            "one form: segments joined by '/', none empty or '.', no backslash."
        )
    video_relative = record["source_video_locator"].get("relative_path")
    if isinstance(video_relative, str) and PurePosixPath(video_relative) == PurePosixPath(relative):
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table.locator names the video itself ({relative}); "
            "the frame table is another file."
        )
    if not _is_sha256(table["sha256"]):
        raise AcquisitionFrameCountProofError(
            f"{where}.frame_table.sha256 is not 64 lowercase hex characters."
        )
    if "method_details" in record:
        details = record["method_details"]
        if not isinstance(details, Mapping):
            raise AcquisitionFrameCountProofError(f"{where}.method_details must be an object.")
        claims = sorted(str(key) for key in details if key in _RECORD_FIELD_NAMES)
        if claims:
            raise AcquisitionFrameCountProofError(
                f"{where}.method_details uses record field names as keys ({claims}); "
                "it carries no claim and may not look like one."
            )


def acquisition_frame_count_proof_record(
    *,
    source_total_frames: int,
    container_frame_count: int,
    frame_table_row_count: int,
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
    """The record an intake stamps once it has compared the counts itself.

    The three counts are given separately, as the intake established them:
    ``source_total_frames`` (the recording's ``source_video_metadata.total_frames``),
    ``container_frame_count`` (what the named method read from the container)
    and ``frame_table_row_count`` (the frame table's data rows). Nothing is
    converted: a value of the wrong type is refused, not rounded. The built
    record is held to the same content rules the reader applies, and
    ``AcquisitionFrameCountProofError`` names the first that does not hold;
    unequal counts are refused.

    Stamp it with ``stamp_and_bind_persisted_coordinate_record(node, record,
    attr_name=ACQUISITION_FRAME_COUNT_PROOF_ATTR)`` on the node that holds the
    frame domain record.
    """

    def copied(value: Any) -> Any:
        return copy.deepcopy(dict(value)) if isinstance(value, Mapping) else value

    record: dict[str, Any] = {
        "schema_id": ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID,
        "schema_version": ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION,
        "proof": PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS,
        "decoded_count": False,
        "source_total_frames": source_total_frames,
        "acquisition_camera_frame": {
            "record_ref": frame_record_ref,
            "record_sha256": frame_record_sha256,
        },
        "source_video_locator": copied(source_video_locator),
        "source_video_fingerprint": copied(source_video_fingerprint),
        "source_video_sha256": source_video_sha256,
        "container_frame_count": {
            "value": container_frame_count,
            "method": container_frame_count_method,
        },
        "frame_table": {
            "locator": {
                "kind": SOURCE_VIDEO_LOCATOR_RECORDING_RELATIVE,
                "relative_path": frame_table_relative_path,
            },
            "sha256": frame_table_sha256,
            "row_count": frame_table_row_count,
            "first_frame_id": 0,
            "frame_ids_contiguous": True,
        },
    }
    if method_details is not None:
        record["method_details"] = copied(method_details)
    _require_record_content(record)
    return record


# A private copy on purpose. The public ``sha256_file`` helpers under
# ``fisheye.shared`` live in a refined-subject-mask package module
# (``refined_subject_mask_encoded_chunks``) and a storage-benchmark module
# (``zarr.benchmark_runtime``); both import zarr, which this module does not
# otherwise load, and neither is a home a frame-count grammar should depend on.
# There is no neutral shared file-hashing helper on main to use instead.
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_declared_frame_count_proof(
    node: Any,
    *,
    recording_dir: Path,
    frame_record_ref: str,
    frame_record_sha256: str,
    video: Mapping[str, Any],
    total_frames: int,
    clock_row_count: int,
    clock_source_kind: str,
    clock_frame_table_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify the declared proof on ``node``; return what a consumer records.

    ``node`` is the group that holds the frame domain record. ``video`` is the
    recording's ``source_video_metadata`` and ``total_frames`` its frame count.
    ``clock_row_count``, ``clock_source_kind`` and ``clock_frame_table_sha256``
    come from the recording's resolved frame clock: its ``row_count``, its
    record's ``source.kind`` and, when the clock records one, the SHA-256 of
    the file it was built from (see the module docstring). Refuses with the
    first thing that does not hold.

    Returns ``proof`` (the method), ``record_sha256`` (the record's digest),
    ``source_total_frames`` (the frame count), ``source_video_sha256`` (the
    video's checksum as recorded; this reader did not read the video) and
    ``clock_cross_check`` (``row_count_only`` or
    ``row_count_and_frame_table_sha256``).
    """

    # The clock values are the caller's to supply. A missing or mistyped one is
    # a caller error, never a way to skip the cross-check.
    if not _whole(clock_row_count):
        raise TypeError(
            "clock_row_count must be the published frame clock's row count as an "
            f"int, not {clock_row_count!r}."
        )
    if not isinstance(clock_source_kind, str) or not clock_source_kind:
        raise TypeError(
            "clock_source_kind must be the published frame clock record's "
            f"source.kind as a non-empty str, not {clock_source_kind!r}."
        )
    if clock_source_kind not in CLOCK_SOURCE_KINDS:
        raise AcquisitionFrameCountProofError(
            f"acquisition_frame_count_proof: the recording's published frame clock has "
            f"source kind {clock_source_kind!r}, which is not one this check knows "
            f"({sorted(CLOCK_SOURCE_KINDS)}); what it may be held against is not decided."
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
    _require_record_content(record)
    # What the caller read from the recording. A count that is not a plain
    # integer, or metadata without a locator or a fingerprint, is a recording
    # this proof cannot be held against.
    _require_count(total_frames, name="the recording's total_frames")
    video_locator = video.get("locator") if isinstance(video, Mapping) else None
    video_fingerprint = video.get("file_fingerprint") if isinstance(video, Mapping) else None
    for name, value in (("locator", video_locator), ("file_fingerprint", video_fingerprint)):
        if not _non_empty_object(value):
            raise AcquisitionFrameCountProofError(
                f"the recording's source_video_metadata.{name} must be a non-empty "
                f"object for {where} to be held against it, not {value!r}."
            )
    expected = {
        "source_total_frames": total_frames,
        "acquisition_camera_frame": {
            "record_ref": frame_record_ref,
            "record_sha256": frame_record_sha256,
        },
        "source_video_locator": video_locator,
        "source_video_fingerprint": video_fingerprint,
    }
    for name, value in expected.items():
        if record[name] != value:
            raise AcquisitionFrameCountProofError(
                f"{where}.{name} is {record[name]!r}, expected {value!r}."
            )
    table = record["frame_table"]
    relative = table["locator"]["relative_path"]
    recording = Path(recording_dir).resolve()
    table_path = (recording / relative).resolve()
    if not table_path.is_relative_to(recording) or not table_path.is_file():
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table is not a file inside the recording: {relative}"
        )
    # The record's own content check compares the two paths as text; a link
    # from the table's path to the video is the same file under another name.
    video_relative = video_locator.get("relative_path")
    if isinstance(video_relative, str) and video_relative:
        video_path = (recording / video_relative).resolve()
        if video_path == table_path:
            raise AcquisitionFrameCountProofError(
                f"{where}: the frame table {relative} resolves to the video itself "
                f"({video_relative}); the frame table is another file."
            )
    declared = table["sha256"]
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
    if clock_frame_table_sha256 is None:
        if clock_source_kind == CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE:
            raise AcquisitionFrameCountProofError(
                f"{where}: the recording's published frame clock has source kind "
                f"{clock_source_kind!r}, which records its frame table's SHA-256; "
                "clock_frame_table_sha256 must be passed for it and was not."
            )
        cross_check = CLOCK_CROSS_CHECK_ROW_COUNT_ONLY
    elif clock_frame_table_sha256 != declared:
        raise AcquisitionFrameCountProofError(
            f"{where}: the frame table is declared with sha256 {declared}, but the "
            "recording's published frame clock was built from a file with sha256 "
            f"{clock_frame_table_sha256}."
        )
    else:
        cross_check = CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256
    return {
        "proof": record["proof"],
        "record_sha256": bound.record_sha256,
        "source_total_frames": record["source_total_frames"],
        "source_video_sha256": record["source_video_sha256"],
        "clock_cross_check": cross_check,
    }


__all__ = [
    "ACQUISITION_FRAME_COUNT_PROOF_ATTR",
    "ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_ID",
    "ACQUISITION_FRAME_COUNT_PROOF_SCHEMA_VERSION",
    "AcquisitionFrameCountProofError",
    "CLOCK_CROSS_CHECK_ROW_COUNT_AND_FRAME_TABLE_SHA256",
    "CLOCK_CROSS_CHECK_ROW_COUNT_ONLY",
    "CLOCK_SOURCE_KINDS",
    "CLOCK_SOURCE_KIND_EXTERNAL_PRODUCER_FRAME_TABLE",
    "CLOCK_SOURCE_KIND_ORANGE_CAMERA_METADATA_CSV",
    "CLOCK_SOURCE_KIND_RECORDING_FRAME_INDEX_PARQUET",
    "CONTAINER_FRAME_COUNT_FFPROBE_STREAM_NB_FRAMES",
    "CONTAINER_FRAME_COUNT_METHODS",
    "PROOF_CONTAINER_COUNT_EQUALS_FRAME_TABLE_ROWS",
    "SUPPORTED_DECLARED_FRAME_COUNT_PROOFS",
    "acquisition_frame_count_proof_record",
    "require_declared_frame_count_proof",
]
