"""Opt-in authority projection for regular source-recording identity.

This boundary owns its evidence collection: it reads the capture manifest and
direct root metadata from the exact target path before it mutates SQLite.  The
ordinary writer can create/fill projections or replay an exact decision; it
cannot correct an established identity.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import stat
from typing import Any, Iterator, Mapping
import unicodedata
from uuid import uuid4

from fisheye.shared.batch_logging import utc_now
from fisheye.shared.acquisition_publication_status import (
    ACQUISITION_AUTHORITY_PUBLISHED,
    CLIPPED_EXTERNAL_ACQUISITION_AUTHORITY_MODE,
    EXTERNAL_ACQUISITION_AUTHORITY_MODE,
    load_acquisition_authority_publication_status,
)
from fisheye.shared.clipped_video_collection import (
    SOURCE_VIDEO_COLLECTION_LAYOUT,
    SOURCE_VIDEO_COLLECTION_LOCATOR_KIND,
)
from fisheye.shared.external_intake_record import (
    EXTERNAL_DELIVERY_ATTR,
    EXTERNAL_INTAKE_RECORD_ATTR,
    EXTERNAL_INTAKE_RECORD_SCHEMA,
)
from fisheye.shared.intake_class import (
    INTAKE_CLASS_ATTR,
    INTAKE_CLASS_EXTERNAL,
    PRODUCER_PROFILE_ID_ATTR,
)
from fisheye.shared.pixel_frame_authority import (
    BoundAcquisitionCameraFrame,
    BoundAcquisitionImportOwnership,
    load_persisted_acquisition_camera_authority,
)
from fisheye.shared.recording_import_receipt import (
    EXTERNAL_RECORDING_IMPORT_PRODUCER_ID,
    RecordingImportReceipt,
    recording_import_receipt_paths,
)
from fisheye.shared.source_recording_identity import (
    SOURCE_RECORDING_IDENTITY_PROFILE,
    SourceRecordingIdentityClaim,
    SourceRecordingIdentityError,
    load_source_recording_identity_claim,
    load_source_recording_identity_profile,
    load_strict_json_object,
    SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID,
)
from fisheye.shared.type_conversions import normalize_attr
from fisheye.shared.zarr.manifest_digest import (
    canonical_json_bytes,
    canonical_json_sha256,
)

from . import identity as registry_identity
from .recording_intake_class import (
    EXTERNAL_RECORDING_CONTEXT_FIELDS,
    EXTERNAL_UNRECORDED_ACQUISITION_FIELDS,
    FRAME_TABLE_SHA256_JSON_PATH,
    INTAKE_CLASS_COLUMN,
)
from .temp_store_guard import assert_temp_store_registration_allowed
from .zarr_open import open_zarr_group_non_consolidated


IDENTITY_REVISION_SCHEMA_ID = "palette.registry.recording_identity_revision.v1"
REQUIRED_SCHEMA_OBJECT_NAMES = frozenset(
    {
        "recording_identity_evidence",
        "recording_identity_revisions",
        "recording_identity_current",
        "dataset_recording_identity_current",
        "recording_import_receipt_bindings",
        "idx_recordings_exact_identity",
        "idx_datasets_exact_identity",
        "idx_recording_identity_revisions_evidence",
        "recording_identity_evidence_reject_duplicate_insert",
        "recording_identity_evidence_reject_update",
        "recording_identity_evidence_reject_delete",
        "recording_identity_revisions_reject_conflicting_insert",
        "recording_identity_revisions_reject_update",
        "recording_identity_revisions_reject_delete",
        "recording_import_receipt_bindings_reject_duplicate_insert",
        "recording_import_receipt_bindings_reject_update",
        "recording_import_receipt_bindings_reject_delete",
        "recording_identity_current_reject_duplicate_insert",
        "recording_identity_current_reject_update",
        "recording_identity_current_reject_delete",
        "dataset_recording_identity_current_reject_duplicate_insert",
        "dataset_recording_identity_current_reject_update",
        "dataset_recording_identity_current_reject_delete",
        "datasets_reject_bound_identity_locator_update",
        "recordings_reject_bound_identity_context_update",
    }
)
REQUIRED_SCHEMA_FINGERPRINT = (
    "c0cbe7e0506ff399de55e8b22d019428691ae3cae3cb06d065f3b28ce955d1ae"
)


class RecordingIdentityAuthorityError(RuntimeError):
    """The authority boundary could not safely apply a projection."""


class RecordingIdentityProjectionConflict(RecordingIdentityAuthorityError):
    """Existing non-null state conflicts with the resolved identity."""


class RecordingImportBindingNotFound(RecordingIdentityAuthorityError):
    """No receipt-bound current import exists at the requested locator."""


@dataclass(frozen=True, slots=True)
class RecordingIdentityProjectionResult:
    dataset_id: str
    identity_scope_id: str
    identity_snapshot_id: str
    identity_revision: int
    evidence_digest: str
    receipt_sha256: str
    disposition: str


@dataclass(frozen=True, slots=True)
class VerifiedRecordingIdentity:
    """A dataset identity whose live sources and registry binding agree."""

    dataset_id: str
    recording_id: str
    session_uuid: str
    zarr_path: Path
    identity_scope_id: str
    identity_snapshot_id: str
    identity_revision: int
    evidence_digest: str


@dataclass(frozen=True, slots=True)
class VerifiedRecordingImport:
    """A current importer receipt bound to live acquisition authority."""

    identity: VerifiedRecordingIdentity
    receipt: "RecordingImportReceipt"
    receipt_path: Path
    acquisition_ownership: BoundAcquisitionImportOwnership
    acquisition_frame: BoundAcquisitionCameraFrame
    acquisition_authority_path: str


@dataclass(frozen=True, slots=True)
class _CurrentSourceDatasetMetadata:
    """Non-identity dataset fields projected after authority admission."""

    dataset_id: str
    session_uuid: str
    recording_id: str
    zarr_use: str
    zarr_purpose: str
    source_layout: str | None
    source_frame_index_path: str | None
    source_recording_frame_index_path: str | None
    source_frame_index_schema: str | None


def _exact_text(value: Any, *, field: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise RecordingIdentityAuthorityError(
            f"{field} must be a non-empty string without surrounding whitespace"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise RecordingIdentityAuthorityError(
            f"{field} must contain valid Unicode text"
        ) from exc
    if any(
        unicodedata.category(character).startswith("C") for character in value
    ):
        raise RecordingIdentityAuthorityError(
            f"{field} must not contain control characters"
        )
    return value


def _exact_timestamp(value: str | None) -> str:
    raw = utc_now() if value is None else _exact_text(value, field="decided_at_utc")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RecordingIdentityAuthorityError(
            "decided_at_utc must be an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None:
        raise RecordingIdentityAuthorityError(
            "decided_at_utc must include a UTC offset"
        )
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise RecordingIdentityAuthorityError(
            "decided_at_utc must use UTC"
        )
    return parsed.astimezone(timezone.utc).isoformat()


def canonical_dataset_path_hash(path: Path) -> str:
    """Return the registry's canonical resolved-locator hash."""

    return sha256(str(Path(path).expanduser().resolve()).encode("utf-8")).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON number {token}")


def _resolve_regular_source_target(zarr_path: Path) -> Path:
    requested = Path(zarr_path).expanduser()
    try:
        resolved = requested.resolve(strict=True)
    except OSError as exc:
        raise RecordingIdentityAuthorityError(
            f"target Zarr path does not exist: {requested}"
        ) from exc
    if not resolved.is_dir():
        raise RecordingIdentityAuthorityError(
            f"target Zarr path is not a directory: {resolved}"
        )
    if "recordings" not in {part.casefold() for part in resolved.parts}:
        raise RecordingIdentityAuthorityError(
            f"regular source recording must be beneath a recordings directory: {resolved}"
        )
    return resolved


def _collect_regular_source_recording_claim(
    resolved: Path,
) -> SourceRecordingIdentityClaim:
    manifest_path = (
        recording_directory_for_source_target(resolved)
        / "recording_manifest.json"
    )
    try:
        return load_source_recording_identity_claim(manifest_path, resolved)
    except SourceRecordingIdentityError as exc:
        raise RecordingIdentityAuthorityError(str(exc)) from exc


def collect_regular_source_recording_identity(
    zarr_path: Path,
) -> SourceRecordingIdentityClaim:
    """Read exact manifest/root identity claims from one target artifact."""

    return _collect_regular_source_recording_claim(
        _resolve_regular_source_target(zarr_path)
    )


def _schema_ready(conn: sqlite3.Connection) -> int:
    foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()
    if foreign_keys is None or int(foreign_keys[0]) != 1:
        raise RecordingIdentityAuthorityError(
            "recording identity authority requires SQLite foreign keys"
        )
    identity = registry_identity.read_registry_identity(conn)
    if identity.identity_provenance != registry_identity.REGISTRY_IDENTITY_SCHEMA_MANAGED:
        raise RecordingIdentityAuthorityError(
            "recording identity authority requires a schema-managed registry"
        )
    version_row = conn.execute("SELECT MAX(version) FROM schema_version;").fetchone()
    schema_version = int(version_row[0]) if version_row and version_row[0] else 0
    if schema_version < 73:
        raise RecordingIdentityAuthorityError(
            "recording identity authority requires registry schema version 73 or later"
        )
    migration = conn.execute(
        "SELECT name FROM schema_version WHERE version = 73;"
    ).fetchone()
    if migration is None or str(migration[0]) != "recording_identity_authority":
        raise RecordingIdentityAuthorityError(
            "recording identity authority migration record is missing"
        )
    schema_rows = conn.execute(
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE sql IS NOT NULL ORDER BY type, name;"
    ).fetchall()
    schema_payload = [
        {
            "type": str(row[0]),
            "name": str(row[1]),
            "sql": " ".join(str(row[2]).split()),
        }
        for row in schema_rows
        if str(row[1]) in REQUIRED_SCHEMA_OBJECT_NAMES
    ]
    if canonical_json_sha256(schema_payload) != REQUIRED_SCHEMA_FINGERPRINT:
        raise RecordingIdentityAuthorityError(
            "recording identity authority schema fingerprint does not match migration 73"
        )
    return schema_version


@contextmanager
def _savepoint(conn: sqlite3.Connection) -> Iterator[None]:
    name = f"recording_identity_{uuid4().hex}"
    conn.execute(f"SAVEPOINT {name};")
    try:
        yield
    except Exception:
        conn.execute(f"ROLLBACK TO SAVEPOINT {name};")
        conn.execute(f"RELEASE SAVEPOINT {name};")
        raise
    else:
        conn.execute(f"RELEASE SAVEPOINT {name};")


def _conflict(field: str, current: Any, expected: Any) -> None:
    raise RecordingIdentityProjectionConflict(
        f"{field} conflicts with resolved identity: current={current!r}, "
        f"resolved={expected!r}"
    )


def _preflight_recording(
    row: sqlite3.Row | None,
    *,
    session_uuid: str,
    camera_id: str,
    recording_path: Path,
) -> None:
    if row is None:
        return
    expectations = {
        "session_uuid": session_uuid,
        "camera_id": camera_id,
        "recording_path": str(recording_path),
    }
    for field, expected in expectations.items():
        if row[field] is not None and str(row[field]) != expected:
            _conflict(f"recordings.{field}", row[field], expected)


def _normalized_existing_path(raw: Any) -> Path | None:
    if type(raw) is not str or not raw.strip():
        return None
    return Path(raw).expanduser().resolve(strict=False)


def _preflight_dataset(
    row: sqlite3.Row | None,
    *,
    recording_id: str,
    session_uuid: str,
    zarr_path: Path,
    path_hash: str,
) -> None:
    if row is None:
        return
    expectations = {
        "recording_id": recording_id,
        "session_uuid": session_uuid,
    }
    for field, expected in expectations.items():
        if row[field] is not None and str(row[field]) != expected:
            _conflict(f"datasets.{field}", row[field], expected)
    current_path = _normalized_existing_path(row["zarr_path"])
    if current_path != zarr_path:
        _conflict("datasets.zarr_path", row["zarr_path"], str(zarr_path))
    if str(row["path_hash"] or "") != path_hash:
        _conflict("datasets.path_hash", row["path_hash"], path_hash)
    allowed = {
        "artifact_kind": {None, "source_recording"},
        "zarr_origin": {None, "source", "imported"},
        "zarr_use": {None, "analysis"},
    }
    for field, values in allowed.items():
        if row[field] not in values:
            _conflict(f"datasets.{field}", row[field], sorted(str(v) for v in values))


def _validate_current_revision(
    conn: sqlite3.Connection,
    current: sqlite3.Row,
) -> None:
    latest = conn.execute(
        """
        SELECT identity_snapshot_id, identity_revision
        FROM recording_identity_revisions
        WHERE identity_scope_id = ?
        ORDER BY identity_revision DESC
        LIMIT 1;
        """,
        (str(current["identity_scope_id"]),),
    ).fetchone()
    if latest is None or (
        int(latest["identity_revision"]) != int(current["identity_revision"])
        or str(latest["identity_snapshot_id"])
        != str(current["identity_snapshot_id"])
    ):
        raise RecordingIdentityProjectionConflict(
            "recording identity current pointer is not the latest revision"
        )


def _authority_state(
    conn: sqlite3.Connection,
    *,
    recording_id: str,
    session_uuid: str,
) -> sqlite3.Row | None:
    current = conn.execute(
        """
        SELECT c.*,
               r.recording_id AS revision_recording_id,
               r.session_uuid AS revision_session_uuid,
               r.revision_kind, r.supersedes_identity_snapshot_id,
               r.correction_reason, r.evidence_digest
        FROM recording_identity_current c
        LEFT JOIN recording_identity_revisions r
          ON r.identity_scope_id = c.identity_scope_id
         AND r.identity_snapshot_id = c.identity_snapshot_id
         AND r.identity_revision = c.identity_revision
        WHERE c.recording_id = ?;
        """,
        (recording_id,),
    ).fetchone()
    if current is None:
        stale_revision = conn.execute(
            """
            SELECT identity_scope_id FROM recording_identity_revisions
            WHERE recording_id = ? LIMIT 1;
            """,
            (recording_id,),
        ).fetchone()
        if stale_revision is not None:
            raise RecordingIdentityProjectionConflict(
                "recording identity has revisions but no current pointer"
            )
        return None

    if str(current["session_uuid"]) != session_uuid:
        _conflict("recording_identity_current.session_uuid", current["session_uuid"], session_uuid)
    if current["evidence_digest"] is None:
        raise RecordingIdentityProjectionConflict(
            "recording identity current pointer has no revision"
        )
    if (
        str(current["revision_recording_id"]) != recording_id
        or str(current["revision_session_uuid"]) != session_uuid
    ):
        raise RecordingIdentityProjectionConflict(
            "recording identity current pointer disagrees with its revision"
        )
    _validate_current_revision(conn, current)
    revision_evidence = _load_stored_evidence(
        conn,
        str(current["evidence_digest"]),
        required=True,
    )
    assert revision_evidence is not None
    if (
        revision_evidence.identity.recording_id != recording_id
        or revision_evidence.identity.session_uuid != session_uuid
    ):
        raise RecordingIdentityProjectionConflict(
            "recording identity revision evidence resolves to different identity"
        )
    return current


def _evidence_json(evidence: SourceRecordingIdentityClaim) -> str:
    return canonical_json_bytes(evidence.as_dict()).decode("utf-8")


def _load_stored_evidence(
    conn: sqlite3.Connection,
    evidence_digest: str,
    *,
    required: bool,
    expected_json: str | None = None,
) -> SourceRecordingIdentityClaim | None:
    row = conn.execute(
        "SELECT schema_id, evidence_json FROM recording_identity_evidence WHERE evidence_digest = ?;",
        (evidence_digest,),
    ).fetchone()
    if row is None:
        if required:
            raise RecordingIdentityProjectionConflict(
                "recording identity revision references missing evidence"
            )
        return None
    if str(row["schema_id"]) != SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID or (
        expected_json is not None and str(row["evidence_json"]) != expected_json
    ):
        raise RecordingIdentityProjectionConflict(
            "recording identity evidence digest is bound to different content"
        )
    try:
        stored = json.loads(
            str(row["evidence_json"]),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        if not isinstance(stored, dict):
            raise TypeError("evidence document is not an object")
        rebuilt = SourceRecordingIdentityClaim.from_mapping(stored)
    except (
        SourceRecordingIdentityError,
        TypeError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        raise RecordingIdentityProjectionConflict(
            "stored recording identity evidence is invalid JSON"
        ) from exc
    if rebuilt.claim_sha256 != evidence_digest:
        raise RecordingIdentityProjectionConflict(
            "stored recording identity evidence does not match its digest"
        )
    return rebuilt


def _preflight_evidence(
    conn: sqlite3.Connection,
    evidence: SourceRecordingIdentityClaim,
    evidence_json: str,
) -> None:
    _load_stored_evidence(
        conn,
        evidence.claim_sha256,
        required=False,
        expected_json=evidence_json,
    )


def _preflight_binding(
    conn: sqlite3.Connection,
    row: sqlite3.Row | None,
    *,
    scope_id: str | None,
    recording_id: str,
    session_uuid: str,
    snapshot_id: str | None,
    revision: int | None,
) -> None:
    if row is None:
        return
    expected = {
        "identity_scope_id": scope_id,
        "recording_id": recording_id,
        "session_uuid": session_uuid,
        "identity_snapshot_id": snapshot_id,
        "identity_revision": revision,
    }
    for field, value in expected.items():
        current = int(row[field]) if field == "identity_revision" else str(row[field])
        if value is None or current != value:
            _conflict(f"dataset_recording_identity_current.{field}", row[field], value)


def recording_directory_for_source_target(resolved_path: Path) -> Path:
    """Resolve the unique recording directory that owns a source target."""

    candidates: list[Path] = []
    for parent in resolved_path.parents:
        if parent.name.casefold() == "recordings":
            break
        if (parent / "recording_manifest.json").is_file():
            candidates.append(parent)
    if len(candidates) != 1:
        raise RecordingIdentityAuthorityError(
            "source-recording target must have exactly one recording manifest ancestor"
        )
    return candidates[0]


def _verify_import_receipt(
    *,
    resolved_path: Path,
    evidence: SourceRecordingIdentityClaim,
    receipt: object,
) -> str:
    from fisheye.shared.recording_import_receipt import (
        RecordingImportReceipt,
        recording_import_receipt_path,
    )

    if type(receipt) is not RecordingImportReceipt:
        raise RecordingIdentityAuthorityError(
            "import receipt must be a validated RecordingImportReceipt"
        )
    if receipt.identity_claim != evidence:
        raise RecordingIdentityProjectionConflict(
            "import receipt identity claim differs from the target"
        )
    recording_dir = recording_directory_for_source_target(resolved_path)
    try:
        relative_target = resolved_path.relative_to(recording_dir).as_posix()
    except ValueError as exc:
        raise RecordingIdentityAuthorityError(
            "source-recording target is outside its recording directory"
        ) from exc
    if receipt.target_relative_path != relative_target:
        raise RecordingIdentityProjectionConflict(
            "import receipt target differs from the projected Zarr"
        )
    sidecar = recording_import_receipt_path(
        resolved_path,
        receipt.receipt_sha256,
    )
    if RecordingImportReceipt.from_path(sidecar) != receipt:
        raise RecordingIdentityProjectionConflict(
            "import receipt sidecar differs from the supplied receipt"
        )
    return receipt.receipt_sha256


def import_intake_class(
    evidence: SourceRecordingIdentityClaim,
    receipt: RecordingImportReceipt,
) -> str | None:
    """The intake class of one import, read from its identity claim and its receipt.

    An external import states its route twice: its identity claim carries the
    ``session_id_minting`` block, and its receipt was issued under the external
    importer's producer id. With both, the import is ``external_unsealed_v1``.
    With neither, it is a sealed import, which gets no class: it is written
    the way it was before the label existed, and existing rows are not
    relabelled. One without the other is neither route's import and is
    refused. A root attribute is never read here.
    """

    minted = evidence.identity.session_id_minting is not None
    external_receipt = receipt.producer_id == EXTERNAL_RECORDING_IMPORT_PRODUCER_ID
    if minted and external_receipt:
        return INTAKE_CLASS_EXTERNAL
    if minted:
        raise RecordingIdentityProjectionConflict(
            "the identity claim carries a minted session id (session_id_minting) "
            "but the import receipt was issued by the sealed route's importer: "
            "this is neither an external import nor a sealed one"
        )
    if external_receipt:
        raise RecordingIdentityProjectionConflict(
            "the import receipt was issued by the external importer but the "
            "identity claim carries no session_id_minting block: this is "
            "neither an external import nor a sealed one"
        )
    return None


def _external_intake_record(
    *,
    resolved: Path,
    evidence: SourceRecordingIdentityClaim,
    receipt: RecordingImportReceipt,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Return the ``external_intake`` record of an external import, checked.

    The record is a root attribute, and a root attribute alone proves
    nothing. It is trusted only when ``receipt`` is the published import
    receipt (callers verify the sidecar with ``_verify_import_receipt``), that
    receipt was issued under the external importer's producer id for a claim
    with the minting block, and ``canonical_json_sha256(record)`` equals the
    receipt's ``producer.config_sha256``. The record must also state the
    external class and agree with the root, the manifest, the identity claim
    and the claim's minting block, and the store's consolidated metadata must
    carry the same record. Returns the recording directory, the manifest and
    the record.
    """

    import zarr

    def refuse(message: str) -> RecordingIdentityProjectionConflict:
        return RecordingIdentityProjectionConflict(f"external import of {resolved}: {message}")

    minting = evidence.identity.session_id_minting
    if minting is None:
        raise refuse("the identity claim carries no session_id_minting block")
    if import_intake_class(evidence, receipt) != INTAKE_CLASS_EXTERNAL:
        raise refuse("the import receipt was not issued by the external route")
    recording_dir = recording_directory_for_source_target(resolved)
    try:
        manifest = load_strict_json_object(recording_dir / "recording_manifest.json")
        root = zarr.open_group(
            str(resolved), mode="r", zarr_format=3, use_consolidated=False
        )
        record = root.attrs.get(EXTERNAL_INTAKE_RECORD_ATTR)
        if type(record) is not dict or record.get("schema_id") != EXTERNAL_INTAKE_RECORD_SCHEMA:
            raise refuse(f"the root carries no {EXTERNAL_INTAKE_RECORD_SCHEMA} record")
        if canonical_json_sha256(record) != receipt.config_sha256:
            raise refuse("the external_intake record is not the one the receipt binds")
        for name in (INTAKE_CLASS_ATTR, PRODUCER_PROFILE_ID_ATTR):
            if not (record.get(name) == root.attrs.get(name) == manifest.get(name)):
                raise refuse(f"{name} differs between the record, the root and the manifest")
        if record[INTAKE_CLASS_ATTR] != INTAKE_CLASS_EXTERNAL:
            raise refuse("the recording is not of the external intake class")
        if record["identity"] != evidence.identity.manifest_fields():
            raise refuse("the record's identity is not the claimed identity")
        if record["delivery"] != manifest.get(EXTERNAL_DELIVERY_ATTR):
            raise refuse("the record's delivery is not the manifest's")
        if record["files"]["frame_table"]["sha256"] != minting.frame_table_sha256:
            raise refuse("the session id was not minted from the stored frame table")
        try:
            published = zarr.open_group(
                str(resolved), mode="r", zarr_format=3, use_consolidated=True
            )
        except ValueError as exc:
            raise refuse(f"the store has no consolidated metadata: {exc}") from exc
        if published.attrs.get(EXTERNAL_INTAKE_RECORD_ATTR) != record:
            raise refuse("the consolidated metadata does not carry the external_intake record")
    except RecordingIdentityAuthorityError:
        raise
    except (KeyError, TypeError) as exc:
        raise refuse(f"the external_intake record is malformed: {exc!r}") from exc
    except SourceRecordingIdentityError as exc:
        raise RecordingIdentityAuthorityError(str(exc)) from exc
    return recording_dir, manifest, record


def _verify_external_import_files(
    recording_dir: Path,
    record: Mapping[str, Any],
    *,
    hash_files: bool,
) -> None:
    """Check every file the ``external_intake`` record lists, in the store.

    Each must be a read-only regular file of the recorded size. With
    ``hash_files`` its sha256 must be the recorded one (a full read of the
    video); without, its modification time must be the recorded one.
    """

    from fisheye.shared.recording_transfer_snapshot import file_ref

    write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    for item in record["files"].values():
        if "relative_path" not in item:
            continue  # stored as missing (no keyframe file in the delivered folder)
        relative = item["relative_path"]
        info = (recording_dir / relative).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & write_bits:
            raise RecordingIdentityProjectionConflict(
                f"{relative} is not a read-only regular file"
            )
        if info.st_size != item["size_bytes"]:
            raise RecordingIdentityProjectionConflict(
                f"{relative} has another size than recorded"
            )
        if hash_files:
            if file_ref(recording_dir, relative)["sha256"] != item["sha256"]:
                raise RecordingIdentityProjectionConflict(
                    f"{relative} has another sha256 than recorded"
                )
        elif info.st_mtime_ns != item["mtime_ns"]:
            raise RecordingIdentityProjectionConflict(
                f"{relative} was modified after it was recorded"
            )


def _verify_external_frame_count_proof(
    root: Any,
    *,
    recording_dir: Path,
    record: Mapping[str, Any],
    frame: BoundAcquisitionCameraFrame,
    authority_path: str,
    clock: Any,
) -> None:
    """Require the frame-count proof an external import declared, and no other.

    No detector has decoded an external recording's video, so its frame count
    stands on the proof the importer stamped on the frame domain's node
    (``fisheye.shared.acquisition_frame_count_proof``). The proof's own reader
    holds it against the frame record, the root's video metadata, the frame
    table's bytes and the published clock (row count and table checksum).
    Here it must also be the proof the receipt-bound ``external_intake``
    record names, on the node that record names, for the video checksum that
    record lists. An import without the entry is not registered.
    """

    from fisheye.shared.acquisition_frame_count_proof import (
        ACQUISITION_FRAME_COUNT_PROOF_ATTR,
        AcquisitionFrameCountProofError,
        require_declared_frame_count_proof,
    )

    named = record.get("frame_count_proof")
    if type(named) is not dict or set(named) != {"proof", "record_sha256", "attr", "node"}:
        raise RecordingIdentityAuthorityError(
            "the external_intake record names no frame-count proof: the import "
            "declared nothing behind its frame count"
        )
    if named["attr"] != ACQUISITION_FRAME_COUNT_PROOF_ATTR or named["node"] != authority_path:
        raise RecordingIdentityAuthorityError(
            "the external_intake record names a frame-count proof that is not on "
            "the acquisition frame record's node"
        )
    video = dict(root.attrs).get("source_video_metadata")
    try:
        declared = require_declared_frame_count_proof(
            root[authority_path],
            recording_dir=recording_dir,
            frame_record_ref=frame.record_ref,
            frame_record_sha256=frame.record_sha256,
            video=video,
            total_frames=frame.record.source_total_frames,
            clock_row_count=clock.row_count,
            clock_source_kind=clock.record["source"]["kind"],
            clock_frame_table_sha256=clock.record["clock_semantic_evidence"]["frame_table"][
                "sha256"
            ],
        )
    except AcquisitionFrameCountProofError as exc:
        raise RecordingIdentityAuthorityError(
            f"the declared frame-count proof does not verify: {exc}"
        ) from exc
    if (
        declared["proof"] != named["proof"]
        or declared["record_sha256"] != named["record_sha256"]
    ):
        raise RecordingIdentityAuthorityError(
            "the frame-count proof on the recording is not the one the "
            "external_intake record names"
        )
    if declared["source_video_sha256"] != record["files"]["video"]["sha256"]:
        raise RecordingIdentityAuthorityError(
            "the frame-count proof names another video checksum than the "
            "external_intake record"
        )


def _authority_path_from_record_ref(record_ref: str, *, field: str) -> str:
    if not record_ref.startswith("/") or "@" not in record_ref:
        raise RecordingIdentityProjectionConflict(
            f"{field} reference is not a canonical acquisition reference"
        )
    path, _, attribute = record_ref[1:].partition("@")
    if not path or not attribute:
        raise RecordingIdentityProjectionConflict(
            f"{field} reference is not a canonical acquisition reference"
        )
    return path


def _verify_live_import_receipt(
    *,
    resolved_path: Path,
    evidence: SourceRecordingIdentityClaim,
    receipt: object,
    require_current_producer_code: bool = False,
    verify_current_surfaces: bool = False,
    hash_external_files: bool = False,
) -> tuple[
    str,
    BoundAcquisitionImportOwnership,
    BoundAcquisitionCameraFrame,
    str,
]:
    """Bind a receipt to stable live acquisition evidence at one read boundary.

    The route is read from the claim and the receipt (``import_intake_class``).
    For an external import the ``external_intake`` record the receipt binds is
    checked on every call; its files and its clock are checked with the other
    current surfaces, when ``verify_current_surfaces`` asks for them.
    ``hash_external_files`` then reads every file of an external import in
    full; it has no effect on a sealed import.
    """

    receipt_sha256 = _verify_import_receipt(
        resolved_path=resolved_path,
        evidence=evidence,
        receipt=receipt,
    )
    external = import_intake_class(evidence, receipt) == INTAKE_CLASS_EXTERNAL
    if require_current_producer_code:
        from fisheye.shared.run_provenance import git_identity

        code = git_identity(cwd=Path(__file__).resolve().parents[3])
        if (
            code.get("git_dirty") is not False
            or code.get("git_sha") != receipt.producer_git_sha
        ):
            raise RecordingIdentityProjectionConflict(
                "receipt producer commit does not match the clean binding checkout"
            )
    live_claim = _collect_regular_source_recording_claim(resolved_path)
    if live_claim != evidence:
        raise RecordingIdentityProjectionConflict(
            "live source-recording identity differs from the import receipt"
        )
    source_identity = live_claim.identity
    try:
        import zarr

        root = zarr.open_group(
            str(resolved_path),
            mode="r",
            zarr_format=3,
            use_consolidated=False,
        )
        publication = load_acquisition_authority_publication_status(root)
        if publication.status != ACQUISITION_AUTHORITY_PUBLISHED:
            raise RecordingIdentityProjectionConflict(
                "acquisition authority is not a published external-video authority"
            )
        ownership, frame = load_persisted_acquisition_camera_authority(
            root,
            expected_camera_id=source_identity.camera_id,
        )
        layout = frame.record.source_video_metadata.get("layout")
        expected_mode = {
            "single_video": EXTERNAL_ACQUISITION_AUTHORITY_MODE,
            SOURCE_VIDEO_COLLECTION_LAYOUT: CLIPPED_EXTERNAL_ACQUISITION_AUTHORITY_MODE,
        }.get(layout)
        expected_locator = {
            "single_video": "recording_relative",
            SOURCE_VIDEO_COLLECTION_LAYOUT: SOURCE_VIDEO_COLLECTION_LOCATOR_KIND,
        }.get(layout)
        if (
            expected_mode is None
            or publication.authority_mode != expected_mode
            or ownership.record.mode != expected_mode
            or frame.record.source_video_metadata["locator"].get("kind")
            != expected_locator
        ):
            raise RecordingIdentityProjectionConflict(
                "acquisition layout, publication mode and source locator disagree"
            )
    except RecordingIdentityProjectionConflict:
        raise
    except Exception as exc:
        raise RecordingIdentityAuthorityError(
            "live acquisition authority could not be verified"
        ) from exc

    ownership_path = _authority_path_from_record_ref(
        ownership.record_ref,
        field="acquisition ownership",
    )
    frame_path = _authority_path_from_record_ref(
        frame.record_ref,
        field="acquisition frame",
    )
    if ownership_path != frame_path or publication.authority_path != frame_path:
        raise RecordingIdentityProjectionConflict(
            "acquisition publication authority path differs from live records"
        )
    if (
        frame.record.recording_id != evidence.identity.recording_id
        or frame.record.camera_id != source_identity.camera_id
    ):
        raise RecordingIdentityProjectionConflict(
            "live acquisition authority differs from source-recording identity"
        )
    if (
        receipt.acquisition_ownership_ref != ownership.record_ref
        or receipt.acquisition_ownership_sha256 != ownership.record_sha256
        or receipt.acquisition_frame_ref != frame.record_ref
        or receipt.acquisition_frame_sha256 != frame.record_sha256
    ):
        raise RecordingIdentityProjectionConflict(
            "receipt acquisition references differ from live authority"
        )
    ownership.assert_verified()
    frame.assert_verified()
    if external:
        # Checked on every verification of an external import, and before the
        # other surfaces: a record that is not the receipt's is reported as
        # that, not as whatever else the change to the root also broke.
        try:
            _external_intake_record(
                resolved=resolved_path, evidence=evidence, receipt=receipt
            )
        except RecordingIdentityAuthorityError:
            raise
        except Exception as exc:
            raise RecordingIdentityAuthorityError(
                f"external import record could not be verified: {exc}"
            ) from exc
    if verify_current_surfaces or layout == SOURCE_VIDEO_COLLECTION_LAYOUT:
        try:
            _verify_current_import_surfaces(
                resolved=resolved_path,
                evidence=evidence,
                frame=frame,
                authority_path=frame_path,
                receipt=receipt,
                hash_external_files=hash_external_files,
            )
        except RecordingIdentityAuthorityError:
            raise
        except Exception as exc:
            raise RecordingIdentityAuthorityError(
                f"current import source surfaces could not be verified: {exc}"
            ) from exc
    if load_acquisition_authority_publication_status(root) != publication:
        raise RecordingIdentityProjectionConflict(
            "acquisition publication status changed while it was verified"
        )
    if (
        _verify_import_receipt(
            resolved_path=resolved_path,
            evidence=evidence,
            receipt=receipt,
        )
        != receipt_sha256
    ):
        raise RecordingIdentityProjectionConflict(
            "import receipt changed while live acquisition was verified"
        )
    return receipt_sha256, ownership, frame, frame_path


def load_verified_recording_import_receipt(zarr_path: Path) -> RecordingImportReceipt:
    """Verify an immutable import artifact without granting registry authority.

    This is the read-only ingestion replay boundary. It uses the same live
    identity/acquisition/sidecar verifier as registry finalization; an existence
    check or the duplicated publication marker alone is not receipt evidence.

    An external import is verified here as well. Which checks run is decided
    by the identity claim and the receipt (``import_intake_class``), never by a
    root attribute: see ``_verify_current_import_surfaces``.
    """

    resolved = Path(zarr_path).expanduser().resolve()
    evidence = collect_regular_source_recording_identity(resolved)
    paths = recording_import_receipt_paths(resolved)
    if len(paths) != 1:
        raise RecordingIdentityAuthorityError(
            "ingestion replay requires exactly one immutable import receipt"
        )
    receipt = RecordingImportReceipt.from_path(paths[0])
    _verify_live_import_receipt(
        resolved_path=resolved,
        evidence=evidence,
        receipt=receipt,
        verify_current_surfaces=True,
    )
    return receipt


def _verify_current_import_surfaces(
    *,
    resolved: Path,
    evidence: SourceRecordingIdentityClaim,
    frame: BoundAcquisitionCameraFrame,
    authority_path: str,
    receipt: RecordingImportReceipt,
    hash_external_files: bool = False,
) -> None:
    """Verify replay surfaces; all clipped registry paths use this same boundary.

    The route is read from the claim and the receipt. A sealed import is
    checked exactly as before. For an external import the frame table is not
    found and read by the sealed route's rules; see the comment at the
    external branch below for what is checked in their place.
    """

    from fisheye.shared.zarr.metadata_equivalence import (
        validate_direct_consolidated_subtree,
    )
    from fisheye.shared import acquisition_frame_clock as clock_contract
    from fisheye.shared.acquisition_crop_stream_ledger import (
        validate_current_acquisition_crop_stream_ledger,
    )
    from fisheye.shared.source_recording_identity import load_source_recording_identity
    from fisheye.shared.recording_preflight import preflight_gate_reason
    from fisheye.shared.recording_manifest_context import (
        manifest_context_attrs,
        validate_recording_manifest_context,
    )
    from fisheye.shared.acquisition_video_streams import (
        validate_acquisition_video_stream_inventory,
    )
    from fisheye.shared.clipped_video_collection import (
        verify_clipped_video_collection_live_files,
    )
    import zarr

    external = import_intake_class(evidence, receipt) == INTAKE_CLASS_EXTERNAL
    external_record: dict[str, Any] | None = None

    for subtree in ("raw_video", authority_path):
        validate_direct_consolidated_subtree(resolved, subtree_path=subtree)

    recording_dir = recording_directory_for_source_target(resolved)
    manifest, _identity = load_source_recording_identity(
        recording_dir / "recording_manifest.json"
    )
    validate_recording_manifest_context(manifest)
    reason = preflight_gate_reason(recording_dir)
    if reason is not None:
        raise RecordingIdentityAuthorityError(reason)
    inventory = validate_acquisition_video_stream_inventory(recording_dir, manifest)
    metadata = frame.record.source_video_metadata
    locator = metadata["locator"]
    clipped = metadata["layout"] == SOURCE_VIDEO_COLLECTION_LAYOUT
    if external and clipped:
        raise RecordingIdentityAuthorityError(
            "an external import holds one video per recording; a clipped "
            "collection is not an external import"
        )
    if clipped:
        if manifest.get("video_streams") is not None:
            raise RecordingIdentityAuthorityError(
                "clipped intake cannot bind single-video stream declarations"
            )
        files = verify_clipped_video_collection_live_files(recording_dir, metadata)
        rolling = manifest.get("rolling_clip_streams")
        if "rolling_clip_streams" in manifest:
            if not isinstance(rolling, Mapping):
                raise RecordingIdentityAuthorityError(
                    "rolling_clip_streams must be an object"
                )
            declared_indexes = rolling
        elif manifest.get("source_layout") == "rolling_clips":
            declared_indexes = manifest
        else:
            raise RecordingIdentityAuthorityError(
                "clipped intake requires explicit rolling-clip source declarations"
            )
        for field, expected_path in zip(
            (
                "recording_clip_index",
                "recording_frame_index",
                "recording_frame_index_manifest",
            ),
            files.index_paths,
            strict=True,
        ):
            declared = declared_indexes.get(field)
            if (
                type(declared) is not str
                or not declared
                or declared != declared.strip()
                or Path(declared).is_absolute()
                or (recording_dir / declared).resolve() != expected_path
            ):
                raise RecordingIdentityAuthorityError(
                    f"declared {field} differs from the bound clipped collection"
                )
        source = clock_contract.load_clipped_acquisition_frame_clock_source(
            recording_dir,
            camera_id=evidence.identity.camera_id,
            frame_index_path=locator["relative_path"],
            expected_frame_count=frame.record.source_total_frames,
        )
        if source.source_path != files.index_paths[1]:
            raise RecordingIdentityAuthorityError(
                "clipped clock locator differs from the bound frame index"
            )
    else:
        if manifest.get("video_streams") is not None:
            full = manifest["video_streams"]["streams"].get("full")
            if not isinstance(full, Mapping) or not isinstance(full.get("video"), str):
                raise RecordingIdentityAuthorityError(
                    "source video must bind the declared full-frame stream"
                )
            if (recording_dir / full["video"]).resolve() != (
                recording_dir / locator["relative_path"]
            ).resolve():
                raise RecordingIdentityAuthorityError(
                    "source video differs from the declared full-frame stream"
                )
        if external:
            # The sealed route binds the manifest's full-frame video to the
            # acquisition record (above) and then lets the sealed clock loader
            # find the frame table beside the video and read it with the lab
            # Orange's column meanings. An external import is checked against
            # the ``external_intake`` record its receipt binds instead:
            #   1. the record is the one the receipt binds, states the
            #      external class, and agrees with the root, the manifest,
            #      the identity claim and the claim's minting block
            #      (``_external_intake_record``);
            #   2. the manifest declares the full stream, and its video and
            #      frame table are the record's files (the video is also the
            #      acquisition record's, checked above);
            #   3. every file the record lists is a read-only regular file of
            #      the recorded size, with the recorded modification time, or
            #      with the recorded sha256 when ``hash_external_files`` asks
            #      for a full read;
            #   4. the frame table's recorded sha256 is the one the session id
            #      was minted from (part of 1);
            #   5. the clock source is rebuilt from the record's frame table
            #      by the external loader, under the producer profile the
            #      record names, and must give the published clock's digest
            #      (compared below, as for a sealed import), and the published
            #      clock must be the one the record names;
            #   6. the declared frame-count proof on the frame domain's node
            #      verifies against the frame record, the video metadata, the
            #      frame table and the published clock, and is the one the
            #      record names (checked below, once the clock is resolved).
            _recording_dir, _manifest, external_record = _external_intake_record(
                resolved=resolved, evidence=evidence, receipt=receipt
            )
            declared_full = (manifest.get("video_streams") or {}).get("streams", {}).get("full")
            recorded_files = external_record["files"]
            if (
                not isinstance(declared_full, Mapping)
                or declared_full.get("video") != recorded_files["video"]["relative_path"]
                or declared_full.get("frame_clock_metadata")
                != recorded_files["frame_table"]["relative_path"]
            ):
                raise RecordingIdentityAuthorityError(
                    "the manifest's full stream is not the video and frame table "
                    "the external_intake record names"
                )
            _verify_external_import_files(
                recording_dir, external_record, hash_files=hash_external_files
            )
            source = clock_contract.load_external_acquisition_frame_clock_source(
                recording_dir,
                camera_id=evidence.identity.camera_id,
                frame_table_path=recorded_files["frame_table"]["relative_path"],
                producer_profile_id=external_record[PRODUCER_PROFILE_ID_ATTR],
                expected_frame_count=frame.record.source_total_frames,
            )
        else:
            source = clock_contract.load_acquisition_frame_clock_source(
                recording_dir,
                camera_id=evidence.identity.camera_id,
                video_path=recording_dir / locator["relative_path"],
                expected_frame_count=frame.record.source_total_frames,
            )
    root = zarr.open_group(str(resolved), mode="r", use_consolidated=False)
    context_attrs = manifest_context_attrs(manifest)
    for field in ("recording_type", "recording_subtype", "behavior_mode"):
        if root.attrs.get(field) != context_attrs.get(field):
            raise RecordingIdentityAuthorityError(
                f"published {field} differs from its manifest"
            )
    clock = clock_contract.resolve_acquisition_frame_clock(
        root,
        required=source is not None
        or root.attrs.get("acquisition_frame_clock_available") is True,
    )
    if source is None and clock is not None:
        raise RecordingIdentityAuthorityError(
            "published clock has no live source evidence"
        )
    if external_record is not None and (
        clock is None
        or clock.record_sha256 != external_record["frame_clock"]["record_sha256"]
        or clock.record["source"]["kind"]
        != clock_contract.EXTERNAL_FRAME_TABLE_SOURCE_KIND
    ):
        raise RecordingIdentityAuthorityError(
            "the published frame clock is not the external clock the record names"
        )
    if source is not None:
        # Reuse the clock owner's existing persisted grammar, including source
        # stat evidence and array digests. Never reconstruct a competing digest.
        # Rebuild with the published record's own version (v1 rules for v1).
        expected_clock = (
            clock_contract.acquisition_frame_clock_source_sha256(
                source, schema_version=int(clock.record["schema_version"])
            )
            if clock is not None
            else None
        )
        if clock is None or clock.record_sha256 != expected_clock:
            raise RecordingIdentityAuthorityError(
                "published clock differs from its current source"
            )
        validate_direct_consolidated_subtree(
            resolved,
            subtree_path=clock_contract.ACQUISITION_FRAME_CLOCK_RUNS_PATH,
        )
    # After the clock is known to rebuild from the stored frame table, so a
    # changed table is reported as the clock's difference, as it was before.
    if external_record is not None:
        _verify_external_frame_count_proof(
            root,
            recording_dir=recording_dir,
            record=external_record,
            frame=frame,
            authority_path=authority_path,
            clock=clock,
        )
    streams = (manifest.get("video_streams") or {}).get("streams", {})
    if clipped and inventory is not None:
        streams = inventory["streams"]
    if "crop" in streams or root.attrs.get("acquisition_crop_ledger_available") is True:
        # Validate the ledger through the consolidated view (one root metadata
        # read instead of one zarr.json open per ledger array: about 2 s per
        # camera on NFS, 0.04 s consolidated), then prove the subtree's direct
        # declarations and group attributes equal that view. Together these
        # are the same claim as validating the direct view. Without a
        # consolidated view the equivalence check owns the refusal.
        try:
            ledger_view = zarr.open_group(str(resolved), mode="r", use_consolidated=True)
        except ValueError:
            validate_direct_consolidated_subtree(
                resolved, subtree_path="analysis/acquisition_video_streams"
            )
            ledger_view = root
        validate_current_acquisition_crop_stream_ledger(ledger_view)
        validate_direct_consolidated_subtree(
            resolved, subtree_path="analysis/acquisition_video_streams"
        )


def verify_external_recording_import(
    zarr_path: Path | str, *, hash_files: bool = False
) -> tuple[SourceRecordingIdentityClaim, RecordingImportReceipt, Path, dict[str, Any]]:
    """Verify one store recording that the external importer wrote. Reads only.

    For a consumer outside the registry and the intake package (a training
    base step, for example) that must not build on a store the registry would
    refuse. It is the check the registry runs before it writes a row for an
    external recording: exactly one import receipt, issued by the external
    importer for a claim with the ``session_id_minting`` block; the receipt
    matches the live identity and acquisition records; the ``external_intake``
    record is the one the receipt binds and agrees with the manifest and the
    root; every recorded file is in place, read-only and of the recorded size,
    with the recorded modification time, or with the recorded sha256 when
    ``hash_files`` is true (a full read of the video); the published clock is
    the record's and rebuilds from the store's frame table.

    Returns the identity claim, the receipt, the recording directory and the
    ``external_intake`` record. Raises ``RecordingIdentityAuthorityError``
    (or ``OSError`` / ``ValueError`` from a store that cannot be read).
    """

    resolved = Path(zarr_path).resolve()
    evidence = collect_regular_source_recording_identity(resolved)
    if evidence.identity.session_id_minting is None:
        raise RecordingIdentityProjectionConflict(
            f"external import of {resolved}: the identity claim carries no "
            "session_id_minting block"
        )
    paths = recording_import_receipt_paths(resolved)
    if len(paths) != 1:
        raise RecordingIdentityProjectionConflict(
            f"external import of {resolved}: {len(paths)} import receipts; an "
            "external recording has exactly one"
        )
    receipt = RecordingImportReceipt.from_path(paths[0])
    if receipt.producer_id != EXTERNAL_RECORDING_IMPORT_PRODUCER_ID:
        raise RecordingIdentityProjectionConflict(
            f"external import of {resolved}: the import receipt was not issued by "
            "the external route"
        )
    _verify_live_import_receipt(
        resolved_path=resolved,
        evidence=evidence,
        receipt=receipt,
        verify_current_surfaces=True,
        hash_external_files=hash_files,
    )
    recording_dir, _manifest, record = _external_intake_record(
        resolved=resolved, evidence=evidence, receipt=receipt
    )
    return evidence, receipt, recording_dir, record


def _refuse_frame_table_registered_elsewhere(
    conn: sqlite3.Connection,
    evidence: SourceRecordingIdentityClaim,
) -> None:
    """Refuse a frame table that another recording id is registered with.

    An external recording's session id is minted from its camera serial and
    its frame table's sha256, so the same table under another serial gives
    another recording id. The trigger
    ``recording_identity_revisions_reject_duplicate_frame_table`` aborts that
    insert; this lookup runs first and says which recording holds the table.
    A claim without the minting block (every sealed import) is not looked up.
    """

    minting = evidence.identity.session_id_minting
    if minting is None:
        return
    rows = conn.execute(
        f"""
        SELECT DISTINCT revision.recording_id AS recording_id,
               json_extract(stored.evidence_json, '$.session_id_minting.camera_serial')
                   AS camera_serial
        FROM recording_identity_revisions revision
        INNER JOIN recording_identity_evidence stored
            ON stored.evidence_digest = revision.evidence_digest
        WHERE json_extract(stored.evidence_json, '{FRAME_TABLE_SHA256_JSON_PATH}') = ?
          AND revision.recording_id != ?
        ORDER BY revision.recording_id;
        """,
        (minting.frame_table_sha256, evidence.identity.recording_id),
    ).fetchall()
    if rows:
        holders = ", ".join(
            f"{row['recording_id']} (camera serial {row['camera_serial']})" for row in rows
        )
        raise RecordingIdentityProjectionConflict(
            f"the frame table with sha256 {minting.frame_table_sha256} is already "
            f"registered as {holders}; it cannot also be registered as "
            f"{evidence.identity.recording_id} (camera serial {minting.camera_serial}): "
            "one frame table belongs to one recording"
        )


def _preflight_intake_class(
    recording: sqlite3.Row | None,
    *,
    recording_id: str,
    intake_class: str | None,
) -> None:
    """Refuse an import whose class is not the one of the existing row.

    The class is written once, in the INSERT that creates the row, and only
    there. A row that already exists is never given one: a row without a
    class that an external import finds under its recording id was created by
    another store that named the recording before it was registered, and
    whatever that store stated (protocol, rig, subject, fish, provenance) is
    on it and on the rows that hang from it. Giving that row the class would
    publish those statements as facts of an external recording, whose unknown
    facts must read NULL. So the registration is refused and writes nothing;
    the row is removed by the registry's owner before the recording can be
    registered. The immutability trigger
    ``recordings_reject_intake_class_change`` stays behind this.
    """

    if recording is None:
        return
    stored = recording[INTAKE_CLASS_COLUMN]
    if stored == intake_class:
        return
    if stored is not None:
        raise RecordingIdentityProjectionConflict(
            f"recording {recording_id} is registered with intake class {stored!r}; "
            f"this import is of class {intake_class!r} (None means a sealed import, "
            "which carries no class). The class is written once and never changes"
        )
    raise RecordingIdentityProjectionConflict(
        f"recording {recording_id} already has a registry row without an intake "
        f"class, and this import is of class {intake_class!r}: another store named "
        "this recording before its import was registered, and what that store "
        "stated is on the row. The class is written only when the row is created, "
        "so nothing was written. To recover: delete or move the store that was "
        "scanned first, then have the registry's owner remove the existing row and "
        "the rows that hang from it; after that this registration can be repeated. "
        "Register an external recording before anything derived from it is built "
        "or scanned"
    )


def _preflight_receipt_binding(
    conn: sqlite3.Connection,
    *,
    receipt_sha256: str,
    dataset_id: str,
    identity_scope_id: str,
    identity_snapshot_id: str,
) -> bool:
    rows = conn.execute(
        """
        SELECT receipt_sha256, dataset_id, identity_scope_id,
               identity_snapshot_id
        FROM recording_import_receipt_bindings
        WHERE receipt_sha256 = ?
           OR (dataset_id = ? AND identity_scope_id = ?
               AND identity_snapshot_id = ?)
        ORDER BY receipt_sha256;
        """,
        (
            receipt_sha256,
            dataset_id,
            identity_scope_id,
            identity_snapshot_id,
        ),
    ).fetchall()
    expected = (
        receipt_sha256,
        dataset_id,
        identity_scope_id,
        identity_snapshot_id,
    )
    if any(
        (
            str(row["receipt_sha256"]),
            str(row["dataset_id"]),
            str(row["identity_scope_id"]),
            str(row["identity_snapshot_id"]),
        )
        != expected
        for row in rows
    ):
        raise RecordingIdentityProjectionConflict(
            "import receipt is already bound to different authority state"
        )
    return bool(rows)


class RegistryRecordingIdentityMixin:
    """One supported writer and one verified reader for recording identity."""

    def _resolve_effective_dataset_id(
        self,
        *,
        base_dataset_id: str,
        session_uuid: str | None,
        zarr_path: Path,
    ) -> str:
        """Preserve legacy IDs while avoiding source-recording collisions."""

        current_hash = canonical_dataset_path_hash(zarr_path)
        row = self.conn.execute(
            "SELECT path_hash FROM datasets WHERE dataset_id = ?;",
            (base_dataset_id,),
        ).fetchone()
        existing_hash = (
            str(row["path_hash"])
            if row and row["path_hash"] is not None
            else ""
        )
        if row is not None and existing_hash == current_hash:
            return base_dataset_id

        is_source_recording = bool(session_uuid) and "/recordings/" in str(
            zarr_path
        ).replace("\\", "/").lower()
        # B7: a different locator never takes over a receipt-bound dataset
        # row; it resolves to its own path-scoped dataset id instead.
        base_is_bound = (
            row is not None
            and self.verified_source_dataset_binding(base_dataset_id) is not None
        )
        if not is_source_recording and not base_is_bound:
            return base_dataset_id

        prefix = session_uuid or base_dataset_id
        candidate = f"{prefix}:z{current_hash[:12]}"
        for extra in (
            "",
            current_hash[12:16],
            current_hash[16:20],
            current_hash[20:24],
        ):
            resolved = candidate if not extra else f"{candidate}{extra}"
            existing = self.conn.execute(
                "SELECT path_hash FROM datasets WHERE dataset_id = ?;",
                (resolved,),
            ).fetchone()
            if existing is None or str(existing["path_hash"] or "") == current_hash:
                return resolved
        return f"{prefix}:z{current_hash}"

    def resolve_effective_dataset_id(
        self,
        base_dataset_id: str,
        *,
        session_uuid: str | None,
        zarr_path: Path,
    ) -> str:
        """Resolve the canonical registry dataset ID for one Zarr path."""

        return self._resolve_effective_dataset_id(
            base_dataset_id=base_dataset_id,
            session_uuid=session_uuid,
            zarr_path=zarr_path,
        )

    # -- B7 boundary: rows owned by a verified current-source import --------
    #
    # A recording or dataset is "current-source" when the authority bound it to
    # a verified import receipt (``recording_import_receipt_bindings``).  Those
    # bindings are immutable and are written only by
    # ``project_regular_source_recording_identity``.  Generic writers consult
    # these predicates so they never change identity or context on such rows.

    def verified_source_recording_binding(
        self,
        recording_id: str | None,
    ) -> sqlite3.Row | None:
        """Return the bound ``(recording_id, session_uuid)`` or ``None``."""

        if not recording_id:
            return None
        return self.conn.execute(
            """
            SELECT c.recording_id, c.session_uuid
            FROM recording_identity_current c
            WHERE c.recording_id = ?
              AND EXISTS (
                  SELECT 1 FROM recording_import_receipt_bindings b
                  WHERE b.identity_scope_id = c.identity_scope_id
              )
            LIMIT 1;
            """,
            (str(recording_id),),
        ).fetchone()

    def verified_source_recording_at_directory(
        self,
        recording_dir: Path,
    ) -> sqlite3.Row | None:
        """Return the bound recording whose canonical directory is ``recording_dir``."""

        resolved_dir = Path(recording_dir).expanduser().resolve()
        return self.conn.execute(
            """
            SELECT c.recording_id, c.session_uuid
            FROM recording_identity_current c
            INNER JOIN recordings r ON r.recording_id = c.recording_id
            WHERE r.recording_path = ?
              AND EXISTS (
                  SELECT 1 FROM recording_import_receipt_bindings b
                  WHERE b.identity_scope_id = c.identity_scope_id
              )
            ORDER BY c.recording_id
            LIMIT 1;
            """,
            (str(resolved_dir),),
        ).fetchone()

    def verified_source_dataset_binding(
        self,
        dataset_id: str | None,
    ) -> sqlite3.Row | None:
        """Return the receipt-bound dataset row for ``dataset_id`` or ``None``."""

        if not dataset_id:
            return None
        return self.conn.execute(
            """
            SELECT d.*
            FROM datasets d
            WHERE d.dataset_id = ?
              AND EXISTS (
                  SELECT 1 FROM recording_import_receipt_bindings b
                  WHERE b.dataset_id = d.dataset_id
              )
            LIMIT 1;
            """,
            (str(dataset_id),),
        ).fetchone()

    def verified_source_dataset_at_path(
        self,
        zarr_path: Path,
    ) -> sqlite3.Row | None:
        """Return the receipt-bound dataset at one canonical locator, if any.

        This is a registry-only lookup (no live receipt re-verification); it
        decides which writer owns the row, not whether the import is valid.
        """

        resolved_path = Path(zarr_path).expanduser().resolve()
        rows = self.conn.execute(
            """
            SELECT d.*
            FROM datasets d
            WHERE (d.zarr_path = ? OR d.path_hash = ?)
              AND EXISTS (
                  SELECT 1 FROM recording_import_receipt_bindings b
                  WHERE b.dataset_id = d.dataset_id
              )
            ORDER BY d.dataset_id;
            """,
            (str(resolved_path), canonical_dataset_path_hash(resolved_path)),
        ).fetchall()
        if len(rows) > 1:
            raise RecordingIdentityAuthorityError(
                "multiple receipt-bound datasets share one canonical locator: "
                + ", ".join(str(row["dataset_id"]) for row in rows)
            )
        return rows[0] if rows else None

    def refuse_conflicting_verified_source_identity(
        self,
        *,
        recording_id: str | None,
        session_uuid: str | None,
        writer: str,
    ) -> sqlite3.Row | None:
        """Refuse a non-authority claim that contradicts a bound recording.

        Returns the bound recording row, or ``None`` when ``recording_id`` is
        not bound to a verified source.
        """

        bound = self.verified_source_recording_binding(recording_id)
        if bound is None:
            return None
        if session_uuid and str(session_uuid) != str(bound["session_uuid"]):
            raise RecordingIdentityAuthorityError(
                f"{writer}: recording_id {recording_id!r} is bound to a verified "
                f"source import with session_uuid {bound['session_uuid']!r}; "
                f"refusing a claim with session_uuid {session_uuid!r}"
            )
        return bound

    def mark_dataset_seen(self, dataset_id: str) -> None:
        """Touch ``datasets.last_seen_utc`` without writing identity or context."""

        self.conn.execute(
            "UPDATE datasets SET last_seen_utc = ? WHERE dataset_id = ?;",
            (utc_now(), str(dataset_id)),
        )
        self._commit_if_standalone()

    def refuse_or_touch_verified_source_dataset(
        self,
        dataset_id: str,
        *,
        zarr_path: Path,
        explicit: Mapping[str, Any],
    ) -> bool:
        """B7 guard: generic dataset upserts never write a receipt-bound row.

        Returns ``True`` when ``dataset_id`` is bound to a verified current-source
        import and every explicitly requested value already agrees; only
        ``last_seen_utc`` is touched.  Any disagreement is refused.  Returns
        ``False`` for rows the identity authority does not own.
        """

        resolved_path = Path(zarr_path).expanduser().resolve()
        bound = self.verified_source_dataset_binding(dataset_id)
        if bound is None:
            at_path = self.verified_source_dataset_at_path(resolved_path)
            if at_path is not None:
                raise RecordingIdentityAuthorityError(
                    f"upsert_dataset: locator {str(resolved_path)!r} is bound to "
                    f"verified source dataset {at_path['dataset_id']!r}; refusing "
                    f"to register it as dataset {dataset_id!r}"
                )
            return False
        requested = {"zarr_path": str(resolved_path), **explicit}
        self._refuse_bound_row_changes(
            bound,
            requested,
            what=f"upsert_dataset: dataset {dataset_id!r}",
        )
        self.mark_dataset_seen(dataset_id)
        return True

    def refuse_verified_source_recording_change(
        self,
        payload: Mapping[str, Any],
    ) -> bool:
        """B7 guard: generic recording upserts never write a bound recording.

        Returns ``True`` (and writes nothing) when the recording is bound to a
        verified current-source import and every supplied value already agrees.
        Any supplied value that would change the row is refused.  Returns
        ``False`` for recordings the authority does not own (historical path).
        """

        recording_id = str(payload["recording_id"])
        if self.verified_source_recording_binding(recording_id) is None:
            return False
        row = self.conn.execute(
            "SELECT * FROM recordings WHERE recording_id = ?;",
            (recording_id,),
        ).fetchone()
        requested = {
            field: value
            for field, value in payload.items()
            if field not in {"recording_id", "created_utc", "updated_utc"}
        }
        self._refuse_bound_row_changes(
            row,
            requested,
            what=f"upsert_recording: recording {recording_id!r}",
        )
        return True

    @staticmethod
    def _refuse_bound_row_changes(
        row: sqlite3.Row | None,
        requested: Mapping[str, Any],
        *,
        what: str,
    ) -> None:
        conflicts = []
        for field, value in requested.items():
            if value is None:
                continue
            stored = row[field] if row is not None else None
            if stored is None or str(stored) != str(value):
                conflicts.append(
                    f"{field} (registry={stored!r}, requested={value!r})"
                )
        if conflicts:
            raise RecordingIdentityAuthorityError(
                f"{what} is bound to a verified source import; only the "
                "recording identity authority may change its identity or "
                "context: " + "; ".join(conflicts)
            )

    def _update_current_source_dataset_metadata(
        self,
        *,
        dataset_id: str,
        recording_id: str,
        session_uuid: str,
        zarr_path: Path,
        metadata: _CurrentSourceDatasetMetadata,
    ) -> None:
        """Update only non-identity fields on an authority-bound source row."""

        resolved_path = Path(zarr_path).expanduser().resolve()
        cursor = self.conn.execute(
            """
            UPDATE datasets
            SET artifact_kind = 'source_recording',
                zarr_origin = 'source',
                zarr_use = 'analysis',
                source_layout = ?,
                source_frame_index_path = ?,
                source_recording_frame_index_path = ?,
                source_frame_index_schema = ?,
                last_seen_utc = ?,
                status = 'active'
            WHERE dataset_id = ?
              AND recording_id = ?
              AND session_uuid = ?
              AND zarr_path = ?
              AND path_hash = ?;
            """,
            (
                metadata.source_layout,
                metadata.source_frame_index_path,
                metadata.source_recording_frame_index_path,
                metadata.source_frame_index_schema,
                utc_now(),
                dataset_id,
                recording_id,
                session_uuid,
                str(resolved_path),
                canonical_dataset_path_hash(resolved_path),
            ),
        )
        if cursor.rowcount != 1:
            raise RecordingIdentityAuthorityError(
                "current source dataset metadata update lost its exact "
                "identity or locator binding"
            )

    def _update_current_source_recording_metadata(
        self,
        *,
        recording_id: str,
        session_uuid: str,
        recording_path: Path,
        camera_id: str,
        context: Mapping[str, Any],
    ) -> None:
        """Update descriptive recording fields without writing identity."""

        row = self.conn.execute(
            """
            SELECT recording_path, camera_id, intake_class
            FROM recordings
            WHERE recording_id = ? AND session_uuid = ?;
            """,
            (recording_id, session_uuid),
        ).fetchone()
        if row is None:
            raise RecordingIdentityAuthorityError(
                "current source recording metadata requires its authority row"
            )
        # The class is written once, at registration. A sync compares the
        # row with the store's root attribute and stops when they differ:
        # without this, a root that lost the attribute would be mirrored as
        # NULL. (The row is compared with the verified import's class before
        # this is called: ``_refuse_class_other_than_the_verified_import``.)
        # The immutability trigger stays behind both as the backstop.
        stored_class = normalize_attr(row[INTAKE_CLASS_COLUMN])
        root_class = normalize_attr(context.get(INTAKE_CLASS_COLUMN))
        if root_class != stored_class:
            raise RecordingIdentityAuthorityError(
                f"recordings.intake_class of {recording_id} is {stored_class!r} and the "
                f"store root at {recording_path} now states intake_class={root_class!r}; "
                "the class is written once at registration and a sync never changes "
                "it, so nothing was written"
            )
        canonical_recording_path = str(Path(recording_path).resolve())
        for field, expected in (
            ("recording_path", canonical_recording_path),
            ("camera_id", camera_id),
        ):
            observed = normalize_attr(row[field])
            if observed is not None and observed != expected:
                raise RecordingIdentityAuthorityError(
                    f"recordings.{field} conflicts with verified source import: "
                    f"observed={observed!r}, expected={expected!r}"
                )
        optional_fields = (
            "recording_name",
            "started_utc",
            "recording_type",
            "recording_subtype",
            "behavior_mode",
            "artifact_schema_id",
            "experiment_context_status",
            "experiment_context_source",
            "experiment_context_status_detail",
            "stimulus_runs_available",
            "rig_id",
            "arena_id",
            "canvas_name",
            "protocol_name",
            "dish_design",
            "dish_design_correction_id",
            "context_source",
            "recording_context_schema_version",
            "recording_intent",
            "data_origin",
            # Compared above; written with the value the row already holds.
            INTAKE_CLASS_COLUMN,
        )
        # Decision 4 (2026-10-07 intake single-writer design): a receipt-bound
        # current-source row mirrors the authority exactly, NULL included, so a
        # value the authority no longer declares cannot survive as stale
        # registry state.  Historical rows keep COALESCE in ``upsert_recording``.
        updates = {field: context.get(field) for field in optional_fields}
        updates.update(
            recording_path=canonical_recording_path,
            camera_id=camera_id,
            updated_utc=utc_now(),
        )
        assignments = ", ".join(f"{field} = ?" for field in updates)
        cursor = self.conn.execute(
            f"""
            UPDATE recordings SET {assignments}
            WHERE recording_id = ? AND session_uuid = ?;
            """,
            (*updates.values(), recording_id, session_uuid),
        )
        if cursor.rowcount != 1:
            raise RecordingIdentityAuthorityError(
                "current source recording metadata update lost its exact identity"
            )

    def _project_verified_current_source_metadata(
        self,
        root: Any,
        verified: VerifiedRecordingImport,
    ) -> None:
        """Project only metadata outside the verified identity/locator claim."""

        identity = verified.identity
        metadata = _CurrentSourceDatasetMetadata(
            dataset_id=identity.dataset_id,
            session_uuid=identity.session_uuid,
            recording_id=identity.recording_id,
            zarr_use="analysis",
            zarr_purpose="analysis",
            source_layout=normalize_attr(root.attrs.get("source_layout")),
            source_frame_index_path=normalize_attr(
                root.attrs.get("source_frame_index_path")
            ),
            source_recording_frame_index_path=normalize_attr(
                root.attrs.get("source_recording_frame_index_path")
            ),
            source_frame_index_schema=normalize_attr(
                root.attrs.get("source_frame_index_schema")
            ),
        )
        self._update_current_source_dataset_metadata(
            dataset_id=identity.dataset_id,
            recording_id=identity.recording_id,
            session_uuid=identity.session_uuid,
            zarr_path=identity.zarr_path,
            metadata=metadata,
        )
        self._refuse_class_other_than_the_verified_import(verified)
        self._project_nonidentity_from_root(
            root,
            identity.zarr_path,
            dataset_id=identity.dataset_id,
            metadata=metadata,
            recording_id=identity.recording_id,
            zarr_use="analysis",
            authoritative_current_source=True,
            verified_camera_id=verified.acquisition_frame.record.camera_id,
        )

    def _refuse_class_other_than_the_verified_import(
        self, verified: VerifiedRecordingImport
    ) -> None:
        """Stop a sync whose row holds another class than its verified import.

        The import's class is read from its bound claim and its receipt
        (``import_intake_class``); the row's class was written at
        registration. They can differ only if the row was changed behind the
        authority, and then nothing more is written for the recording.
        """

        evidence = _load_stored_evidence(
            self.conn, verified.identity.evidence_digest, required=True
        )
        assert evidence is not None
        verified_class = import_intake_class(evidence, verified.receipt)
        row = self.conn.execute(
            f"SELECT {INTAKE_CLASS_COLUMN} FROM recordings WHERE recording_id = ?;",
            (verified.identity.recording_id,),
        ).fetchone()
        stored_class = None if row is None else normalize_attr(row[0])
        if stored_class != verified_class:
            raise RecordingIdentityAuthorityError(
                f"recordings.intake_class of {verified.identity.recording_id} is "
                f"{stored_class!r} and its verified import is of class {verified_class!r}; "
                "the class is written once at registration and a sync never changes it"
            )

    @staticmethod
    def declared_intake_class_context(
        root_attrs: Mapping[str, Any], extracted: dict[str, Any]
    ) -> dict[str, Any]:
        """Finish what ``registry.db._extract_recording_context`` returns for a root.

        A root without an ``intake_class`` attribute returns ``extracted``
        unchanged: exactly what it returned before the class existed. A root
        that carries the attribute also returns it, under the same name, read
        from the root alone (never from the session context or the manifest);
        the mirror of a receipt-bound row compares it with the row. For a
        root that declares the external class every field outside
        ``EXTERNAL_RECORDING_CONTEXT_FIELDS`` is returned as None: the
        producer did not record it, so a value found in an attribute, the
        session context or the manifest is not a fact of the recording.
        """

        declared = normalize_attr(root_attrs.get(INTAKE_CLASS_ATTR))
        if declared is None:
            return extracted
        extracted = {**extracted, INTAKE_CLASS_COLUMN: str(declared)}
        if declared == INTAKE_CLASS_EXTERNAL:
            return {
                field: (value if field in EXTERNAL_RECORDING_CONTEXT_FIELDS else None)
                for field, value in extracted.items()
            }
        return extracted

    @staticmethod
    def without_intake_class(recording_context: Mapping[str, Any]) -> dict[str, Any]:
        """The extracted context for ``upsert_recording``, which never writes the class.

        Only a verified import writes ``intake_class``, when it creates the row.
        """

        return {
            field: value
            for field, value in recording_context.items()
            if field != INTAKE_CLASS_COLUMN
        }

    def _external_projection(
        self,
        root: Any,
        recording_id: str | None,
        acquisition: Mapping[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        """Whether a store is projected as an external recording's, and its acquisition.

        True if and only if the store names a recording whose ``recordings``
        row holds the external class (one indexed read, NULL for every sealed
        recording). The row's class was written once, by the verified import
        that created the row; a root attribute never decides it. A root that
        declares the external class while the row does not hold it, or while
        there is no row, is refused: projecting it would empty the protocol,
        subject, session context, camera settings and fish resolutions of a
        recording that is not external (a derived store of a lab recording,
        or a recording registered before identities existed). The other
        Orange records no protocol, no subject, no session context, no camera
        settings and no dish (design section 3). A value for one of them found in such a store was written
        after intake and is not projected: the caller in ``registry.db``
        reads no protocol, no subject snapshot, no session context and no
        fish resolution when this returns True, and the acquisition mapping
        returned here has every field of
        ``EXTERNAL_UNRECORDED_ACQUISITION_FIELDS`` set to None. A later
        declaration needs its own path through intake.
        """

        declared = normalize_attr(root.attrs.get(INTAKE_CLASS_ATTR)) == INTAKE_CLASS_EXTERNAL
        row = None
        if recording_id is not None:
            row = self.conn.execute(
                f"SELECT {INTAKE_CLASS_COLUMN} FROM recordings WHERE recording_id = ?;",
                (recording_id,),
            ).fetchone()
        stored_class = None if row is None else normalize_attr(row[0])
        external = stored_class == INTAKE_CLASS_EXTERNAL
        if declared and not external:
            found = (
                "it names no registered recording"
                if row is None
                else f"recordings.{INTAKE_CLASS_COLUMN} of {recording_id} is {stored_class!r}"
            )
            raise RecordingIdentityAuthorityError(
                f"the store root states {INTAKE_CLASS_ATTR}={INTAKE_CLASS_EXTERNAL!r} but "
                f"{found}; a recording is external only when its verified import "
                "registered it as external (register-external), so nothing of this "
                "store is projected"
            )
        if not external:
            return False, dict(acquisition)
        return True, {**acquisition, **dict.fromkeys(EXTERNAL_UNRECORDED_ACQUISITION_FIELDS)}

    def finalize_current_source_import(
        self,
        *,
        zarr_path: Path,
        receipt: object,
        decided_by: str,
    ) -> VerifiedRecordingImport:
        """Bind one newly minted receipt and project its non-identity metadata."""

        if receipt is None:
            raise RecordingIdentityAuthorityError(
                "current source finalization requires the exact in-memory "
                "import receipt"
            )
        resolved_path = Path(zarr_path).expanduser().resolve()
        root = open_zarr_group_non_consolidated(resolved_path, mode="r")
        with self._transaction_context():
            projected = self.project_regular_source_recording_identity(
                zarr_path=resolved_path,
                import_receipt=receipt,
                decided_by=decided_by,
            )
            verified = self.read_verified_recording_import(projected.dataset_id)
            self._project_verified_current_source_metadata(root, verified)
            return self.read_verified_recording_import(projected.dataset_id)

    def synchronize_recording_import(
        self,
        *,
        zarr_path: Path,
        receipt: object | None,
        decided_by: str,
    ) -> str:
        """Dispatch one artifact through its sole supported registry boundary."""

        profile = load_source_recording_identity_profile(zarr_path)
        if profile == SOURCE_RECORDING_IDENTITY_PROFILE:
            verified = (
                self.refresh_bound_current_source_import(zarr_path=zarr_path)
                if receipt is None
                else self.finalize_current_source_import(
                    zarr_path=zarr_path,
                    receipt=receipt,
                    decided_by=decided_by,
                )
            )
            return verified.identity.dataset_id
        if receipt is not None:
            raise RecordingIdentityAuthorityError(
                "an import receipt cannot be applied to an unprofiled artifact"
            )
        dataset_id = self.scan_zarr(zarr_path)
        if dataset_id is None:
            raise RecordingIdentityAuthorityError(
                "registry synchronization found no dataset at the target"
            )
        return str(dataset_id)

    def resolve_recording_import_admission(
        self,
        *,
        dataset_id: str,
        zarr_path: Path,
    ) -> VerifiedRecordingImport | None:
        """Resolve current authority or the explicit unprofiled legacy state."""

        has_root_metadata = any(
            (zarr_path / name).is_file() for name in ("zarr.json", ".zgroup")
        )
        try:
            profile = (
                load_source_recording_identity_profile(zarr_path)
                if has_root_metadata
                else None
            )
        except SourceRecordingIdentityError as exc:
            raise RecordingIdentityAuthorityError(
                "current-profile source evidence is invalid and requires "
                "receipt-bound finalization before registry maintenance"
            ) from exc
        binding = self.conn.execute(
            """
            SELECT 1 FROM recording_import_receipt_bindings
            WHERE dataset_id = ? LIMIT 1;
            """,
            (dataset_id,),
        ).fetchone()
        if profile == SOURCE_RECORDING_IDENTITY_PROFILE and binding is None:
            raise RecordingIdentityAuthorityError(
                "profiled current source recordings require receipt-bound "
                "finalization before registry maintenance"
            )
        return (
            self.read_verified_recording_import(dataset_id)
            if binding is not None
            else None
        )

    def refresh_bound_current_source_import(
        self,
        *,
        zarr_path: Path,
    ) -> VerifiedRecordingImport:
        """Refresh metadata using only the receipt already bound in SQLite."""

        resolved_path = Path(zarr_path).expanduser().resolve()
        root = open_zarr_group_non_consolidated(resolved_path, mode="r")
        with self._transaction_context():
            verified = self.read_verified_recording_import_by_path(resolved_path)
            self._project_verified_current_source_metadata(root, verified)
            return self.read_verified_recording_import(verified.identity.dataset_id)

    def read_verified_recording_import_by_path(
        self,
        zarr_path: Path,
    ) -> VerifiedRecordingImport:
        """Read the one receipt-bound current import at an immutable locator."""

        resolved_path = Path(zarr_path).expanduser().resolve()
        rows = self.conn.execute(
            """
            SELECT d.dataset_id
            FROM datasets d
            INNER JOIN recording_import_receipt_bindings b
                ON b.dataset_id = d.dataset_id
            WHERE d.zarr_path = ? AND d.path_hash = ?
            ORDER BY d.dataset_id;
            """,
            (
                str(resolved_path),
                canonical_dataset_path_hash(resolved_path),
            ),
        ).fetchall()
        if not rows:
            raise RecordingImportBindingNotFound(
                "no receipt-bound current source import exists at the canonical locator"
            )
        if len(rows) != 1:
            raise RecordingIdentityAuthorityError(
                "current source operation found multiple receipt-bound datasets "
                "at one canonical locator"
            )
        verified = self.read_verified_recording_import(str(rows[0]["dataset_id"]))
        if verified.identity.zarr_path != resolved_path:
            raise RecordingIdentityAuthorityError(
                "receipt-bound dataset locator differs from the operation target"
            )
        return verified

    def _profile_context_fallbacks(self, dataset_id: str) -> dict[str, Any]:
        """Resolve recording/zarr_use/genotype/dpf fallbacks for extractors."""

        row = self.conn.execute(
            """
            SELECT
                d.recording_id AS recording_id,
                d.zarr_use AS zarr_use,
                p.genotype AS genotype,
                p.dpf_at_acquisition AS dpf_at_acquisition
            FROM datasets d
            LEFT JOIN provenance p ON p.dataset_id = d.dataset_id
            WHERE d.dataset_id = ?
            LIMIT 1;
            """,
            (str(dataset_id),),
        ).fetchone()
        if row is None:
            return {
                "recording_id": None,
                "zarr_use": None,
                "genotype": None,
                "dpf_at_acquisition": None,
            }
        dpf_raw = row["dpf_at_acquisition"]
        try:
            dpf = int(dpf_raw) if dpf_raw is not None else None
        except (TypeError, ValueError):
            dpf = None
        return {
            "recording_id": normalize_attr(row["recording_id"]),
            "zarr_use": normalize_attr(row["zarr_use"]),
            "genotype": normalize_attr(row["genotype"]),
            "dpf_at_acquisition": dpf,
        }

    def project_regular_source_recording_identity(
        self,
        *,
        zarr_path: Path,
        decided_by: str,
        import_receipt: object,
        decided_at_utc: str | None = None,
    ) -> RecordingIdentityProjectionResult:
        """Project exact source agreement and bind its import receipt."""

        resolved_path = _resolve_regular_source_target(zarr_path)
        evidence = _collect_regular_source_recording_claim(resolved_path)
        source_identity = evidence.identity
        recording_id = source_identity.recording_id
        session_uuid = source_identity.session_uuid

        actor = _exact_text(decided_by, field="decided_by")
        decided_at = _exact_timestamp(decided_at_utc)
        path_hash = canonical_dataset_path_hash(resolved_path)
        recording_path = recording_directory_for_source_target(resolved_path).resolve()
        evidence_json = _evidence_json(evidence)
        receipt_sha256 = _verify_import_receipt(
            resolved_path=resolved_path,
            evidence=evidence,
            receipt=import_receipt,
        )
        # The class this registration writes. It is read from the claim and
        # the receipt, never from a root attribute: 'external_unsealed_v1'
        # for an external import, NULL for a sealed one.
        intake_class = import_intake_class(evidence, import_receipt)

        registry_schema_version = _schema_ready(self.conn)
        assert_temp_store_registration_allowed(
            registry_path=self.path,
            store_path=resolved_path,
            recording_id=recording_id,
            zarr_use="analysis",
        )

        with self._transaction_context():
            with _savepoint(self.conn):
                try:
                    locked_evidence = _collect_regular_source_recording_claim(
                        resolved_path
                    )
                except RecordingIdentityAuthorityError as exc:
                    raise RecordingIdentityProjectionConflict(
                        "source-recording identity changed before projection"
                    ) from exc
                if locked_evidence != evidence:
                    raise RecordingIdentityProjectionConflict(
                        "source-recording identity changed before projection"
                    )
                _verify_live_import_receipt(
                    resolved_path=resolved_path,
                    evidence=locked_evidence,
                    receipt=import_receipt,
                    require_current_producer_code=True,
                    # An external recording gets a registry row only after its
                    # files and its clock were checked here, with the external
                    # loader. A sealed import is verified as before.
                    verify_current_surfaces=intake_class == INTAKE_CLASS_EXTERNAL,
                )
                path_rows = self.conn.execute(
                    """
                    SELECT dataset_id FROM datasets
                    WHERE zarr_path = ? OR path_hash = ?
                    ORDER BY dataset_id;
                    """,
                    (str(resolved_path), path_hash),
                ).fetchall()
                if len(path_rows) > 1:
                    raise RecordingIdentityProjectionConflict(
                        "target path is already registered under multiple dataset IDs: "
                        + ", ".join(str(row["dataset_id"]) for row in path_rows)
                    )
                if path_rows:
                    # Dataset IDs are stable.  An exact existing locator wins only
                    # for preserving that row; its identity still goes through all
                    # conflict checks below.
                    dataset_id = str(path_rows[0]["dataset_id"])
                else:
                    dataset_id = self._resolve_effective_dataset_id(
                        base_dataset_id=session_uuid,
                        session_uuid=session_uuid,
                        zarr_path=resolved_path,
                    )
                dataset_id = _exact_text(dataset_id, field="effective dataset_id")

                recording = self.conn.execute(
                    "SELECT * FROM recordings WHERE recording_id = ?;",
                    (recording_id,),
                ).fetchone()
                dataset = self.conn.execute(
                    "SELECT * FROM datasets WHERE dataset_id = ?;",
                    (dataset_id,),
                ).fetchone()
                _preflight_recording(
                    recording,
                    session_uuid=session_uuid,
                    camera_id=source_identity.camera_id,
                    recording_path=recording_path,
                )
                _preflight_dataset(
                    dataset,
                    recording_id=recording_id,
                    session_uuid=session_uuid,
                    zarr_path=resolved_path,
                    path_hash=path_hash,
                )
                current = _authority_state(
                    self.conn,
                    recording_id=recording_id,
                    session_uuid=session_uuid,
                )
                binding = self.conn.execute(
                    "SELECT * FROM dataset_recording_identity_current WHERE dataset_id = ?;",
                    (dataset_id,),
                ).fetchone()
                current_scope = (
                    str(current["identity_scope_id"]) if current is not None else None
                )
                current_snapshot = (
                    str(current["identity_snapshot_id"]) if current is not None else None
                )
                current_revision = (
                    int(current["identity_revision"]) if current is not None else None
                )
                if current_scope is not None:
                    other_source_bindings = self.conn.execute(
                        """
                        SELECT d.dataset_id, d.zarr_path
                        FROM dataset_recording_identity_current b
                        INNER JOIN datasets d ON d.dataset_id = b.dataset_id
                        WHERE b.identity_scope_id = ? AND b.dataset_id != ?
                        ORDER BY d.dataset_id;
                        """,
                        (current_scope, dataset_id),
                    ).fetchall()
                    if other_source_bindings:
                        bound = ", ".join(
                            f"{row['dataset_id']}@{row['zarr_path']}"
                            for row in other_source_bindings
                        )
                        raise RecordingIdentityProjectionConflict(
                            "current source identity is already bound to an "
                            f"immutable locator: {bound}"
                        )
                _preflight_binding(
                    self.conn,
                    binding,
                    scope_id=current_scope,
                    recording_id=recording_id,
                    session_uuid=session_uuid,
                    snapshot_id=current_snapshot,
                    revision=current_revision,
                )
                _preflight_evidence(self.conn, evidence, evidence_json)
                _refuse_frame_table_registered_elsewhere(self.conn, evidence)
                _preflight_intake_class(
                    recording,
                    recording_id=recording_id,
                    intake_class=intake_class,
                )

                scope_id = current_scope or str(uuid4())
                snapshot_id = current_snapshot or str(uuid4())
                revision = current_revision or 1
                receipt_bound = _preflight_receipt_binding(
                    self.conn,
                    receipt_sha256=receipt_sha256,
                    dataset_id=dataset_id,
                    identity_scope_id=scope_id,
                    identity_snapshot_id=snapshot_id,
                )

                self.conn.execute(
                    """
                    INSERT INTO recording_identity_evidence(
                        evidence_digest, schema_id, evidence_json
                    )
                    SELECT ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1 FROM recording_identity_evidence
                        WHERE evidence_digest = ?
                    );
                    """,
                    (
                        evidence.claim_sha256,
                        SOURCE_RECORDING_IDENTITY_CLAIM_SCHEMA_ID,
                        evidence_json,
                        evidence.claim_sha256,
                    ),
                )
                if recording is None:
                    # The one place a class is written: once the identity
                    # pointer below exists, the immutability trigger refuses
                    # to add one. NULL for a sealed import.
                    self.conn.execute(
                        """
                        INSERT INTO recordings(
                            recording_id, session_uuid, recording_path, camera_id,
                            created_utc, updated_utc, intake_class
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            recording_id,
                            session_uuid,
                            str(recording_path),
                            source_identity.camera_id,
                            decided_at,
                            decided_at,
                            intake_class,
                        ),
                    )
                else:
                    self.conn.execute(
                        """
                        UPDATE recordings
                        SET session_uuid = COALESCE(session_uuid, ?),
                            recording_path = COALESCE(recording_path, ?),
                            camera_id = COALESCE(camera_id, ?),
                            updated_utc = ?
                        WHERE recording_id = ?;
                        """,
                        (
                            session_uuid,
                            str(recording_path),
                            source_identity.camera_id,
                            decided_at,
                            recording_id,
                        ),
                    )

                if dataset is None:
                    self.conn.execute(
                        """
                        INSERT INTO datasets(
                            dataset_id, session_uuid, zarr_path, recording_id,
                            path_hash
                        ) VALUES (?, ?, ?, ?, ?);
                        """,
                        (
                            dataset_id,
                            session_uuid,
                            str(resolved_path),
                            recording_id,
                            path_hash,
                        ),
                    )
                else:
                    self.conn.execute(
                        """
                        UPDATE datasets
                        SET session_uuid = ?, recording_id = ?
                        WHERE dataset_id = ?;
                        """,
                        (
                            session_uuid,
                            recording_id,
                            dataset_id,
                        ),
                    )

                if current is None:
                    self.conn.execute(
                        """
                        INSERT INTO recording_identity_revisions(
                            identity_snapshot_id, identity_scope_id,
                            recording_id, session_uuid, identity_revision,
                            supersedes_identity_snapshot_id, schema_id,
                            revision_kind, decided_by, decided_at_utc,
                            correction_reason, evidence_digest,
                            initiating_dataset_id, registry_schema_version
                        ) VALUES (?, ?, ?, ?, 1, NULL, ?, 'initial', ?, ?,
                                  NULL, ?, ?, ?);
                        """,
                        (
                            snapshot_id,
                            scope_id,
                            recording_id,
                            session_uuid,
                            IDENTITY_REVISION_SCHEMA_ID,
                            actor,
                            decided_at,
                            evidence.claim_sha256,
                            dataset_id,
                            registry_schema_version,
                        ),
                    )
                    self.conn.execute(
                        """
                        INSERT INTO recording_identity_current(
                            identity_scope_id, recording_id, session_uuid,
                            identity_snapshot_id, identity_revision,
                            updated_at_utc
                        ) VALUES (?, ?, ?, ?, 1, ?);
                        """,
                        (
                            scope_id,
                            recording_id,
                            session_uuid,
                            snapshot_id,
                            decided_at,
                        ),
                    )

                if binding is None:
                    self.conn.execute(
                        """
                        INSERT INTO dataset_recording_identity_current(
                            dataset_id, identity_scope_id, recording_id,
                            session_uuid, identity_snapshot_id,
                            identity_revision, projected_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            dataset_id,
                            scope_id,
                            recording_id,
                            session_uuid,
                            snapshot_id,
                            revision,
                            decided_at,
                        ),
                    )
                if not receipt_bound:
                    self.conn.execute(
                        """
                        INSERT INTO recording_import_receipt_bindings(
                            receipt_sha256, dataset_id, identity_scope_id,
                            identity_snapshot_id, bound_by, bound_at_utc,
                            registry_schema_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            receipt_sha256,
                            dataset_id,
                            scope_id,
                            snapshot_id,
                            actor,
                            decided_at,
                            registry_schema_version,
                        ),
                    )
                disposition = (
                    "authority_created"
                    if current is None
                    else "dataset_bound"
                    if binding is None
                    else "exact_replay"
                )
                try:
                    final_evidence = _collect_regular_source_recording_claim(
                        resolved_path
                    )
                except RecordingIdentityAuthorityError as exc:
                    raise RecordingIdentityProjectionConflict(
                        "source-recording identity changed during projection"
                    ) from exc
                if final_evidence != evidence:
                    raise RecordingIdentityProjectionConflict(
                        "source-recording identity changed during projection"
                    )
                _verify_live_import_receipt(
                    resolved_path=resolved_path,
                    evidence=final_evidence,
                    receipt=import_receipt,
                    require_current_producer_code=True,
                )
                return RecordingIdentityProjectionResult(
                    dataset_id=dataset_id,
                    identity_scope_id=scope_id,
                    identity_snapshot_id=snapshot_id,
                    identity_revision=revision,
                    evidence_digest=evidence.claim_sha256,
                    receipt_sha256=receipt_sha256,
                    disposition=disposition,
                )

    def read_verified_recording_identity(
        self,
        dataset_id: str,
    ) -> VerifiedRecordingIdentity:
        """Verify the current registry chain against the dataset's live sources."""

        requested_id = _exact_text(dataset_id, field="dataset_id")
        _schema_ready(self.conn)
        row = self.conn.execute(
            """
            SELECT d.dataset_id, d.recording_id AS dataset_recording_id,
                   d.session_uuid AS dataset_session_uuid, d.zarr_path,
                   d.path_hash,
                   b.identity_scope_id, b.recording_id AS binding_recording_id,
                   b.session_uuid AS binding_session_uuid,
                   b.identity_snapshot_id, b.identity_revision,
                   c.recording_id AS current_recording_id,
                   c.session_uuid AS current_session_uuid,
                   r.recording_id AS revision_recording_id,
                   r.session_uuid AS revision_session_uuid,
                   recording.recording_path AS recording_path,
                   recording.camera_id AS recording_camera_id,
                   r.evidence_digest AS revision_evidence_digest
            FROM datasets d
            JOIN dataset_recording_identity_current b
              ON b.dataset_id = d.dataset_id
            JOIN recording_identity_current c
              ON c.identity_scope_id = b.identity_scope_id
             AND c.identity_snapshot_id = b.identity_snapshot_id
             AND c.identity_revision = b.identity_revision
            JOIN recordings recording
              ON recording.recording_id = c.recording_id
             AND recording.session_uuid = c.session_uuid
            JOIN recording_identity_revisions r
              ON r.identity_scope_id = c.identity_scope_id
             AND r.identity_snapshot_id = c.identity_snapshot_id
             AND r.identity_revision = c.identity_revision
            WHERE d.dataset_id = ?;
            """,
            (requested_id,),
        ).fetchone()
        if row is None:
            raise RecordingIdentityProjectionConflict(
                f"dataset has no complete recording identity binding: {requested_id}"
            )
        identities = {
            str(row[field])
            for field in (
                "dataset_recording_id",
                "binding_recording_id",
                "current_recording_id",
                "revision_recording_id",
            )
        }
        sessions = {
            str(row[field])
            for field in (
                "dataset_session_uuid",
                "binding_session_uuid",
                "current_session_uuid",
                "revision_session_uuid",
            )
        }
        if len(identities) != 1 or len(sessions) != 1:
            raise RecordingIdentityProjectionConflict(
                "recording identity registry projections disagree"
            )
        recording_id = identities.pop()
        session_uuid = sessions.pop()
        _validate_current_revision(self.conn, row)
        revision_evidence = _load_stored_evidence(
            self.conn,
            str(row["revision_evidence_digest"]),
            required=True,
        )
        assert revision_evidence is not None
        if (
            revision_evidence.identity.recording_id != recording_id
            or revision_evidence.identity.session_uuid != session_uuid
        ):
            raise RecordingIdentityProjectionConflict(
                "revision evidence resolves to different identity"
            )
        raw_path = row["zarr_path"]
        if type(raw_path) is not str or not raw_path:
            raise RecordingIdentityProjectionConflict(
                "bound dataset has no current Zarr locator"
            )
        resolved_path = _resolve_regular_source_target(Path(raw_path))
        if str(row["path_hash"] or "") != canonical_dataset_path_hash(resolved_path):
            raise RecordingIdentityProjectionConflict(
                "bound dataset path hash does not match its current locator"
            )
        live_evidence = _collect_regular_source_recording_claim(resolved_path)
        if live_evidence != revision_evidence:
            raise RecordingIdentityProjectionConflict(
                "live source-recording identity differs from its dataset binding"
            )
        expected_recording_path = str(
            recording_directory_for_source_target(resolved_path).resolve()
        )
        if (
            row["recording_camera_id"] != live_evidence.identity.camera_id
            or row["recording_path"] != expected_recording_path
        ):
            raise RecordingIdentityProjectionConflict(
                "recording context projection differs from the live source claim"
            )
        return VerifiedRecordingIdentity(
            dataset_id=requested_id,
            recording_id=recording_id,
            session_uuid=session_uuid,
            zarr_path=resolved_path,
            identity_scope_id=str(row["identity_scope_id"]),
            identity_snapshot_id=str(row["identity_snapshot_id"]),
            identity_revision=int(row["identity_revision"]),
            evidence_digest=str(row["revision_evidence_digest"]),
        )

    def read_verified_recording_import(
        self,
        dataset_id: str,
    ) -> VerifiedRecordingImport:
        """Read one current-import receipt and its live acquisition authority.

        This is deliberately separate from :meth:`read_verified_recording_identity`:
        ordinary identity consumers remain opt-in, while this stricter boundary
        admits only a receipt issued by the current importer and bound in the
        registry to the exact current identity snapshot.
        """

        identity = self.read_verified_recording_identity(dataset_id)
        try:
            rows = self.conn.execute(
                """
                SELECT receipt_sha256
                FROM recording_import_receipt_bindings
                WHERE dataset_id = ? AND identity_scope_id = ?
                  AND identity_snapshot_id = ?
                ORDER BY receipt_sha256;
                """,
                (
                    identity.dataset_id,
                    identity.identity_scope_id,
                    identity.identity_snapshot_id,
                ),
            ).fetchall()
        except sqlite3.Error as exc:
            raise RecordingIdentityAuthorityError(
                "recording import receipt bindings are unavailable"
            ) from exc
        if len(rows) != 1:
            raise RecordingIdentityProjectionConflict(
                "dataset current identity must have exactly one import receipt binding"
            )
        receipt_sha256 = str(rows[0]["receipt_sha256"])

        from fisheye.shared.recording_import_receipt import (
            RecordingImportReceipt,
            RecordingImportReceiptError,
            recording_import_receipt_path,
        )

        receipt_path = recording_import_receipt_path(
            identity.zarr_path,
            receipt_sha256,
        )
        try:
            receipt = RecordingImportReceipt.from_path(receipt_path)
        except RecordingImportReceiptError as exc:
            raise RecordingIdentityAuthorityError(
                "bound recording import receipt is missing or malformed"
            ) from exc
        if receipt.receipt_sha256 != receipt_sha256:
            raise RecordingIdentityProjectionConflict(
                "bound receipt digest does not match its registry binding"
            )
        binding_evidence = _load_stored_evidence(
            self.conn,
            identity.evidence_digest,
            required=True,
        )
        assert binding_evidence is not None
        try:
            _receipt_digest, ownership, frame, frame_path = (
                _verify_live_import_receipt(
                resolved_path=identity.zarr_path,
                evidence=binding_evidence,
                receipt=receipt,
            )
            )
        except RecordingIdentityAuthorityError:
            raise
        except Exception as exc:
            raise RecordingIdentityAuthorityError(
                "bound recording import receipt or acquisition authority is stale"
            ) from exc
        return VerifiedRecordingImport(
            identity=identity,
            receipt=receipt,
            receipt_path=receipt_path,
            acquisition_ownership=ownership,
            acquisition_frame=frame,
            acquisition_authority_path=frame_path,
        )


@dataclass
class _ReadOnlyRecordingIdentityReader(RegistryRecordingIdentityMixin):
    path: Path
    conn: sqlite3.Connection


def load_verified_registry_recording_import(
    *,
    registry_path: Path,
    zarr_path: Path,
) -> VerifiedRecordingImport:
    """Read existing receipt-bound admission without initializing a registry.

    The same owner/mixin reader verifies live identity, acquisition and receipt
    evidence. SQLite mode=ro prevents database creation or schema/projection
    writes; no generic Registry constructor or replacement admission SQL runs.
    """

    path = Path(registry_path).expanduser().resolve()
    if not path.is_file():
        raise RecordingIdentityAuthorityError(
            "read-only registry admission requires an existing database"
        )
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        # These are connection-local settings, not schema/database mutations.
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA query_only=ON")
        return _ReadOnlyRecordingIdentityReader(
            path, conn
        ).read_verified_recording_import_by_path(zarr_path)
    except sqlite3.Error as exc:
        raise RecordingIdentityAuthorityError(
            "read-only registry import admission could not be verified"
        ) from exc
    finally:
        if conn is not None:
            conn.close()


__all__ = [
    "IDENTITY_REVISION_SCHEMA_ID",
    "RecordingIdentityAuthorityError",
    "RecordingImportBindingNotFound",
    "RecordingIdentityProjectionConflict",
    "RecordingIdentityProjectionResult",
    "VerifiedRecordingIdentity",
    "VerifiedRecordingImport",
    "RegistryRecordingIdentityMixin",
    "canonical_dataset_path_hash",
    "collect_regular_source_recording_identity",
    "import_intake_class",
    "load_verified_recording_import_receipt",
    "load_verified_registry_recording_import",
    "recording_directory_for_source_target",
    "verify_external_recording_import",
]
