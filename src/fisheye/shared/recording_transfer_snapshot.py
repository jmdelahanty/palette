"""Palette's read-only Citrus transfer-v2 boundary and parent intake plans.

Protocol-specific reconstruction is adapted from Citrus's reference validator at
859a7972104a829e1cc603a614cd4cf79e5cda06 (scripts/recording_transfer_snapshot.py):
snapshot v2 with a producer-declared parent recording context (v1 or v2).
The exact external canonicalization, frame-map and finalization grammar is kept
here; Palette identity and JSON reading use their existing owners. This module
never copies payloads, submits jobs, publishes authority, or mints import receipts.
Transport verification and a parent plan are NOT scientific/media admission.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import csv
from dataclasses import dataclass
import datetime as dt
from functools import lru_cache
import hashlib
from importlib.resources import files as resource_files
import json
import logging
import os
import re
import stat
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

from fisheye.shared.source_recording_identity import (
    load_strict_json_object,
    recording_id_from_session_camera,
)

SNAPSHOT_SCHEMA = "citrus.recording_transfer_snapshot"
SNAPSHOT_VERSION = 2
CONSUMER_PROFILE = "parent_recording_intake_v2"
CONTEXT_SCHEMA = "citrus.parent_recording_context"
CONTEXT_FIELDS = (
    "schema_id", "schema_version", "recording_type", "recording_subtype",
    "behavior_mode", "recording_intent", "data_origin",
)
OBSERVATION_BINDING_DIR = "recording_observation_bindings"
OBSERVATION_FINALIZATION_PATH = f"{OBSERVATION_BINDING_DIR}/finalized_collection.json"
# Sealer 3.1.0 (agent-contracts citrus-recording-transfer-3.1): Citrus receipt
# v2 declares every per-session file Citrus writes under citrus/. Sealer 3.2.0:
# receipt v3 is v2 plus contract.subject_reference (the MetaZebrobot-confirmed
# subject Citrus recorded; agent-contracts citrus-orange subject_declaration_v1).
# It changes nothing on disk, so a v3 head seals exactly like a v2 head
# (snapshot v3, marker v4); the sealer checks subject_reference structurally
# and leaves its semantics to Citrus (writer) and Orange/Palette (readers).
# Sealer 3.3.0: receipt v4 is v3 with contract.subject_reference
# citrus.subject_reference v2 (subject identity v4; agent-contracts #105).
# Receipt v3 pairs only with reference v1 and receipt v4 only with v2. A head
# of v4 receipts seals like v2 and v3 heads (snapshot v3, marker v4); a
# collection whose revisions mix v3 and v4 receipts is refused, and a v4 head's
# earlier revisions must be v4 as well.
SNAPSHOT_VERSION_CITRUS_ARTIFACTS = 3  # head receipts all v2, all v3 or all v4
MARKER_SCHEMA_V4 = "citrus.transfer_completion_marker.v4"  # pairs with snapshot v3
MARKER_VERSION_V4 = 4
CITRUS_DIR = "citrus"
RECEIPT_VERSIONS = (1, 2, 3, 4)
RECEIPT_VERSIONS_CITRUS_ARTIFACTS = (2, 3, 4)
RECEIPT_KEYS = {"schema_id", "schema_version", "canonicalization", "receipt_id",
                "contract_sha256", "contract"}
RECEIPT_V2_CONTRACT_KEYS = {
    "schema_id", "schema_version", "request_id", "request_contract_sha256",
    "acceptance_id", "acceptance_contract_sha256", "observation_context_id",
    "finalized_at_utc", "citrus_experiment_id", "citrus_session_uuid", "target",
    "h5_artifact", "session_status", "runtime_geometry_contract_sha256",
    "protocol_semantic", "citrus_artifacts"}
RECEIPT_V3_CONTRACT_KEYS = RECEIPT_V2_CONTRACT_KEYS | {"subject_reference"}
RECEIPT_V4_CONTRACT_KEYS = RECEIPT_V3_CONTRACT_KEYS
RECEIPT_CONTRACT_KEYS = {2: RECEIPT_V2_CONTRACT_KEYS, 3: RECEIPT_V3_CONTRACT_KEYS,
                         4: RECEIPT_V4_CONTRACT_KEYS}
# citrus.subject_reference version each receipt version carries (strict pairing).
SUBJECT_REFERENCE_VERSION = {3: 1, 4: 2}
# citrus.subject_reference v1 (agent-contracts citrus-orange/; the receipt v3
# schema that embeds it is pinned by digest in the tests): key sets only, the
# schema's allOf conditionals are the readers' business.
SUBJECT_REFERENCE_SCHEMA = "citrus.subject_reference"
SUBJECT_REFERENCE_KEYS = {
    "schema_id", "schema_version", "dish_id", "lookup_status", "lookup_reason",
    "lookup_http_status", "queried_at_utc", "dish", "fish_status", "fish_reason", "fish",
    "subject_id", "subject_type", "subject_count", "zebrobot_version", "source"}
SUBJECT_REFERENCE_OBJECT_KEYS = {
    "dish": {"dish_id", "dish_uuid", "dish_revision", "dish_updated_at", "fish_count",
             "cross_id"},
    "fish": {"fish_id", "revision", "updated_at"},
    "zebrobot_version": {"base_url", "api_schema_version", "service_commit",
                         "service_commit_dirty", "consumer_schema_sha256", "http_status",
                         "error"}}
CITRUS_ROLE_ORDER = ("stimulus_video", "stimulus_video_container_finalization",
                     "update_timing", "process_diagnostic")
CITRUS_ROLE_SUFFIX = {"stimulus_video": ".mp4",
                      "stimulus_video_container_finalization": ".mp4.finalization.json",
                      "update_timing": "_update_timing.csv",
                      "process_diagnostic": "_threading_startup.json"}
CITRUS_ARTIFACT_KEYS = {"role", "relative_path", "size_bytes", "sha256"}
# Recordings made before Citrus wrote per-session diagnostics (rule 8).
PRE310_DIAGNOSTIC = re.compile(
    r"citrus/[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}Z"
    r"_threading_startup_[0-9]+\.json")
STIMULUS_FINALIZATION_SCHEMA = "citrus.stimulus_video_container_finalization"
STIMULUS_FINALIZATION_FACTS = {"schema_id", "schema_version", "status", "terminal",
                               "trailer_written", "output_closed",
                               "container_file_size_bytes"}
REVISION_REASON = "citrus_receipt_v2_upgrade"
REVISION_FIXED_CONTEXT_FIELDS = (
    "observation_context_id", "observation_identity_sha256", "observation_identity",
    "request", "acceptance", "citrus_h5", "status")
VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", ".h265", ".hevc")
MARKER_SCHEMA = "citrus.transfer_completion_marker.v2"
# Sealer >= 2.0.0 writes v3: v2 plus a provenance-only "sealer" record.
MARKER_SCHEMA_V3 = "citrus.transfer_completion_marker.v3"
# schema_id -> (schema_version, envelope schema definition). Sealer 3.1.0 writes
# v4 for snapshot v3 (declared Citrus artifacts); v2/v3 seal snapshot v2 only.
MARKER_SCHEMAS = {
    MARKER_SCHEMA: (2, "marker"),
    MARKER_SCHEMA_V3: (3, "marker_v3"),
    MARKER_SCHEMA_V4: (MARKER_VERSION_V4, "marker_v4"),
}
SNAPSHOT_DEFINITIONS = {SNAPSHOT_VERSION: "snapshot", SNAPSHOT_VERSION_CITRUS_ARTIFACTS: "snapshot_v3"}
CONTROL_DIR = "_citrus_transfer"
SNAPSHOT_PATH = f"{CONTROL_DIR}/snapshot.json"
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_CSV_LINE = 65536
MARKER_NAME = "_citrus_transfer_complete.json"
# Producer layouts that share parents[].clips[]; both are stored as clip collections.
TRANSFER_PARENT_LAYOUTS = ("rolling_clips", "single_video")


class TransferSnapshotError(ValueError):
    pass


# Citrus's transfer envelope grammar, byte-identical to citrus-recording-transfer
# 3.1.0 (JohnsonLabJanelia/pancake-plate tag recording-transfer-v3.1.0, 456d7fe;
# src/citrus_recording_transfer/schemas/; = agent-contracts
# citrus-recording-transfer-3.1). It is the 2.0.0-3.0.0 envelope (c12832b3…) with
# snapshot_v3 and marker_v4 added; every earlier definition is byte-identical.
ENVELOPE_SCHEMA_FILE = "recording_transfer_v2.schema.json"
ENVELOPE_SCHEMA_SHA256 = "4865374c44debc0067207053863b2520331b3decd4360520cb7175dc3f5ee6a0"


@lru_cache(maxsize=None)
def envelope_validator(definition: str | None = None):
    """The whole envelope schema, or (``"marker"``/``"snapshot"``) one of its definitions."""

    from jsonschema import Draft202012Validator, FormatChecker

    data = resource_files("fisheye.shared").joinpath("contracts").joinpath(ENVELOPE_SCHEMA_FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != ENVELOPE_SCHEMA_SHA256:
        raise TransferSnapshotError("packaged_contract_drift:" + ENVELOPE_SCHEMA_FILE)
    schema = json.loads(data)
    if definition is not None:
        schema = {key: value for key, value in schema.items() if key != "oneOf"}
        schema["$ref"] = f"#/$defs/{definition}"
    return Draft202012Validator(schema, format_checker=FormatChecker())


def require_envelope_schema(document: Any, definition: str) -> None:
    """The producer's own grammar (closed objects, constants, formats)."""

    from jsonschema.exceptions import best_match

    error = best_match(envelope_validator(definition).iter_errors(document))
    if error is not None:
        where = "/".join(str(part) for part in error.absolute_path) or "(root)"
        raise TransferSnapshotError(
            f"{definition} violates the transfer-v2 envelope schema at {where}: {error.message}"
        )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise TransferSnapshotError(message)


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def strict_json(path: Path) -> dict:
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and info.st_size <= MAX_JSON_BYTES,
        f"nonregular or oversized JSON: {path}",
    )
    return load_strict_json_object(path, max_bytes=MAX_JSON_BYTES)


def uint(value: Any, label: str, *, positive: bool = False) -> int:
    require(
        type(value) is int and (1 if positive else 0) <= value <= 2**64 - 1,
        f"invalid uint64 {label}",
    )
    return value


def identifier(value: Any, label: str) -> str:
    require(
        isinstance(value, str)
        and bool(value)
        and len(value) <= 1024
        and all(ord(c) >= 32 for c in value),
        f"invalid {label}",
    )
    return value


def normalized_path(value: Any) -> str:
    require(
        isinstance(value, str)
        and value
        and value != "."
        and "\\" not in value
        and all(ord(c) >= 32 for c in value),
        "invalid artifact path",
    )
    path = PurePosixPath(value)
    require(
        not path.is_absolute()
        and str(path) == value
        and all(p not in (".", "..") for p in path.parts),
        "non-normalized artifact path",
    )
    return value


def require_no_errors(
    record: dict, *, codes: tuple[str, ...] = (), messages: tuple[str, ...] = ()
) -> None:
    """Absent/null errors and integer zero/empty text are not failure evidence.

    Orange emits null for successful operations. Do not let success booleans
    override a present error, or Python's bool/int equality admit malformed codes.
    """
    for field in codes:
        value = record.get(field)
        require(
            value is None or (type(value) is int and value == 0),
            f"{field} contradicts successful finalization",
        )
    for field in messages:
        value = record.get(field)
        require(
            value is None or (type(value) is str and value == ""),
            f"{field} contradicts successful finalization",
        )


def require_clip_closure(
    clip: dict, session: str, *, final: bool, rolling: bool
) -> None:
    require(clip.get("drain_completed") is True, "clip not drained")
    # Native single_clip entries omit these redundant fields. Rolling entries
    # require them; when supplied in either layout they must agree with the parent.
    for field, expected in (
        ("session_id", session),
        ("status", "completed"),
        ("final_clip", final),
    ):
        if rolling or field in clip:
            require(
                type(clip.get(field)) is type(expected) and clip[field] == expected,
                f"clip {field} contradicts parent/final closure",
            )
    if rolling or "rollover" in clip:
        rollover = clip.get("rollover")
        require(
            isinstance(rollover, dict) and rollover.get("pending_next_clip") is False,
            "clip rollover is pending or invalid",
        )


def source_relative(root: Path, value: Any, declared_root: str) -> str:
    identifier(value, "source path")
    path = Path(value)
    if path.is_absolute():
        # Preserve historical manifest bytes while materializing portable refs.
        # Only the explicitly declared original recording root may be rebased.
        require(
            bool(declared_root) and Path(declared_root).is_absolute(),
            "absolute source reference lacks a declared recording root",
        )
        try:
            path = path.relative_to(declared_root)
        except ValueError as error:
            raise TransferSnapshotError(
                "source reference escapes declared recording root"
            ) from error
    rel = normalized_path(path.as_posix())
    require((root / rel).is_file(), f"missing artifact: {rel}")
    require(
        not any(
            (root / Path(*Path(rel).parts[:i])).is_symlink()
            for i in range(1, len(Path(rel).parts) + 1)
        ),
        f"symlink artifact: {rel}",
    )
    return rel


def _stat_signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """The identity a verified digest is bound to: device, inode, size, mtime, ctime."""

    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _DigestMemo:
    """Digests this process already computed, each bound to a stat signature.

    Verify-once within one intake job (the 2026-10-07 "option A" decision: one
    independent Palette hash of every byte at arrival, stat identity after
    that). An entry is keyed by (device, inode), so a hard-linked copy shares
    the staged file's digest, and it is reused only while the file's size,
    mtime and ctime are the ones recorded when its bytes were read. A ctime
    cannot be set from user space, so any rewrite, truncation, replacement,
    permission change or new hard link invalidates the entry and the file is
    read again in full. The one exception is a link, unlink or mode change
    this process made itself and observed on both sides (:meth:`carry`).
    Nothing is persisted: a new process starts empty.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[int, int], tuple[tuple[int, int, int, int, int], str]] = {}
        self.hits = 0
        self.misses = 0
        self.unsettled = 0
        # Which files were unsettled, how old they were and a few examples,
        # so a job's status explains its ``unsettled`` count.
        self._unsettled_files: set[tuple[int, int]] = set()
        self._unsettled_age_ns: tuple[int, int] | None = None
        self.unsettled_sample: list[dict[str, Any]] = []
        # Validated frame maps (``frame_map`` without a row callback), keyed by
        # (device, inode, kind, previous, crop_offset) under the same rules.
        self._frame_maps: dict[tuple, tuple[tuple[int, int, int, int, int], dict]] = {}
        self.frame_map_hits = 0
        self.frame_map_misses = 0
        self.frame_map_unsettled = 0
        # Pauses taken by :func:`wait_until_settled`, in seconds.
        self.settle_waits: list[dict[str, Any]] = []
        # Entries carried across this process's own link/unlink/chmod, and
        # the memoized entries that could not be carried because the inode
        # had changed in a way this process did not make.
        self.carried = 0
        self.not_carried = 0

    def note_settle_wait(self, seconds: float, label: str) -> None:
        with self._lock:
            self.settle_waits.append({"label": label, "waited_s": seconds})

    def _note_unsettled(self, info: os.stat_result, label: str) -> int:
        """Count an entry that was not kept; return its age in nanoseconds."""

        age = _now_ns() - info.st_ctime_ns
        self._unsettled_files.add((info.st_dev, info.st_ino))
        low, high = self._unsettled_age_ns or (age, age)
        self._unsettled_age_ns = (min(low, age), max(high, age))
        if len(self.unsettled_sample) < UNSETTLED_SAMPLE_SIZE:
            self.unsettled_sample.append({"path": label, "age_s": age / 10**9})
        _log.debug("not memoized, unsettled (ctime %.3f s ago): %s", age / 10**9, label)
        return age

    def report(self) -> dict[str, Any]:
        """The counters for a job status; ``hits``/``misses``/``unsettled`` first."""

        with self._lock:
            ages = self._unsettled_age_ns
            return {
                "hits": self.hits,
                "misses": self.misses,
                "unsettled": self.unsettled,
                "unsettled_files": len(self._unsettled_files),
                "unsettled_age_s": (
                    None if ages is None else {"min": ages[0] / 10**9, "max": ages[1] / 10**9}
                ),
                "unsettled_sample": list(self.unsettled_sample),
                "frame_maps": {
                    "hits": self.frame_map_hits,
                    "misses": self.frame_map_misses,
                    "unsettled": self.frame_map_unsettled,
                },
                "settle_wait_s": sum(wait["waited_s"] for wait in self.settle_waits),
                "settle_waits": list(self.settle_waits),
                "carried": self.carried,
                "not_carried": self.not_carried,
            }

    def carry(self, before: os.stat_result, after: os.stat_result, label: str = "") -> bool:
        """Carry an inode's entries across this process's own link, unlink or chmod.

        Linking or unlinking a name and changing the mode move an inode's
        ctime (and its link count or mode) but never its bytes. ``before`` is
        the stat taken right after the file was verified and immediately
        before the operation; ``after`` is the stat of the same inode right
        after it. When ``before`` is exactly the signature the digest (and any
        frame maps) are bound to, and ``after`` is the same inode with the same
        size and mtime, the entries are rebound to ``after``, so the checks that
        follow are hits instead of full reads. Anything else leaves the
        entries alone and the next pass reads the file again.

        Residual trust: a rewrite of the inode between ``before`` and the
        operation that also restores the mtime would be carried. That needs
        write permission on the staged file and a race within the gap, the
        same adversary the settle window already concedes for a same-tick
        rewrite; it is not caught by this method, where a full read after the
        operation would have caught it.
        """

        key = (before.st_dev, before.st_ino)
        same_inode = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )
        signature = _stat_signature(before)
        rebound = _stat_signature(after)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                # Nothing to carry: the file was never memoized (attested by
                # the sealer, or unsettled when it was read).
                return False
            if entry[0] != signature or not same_inode:
                self.not_carried += 1
                _log.debug("digest not carried across own operation: %s", label)
                return False
            self._entries[key] = (rebound, entry[1])
            for frame_key, (bound, mapping) in list(self._frame_maps.items()):
                if frame_key[:2] == key and bound == signature:
                    self._frame_maps[frame_key] = (rebound, mapping)
            self.carried += 1
            return True

    def lookup_frame_map(self, info: os.stat_result, key: tuple) -> dict | None:
        signature = _stat_signature(info)
        with self._lock:
            entry = self._frame_maps.get(signature[:2] + key)
            if entry is not None and entry[0] == signature:
                self.frame_map_hits += 1
                return entry[1]
            self.frame_map_misses += 1
            return None

    def record_frame_map(
        self, info: os.stat_result, key: tuple, mapping: dict, label: str
    ) -> None:
        if not _settled(info):
            with self._lock:
                self.frame_map_unsettled += 1
                self._note_unsettled(info, label)
            return
        signature = _stat_signature(info)
        with self._lock:
            self._frame_maps[signature[:2] + key] = (signature, copy.deepcopy(mapping))

    def lookup(self, info: os.stat_result) -> str | None:
        signature = _stat_signature(info)
        with self._lock:
            entry = self._entries.get(signature[:2])
            if entry is not None and entry[0] == signature:
                self.hits += 1
                return entry[1]
            self.misses += 1
            return None

    def record(self, info: os.stat_result, sha256: str, label: str = "") -> None:
        # Filesystem timestamps tick coarsely (milliseconds). A file whose
        # ctime is still within the settle window of now could be rewritten in
        # the same tick with an unchanged signature, so its digest is not kept;
        # a later pass hashes it again and records it once it has settled.
        if not _settled(info):
            with self._lock:
                self.unsettled += 1
                self._note_unsettled(info, label)
            return
        signature = _stat_signature(info)
        with self._lock:
            self._entries[signature[:2]] = (signature, sha256)


# A file modified in the last few seconds is hashed again on the next pass; a
# generous window also covers NFS server/client clock offsets.
DIGEST_MEMO_SETTLE_NS = 5 * 10**9
# How many unsettled entries a memo describes by path and age in its report.
UNSETTLED_SAMPLE_SIZE = 16


def _now_ns() -> int:
    return time.time_ns()


def _settled(info: os.stat_result) -> bool:
    return _now_ns() - info.st_ctime_ns >= DIGEST_MEMO_SETTLE_NS


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def wait_until_settled(newest_ctime_ns: int, label: str = "") -> float:
    """Pause until a file whose ctime is ``newest_ctime_ns`` has left the settle window.

    Hard-linking a staged file into its parent directory moves the inode's
    ctime, so every verification pass that follows within the settle window
    hashes the file again and keeps nothing (``unsettled``). One bounded pause
    after the last link, before the first of those passes, lets the pass that
    follows record every digest. Outside a :func:`digest_memo` block nothing
    would be kept anyway, so nothing is waited for. Returns the seconds waited,
    at most ``DIGEST_MEMO_SETTLE_NS``.
    """

    memo = active_digest_memo()
    if memo is None:
        return 0.0
    remaining = DIGEST_MEMO_SETTLE_NS - (_now_ns() - int(newest_ctime_ns))
    if remaining <= 0:
        return 0.0
    seconds = min(remaining, DIGEST_MEMO_SETTLE_NS) / 10**9
    _log.debug("waiting %.3f s for linked files to settle: %s", seconds, label)
    _sleep(seconds)
    memo.note_settle_wait(seconds, label)
    return seconds


_log = logging.getLogger(__name__)
_digest_memo_state = threading.local()


def carry_digest(before: os.stat_result, after: os.stat_result, label: str = "") -> bool:
    """:meth:`_DigestMemo.carry` on the active memo; ``False`` outside one."""

    memo = active_digest_memo()
    return memo is not None and memo.carry(before, after, label)


def active_digest_memo() -> _DigestMemo | None:
    """The memo of the enclosing :func:`digest_memo` block, if any."""

    return getattr(_digest_memo_state, "memo", None)


@contextmanager
def digest_memo() -> Iterator[_DigestMemo]:
    """Hash each unchanged file once for the block; stat identity afterwards.

    Opt-in and bounded to the block: every :func:`file_ref` outside it reads
    the file's bytes as before. Threads started inside the block must enter
    :func:`digest_memo_shared` with this memo to take part in it.
    """

    previous = active_digest_memo()
    memo = _DigestMemo()
    _digest_memo_state.memo = memo
    try:
        yield memo
    finally:
        _digest_memo_state.memo = previous


@contextmanager
def digest_memo_shared(memo: _DigestMemo | None) -> Iterator[None]:
    """Join an existing memo from another thread (``None`` joins nothing)."""

    previous = active_digest_memo()
    _digest_memo_state.memo = memo
    try:
        yield
    finally:
        _digest_memo_state.memo = previous


def _sha256_of_regular_file(path: Path, relative: str, before: os.stat_result) -> tuple[str, os.stat_result]:
    """Read every byte of ``path``; refuse if the file moved under the read."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        require(
            os.fstat(stream.fileno()).st_ino == before.st_ino,
            "artifact replaced during open",
        )
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
        opened = os.fstat(stream.fileno())
    after = path.lstat()
    require(
        _stat_signature(before) == _stat_signature(opened) == _stat_signature(after),
        f"artifact mutated while hashing: {relative}",
    )
    return digest.hexdigest(), after


def file_ref(root: Path, relative: str) -> dict:
    normalized_path(relative)
    path = root / relative
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode), f"not a regular artifact: {relative}")
    memo = active_digest_memo()
    if memo is not None:
        known = memo.lookup(before)
        if known is not None:
            return {"path": relative, "size_bytes": before.st_size, "sha256": known}
    sha256, after = _sha256_of_regular_file(path, relative, before)
    if memo is not None:
        memo.record(after, sha256, relative)
    return {"path": relative, "size_bytes": after.st_size, "sha256": sha256}


# Video and H5 files at least this large take their sha256 from the sealed
# snapshot when the Citrus sealer attests the destination (see
# sealer_attested_inventory). Every other file, including each JSON, CSV and
# JSONL document Palette parses, is always hashed here.
SEALER_ATTESTED_MIN_BYTES = 16 * 1024 * 1024
SEALER_ATTESTED_SUFFIXES = frozenset(
    {".mp4", ".mkv", ".avi", ".h265", ".hevc", ".h5", ".hdf5"}
)
SEALER_VERIFICATION = "sha256_all_inventory_bytes"


def _attested_file_ref(
    root: Path, relative: str, sealed: dict, marker_mtime_ns: int
) -> dict:
    """Stat-only reference that reuses the sealer's digest for a large file.

    The sealer hashed this exact destination file before writing the marker.
    Here it must still be a regular file of the sealed size that was last
    modified no later than the marker was written.
    """

    normalized_path(relative)
    info = (root / relative).lstat()
    require(stat.S_ISREG(info.st_mode), f"not a regular artifact: {relative}")
    require(
        info.st_size == sealed["size_bytes"],
        f"artifact size differs from the sealed snapshot: {relative}",
    )
    require(
        info.st_mtime_ns <= marker_mtime_ns,
        f"artifact modified after the delivery was sealed: {relative}",
    )
    return {"path": relative, "size_bytes": info.st_size, "sha256": sealed["sha256"]}


def _sha256_prefixed(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _canonical_contract_sha256(value: Any) -> str:
    return _sha256_prefixed(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )


def parent_contexts(manifest: dict, cameras: list[str]) -> dict:
    """Producer-declared context per camera parent, copied exactly.

    Context v2 makes ``recording_subtype`` optional: omission means "not
    specified" and stays absent. Media or H5 presence never implies intent.
    """
    contexts = manifest.get("recording_contexts")
    require(
        type(contexts) is dict and set(contexts) == set(cameras),
        "recording_contexts must declare exactly every camera parent",
    )
    fields = set(CONTEXT_FIELDS)
    for context in contexts.values():
        require(
            type(context) is dict
            and set(context) <= fields
            and fields - {"recording_subtype"} <= set(context),
            "unsupported parent recording context fields",
        )
        require(
            context["schema_id"] == CONTEXT_SCHEMA
            and type(context["schema_version"]) is int
            and context["schema_version"] in (1, 2),
            "unsupported parent recording context version",
        )
        require(
            context["schema_version"] != 1 or "recording_subtype" in context,
            "parent context v1 requires recording_subtype",
        )
        for key in ("recording_type", "recording_subtype"):
            if key not in context:
                continue
            label = identifier(context[key], key)
            try:
                encoded = label.encode("utf-8", errors="strict")
            except UnicodeError as error:
                raise TransferSnapshotError(f"invalid {key} UTF-8") from error
            require(len(encoded) <= 1024, f"invalid {key} UTF-8 byte budget")
            require(
                not any(ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F for c in label),
                f"invalid {key} control character",
            )
            require(
                label.strip() == label
                and not label.startswith("\ufeff")
                and not label.endswith("\ufeff"),
                f"invalid {key} whitespace",
            )
        for key, values in (
            ("behavior_mode", ("free", "embedded", "none")),
            ("recording_intent", ("stimulus_experiment", "recording_only")),
            ("data_origin", ("acquired", "synthetic")),
        ):
            require(context[key] in values, f"unsupported parent context {key}")
    # A bound Citrus observation cannot belong to a recording-only parent.
    observations = manifest.get("observation_contexts", [])
    require(type(observations) is list, "invalid observation context list")
    for observation in observations:
        require(type(observation) is dict, "invalid observation context")
        envelope = observation.get("observation_identity")
        require(
            type(envelope) is dict and type(envelope.get("identity")) is dict,
            "invalid observation identity envelope",
        )
        identity = envelope["identity"]
        require(type(identity.get("camera")) is dict, "missing observation camera identity")
        camera = identity["camera"].get("source_camera_stream_id")
        require(isinstance(camera, str), "invalid observation source camera stream")
        require(camera in contexts, "observation context camera missing from recording_contexts")
        require(
            contexts[camera]["recording_intent"] == "stimulus_experiment",
            "recording_only parent has a Citrus observation binding",
        )
    return contexts


# Ported from citrus-recording-transfer 3.3.0 snapshot.py (9f6816e7; 3.2.0 was 00787e7c, 3.1.0 was
# 456d7fe) so Palette's independent rebuild applies the sealer's exact rules.
def require_observation_binding_transfer_admission(
        root: Path, manifest: dict, refs: dict[str, dict], *,
        video_digests_pending: bool = False) -> dict | None:
    """Require immutable post-close evidence when this recording was bound.

    This is a transfer-safety gate, not Palette scientific admission. The
    Citrus whole-file receipt can only be minted after H5 close; Orange has
    already verified those bytes before publishing the finalized collection.
    Rechecking the collection, receipt and H5 digests here prevents a pending,
    failed or subsequently mutated bound session from entering the transfer
    snapshot.

    Returns None for an unbound recording, otherwise the head collection's
    receipt version, its declared Citrus artifacts and the revision chain
    (agent-contracts citrus-recording-transfer-3.1). video_digests_pending:
    the structure-only pre-check, whose video digests are placeholders; a
    declared video's size is still compared, and its digest at the real seal.
    """
    binding_paths = {
        path for path in refs
        if PurePosixPath(path).parts[:1] == (OBSERVATION_BINDING_DIR,)
    }
    projected = manifest.get("recording_observation_bindings")
    if projected is None:
        require(not binding_paths,
                "observation binding exists without finalized manifest projection")
        return None

    require(isinstance(projected, dict),
            "invalid recording-observation finalization projection")
    require(OBSERVATION_FINALIZATION_PATH in refs,
            "bound recording lacks finalized observation collection")
    chain = observation_binding_revision_chain(root, refs)
    revision, collection_path, collection = chain[-1]
    expected_projection = dict(collection)
    if len(chain) > 1:
        expected_projection["revision_chain"] = [
            {"revision": number, "relative_path": path,
             "sha256": "sha256:" + refs[path]["sha256"]}
            for number, path, _ in chain]
    require(projected == expected_projection,
            "recording manifest observation projection differs from finalized collection")
    require(collection.get("schema_id") ==
            "orange.recording.observation_binding_finalization" and
            type(collection.get("schema_version")) is int and
            collection["schema_version"] == (1 if revision == 1 else 2) and
            collection.get("status") == "finalized" and
            collection.get("binding_status") == "bound",
            "recording observation binding is not finalized and bound")
    require(collection.get("recording_id") == manifest.get("session_id"),
            "observation finalization recording identity mismatch")
    contexts = collection.get("observation_contexts")
    require(isinstance(contexts, list) and bool(contexts) and
            type(collection.get("context_count")) is int and
            collection["context_count"] == len(contexts),
            "invalid finalized observation context set")
    require(manifest.get("observation_contexts") == contexts,
            "recording manifest observation contexts differ from finalization")

    seen_contexts: set[str] = set()
    seen_h5: set[str] = set()
    declared: list[dict] = []
    versions: set[int] = set()
    pre310_contexts: list[str] = []
    experiment_id = identifier(
        collection.get("citrus_experiment_id"), "Citrus experiment identity")
    for context in contexts:
        require(isinstance(context, dict) and context.get("status") == "bound",
                "observation context is not bound")
        context_id = identifier(
            context.get("observation_context_id"), "observation context identity")
        require(context_id not in seen_contexts,
                "duplicate observation context identity")
        seen_contexts.add(context_id)

        h5 = context.get("citrus_h5")
        require(isinstance(h5, dict), "missing finalized Citrus H5 reference")
        h5_relative = normalized_path(h5.get("relative_path"))
        require(h5_relative in refs and
                Path(h5_relative).suffix.lower() in (".h5", ".hdf5"),
                "finalized Citrus H5 is absent from transfer inventory")
        require(h5_relative not in seen_h5,
                "duplicate finalized Citrus H5 reference")
        seen_h5.add(h5_relative)
        h5_ref = refs[h5_relative]
        require(type(h5.get("size_bytes")) is int and
                h5["size_bytes"] == h5_ref["size_bytes"] and
                h5.get("sha256") == "sha256:" + h5_ref["sha256"],
                "finalized Citrus H5 size or SHA-256 mismatch")

        receipt_ref = context.get("finalized_receipt")
        require(isinstance(receipt_ref, dict),
                "missing finalized Citrus H5 receipt reference")
        receipt_relative = normalized_path(receipt_ref.get("relative_path"))
        require(receipt_relative in refs and
                PurePosixPath(receipt_relative).parts[:2] ==
                    (OBSERVATION_BINDING_DIR, "receipts"),
                "finalized receipt is absent from transfer inventory")
        if revision > 1:
            require(receipt_relative ==
                    f"{OBSERVATION_BINDING_DIR}/receipts/r{revision}/{context_id}.json",
                    "upgraded collection receipt is not in its revision directory")
        receipt_inventory = refs[receipt_relative]
        require(type(receipt_ref.get("size_bytes", receipt_inventory["size_bytes"]))
                    is int and
                receipt_ref.get("size_bytes", receipt_inventory["size_bytes"]) ==
                    receipt_inventory["size_bytes"] and
                receipt_ref.get("sha256") ==
                    "sha256:" + receipt_inventory["sha256"],
                "finalized receipt byte binding mismatch")
        receipt = strict_json(root / receipt_relative)
        contract = receipt.get("contract")
        version = receipt.get("schema_version") if type(receipt.get("schema_version")) is int else 0
        require(receipt.get("schema_id") ==
                    "citrus.recording_observation_finalized_receipt" and
                version in RECEIPT_VERSIONS and
                receipt.get("canonicalization") ==
                    "canonical_json_utf8_sort_keys_compact_v1" and
                isinstance(contract, dict),
                "unsupported finalized Citrus H5 receipt")
        versions.add(version)
        contract_sha = _canonical_contract_sha256(contract)
        require(receipt.get("contract_sha256") == contract_sha and
                receipt.get("receipt_id") ==
                    "obsbindfin_" + contract_sha.removeprefix("sha256:") and
                receipt_ref.get("contract_sha256") == contract_sha and
                receipt_ref.get("receipt_id") == receipt.get("receipt_id"),
                "finalized Citrus H5 receipt envelope mismatch")
        require(contract.get("schema_id") ==
                    "citrus.recording_observation_finalized_receipt" and
                type(contract.get("schema_version")) is int and
                contract["schema_version"] == version and
                contract.get("session_status") == "COMPLETE" and
                contract.get("observation_context_id") == context_id and
                contract.get("citrus_experiment_id") == experiment_id and
                contract.get("h5_artifact") == h5,
                "finalized Citrus H5 receipt contract mismatch")
        identity_camera = context["observation_identity"]["identity"]["camera"]
        target = contract.get("target")
        require(type(target) is dict and
                target.get("source_camera_stream_id") == identity_camera.get("source_camera_stream_id") and
                target.get("camera_id") == identity_camera.get("camera_id"),
                "finalized receipt camera differs from observation context")
        if version == 1:
            require("citrus_artifacts" not in contract,
                    "receipt v1 carries citrus_artifacts")
            continue
        require(set(receipt) == RECEIPT_KEYS and
                set(contract) == RECEIPT_CONTRACT_KEYS[version],
                f"receipt v{version} keys are not exact")
        if version in SUBJECT_REFERENCE_VERSION:
            check_subject_reference(contract["subject_reference"], receipt_version=version)
        session_uuid = contract.get("citrus_session_uuid")
        require(isinstance(session_uuid, str) and
                re.fullmatch(r"citsess_[0-9a-f]{64}", session_uuid) is not None and
                re.fullmatch(r"obsctx_[0-9a-f]{64}", context_id) is not None and
                session_uuid.removeprefix("citsess_") == context_id.removeprefix("obsctx_"),
                "receipt v2 citrus_session_uuid is not citsess_ + the context hex")
        for row in citrus_artifacts(root, refs, contract.get("citrus_artifacts"),
                                    h5_relative, session_uuid,
                                    video_digests_pending=video_digests_pending):
            if PRE310_DIAGNOSTIC.fullmatch(row["path"]):
                pre310_contexts.append(context_id)
            declared.append({"observation_context_id": context_id,
                             "citrus_session_uuid": session_uuid, **row})

    require(len(versions) == 1, "the head collection mixes receipt versions")
    receipt_version = versions.pop()
    # 3.3.0, for v3 and v4 heads only (v1 and v2 heads behave exactly as in
    # 3.2.0 and read no superseded receipt): no revision may carry v3 receipts
    # while another carries v4, and a v4 head's earlier revisions must be v4
    # too (the contract defines no upgrade to v4; Orange's
    # citrus_receipt_v2_upgrade produces v2 only).
    if receipt_version in SUBJECT_REFERENCE_VERSION:
        earlier = earlier_revision_receipt_versions(root, refs, chain)
        require(not {3, 4} <= ({receipt_version} | earlier),
                "the collection revision chain mixes receipt v3 and v4")
        require(receipt_version != 4 or earlier <= {4},
                "a receipt v4 head has an earlier revision with another receipt version "
                "(the contract defines no upgrade to v4)")
    paths = [row["path"] for row in declared]
    require(len(paths) == len(set(paths)) and not set(paths) & seen_h5,
            "Citrus artifact declared twice in the collection")
    if pre310_contexts:
        require(len(pre310_contexts) == 1 and pre310_contexts[0] == min(seen_contexts),
                "a pre-3.1.0 process diagnostic must appear once, in the lowest "
                "observation_context_id")
    if receipt_version in RECEIPT_VERSIONS_CITRUS_ARTIFACTS:
        # Closed citrus/: every file is a context's H5 or declared in its receipt.
        admitted = seen_h5 | set(paths)
        for path in refs:
            parts = PurePosixPath(path).parts
            if parts[:1] != (CITRUS_DIR,):
                continue
            require(len(parts) == 2, f"subdirectory under {CITRUS_DIR}/: {path}")
            require(path in admitted, f"undeclared Citrus artifact: {path}")
    declared.sort(key=lambda row: (row["observation_context_id"],
                                   CITRUS_ROLE_ORDER.index(row["role"]), row["path"]))
    return {"receipt_version": receipt_version, "citrus_artifacts": declared,
            "revisions": [refs[path] for _, path, _ in chain]}


def check_subject_reference(reference, *, receipt_version: int = 3) -> None:
    """Structural check of contract.subject_reference (key sets and the two
    consts): receipt v3 carries citrus.subject_reference v1, receipt v4 carries
    v2 (same key sets). Its semantics (status/reason pairing, subject_type vs
    count, a null subject_id for a dish group) are the writer's and the
    readers' contract, not transfer integrity."""
    expected = SUBJECT_REFERENCE_VERSION[receipt_version]
    require(type(reference) is dict and set(reference) == SUBJECT_REFERENCE_KEYS and
            reference["schema_id"] == SUBJECT_REFERENCE_SCHEMA and
            type(reference["schema_version"]) is int and reference["schema_version"] == expected,
            f"receipt v{receipt_version} subject_reference is not citrus.subject_reference v{expected}")
    for key, keys in SUBJECT_REFERENCE_OBJECT_KEYS.items():
        value = reference[key]
        require(value is None or (type(value) is dict and set(value) == keys),
                f"receipt v{receipt_version} subject_reference.{key} keys are not exact")


def earlier_revision_receipt_versions(root: Path, refs: dict[str, dict],
                                      chain: list[tuple[int, str, dict]]) -> set[int]:
    """Receipt schema_versions of every revision before the head, for the
    3.3.0 v3/v4 mixing rule. Receipts absent from the inventory are skipped:
    the chain rules (3.1.0) do not require superseded receipts to be delivered."""
    found: set[int] = set()
    for _, _, collection in chain[:-1]:
        for context in collection.get("observation_contexts") or []:
            receipt_ref = context.get("finalized_receipt") if isinstance(context, dict) else None
            if not isinstance(receipt_ref, dict):
                continue
            relative = normalized_path(receipt_ref.get("relative_path"))
            if relative not in refs:
                continue
            try:
                receipt = strict_json(root / relative)
            except TransferSnapshotError:
                raise
            except (ValueError, OSError):
                require(False, f"superseded finalized receipt is not readable JSON: {relative}")
            require(isinstance(receipt, dict) and type(receipt.get("schema_version")) is int,
                    f"superseded finalized receipt has no integer schema_version: {relative}")
            found.add(receipt["schema_version"])
    return found


def observation_binding_revision_chain(
        root: Path, refs: dict[str, dict]) -> list[tuple[int, str, dict]]:
    """Orange's finalized collection, revision 1 and any upgrades, oldest first.

    Linear and gap-free from finalized_collection.json; only receipts may change
    between revisions, and H5 bytes never do (Orange's chain rules).
    """
    numbered: dict[int, str] = {}
    for path in refs:
        parts = PurePosixPath(path).parts
        if parts[:1] != (OBSERVATION_BINDING_DIR,) or len(parts) != 2 or \
                not parts[-1].startswith("finalized_collection.r"):
            continue
        match = re.fullmatch(
            rf"{OBSERVATION_BINDING_DIR}/finalized_collection\.r([1-9][0-9]{{0,5}})\.json", path)
        require(match is not None and int(match.group(1)) >= 2,
                f"unexpected collection revision file: {path}")
        numbered[int(match.group(1))] = path
    head = max(numbered, default=1)
    require(set(numbered) == set(range(2, head + 1)),
            "collection revision chain has a gap")
    chain = [(1, OBSERVATION_FINALIZATION_PATH,
              strict_json(root / OBSERVATION_FINALIZATION_PATH))]
    require(isinstance(chain[0][2], dict) and "revision" not in chain[0][2] and
            "supersedes" not in chain[0][2],
            "revision 1 must be the schema_version 1 collection")
    for number in range(2, head + 1):
        path = numbered[number]
        collection = strict_json(root / path)
        _, previous_path, previous = chain[-1]
        supersedes = collection.get("supersedes") if isinstance(collection, dict) else None
        require(isinstance(collection, dict) and
                type(collection.get("schema_version")) is int and
                collection["schema_version"] == 2 and
                type(collection.get("revision")) is int and collection["revision"] == number and
                collection.get("revision_reason") == REVISION_REASON and
                isinstance(collection.get("revised_at_utc"), str) and
                type(supersedes) is dict and set(supersedes) == {"relative_path", "sha256"} and
                supersedes["relative_path"] == previous_path and
                supersedes["sha256"] == "sha256:" + refs[previous_path]["sha256"],
                f"collection r{number} does not supersede r{number - 1} exactly")
        for field in ("citrus_experiment_id", "recording_id", "binding_mode", "context_count"):
            require(collection.get(field) == previous.get(field),
                    f"collection r{number} changes {field}")
        old, new = previous.get("observation_contexts"), collection.get("observation_contexts")
        require(isinstance(old, list) and isinstance(new, list) and len(old) == len(new),
                f"collection r{number} changes its observation contexts")
        for before, after in zip(old, new):
            require(isinstance(before, dict) and isinstance(after, dict) and all(
                before.get(field) == after.get(field) for field in REVISION_FIXED_CONTEXT_FIELDS),
                f"collection r{number} changes a context beyond its receipt")
        chain.append((number, path, collection))
    return chain


def citrus_artifacts(root: Path, refs: dict[str, dict], artifacts: Any,
                     h5_relative: str, session_uuid: str, *,
                     video_digests_pending: bool = False) -> list[dict]:
    """One receipt's declared Citrus files (receipt v2 rules 1-6 and 8)."""
    require(isinstance(artifacts, list), "citrus_artifacts is not a list")
    require(re.fullmatch(rf"{CITRUS_DIR}/{re.escape(session_uuid)}_[^/]+\.h5", h5_relative)
            is not None, "receipt v2 H5 is not named for its Citrus session")
    stem = h5_relative.removesuffix(".h5")
    rows: list[dict] = []
    by_role: dict[str, dict] = {}
    previous: tuple[int, str] | None = None
    for item in artifacts:
        require(isinstance(item, dict), "citrus artifact is not an object")
        role = item.get("role")
        require(role in CITRUS_ROLE_ORDER, f"unknown Citrus artifact role: {role!r}")
        require(set(item) == CITRUS_ARTIFACT_KEYS | (
                    {"finalization"} if role == "stimulus_video_container_finalization" else set()),
                f"citrus artifact keys are not exact ({role})")
        path = normalized_path(item.get("relative_path"))
        require(path == stem + CITRUS_ROLE_SUFFIX[role] or (
                    role == "process_diagnostic" and PRE310_DIAGNOSTIC.fullmatch(path)),
                f"{role} is not at its required name: {path}")
        require(role not in by_role, f"{role} appears more than once in a receipt")
        key = (CITRUS_ROLE_ORDER.index(role), path)
        require(previous is None or previous < key, "citrus_artifacts are not in role order")
        previous = key
        require(path in refs, f"declared Citrus artifact is absent from inventory: {path}")
        inventory_ref = refs[path]
        digest_pending = video_digests_pending and Path(path).suffix.lower() in VIDEO_SUFFIXES
        require(type(item.get("size_bytes")) is int and item["size_bytes"] >= 1 and
                item["size_bytes"] == inventory_ref["size_bytes"] and
                isinstance(item.get("sha256"), str) and
                re.fullmatch(r"sha256:[0-9a-f]{64}", item["sha256"]) is not None and
                (digest_pending or item["sha256"] == "sha256:" + inventory_ref["sha256"]),
                f"declared Citrus artifact size or SHA-256 mismatch: {path}")
        by_role[role] = item
        rows.append({"role": role, "path": path, "size_bytes": inventory_ref["size_bytes"],
                     "sha256": inventory_ref["sha256"]})
    require(("stimulus_video" in by_role) == ("stimulus_video_container_finalization" in by_role),
            "stimulus video and its finalization must be declared together")
    if "stimulus_video" in by_role:
        entry = by_role["stimulus_video_container_finalization"]
        facts = entry["finalization"]
        require(type(facts) is dict and set(facts) == STIMULUS_FINALIZATION_FACTS and
                facts.get("schema_id") == STIMULUS_FINALIZATION_SCHEMA and
                type(facts.get("schema_version")) is int and facts["schema_version"] == 1 and
                facts.get("status") == "complete" and facts.get("terminal") is True and
                facts.get("trailer_written") is True and facts.get("output_closed") is True and
                type(facts.get("container_file_size_bytes")) is int and
                facts["container_file_size_bytes"] == by_role["stimulus_video"]["size_bytes"],
                "stimulus video finalization is not complete or not the video's size")
        on_disk = strict_json(root / entry["relative_path"])
        container = on_disk.get("container") if isinstance(on_disk, dict) else None
        require(type(container) is dict and
                on_disk.get("schema_id") == facts["schema_id"] and
                on_disk.get("schema_version") == facts["schema_version"] and
                on_disk.get("status") == facts["status"] and
                on_disk.get("terminal") is facts["terminal"] and
                container.get("trailer_written") is facts["trailer_written"] and
                container.get("output_closed") is facts["output_closed"] and
                container.get("file_size_bytes") == facts["container_file_size_bytes"],
                "stimulus video finalization file disagrees with the receipt")
    return rows



def inventory(
    root: Path,
    marker_name: str,
    *,
    destination: bool = False,
    attested: "SealerAttestation | None" = None,
) -> list[dict]:
    result = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in list(dirs):
            path = Path(directory) / name
            require(not path.is_symlink(), f"symlink directory: {path}")
            if path == root / CONTROL_DIR:
                require(
                    destination, "source contains reserved transfer control directory"
                )
                dirs.remove(name)
        for name in files:
            path = Path(directory) / name
            rel = path.relative_to(root).as_posix()
            if path == root / marker_name and destination:
                continue
            require(
                name != marker_name and name != "_citrus_transfer_complete.json",
                f"nested or source completion marker: {rel}",
            )
            sealed = attested.items.get(rel) if attested is not None else None
            if (
                sealed is not None
                and sealed["size_bytes"] >= SEALER_ATTESTED_MIN_BYTES
                and Path(name).suffix.lower() in SEALER_ATTESTED_SUFFIXES
            ):
                result.append(
                    _attested_file_ref(root, rel, sealed, attested.marker_mtime_ns)
                )
            else:
                result.append(file_ref(root, rel))
    return sorted(result, key=lambda entry: entry["path"])


def frame_map(
    path: Path,
    kind: str,
    previous: int,
    crop_offset: int,
    *,
    on_row: Callable[[int, int, int, int], None] | None = None,
) -> dict:
    """Validate source CSV and optionally stream exact validated rows.

    The callback receives local index, recording ID, timestamp and timestamp_sys.
    It does not change the transport serialization/digest or clock claim. A
    callback writer must remain unpublished until the complete map and immutable
    source generation have been revalidated.

    Inside a :func:`digest_memo` block a map without a callback is parsed once
    per unchanged file and arguments, under the digest memo's stat-identity and
    settle rules; a callback always streams the rows from the file.
    """
    memo = active_digest_memo()
    if on_row is not None or memo is None:
        return _frame_map_rows(path, kind, previous, crop_offset, on_row)
    key = (kind, previous, crop_offset)
    before = path.lstat()
    known = memo.lookup_frame_map(before, key)
    if known is not None:
        return copy.deepcopy(known)
    mapping = _frame_map_rows(path, kind, previous, crop_offset, None, before=before)
    after = path.lstat()
    if _stat_signature(before) == _stat_signature(after):
        memo.record_frame_map(after, key, mapping, str(path))
    return mapping


def _frame_map_rows(
    path: Path,
    kind: str,
    previous: int,
    crop_offset: int,
    on_row: Callable[[int, int, int, int], None] | None,
    *,
    before: os.stat_result | None = None,
) -> dict:
    """Parse and validate every row of ``path`` (see :func:`frame_map`).

    With ``before`` (the stat the caller is about to bind the result to) the
    opened file must be that inode and must carry the same signature once the
    rows are read, as :func:`_sha256_of_regular_file` requires of a hashed file.
    """

    count = first = last = gaps = 0
    mapping_hash = hashlib.sha256()
    with path.open("r", encoding="utf-8", newline="") as stream:
        if before is not None:
            require(
                os.fstat(stream.fileno()).st_ino == before.st_ino,
                "metadata replaced during open",
            )

        def lines():
            while line := stream.readline(MAX_CSV_LINE + 1):
                require(
                    len(line) <= MAX_CSV_LINE and line.endswith("\n"),
                    "oversized or partial metadata row",
                )
                yield line

        rows = csv.reader(lines(), strict=True)
        header = next(rows, [])
        require(
            len(header) == len(set(header)) and "" not in header,
            "duplicate/empty metadata column",
        )
        required = {"recording_frame_id", "timestamp", "timestamp_sys"}
        require(
            required <= set(header), "metadata lacks exact source identity/timestamps"
        )
        alias = "frame_id" in header
        local_crop = "crop_video_frame_index" in header
        session_crop = "session_crop_video_frame_index" in header
        if kind == "crop":
            require(
                local_crop and session_crop,
                "crop metadata lacks local/session output indices",
            )
        for row in rows:
            require(len(row) == len(header), "malformed metadata row")
            fields = dict(zip(header, row))

            def integer(key: str) -> int:
                require(
                    re.fullmatch(r"[0-9]+", fields[key]) is not None,
                    f"noninteger metadata {key}",
                )
                return uint(int(fields[key]), key)

            frame = integer("recording_frame_id")
            require(
                frame > (last or previous),
                "duplicate, reset, or misordered recording frame",
            )
            if alias:
                require(integer("frame_id") == frame, "recording alias mismatch")
            timestamp = integer("timestamp")
            timestamp_sys = integer("timestamp_sys")
            if kind == "crop":
                require(
                    integer("crop_video_frame_index") == count
                    and integer("session_crop_video_frame_index")
                    == crop_offset + count,
                    "mispaired crop-local/session index",
                )
            if not count:
                first = frame
            else:
                gaps += frame - last - 1
            mapping_hash.update(f"{count},{frame}\n".encode("ascii"))
            if on_row is not None:
                on_row(count, frame, timestamp, timestamp_sys)
            last = frame
            count += 1
        if before is not None:
            require(
                _stat_signature(os.fstat(stream.fileno())) == _stat_signature(before),
                f"metadata mutated while parsing: {path.name}",
            )
    require(count > 0, "empty output frame domain")
    return {
        "recording_frame_id_field": "recording_frame_id",
        "recording_frame_id_base": 1,
        "frame_id_alias_present": alias,
        "video_frame_index_base": 0,
        "video_frame_index_rule": "metadata_row_order",
        "continuity_policy": "strictly_increasing_recording_id_subset",
        "timestamp_fields": ["timestamp", "timestamp_sys"],
        "timestamp_units": "nanoseconds",
        "clock_validity": "not_evaluated_by_transfer",
        "frame_count": count,
        "first_recording_frame_id": first,
        "last_recording_frame_id": last,
        "recording_frame_id_gaps": gaps,
        "gap_from_previous_output": first - previous - 1 if previous else None,
        "row_correspondence_sha256": mapping_hash.hexdigest(),
        "row_correspondence_digest_domain": "ascii_video_index_comma_recording_id_lf_v1",
        "correspondence_authority": "producer_metadata_row_order_with_packet_count_parity",
    }


def build_snapshot(
    root: Path,
    marker_name: str,
    *,
    destination: bool = False,
    attested: "SealerAttestation | None" = None,
) -> dict:
    root = root.resolve(strict=True)
    require(root != Path("/") and root.is_dir(), "invalid recording root")
    normalized_path(marker_name)
    require(
        Path(marker_name).name == marker_name
        and marker_name not in (".", "..", CONTROL_DIR),
        "marker must be a filename",
    )
    # Hash before parsing, then verify these same bytes again before publication.
    items = inventory(root, marker_name, destination=destination, attested=attested)
    refs = {item["path"]: item for item in items}
    require(
        "recording_session.json" in refs, "v2 requires Orange recording_session.json"
    )
    manifest = strict_json(root / "recording_session.json")
    require(
        manifest.get("schema_id") == "orange.recording_session"
        and type(manifest.get("schema_version")) is int
        and manifest["schema_version"] == 1,
        "unsupported Orange session manifest",
    )
    require(
        manifest.get("status") == "completed"
        and manifest.get("recording", {}).get("drain_completed") is True,
        "recording is not completed and drained",
    )
    mode = manifest.get("mode")
    require(mode in ("single_clip", "rolling_clips"), "unknown recording layout")
    rolling = mode == "rolling_clips"
    layout = "rolling_clips" if rolling else "single_video"
    session = identifier(manifest.get("session_id"), "session identity")
    cameras = manifest.get("cameras")
    require(isinstance(cameras, list) and cameras, "missing cameras")
    cameras = [identifier(c, "camera serial") for c in cameras]
    require(len(cameras) == len(set(cameras)), "duplicate camera serial")
    contexts = parent_contexts(manifest, cameras)
    declared_root = manifest.get("recording_folder", "")
    binding = require_observation_binding_transfer_admission(root, manifest, refs)
    clips = manifest.get("clips")
    require(
        isinstance(clips, list) and clips and (rolling or len(clips) == 1),
        "invalid clip membership for declared mode",
    )
    ids = set()
    parents = {
        c: {
            "parent_key": {"recording_id": session, "camera_serial": c},
            "recording_context": contexts[c],
            "clips": [],
        }
        for c in sorted(cameras)
    }
    previous: dict[tuple, int] = {}
    offsets: dict[tuple, int] = {}
    used_media: set[str] = set()
    used_metadata: set[str] = set()
    used_dirs: set[str] = set()
    output_kinds: dict[str, set[str]] = {}

    def ref(value: str) -> dict:
        rel = source_relative(root, value, declared_root)
        require(rel in refs, f"artifact absent from frozen inventory: {rel}")
        return refs[rel]

    indexes = manifest.get("indexes", {})
    for field in ("clip_index_json", "clip_index_csv"):
        if field in indexes:
            ref(indexes[field])

    for index, clip in enumerate(clips):
        require(
            type(clip.get("clip_index")) is int and clip["clip_index"] == index,
            "missing/duplicate/misordered clip index",
        )
        clip_id = identifier(clip.get("clip_id"), "clip identity")
        require(clip_id not in ids, "duplicate clip identity")
        ids.add(clip_id)
        require_clip_closure(
            clip, session, final=index == len(clips) - 1, rolling=rolling
        )
        directory = clip.get("directory")
        if rolling:
            directory = normalized_path(directory)
            require(directory not in used_dirs, "duplicate clip directory")
            used_dirs.add(directory)
        else:
            require(directory == ".", "single-video clip must use parent directory")
        outputs = clip.get("recording_outputs")
        require(
            isinstance(outputs, dict) and set(outputs) == set(cameras),
            "clip camera membership mismatch",
        )
        if not rolling:
            require(
                manifest.get("recording_outputs") == outputs,
                "single-video parent/child output declarations disagree",
            )
        clip_manifest_path = (
            f"{directory}/clip_manifest.json" if rolling else "clip_manifest.json"
        )
        if clip_manifest_path in refs:
            child = strict_json(root / clip_manifest_path)
            require(
                child.get("schema_id") == "orange.recording_clip"
                and type(child.get("schema_version")) is int
                and child["schema_version"] == 1,
                "unsupported child manifest",
            )
            require_clip_closure(
                child, session, final=index == len(clips) - 1, rolling=rolling
            )
            for field in (
                "session_id",
                "clip_id",
                "clip_index",
                "status",
                "drain_completed",
                "final_clip",
                "recording_outputs",
            ):
                require(
                    child.get(field) == clip.get(field),
                    f"child manifest mismatch: {field}",
                )
        for camera in sorted(cameras):
            kinds = outputs[camera]
            require(
                isinstance(kinds, dict) and kinds and set(kinds) <= {"full", "crop"},
                "unsupported or missing output kind",
            )
            if camera in output_kinds:
                require(
                    set(kinds) == output_kinds[camera], "mixed per-clip output layout"
                )
            output_kinds[camera] = set(kinds)
            media = []
            for kind, output in sorted(kinds.items()):
                require(
                    output.get("camera_serial") == camera
                    and output.get("output_kind") == kind
                    and output.get("status") in ("completed", "finalized"),
                    "output camera/kind/finalization mismatch",
                )
                video, metadata = ref(output.get("video")), ref(output.get("metadata"))
                artifacts = (clip if rolling else manifest).get("camera_artifacts", {})
                if kind == "full" and artifacts:
                    require(
                        isinstance(artifacts, dict) and set(artifacts) == set(cameras),
                        "camera artifact membership mismatch",
                    )
                    for field, expected in (("video", video), ("metadata", metadata)):
                        require(
                            ref(artifacts[camera].get(field)) == expected,
                            "camera artifact/output correspondence mismatch",
                        )
                require(
                    video["path"] not in used_media
                    and metadata["path"] not in used_metadata,
                    "duplicate/mispaired output artifact",
                )
                used_media.add(video["path"])
                used_metadata.add(metadata["path"])
                if rolling:
                    require(
                        all(
                            PurePosixPath(p["path"]).is_relative_to(directory)
                            for p in (video, metadata)
                        ),
                        "output outside its clip directory",
                    )
                sidecars = [
                    {"role": field, "artifact": ref(output[field])}
                    for field in ("keyframes", "perf", "sidecar_perf", "summary")
                    if output.get(field)
                ]
                key = camera, kind
                mapping = frame_map(
                    root / metadata["path"],
                    kind,
                    previous.get(key, 0),
                    offsets.get(key, 0),
                )
                for field in (
                    "frame_count",
                    "first_recording_frame_id",
                    "last_recording_frame_id",
                    "recording_frame_id_gaps",
                ):
                    if field in output:
                        require(
                            uint(output[field], field) == mapping[field],
                            f"declared {field} mismatch",
                        )
                final_ref = ref(video["path"] + ".finalization.json")
                final = strict_json(root / final_ref["path"])
                require(
                    final.get("schema_id") == "orange.video_container_finalization"
                    and type(final.get("schema_version")) is int
                    and final["schema_version"] == 2
                    and final.get("terminal") is True
                    and final.get("status") == "complete"
                    and final.get("container", {}).get("finalized") is True,
                    "missing/failed container finalization",
                )
                require(
                    uint(
                        final.get("container", {}).get("file_size_bytes"),
                        "container size",
                    )
                    == video["size_bytes"],
                    "finalization media size mismatch",
                )
                require(
                    all(
                        final["container"].get(field) is True
                        for field in (
                            "header_written",
                            "trailer_written",
                            "output_closed",
                        )
                    ),
                    "contradictory container finalization evidence",
                )
                require_no_errors(
                    final["container"],
                    codes=("trailer_error_code", "output_close_error_code"),
                    messages=("trailer_error", "output_close_error", "file_size_error"),
                )
                require(
                    source_relative(root, final.get("video_path"), declared_root)
                    == video["path"],
                    "finalization video binding mismatch",
                )
                packet = final.get("packet_writes", {})
                require(
                    packet.get("complete") is True
                    and packet.get("writer_error_latched") is False
                    and packet.get("muxer_flush_attempted") is True
                    and packet.get("muxer_flush_succeeded") is True,
                    "incomplete mux evidence",
                )
                require_no_errors(
                    packet,
                    codes=("first_write_error_code", "muxer_flush_error_code"),
                    messages=("muxer_flush_error",),
                )
                for field in (
                    "submissions_accepted",
                    "write_attempts",
                    "packets_written",
                ):
                    require(
                        uint(packet.get(field), field) == mapping["frame_count"],
                        "packet/metadata mismatch",
                    )
                require(
                    uint(packet.get("submissions_rejected"), "rejections") == 0
                    and uint(packet.get("write_failures"), "write failures") == 0,
                    "packet failure in finalized output",
                )
                previous[key] = mapping["last_recording_frame_id"]
                offsets[key] = offsets.get(key, 0) + mapping["frame_count"]
                media.append(
                    {
                        "output_kind": kind,
                        "role": identifier(output.get("role"), "output role"),
                        "video": video,
                        "metadata": metadata,
                        "container_finalization": final_ref,
                        "frame_map": mapping,
                        "sidecars": sidecars,
                    }
                )
            parents[camera]["clips"].append(
                {
                    "clip_index": index,
                    "clip_id": clip_id,
                    "directory": directory,
                    "outputs": media,
                }
            )
    # Current supported envelope has only declared full/crop media. A retained
    # shard/preview needs an explicit future auxiliary-media profile, not guessing.
    # Sealer 3.1.0: a bound session's receipt-v2-declared Citrus stimulus videos
    # are admitted too (receipt v3 declares them the same way); any other video
    # is still refused.
    v2_binding = (binding is not None and
                  binding["receipt_version"] in RECEIPT_VERSIONS_CITRUS_ARTIFACTS)
    stimulus_videos = (
        {row["path"] for row in binding["citrus_artifacts"] if row["role"] == "stimulus_video"}
        if v2_binding
        else set()
    )
    videos = {p for p in refs if Path(p).suffix.lower() in VIDEO_SUFFIXES}
    require(
        videos == used_media | stimulus_videos,
        "extra/undeclared or unsupported video artifact",
    )
    child_manifests = {p for p in refs if PurePosixPath(p).name == "clip_manifest.json"}
    expected_children = (
        {f"{d}/clip_manifest.json" for d in used_dirs}
        if rolling
        else {"clip_manifest.json"}
    )
    require(child_manifests <= expected_children, "undeclared child manifest")
    payload = (
        "citrus_h5"
        if any(Path(p).suffix.lower() in (".h5", ".hdf5") for p in refs)
        else "video_only"
    )
    snapshot = {
        "schema_id": SNAPSHOT_SCHEMA,
        "schema_version": SNAPSHOT_VERSION,
        "canonicalization": "json_sort_keys_ascii_compact_lf_v1",
        "recording_layout": layout,
        "recording_payload_kind": payload,
        "acquisition_session_id": session,
        "parent_identity_policy": "orange_session_id_and_camera_serial_v1",
        "source_manifest": {
            **refs["recording_session.json"],
            "schema_id": "orange.recording_session",
            "schema_version": 1,
        },
        "finalization": {
            "manifest_status": "completed",
            "drain_completed": True,
            "semantic_receipt_acceptance": "not_evaluated_by_transfer",
        },
        "parents": list(parents.values()),
        "inventory": items,
    }
    if v2_binding:
        snapshot["schema_version"] = SNAPSHOT_VERSION_CITRUS_ARTIFACTS
        snapshot["citrus_artifacts"] = binding["citrus_artifacts"]
        snapshot["observation_binding_revisions"] = binding["revisions"]
    return snapshot


def snapshot_bytes_and_id(snapshot: dict) -> tuple[bytes, str]:
    data = canonical_bytes(snapshot)
    return data, "sha256:" + hashlib.sha256(data).hexdigest()


def verify_inventory(
    root: Path,
    snapshot: dict,
    marker_name: str,
    *,
    destination: bool,
    attested: "SealerAttestation | None" = None,
) -> None:
    require(
        inventory(root, marker_name, destination=destination, attested=attested)
        == snapshot["inventory"],
        "snapshot inventory mismatch (missing, extra, changed, or replaced artifact)",
    )


@dataclass(frozen=True)
class SealerAttestation:
    """The sealed inventory a v3 marker attests, and when the marker was written."""

    items: dict
    marker_mtime_ns: int


SEALER_PACKAGE = "citrus-recording-transfer"
# 2.0.1 is the first sealer whose destination hash reads storage: each file is
# fsynced, then read with O_DIRECT (on /groups NFS this bypasses the copying
# host's page cache). 2.0.0 read the destination back through that cache.
SEALER_STORAGE_READ_MIN_VERSION = (2, 0, 1)
_SEALER_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")


def sealer_reads_storage(sealer: Any) -> bool:
    """Whether a marker v3 sealer record names a sealer that hashed storage."""

    if not isinstance(sealer, dict) or sealer.get("package") != SEALER_PACKAGE:
        return False
    match = _SEALER_VERSION.fullmatch(str(sealer.get("version", "")))
    if match is None:
        return False
    return tuple(int(part) for part in match.groups()) >= SEALER_STORAGE_READ_MIN_VERSION


def sealer_attested_inventory(
    marker: dict, snapshot: dict, marker_mtime_ns: int
) -> SealerAttestation | None:
    """Trust the sealer's destination hashes only when it read them from storage.

    Citrus's sealer (marker v3 or v4) rebuilds the snapshot from the destination copy,
    hashing every file, and writes the marker only when it matches. From
    citrus-recording-transfer 2.0.1 that hash reads storage rather than the
    copying host's page cache (sealer_reads_storage). A v2 marker, or a sealer
    before 2.0.1, gets no shortcut: Palette hashes every byte itself.
    """

    if marker.get("schema_id") not in (MARKER_SCHEMA_V3, MARKER_SCHEMA_V4):
        return None
    if not sealer_reads_storage(marker.get("sealer")):
        return None
    require(
        marker["delivery"]["verification"] == SEALER_VERIFICATION,
        "sealer verification policy is not sha256_all_inventory_bytes",
    )
    return SealerAttestation(
        items={item["path"]: item for item in snapshot["inventory"]},
        marker_mtime_ns=marker_mtime_ns,
    )


@dataclass(frozen=True)
class VerifiedTransferSnapshot:
    """Ephemeral observation of an immutable delivery, never a reuse receipt."""

    root: Path
    snapshot_id: str
    attempt_id: str
    recording_layout: str
    recording_payload_kind: str
    snapshot: dict
    # Marker v3 provenance ({"package", "version"}); None for a v2 marker.
    sealer: dict | None = None
    # "palette_sha256_all_bytes", or "sealer_attested_large_files" when large
    # video/H5 files may reuse the sealer's digests (marker v3).
    content_verification: str = "palette_sha256_all_bytes"


@dataclass(frozen=True)
class IntakeOutput:
    output_kind: str
    role: str
    video: str
    metadata: str
    frame_count: int
    first_recording_frame_id: int
    last_recording_frame_id: int


@dataclass(frozen=True)
class IntakeClip:
    clip_index: int
    clip_id: str
    directory: str
    outputs: tuple[IntakeOutput, ...]


@dataclass(frozen=True)
class ParentRecordingIntakePlan:
    """One source recording, with original clip/output names and row identities."""

    recording_id: str
    session_uuid: str
    camera_id: str
    recording_layout: str
    recording_payload_kind: str
    snapshot_id: str
    total_frames: int
    clips: tuple[IntakeClip, ...]
    # Producer-declared citrus.parent_recording_context, exactly as delivered.
    recording_context: dict


def _verify_transfer_snapshot(root: Path) -> VerifiedTransferSnapshot:
    require(not root.is_symlink(), "delivery root cannot be a symlink")
    root = root.resolve(strict=True)
    marker_path = root / MARKER_NAME
    snapshot_path = root / SNAPSHOT_PATH
    require(
        not (root / CONTROL_DIR).is_symlink(), "snapshot control directory is a symlink"
    )
    marker = strict_json(marker_path)
    snapshot = strict_json(snapshot_path)
    marker_schema = marker.get("schema_id") if isinstance(marker, dict) else None
    require(marker_schema in MARKER_SCHEMAS, f"unsupported completion marker {marker_schema!r}")
    marker_version, marker_definition = MARKER_SCHEMAS[marker_schema]
    require_envelope_schema(marker, marker_definition)
    snapshot_version = snapshot.get("schema_version") if isinstance(snapshot, dict) else None
    require(
        snapshot_version in SNAPSHOT_DEFINITIONS,
        f"unsupported transfer snapshot version {snapshot_version!r}",
    )
    # Marker v4 seals snapshot v3 only; markers v2/v3 seal snapshot v2 only.
    require(
        (marker_version == MARKER_VERSION_V4)
        == (snapshot_version == SNAPSHOT_VERSION_CITRUS_ARTIFACTS),
        "completion marker version does not match the snapshot version",
    )
    require_envelope_schema(snapshot, SNAPSHOT_DEFINITIONS[snapshot_version])
    marker_bytes = marker_path.read_bytes()
    snapshot_bytes = snapshot_path.read_bytes()
    attested = sealer_attested_inventory(
        marker, snapshot, marker_path.lstat().st_mtime_ns
    )
    rebuilt = build_snapshot(root, MARKER_NAME, destination=True, attested=attested)
    require(
        canonical_bytes(snapshot) == canonical_bytes(rebuilt),
        "snapshot schema, membership or source semantics mismatch",
    )
    data, identity = snapshot_bytes_and_id(snapshot)
    require(snapshot_bytes == data, "noncanonical snapshot bytes")
    expected = {
        "schema_id": marker_schema,
        "schema_version": marker_version,
        "status": "transfer_complete",
        "required_consumer_profile": CONSUMER_PROFILE,
        "snapshot_id": identity,
        "snapshot": {
            "path": SNAPSHOT_PATH,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "schema_id": SNAPSHOT_SCHEMA,
            "schema_version": snapshot_version,
        },
        "recording_layout": snapshot["recording_layout"],
        "recording_payload_kind": snapshot["recording_payload_kind"],
        "acquisition_session_id": snapshot["acquisition_session_id"],
        "parent_recording_count": len(snapshot["parents"]),
        "semantic_receipt_acceptance": "not_evaluated_by_transfer",
    }
    # Field sets, constants and delivery formats are the envelope schema's;
    # what remains is binding the marker to this snapshot and Palette's UTC rule.
    for key, value in expected.items():
        require(
            canonical_bytes(marker[key]) == canonical_bytes(value),
            f"marker binding mismatch: {key}",
        )
    delivery = marker["delivery"]
    for key in ("source_dir", "destination_dir"):
        identifier(delivery[key], f"delivery {key}")  # <= 1024, no C0 controls
        # The sealer's own rule (citrus-recording-transfer >= 1.0.1): no C0 or
        # C1 controls, DEL included (U+0000-U+001F, U+007F-U+009F).
        require(
            not any(0x7F <= ord(c) <= 0x9F for c in delivery[key]),
            f"invalid delivery {key}: control character",
        )
    require(
        dt.datetime.fromisoformat(delivery["created_utc"].upper()).utcoffset()
        == dt.timedelta(0),
        "delivery timestamp must be UTC",
    )
    # Close the parse/hash observation window. The storage contract still
    # requires immutable deliveries throughout subsequent execution.
    verify_inventory(root, snapshot, MARKER_NAME, destination=True, attested=attested)
    require(
        marker_path.read_bytes() == marker_bytes and snapshot_path.read_bytes() == data,
        "transfer control bytes changed during validation",
    )
    require(
        canonical_bytes(strict_json(marker_path)) == canonical_bytes(marker),
        "marker changed during validation",
    )
    return VerifiedTransferSnapshot(
        root,
        identity,
        delivery["attempt_id"],
        snapshot["recording_layout"],
        snapshot["recording_payload_kind"],
        snapshot,
        marker.get("sealer"),
        (
            "palette_sha256_all_bytes"
            if attested is None
            else "sealer_attested_large_files"
        ),
    )


def verify_transfer_snapshot(root: Path) -> VerifiedTransferSnapshot:
    """Verify exact bytes and independently reconstruct the closed v2 envelope.

    A v1, unknown, incomplete or malformed delivery never falls back to the
    legacy organizer. This does not evaluate codecs, clocks or scientific
    receipts and does not authorize consumption of source pixels.
    """

    try:
        return _verify_transfer_snapshot(Path(root))
    except TransferSnapshotError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        csv.Error,
        OverflowError,
        RecursionError,
    ) as error:
        raise TransferSnapshotError(f"invalid transfer-v2 delivery: {error}") from error


# Orange's frame-identity proof grammar, byte-identical to Orange docs/schemas/
# (producer: tools/external_recorder_ipc_probe.cpp frame_identity_proof_json).
# v2: Orange 8b359de. v3: Orange 2ef8840 (agent-contracts #87 frame_identity_v1:
# legacy_aliases removed; every other field and check unchanged). Older
# recordings keep their v2 proofs.
FRAME_IDENTITY_PROOF_SCHEMA_ID = "orange.external_recorder.frame_identity_proof"
FRAME_IDENTITY_PROOF_SCHEMAS = {
    2: (
        "orange_external_recorder_frame_identity_proof_v2.schema.json",
        "c9c2544526044bc1a934ab90a0dbe3fca24f34230a27ec280e58b6afc2ffed8d",
    ),
    3: (
        "orange_external_recorder_frame_identity_proof_v3.schema.json",
        "269fe0b6c8857928f9bc4d93646a45a9d37bc2fd88d1968b466f0d5ae73b06c8",
    ),
}
# Counters that must all equal the stream's encoded frame count (Orange's
# "verified" condition plus the packet submission counters).
_PROOF_EQUAL_COUNTERS = (
    "submitted_frame_identities",
    "returned_identity_matches",
    "encoded_video_frames",
    "packets_written",
    "metadata_rows",
    "packet_submissions_accepted",
    "packet_write_attempts",
)


@lru_cache(maxsize=None)
def _frame_identity_proof_validator(version: int):
    from jsonschema import Draft202012Validator

    file_name, digest = FRAME_IDENTITY_PROOF_SCHEMAS[version]
    data = resource_files("fisheye.shared").joinpath("contracts").joinpath(file_name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise TransferSnapshotError("packaged_contract_drift:" + file_name)
    return Draft202012Validator(json.loads(data))


def _stream_proofs(root: Path, output: dict) -> list[tuple[str, dict]]:
    """The output's summary sidecars that carry a frame_identity_proof.

    A failed proof refuses here, before its grammar is checked, so a failed
    proof of any version is reported as failed.
    """

    proofs = []
    for sidecar in output["sidecars"]:
        if sidecar["role"] != "summary":
            continue
        path = sidecar["artifact"]["path"]
        summary = strict_json(root / path)
        if "frame_identity_proof" not in summary:
            continue
        proof = summary["frame_identity_proof"]
        status = proof.get("status") if type(proof) is dict else None
        require(
            status not in ("failed", "fail", "error", "rejected"),
            f"frame_identity_proof is failed: {path}",
        )
        proofs.append((path, proof))
    return proofs


def _require_frame_identity_proof(
    path: str, proof: Any, *, output_kind: str, frame_count: int
) -> None:
    """Accept only Orange's v2/v3 proof, passed, binding exactly this stream's frames.

    The proof covers one recording session and camera stream (all of its
    clips), so ``frame_count`` is the stream's total over the parent's clips.
    Any other schema or version has no validator and is refused.
    """

    from jsonschema.exceptions import best_match

    version = proof.get("schema_version") if type(proof) is dict else None
    require(
        type(proof) is dict
        and proof.get("schema_id") == FRAME_IDENTITY_PROOF_SCHEMA_ID
        and type(version) is int
        and version in FRAME_IDENTITY_PROOF_SCHEMAS,
        "present frame_identity_proof needs a supported semantic proof validator: " + path,
    )
    error = best_match(_frame_identity_proof_validator(version).iter_errors(proof))
    require(error is None, f"frame_identity_proof grammar: {path}: {error and error.message}")
    binding = proof["video_binding"]
    require(
        proof["status"] == "passed" and binding["verified"] is True,
        f"frame_identity_proof is not passed: {path}",
    )
    counts = {name: binding[name] for name in _PROOF_EQUAL_COUNTERS}
    require(
        set(counts.values()) == {frame_count},
        f"frame_identity_proof does not bind the stream's {frame_count} frames: {path}: {counts}",
    )
    require(
        proof["source_frames_dropped"] == 0,
        f"frame_identity_proof reports dropped source frames: {path}",
    )
    require(
        output_kind != "full" or proof["source_frames_skipped_by_policy"] == 0,
        f"full-frame stream skipped source frames by policy: {path}",
    )


def plan_parent_recordings(
    transfer: VerifiedTransferSnapshot,
) -> tuple[ParentRecordingIntakePlan, ...]:
    """Plan the supported dense-full acquisition profile, preserving crop subsets.

    Reopen transport evidence rather than trusting a mutable Python dictionary.
    Consumers must still perform codec, clock, context and import-receipt gates.
    No source data, IDs, timestamps, registry rows or completion state are written.
    """

    current = verify_transfer_snapshot(transfer.root)
    require(
        current.snapshot_id == transfer.snapshot_id,
        "snapshot generation changed before parent planning",
    )
    snapshot = current.snapshot
    plans = []
    for parent in snapshot["parents"]:
        session = parent["parent_key"]["recording_id"]
        camera = parent["parent_key"]["camera_serial"]
        total_frames = 0
        clips = []
        # summary path -> (proof, output kinds, frames over the parent's clips)
        stream_proofs: dict[str, tuple[Any, set[str], int]] = {}
        for clip in parent["clips"]:
            outputs = []
            full = None
            for output in clip["outputs"]:
                mapping = output["frame_map"]
                for path, proof in _stream_proofs(current.root, output):
                    _, kinds, frames = stream_proofs.get(path, (proof, set(), 0))
                    stream_proofs[path] = (
                        proof,
                        kinds | {output["output_kind"]},
                        frames + mapping["frame_count"],
                    )
                if output["output_kind"] == "full":
                    full = mapping
                outputs.append(
                    IntakeOutput(
                        output["output_kind"],
                        output["role"],
                        output["video"]["path"],
                        output["metadata"]["path"],
                        mapping["frame_count"],
                        mapping["first_recording_frame_id"],
                        mapping["last_recording_frame_id"],
                    )
                )
            require(
                full is not None, "parent intake requires a declared full-frame stream"
            )
            require(
                full["recording_frame_id_gaps"] == 0
                and full["first_recording_frame_id"] == total_frames + 1
                and full["last_recording_frame_id"]
                == total_frames + full["frame_count"],
                "dense full-frame acquisition profile rejects frame-id gaps; IDs are not renumbered",
            )
            total_frames += full["frame_count"]
            require(
                total_frames <= 2**63 - 1,
                "parent frame domain exceeds the supported signed-int64 collection index",
            )
            clips.append(
                IntakeClip(
                    clip["clip_index"],
                    clip["clip_id"],
                    clip["directory"],
                    tuple(outputs),
                )
            )
        for path, (proof, kinds, frames) in sorted(stream_proofs.items()):
            require(
                len(kinds) == 1,
                f"one frame_identity_proof shared by different output kinds: {path}",
            )
            _require_frame_identity_proof(
                path, proof, output_kind=next(iter(kinds)), frame_count=frames
            )
        plans.append(
            ParentRecordingIntakePlan(
                recording_id_from_session_camera(
                    session_uuid=session, camera_id=camera
                ),
                session,
                camera,
                current.recording_layout,
                current.recording_payload_kind,
                current.snapshot_id,
                total_frames,
                tuple(clips),
                dict(parent["recording_context"]),
            )
        )
    return tuple(plans)
