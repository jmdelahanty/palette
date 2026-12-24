"""Is a mask-derived keypoint version still current with its masks?

A tail review version (``REVIEW_SCHEMA`` or ``NATIVE_REVIEW_SCHEMA``) derives
its labels from masks and seals the exact pixels it was derived from in its own
``subject_mask_runs/<source_subject_mask_run>``. Corrections land in an
editable mask run: the version's own paired ``refined_subject_masks_runs`` run,
and, for a version that was itself snapshotted from another editable run (a
mask-Apply successor's ``mask_apply_refresh.source_mask_run``, or a version
regenerated with ``--refined-mask-run``), that run too.

The version is *outdated* when, in some row, a channel its labels were derived
from now differs between the sealed pixels and one of those editable runs. The
derivation channels follow the head source: ``subject_body`` and
``swim_bladder`` when the head points came from keypoints, plus ``eye_left``
and ``eye_right`` when they came from the masks. Edits to any other channel do
not change the labels and are ignored.

Re-approval. A reviewer may approve an outdated version's labels again
against the corrected masks. The approved status then carries a
``mask_reapproval`` record (written only through
``fisheye.shared.keypoint_review_state.write_keypoint_mask_reapproval``)
listing each re-approved row, who re-approved it and when, with the digest of
its derivation pixels in every compared editable run, as the reviewer was
shown them. A differing row is
accepted while its pixels still have those digests; a later edit makes it
outdated again. ``ROW_PIXEL_DIGEST_RULE`` is defined here and nowhere else;
a record with an unknown schema or digest rule makes the version
unverifiable. Any ordinary review-status write drops the record.

``check_mask_derivation`` returns the answer and never raises for a data
problem; ``require_current_mask_derivation`` refuses anything but
``not_applicable`` or ``current``. Training export calls the latter.
``reapprove_mask_derived_rows`` is the only function here that writes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from fisheye.shared.keypoint_review_state import (
    KEYPOINT_REVIEW_STATUS_ATTR,
    MASK_REAPPROVAL_KEY,
    MASK_REAPPROVAL_SCHEMA_ID,
    MASK_REAPPROVAL_SCHEMA_VERSION,
    mask_reapproval_record_problems,
    write_keypoint_mask_reapproval,
)
from fisheye.shared.recovered_training_review_contract import (
    NATIVE_HEAD_SOURCE_KEYPOINTS,
    NATIVE_HEAD_SOURCE_MASKS,
    NATIVE_REVIEW_SCHEMA,
    REVIEW_SCHEMA,
    native_head_source,
)

NOT_APPLICABLE = "not_applicable"
CURRENT = "current"
OUTDATED = "outdated"
# The version is mask-derived but its derivation pixels or editable masks
# cannot be found or matched; export refuses rather than guesses.
UNVERIFIABLE = "unverifiable"

MASK_DERIVED_SCHEMAS = (REVIEW_SCHEMA, NATIVE_REVIEW_SCHEMA)
DERIVATION_CHANNELS = {
    NATIVE_HEAD_SOURCE_KEYPOINTS: ("subject_body", "swim_bladder"),
    NATIVE_HEAD_SOURCE_MASKS: ("subject_body", "swim_bladder", "eye_left", "eye_right"),
}
# The digest of one row's derivation pixels in one mask run: sha256 over a
# canonical JSON header naming this rule, the channels (in DERIVATION_CHANNELS
# order), the (channels, height, width) shape and dtype, then a newline, then
# the pixels as C-ordered uint8 bytes. A new rule needs a new id.
ROW_PIXEL_DIGEST_RULE = "palette.mask_derivation_row_pixels.v1"
KNOWN_ROW_PIXEL_DIGEST_RULES = frozenset({ROW_PIXEL_DIGEST_RULE})
_ROW_IDENTITY_ARRAYS = (
    "frame_indices",
    "source_crop_row_ids",
    "source_training_crop_row_ids",
    "source_merged_row",
)
_REFRESH_PROOF_KEY = "mask_apply_refresh"
# Rows a geometry upgrade copied unchanged from an earlier seed although their
# masks had changed: those labels come from the earlier seed's mask snapshot.
_UPGRADE_KEY = "geometry_upgrade"
_SEALED_BLOCK_ROWS = 32
_REPORTED_ROWS = 5


@dataclass(frozen=True)
class OutdatedRow:
    roi_idx: int
    identity: Mapping[str, int]
    channels: tuple[str, ...]
    against_runs: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "roi_idx": self.roi_idx,
            **dict(self.identity),
            "channels": list(self.channels),
            "against_runs": list(self.against_runs),
        }


@dataclass(frozen=True)
class MaskDerivationCheck:
    status: str
    run: str
    reason: str
    head_source: str | None = None
    channels: tuple[str, ...] = ()
    sealed_mask_run: str | None = None
    compared_runs: tuple[str, ...] = ()
    outdated_rows: tuple[OutdatedRow, ...] = field(default_factory=tuple)
    # Rows whose derivation pixels differ from the sealed ones but that a
    # mask re-approval record accepts (their pixels are as re-approved).
    reapproved_rows: tuple[OutdatedRow, ...] = field(default_factory=tuple)

    @property
    def exportable(self) -> bool:
        return self.status in (NOT_APPLICABLE, CURRENT)

    @property
    def changed_channels(self) -> tuple[str, ...]:
        seen = {name for row in self.outdated_rows for name in row.channels}
        return tuple(name for name in self.channels if name in seen)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "run": self.run,
            "reason": self.reason,
            "head_source": self.head_source,
            "channels": list(self.channels),
            "sealed_mask_run": self.sealed_mask_run,
            "compared_runs": list(self.compared_runs),
            "changed_channels": list(self.changed_channels),
            "outdated_row_count": len(self.outdated_rows),
            "outdated_rows": [row.as_dict() for row in self.outdated_rows],
            "reapproved_row_count": len(self.reapproved_rows),
            "reapproved_rows": [row.as_dict() for row in self.reapproved_rows],
        }


class OutdatedMaskDerivationError(ValueError):
    """A mask-derived keypoint version is not current with its masks."""

    def __init__(self, check: MaskDerivationCheck):
        self.check = check
        super().__init__(refusal_message(check))


class MaskReapprovalError(ValueError):
    """Row digests cannot be given, or a re-approval cannot be recorded."""


def derivation_head_source(binding: Any) -> str:
    """Head source of a version's source binding; ``keypoints`` when absent."""
    return native_head_source(binding if isinstance(binding, Mapping) else {})


def _run_name(path: Any) -> str:
    return str(path or "").strip().strip("/").split("/")[-1]


def _group(root: Any, path: str):
    try:
        return root[path] if path in root else None
    except (KeyError, ValueError):
        return None


def _labels(group: Any) -> tuple[str, ...]:
    return tuple(str(name) for name in (group.attrs.get("mask_labels") or ()))


def _identity(group: Any, rows: int) -> dict[str, np.ndarray]:
    out = {}
    for name in _ROW_IDENTITY_ARRAYS:
        if name in group:
            values = np.asarray(group[name][:])
            if values.shape == (rows,):
                out[name] = values
    return out


def _paired_editable_runs(root: Any, pose: Any, sealed_name: str) -> list[str]:
    parent = _group(root, "refined_subject_masks_runs")
    if parent is None:
        return []
    binding = pose.attrs.get("source_bindings")
    return sorted(
        str(name)
        for name, group in parent.groups()
        if group.attrs.get("source_subject_mask_run") == sealed_name
        and group.attrs.get("schema_id") == pose.attrs.get("schema_id")
        and group.attrs.get("source_bindings") == binding
    )


def _source_editable_run(binding: Mapping[str, Any]) -> str | None:
    """The editable run this version's sealed pixels were snapshotted from."""
    proof = binding.get(_REFRESH_PROOF_KEY)
    if isinstance(proof, Mapping):
        return str(proof.get("source_mask_run") or "") or None
    snapshot = binding.get("refined_mask_snapshot")
    if isinstance(snapshot, Mapping):
        return str(snapshot.get("run_path") or "") or None
    return None


@dataclass(frozen=True)
class _Derivation:
    """What a mask-derived version was derived from (metadata and shapes only)."""

    name: str
    pose: Any
    binding: Mapping[str, Any]
    head_source: str
    channels: tuple[str, ...]
    sealed: Any
    sealed_labels: tuple[str, ...]
    sealed_mask_run: str
    compared: tuple[str, ...]
    rows: int

    @property
    def common(self) -> dict[str, Any]:
        return {
            "head_source": self.head_source,
            "channels": self.channels,
            "sealed_mask_run": self.sealed_mask_run,
            "compared_runs": self.compared,
        }


def _resolve(root: Any, run: Any, run_name: str | None) -> _Derivation | MaskDerivationCheck:
    """The version's derivation, or the not-applicable/unverifiable answer.

    Reads attributes and array shapes only, never pixels.
    """
    if isinstance(run, str):
        name = _run_name(run)
        pose = _group(root, f"refined_keypoints_runs/{name}")
        if pose is None:
            return MaskDerivationCheck(NOT_APPLICABLE, name, "not a refined keypoint run")
    else:
        pose = run
        name = run_name or _run_name(getattr(run, "path", "") or getattr(run, "name", ""))
    if pose.attrs.get("schema_id") not in MASK_DERIVED_SCHEMAS:
        return MaskDerivationCheck(NOT_APPLICABLE, name, "not a mask-derived tail version")

    def unverifiable(reason, **kwargs):
        return MaskDerivationCheck(UNVERIFIABLE, name, reason, **kwargs)

    binding = pose.attrs.get("source_bindings")
    if not isinstance(binding, Mapping):
        return unverifiable("the version has no source binding")
    try:
        head_source = derivation_head_source(binding)
    except ValueError as exc:
        return unverifiable(str(exc))
    channels = DERIVATION_CHANNELS[head_source]
    sealed_name = _run_name(pose.attrs.get("source_subject_mask_run"))
    common = {"head_source": head_source, "channels": channels}
    if not sealed_name:
        return unverifiable("the version names no sealed derivation mask run", **common)
    sealed = _group(root, f"subject_mask_runs/{sealed_name}")
    common["sealed_mask_run"] = f"subject_mask_runs/{sealed_name}"
    if sealed is None or "masks_roi" not in sealed:
        return unverifiable("the sealed derivation masks are missing", **common)
    editable = _paired_editable_runs(root, pose, sealed_name)
    if len(editable) != 1:
        return unverifiable(
            f"expected exactly one editable mask run paired with {sealed_name}, "
            f"found {len(editable)}",
            **common,
        )
    compared = [f"refined_subject_masks_runs/{editable[0]}"]
    source = _source_editable_run(binding)
    if source:
        compared.append(source)
    common["compared_runs"] = tuple(compared)
    if "keypoints_roi" not in pose:
        return unverifiable("the version has no keypoints_roi", **common)
    rows = int(pose["keypoints_roi"].shape[0])
    sealed_masks = sealed["masks_roi"]
    sealed_labels = _labels(sealed)
    if (
        sealed_masks.ndim != 4
        or sealed_masks.shape[0] != rows
        or len(sealed_labels) != sealed_masks.shape[1]
        or any(channel not in sealed_labels for channel in channels)
    ):
        return unverifiable("the sealed derivation masks do not match the version", **common)
    return _Derivation(
        name=name,
        pose=pose,
        binding=binding,
        head_source=head_source,
        channels=channels,
        sealed=sealed,
        sealed_labels=sealed_labels,
        sealed_mask_run=common["sealed_mask_run"],
        compared=tuple(compared),
        rows=rows,
    )


def _open_compared(root: Any, derivation: _Derivation, path: str):
    """``(group, masks_roi, labels)`` of a compared editable run, or why not."""
    group = _group(root, path)
    if group is None or "masks_roi" not in group:
        return f"editable mask run {path} is missing"
    labels = _labels(group)
    masks = group["masks_roi"]
    if (
        masks.shape != derivation.sealed["masks_roi"].shape
        or any(channel not in labels for channel in derivation.channels)
    ):
        return f"editable mask run {path} does not match the sealed masks"
    return group, masks, labels


def _row_pixel_digest(pixels: Any, channels: tuple[str, ...]) -> str:
    """``ROW_PIXEL_DIGEST_RULE`` applied to one row's ``(channels, H, W)`` pixels."""
    values = np.asarray(pixels)
    if values.ndim != 3 or values.shape[0] != len(channels):
        raise MaskReapprovalError(
            f"row pixels of shape {values.shape} do not hold the channels {list(channels)}"
        )
    if values.dtype != np.uint8:
        cast = values.astype(np.uint8)
        if not np.array_equal(cast, values):
            raise MaskReapprovalError(f"mask pixels of dtype {values.dtype} are not uint8 values")
        values = cast
    header = json.dumps(
        {
            "rule": ROW_PIXEL_DIGEST_RULE,
            "channels": list(channels),
            "shape": [int(n) for n in values.shape],
            "dtype": "uint8",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(header.encode("utf-8") + b"\n")
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def _read_row_digests(masks: Any, labels: tuple[str, ...], channels, rows) -> dict[int, str]:
    """Digests of ``rows`` in one run, reading each touched row chunk once.

    For each physical row chunk holding a requested row, reads the span from
    the first to the last requested row in that chunk, derivation channels
    only (orthogonal selection), so no chunk is decoded twice.
    """
    indices = [labels.index(channel) for channel in channels]
    chunk = max(1, int(masks.chunks[0]))
    by_chunk: dict[int, list[int]] = {}
    for row in sorted(set(rows)):
        by_chunk.setdefault(row // chunk, []).append(row)
    out = {}
    for members in by_chunk.values():
        start, stop = members[0], members[-1] + 1
        block = np.asarray(masks.oindex[start:stop, indices])
        for row in members:
            out[row] = _row_pixel_digest(block[row - start], channels)
        del block
    return out


def mask_run_row_pixel_digests(
    masks: Any, labels: Iterable[str], channels: Iterable[str], rows: Iterable[int]
) -> dict[int, str]:
    """``ROW_PIXEL_DIGEST_RULE`` digests of ``rows`` of one mask run, ``channels`` only.

    For a derivation that reads an editable mask run directly and keeps no
    sealed copy of its pixels (boxes centred on a mask's centre): it records
    these digests when it derives, and the same call later says whether a row
    was corrected since. ``masks`` is the run's ``masks_roi`` ``(N, C, H, W)``
    and ``labels`` its channel names. Reads each touched row chunk once.
    """
    return _read_row_digests(
        masks, tuple(str(name) for name in labels), tuple(str(name) for name in channels),
        [int(row) for row in rows],
    )


def _digests(derivation: _Derivation, opened: Mapping[str, Any], rows) -> dict[int, dict[str, str]]:
    per_run = {
        path: _read_row_digests(masks, labels, derivation.channels, rows)
        for path, (_, masks, labels) in opened.items()
    }
    return {row: {path: per_run[path][row] for path in derivation.compared} for row in rows}


def _row_indices(rows: Iterable[Any], total: int) -> list[int]:
    out = []
    for value in rows:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise MaskReapprovalError(f"row {value!r} is not a row index")
        index = int(value)
        if not 0 <= index < total:
            raise MaskReapprovalError(f"row {index} is outside the version's {total} rows")
        out.append(index)
    return sorted(set(out))


def mask_derivation_row_digests(
    root: Any, run: Any, rows: Iterable[int], *, run_name: str | None = None
) -> dict[int, dict[str, str]]:
    """Digest of each requested row's derivation pixels in every compared run.

    Returns ``{roi_idx: {compared run path: sha256 hex}}`` under
    ``ROW_PIXEL_DIGEST_RULE``. The compared runs are the version's paired
    editable run and, where it has one, the editable run it was taken from
    (``MaskDerivationCheck.compared_runs``). Raises ``MaskReapprovalError``
    for a run that is not a mask-derived tail version, a version whose
    derivation cannot be resolved, a row out of range, or a compared run whose
    row identity differs from the version's in a requested row.

    Reads attributes and shapes, the identity entries of the requested rows,
    and for each compared run only the row chunks holding requested rows,
    derivation channels only. The sealed pixels are not read.
    """
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):
        raise MaskReapprovalError(
            f"Refined keypoint run {derivation.run!r} has no mask derivation digests "
            f"({derivation.status}): {derivation.reason}."
        )
    wanted = _row_indices(rows, derivation.rows)
    opened = _open_compared_for_rows(root, derivation, wanted)
    return _digests(derivation, opened, wanted) if wanted else {}


def _open_compared_for_rows(root: Any, derivation: _Derivation, wanted: list[int]) -> dict[str, Any]:
    """Every compared run, opened; refuses one whose row identity differs in ``wanted``."""
    opened = {}
    for path in derivation.compared:
        found = _open_compared(root, derivation, path)
        if isinstance(found, str):
            raise MaskReapprovalError(f"Refined keypoint run {derivation.name!r}: {found}.")
        group = found[0]
        for name in _ROW_IDENTITY_ARRAYS:
            if name not in derivation.pose or name not in group:
                continue
            ours, theirs = derivation.pose[name], group[name]
            if ours.shape != (derivation.rows,) or theirs.shape != (derivation.rows,):
                continue
            if wanted and not np.array_equal(
                np.asarray(ours.oindex[wanted]), np.asarray(theirs.oindex[wanted])
            ):
                raise MaskReapprovalError(
                    f"Refined keypoint run {derivation.name!r}: editable mask run {path} "
                    f"rows do not match the version ({name})."
                )
        opened[path] = found
    return opened


def mask_derivation_compared_runs(
    root: Any, run: Any, *, run_name: str | None = None
) -> tuple[str, ...]:
    """The editable mask runs a mask-derived version is compared with.

    Empty for a run that is not a mask-derived tail version or whose
    derivation cannot be resolved (``check_mask_derivation`` says why).
    Reads attributes and array shapes only, never pixels.
    """
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):
        return tuple(derivation.compared_runs)
    return derivation.compared


def mask_derivation_row_pixels(
    root: Any, run: Any, row: int, *, run_name: str | None = None
) -> dict[str, tuple[np.ndarray, str]]:
    """One row's current derivation pixels in every compared run, with their digests.

    Returns ``{compared run path: (pixels, digest)}``: ``pixels`` is the row's
    ``(channels, H, W)`` uint8 derivation channels in ``DERIVATION_CHANNELS``
    order and ``digest`` is ``ROW_PIXEL_DIGEST_RULE`` applied to exactly those
    pixels, so a caller that shows them can bind the digests to what it
    showed. The digests equal ``mask_derivation_row_digests`` for the row.
    Refuses like ``mask_derivation_row_digests``. Read-only.
    """
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):
        raise MaskReapprovalError(
            f"Refined keypoint run {derivation.run!r} has no mask derivation pixels "
            f"({derivation.status}): {derivation.reason}."
        )
    (index,) = _row_indices([row], derivation.rows)
    opened = _open_compared_for_rows(root, derivation, [index])
    out = {}
    for path in derivation.compared:
        _, masks, labels = opened[path]
        channels = [labels.index(channel) for channel in derivation.channels]
        pixels = np.asarray(masks.oindex[index:index + 1, channels])[0]
        digest = _row_pixel_digest(pixels, derivation.channels)
        out[path] = (np.asarray(pixels, dtype=np.uint8), digest)
    return out


def check_mask_derivation(
    root: Any, run: Any, *, run_name: str | None = None
) -> MaskDerivationCheck:
    """Whether keypoint ``run`` (a refined run name, or any keypoint group) is current.

    ``root`` is the archive holding the run. ``run_name`` names a group in
    messages when the group was opened on its own (its path is then empty).

    Reads one derivation channel at a time: one row chunk of the editable run
    (which may span many rows), compared against the sealed pixels in blocks
    of at most 32 rows (or one sealed chunk). Peak memory is one editable
    chunk of one channel plus one small sealed block, never two full copies.
    When rows differ and the status carries a mask re-approval record, the
    recorded rows among them are read again (``mask_derivation_row_digests``).
    """
    return _check(root, run, run_name, None)


def check_mask_derivation_rows(
    root: Any, run: Any, rows: Iterable[int], *, run_name: str | None = None
) -> MaskDerivationCheck:
    """``check_mask_derivation`` restricted to ``rows``: the same answer for those rows only.

    Resolution, row identity checks, geometry-upgrade baselines and the
    mask re-approval record are handled exactly as in the full check, and
    each listed row is compared by the same code on the same derivation
    channels. Rows not listed are not read and never reported, so
    ``current`` here means only that no listed row is outdated. Reads only
    the listed rows of the sealed and compared ``masks_roi`` (each row chunk
    holding listed rows is read once, listed rows only). For callers that
    know which rows can differ (``mask_derivation_edited_rows``); export and
    review use the full check.
    """
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):
        return derivation
    return _check(root, run, run_name, _row_indices(rows, derivation.rows))


def mask_derivation_edited_rows(
    root: Any, run: Any, *, run_name: str | None = None
) -> tuple[list[int] | None, str | None]:
    """Rows of a mask-derived version whose derivation pixels can differ, from ``edit_applied``.

    Returns ``(rows, None)``, or ``(None, reason)`` when that cannot be
    established and the full check is needed. The premise: every compared
    editable run was seeded from this version's sealed masks and is written
    only by the mask editor's Apply, which sets ``edit_applied[row, c]``
    exactly when the row's channel differs from that seed. Then a row whose
    ``edit_applied`` is false in every compared run holds the sealed pixels.
    The premise is refused (``reason``) for a version that does not resolve,
    a compared run seeded from another mask run (the source run of a
    regenerated version) or from several, a derivation channel with stored
    seed masks, and an ``edit_applied`` that is missing, not bool, not
    ``(rows, channels)`` or of another row count than ``masks_roi``. Rows a
    geometry upgrade kept from earlier masks are always included. Reads
    attributes, shapes and ``edit_applied`` only. A write to ``masks_roi``
    that bypasses the Apply path is not seen; the full check sees it.
    """
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):
        return None, f"the version is {derivation.status}: {derivation.reason}"
    sealed_name = _run_name(derivation.sealed_mask_run)
    candidates: set[int] = set()
    for path in derivation.compared:
        group = _group(root, path)
        if group is None or "masks_roi" not in group:
            return None, f"editable mask run {path} is missing"
        if _run_name(group.attrs.get("source_subject_mask_run")) != sealed_name:
            return None, (
                f"editable mask run {path} was not seeded from the sealed masks "
                f"{derivation.sealed_mask_run}, so its edit_applied does not say which rows "
                "differ from them"
            )
        if group.attrs.get("source_component_sources"):
            return None, f"editable mask run {path} was seeded from several mask runs"
        components = group.get("components")
        for channel in derivation.channels:
            component = components.get(channel) if components is not None else None
            if component is not None and "source_seed_masks_roi" in component:
                return None, (
                    f"editable mask run {path} compares {channel} edits with stored seed masks"
                )
        if "edit_applied" not in group:
            return None, f"editable mask run {path} has no edit_applied"
        edited, masks = group["edit_applied"], group["masks_roi"]
        if edited.dtype != np.bool_:
            return None, f"editable mask run {path} edit_applied is {edited.dtype}, not bool"
        if edited.ndim != 2 or int(edited.shape[1]) != int(masks.shape[1]):
            return None, (
                f"editable mask run {path} edit_applied has shape {tuple(edited.shape)}, not "
                f"(rows, {int(masks.shape[1])} channels)"
            )
        if int(edited.shape[0]) != int(masks.shape[0]):
            return None, (
                f"editable mask run {path} edit_applied has {int(edited.shape[0])} rows, "
                f"masks_roi {int(masks.shape[0])}"
            )
        flags = np.asarray(edited[:], dtype=bool).any(axis=1)
        candidates.update(int(row) for row in np.flatnonzero(flags))
    proof = derivation.binding.get(_REFRESH_PROOF_KEY)
    upgrade = proof.get(_UPGRADE_KEY) if isinstance(proof, Mapping) else None
    if isinstance(upgrade, Mapping):
        candidates.update(int(key) for key in upgrade.get("non_target_mask_changed_rows") or ())
    return sorted(row for row in candidates if 0 <= row < derivation.rows), None


def _channel_blocks(masks, sealed_masks, current_index, sealed_index, baselines, sealed, total, rows):
    """``(row indices, current pixels, derived-from pixels)`` blocks of one channel.

    ``rows=None`` walks every row: one editable row chunk at a time, compared
    against the sealed pixels in blocks of at most ``_SEALED_BLOCK_ROWS``
    rows (or one sealed chunk). Otherwise only the listed rows, grouped by
    editable row chunk, each group read once (orthogonal selection). Rows
    whose baseline is not the sealed run take their pixels from it.
    """
    outer = max(1, int(masks.chunks[0]))
    if rows is None:
        # One chunk of the editable run at a time (its chunks may span
        # many rows), compared against the sealed pixels in small blocks.
        inner = max(1, min(outer, max(int(sealed_masks.chunks[0]), _SEALED_BLOCK_ROWS)))
        for start in range(0, total, outer):
            stop = min(total, start + outer)
            current = np.asarray(masks[start:stop, current_index])
            for sub in range(start, stop, inner):
                sub_stop = min(stop, sub + inner)
                derived_from = np.asarray(sealed_masks[sub:sub_stop, sealed_index])
                for row in range(sub, sub_stop):
                    if baselines[row] is not sealed:
                        derived_from[row - sub] = baselines[row]["masks_roi"][row, sealed_index]
                yield range(sub, sub_stop), current[sub - start:sub_stop - start], derived_from
            del current
        return
    groups: dict[int, list[int]] = {}
    for row in rows:
        groups.setdefault(row // outer, []).append(row)
    for members in groups.values():
        current = np.asarray(masks.oindex[members, current_index])
        derived_from = np.asarray(sealed_masks.oindex[members, sealed_index])
        for offset, row in enumerate(members):
            if baselines[row] is not sealed:
                derived_from[offset] = baselines[row]["masks_roi"][row, sealed_index]
        yield members, current, derived_from
        del current, derived_from


def _check(root: Any, run: Any, run_name: str | None, compare_rows) -> MaskDerivationCheck:
    """The currency check; ``compare_rows`` (sorted, in range) restricts the comparison."""
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):
        return derivation
    name, pose, binding = derivation.name, derivation.pose, derivation.binding
    channels, rows, common = derivation.channels, derivation.rows, derivation.common
    sealed, sealed_labels = derivation.sealed, derivation.sealed_labels
    sealed_masks = sealed["masks_roi"]

    def unverifiable(reason):
        return MaskDerivationCheck(UNVERIFIABLE, name, reason, **common)

    pose_identity = _identity(pose, rows)
    if any(
        not np.array_equal(values, pose_identity[key])
        for key, values in _identity(sealed, rows).items()
        if key in pose_identity
    ):
        return unverifiable("sealed mask rows do not match the version's rows")

    baselines = {row: sealed for row in range(rows)}
    proof = binding.get(_REFRESH_PROOF_KEY)
    upgrade = proof.get(_UPGRADE_KEY) if isinstance(proof, Mapping) else None
    if isinstance(upgrade, Mapping) and upgrade.get("non_target_mask_changed_rows"):
        seed = _group(root, str(upgrade.get("source_seed_run") or ""))
        earlier_name = _run_name(seed.attrs.get("source_subject_mask_run")) if seed is not None else ""
        earlier = _group(root, f"subject_mask_runs/{earlier_name}") if earlier_name else None
        if earlier is None or "masks_roi" not in earlier or _labels(earlier) != sealed_labels:
            return unverifiable(
                "a geometry upgrade kept rows derived from earlier masks that cannot be found"
            )
        for key in upgrade["non_target_mask_changed_rows"]:
            baselines[int(key)] = earlier

    changed: dict[int, dict[str, set[str]]] = {}
    opened = {}
    for path in derivation.compared:
        found = _open_compared(root, derivation, path)
        if isinstance(found, str):
            return unverifiable(found)
        group, masks, labels = found
        if any(
            not np.array_equal(values, pose_identity[key])
            for key, values in _identity(group, rows).items()
            if key in pose_identity
        ):
            return unverifiable(f"editable mask run {path} rows do not match the version")
        opened[path] = found
        for channel in channels:
            blocks = _channel_blocks(
                masks, sealed_masks, labels.index(channel), sealed_labels.index(channel),
                baselines, sealed, rows, compare_rows,
            )
            for block_rows, current, derived_from in blocks:
                differs = np.any(current != derived_from, axis=(1, 2))
                for offset in np.flatnonzero(differs):
                    changed.setdefault(int(block_rows[offset]), {}).setdefault(channel, set()).add(path)
    if not changed:
        return MaskDerivationCheck(CURRENT, name, "derivation channels unchanged", **common)
    outdated = tuple(
        OutdatedRow(
            roi_idx=row,
            identity={key: int(values[row]) for key, values in pose_identity.items()},
            channels=tuple(c for c in channels if c in changed[row]),
            against_runs=tuple(sorted({p for paths in changed[row].values() for p in paths})),
        )
        for row in sorted(changed)
    )
    reason = "masks the labels were derived from have since been corrected"
    status = pose.attrs.get(KEYPOINT_REVIEW_STATUS_ATTR)
    if not isinstance(status, Mapping) or MASK_REAPPROVAL_KEY not in status:
        return MaskDerivationCheck(OUTDATED, name, reason, outdated_rows=outdated, **common)
    return _with_reapproval(derivation, status[MASK_REAPPROVAL_KEY], outdated, opened, reason)


def _with_reapproval(derivation, record, outdated, opened, reason) -> MaskDerivationCheck:
    """The answer for differing ``outdated`` rows given a re-approval ``record``."""
    name, common = derivation.name, derivation.common
    schema = (
        (record.get("schema_id"), record.get("schema_version"))
        if isinstance(record, Mapping)
        else None
    )
    known = schema == (MASK_REAPPROVAL_SCHEMA_ID, MASK_REAPPROVAL_SCHEMA_VERSION)
    if not known or isinstance(schema[1], bool):
        found = (
            f"{schema[0]!r} version {schema[1]!r}" if schema else type(record).__name__
        )
        return MaskDerivationCheck(
            UNVERIFIABLE, name, f"the mask re-approval record has an unknown schema ({found})",
            **common,
        )
    problems = mask_reapproval_record_problems(record)
    if problems:
        return MaskDerivationCheck(
            UNVERIFIABLE, name,
            "the mask re-approval record is malformed: " + "; ".join(problems), **common,
        )
    if record["digest_rule"] not in KNOWN_ROW_PIXEL_DIGEST_RULES:
        return MaskDerivationCheck(
            UNVERIFIABLE, name,
            f"the mask re-approval record uses an unknown digest rule {record['digest_rule']!r}",
            **common,
        )
    if (
        record["head_source"] != derivation.head_source
        or tuple(record["channels"]) != derivation.channels
        or record["sealed_mask_run"] != derivation.sealed_mask_run
    ):
        return MaskDerivationCheck(
            OUTDATED, name,
            reason + "; the mask re-approval record was made for another derivation "
            "(head source, channels or sealed mask run differ) and accepts no rows",
            outdated_rows=outdated, **common,
        )
    recorded = {int(row["roi_idx"]): dict(row["runs"]) for row in record["rows"]}
    candidates = [
        row.roi_idx for row in outdated
        if set(recorded.get(row.roi_idx, ())) == set(derivation.compared)
    ]
    try:
        current = _digests(derivation, opened, candidates) if candidates else {}
    except MaskReapprovalError as exc:
        return MaskDerivationCheck(UNVERIFIABLE, name, str(exc), **common)
    accepted = {row for row in candidates if current[row] == recorded[row]}
    kept = tuple(row for row in outdated if row.roi_idx not in accepted)
    reapproved = tuple(row for row in outdated if row.roi_idx in accepted)
    if not kept:
        return MaskDerivationCheck(
            CURRENT, name,
            f"current; {len(reapproved)} row(s) re-approved against corrected masks",
            reapproved_rows=reapproved, **common,
        )
    return MaskDerivationCheck(
        OUTDATED, name, reason, outdated_rows=kept, reapproved_rows=reapproved, **common
    )


def refusal_message(check: MaskDerivationCheck) -> str:
    if check.status == UNVERIFIABLE:
        return (
            f"Refined keypoint run {check.run!r} was derived from masks, and whether it "
            f"is current with them cannot be checked: {check.reason}. Remake the version "
            "from the current masks, or give this run another review state."
        )
    shown = ", ".join(
        f"roi {row.roi_idx} (frame {row.identity.get('frame_indices', '?')}: "
        + "/".join(row.channels)
        + ")"
        for row in check.outdated_rows[:_REPORTED_ROWS]
    )
    more = len(check.outdated_rows) - _REPORTED_ROWS
    reapproved = (
        f"{len(check.reapproved_rows)} other row(s) were re-approved against the "
        "corrected masks and are accepted. "
        if check.reapproved_rows
        else ""
    )
    return (
        f"Refined keypoint run {check.run!r} is outdated: its labels were derived from "
        f"masks that have since been corrected ({', '.join(check.changed_channels)}) in "
        f"{len(check.outdated_rows)} row(s): {shown}"
        + (f" and {more} more" if more > 0 else "")
        + f". Compared {check.sealed_mask_run} with {', '.join(check.compared_runs)}. "
        + reapproved
        + "Remake the version from the corrected masks (a mask Apply in the labeling web "
        "app publishes a successor through fisheye.training.mask_tail_apply_refresh; "
        "otherwise run fisheye.training.native_mask_tail_review or "
        "fisheye.training.recover_merged_subject_masks with --refined-mask-run), "
        "approve its labels again against the corrected masks (this is done in the "
        "labeling web app), or give this run another review state."
    )


def require_current_mask_derivation(
    root: Any, run: Any, *, run_name: str | None = None
) -> MaskDerivationCheck:
    """``check_mask_derivation``, refusing an outdated or unverifiable version."""
    check = check_mask_derivation(root, run, run_name=run_name)
    if not check.exportable:
        raise OutdatedMaskDerivationError(check)
    return check


def _served_digests(served: Any) -> dict[int, dict[str, str]]:
    if not isinstance(served, Mapping):
        raise MaskReapprovalError("served digests must map roi_idx to {run path: digest}")
    out: dict[int, dict[str, str]] = {}
    for key, runs in served.items():
        if isinstance(key, (bool, np.bool_)) or not (
            isinstance(key, (int, np.integer)) or (isinstance(key, str) and key.isdigit())
        ):
            raise MaskReapprovalError(f"served row {key!r} is not a row index")
        if not isinstance(runs, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in runs.items()
        ):
            raise MaskReapprovalError(f"served digests of row {key!r} are not {{run path: digest}}")
        if int(key) in out:
            raise MaskReapprovalError(f"served row {int(key)} is given twice")
        out[int(key)] = dict(runs)
    return out


def reapprove_mask_derived_rows(
    root: Any,
    run: Any,
    *,
    reviewer: str,
    served_digests: Mapping[Any, Mapping[str, str]],
    run_name: str | None = None,
) -> dict[str, Any]:
    """Record that ``reviewer`` approved an outdated version's labels again.

    ``served_digests`` maps each re-approved roi_idx to its digests as
    ``mask_derivation_row_digests`` gave them when the row was shown to the
    reviewer. ``root`` must be open for writing. Each row re-approved now is
    recorded with ``reviewer`` and the current UTC time.

    Refuses (``MaskReapprovalError``) unless the version is ``outdated``; the
    served rows are exactly its outdated rows; each served row names exactly
    the compared runs; and every served digest equals the row's current digest
    (the masks have not changed since the reviewer saw them). The shared
    writer then refuses unless the run is ``approved``. Rows an earlier record
    still accepts are carried into the new record unchanged, with their own
    reviewer and time. Writes only the
    ``mask_reapproval`` entry of the review status; returns the record.
    """
    reviewer_text = str(reviewer or "").strip()
    if not reviewer_text:
        raise MaskReapprovalError("a mask re-approval needs a reviewer")
    served = _served_digests(served_digests)
    check = check_mask_derivation(root, run, run_name=run_name)
    label = f"Refined keypoint run {check.run!r}"
    if check.status != OUTDATED:
        raise MaskReapprovalError(
            f"{label} cannot be re-approved against corrected masks: it is "
            f"{check.status} ({check.reason})."
        )
    outdated = [row.roi_idx for row in check.outdated_rows]
    missing = sorted(set(outdated) - set(served))
    extra = sorted(set(served) - set(outdated))
    if missing or extra:
        raise MaskReapprovalError(
            f"{label}: the re-approved rows must be exactly its outdated rows {outdated}; "
            f"not re-approved: {missing}; not outdated: {extra}."
        )
    compared = set(check.compared_runs)
    wrong = sorted(row for row in outdated if set(served[row]) != compared)
    if wrong:
        raise MaskReapprovalError(
            f"{label}: served digests of rows {wrong} do not name exactly the compared "
            f"runs {list(check.compared_runs)}."
        )
    current = mask_derivation_row_digests(root, run, outdated, run_name=run_name)
    stale = sorted(row for row in outdated if current[row] != served[row])
    if stale:
        raise MaskReapprovalError(
            f"{label}: the masks of rows {stale} changed after they were shown to the "
            "reviewer; show them again before re-approving."
        )
    derivation = _resolve(root, run, run_name)
    if isinstance(derivation, MaskDerivationCheck):  # pragma: no cover - checked above
        raise MaskReapprovalError(f"{label}: {derivation.reason}.")
    now_utc = datetime.now(timezone.utc).isoformat()
    rows = {
        row: {
            "roi_idx": row,
            "runs": {path: current[row][path] for path in derivation.compared},
            "reapproved_by": reviewer_text,
            "reapproved_at_utc": now_utc,
        }
        for row in outdated
    }
    if check.reapproved_rows:
        # Rows an earlier record still accepts keep their entry exactly:
        # digests, reviewer and time. A row whose masks changed since is
        # outdated, so it is not carried but re-approved now.
        previous = derivation.pose.attrs[KEYPOINT_REVIEW_STATUS_ATTR][MASK_REAPPROVAL_KEY]
        carried = {row.roi_idx for row in check.reapproved_rows}
        rows.update(
            (int(entry["roi_idx"]), {**entry, "runs": dict(entry["runs"])})
            for entry in previous["rows"]
            if int(entry["roi_idx"]) in carried
        )
    record = {
        "schema_id": MASK_REAPPROVAL_SCHEMA_ID,
        "schema_version": MASK_REAPPROVAL_SCHEMA_VERSION,
        "digest_rule": ROW_PIXEL_DIGEST_RULE,
        "head_source": derivation.head_source,
        "channels": list(derivation.channels),
        "sealed_mask_run": derivation.sealed_mask_run,
        "rows": [rows[row] for row in sorted(rows)],
    }
    try:
        stored = write_keypoint_mask_reapproval(derivation.pose.attrs, record)
    except ValueError as exc:
        raise MaskReapprovalError(f"{label}: {exc}") from exc
    return dict(stored[MASK_REAPPROVAL_KEY])
