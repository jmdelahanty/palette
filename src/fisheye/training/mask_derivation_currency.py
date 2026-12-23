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

``check_mask_derivation`` returns the answer and never raises for a data
problem; ``require_current_mask_derivation`` refuses anything but
``not_applicable`` or ``current``. Training export calls the latter. Nothing
here writes to a zarr.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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
        }


class OutdatedMaskDerivationError(ValueError):
    """A mask-derived keypoint version is not current with its masks."""

    def __init__(self, check: MaskDerivationCheck):
        self.check = check
        super().__init__(refusal_message(check))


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
    pose_identity = _identity(pose, rows)
    if any(
        not np.array_equal(values, pose_identity[key])
        for key, values in _identity(sealed, rows).items()
        if key in pose_identity
    ):
        return unverifiable("sealed mask rows do not match the version's rows", **common)

    baselines = {row: sealed for row in range(rows)}
    proof = binding.get(_REFRESH_PROOF_KEY)
    upgrade = proof.get(_UPGRADE_KEY) if isinstance(proof, Mapping) else None
    if isinstance(upgrade, Mapping) and upgrade.get("non_target_mask_changed_rows"):
        seed = _group(root, str(upgrade.get("source_seed_run") or ""))
        earlier_name = _run_name(seed.attrs.get("source_subject_mask_run")) if seed is not None else ""
        earlier = _group(root, f"subject_mask_runs/{earlier_name}") if earlier_name else None
        if earlier is None or "masks_roi" not in earlier or _labels(earlier) != sealed_labels:
            return unverifiable(
                "a geometry upgrade kept rows derived from earlier masks that cannot be found",
                **common,
            )
        for key in upgrade["non_target_mask_changed_rows"]:
            baselines[int(key)] = earlier

    changed: dict[int, dict[str, set[str]]] = {}
    for path in compared:
        group = _group(root, path)
        if group is None or "masks_roi" not in group:
            return unverifiable(f"editable mask run {path} is missing", **common)
        labels = _labels(group)
        masks = group["masks_roi"]
        if (
            masks.shape != sealed_masks.shape
            or any(channel not in labels for channel in channels)
        ):
            return unverifiable(f"editable mask run {path} does not match the sealed masks", **common)
        if any(
            not np.array_equal(values, pose_identity[key])
            for key, values in _identity(group, rows).items()
            if key in pose_identity
        ):
            return unverifiable(f"editable mask run {path} rows do not match the version", **common)
        for channel in channels:
            current_index = labels.index(channel)
            sealed_index = sealed_labels.index(channel)
            # One chunk of the editable run at a time (its chunks may span
            # many rows), compared against the sealed pixels in small blocks.
            outer = max(1, int(masks.chunks[0]))
            inner = max(1, min(outer, max(int(sealed_masks.chunks[0]), _SEALED_BLOCK_ROWS)))
            for start in range(0, rows, outer):
                stop = min(rows, start + outer)
                current = np.asarray(masks[start:stop, current_index])
                for sub in range(start, stop, inner):
                    sub_stop = min(stop, sub + inner)
                    derived_from = np.asarray(sealed_masks[sub:sub_stop, sealed_index])
                    for row in range(sub, sub_stop):
                        if baselines[row] is not sealed:
                            derived_from[row - sub] = baselines[row]["masks_roi"][row, sealed_index]
                    differs = np.any(
                        current[sub - start:sub_stop - start] != derived_from, axis=(1, 2)
                    )
                    for offset in np.flatnonzero(differs):
                        changed.setdefault(sub + int(offset), {}).setdefault(channel, set()).add(path)
                del current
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
    return MaskDerivationCheck(
        OUTDATED,
        name,
        "masks the labels were derived from have since been corrected",
        outdated_rows=outdated,
        **common,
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
    return (
        f"Refined keypoint run {check.run!r} is outdated: its labels were derived from "
        f"masks that have since been corrected ({', '.join(check.changed_channels)}) in "
        f"{len(check.outdated_rows)} row(s): {shown}"
        + (f" and {more} more" if more > 0 else "")
        + f". Compared {check.sealed_mask_run} with {', '.join(check.compared_runs)}. "
        "Remake the version from the corrected masks (a mask Apply in the labeling web "
        "app publishes a successor through fisheye.training.mask_tail_apply_refresh; "
        "otherwise run fisheye.training.native_mask_tail_review or "
        "fisheye.training.recover_merged_subject_masks with --refined-mask-run), or "
        "give this run another review state."
    )


def require_current_mask_derivation(
    root: Any, run: Any, *, run_name: str | None = None
) -> MaskDerivationCheck:
    """``check_mask_derivation``, refusing an outdated or unverifiable version."""
    check = check_mask_derivation(root, run, run_name=run_name)
    if not check.exportable:
        raise OutdatedMaskDerivationError(check)
    return check
