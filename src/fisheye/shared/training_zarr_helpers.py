"""Shared helpers for merged training-Zarr exporters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import zarr
from zarr.core.dtype import VariableLengthUTF8

from fisheye.registry.db import Registry, resolve_dataset_id
from fisheye.shared.type_conversions import normalize_attr as _as_text


def json_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(item) for item in raw if item]
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "ignore")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            payload = json.loads(text)
        except Exception:
            return []
        if isinstance(payload, list):
            return [str(item) for item in payload if item]
    return []


def json_dict(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "ignore")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            payload = json.loads(text)
        except Exception:
            return None
        if isinstance(payload, dict):
            return payload
    return None


def resolve_source_dataset_id(
    *,
    source_root: zarr.Group,
    source_path: Path,
    registry_path: Optional[Path],
) -> str:
    """Resolve source dataset identity with detect/keypoint-aligned precedence."""
    explicit_dataset_id = _as_text(source_root.attrs.get("dataset_id"))
    if explicit_dataset_id:
        return str(explicit_dataset_id)

    dataset_id, _ = resolve_dataset_id(source_root, source_path)

    if registry_path is not None:
        registry = Registry(registry_path)
        try:
            registered_dataset_id = registry.scan_zarr(source_path)
            if registered_dataset_id:
                return str(registered_dataset_id)
        finally:
            registry.close()

    return str(dataset_id)


def write_string_array(group: zarr.Group, name: str, values: Sequence[str]) -> zarr.Array:
    arr = group.create_array(
        name,
        shape=(int(len(values)),),
        dtype=VariableLengthUTF8(),
        chunks=(max(1, min(65536, int(len(values)) or 1)),),
        overwrite=True,
    )
    arr[:] = np.asarray([str(v) for v in values], dtype=object)
    return arr


def normalized_split_ratios(train: float, val: float, test: float) -> Tuple[float, float, float]:
    train_v = max(0.0, float(train))
    val_v = max(0.0, float(val))
    test_v = max(0.0, float(test))
    total = train_v + val_v + test_v
    if total <= 0.0:
        raise ValueError("At least one split ratio must be > 0.")
    return train_v / total, val_v / total, test_v / total


def make_split_indices(
    total_samples: int,
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = int(total_samples)
    if total <= 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty

    tr, vr, ter = normalized_split_ratios(train_ratio, val_ratio, test_ratio)
    order = np.random.default_rng(int(seed)).permutation(total).astype(np.int64, copy=False)
    train_count = int(round(float(total) * tr))
    val_count = int(round(float(total) * vr))
    train_count = max(0, min(train_count, total))
    val_count = max(0, min(val_count, total - train_count))
    test_count = total - train_count - val_count
    if ter <= 0.0:
        val_count = total - train_count
        test_count = 0

    train_idx = order[:train_count]
    val_idx = order[train_count : train_count + val_count]
    test_idx = order[train_count + val_count : train_count + val_count + test_count]
    return train_idx, val_idx, test_idx


# --- split by recording ---------------------------------------------------------
#
# One rule for every merged training exporter (masks since 2026-12-23, boxes
# since 2026-12-24). ``global_random`` splits rows at random across every
# source; ``by_recording`` puts every row of a recording in the one split the
# operator named for it, so a held-out recording never contributes a row to
# train (design 2026-12-23-sam3-retrain-export). Ratios and a seed play no part
# in a split by recording.
SPLIT_STRATEGY_GLOBAL_RANDOM = "global_random"
SPLIT_STRATEGY_BY_RECORDING = "by_recording"
SPLIT_STRATEGY_CHOICES = (SPLIT_STRATEGY_GLOBAL_RANDOM, SPLIT_STRATEGY_BY_RECORDING)
SPLIT_NAMES = ("train", "val", "test")
# A source's recording is the folder that holds its ``zarr`` folder:
# ``<recording>/zarr/<store>.zarr``, the same rule promptable-model
# registration uses for held-out recordings. Any other layout is refused.
RECORDING_RULE = "recording_dir_of_zarr_folder_v1"


def recording_of_store(path: Path) -> str:
    """The recording a per-recording store belongs to, by ``RECORDING_RULE``."""

    resolved = Path(path)
    if resolved.parent.name != "zarr" or not resolved.parent.parent.name:
        raise ValueError(
            f"{resolved}: a split by recording needs the store at <recording>/zarr/<store>.zarr "
            f"({RECORDING_RULE}); this path does not name its recording."
        )
    return resolved.parent.parent.name


def split_by_recording(
    sources: Sequence[Tuple[Path, int]],
    *,
    test_recordings: Sequence[str],
    val_recordings: Sequence[str],
    required: str = "test",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], List[str]]:
    """Rows of every source go to the split its recording was named for; train otherwise.

    ``sources`` are ``(store path, row count)`` in export order; the rows of a
    source are the next ``row count`` rows of the export. ``required`` is the
    held-out split the exporter cannot do without (``test`` for masks, ``val``
    for boxes, whose trainer validates on val). Returns the train, val and
    test row indices, the record for ``training_export.split``, and the split
    of each source.
    """

    if required not in ("test", "val"):
        raise ValueError(f"required must be 'test' or 'val', got {required!r}.")
    test = [str(item) for item in test_recordings]
    val = [str(item) for item in val_recordings]
    for label, names in (("test", test), ("val", val)):
        if len(set(names)) != len(names) or not all(name.strip() for name in names):
            raise ValueError(f"{label} recordings must be distinct non-empty names: {names!r}.")
    both = sorted(set(test) & set(val))
    if both:
        raise ValueError(f"recordings named for both test and val: {both}.")
    recordings = [recording_of_store(path) for path, _row_count in sources]
    unknown = sorted((set(test) | set(val)) - set(recordings))
    if unknown:
        raise ValueError(
            f"split by recording names recordings that no source belongs to: {unknown}; "
            f"the sources' recordings are {sorted(set(recordings))}."
        )
    names = ["test" if rec in test else "val" if rec in val else "train" for rec in recordings]
    if "train" not in names:
        raise ValueError("split by recording leaves no recording in train.")
    if not (test if required == "test" else val):
        raise ValueError(
            f"split by recording needs at least one {required} recording (--{required}-recording)."
        )
    split_rows: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    offset = 0
    for (_path, row_count), name in zip(sources, names):
        split_rows[name].extend(range(offset, offset + int(row_count)))
        offset += int(row_count)
    record = {
        "strategy": SPLIT_STRATEGY_BY_RECORDING,
        "recording_rule": RECORDING_RULE,
        "train_recordings": sorted({rec for rec, name in zip(recordings, names) if name == "train"}),
        "val_recordings": sorted(set(val)),
        "test_recordings": sorted(set(test)),
        "source_recordings": recordings,
        "source_splits": names,
    }
    return (
        np.asarray(split_rows["train"], dtype=np.int64),
        np.asarray(split_rows["val"], dtype=np.int64),
        np.asarray(split_rows["test"], dtype=np.int64),
        record,
        names,
    )


def split_recording_row_counts(
    source_recordings: Sequence[str],
    source_splits: Sequence[str],
    source_row_counts: Sequence[int],
) -> Dict[str, Dict[str, int]]:
    """Per split, the rows each of its recordings contributes (sources of one recording add up)."""

    counts: Dict[str, Dict[str, int]] = {name: {} for name in SPLIT_NAMES}
    for recording, name, row_count in zip(source_recordings, source_splits, source_row_counts):
        counts[name][recording] = counts[name].get(recording, 0) + int(row_count)
    return {name: dict(sorted(by_recording.items())) for name, by_recording in counts.items()}


def check_split_by_recording(
    record: Any,
    *,
    source_paths: Sequence[str],
    row_source_index: np.ndarray,
    split_indices: Mapping[str, np.ndarray],
    row_counts_key: Optional[str] = None,
    required: Optional[str] = None,
) -> List[str]:
    """What is wrong with a stored split by recording; empty when it holds.

    Checks the record against the export's own source index: each source's
    recorded recording is what ``RECORDING_RULE`` gives for its recorded path,
    no recording is in two splits, the recorded recordings per split are the
    ones the per-source splits give, and each stored split holds exactly the
    rows of the sources assigned to it. ``row_counts_key`` names the record's
    per-split, per-recording row counts when the exporter writes them;
    ``required`` names the held-out split that must hold a recording.
    """

    if not isinstance(record, Mapping) or record.get("strategy") != SPLIT_STRATEGY_BY_RECORDING:
        return ["split record is not a split by recording."]
    errors: List[str] = []
    if record.get("recording_rule") != RECORDING_RULE:
        errors.append(
            f"split by recording: recording_rule must be {RECORDING_RULE!r}, got {record.get('recording_rule')!r}."
        )
    recordings = record.get("source_recordings")
    names = record.get("source_splits")
    paths = [str(path) for path in source_paths]
    if (
        not isinstance(recordings, list)
        or not isinstance(names, list)
        or len(recordings) != len(paths)
        or len(names) != len(paths)
    ):
        errors.append(
            "split by recording: source_recordings and source_splits must list one entry per source "
            f"({len(paths)})."
        )
        return errors
    if any(name not in SPLIT_NAMES for name in names):
        errors.append(f"split by recording: source_splits must be train, val or test, got {names!r}.")
        return errors
    for position, path in enumerate(paths):
        try:
            by_rule = recording_of_store(Path(path))
        except ValueError as exc:
            errors.append(f"split by recording: source {position}: {exc}")
            continue
        if by_rule != recordings[position]:
            errors.append(
                f"split by recording: source {position} is recorded as recording {recordings[position]!r} "
                f"but its path {path} belongs to {by_rule!r}."
            )
    splits_of: Dict[str, set] = {}
    for recording, name in zip(recordings, names):
        splits_of.setdefault(str(recording), set()).add(name)
    spanning = sorted(recording for recording, held in splits_of.items() if len(held) > 1)
    if spanning:
        errors.append(f"split by recording: recordings in more than one split: {spanning}.")
    for name in SPLIT_NAMES:
        expected = sorted({str(rec) for rec, split in zip(recordings, names) if split == name})
        recorded = record.get(f"{name}_recordings")
        if not isinstance(recorded, list) or sorted(str(item) for item in recorded) != expected:
            errors.append(
                f"split by recording: {name}_recordings {recorded!r} is not what the sources give {expected!r}."
            )
    if "train" not in names:
        errors.append("split by recording: no recording is in train.")
    if required is not None and required not in names:
        errors.append(f"split by recording: no recording is in {required}.")

    owner = np.asarray(row_source_index)
    if owner.ndim != 1 or not np.issubdtype(owner.dtype, np.integer):
        errors.append("split by recording: the per-row source index must be a 1D integer array.")
        return errors
    owner = owner.astype(np.int64, copy=False)
    if owner.size and (int(owner.min()) < 0 or int(owner.max()) >= len(paths)):
        errors.append("split by recording: the per-row source index names a source that is not listed.")
        return errors
    source_split_codes = np.asarray([SPLIT_NAMES.index(name) for name in names], dtype=np.int64)
    row_split_codes = source_split_codes[owner] if owner.size else np.empty(0, dtype=np.int64)
    for code, name in enumerate(SPLIT_NAMES):
        expected_rows = np.nonzero(row_split_codes == code)[0]
        stored = np.sort(np.asarray(split_indices.get(name, np.empty(0, dtype=np.int64)), dtype=np.int64))
        if not np.array_equal(stored, expected_rows):
            misplaced = np.setxor1d(stored, expected_rows)
            errors.append(
                f"split by recording: {name} indices are not the rows of the {name} recordings "
                f"({misplaced.size} rows differ, first {misplaced[:10].tolist()})."
            )
    if row_counts_key is not None:
        source_rows = np.bincount(owner, minlength=len(paths)).tolist() if owner.size else [0] * len(paths)
        expected_counts = split_recording_row_counts(
            [str(rec) for rec in recordings], [str(name) for name in names], source_rows
        )
        if record.get(row_counts_key) != expected_counts:
            errors.append(
                f"split by recording: {row_counts_key} {record.get(row_counts_key)!r} is not what the "
                f"source index gives {expected_counts!r}."
            )
    return errors


# ``training_export`` key of a merged export that left rows of a source out
# because their crop pixels have no named format (maintainer decision
# 2026-12-24: unnamed rows stay out of merged training exports until their
# pixels have a named format): one entry per such source
# (:func:`rows_left_out_record`).  Absent when no source had such a row.
ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY = "rows_left_out_for_unnamed_pixels"


# ``training_export`` key of a merged export with a source whose crop run the
# crop pixel reader refused (``crop_consumer.CropRunDeclaredStateRefusal``) and
# that cannot be named by row: it can hold no row without a named pixel
# format, and nothing was left out for that source (a refused crop run that
# can be named by row stops the export).  One entry per such source
# (:func:`crop_pixel_naming_not_judged_record`).  Absent when there is none.
CROP_PIXEL_NAMING_NOT_JUDGED_KEY = "sources_whose_crop_pixel_naming_could_not_be_judged"


def crop_pixel_naming_not_judged_record(
    *, source_index: int, source_crop_run: str, rule: str, reason: str
) -> Dict[str, Any]:
    """One source's entry of ``training_export[CROP_PIXEL_NAMING_NOT_JUDGED_KEY]``.

    ``rule`` is the rule that could not be applied
    (``crop_run_rows_excluded_for_unnamed_pixels``'s) and ``reason`` the
    reader's refusal, word for word.  Every row of the source the export
    would otherwise write is written.
    """

    return {
        "source_index": int(source_index),
        "source_crop_run": str(source_crop_run),
        "rule": str(rule),
        "outcome": "not_judged_every_row_exported",
        "reason": str(reason),
    }


def rows_left_out_record(
    *,
    source_index: int,
    source_crop_run: str,
    rule: str,
    excluded_rows: Any,
    excluded_row_reasons: Mapping[str, int],
    left_out_rows: Sequence[int],
) -> Dict[str, Any]:
    """One source's entry of ``training_export[ROWS_LEFT_OUT_FOR_UNNAMED_PIXELS_KEY]``.

    ``rule``, ``excluded_rows`` (one bool per stored row of the crop run) and
    ``excluded_row_reasons`` are ``crop_run_rows_excluded_for_unnamed_pixels``'s.
    The entry lists the stored rows the rule excludes (``excluded_rows``), their
    count and the count by reason, and those of them this export would
    otherwise have written (``left_out_rows``): all of them when the export
    takes every row of the run, only the ones its row gate selected otherwise.
    Row numbers are stored row indices of the crop run, sorted.
    """

    excluded = np.asarray(excluded_rows, dtype=np.bool_).reshape(-1)
    rows = [int(row) for row in np.flatnonzero(excluded)]
    left_out = sorted(int(row) for row in left_out_rows)
    if not rows or not set(left_out) <= set(rows) or len(set(left_out)) != len(left_out):
        raise ValueError("rows left out of an export for their pixels must be distinct rows the rule excludes.")
    reasons = {str(reason): int(count) for reason, count in sorted(excluded_row_reasons.items())}
    if sum(reasons.values()) != len(rows):
        raise ValueError("the reasons of the rows excluded for their pixels must account for every such row.")
    return {
        "source_index": int(source_index),
        "source_crop_run": str(source_crop_run),
        "rule": str(rule),
        "crop_row_count": int(excluded.shape[0]),
        "excluded_row_count": len(rows),
        "excluded_row_reasons": reasons,
        "excluded_rows": rows,
        "left_out_row_count": len(left_out),
        "left_out_rows": left_out,
    }
