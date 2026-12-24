"""What a merged training export read from each source store, digested at export.

A merged training export names its source runs and the rows it read, but label
runs in a per-recording ``<recording>_training.zarr`` are edited in place under
the same name. So that a later reader can tell whether what the exporter read
from a source is still what the source holds, an exporter records, per source
store and inside the export itself (``training_export["source_run_digests"]``):

- the label run(s) and image run(s) it read, each with its edit revision
  (:func:`run_reference`; JSON null when the run carries no revision, and
  null with ``edit_revision_unparsed`` when it carries one that is not an int);
- per part (``labels``, ``images``): one sha256 over the values it read
  (``palette.training_export_source_rows_sha256.v1``) with the list of the
  arrays hashed; ``absent``, the paths it looked for while deciding what to
  read and did not find; and ``attributes``, the attributes it read that
  decide what is exported or how the values are interpreted, each as read.

The record is taken at export, from what the exporter read, as it read it
(:class:`SourceReadLog`, :class:`SourceRowsHasher`); the source is not read a
second time. An export made before an exporter wrote the record carries none,
and none is added later.

A part is unchanged (:func:`recompute_source_part`) only when every recorded
array re-reads to the recorded digest, no path recorded absent exists now, and
every recorded attribute has the presence and value it had. That says nothing
about content the exporter never looked at, attributes it did not record,
rows of per-row arrays it did not read, or edits made while it was exporting.

Digest layout. sha256 seeded with ``<schema id>\\0<part>\\0`` (``part`` is
``labels`` or ``images``, so equal bytes in the two parts give different
digests); then, per array in the order hashed: ``path\\0 dtype.str\\0
json(shape)\\0`` followed by the values' bytes, C order. ``path`` is relative
to the source store; ``shape`` is rows read x per-row shape. The per-array
header mirrors ``_hash_rows`` in ``fisheye.shared.training_selection_digest``
(``name\\0 dtype.str\\0 json(selected_shape)\\0``); the two are separate
implementations of one layout for now. ``rows`` and ``read`` describe how an
array was read and are recorded beside the digest, not hashed. Row-block
boundaries do not affect the digest. Like every byte digest it does not
survive a change of dtype; it survives rechunking.

``read`` says which values were hashed:

- ``stored``: the array's values as stored, in the stored dtype, before any
  conversion, projection or padding by the exporter;
- ``mask_store_dense``: what ``MaskStore.read_dense`` returned for the run
  that holds ``path`` (``open_mask_store(run, prefer="dense")``): uint8
  ``(rows, components, H, W)`` in the run's own channel layout, binarised
  (stored value > 0). ``path`` names the physical surface that was read
  (``<run>/masks_roi``, ``<run>/mask_bitpacked`` or ``<run>/mask_rle``).
  ``read_dense`` binarises a dense ``masks_roi`` too, so an exporter that
  reads masks through ``MaskStore`` hashes these values for every surface;
- ``strings_length_prefixed_utf8``: a variable-length string array, which has
  no fixed bytes of its own, encoded by :func:`strings_as_bytes`: the row
  count, then per row a tag (missing value, string, or another object) and,
  for a value, its UTF-8 length and bytes. No two different arrays give the
  same bytes. The recorded dtype and shape are those of the encoded bytes
  (uint8, one axis). The whole array is read at once.

``rows`` is ``all`` (every row, by position) or ``selected``; for
``selected`` the part's ``selected_rows`` names the export arrays that hold
the rows: ``export[export_array][export[source_member_array] ==
source_index]``, in export order.

An ``attributes`` entry is ``{"path", "name", "present", "value"}``: ``path``
is the store-relative group or array (``""`` for the root), ``value`` a JSON
copy of what was read, ``null`` when not present. A ``name`` that starts with
``@`` is the node's own metadata, not a zarr attribute: ``@row_count`` is an
array's first extent and ``@row_shape`` the rest of its shape.

:func:`recompute_source_part` re-reads a recorded part from a source store
for ``fisheye.utils.check_training_export_source_digests``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from fisheye.shared.rowset_fingerprint import (
    RowsetFingerprintError,
    declared_rowset_edit_revision,
    resolve_rowset_edit_revision,
)

SOURCE_ROWS_DIGEST_SCHEMA_ID = "palette.training_export_source_rows_sha256.v1"
SOURCE_RUN_DIGESTS_SCHEMA = "palette.training_export_source_run_digests.v1"
SOURCE_RUN_DIGESTS_KEY = "source_run_digests"
TAKEN_AT_EXPORT = "at_export"
PARTS = ("labels", "images")
ROWS_ALL = "all"
ROWS_SELECTED = "selected"
ROWS_VALUES = (ROWS_ALL, ROWS_SELECTED)
READ_STORED = "stored"
READ_MASK_STORE_DENSE = "mask_store_dense"
READ_STRINGS = "strings_length_prefixed_utf8"
READ_VALUES = (READ_STORED, READ_MASK_STORE_DENSE, READ_STRINGS)
COMPONENT_REVIEW_STATES_KEY = "component_review_states"

_TOP_KEYS = ("schema", "digest_schema_id", "export_tool", "taken", "sources")
_SOURCE_KEYS = ("source_index", "dataset_id", "store_path", "label_runs", "image_runs", *PARTS)
_PART_KEYS = ("sha256", "byte_count", "arrays", "selected_rows", "absent", "attributes")
_ATTRIBUTE_KEYS = ("path", "name", "present", "value")
NODE_ROW_COUNT = "@row_count"
NODE_ROW_SHAPE = "@row_shape"
_NODE_METADATA_NAMES = (NODE_ROW_COUNT, NODE_ROW_SHAPE)
_ARRAY_KEYS = ("path", "dtype", "shape", "rows", "read")
_SELECTED_ROWS_KEYS = ("export_array", "source_member_array")
_RUN_REFERENCE_KEYS = ("path", "edit_revision")
_RUN_REFERENCE_UNPARSED_KEY = "edit_revision_unparsed"
_MASK_STORE_DENSE_DTYPE = np.dtype(np.uint8)
_STRING_BYTES_DTYPE = np.dtype(np.uint8)
_BLOCK_BYTES = 32 * 1024 * 1024


class SourceDigestError(ValueError):
    """The digest was used wrongly, or a source-run-digests record is malformed."""


def array_header_bytes(path: str, dtype: Any, shape: Sequence[int]) -> bytes:
    """``path\\0 dtype.str\\0 json(shape)\\0``: what precedes each array's bytes in the digest."""

    return (
        str(path).encode("utf-8") + b"\0"
        + np.dtype(dtype).str.encode("ascii") + b"\0"
        + json.dumps([int(v) for v in shape]).encode("ascii") + b"\0"
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _byte_size(dtype: np.dtype, shape: Sequence[int]) -> int:
    total = int(dtype.itemsize)
    for extent in shape:
        total *= int(extent)
    return total


def _check_array_entry(path: Any, dtype: Any, shape: Any, rows: Any, read: Any) -> tuple[np.dtype, list[int]]:
    if not isinstance(path, str) or not path.strip() or path.startswith("/"):
        raise SourceDigestError(f"array path must be a non-empty store-relative path; got {path!r}")
    if rows not in ROWS_VALUES:
        raise SourceDigestError(f"{path}: rows must be one of {list(ROWS_VALUES)}; got {rows!r}")
    if read not in READ_VALUES:
        raise SourceDigestError(f"{path}: read must be one of {list(READ_VALUES)}; got {read!r}")
    try:
        resolved = np.dtype(dtype)
    except TypeError as exc:
        raise SourceDigestError(f"{path}: {dtype!r} is not a dtype") from exc
    if resolved.hasobject:
        raise SourceDigestError(f"{path}: object dtype {resolved} has no fixed bytes to hash")
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise SourceDigestError(f"{path}: shape must be a list of non-negative ints; got {shape!r}")
    extents = list(shape)
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or int(v) < 0 for v in extents):
        raise SourceDigestError(f"{path}: shape must be a list of non-negative ints; got {shape!r}")
    if read == READ_MASK_STORE_DENSE and (resolved != _MASK_STORE_DENSE_DTYPE or len(extents) != 4):
        raise SourceDigestError(f"{path}: a mask_store_dense read is uint8 (rows, components, H, W)")
    if read == READ_STRINGS and (resolved != _STRING_BYTES_DTYPE or len(extents) != 1):
        raise SourceDigestError(f"{path}: a {READ_STRINGS} read is uint8 with one axis")
    if read == READ_STRINGS and rows != ROWS_ALL:
        raise SourceDigestError(f"{path}: a {READ_STRINGS} read covers the whole array (rows='all')")
    return resolved, [int(v) for v in extents]


def is_string_array(values: Any) -> bool:
    """True for values with no fixed bytes: an object or variable-length string array."""

    return np.asarray(values).dtype.kind in "OT"


_STRING_ROW_MISSING = b"\x00"
_STRING_ROW_TEXT = b"\x01"
_STRING_ROW_OTHER = b"\x02"


def strings_as_bytes(values: Any) -> np.ndarray:
    """A string array as the uint8 bytes a ``strings_length_prefixed_utf8`` read hashes.

    Layout: the row count (uint64, little endian), then per row, in C order,
    one tag byte: ``0`` a missing value (``None``); ``1`` a string, followed
    by its UTF-8 length (uint64, little endian) and bytes; ``2`` any other
    object, followed by the length and bytes of its ``repr``. Lengths, not
    terminators, separate the rows, so ``None`` and ``"None"``, or a string
    with and without a trailing NUL, give different bytes.
    """

    items = np.asarray(values, dtype=object).reshape(-1).tolist()
    parts = [struct.pack("<Q", len(items))]
    for item in items:
        if item is None:
            parts.append(_STRING_ROW_MISSING)
            continue
        tag, text = (_STRING_ROW_TEXT, item) if isinstance(item, str) else (_STRING_ROW_OTHER, repr(item))
        data = text.encode("utf-8", "surrogatepass")
        parts.append(tag + struct.pack("<Q", len(data)) + data)
    return np.frombuffer(b"".join(parts), dtype=np.uint8)


def _json_copy(value: Any) -> Any:
    """A JSON-safe copy of an attribute value as read."""

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _json_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_copy(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _store_path(path: Any) -> str:
    return str(path).strip("/")


class SourceReadLog:
    """What an exporter read from one source store while exporting it.

    Helpers on an exporter's read path take ``reads: SourceReadLog | None`` and
    note three things as they happen, so nothing is read twice for the record:

    - :meth:`note_array`: a label array, as read (stored dtype, before any
      conversion), under its store-relative path;
    - :meth:`note_absent`: a path that was looked for while deciding what to
      read and was not there;
    - :meth:`note_attribute`: an attribute that decides what is exported or how
      values are interpreted, with whether it was present and its value.

    A later note for the same path or attribute replaces an earlier one, so a
    log filled while planning and again while copying holds the later read.
    ``part`` says which part of the record an absence or attribute belongs to.
    Image rows are not noted here; they go through a :class:`SourceRowsHasher`
    as they are copied.
    """

    def __init__(self) -> None:
        self._arrays: dict[str, np.ndarray] = {}
        self._absent: dict[str, set[str]] = {part: set() for part in PARTS}
        self._attributes: dict[str, dict[tuple[str, str], dict[str, Any]]] = {part: {} for part in PARTS}

    @staticmethod
    def _part(part: str) -> str:
        if part not in PARTS:
            raise SourceDigestError(f"part must be one of {list(PARTS)}; got {part!r}")
        return part

    def note_array(self, path: Any, stored: Any) -> None:
        key = _store_path(path)
        self._arrays[key] = np.asarray(stored)
        for absent in self._absent.values():
            absent.discard(key)

    def note_absent(self, path: Any, *, part: str = "labels") -> None:
        key = _store_path(path)
        self._absent[self._part(part)].add(key)
        self._arrays.pop(key, None)

    def note_attribute(self, path: Any, name: str, present: bool, value: Any, *, part: str = "labels") -> None:
        key = _store_path(path)
        self._attributes[self._part(part)][(key, str(name))] = {
            "path": key,
            "name": str(name),
            "present": bool(present),
            "value": _json_copy(value) if present else None,
        }

    def arrays(self) -> dict[str, np.ndarray]:
        """The label arrays noted, by store-relative path."""

        return dict(self._arrays)

    def absent(self, part: str) -> list[str]:
        return sorted(self._absent[self._part(part)])

    def attributes(self, part: str) -> list[dict[str, Any]]:
        noted = self._attributes[self._part(part)]
        return [dict(noted[key]) for key in sorted(noted)]


class SourceRowsHasher:
    """Streaming digest of the values an exporter read from one source store, for one part.

    ``begin`` an array, ``update`` it with the row blocks as they are read,
    ``end`` it; or ``add`` a small array that is already in memory. Arrays are
    hashed in the order begun. ``result`` is what the record stores.
    """

    def __init__(self, part: str) -> None:
        if part not in PARTS:
            raise SourceDigestError(f"part must be one of {list(PARTS)}; got {part!r}")
        self.part = str(part)
        self._digest = hashlib.sha256(f"{SOURCE_ROWS_DIGEST_SCHEMA_ID}\0{self.part}\0".encode("utf-8"))
        self._arrays: list[dict[str, Any]] = []
        self._byte_count = 0
        self._open: dict[str, Any] | None = None

    def begin(self, path: str, dtype: Any, shape: Sequence[int], *, rows: str, read: str = READ_STORED) -> None:
        """Start an array: ``shape`` is the full shape of the values that will be hashed."""

        if self._open is not None:
            raise SourceDigestError(f"{self._open['path']} is still open; end it before beginning {path!r}")
        resolved, extents = _check_array_entry(path, dtype, shape, rows, read)
        if any(entry["path"] == path for entry in self._arrays):
            raise SourceDigestError(f"{path} was already hashed in this part")
        self._digest.update(array_header_bytes(path, resolved, extents))
        self._open = {"path": path, "dtype": resolved, "shape": extents, "rows": rows, "read": read,
                      "expected": _byte_size(resolved, extents), "hashed": 0}

    def update(self, block: Any) -> None:
        """Hash one row block of the open array, in the declared dtype."""

        current = self._open
        if current is None:
            raise SourceDigestError("no array is open; call begin first")
        values = np.asarray(block)
        if values.dtype != current["dtype"]:
            raise SourceDigestError(
                f"{current['path']}: block dtype {values.dtype.str} is not the declared {current['dtype'].str}"
            )
        if values.ndim != len(current["shape"]) or list(values.shape[1:]) != current["shape"][1:]:
            raise SourceDigestError(
                f"{current['path']}: block shape {list(values.shape)} is not rows of {current['shape']}"
            )
        size = int(values.nbytes)
        if current["hashed"] + size > current["expected"]:
            raise SourceDigestError(
                f"{current['path']}: more than the declared {current['expected']} bytes were given"
            )
        if size:
            # The bytes of tobytes(order="C"), without the copy: a C-contiguous
            # block is hashed in place (a whole frame range can be one block).
            if not values.flags.c_contiguous:
                values = np.ascontiguousarray(values)
            self._digest.update(memoryview(values.reshape(-1).view(np.uint8)))
        current["hashed"] += size

    def end(self) -> None:
        """Close the open array; refuses unless exactly the declared bytes were hashed."""

        current = self._open
        if current is None:
            raise SourceDigestError("no array is open")
        if current["hashed"] != current["expected"]:
            raise SourceDigestError(
                f"{current['path']}: {current['hashed']} bytes were hashed, "
                f"not the declared {current['expected']}"
            )
        self._byte_count += int(current["expected"])
        self._arrays.append({"path": current["path"], "dtype": current["dtype"].str,
                             "shape": list(current["shape"]), "rows": current["rows"],
                             "read": current["read"]})
        self._open = None

    def add(self, path: str, values: Any, *, rows: str, read: str = READ_STORED) -> None:
        """``begin`` + ``update`` + ``end`` for an array already in memory."""

        array = np.asarray(values)
        self.begin(path, array.dtype, array.shape, rows=rows, read=read)
        self.update(array)
        self.end()

    def result(self) -> dict[str, Any]:
        if self._open is not None:
            raise SourceDigestError(f"{self._open['path']} is still open")
        if not self._arrays:
            raise SourceDigestError(f"no array was hashed for {self.part}")
        return {"sha256": self._digest.hexdigest(), "byte_count": int(self._byte_count),
                "arrays": [dict(entry, shape=list(entry["shape"])) for entry in self._arrays]}


def run_reference(group: Any, path: str, *, nearer_groups: Sequence[Any] = ()) -> dict[str, Any]:
    """``{"path", "edit_revision"}`` of a run group; ``None`` when it carries no revision attribute.

    ``nearer_groups`` are groups inside the run that hold the arrays read (a
    refined detect run's ``instances``); their attrs are consulted first, then
    the run's. A declared revision that is not an int does not fail the
    caller: the reference then holds ``"edit_revision": None`` and
    ``"edit_revision_unparsed": repr(<the declared value>)``.
    """

    sources = [*(item.attrs for item in nearer_groups), group.attrs]
    try:
        return {"path": str(path), "edit_revision": resolve_rowset_edit_revision(*sources)}
    except RowsetFingerprintError:
        return {
            "path": str(path),
            "edit_revision": None,
            _RUN_REFERENCE_UNPARSED_KEY: repr(declared_rowset_edit_revision(*sources)),
        }


def run_reference_for_arrays(store_root: Any, run_path: str, array_paths: Sequence[str]) -> dict[str, Any]:
    """:func:`run_reference` of the run at ``run_path`` for the arrays read from it.

    The groups inside the run that hold ``array_paths`` (in the order first
    named) are the ``nearer_groups``. An exporter and the check command both
    call this with a part's recorded array paths, so they consult the same attrs.
    """

    run = str(run_path).strip("/")
    nearer: list[Any] = []
    seen: set[str] = set()
    for path in array_paths:
        parent = str(path).strip("/").rpartition("/")[0]
        if parent == run or not parent.startswith(f"{run}/") or parent in seen:
            continue
        seen.add(parent)
        group = store_node(store_root, parent)
        if group is not None and not _is_array(group):
            nearer.append(group)
    return run_reference(store_root[run], run, nearer_groups=nearer)


def component_review_states(group: Any, labels: Sequence[str] | None = None) -> dict[str, str]:
    """``{label: state}`` from a run's ``component_review_statuses``; ``{}`` when it has none.

    A label without a state gives an empty string. ``labels`` defaults to the
    run's ``mask_labels``. The state is normalised as the mask exporter's
    approval gate and ``training_selection_digest`` normalise it.
    """

    reviews = group.attrs.get("component_review_statuses")
    if not isinstance(reviews, Mapping):
        return {}
    names = labels if labels is not None else (group.attrs.get("mask_labels") or [])
    states: dict[str, str] = {}
    for label in names:
        payload = reviews.get(str(label))
        states[str(label)] = (
            str(payload.get("state") or "").strip().lower() if isinstance(payload, Mapping) else ""
        )
    return states


def _part_record(
    hasher: Any, part: str, selected_rows: Mapping[str, Any] | None, reads: SourceReadLog | None
) -> dict[str, Any]:
    if not isinstance(hasher, SourceRowsHasher) or hasher.part != part:
        raise SourceDigestError(f"{part} must be a SourceRowsHasher({part!r})")
    selected = None
    if selected_rows is not None:
        if not isinstance(selected_rows, Mapping) or set(selected_rows) != set(_SELECTED_ROWS_KEYS):
            raise SourceDigestError(f"{part} selected_rows must name exactly {list(_SELECTED_ROWS_KEYS)}")
        selected = {key: str(selected_rows[key]) for key in _SELECTED_ROWS_KEYS}
    return {
        **hasher.result(),
        "selected_rows": selected,
        "absent": reads.absent(part) if reads is not None else [],
        "attributes": reads.attributes(part) if reads is not None else [],
    }


def build_source_record(
    *,
    source_index: int,
    dataset_id: str,
    store_path: Any,
    label_runs: Sequence[Mapping[str, Any]],
    image_runs: Sequence[Mapping[str, Any]],
    labels: SourceRowsHasher,
    images: SourceRowsHasher,
    labels_selected_rows: Mapping[str, Any] | None = None,
    images_selected_rows: Mapping[str, Any] | None = None,
    reads: SourceReadLog | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One source's record. ``extra`` adds exporter-specific keys beside the common ones.

    ``reads`` gives each part its ``absent`` paths and ``attributes``; without
    it both are empty, which claims the exporter looked for nothing else and
    read no attribute that matters.
    """

    record: dict[str, Any] = {
        "source_index": int(source_index),
        "dataset_id": str(dataset_id),
        "store_path": str(store_path),
        "label_runs": [dict(item) for item in label_runs],
        "image_runs": [dict(item) for item in image_runs],
        "labels": _part_record(labels, "labels", labels_selected_rows, reads),
        "images": _part_record(images, "images", images_selected_rows, reads),
    }
    for key, value in (extra or {}).items():
        if key in record:
            raise SourceDigestError(f"extra must not replace {key!r}")
        record[str(key)] = value
    return record


def build_source_run_digests(sources: Sequence[Mapping[str, Any]], *, export_tool: str) -> dict[str, Any]:
    """The value of ``training_export["source_run_digests"]``: one record per source, in source order."""

    payload = {
        "schema": SOURCE_RUN_DIGESTS_SCHEMA,
        "digest_schema_id": SOURCE_ROWS_DIGEST_SCHEMA_ID,
        "export_tool": str(export_tool),
        "taken": TAKEN_AT_EXPORT,
        "sources": [dict(source) for source in sources],
    }
    validate_source_run_digests(payload)
    return payload


def _validate_run_references(value: Any, *, where: str, allow_empty: bool) -> None:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise SourceDigestError(f"{where} must be a list of run references")
    for reference in value:
        if not isinstance(reference, Mapping) or (
            set(reference) - {_RUN_REFERENCE_UNPARSED_KEY} != set(_RUN_REFERENCE_KEYS)
        ):
            raise SourceDigestError(
                f"{where}: a run reference has {list(_RUN_REFERENCE_KEYS)} "
                f"and at most {_RUN_REFERENCE_UNPARSED_KEY!r} besides"
            )
        if not isinstance(reference["path"], str) or not reference["path"].strip():
            raise SourceDigestError(f"{where}: a run reference path is empty")
        if reference["edit_revision"] is not None and not _is_int(reference["edit_revision"]):
            raise SourceDigestError(f"{where}: edit_revision must be an int or null")
        if _RUN_REFERENCE_UNPARSED_KEY in reference:
            unparsed = reference[_RUN_REFERENCE_UNPARSED_KEY]
            if not isinstance(unparsed, str) or not unparsed or reference["edit_revision"] is not None:
                raise SourceDigestError(
                    f"{where}: {_RUN_REFERENCE_UNPARSED_KEY} is a non-empty string beside a null edit_revision"
                )


def _validate_part(value: Any, *, where: str) -> None:
    if not isinstance(value, Mapping) or set(value) != set(_PART_KEYS):
        raise SourceDigestError(f"{where} must have exactly {list(_PART_KEYS)}")
    sha256 = value["sha256"]
    if not isinstance(sha256, str) or len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        raise SourceDigestError(f"{where}: sha256 must be 64 lowercase hex characters")
    arrays = value["arrays"]
    if not isinstance(arrays, list) or not arrays:
        raise SourceDigestError(f"{where} names no arrays")
    total = 0
    paths: set[str] = set()
    for entry in arrays:
        if not isinstance(entry, Mapping) or set(entry) != set(_ARRAY_KEYS):
            raise SourceDigestError(f"{where}: an array entry has exactly {list(_ARRAY_KEYS)}")
        dtype, shape = _check_array_entry(*(entry[key] for key in _ARRAY_KEYS))
        if entry["dtype"] != dtype.str:
            raise SourceDigestError(f"{where}: {entry['path']} dtype must be a numpy dtype.str")
        if entry["path"] in paths:
            raise SourceDigestError(f"{where} names {entry['path']} twice")
        paths.add(entry["path"])
        total += _byte_size(dtype, shape)
    if not _is_int(value["byte_count"]) or value["byte_count"] != total:
        raise SourceDigestError(f"{where}: byte_count is not the size of its arrays ({total})")
    selected = value["selected_rows"]
    if selected is not None:
        if (not isinstance(selected, Mapping) or set(selected) != set(_SELECTED_ROWS_KEYS)
                or any(not isinstance(selected[key], str) or not selected[key].strip()
                       for key in _SELECTED_ROWS_KEYS)):
            raise SourceDigestError(f"{where}: selected_rows must be null or name {list(_SELECTED_ROWS_KEYS)}")
    elif any(entry["rows"] == ROWS_SELECTED for entry in arrays):
        raise SourceDigestError(f"{where} has selected rows but no selected_rows")
    absent = value["absent"]
    if (not isinstance(absent, list) or any(not isinstance(item, str) or not item.strip() for item in absent)
            or absent != sorted(set(absent))):
        raise SourceDigestError(f"{where}: absent must be a sorted list of distinct store-relative paths")
    if paths & set(absent):
        raise SourceDigestError(f"{where} names {sorted(paths & set(absent))} both read and absent")
    attributes = value["attributes"]
    if not isinstance(attributes, list):
        raise SourceDigestError(f"{where}: attributes must be a list")
    keys: list[tuple[str, str]] = []
    for entry in attributes:
        if not isinstance(entry, Mapping) or set(entry) != set(_ATTRIBUTE_KEYS):
            raise SourceDigestError(f"{where}: an attribute entry has exactly {list(_ATTRIBUTE_KEYS)}")
        name = entry["name"]
        if not isinstance(entry["path"], str) or not isinstance(name, str) or not name:
            raise SourceDigestError(f"{where}: an attribute entry names a path (\"\" for the root) and a name")
        if name.startswith("@") and name not in _NODE_METADATA_NAMES:
            raise SourceDigestError(f"{where}: {name!r} is not one of {list(_NODE_METADATA_NAMES)}")
        if not isinstance(entry["present"], bool) or (not entry["present"] and entry["value"] is not None):
            raise SourceDigestError(f"{where}: {entry['path']} {name}: present is a bool and an absent value is null")
        try:
            _canonical(entry["value"])
        except (TypeError, ValueError) as exc:
            raise SourceDigestError(f"{where}: {entry['path']} {name}: value is not JSON") from exc
        keys.append((entry["path"], name))
    if keys != sorted(set(keys)):
        raise SourceDigestError(f"{where}: attributes must be sorted by path and name, each named once")


def validate_source_run_digests(payload: Any) -> dict[str, Any]:
    """Refuse a payload that is not a well-formed ``SOURCE_RUN_DIGESTS_SCHEMA`` record."""

    if not isinstance(payload, Mapping) or payload.get("schema") != SOURCE_RUN_DIGESTS_SCHEMA:
        raise SourceDigestError(f"record schema must be {SOURCE_RUN_DIGESTS_SCHEMA!r}")
    if set(payload) != set(_TOP_KEYS):
        raise SourceDigestError(f"record must have exactly {list(_TOP_KEYS)}")
    if payload["digest_schema_id"] != SOURCE_ROWS_DIGEST_SCHEMA_ID:
        raise SourceDigestError(f"record digest_schema_id must be {SOURCE_ROWS_DIGEST_SCHEMA_ID!r}")
    if payload["taken"] != TAKEN_AT_EXPORT:
        raise SourceDigestError(f"record taken must be {TAKEN_AT_EXPORT!r}")
    if not isinstance(payload["export_tool"], str) or not payload["export_tool"].strip():
        raise SourceDigestError("record export_tool is empty")
    sources = payload["sources"]
    if not isinstance(sources, list) or not sources:
        raise SourceDigestError("record names no sources")
    for position, source in enumerate(sources):
        where = f"sources[{position}]"
        if not isinstance(source, Mapping):
            raise SourceDigestError(f"{where} is not a mapping")
        missing = [key for key in _SOURCE_KEYS if key not in source]
        if missing:
            raise SourceDigestError(f"{where} lacks {missing}")
        if not _is_int(source["source_index"]) or source["source_index"] != position:
            raise SourceDigestError(
                f"{where}: source_index must be {position} (distinct, contiguous from 0, in source order); "
                f"got {source['source_index']!r}"
            )
        if not isinstance(source["dataset_id"], str):
            raise SourceDigestError(f"{where}: dataset_id must be a string")
        if not isinstance(source["store_path"], str) or not source["store_path"].strip():
            raise SourceDigestError(f"{where}: store_path is empty")
        _validate_run_references(source["label_runs"], where=f"{where}.label_runs", allow_empty=False)
        _validate_run_references(source["image_runs"], where=f"{where}.image_runs", allow_empty=True)
        for part in PARTS:
            _validate_part(source[part], where=f"{where}.{part}")
    return dict(payload)


# ---------------------------------------------------------------------------
# re-reading a recorded part from a source store


def store_node(store_root: Any, path: str) -> Any | None:
    """The group or array at ``path`` under an open store root, or ``None``."""

    try:
        return store_root[str(path)]
    except KeyError:
        return None


def _is_array(node: Any) -> bool:
    return node is not None and hasattr(node, "dtype") and hasattr(node, "shape")


def _default_mask_store_opener(run_group: Any, source_path: str) -> Any:
    # The call the mask exporter makes for a source run.
    from fisheye.shared.mask_store import open_mask_store

    return open_mask_store(run_group, source_path=source_path, prefer="dense")


def _row_blocks(count: int, row_bytes: int) -> list[tuple[int, int]]:
    step = max(1, _BLOCK_BYTES // max(1, int(row_bytes)))
    return [(start, min(count, start + step)) for start in range(0, count, step)]


def _read_selected(array: Any, rows: np.ndarray) -> np.ndarray:
    # Rows in the given order (repeats allowed), read through a sorted distinct selection.
    distinct, inverse = np.unique(rows, return_inverse=True)
    return np.asarray(array.get_orthogonal_selection((distinct,)))[inverse]


def _attribute_now(store_root: Any, path: str, name: str) -> tuple[bool, Any]:
    """Whether ``name`` is present on the node at ``path`` now, and its value."""

    node = store_root if not path else store_node(store_root, path)
    if node is None:
        return False, None
    if name in _NODE_METADATA_NAMES:
        if not _is_array(node):
            return False, None
        shape = [int(v) for v in node.shape]
        if name == NODE_ROW_SHAPE:
            return True, shape[1:]
        return (True, shape[0]) if shape else (False, None)
    attrs = node.attrs
    if name not in attrs:
        return False, None
    return True, _json_copy(attrs.get(name))


def _attribute_text(present: bool, value: Any) -> str:
    # Readable JSON; separators are set here so text inside a string value is left as it is.
    return json.dumps(value, sort_keys=True, separators=(", ", ": ")) if present else "absent"


def recompute_source_part(
    store_root: Any,
    part_record: Mapping[str, Any],
    *,
    part: str,
    selected_rows: Sequence[int] | np.ndarray | None = None,
    mask_store_opener: Callable[[Any, str], Any] | None = None,
) -> dict[str, Any]:
    """Re-read a recorded part (``record["labels"]`` or ``record["images"]``) from an open source store.

    ``store_root`` is the source store's root group, opened read-only.
    ``selected_rows`` holds the source rows, in export order, for arrays
    recorded with ``rows == "selected"``. ``mask_store_opener(run_group,
    source_path)`` replaces ``open_mask_store(..., prefer="dense")`` for
    ``mask_store_dense`` arrays.

    The part is ``unchanged`` only when all three hold: every recorded array
    re-reads to the recorded digest; no path recorded ``absent`` exists now;
    every recorded attribute has the presence and value it had.

    Returns ``{"unchanged", "sha256", "byte_count", "array_differences",
    "absent_now_present", "attribute_differences", "differences", "notes"}``.
    The three lists say, in plain words, what failed each condition, and
    ``differences`` is the three joined. An array that is absent, unreadable,
    or whose dtype or shape is no longer the recorded one is a change, not an
    error, and then ``sha256`` is ``None``; otherwise ``sha256`` is the digest
    of the values now in the store. ``notes`` holds remarks that are not
    changes. Raises :class:`SourceDigestError` only for a malformed record or
    missing ``selected_rows``.
    """

    _validate_part(part_record, where=str(part))
    selection: np.ndarray | None = None
    if selected_rows is not None:
        selection = np.asarray(selected_rows, dtype=np.int64).reshape(-1)
    opener = mask_store_opener or _default_mask_store_opener
    hasher = SourceRowsHasher(part)
    differences: list[str] = []
    notes: list[str] = []
    for entry in part_record["arrays"]:
        path, rows, read = str(entry["path"]), entry["rows"], entry["read"]
        recorded_dtype, recorded_shape = np.dtype(entry["dtype"]), [int(v) for v in entry["shape"]]
        if rows == ROWS_SELECTED and selection is None:
            raise SourceDigestError(f"{path} was read at selected rows; pass selected_rows")
        mask_store = None
        if read == READ_MASK_STORE_DENSE:
            run_path, _, surface = path.rpartition("/")
            run_group = store_node(store_root, run_path) if run_path else None
            if run_group is None or _is_array(run_group):
                differences.append(f"{path}: run {run_path!r} is absent")
                continue
            try:
                mask_store = opener(run_group, run_path)
            except ValueError as exc:  # MaskStoreError is a ValueError
                differences.append(f"{path}: the run's masks cannot be read ({exc})")
                continue
            now_dtype, full_shape = _MASK_STORE_DENSE_DTYPE, [int(v) for v in mask_store.shape]
            if str(mask_store.storage_surface) != surface:
                notes.append(f"{path}: masks are now read from {run_path}/{mask_store.storage_surface}")
        else:
            array = store_node(store_root, path)
            if not _is_array(array):
                differences.append(f"{path}: array is absent")
                continue
            now_dtype, full_shape = np.dtype(array.dtype), [int(v) for v in array.shape]
            if read == READ_STRINGS:
                if now_dtype.kind not in "OTU":
                    differences.append(f"{path}: was strings, is {now_dtype.str} {full_shape}")
                    continue
                # Its encoded size is known only from its values: read it whole, once.
                array = strings_as_bytes(array[...])
                now_dtype, full_shape = array.dtype, [int(v) for v in array.shape]
        if rows == ROWS_SELECTED:
            if not full_shape:
                differences.append(f"{path}: has no row axis to select from")
                continue
            if selection.size and (int(selection.min()) < 0 or int(selection.max()) >= full_shape[0]):
                differences.append(f"{path}: selected rows lie outside its {full_shape[0]} rows")
                continue
            now_shape = [int(selection.size), *full_shape[1:]]
        else:
            now_shape = full_shape
        if now_dtype != recorded_dtype or now_shape != recorded_shape:
            if read == READ_STRINGS:
                differences.append(
                    f"{path}: its strings differ (encoded as {recorded_shape[0]} bytes at export, "
                    f"{now_shape[0]} now)"
                )
            else:
                differences.append(
                    f"{path}: was {recorded_dtype.str} {recorded_shape}, is {now_dtype.str} {now_shape}"
                )
            continue
        if differences:
            continue  # no digest can be given any more; keep listing what differs
        hasher.begin(path, recorded_dtype, recorded_shape, rows=rows, read=read)
        if not now_shape:
            hasher.update(np.asarray(array[...]))
        else:
            for start, stop in _row_blocks(now_shape[0], _byte_size(now_dtype, now_shape[1:])):
                if rows == ROWS_SELECTED:
                    block_rows = selection[start:stop]
                    block = (mask_store.read_dense(rows=block_rows) if mask_store is not None
                             else _read_selected(array, block_rows))
                else:
                    block = (mask_store.read_dense(rows=slice(start, stop)) if mask_store is not None
                             else array[start:stop])
                hasher.update(np.asarray(block))
        hasher.end()
    sha256, byte_count = None, 0
    if not differences:
        result = hasher.result()
        sha256, byte_count = result["sha256"], result["byte_count"]
        if sha256 != part_record["sha256"]:
            differences.append(f"the {part} values read differ from the digest taken at export")
    now_present = [
        f"{path} is now present; it was absent at export"
        for path in part_record["absent"]
        if store_node(store_root, path) is not None
    ]
    attribute_differences: list[str] = []
    for entry in part_record["attributes"]:
        path, name = str(entry["path"]), str(entry["name"])
        present, value = _attribute_now(store_root, path, name)
        if present != entry["present"] or _canonical(value) != _canonical(entry["value"]):
            attribute_differences.append(
                f"{path or '(store root)'} {name} was {_attribute_text(entry['present'], entry['value'])}, "
                f"is {_attribute_text(present, value)}"
            )
    return {
        "unchanged": not (differences or now_present or attribute_differences),
        "sha256": sha256,
        "byte_count": byte_count,
        "array_differences": differences,
        "absent_now_present": now_present,
        "attribute_differences": attribute_differences,
        "differences": [*differences, *now_present, *attribute_differences],
        "notes": notes,
    }


__all__ = [
    "COMPONENT_REVIEW_STATES_KEY",
    "PARTS",
    "READ_MASK_STORE_DENSE",
    "READ_STORED",
    "READ_STRINGS",
    "READ_VALUES",
    "ROWS_ALL",
    "ROWS_SELECTED",
    "ROWS_VALUES",
    "SOURCE_ROWS_DIGEST_SCHEMA_ID",
    "SOURCE_RUN_DIGESTS_KEY",
    "SOURCE_RUN_DIGESTS_SCHEMA",
    "NODE_ROW_COUNT",
    "NODE_ROW_SHAPE",
    "SourceDigestError",
    "SourceReadLog",
    "SourceRowsHasher",
    "TAKEN_AT_EXPORT",
    "array_header_bytes",
    "build_source_record",
    "build_source_run_digests",
    "component_review_states",
    "is_string_array",
    "recompute_source_part",
    "run_reference",
    "run_reference_for_arrays",
    "store_node",
    "strings_as_bytes",
    "validate_source_run_digests",
]
