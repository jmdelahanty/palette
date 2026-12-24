"""Per-row seed validity, from a mask seed into the editable run and the training export.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md, "An empty seed must
never become a trained absent".

Review state is per component per run, so approving ``eye_left`` approves
every row, including rows whose seed was empty and that nobody drew. A seed
run (``subject_mask_runs/<run>`` written by
``fisheye.segmentation.seed_subject_masks_promptable``) therefore stores
``seed_valid`` ``(N, C)``. This module is the one owner of how that validity
travels:

- ``editable_run_seed_validity``: the columns an editable run made from a seed
  carries (``prepare_refined_subject_run`` writes them as ``seed_valid`` with
  the attr ``seed_validity``);
- ``check_editable_run_seed_validity``: the editable run carries exactly the
  seed's validity;
- ``training_row_validity``: per row and component, whether the export may
  supervise it. For a seed run that is ``seed_valid``; for an editable run it
  is ``seed_valid | edit_applied`` (a person who drew and applied a row makes
  it supervised). A run that carries no seed validity returns ``None`` and is
  exported exactly as before, unless its provenance says it came from a seed
  (including through ``upstream_component_provenance``), which is refused: its
  empty rows cannot be told from reviewed absents;
- ``assembled_run_seed_validity``: what ``assemble_refined_subject_masks``
  carries for components it copies from seed-derived sources.

``training_row_validity`` takes ``reads`` (a
``fisheye.shared.training_export_source_digest.SourceReadLog.view`` of the
run): the merged export's record of what it read. It is told, as each is
read, the arrays read, the paths looked for and not found, and the attributes
that decided the result. Nothing is read twice for it and no result changes.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from fisheye.shared.training_export_source_digest import SourceReadView

SEED_VALID_ARRAY = "seed_valid"
# On the seed run (subject_mask_runs/<run>).
SEED_VALIDITY_CONTRACT_ATTR = "seed_validity_contract"
SEED_RUN_SEMANTICS = "promptable_subject_mask_seed"
SEED_METHOD_PREFIX = "promptable_subject_mask_seed_"
# On the editable run (refined_subject_masks_runs/<run>).
EDITABLE_SEED_VALIDITY_ATTR = "seed_validity"
EDITABLE_SEED_VALIDITY_SCHEMA = "palette.refined_subject_mask_seed_validity.v1"
EXPORT_RULE = "supervised_where_seed_valid_or_edit_applied"


class SeedValidityError(ValueError):
    """Seed validity is malformed, missing where it is required, or not the seed's."""


def _note_attrs(reads: Optional["SourceReadView"], path: str, attrs: Any, names: Sequence[str]) -> None:
    """Tell ``reads`` whether each of ``names`` is in ``attrs`` (already in memory), and its value."""

    if reads is None:
        return
    for name in names:
        present = name in attrs
        reads.note_attribute(path, name, present, attrs.get(name) if present else None)


def _bool_matrix(
    group: Any, name: str, *, rows: int | None, columns: int, label: str,
    reads: Optional["SourceReadView"] = None,
) -> np.ndarray:
    if name not in group:
        raise SeedValidityError(f"{label}/{name} is missing")
    array = group[name]
    if np.dtype(array.dtype) != np.dtype(bool) or len(array.shape) != 2 or int(array.shape[1]) != columns:
        raise SeedValidityError(
            f"{label}/{name} must be (N, {columns}) bool; got {tuple(array.shape)} {np.dtype(array.dtype)}"
        )
    if rows is not None and int(array.shape[0]) != int(rows):
        raise SeedValidityError(f"{label}/{name} has {array.shape[0]} rows, not {rows}")
    stored = np.asarray(array[:])
    if reads is not None:
        reads.note_array(name, stored)
    return np.asarray(stored, dtype=bool)


def _array_sha256(array: np.ndarray) -> str:
    data = np.ascontiguousarray(np.asarray(array, dtype=bool))
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(v) for v in data.shape)).encode("ascii") + b"\0")
    digest.update(data.tobytes(order="C"))
    return digest.hexdigest()


def is_seed_run(group: Any) -> bool:
    attrs = group.attrs
    return (
        attrs.get("run_semantics") == SEED_RUN_SEMANTICS
        or str(attrs.get("method") or "").startswith(SEED_METHOD_PREFIX)
        or SEED_VALIDITY_CONTRACT_ATTR in attrs
        or SEED_VALID_ARRAY in group
    )


def seed_run_validity(
    group: Any, mask_labels: Sequence[str], *, label: str, reads: Optional["SourceReadView"] = None
) -> np.ndarray | None:
    """A seed run's ``seed_valid`` ``(N, C)``, or ``None`` for a run that is not a seed."""

    if reads is not None:
        # What is_seed_run decides on: three attributes, and whether seed_valid is there.
        _note_attrs(reads, "", group.attrs, ("run_semantics", "method", SEED_VALIDITY_CONTRACT_ATTR))
        if SEED_VALID_ARRAY not in group:
            reads.note_absent(SEED_VALID_ARRAY)
    if not is_seed_run(group):
        return None
    if not isinstance(group.attrs.get(SEED_VALIDITY_CONTRACT_ATTR), Mapping):
        raise SeedValidityError(f"{label} is a seed run without {SEED_VALIDITY_CONTRACT_ATTR}")
    return _bool_matrix(
        group, SEED_VALID_ARRAY, rows=None, columns=len(mask_labels), label=label, reads=reads
    )


def editable_run_seed_validity(
    source_group: Any,
    *,
    source_run: str,
    source_labels: Sequence[str],
    component_names: Sequence[str],
    rows: int,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """The validity columns, and the attr, an editable run made from this source carries.

    ``None`` when the source is not a seed run.
    """

    label = f"subject_mask_runs/{source_run}"
    valid = seed_run_validity(source_group, source_labels, label=label)
    if valid is None:
        return None
    if int(valid.shape[0]) != int(rows):
        raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} has {valid.shape[0]} rows, not {rows}")
    labels = [str(name) for name in source_labels]
    missing = [name for name in component_names if str(name) not in labels]
    if missing:
        raise SeedValidityError(f"{label} has no seed validity for components {missing}")
    columns = np.stack([valid[:, labels.index(str(name))] for name in component_names], axis=1)
    attr = {
        "schema": EDITABLE_SEED_VALIDITY_SCHEMA,
        "array": SEED_VALID_ARRAY,
        "components": [str(name) for name in component_names],
        "source_stage": "subject_mask_runs",
        "source_run": str(source_run),
        "source_method": source_group.attrs.get("method"),
        "source_seed_payload_sha256": source_group.attrs.get("seed_payload_sha256"),
        "seed_valid_sha256": _array_sha256(columns),
        "export_rule": EXPORT_RULE,
    }
    return columns, attr


def check_editable_run_seed_validity(
    root: Any, *, editable_run: str, seed_run: str
) -> dict[str, Any]:
    """Refuse an editable run that does not carry exactly its seed's validity; return the record."""

    label = f"refined_subject_masks_runs/{editable_run}"
    try:
        group = root["refined_subject_masks_runs"][str(editable_run)]
        seed = root["subject_mask_runs"][str(seed_run)]
    except KeyError as exc:
        raise SeedValidityError(f"run is absent: {exc}") from exc
    attr = group.attrs.get(EDITABLE_SEED_VALIDITY_ATTR)
    if not isinstance(attr, Mapping) or attr.get("schema") != EDITABLE_SEED_VALIDITY_SCHEMA:
        raise SeedValidityError(f"{label} carries no {EDITABLE_SEED_VALIDITY_ATTR} record")
    if attr.get("source_run") != str(seed_run) or attr.get("source_stage") != "subject_mask_runs":
        raise SeedValidityError(
            f"{label} carries the validity of {attr.get('source_stage')}/{attr.get('source_run')}, "
            f"not subject_mask_runs/{seed_run}"
        )
    labels = [str(item) for item in group.attrs.get("mask_labels") or []]
    if list(attr.get("components") or []) != labels:
        raise SeedValidityError(f"{label} seed validity components differ from its mask_labels")
    rows = int(group["masks_roi"].shape[0]) if "masks_roi" in group else None
    carried = _bool_matrix(group, SEED_VALID_ARRAY, rows=rows, columns=len(labels), label=label)
    expected = editable_run_seed_validity(
        seed, source_run=str(seed_run),
        source_labels=[str(item) for item in seed.attrs.get("mask_labels") or []],
        component_names=labels, rows=int(carried.shape[0]),
    )
    if expected is None:
        raise SeedValidityError(f"subject_mask_runs/{seed_run} is not a seed run")
    if not np.array_equal(carried, expected[0]) or attr.get("seed_valid_sha256") != expected[1]["seed_valid_sha256"]:
        raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} differs from the seed's")
    if attr.get("source_seed_payload_sha256") != seed.attrs.get("seed_payload_sha256"):
        raise SeedValidityError(f"{label} was made from another version of subject_mask_runs/{seed_run}")
    return dict(attr)


def _provenance_names_a_seed(payload: Any, *, depth: int = 0) -> bool:
    """True when a component provenance record, or any upstream record it carries, names a seed method.

    Assembly records the method of the run it copied from as ``source_method``
    and that run's own component provenance as ``upstream_component_provenance``,
    so a component assembled from an editable run of a seed names the seed one
    level down (and further down after repeated assembly).
    """

    if not isinstance(payload, Mapping) or depth > 16:
        return False
    if str(payload.get("source_method") or "").startswith(SEED_METHOD_PREFIX):
        return True
    return _provenance_names_a_seed(payload.get("upstream_component_provenance"), depth=depth + 1)


def _seed_derived_components(
    group: Any, mask_labels: Sequence[str], reads: Optional["SourceReadView"] = None
) -> list[str]:
    _note_attrs(reads, "", group.attrs, ("source_subject_mask_method",))
    if str(group.attrs.get("source_subject_mask_method") or "").startswith(SEED_METHOD_PREFIX):
        return [str(name) for name in mask_labels]
    components = group.get("components")
    derived: list[str] = []
    for name in mask_labels:
        try:
            provenance = components[str(name)]["provenance"] if components is not None else None
        except KeyError:
            provenance = None
        attrs = dict(provenance.attrs) if provenance is not None else None
        if reads is not None:
            if attrs is None:
                reads.note_absent(f"components/{name}/provenance")
            else:
                # What _provenance_names_a_seed reads of a component's provenance.
                _note_attrs(reads, f"components/{name}/provenance", attrs,
                            ("source_method", "upstream_component_provenance"))
        if attrs is not None and _provenance_names_a_seed(attrs):
            derived.append(str(name))
    return derived


seed_derived_components = _seed_derived_components


def copy_seed_validity(
    source_group: Any,
    *,
    source_stage: str,
    source_labels: Sequence[str],
    rows: Sequence[int],
    components: Sequence[str],
    dest_group: Any,
    label: str,
) -> np.ndarray | None:
    """Give a raw copy of selected rows and components the source's export validity.

    For writers that copy masks of a source run into a new
    ``subject_mask_runs/<run>`` (review datasets). The copy becomes a seed run
    for :func:`seed_run_validity`: ``seed_valid`` holds the source's export
    validity at the copied rows and components, and the copy's
    ``seed_validity_contract`` says where it came from. A source that restricts
    no row writes nothing and returns ``None``; a source made from a seed that
    carries no validity is refused by :func:`training_row_validity`.
    """

    labels = [str(name) for name in source_labels]
    total = int(source_group["masks_roi"].shape[0]) if "masks_roi" in source_group else None
    valid = training_row_validity(
        source_group, stage_group=str(source_stage), mask_labels=labels,
        rows=total if total is not None else len(np.asarray(source_group["source_crop_row_ids"])),
        label=label,
    )
    if valid is None:
        return None
    missing = [name for name in components if str(name) not in labels]
    if missing:
        raise SeedValidityError(f"{label} has no seed validity for components {missing}")
    selected = np.asarray(rows, dtype=np.int64)
    carried = np.asarray(valid, dtype=bool)[selected][:, [labels.index(str(name)) for name in components]]
    dest_group.create_array(SEED_VALID_ARRAY, data=np.ascontiguousarray(carried), overwrite=False)
    dest_group.attrs[SEED_VALIDITY_CONTRACT_ATTR] = {
        "array": SEED_VALID_ARRAY,
        "carried_from": {"source": str(label), "source_stage": str(source_stage),
                         "components": [str(name) for name in components]},
        "carried_rule": "source_export_validity_at_copied_rows",
        "empty_seed": "seed_valid_false_never_a_trained_absent",
    }
    return carried

ASSEMBLED_SOURCE_STAGE = "assembly"


def assembled_run_seed_validity(
    component_sources: Sequence[Mapping[str, Any]], *, rows: int
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """The ``seed_valid`` columns, and the attr, an assembled refined run carries.

    ``component_sources`` holds, per assembled component in run order,
    ``{"component", "source_stage", "source_run", "group", "mask_labels"}``.
    Each source's export validity (:func:`training_row_validity`) is read as
    the export would read it: a seed run gives ``seed_valid``, an editable run
    of a seed gives ``seed_valid | edit_applied``, a source that is not from a
    seed gives every row. So the assembled run's ``seed_valid`` already holds
    the source's applied edits, and the assembled run's own ``edit_applied``
    (reset by assembly) adds rows edited after assembly. A source made from a
    seed that carries no validity is refused by :func:`training_row_validity`.

    ``None`` when no source restricts any row: such an assembly writes no
    ``seed_valid`` and is exported exactly as before.
    """

    cache: dict[tuple[str, str], np.ndarray | None] = {}
    columns: list[np.ndarray] = []
    records: dict[str, dict[str, Any]] = {}
    restricted = False
    for item in component_sources:
        component = str(item["component"])
        stage, run = str(item["source_stage"]), str(item["source_run"])
        labels = [str(name) for name in item["mask_labels"]]
        key = (stage, run)
        if key not in cache:
            cache[key] = training_row_validity(
                item["group"], stage_group=stage, mask_labels=labels, rows=int(rows),
                label=f"{stage}/{run}",
            )
        valid = cache[key]
        if valid is None:
            columns.append(np.ones((int(rows),), dtype=bool))
            rule = "unrestricted_source_not_from_a_seed"
        else:
            if component not in labels:
                raise SeedValidityError(f"{stage}/{run} has no seed validity for component {component!r}")
            columns.append(np.asarray(valid[:, labels.index(component)], dtype=bool))
            rule = "seed_valid" if stage == "subject_mask_runs" else "seed_valid_or_edit_applied"
            restricted = True
        records[component] = {"source_stage": stage, "source_run": run, "carried_rule": rule}
    if not restricted:
        return None
    carried = np.stack(columns, axis=1) if columns else np.zeros((int(rows), 0), dtype=bool)
    attr = {
        "schema": EDITABLE_SEED_VALIDITY_SCHEMA,
        "array": SEED_VALID_ARRAY,
        "components": [str(item["component"]) for item in component_sources],
        "source_stage": ASSEMBLED_SOURCE_STAGE,
        "source_run": None,
        "component_sources": records,
        "seed_valid_sha256": _array_sha256(carried),
        "export_rule": EXPORT_RULE,
    }
    return carried, attr


def training_row_validity(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
) -> Optional[np.ndarray]:
    """Per row and component, whether the export may supervise it; ``None`` when unrestricted.

    ``reads``, when given, is told what was read to decide it (see the module).
    """

    if stage_group == "subject_mask_runs":
        valid = seed_run_validity(group, mask_labels, label=label, reads=reads)
        if valid is None:
            derived = _seed_derived_components(group, mask_labels, reads)
            if derived:
                raise SeedValidityError(
                    f"{label} was made from a mask seed ({derived}) but carries no seed validity, "
                    "so its empty seed rows cannot be told from reviewed absents"
                )
            return None
        if int(valid.shape[0]) != int(rows):
            raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} has {valid.shape[0]} rows, not {rows}")
        return valid
    if stage_group != "refined_subject_masks_runs":
        return None
    attr = group.attrs.get(EDITABLE_SEED_VALIDITY_ATTR)
    _note_attrs(reads, "", group.attrs, (EDITABLE_SEED_VALIDITY_ATTR,))
    no_seed_array = (attr is None or reads is not None) and SEED_VALID_ARRAY not in group
    if reads is not None and no_seed_array:
        reads.note_absent(SEED_VALID_ARRAY)
    if attr is None and no_seed_array:
        derived = _seed_derived_components(group, mask_labels, reads)
        if derived:
            raise SeedValidityError(
                f"{label} was made from a mask seed ({derived}) but carries no seed validity, "
                "so its empty seed rows cannot be told from reviewed absents"
            )
        return None
    if not isinstance(attr, Mapping) or attr.get("schema") != EDITABLE_SEED_VALIDITY_SCHEMA:
        raise SeedValidityError(f"{label} has {SEED_VALID_ARRAY} without a valid {EDITABLE_SEED_VALIDITY_ATTR} record")
    if list(attr.get("components") or []) != [str(name) for name in mask_labels]:
        raise SeedValidityError(f"{label} seed validity components differ from its mask_labels")
    valid = _bool_matrix(group, SEED_VALID_ARRAY, rows=rows, columns=len(mask_labels), label=label, reads=reads)
    if attr.get("seed_valid_sha256") != _array_sha256(valid):
        raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} changed after the editable run was made")
    edited = _bool_matrix(group, "edit_applied", rows=rows, columns=len(mask_labels), label=label, reads=reads)
    return valid | edited


def refined_run_row_validity(
    store_or_root: Any,
    refined_run: str | None = None,
    component_names: Sequence[str] | None = None,
) -> Optional[np.ndarray]:
    """Per row and component, whether ``refined_subject_masks_runs/<refined_run>`` may be supervised.

    For a generator that has only a store path (or an open root group), a
    refined run name and the component names it wants. The rule is
    :func:`training_row_validity`'s (``seed_valid | edit_applied`` for a run
    that carries seed validity, whether made by ``prepare_refined_subject_run``
    or by assembly; ``None`` for a run with no seed validity and no seed in its
    provenance; refused, ``SeedValidityError``, for a seed-derived run without
    validity or with validity that does not match its record). Returns
    ``(N, len(component_names))`` in ``component_names`` order, every run label
    when ``component_names`` is ``None``. A store path is opened read-only with
    unconsolidated metadata (a training store is a mutable archive). With
    ``refined_run=None``, ``store_or_root`` is the refined run's own group.
    """

    if isinstance(store_or_root, (str, bytes)) or hasattr(store_or_root, "__fspath__"):
        from fisheye.shared.zarr_helpers import open_zarr_group_direct
        from pathlib import Path

        root = open_zarr_group_direct(Path(store_or_root), mode="r")
    else:
        root = store_or_root
    if refined_run is None:
        group = root
        label = str(getattr(group, "path", "") or "refined subject-mask run")
    else:
        label = f"refined_subject_masks_runs/{refined_run}"
        try:
            group = root["refined_subject_masks_runs"][str(refined_run)]
        except KeyError as exc:
            raise SeedValidityError(f"{label} is absent") from exc
    labels = [str(name) for name in group.attrs.get("mask_labels") or []]
    if "masks_roi" in group:
        rows = int(group["masks_roi"].shape[0])
    elif "source_crop_row_ids" in group:
        rows = int(group["source_crop_row_ids"].shape[0])
    else:
        raise SeedValidityError(f"{label} has neither masks_roi nor source_crop_row_ids to count rows")
    valid = training_row_validity(
        group, stage_group="refined_subject_masks_runs", mask_labels=labels, rows=rows, label=label,
    )
    if valid is None or component_names is None:
        return valid
    missing = [name for name in component_names if str(name) not in labels]
    if missing:
        raise SeedValidityError(f"{label} has no components {missing}")
    return np.asarray(valid, dtype=bool)[:, [labels.index(str(name)) for name in component_names]]


__all__ = [
    "ASSEMBLED_SOURCE_STAGE",
    "refined_run_row_validity",
    "assembled_run_seed_validity",
    "EDITABLE_SEED_VALIDITY_ATTR",
    "EDITABLE_SEED_VALIDITY_SCHEMA",
    "EXPORT_RULE",
    "SEED_VALID_ARRAY",
    "SeedValidityError",
    "check_editable_run_seed_validity",
    "copy_seed_validity",
    "editable_run_seed_validity",
    "is_seed_run",
    "seed_derived_components",
    "seed_run_validity",
    "training_row_validity",
]
