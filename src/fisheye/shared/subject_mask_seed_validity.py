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
  is ``seed_valid | edit_applied | marked_absent`` (a person who drew and
  applied a row, or marked the part absent, makes it supervised). A run that
  carries no seed validity returns ``None`` and is
  exported exactly as before, unless its provenance says it came from a seed
  (including through ``upstream_component_provenance``), which is refused: its
  empty rows cannot be told from reviewed absents;
- ``assembled_run_seed_validity``: what ``assemble_refined_subject_masks``
  carries for components it copies from seed-derived sources.

The explicit "this part is absent" mark
(docs/design/2026-12-24-mask-absent-mark/README.md) is owned here too.
``edit_applied`` means "the mask differs from the seed", so an applied empty
mask on an empty seed row leaves both terms false. An editable run therefore
may hold ``marked_absent`` ``(N, C)``, created on the first true mark:

- ``write_marked_absent`` (checked first by ``check_marked_absent_flags``) is
  what the row writers call where they write ``edit_applied``;
- ``marked_absent_cells`` and ``refined_run_row_validity_terms`` read it;
- ``refuse_marked_nonempty_masks`` is the export's refusal of a marked cell
  whose mask has pixels;
- ``assembled_run_marked_absent`` and ``carried_marked_absent_flags`` carry
  it through assembly and through a rewrite of unchanged pixels.

A run without the array behaves exactly as before the mark existed.

Rows without named crop pixels
(docs/design/2026-12-24-seed-crop-compression/README.md, "Row validity
excludes rows without named crop pixels"). The three terms above say what was
*written* on a row. Whether a row may be *supervised* also needs its crop
pixels to have a named format: ``training_row_validity`` ANDs the written
validity with "this row is not excluded", where the excluded rows come only
from the mask run's crop run (``crop_runs/<source_crop_run>``, through
``crop_consumer.crop_run_rows_excluded_for_unnamed_pixels``), never from seed
reasons, so a run that was never seeded is covered too. A crop run with no
named row excludes nothing, and then every result here is exactly what it was
before this rule. ``refined_run_row_validity_terms`` stays the written terms
without the exclusion; ``rows_excluded_for_unnamed_crop_pixels`` and
``training_row_validity_detail`` show the exclusion.

``training_row_validity``, ``marked_absent_matrix`` and
``refuse_marked_nonempty_masks`` take ``reads`` (a
``fisheye.shared.training_export_source_digest.SourceReadLog.view`` of the
run): the merged export's record of what it read. It is told, as each is
read, the arrays read (``seed_valid``, ``edit_applied``, ``marked_absent``),
the paths looked for and not found, and the attributes that decided the
result. Nothing is read twice for it and no result changes.
``rows_excluded_for_unnamed_crop_pixels`` and ``training_row_validity_detail``
take it too and note what the exclusion reads: the run's ``source_crop_run``
and ``source_crop_row_ids``, and what the crop helper reads of the crop run.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from fisheye.shared.training_export_source_digest import SourceReadView

SEED_VALID_ARRAY = "seed_valid"
# On the seed run (subject_mask_runs/<run>).
SEED_VALIDITY_CONTRACT_ATTR = "seed_validity_contract"
SEED_RUN_SEMANTICS = "promptable_subject_mask_seed"
SEED_METHOD_PREFIX = "promptable_subject_mask_seed_"
# On a seed run sealed although its crops are not ones the model was trained
# on, and copied to the editable run made from it (with the seed run's name).
SEED_TRAINED_ON_OVERRIDE_ATTR = "seed_trained_on_override"
SEED_TRAINED_ON_OVERRIDE_SOURCE_ATTR = "seed_trained_on_override_source"
# On the editable run (refined_subject_masks_runs/<run>).
EDITABLE_SEED_VALIDITY_ATTR = "seed_validity"
EDITABLE_SEED_VALIDITY_SCHEMA = "palette.refined_subject_mask_seed_validity.v1"
# Recorded in every editable run's ``seed_validity`` attr and in exports of
# runs that hold no mark. It is a record, never compared, and stays as it is:
# existing stores carry it, and a run without marks is supervised by exactly
# this rule.
EXPORT_RULE = "supervised_where_seed_valid_or_edit_applied"
# The explicit absent mark, on the editable run only.
MARKED_ABSENT_ARRAY = "marked_absent"
# The parts that can truly be out of view. Never ``subject_body``. The last three are the
# parts of ``subject_v1_eyes_rostral_caudal``; a mark on ``eyes_both`` says both eyes are
# absent (one visible eye is a drawn row).
MARKED_ABSENT_COMPONENTS = (
    "eye_left", "eye_right", "swim_bladder",
    "eyes_both", "swim_bladder_rostral", "swim_bladder_caudal",
)
MARKED_ABSENT_CONTRACT_ATTR = "marked_absent_contract"
MARKED_ABSENT_SCHEMA = "palette.refined_subject_mask_marked_absent.v1"
# Recorded where a run holds at least one mark.
MARKED_ABSENT_RULE = "supervised_where_seed_valid_or_edit_applied_or_marked_absent"
# Appended to a recorded rule (``<rule>+<this>``), or recorded alone for a run
# that carries no seed validity, only where the run's crop run excludes at
# least one row. Never recorded otherwise.
UNNAMED_CROP_ROWS_EXCLUDED_RULE = "crop_rows_with_unnamed_pixels_excluded"
# The seed method whose runs are made on a crop run named by row: for it, and
# for runs made from it, a crop run that cannot be resolved is refused. Equal to
# ``fisheye.segmentation.subject_mask_seed_validation.SEED_METHOD``.
SEED_METHOD_NAMED_BY_ROW = f"{SEED_METHOD_PREFIX}v4"
# What a seed run stores per row and component of why it did or did not seed
# it, and the code it writes on every component of a row whose crop pixels
# had no named format when it was seeded (only a seed that records its crop
# source writes it). Owned by ``fisheye.segmentation.subject_mask_seed_validation``
# (``SEED_REASON_ARRAY``, ``SEED_REASON_CODES["crop_pixels_not_named"]``), which
# this layer cannot import; a test holds the two equal.
SEED_REASON_ARRAY = "seed_reason_code"
SEED_REASON_CROP_PIXELS_NOT_NAMED = 13
# The record a seed writes of the crop run it was seeded on, and the entry of
# it that says how that crop run named its rows. A seed writes the code above
# only when it looked at the row naming, and a seed that looked recorded it
# here; a seed of an earlier method (``promptable_subject_mask_seed_v3``, the
# seeds of the November 2026 stores) has no such record and could not write
# the code. Owned by ``fisheye.segmentation.subject_mask_seed_crop_source``
# (``SEED_CROP_SOURCE_ATTR``, ``seed_crop_source_record``); a test holds the
# two equal.
SEED_CROP_SOURCE_ATTR = "seed_crop_source"
SEED_CROP_SOURCE_ROW_NAMING = "row_naming"
SOURCE_CROP_RUN_ATTR = "source_crop_run"


class SeedValidityError(ValueError):
    """Seed validity is malformed, missing where it is required, or not the seed's."""


class MarkedAbsentError(SeedValidityError):
    """An absent mark is refused, or a stored mark contradicts its mask or its contract."""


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


def editable_run_trained_on_override_attrs(source_group: Any, *, source_run: str) -> dict[str, Any]:
    """The attributes an editable run made from this seed carries for the seed's trained-on override.

    Empty unless the source is a seed run sealed with the override (its
    ``seed_trained_on_override`` record says ``used`` true): then the record
    under the same name, and which seed run it was copied from. A person
    reviewing the editable run sees that its seeds were made from crops the
    model was not trained on without following ``source_subject_mask_run``.
    """

    record = source_group.attrs.get(SEED_TRAINED_ON_OVERRIDE_ATTR)
    if not is_seed_run(source_group) or not isinstance(record, Mapping) or record.get("used") is not True:
        return {}
    return {
        SEED_TRAINED_ON_OVERRIDE_ATTR: dict(record),
        SEED_TRAINED_ON_OVERRIDE_SOURCE_ATTR: {"source_stage": "subject_mask_runs",
                                               "source_run": str(source_run)},
    }


def check_editable_run_trained_on_override(
    root: Any, *, editable_run: str, seed_run: str
) -> dict[str, Any] | None:
    """Refuse an editable run that does not carry exactly its seed's override; return the record or None.

    Present, equal and naming the seed when the seed carries a used override;
    both attributes absent when it does not.
    """

    label = f"refined_subject_masks_runs/{editable_run}"
    try:
        group = root["refined_subject_masks_runs"][str(editable_run)]
        seed = root["subject_mask_runs"][str(seed_run)]
    except KeyError as exc:
        raise SeedValidityError(f"run is absent: {exc}") from exc
    expected = editable_run_trained_on_override_attrs(seed, source_run=str(seed_run))
    for name in (SEED_TRAINED_ON_OVERRIDE_ATTR, SEED_TRAINED_ON_OVERRIDE_SOURCE_ATTR):
        carried = group.attrs.get(name)
        if carried != expected.get(name):
            raise SeedValidityError(
                f"{label} {name} is {carried!r}; its seed subject_mask_runs/{seed_run} gives "
                f"{expected.get(name)!r}"
            )
    return expected.get(SEED_TRAINED_ON_OVERRIDE_ATTR)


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
    the export would read it, less the absent marks: a seed run gives
    ``seed_valid``, an editable run of a seed gives ``seed_valid |
    edit_applied``, a source that is not from a seed gives every row. The
    source's marks are not folded in: assembly carries them as the assembled
    run's own ``marked_absent`` (:func:`assembled_run_marked_absent`), so a
    marked row stays valid by its mark and the mark can still be withdrawn. So the assembled run's ``seed_valid`` already holds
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
            cache[key] = _validity_without_marks(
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


@dataclass(frozen=True)
class RowValidityTerms:
    """The terms of an editable run's row validity, each ``(N, C)`` bool; ``valid`` is their OR."""

    seed_valid: np.ndarray
    edit_applied: np.ndarray
    marked_absent: np.ndarray
    valid: np.ndarray


def _editable_run_validity_terms(
    group: Any, *, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
) -> RowValidityTerms:
    """The terms of a run that carries a checked ``seed_validity`` record (the caller checked it).

    ``reads``, when given, is told the three arrays as read, or that ``marked_absent`` is absent.
    """

    attr = group.attrs.get(EDITABLE_SEED_VALIDITY_ATTR)
    valid = _bool_matrix(group, SEED_VALID_ARRAY, rows=rows, columns=len(mask_labels), label=label, reads=reads)
    if attr.get("seed_valid_sha256") != _array_sha256(valid):
        raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} changed after the editable run was made")
    edited = _bool_matrix(group, "edit_applied", rows=rows, columns=len(mask_labels), label=label, reads=reads)
    marked = _marked_absent_matrix(group, mask_labels=mask_labels, rows=rows, label=label, reads=reads)
    if marked is None:
        # No array: exactly the rule and the result before the mark existed.
        return RowValidityTerms(valid, edited, np.zeros_like(valid), valid | edited)
    return RowValidityTerms(valid, edited, marked, valid | edited | marked)


def _validity_without_marks(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str
) -> Optional[np.ndarray]:
    """The written validity less the absent marks (same refusals), for assembly.

    Without the exclusion of rows without named crop pixels: the assembled run
    stores what was written, exactly as before that rule, and names the same
    crop run as its sources, so the exclusion is applied when it is read.
    """

    valid = _written_row_validity(group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label)
    if valid is None or stage_group != "refined_subject_masks_runs" or MARKED_ABSENT_ARRAY not in group:
        return valid
    terms = _editable_run_validity_terms(group, mask_labels=mask_labels, rows=rows, label=label)
    return terms.seed_valid | terms.edit_applied


def _written_row_validity(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
) -> Optional[np.ndarray]:
    """What was written per row and component (``seed_valid | edit_applied | marked_absent``).

    ``None`` when the run restricts no row. This is the whole of
    ``training_row_validity`` as it was before rows without named crop pixels
    were excluded; nothing in it reads the crop run.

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
    terms = _editable_run_validity_terms(group, mask_labels=mask_labels, rows=rows, label=label, reads=reads)
    return terms.valid


# ---------------------------------------------------------------------------
# rows without named crop pixels


@dataclass(frozen=True)
class UnnamedCropRowExclusion:
    """The rows of a mask run that may not be supervised because their crop pixels are not named.

    ``excluded_rows`` is ``(N,)`` bool in the mask run's row order, all false
    when the crop run excludes nothing or could not be resolved. ``resolved``
    says whether the crop run was read; when it was not,
    ``not_resolved_reason`` says why (and nothing is excluded: only a run that
    is not from a ``SEED_METHOD_NAMED_BY_ROW`` seed gets here, the others are
    refused).

    ``not_judged_reason`` is a different outcome: the crop run was found and
    read, the crop pixel reader refused what the run declares about itself
    (``crop_consumer.CropRunDeclaredStateRefusal``), and the crop run is of
    a kind that cannot be named by row, so it can have no excluded row.
    The reason is the reader's own text. Nothing is excluded then. A crop
    run that can be named by row is refused instead, and so is a run from a
    ``SEED_METHOD_NAMED_BY_ROW`` seed on any crop run. ``resolved`` is true
    and ``not_resolved_reason`` is ``None`` in that case.
    """

    excluded_rows: np.ndarray
    excluded_row_count: int
    excluded_row_reasons: Mapping[str, int]
    crop_run: Optional[str]
    crop_rule: Optional[str]
    resolved: bool
    not_resolved_reason: Optional[str] = None
    # The crop run's own excluded rows, one bool per stored crop row, when
    # rows are excluded; ``None`` otherwise. ``excluded_rows`` is this in the
    # mask run's row order. For a reader that takes pixels by crop row (the
    # merged export pairs mask row ``i`` with crop row ``i``).
    crop_excluded_rows: Optional[np.ndarray] = None
    # Set when the crop pixel reader refused the crop run's declared state (see above).
    not_judged_reason: Optional[str] = None

    def record(self) -> dict[str, Any]:
        """What a reader records beside its rule; empty when no row is excluded."""

        if not self.excluded_row_count:
            return {}
        return {
            "rule": self.crop_rule,
            "crop_run": self.crop_run,
            "excluded_row_count": int(self.excluded_row_count),
            "excluded_row_reasons": {str(k): int(v) for k, v in self.excluded_row_reasons.items()},
        }


@dataclass(frozen=True)
class TrainingRowValidity:
    """:func:`training_row_validity` with what it was made of.

    ``valid`` is what :func:`training_row_validity` returns. ``written`` is
    the validity before the exclusion (``None`` for a run that restricts no
    row). ``exclusion`` is the crop run's part.
    """

    valid: Optional[np.ndarray]
    written: Optional[np.ndarray]
    exclusion: UnnamedCropRowExclusion

    def export_rule(self, marked: np.ndarray | None) -> str:
        """The rule a reader records; the string of ``validity_export_rule(marked)`` when no row is excluded."""

        return validity_export_rule(marked, self.exclusion, seed_validity=self.written is not None)


def _nothing_excluded(rows: int, *, crop_run: Optional[str] = None, reason: Optional[str] = None,
                      crop_rule: Optional[str] = None,
                      not_judged_reason: Optional[str] = None) -> UnnamedCropRowExclusion:
    return UnnamedCropRowExclusion(
        excluded_rows=np.zeros((int(rows),), dtype=bool), excluded_row_count=0, excluded_row_reasons={},
        crop_run=crop_run, crop_rule=crop_rule, resolved=reason is None, not_resolved_reason=reason,
        not_judged_reason=not_judged_reason,
    )


def _made_from_a_seed_named_by_row(
    group: Any, mask_labels: Sequence[str], reads: Optional["SourceReadView"] = None
) -> bool:
    """Whether the run is a ``SEED_METHOD_NAMED_BY_ROW`` seed, or was made from one.

    Reads the run's ``method`` (a seed run), its ``seed_validity`` record's
    ``source_method`` and its ``source_subject_mask_method`` (an editable run
    of a seed), and the component provenance chain (an assembled run).
    ``reads``, when given, is told each as far as the reading goes.
    """

    attrs = group.attrs
    _note_attrs(reads, "", attrs, ("method",))
    if str(attrs.get("method") or "") == SEED_METHOD_NAMED_BY_ROW:
        return True
    record = attrs.get(EDITABLE_SEED_VALIDITY_ATTR)
    _note_attrs(reads, "", attrs, (EDITABLE_SEED_VALIDITY_ATTR,))
    if isinstance(record, Mapping) and str(record.get("source_method") or "") == SEED_METHOD_NAMED_BY_ROW:
        return True
    _note_attrs(reads, "", attrs, ("source_subject_mask_method",))
    if str(attrs.get("source_subject_mask_method") or "") == SEED_METHOD_NAMED_BY_ROW:
        return True
    components = group.get("components") if hasattr(group, "get") else None
    for name in mask_labels:
        try:
            payload: Any = dict(components[str(name)]["provenance"].attrs) if components is not None else None
        except (KeyError, TypeError):
            payload = None
        if reads is not None:
            if payload is None:
                reads.note_absent(f"components/{name}/provenance")
            else:
                _note_attrs(reads, f"components/{name}/provenance", payload,
                            ("source_method", "upstream_component_provenance"))
        for _depth in range(17):
            if not isinstance(payload, Mapping):
                break
            if str(payload.get("source_method") or "") == SEED_METHOD_NAMED_BY_ROW:
                return True
            payload = payload.get("upstream_component_provenance")
    return False


def _store_root_of(group: Any, *, stage_group: str) -> tuple[Any, Optional[str]]:
    """``(root group, None)`` of the store a mask run's group is in, or ``(None, why not)``.

    The run group must be ``<stage_group>/<run>`` of a Zarr store: the root is
    the group's own store at the empty path, opened read-only with
    unconsolidated metadata (the reopening leaves the caller's store object
    as it was).
    """

    store_path = getattr(group, "store_path", None)
    store = getattr(store_path, "store", None)
    path = getattr(group, "path", None)
    if store is None or not isinstance(path, str):
        return None, "its group is not a group of a Zarr store, so the store root cannot be found"
    parts = [part for part in path.split("/") if part]
    if len(parts) != 2 or parts[0] != str(stage_group):
        return None, (
            f"its group path {path!r} is not {stage_group}/<run>, so the store root cannot be found from it"
        )
    import zarr

    try:
        return zarr.open_group(store=store, path="", mode="r", use_consolidated=False), None
    except FileNotFoundError:  # zarr's GroupNotFoundError: no group at the store root
        return None, "its store has no root group"


def _seed_runs_of(
    group: Any, root: Any, *, store_reads: Optional["SourceReadView"] = None, depth: int = 0
) -> list[str]:
    """Names of the ``subject_mask_runs`` a refined run's ``seed_validity`` record says it was made from.

    An editable run names one (``source_stage`` ``subject_mask_runs``); an
    assembled run names its component sources, each a seed run or a refined
    run with a record of its own, which is followed. Empty for a run without
    a record. ``store_reads`` is told the record of each refined run followed.
    """

    record = group.attrs.get(EDITABLE_SEED_VALIDITY_ATTR)
    if not isinstance(record, Mapping) or depth > 8:
        return []
    if record.get("source_stage") == "subject_mask_runs":
        return [str(record.get("source_run"))]
    if record.get("source_stage") != ASSEMBLED_SOURCE_STAGE:
        return []
    names: list[str] = []
    sources = record.get("component_sources")
    for item in (sources.values() if isinstance(sources, Mapping) else ()):
        if not isinstance(item, Mapping):
            continue
        stage, run = str(item.get("source_stage")), str(item.get("source_run"))
        if stage == "subject_mask_runs":
            found = [run]
        elif stage == "refined_subject_masks_runs":
            try:
                source = root[stage][run]
            except KeyError:
                if store_reads is not None:
                    store_reads.note_absent(f"{stage}/{run}")
                continue
            _note_attrs(store_reads, f"{stage}/{run}", source.attrs, (EDITABLE_SEED_VALIDITY_ATTR,))
            found = _seed_runs_of(source, root, store_reads=store_reads, depth=depth + 1)
        else:
            found = []
        names.extend(name for name in found if name not in names)
    return names


def _seed_can_hold_the_reason(
    seed: Any, reasons: np.ndarray, *, reads: Optional["SourceReadView"] = None, path: str = ""
) -> bool:
    """Whether a seed run could have written ``SEED_REASON_CROP_PIXELS_NOT_NAMED``.

    Decided on what the seed itself stores, any one of:

    - it records how its crop run named its rows (``SEED_CROP_SOURCE_ATTR``
      holding ``SEED_CROP_SOURCE_ROW_NAMING``): the record of having looked,
      which the seed validator requires of every seed that may write the code;
    - its ``method`` is ``SEED_METHOD_NAMED_BY_ROW``, so a seed of that
      method whose record was removed is still held to its rows;
    - its reasons hold the code.

    A seed for which none holds (a ``promptable_subject_mask_seed_v3`` seed)
    seeded a row cut from the full frame like any other row: its reasons say
    nothing about which rows had named crop pixels, and that they hold no
    such code is not a statement that every row was named. ``reads``, when
    given, is told the two attributes at ``path``.
    """

    attrs = seed.attrs
    _note_attrs(reads, path, attrs, (SEED_CROP_SOURCE_ATTR, "method"))
    record = attrs.get(SEED_CROP_SOURCE_ATTR)
    if isinstance(record, Mapping) and isinstance(record.get(SEED_CROP_SOURCE_ROW_NAMING), Mapping):
        return True
    if str(attrs.get("method") or "") == SEED_METHOD_NAMED_BY_ROW:
        return True
    return bool((np.asarray(reasons) == SEED_REASON_CROP_PIXELS_NOT_NAMED).any())


def _seed_rows_without_named_crop_pixels(
    group: Any, *, stage_group: str, rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
) -> tuple[list[str], np.ndarray, list[str]]:
    """What the seed says: the rows it wrote as having no named crop pixels.

    ``(seed runs the rows are taken from, (rows,) bool, what could not be
    read)``. The seeds are the run itself when it is a mask seed storing its
    reasons (``SEED_REASON_ARRAY``), else the seeds a refined run was made
    from (:func:`_seed_runs_of`); a row is marked when a seed wrote
    ``SEED_REASON_CROP_PIXELS_NOT_NAMED`` on any component of it. Only a seed
    that could have written the code (:func:`_seed_can_hold_the_reason`) is
    among the seeds the rows are taken from: a seed that could not says
    nothing about them, and is neither named nor counted as unread. The
    third value says, in words, each thing that kept a seed's reasons from
    being read: a run under ``subject_mask_runs`` that stores no reasons, a
    seed run that is no longer in the store or stores none, a store root
    that cannot be found from the group. A refined run without a
    ``seed_validity`` record gives no seed and nothing unread: it was never
    seeded, as far as it says. A seed whose reasons do not have one row per
    row of the run is refused.

    ``reads`` (the run) and ``store_reads`` (the store root) are told each
    reason array as read, what each seed stores of whether it could write
    the code, and each seed run or reason array that is not there.
    """

    def marked(array: Any, seed_label: str) -> np.ndarray:
        reasons = np.asarray(array)
        if reasons.ndim != 2 or int(reasons.shape[0]) != int(rows):
            raise SeedValidityError(
                f"{label}: {seed_label}/{SEED_REASON_ARRAY} has shape {tuple(reasons.shape)}, not one row "
                f"per row of the run ({int(rows)}), so the rows its seed left unnamed cannot be matched"
            )
        # ANY component, on purpose. The seed writer puts the code on every
        # component of such a row and the seed validator refuses a seed that
        # does otherwise, so in a seed as written the two readings agree. In
        # a stored seed where they do not, a row carrying the code on some
        # components only is taken as unnamed: read as named (ALL), it would
        # agree with a crop run that does not leave it out, and be exported.
        on_any_component = (reasons == SEED_REASON_CROP_PIXELS_NOT_NAMED).any(axis=1)
        return on_any_component

    unnamed = np.zeros((int(rows),), dtype=bool)
    if stage_group == "subject_mask_runs":
        if SEED_REASON_ARRAY not in group:
            if reads is not None:
                reads.note_absent(SEED_REASON_ARRAY)
            return [], unnamed, [f"it stores no {SEED_REASON_ARRAY}"]
        stored = np.asarray(group[SEED_REASON_ARRAY][:])
        if reads is not None:
            reads.note_array(SEED_REASON_ARRAY, stored)
        rows_marked = marked(stored, label)
        if not _seed_can_hold_the_reason(group, stored, reads=reads):
            return [], unnamed, []
        return [label], rows_marked, []
    if stage_group != "refined_subject_masks_runs":
        return [], unnamed, []
    _note_attrs(reads, "", group.attrs, (EDITABLE_SEED_VALIDITY_ATTR,))
    if not isinstance(group.attrs.get(EDITABLE_SEED_VALIDITY_ATTR), Mapping):
        return [], unnamed, []
    root, why_not = _store_root_of(group, stage_group=stage_group)
    if root is None:
        return [], unnamed, [f"the seed its {EDITABLE_SEED_VALIDITY_ATTR} record names cannot be looked up ({why_not})"]
    names: list[str] = []
    unread: list[str] = []
    for name in _seed_runs_of(group, root, store_reads=store_reads):
        path = f"subject_mask_runs/{name}"
        try:
            seed = root["subject_mask_runs"][name]
        except KeyError:
            if store_reads is not None:
                store_reads.note_absent(path)
            unread.append(f"its seed run {path} is no longer in the store")
            continue
        if SEED_REASON_ARRAY not in seed:
            if store_reads is not None:
                store_reads.note_absent(f"{path}/{SEED_REASON_ARRAY}")
            unread.append(f"its seed run {path} stores no {SEED_REASON_ARRAY}")
            continue
        stored = np.asarray(seed[SEED_REASON_ARRAY][:])
        if store_reads is not None:
            store_reads.note_array(f"{path}/{SEED_REASON_ARRAY}", stored)
        rows_marked = marked(stored, path)
        if not _seed_can_hold_the_reason(seed, stored, reads=store_reads, path=path):
            continue
        unnamed |= rows_marked
        names.append(path)
    return names, unnamed, unread


def _refuse_rows_the_seed_left_unnamed_and_the_crop_run_does_not(
    exclusion: "UnnamedCropRowExclusion", group: Any, *, stage_group: str, mask_labels: Sequence[str],
    rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
) -> "UnnamedCropRowExclusion":
    """``exclusion``, unless the run's seed says other rows have no named crop pixels.

    A seed that looks at how its crop run names its rows writes
    ``crop_pixels_not_named`` on exactly the rows the crop run left unnamed
    when it was written (the seed validator holds the two equal). The rows
    the crop run excludes now must be those rows. When they are not, the crop
    run's pixel evidence changed after seeding: with a piece of evidence lost
    the crop run names no row, excludes nothing, and a mask drawn on a
    fallback row would be exported again. That is refused, for the seed run
    and for every run made from it.

    Only a seed that could have written the reason is compared
    (:func:`_seed_can_hold_the_reason`). A seed that could not (a
    ``promptable_subject_mask_seed_v3`` seed) holds none on any row, whatever
    its crop run: comparing its empty set with a crop run that leaves rows
    out would refuse a run whose crop run is exactly as it was seeded. For
    such a run the crop run's exclusion applies as for a run that was never
    seeded: the rows are left out and recorded. A seed that could have
    written the reason and holds none, on a crop run that leaves rows out,
    is refused as before.

    When a seed's reasons cannot be read (the seed run was removed from the
    store, or stores no reason array), a run that is a
    ``SEED_METHOD_NAMED_BY_ROW`` seed or was made from one is refused too
    (:func:`_made_from_a_seed_named_by_row`, the predicate of the "crop run
    cannot be resolved" refusal): the seed held the only record of which
    rows were unnamed when it was written. Any other run is compared with
    the seeds that can be read and could have written the reason, and is not
    checked when there is none.
    """

    seed_runs, seed_rows, unread = _seed_rows_without_named_crop_pixels(
        group, stage_group=stage_group, rows=rows, label=label, reads=reads, store_reads=store_reads)
    if unread and _made_from_a_seed_named_by_row(group, mask_labels, reads):
        raise SeedValidityError(
            f"{label} comes from a {SEED_METHOD_NAMED_BY_ROW} mask seed but {'; '.join(unread)}: the seed "
            "held the only record of the rows that had no named crop pixels when it was written, so the rows "
            f"its crop run crop_runs/{exclusion.crop_run} leaves out now cannot be checked against it"
        )
    if not seed_runs:
        return exclusion
    if np.array_equal(seed_rows, np.asarray(exclusion.excluded_rows, dtype=bool)):
        return exclusion

    def listed(flags: np.ndarray) -> str:
        found = [int(row) for row in np.flatnonzero(flags)]
        return f"{found[:20]}{' ...' if len(found) > 20 else ''} ({len(found)} of {int(rows)})"

    made_from = "is a mask seed that" if stage_group == "subject_mask_runs" else (
        f"was made from mask seed {', '.join(seed_runs)}, which")
    raise SeedValidityError(
        f"{label} {made_from} wrote rows {listed(seed_rows)} as having no named crop pixels, but its crop "
        f"run crop_runs/{exclusion.crop_run} now leaves out rows {listed(exclusion.excluded_rows)}: the crop "
        "run's pixel evidence (or the run's pairing with its crop rows) changed since the seed was written, "
        "so the rows without named crop pixels cannot be told from the others"
    )


def _crop_run_group_of(
    group: Any, *, stage_group: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
) -> tuple[Any, Optional[str], Optional[str]]:
    """``(crop group, crop run name, None)`` for a mask run's group, or ``(None, name, why not)``.

    The run group must be ``<stage_group>/<run>`` of a Zarr store: the store
    root is the group's own store at the empty path, opened read-only with
    unconsolidated metadata (the reopening leaves the caller's store object
    as it was), and the crop run is ``crop_runs/<source_crop_run>`` under it.
    Reads only. ``reads`` (the run) is told ``source_crop_run``; ``store_reads``
    (the store root) a ``crop_runs`` or ``crop_runs/<name>`` that is not there.
    """

    name = group.attrs.get(SOURCE_CROP_RUN_ATTR)
    _note_attrs(reads, "", group.attrs, (SOURCE_CROP_RUN_ATTR,))
    if not isinstance(name, str) or not name.strip():
        return None, None, f"it has no {SOURCE_CROP_RUN_ATTR} attribute"
    name = name.strip()
    root, why_not = _store_root_of(group, stage_group=stage_group)
    if root is None:
        return None, name, why_not
    import zarr

    crop_parent = root.get("crop_runs")
    if not isinstance(crop_parent, zarr.Group) or name not in crop_parent:
        if store_reads is not None:
            store_reads.note_absent(f"crop_runs/{name}")
        return None, name, f"crop_runs/{name} is absent from its store"
    crop_group = crop_parent[name]
    if not isinstance(crop_group, zarr.Group):
        return None, name, f"crop_runs/{name} is not a group"
    return crop_group, name, None


def _mask_rows_excluded(
    group: Any, crop_excluded: np.ndarray, *, rows: int, reads: Optional["SourceReadView"] = None
) -> Optional[np.ndarray]:
    """The crop run's excluded rows in the mask run's row order; ``None`` when the rows cannot be matched.

    Through the run's ``source_crop_row_ids`` (one crop row per mask row) when
    it holds them for every row and they are rows of the crop run; otherwise
    row for row when the two runs have the same number of rows. ``reads``,
    when given, is told ``source_crop_row_ids`` as read, or that it is absent.
    """

    total = int(crop_excluded.shape[0])
    has_ids = hasattr(group, "__contains__") and "source_crop_row_ids" in group
    if reads is not None and not has_ids:
        reads.note_absent("source_crop_row_ids")
    if has_ids:
        ids = np.asarray(group["source_crop_row_ids"][:])
        if reads is not None:
            reads.note_array("source_crop_row_ids", ids)
        if (
            ids.ndim == 1 and int(ids.shape[0]) == int(rows) and np.issubdtype(ids.dtype, np.integer)
            and (ids.size == 0 or (int(ids.min()) >= 0 and int(ids.max()) < total))
        ):
            return np.asarray(crop_excluded[ids.astype(np.int64)], dtype=bool)
    if total == int(rows):
        return np.asarray(crop_excluded, dtype=bool).copy()
    return None


def rows_excluded_for_unnamed_crop_pixels(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
    crop_group: Any = None,
    crop_run: Optional[str] = None,
) -> UnnamedCropRowExclusion:
    """The rows of a mask run whose crop pixels have no named format, from its crop run only.

    ``group`` is the run's own group under ``subject_mask_runs`` or
    ``refined_subject_masks_runs`` (any other ``stage_group`` excludes
    nothing). The crop run is the one the run names in ``source_crop_run``,
    under the same store root; the excluded rows are
    ``crop_consumer.crop_run_rows_excluded_for_unnamed_pixels`` of it. Of its
    errors only the reader's refusal of the crop run's declared state is
    handled (below); any other is raised as it is. Seed reasons are not
    read. A crop run with no named row excludes nothing.

    When the crop run cannot be resolved (no ``source_crop_run``, the store
    root cannot be found from the group, the crop run is absent, or its
    excluded rows cannot be matched to the mask rows), a run that is a
    ``SEED_METHOD_NAMED_BY_ROW`` seed or was made from one is refused
    (``SeedValidityError``); any other run excludes nothing and says why in
    ``not_resolved_reason``.

    When the crop run resolves and the crop pixel reader refuses what it
    declares about itself (``crop_consumer.CropRunDeclaredStateRefusal``: a
    declared pixel contract that contradicts its source profile, a
    ``run_manifest`` of another schema, ...), its pixel naming cannot be
    judged. What follows depends on the crop run (maintainer decision
    2026-12-31):

    - a crop run that can be named by row
      (``crop_consumer.crop_run_can_be_named_by_row``: an acquisition-hybrid
      run, the only kind that can hold rows cut from the full frame): every
      mask run on it is refused (``SeedValidityError``, naming the run, the
      crop run and the reader's text), seeded or not, until the crop run's
      metadata is repaired. The same when that question is itself refused;
    - any other crop run, which can never have an excluded row: nothing is
      excluded, and ``not_judged_reason`` carries the reader's text, kept
      apart from ``not_resolved_reason``. Crop runs written before pixel
      formats were named can be in that state, and their labels are used
      as before.

    A run that is a ``SEED_METHOD_NAMED_BY_ROW`` seed or was made from one is
    refused on either kind of crop run, with its own message. No other
    error of the reader is caught.

    When the crop run is judged, its answer is held to the seed's (review of
    PR #714, S2). A seed run that stores its reasons wrote
    ``crop_pixels_not_named`` on exactly the rows its crop run left unnamed;
    for that seed run and for a refined run made from it (an editable run,
    or an assembled run through its component sources), the rows the crop
    run excludes now must be those rows. Otherwise the run is refused
    (``SeedValidityError`` naming the run, both sets of rows and that the
    crop run's evidence changed since seeding): a crop run that loses a
    piece of its evidence names no row and excludes nothing, and a mask
    drawn on a fallback row would be exported again. When the seed run or
    its reasons are no longer in the store, a run that is a
    ``SEED_METHOD_NAMED_BY_ROW`` seed or was made from one is refused as
    well (the seed held the only record of the rows unnamed at seeding);
    any other run is not checked, and neither is a run that was never
    seeded.

    ``reads`` (a view of the run, as for :func:`training_row_validity`) is
    told what is read of the mask run: ``source_crop_run``, and
    ``source_crop_row_ids`` when rows are excluded and have to be matched.
    ``store_reads`` (a view of the same log at the store root) is told what is
    read of the crop run. Both default to ``None`` and change no result.

    ``crop_group`` with ``crop_run`` (its name under ``crop_runs``) gives the
    crop run to read in place of the one ``source_crop_run`` names: for a
    reader that has already resolved the crop run whose pixels it takes (the
    merged export, which may be told another crop run than the mask run's
    own). ``source_crop_run`` is then not read and nothing is reopened.
    """

    if stage_group not in ("subject_mask_runs", "refined_subject_masks_runs"):
        return _nothing_excluded(rows, reason=f"{stage_group} is not a mask run stage")
    reason: Optional[str] = None
    if crop_group is None or crop_run is None:
        crop_group, crop_run, reason = _crop_run_group_of(
            group, stage_group=str(stage_group), reads=reads, store_reads=store_reads)
    if crop_group is not None:
        from fisheye.shared.zarr.crop_consumer import (
            CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
            CropRunDeclaredStateRefusal,
            crop_run_can_be_named_by_row,
            crop_run_rows_excluded_for_unnamed_pixels,
        )

        # The one read of the crop run. The helper notes what it reads itself, as it
        # reads it, in ``store_reads`` seen from the crop run.
        crop_reads = store_reads.view(prefix=f"crop_runs/{crop_run}") if store_reads is not None else None
        try:
            found = crop_run_rows_excluded_for_unnamed_pixels(
                crop_group, run_id=str(crop_run), reads=crop_reads)
        except CropRunDeclaredStateRefusal as refusal:
            # The reader refuses what the crop run declares about itself, so which of
            # its rows are named cannot be judged. Only this type is caught: a wrong
            # argument, an internal inconsistency or a read error is raised as it is.
            if _made_from_a_seed_named_by_row(group, mask_labels, reads):
                raise SeedValidityError(
                    f"{label} comes from a {SEED_METHOD_NAMED_BY_ROW} mask seed but the pixel naming of "
                    f"its crop run crop_runs/{crop_run} cannot be judged ({refusal}), so its rows without "
                    "named crop pixels cannot be told from the others"
                ) from refusal
            # Maintainer decision 2026-12-31 ("I agree with mask export waiting"). Only a
            # crop run that can be named by row (an acquisition-hybrid run) can hold rows
            # cut from the full frame. While the reader refuses such a run those rows
            # cannot be told from the others, so every mask run on it is refused, seeded
            # or not. A crop run of any other kind can never have an excluded row: its
            # naming is "not judged" and its masks are used as before. When the question
            # itself is refused the run is treated as one that can: never "not judged"
            # on uncertainty.
            try:
                can_hold_fallback_rows = crop_run_can_be_named_by_row(crop_group, reads=crop_reads)
            except CropRunDeclaredStateRefusal:
                can_hold_fallback_rows = True
            if can_hold_fallback_rows:
                raise SeedValidityError(
                    f"{label}: the pixel naming of its crop run crop_runs/{crop_run} cannot be judged "
                    f"({refusal}). A crop run of this kind can hold rows cut from the full frame, and while "
                    "the reader refuses the run they cannot be told from the others; the crop run's metadata "
                    "must be repaired before its masks are exported"
                ) from refusal
            return _nothing_excluded(
                rows, crop_run=crop_run, crop_rule=CROP_ROWS_EXCLUDED_FOR_UNNAMED_PIXELS_RULE,
                not_judged_reason=str(refusal),
            )
        # What the crop run says now is held to what the run's seed said when it was written.
        same_as_seed = dict(group=group, stage_group=str(stage_group), mask_labels=mask_labels,
                            rows=int(rows), label=label, reads=reads, store_reads=store_reads)
        if not int(found["excluded_row_count"]):
            return _refuse_rows_the_seed_left_unnamed_and_the_crop_run_does_not(
                _nothing_excluded(rows, crop_run=crop_run, crop_rule=str(found["rule"])), **same_as_seed)
        excluded = _mask_rows_excluded(
            group, np.asarray(found["excluded_rows"], dtype=bool), rows=int(rows), reads=reads)
        if excluded is not None:
            # Counted over the mask run's rows; the reasons are the crop run's own.
            return _refuse_rows_the_seed_left_unnamed_and_the_crop_run_does_not(UnnamedCropRowExclusion(
                excluded_rows=excluded, excluded_row_count=int(np.count_nonzero(excluded)),
                excluded_row_reasons=dict(found["excluded_row_reasons"]),
                crop_run=crop_run, crop_rule=str(found["rule"]), resolved=True,
                crop_excluded_rows=np.array(found["excluded_rows"], dtype=bool, copy=True),
            ), **same_as_seed)
        reason = (
            f"crop_runs/{crop_run} excludes {int(found['excluded_row_count'])} of its "
            f"{int(found['row_count'])} rows and they cannot be matched to the run's {int(rows)} rows"
        )
    if _made_from_a_seed_named_by_row(group, mask_labels, reads):
        raise SeedValidityError(
            f"{label} comes from a {SEED_METHOD_NAMED_BY_ROW} mask seed but its crop run cannot be "
            f"resolved ({reason}), so its rows without named crop pixels cannot be told from the others"
        )
    return _nothing_excluded(rows, crop_run=crop_run, reason=reason)


def exclude_rows_without_named_crop_pixels(
    written: Optional[np.ndarray],
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
    crop_group: Any = None,
    crop_run: Optional[str] = None,
) -> TrainingRowValidity:
    """Apply the exclusion to a written validity (``training_row_validity(..., exclude_unnamed_crop_rows=False)``).

    For a caller that needs the written validity, the exclusion and the
    result (the merged export). ``reads``, ``store_reads``, ``crop_group``
    and ``crop_run`` are as in :func:`rows_excluded_for_unnamed_crop_pixels`.
    """

    if stage_group not in ("subject_mask_runs", "refined_subject_masks_runs"):
        return TrainingRowValidity(written, written, _nothing_excluded(rows, reason=f"{stage_group} is not a mask run stage"))
    exclusion = rows_excluded_for_unnamed_crop_pixels(
        group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label,
        reads=reads, store_reads=store_reads, crop_group=crop_group, crop_run=crop_run,
    )
    if not exclusion.excluded_row_count:
        # Nothing excluded: the very object the written rule gave, ``None`` included.
        return TrainingRowValidity(written, written, exclusion)
    if written is None:
        valid = np.ones((int(rows), len(mask_labels)), dtype=bool)
    else:
        valid = np.array(written, dtype=bool, copy=True)
    valid[exclusion.excluded_rows] = False
    return TrainingRowValidity(valid, written, exclusion)


def training_row_validity_detail(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
) -> TrainingRowValidity:
    """:func:`training_row_validity` with the written validity and the exclusion it was made of."""

    written = _written_row_validity(
        group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label, reads=reads)
    return exclude_rows_without_named_crop_pixels(
        written, group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label,
        reads=reads, store_reads=store_reads,
    )


def training_row_validity(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str,
    reads: Optional["SourceReadView"] = None,
    store_reads: Optional["SourceReadView"] = None,
    exclude_unnamed_crop_rows: bool = True,
) -> Optional[np.ndarray]:
    """Per row and component, whether the export may supervise it; ``None`` when unrestricted.

    What was written (``seed_valid`` for a seed run, ``seed_valid |
    edit_applied | marked_absent`` for an editable run, every row for a run
    without seed validity) AND "the row's crop pixels are not excluded"
    (:func:`rows_excluded_for_unnamed_crop_pixels`). When the crop run
    excludes no row the result is exactly the written one, ``None`` included.
    When it excludes rows, a run that restricted nothing returns all true
    with the excluded rows false, and a restricted run its matrix with the
    excluded rows false on every component.

    ``reads``, when given, is told what was read to decide it (see the
    module); ``store_reads`` what the exclusion reads of the crop run.
    ``exclude_unnamed_crop_rows=False`` returns the written validity alone,
    for a caller that applies the exclusion itself
    (:func:`exclude_rows_without_named_crop_pixels`) and must not skip it.
    """

    if not exclude_unnamed_crop_rows:
        return _written_row_validity(
            group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label, reads=reads)
    return training_row_validity_detail(
        group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label,
        reads=reads, store_reads=store_reads,
    ).valid


def refined_run_rows_excluded_for_unnamed_crop_pixels(
    store_or_root: Any, refined_run: str | None = None,
) -> UnnamedCropRowExclusion:
    """:func:`rows_excluded_for_unnamed_crop_pixels` for a refined run, addressed as in :func:`refined_run_row_validity`."""

    group, label, labels, rows = _refined_run_group(store_or_root, refined_run)
    return rows_excluded_for_unnamed_crop_pixels(
        group, stage_group="refined_subject_masks_runs", mask_labels=labels, rows=rows, label=label,
    )


@dataclass(frozen=True)
class MaskRowsNoTaskOffers:
    """The rows of a mask run that no labeling task offers, and what named each of them.

    ``rows`` is the union, sorted. ``named_by_seed`` are the rows a seed of
    the run wrote as having no named crop pixels; ``excluded_by_crop_run``
    the rows the run's crop run excludes for unnamed pixels now. ``run`` is
    the run that was asked (``stage/name``), ``None`` when neither run named
    is in the store.
    """

    rows: tuple[int, ...]
    named_by_seed: tuple[int, ...]
    excluded_by_crop_run: tuple[int, ...]
    run: Optional[str] = None


def mask_rows_no_task_offers(
    root: Any, *, refined_run: Optional[str] = None, subject_run: Optional[str] = None,
) -> MaskRowsNoTaskOffers:
    """The rows of a mask run that are in no labeling task: their crop pixels have no named format.

    One answer for the two readers that must agree: the mask task planner
    (which leaves these rows out of every task) and the labeling review
    coverage (which does not wait for them). A mask drawn on such a row is
    not valid for training (:func:`refined_run_row_validity`) and is left out
    of the merged export, so offering the row to a labeler is wasted work and
    waiting for it would keep a run from ever being approved.

    ``root`` is the store's open root group. The run asked is
    ``refined_subject_masks_runs/<refined_run>`` when it is named and in the
    store, else ``subject_mask_runs/<subject_run>`` when that is; with neither
    there, no row. The rows are the union of

    - the rows :func:`rows_excluded_for_unnamed_crop_pixels` excludes for the
      run (from its crop run; the exclusion row validity and the export
      apply), and
    - the rows a seed of the run wrote as ``crop_pixels_not_named`` (the run
      itself when it is a seed storing its reasons, else the seeds a refined
      run was made from).

    For a run made from a seed the exclusion already holds the two to each
    other (or refuses the run), so they are the same rows; for a run that was
    never seeded only the crop run can name a row. The union is taken so that
    no reading can offer a row either source names.

    Reads only, nothing cached: the crop run's evidence can change between
    two calls. Whatever the exclusion refuses is raised as it is
    (``SeedValidityError``): a run whose excluded rows cannot be told from
    the others is one whose masks cannot be exported, and no task should be
    planned for it until that is repaired.
    """

    for stage, name in (("refined_subject_masks_runs", refined_run), ("subject_mask_runs", subject_run)):
        if not name:
            continue
        try:
            group = root[stage][str(name)]
        except KeyError:
            continue
        label = f"{stage}/{name}"
        if "masks_roi" in group:
            rows = int(group["masks_roi"].shape[0])
        elif "source_crop_row_ids" in group:
            rows = int(group["source_crop_row_ids"].shape[0])
        else:
            raise SeedValidityError(f"{label} has neither masks_roi nor source_crop_row_ids to count rows")
        labels = [str(item) for item in group.attrs.get("mask_labels") or []]
        exclusion = rows_excluded_for_unnamed_crop_pixels(
            group, stage_group=stage, mask_labels=labels, rows=rows, label=label)
        _seeds, by_seed, _unread = _seed_rows_without_named_crop_pixels(
            group, stage_group=stage, rows=rows, label=label)
        seed_rows = tuple(int(row) for row in np.flatnonzero(by_seed))
        crop_rows = tuple(int(row) for row in np.flatnonzero(exclusion.excluded_rows))
        return MaskRowsNoTaskOffers(
            rows=tuple(sorted(set(seed_rows) | set(crop_rows))),
            named_by_seed=seed_rows, excluded_by_crop_run=crop_rows, run=label,
        )
    return MaskRowsNoTaskOffers(rows=(), named_by_seed=(), excluded_by_crop_run=())


def refined_run_row_validity(
    store_or_root: Any,
    refined_run: str | None = None,
    component_names: Sequence[str] | None = None,
) -> Optional[np.ndarray]:
    """Per row and component, whether ``refined_subject_masks_runs/<refined_run>`` may be supervised.

    For a generator that has only a store path (or an open root group), a
    refined run name and the component names it wants. The rule is
    :func:`training_row_validity`'s (``seed_valid | edit_applied |
    marked_absent`` for a run that carries seed validity, whether made by ``prepare_refined_subject_run``
    or by assembly; ``None`` for a run with no seed validity and no seed in its
    provenance; refused, ``SeedValidityError``, for a seed-derived run without
    validity or with validity that does not match its record), less the rows
    its crop run excludes for unnamed pixels (false on every component; a run
    that would return ``None`` then returns all true but those rows). Returns
    ``(N, len(component_names))`` in ``component_names`` order, every run label
    when ``component_names`` is ``None``. A store path is opened read-only with
    unconsolidated metadata (a training store is a mutable archive). With
    ``refined_run=None``, ``store_or_root`` is the refined run's own group.
    """

    group, label, labels, rows = _refined_run_group(store_or_root, refined_run)
    valid = training_row_validity(
        group, stage_group="refined_subject_masks_runs", mask_labels=labels, rows=rows, label=label,
    )
    if valid is None or component_names is None:
        return valid
    return np.asarray(valid, dtype=bool)[:, _component_columns(labels, component_names, label=label)]


def refined_run_row_validity_terms(
    store_or_root: Any,
    refined_run: str | None = None,
    component_names: Sequence[str] | None = None,
) -> Optional[RowValidityTerms]:
    """What was written on the rows of a refined run: the terms, same arguments.

    ``None`` for a run with no seed validity and no seed in its provenance.
    Otherwise ``.seed_valid``, ``.edit_applied``, ``.marked_absent`` and
    ``.valid`` (their OR), each ``(N, len(component_names))`` bool. A run
    without the ``marked_absent`` array gives all false for that term. The
    refusals are those of the written rule (a seed-derived run without
    validity, validity that does not match its record).

    Terms are not validity. ``.valid`` here means "something was written on
    this row" and does not read the crop run: a row without named crop pixels
    that a person drew on is ``.valid`` true here (the labeling approval
    refusal relies on that) and false in :func:`refined_run_row_validity`,
    which says what may be supervised. The excluded rows are
    :func:`refined_run_rows_excluded_for_unnamed_crop_pixels`.
    """

    group, label, labels, rows = _refined_run_group(store_or_root, refined_run)
    if _written_row_validity(
        group, stage_group="refined_subject_masks_runs", mask_labels=labels, rows=rows, label=label,
    ) is None:
        return None
    terms = _editable_run_validity_terms(group, mask_labels=labels, rows=rows, label=label)
    if component_names is None:
        return terms
    columns = _component_columns(labels, component_names, label=label)
    return RowValidityTerms(*(
        np.asarray(term, dtype=bool)[:, columns]
        for term in (terms.seed_valid, terms.edit_applied, terms.marked_absent, terms.valid)
    ))


def _component_columns(labels: Sequence[str], component_names: Sequence[str], *, label: str) -> list[int]:
    missing = [name for name in component_names if str(name) not in labels]
    if missing:
        raise SeedValidityError(f"{label} has no components {missing}")
    return [list(labels).index(str(name)) for name in component_names]


def _refined_run_group(store_or_root: Any, refined_run: str | None) -> tuple[Any, str, list[str], int]:
    """The refined run's group, its label, its mask labels and its row count.

    ``store_or_root`` is a store path, an open root group, or (with
    ``refined_run=None``) the refined run's own group.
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
    return group, label, labels, rows


# ---------------------------------------------------------------------------
# the explicit absent mark


def _marked_absent_matrix(
    group: Any, *, mask_labels: Sequence[str], rows: int | None, label: str,
    reads: Optional["SourceReadView"] = None,
) -> np.ndarray | None:
    """The run's ``marked_absent`` ``(N, C)``, or ``None`` when the run has no such array.

    A mark on a component that cannot be marked is refused: nothing in
    Palette writes one, and it would supervise an empty body.

    ``reads``, when given, is told the array as read, or that it is absent,
    and the run's ``marked_absent_contract`` as it stands. No reader decides
    anything on that attribute (which components can be marked is this
    module's ``MARKED_ABSENT_COMPONENTS``); it is noted because it is the
    run's own statement of how the array is to be read.
    """

    _note_attrs(reads, "", group.attrs, (MARKED_ABSENT_CONTRACT_ATTR,))
    if MARKED_ABSENT_ARRAY not in group:
        if reads is not None:
            reads.note_absent(MARKED_ABSENT_ARRAY)
        return None
    try:
        marked = _bool_matrix(
            group, MARKED_ABSENT_ARRAY, rows=rows, columns=len(mask_labels), label=label, reads=reads
        )
    except SeedValidityError as exc:
        raise MarkedAbsentError(str(exc)) from exc
    forbidden = [
        str(name) for index, name in enumerate(mask_labels)
        if str(name) not in MARKED_ABSENT_COMPONENTS and bool(marked[:, index].any())
    ]
    if forbidden:
        raise MarkedAbsentError(
            f"{label}/{MARKED_ABSENT_ARRAY} marks {forbidden} absent; only "
            f"{list(MARKED_ABSENT_COMPONENTS)} can be marked"
        )
    return marked


def marked_absent_contract(mask_labels: Sequence[str]) -> dict[str, Any]:
    """The ``marked_absent_contract`` attr of a run that holds the array."""

    return {
        "schema": MARKED_ABSENT_SCHEMA,
        "array": MARKED_ABSENT_ARRAY,
        "components": [str(name) for name in mask_labels],
        "markable_components": [name for name in MARKED_ABSENT_COMPONENTS if name in set(map(str, mask_labels))],
        "rule": MARKED_ABSENT_RULE,
        "meaning": "true_means_a_person_stated_the_part_is_absent_and_the_mask_is_empty",
    }


def check_marked_absent_flags(
    *, component_name: str, masks: Any, flags: Optional[Sequence[bool]], label: str = "refined subject-mask run"
) -> Optional[list[bool]]:
    """Refuse flags that cannot be written; return them as bools. Reads and writes no store.

    ``masks`` holds the component's mask of each row being written, in the
    order of ``flags``. Refused: a flag count other than the row count, a true
    flag for a component outside ``MARKED_ABSENT_COMPONENTS``, and a true flag
    on a row whose mask is not all zero. ``None`` stays ``None``.
    """

    if flags is None:
        return None
    if isinstance(flags, (str, bytes)) or np.ndim(flags) != 1:
        raise MarkedAbsentError(f"{label}: marked_absent must be a sequence of one bool per row")
    if not all(isinstance(flag, (bool, np.bool_)) for flag in flags):
        # JSON reaches this through the editor: "false", 2 or None must not become a mark or a no-mark.
        raise MarkedAbsentError(f"{label}: marked_absent takes real booleans only, one per row")
    values = [bool(flag) for flag in flags]
    count = int(len(masks))
    if len(values) != count:
        raise MarkedAbsentError(
            f"{label}: marked_absent has {len(values)} flags for {count} rows of {component_name!r}"
        )
    if not any(values):
        return values
    if str(component_name) not in MARKED_ABSENT_COMPONENTS:
        raise MarkedAbsentError(
            f"{label}: {component_name!r} cannot be marked absent; only {list(MARKED_ABSENT_COMPONENTS)} can"
        )
    drawn = [offset for offset, flag in enumerate(values) if flag and bool(np.any(np.asarray(masks[offset])))]
    if drawn:
        raise MarkedAbsentError(
            f"{label}: {component_name!r} is marked absent on rows whose mask is not empty "
            f"(positions in the batch: {drawn[:10]})"
        )
    return values


def check_marked_absent_target(group: Any, *, component_name: str, flags: Optional[Sequence[bool]]) -> None:
    """Refuse, before a writer writes its first pixel, a run the mark cannot be written to.

    A stored ``marked_absent`` that is not ``(N, C)`` bool, a component the run
    does not hold and, when a flag is true and the array has to be created, a
    missing or misshapen ``edit_applied``. Reads only.
    """

    label = str(getattr(group, "path", "") or "refined subject-mask run")
    labels = [str(name) for name in group.attrs.get("mask_labels") or []]
    if MARKED_ABSENT_ARRAY in group:
        array = group[MARKED_ABSENT_ARRAY]
        if (
            np.dtype(array.dtype) != np.dtype(bool) or len(array.shape) != 2
            or int(array.shape[1]) != len(labels)
        ):
            raise MarkedAbsentError(f"{label}/{MARKED_ABSENT_ARRAY} is not (N, {len(labels)}) bool")
        if str(component_name) not in labels:
            raise MarkedAbsentError(f"{label} has no component {component_name!r}")
        return
    if flags is None or not any(bool(flag) for flag in flags):
        return
    if str(component_name) not in labels:
        raise MarkedAbsentError(f"{label} has no component {component_name!r}")
    if "edit_applied" not in group:
        raise MarkedAbsentError(f"{label} has no edit_applied to shape {MARKED_ABSENT_ARRAY} after")
    edits = group["edit_applied"]
    if len(edits.shape) != 2 or int(edits.shape[1]) != len(labels):
        raise MarkedAbsentError(f"{label}/edit_applied is not (N, {len(labels)})")


def write_marked_absent(
    group: Any,
    *,
    component_name: str,
    rows: Sequence[int],
    masks: Any = None,
    flags: Optional[Sequence[bool]] = None,
) -> bool:
    """Set ``marked_absent[row, component]`` for the rows a writer is writing; return whether it wrote.

    ``group`` is the refined run's own group, ``masks`` the component's mask of
    each row in ``rows`` order (what the writer writes to ``masks_roi``).
    ``flags`` gives one bool per row. With ``flags=None`` every row's cell is
    set false when the array exists, and the array is never created: a writer
    that says nothing clears the mark on the rows it rewrites (``masks`` is
    not needed then). The array is
    created, filled false and chunked like the run's ``edit_applied``, only
    when a flag is true. Everything is checked
    (:func:`check_marked_absent_flags`) before anything is written.
    """

    label = str(getattr(group, "path", "") or "refined subject-mask run")
    row_list = [int(row) for row in rows]
    if flags is None:
        if MARKED_ABSENT_ARRAY not in group:
            return False  # a run without the array is written exactly as before the mark existed
        values = [False] * len(row_list)
    else:
        if masks is None:
            raise MarkedAbsentError(f"{label}: marked_absent flags need the masks being written")
        values = check_marked_absent_flags(component_name=component_name, masks=masks, flags=flags, label=label)
        if len(values) != len(row_list):
            raise MarkedAbsentError(f"{label}: marked_absent has {len(values)} flags for {len(row_list)} rows")
    labels = [str(name) for name in group.attrs.get("mask_labels") or []]
    if str(component_name) not in labels:
        raise MarkedAbsentError(f"{label} has no component {component_name!r}")
    column = labels.index(str(component_name))
    if MARKED_ABSENT_ARRAY not in group:
        if not any(values):
            return False
        if "edit_applied" not in group:
            raise MarkedAbsentError(f"{label} has no edit_applied to shape {MARKED_ABSENT_ARRAY} after")
        edits = group["edit_applied"]
        if len(edits.shape) != 2 or int(edits.shape[1]) != len(labels):
            raise MarkedAbsentError(f"{label}/edit_applied is not (N, {len(labels)})")
        layout: dict[str, Any] = {"chunks": tuple(int(v) for v in edits.chunks)}
        if getattr(edits, "shards", None) is not None:
            layout["shards"] = tuple(int(v) for v in edits.shards)
        array = group.create_array(
            MARKED_ABSENT_ARRAY, shape=tuple(int(v) for v in edits.shape), dtype=bool,
            fill_value=False, overwrite=False, **layout,
        )
        group.attrs[MARKED_ABSENT_CONTRACT_ATTR] = marked_absent_contract(labels)
    else:
        array = group[MARKED_ABSENT_ARRAY]
        if (
            np.dtype(array.dtype) != np.dtype(bool) or len(array.shape) != 2
            or int(array.shape[1]) != len(labels)
        ):
            raise MarkedAbsentError(f"{label}/{MARKED_ABSENT_ARRAY} is not (N, {len(labels)}) bool")
    total = int(array.shape[0])
    if any(row < 0 or row >= total for row in row_list):
        raise MarkedAbsentError(f"{label}: rows outside [0, {total})")
    current = np.asarray(array[:, column], dtype=bool)
    wrote = False
    for row, value in zip(row_list, values):
        if bool(current[row]) != value:
            array[row, column] = value
            wrote = True
    return wrote


def marked_absent_cells(
    store_or_root: Any,
    refined_run: str | None = None,
    component_name: str | None = None,
    rows: Sequence[int] | None = None,
) -> list[bool]:
    """Whether ``component_name`` is marked absent on each of ``rows``: one bool per row.

    All false for a run without the array. ``store_or_root`` and
    ``refined_run`` are as in :func:`refined_run_row_validity` (the refined
    run's own group with ``refined_run=None``, or a store path or root group
    with the run's name). ``rows=None`` gives every row.
    """

    group, label, labels, total = _refined_run_group(store_or_root, refined_run)
    if component_name is None or str(component_name) not in labels:
        raise MarkedAbsentError(f"{label} has no component {component_name!r}")
    row_list = list(range(total)) if rows is None else [int(row) for row in rows]
    if any(row < 0 or row >= total for row in row_list):
        raise MarkedAbsentError(f"{label}: rows outside [0, {total})")
    marked = _marked_absent_matrix(group, mask_labels=labels, rows=total, label=label)
    if marked is None:
        return [False] * len(row_list)
    column = marked[:, labels.index(str(component_name))]
    return [bool(column[row]) for row in row_list]


def carried_marked_absent_flags(group: Any, component_name: str, rows: Sequence[int]) -> Optional[list[bool]]:
    """The flags a writer passes to keep the marks of rows whose pixels it rewrites unchanged.

    ``None`` when none of the rows is marked, so a run without marks is
    written exactly as before.
    """

    if MARKED_ABSENT_ARRAY not in group:
        return None
    flags = marked_absent_cells(group, None, component_name, rows)
    return flags if any(flags) else None


def marked_absent_matrix(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int | None, label: str,
    reads: Optional["SourceReadView"] = None,
) -> np.ndarray | None:
    """A run's marks ``(N, C)``, or ``None`` when it holds no true mark (only editable runs can).

    ``reads``, when given, is told what was read (see :func:`_marked_absent_matrix`).
    """

    if stage_group != "refined_subject_masks_runs":
        return None
    marked = _marked_absent_matrix(group, mask_labels=mask_labels, rows=rows, label=label, reads=reads)
    return marked if marked is not None and bool(marked.any()) else None


def refuse_marked_nonempty_masks(
    group: Any,
    *,
    stage_group: str,
    mask_labels: Sequence[str],
    rows: int,
    label: str,
    read_masks: Callable[[list[int], int], Any],
    reads: Optional["SourceReadView"] = None,
) -> np.ndarray | None:
    """Refuse a run with a marked cell whose mask has pixels; return its marks, ``None`` without any.

    For a reader about to train from the run (the export). ``read_masks(rows,
    channel)`` returns the masks of those rows of that channel. Such a cell
    says two things at once, so the reader must not train it either way. It
    applies whether or not the run carries seed validity.

    ``reads``, when given, is told the marks as read, or that the run has
    none (see :func:`_marked_absent_matrix`). The masks ``read_masks`` reads
    are the caller's to note.
    """

    marked = marked_absent_matrix(
        group, stage_group=stage_group, mask_labels=mask_labels, rows=rows, label=label, reads=reads
    )
    if marked is None:
        return None
    for channel, name in enumerate(mask_labels):
        marked_rows = [int(row) for row in np.flatnonzero(marked[:, channel])]
        if not marked_rows:
            continue
        masks = np.asarray(read_masks(marked_rows, channel))
        masks = masks.reshape(len(marked_rows), -1)
        drawn = [row for row, mask in zip(marked_rows, masks) if bool(mask.any())]
        if drawn:
            raise MarkedAbsentError(
                f"{label}: {name!r} is marked absent on rows whose mask is not empty ({drawn[:10]}); "
                "such a row is neither a drawn part nor an absent one"
            )
    return marked


def validity_export_rule(
    marked: np.ndarray | None,
    exclusion: UnnamedCropRowExclusion | None = None,
    *,
    seed_validity: bool = True,
) -> str:
    """The rule a reader records for a seeded run: unchanged unless the run holds a mark.

    With an ``exclusion`` that excludes at least one row the rule is
    ``<rule>+crop_rows_with_unnamed_pixels_excluded``, or that suffix alone
    for a run that carries no seed validity (``seed_validity=False``). With no
    excluded row the string is exactly the one without the argument.
    """

    rule = EXPORT_RULE if marked is None else MARKED_ABSENT_RULE
    if exclusion is None or not exclusion.excluded_row_count:
        return rule
    return f"{rule}+{UNNAMED_CROP_ROWS_EXCLUDED_RULE}" if seed_validity else UNNAMED_CROP_ROWS_EXCLUDED_RULE


def assembled_run_marked_absent(
    component_sources: Sequence[Mapping[str, Any]], *, rows: int, masks: Sequence[Any] | None = None
) -> np.ndarray | None:
    """The marks ``(N, C)`` an assembled run carries, ``None`` when no copied component is marked.

    ``component_sources`` is as in :func:`assembled_run_seed_validity`. A
    component copied from an editable run carries that run's marks for it;
    one copied from ``subject_mask_runs`` has none. ``masks``, when given,
    holds the assembled masks per component in the same order, and a marked
    row whose assembled mask has pixels is refused.
    """

    cache: dict[tuple[str, str], np.ndarray | None] = {}
    columns: list[np.ndarray] = []
    for position, item in enumerate(component_sources):
        component = str(item["component"])
        stage, run = str(item["source_stage"]), str(item["source_run"])
        labels = [str(name) for name in item["mask_labels"]]
        key = (stage, run)
        if key not in cache:
            cache[key] = marked_absent_matrix(
                item["group"], stage_group=stage, mask_labels=labels, rows=int(rows), label=f"{stage}/{run}",
            )
        marked = cache[key]
        if marked is None or component not in labels:
            columns.append(np.zeros((int(rows),), dtype=bool))
            continue
        column = np.asarray(marked[:, labels.index(component)], dtype=bool)
        if masks is not None and column.any():
            check_marked_absent_flags(
                component_name=component, masks=np.asarray(masks[position])[column],
                flags=[True] * int(column.sum()), label=f"assembled from {stage}/{run}",
            )
        columns.append(column)
    carried = np.stack(columns, axis=1) if columns else np.zeros((int(rows), 0), dtype=bool)
    return carried if bool(carried.any()) else None


def write_assembled_marked_absent(group: Any, marked: np.ndarray | None) -> dict[str, int]:
    """Write the carried marks into a new assembled run; return the marked row count per component."""

    counts: dict[str, int] = {}
    if marked is None:
        return counts
    labels = [str(name) for name in group.attrs.get("mask_labels") or []]
    for column, name in enumerate(labels):
        rows = [int(row) for row in np.flatnonzero(marked[:, column])]
        if not rows:
            continue
        masks = np.asarray(group["masks_roi"].get_orthogonal_selection(
            (np.asarray(rows, dtype=np.int64), np.asarray([column], dtype=np.int64))))[:, 0]
        write_marked_absent(group, component_name=name, rows=rows, masks=masks, flags=[True] * len(rows))
        counts[name] = len(rows)
    return counts


__all__ = [
    "ASSEMBLED_SOURCE_STAGE",
    "MARKED_ABSENT_ARRAY",
    "MARKED_ABSENT_COMPONENTS",
    "MARKED_ABSENT_CONTRACT_ATTR",
    "MARKED_ABSENT_RULE",
    "MARKED_ABSENT_SCHEMA",
    "MarkedAbsentError",
    "RowValidityTerms",
    "SEED_METHOD_NAMED_BY_ROW",
    "TrainingRowValidity",
    "UNNAMED_CROP_ROWS_EXCLUDED_RULE",
    "UnnamedCropRowExclusion",
    "MaskRowsNoTaskOffers",
    "mask_rows_no_task_offers",
    "exclude_rows_without_named_crop_pixels",
    "refined_run_rows_excluded_for_unnamed_crop_pixels",
    "rows_excluded_for_unnamed_crop_pixels",
    "training_row_validity_detail",
    "assembled_run_marked_absent",
    "carried_marked_absent_flags",
    "check_editable_run_trained_on_override",
    "editable_run_trained_on_override_attrs",
    "check_marked_absent_target",
    "check_marked_absent_flags",
    "marked_absent_cells",
    "marked_absent_contract",
    "marked_absent_matrix",
    "refined_run_row_validity",
    "refined_run_row_validity_terms",
    "refuse_marked_nonempty_masks",
    "validity_export_rule",
    "write_assembled_marked_absent",
    "write_marked_absent",
    "assembled_run_seed_validity",
    "EDITABLE_SEED_VALIDITY_ATTR",
    "EDITABLE_SEED_VALIDITY_SCHEMA",
    "EXPORT_RULE",
    "SEED_TRAINED_ON_OVERRIDE_ATTR",
    "SEED_TRAINED_ON_OVERRIDE_SOURCE_ATTR",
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
