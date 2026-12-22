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
  exported exactly as before, unless its provenance says it came from a seed,
  which is refused: its empty rows cannot be told from reviewed absents.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional, Sequence

import numpy as np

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


def _bool_matrix(group: Any, name: str, *, rows: int | None, columns: int, label: str) -> np.ndarray:
    if name not in group:
        raise SeedValidityError(f"{label}/{name} is missing")
    array = group[name]
    if np.dtype(array.dtype) != np.dtype(bool) or len(array.shape) != 2 or int(array.shape[1]) != columns:
        raise SeedValidityError(
            f"{label}/{name} must be (N, {columns}) bool; got {tuple(array.shape)} {np.dtype(array.dtype)}"
        )
    if rows is not None and int(array.shape[0]) != int(rows):
        raise SeedValidityError(f"{label}/{name} has {array.shape[0]} rows, not {rows}")
    return np.asarray(array[:], dtype=bool)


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


def seed_run_validity(group: Any, mask_labels: Sequence[str], *, label: str) -> np.ndarray | None:
    """A seed run's ``seed_valid`` ``(N, C)``, or ``None`` for a run that is not a seed."""

    if not is_seed_run(group):
        return None
    if not isinstance(group.attrs.get(SEED_VALIDITY_CONTRACT_ATTR), Mapping):
        raise SeedValidityError(f"{label} is a seed run without {SEED_VALIDITY_CONTRACT_ATTR}")
    return _bool_matrix(group, SEED_VALID_ARRAY, rows=None, columns=len(mask_labels), label=label)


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


def _seed_derived_components(group: Any, mask_labels: Sequence[str]) -> list[str]:
    if str(group.attrs.get("source_subject_mask_method") or "").startswith(SEED_METHOD_PREFIX):
        return [str(name) for name in mask_labels]
    components = group.get("components")
    derived: list[str] = []
    for name in mask_labels:
        try:
            provenance = components[str(name)]["provenance"] if components is not None else None
        except KeyError:
            provenance = None
        if provenance is not None and str(provenance.attrs.get("source_method") or "").startswith(
            SEED_METHOD_PREFIX
        ):
            derived.append(str(name))
    return derived


def training_row_validity(
    group: Any, *, stage_group: str, mask_labels: Sequence[str], rows: int, label: str
) -> Optional[np.ndarray]:
    """Per row and component, whether the export may supervise it; ``None`` when unrestricted."""

    if stage_group == "subject_mask_runs":
        valid = seed_run_validity(group, mask_labels, label=label)
        if valid is not None and int(valid.shape[0]) != int(rows):
            raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} has {valid.shape[0]} rows, not {rows}")
        return valid
    if stage_group != "refined_subject_masks_runs":
        return None
    attr = group.attrs.get(EDITABLE_SEED_VALIDITY_ATTR)
    if attr is None and SEED_VALID_ARRAY not in group:
        derived = _seed_derived_components(group, mask_labels)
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
    valid = _bool_matrix(group, SEED_VALID_ARRAY, rows=rows, columns=len(mask_labels), label=label)
    if attr.get("seed_valid_sha256") != _array_sha256(valid):
        raise SeedValidityError(f"{label}/{SEED_VALID_ARRAY} changed after the editable run was made")
    edited = _bool_matrix(group, "edit_applied", rows=rows, columns=len(mask_labels), label=label)
    return valid | edited


__all__ = [
    "EDITABLE_SEED_VALIDITY_ATTR",
    "EDITABLE_SEED_VALIDITY_SCHEMA",
    "EXPORT_RULE",
    "SEED_VALID_ARRAY",
    "SeedValidityError",
    "check_editable_run_seed_validity",
    "editable_run_seed_validity",
    "is_seed_run",
    "seed_run_validity",
    "training_row_validity",
]
