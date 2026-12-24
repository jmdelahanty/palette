"""The crop run a mask seed is made from: its pixel contract and the compression of its crops.

Design: docs/design/2026-12-24-seed-crop-compression/README.md.

Lossless and constant-QP acquisition crops share one pixel contract name
(``orange_mono_pynvvc_luma_uint8_v1``), so the name alone does not say how the
crops a model is run on were compressed. The sealing command
(``fisheye.utils.seal_subject_mask_seed_tasks``), the seed writer
(``seed_subject_masks_promptable``) and the seed validator all read a crop run
through :func:`seed_crop_source`, which takes the contract and the compression
together from ``crop_consumer.crop_run_row_pixel_sources`` (the per-row
companion of ``crop_run_pixel_source``; pixel formats are named by row,
maintainer decision 2026-12-24):

- the reader names an authoritative contract for every row (its compression is
  a recorded, admitted rule): accepted, source ``authoritative``;
- the reader names that contract for some rows only (an acquisition-hybrid
  training crop run with full-frame fallback rows): accepted under the
  contract of the named rows, source ``authoritative``. The rows it does not
  name are seeded empty and not valid by the seed writer;
- the bare resolver would name an authoritative contract but the reader
  withholds it because the compression is not recorded or not admitted
  (``unnamed_reason`` ``compression_...``): refused;
- the crop run has no authoritative contract but declares
  ``roi_pixel_contract`` (or only ``roi_pixel_contract_name``): accepted under
  the declared name, as before, when it records no compression
  (``not_recorded``) or an admitted one; refused when it records a
  compression that is not an admitted rule (``not_admitted``), because the
  record would then say nothing about what the crops are. The declaration
  speaks for the whole run, so every row counts as named, and the row naming
  says the name was declared (``named_by``);
- no row named and no declaration, or records that contradict each other:
  refused.

Which rows are named is part of what is sealed: :func:`row_naming_record`
holds the row counts, the unnamed rows counted by reason, where the naming
came from, and a SHA-256 of the per-row bool array. The task seals its
canonical JSON (``crop_row_naming``) and the seed run stores it inside
``seed_crop_source``.

A constant-QP crop run is not refused for being lossy. The compression record
is sealed in the task (``crop_source_compression``, canonical JSON) and written
on the seed run (``seed_crop_source``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

from ..shared.roi_pixel_contract import normalize_pixel_contract
from ..shared.zarr.crop_consumer import crop_run_row_pixel_sources
from ..shared.zarr.training_crop_materialization import (
    EVIDENCE_VERDICT_NOT_THIS_PROVIDER,
    acquisition_crop_pixel_contract_evidence,
)

SEED_CROP_SOURCE_ATTR = "seed_crop_source"
# v2 (2026-12-24): the record gains ``row_naming``. v1 (the same day, without
# it) was never written to any store.
SEED_CROP_SOURCE_SCHEMA = "palette.subject_mask_seed_crop_source.v2"
# The reader's fields that do not depend on where a file lives or on which
# attribute recorded them. The crop summary's sha256 is left out: the reader
# gives it only when the run carries ``source_crop_compression``, so adding
# that (consistent) record to an older run would change a sealed value.
COMPRESSION_RECORD_FIELDS = (
    "status", "kind", "rule", "codec", "profile_name", "tuning", "qp", "resolved_gop_length",
)
PIXEL_CONTRACT_SOURCE_AUTHORITATIVE = "authoritative"
PIXEL_CONTRACT_SOURCE_DECLARED = "declared_roi_pixel_contract"
PIXEL_CONTRACT_SOURCE_DECLARED_NAME = "declared_roi_pixel_contract_name"
# A model registration lists crop sizes and pixel contract names
# (``trained_on_crops``); it records no compression.
MODEL_TRAINED_ON_COMPRESSION = "not_recorded_by_model_registration"


# The fields of the row naming, as sealed (``crop_row_naming``) and as recorded
# (``seed_crop_source.row_naming``).
ROW_NAMING_FIELDS = (
    "row_count", "named_row_count", "unnamed_row_count", "unnamed_row_reasons",
    "named_rows_sha256", "named_by",
)


class SeedCropSourceRefused(ValueError):
    """The crop run cannot be the source of a mask seed."""


def named_rows_sha256(named_rows: Any) -> str:
    """SHA-256 over the bool array's shape and bytes.

    The same bytes as ``shared.subject_mask_seed_validity._array_sha256``
    hashes for ``seed_valid_sha256`` (the repr of the shape, a NUL, the C-order
    bytes); a test holds the two equal.
    """

    data = np.ascontiguousarray(np.asarray(named_rows, dtype=bool))
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(v) for v in data.shape)).encode("ascii") + b"\0")
    digest.update(data.tobytes(order="C"))
    return digest.hexdigest()


def row_naming_record(named_rows: Any, unnamed_row_reasons: Mapping[str, int], *,
                      named_by: str) -> dict[str, Any]:
    """Which rows have a named pixel format, as counts, reasons and a digest."""

    named = np.asarray(named_rows, dtype=bool)
    if named.ndim != 1:
        raise SeedCropSourceRefused(f"named rows must be one bool per row; got shape {named.shape}")
    named_count = int(np.count_nonzero(named))
    reasons = {str(key): int(value) for key, value in unnamed_row_reasons.items()}
    if sum(reasons.values()) != named.size - named_count or any(v < 1 for v in reasons.values()):
        raise SeedCropSourceRefused(
            f"unnamed row reasons {reasons} do not account for the {named.size - named_count} "
            "unnamed rows"
        )
    return {
        "row_count": int(named.size),
        "named_row_count": named_count,
        "unnamed_row_count": int(named.size) - named_count,
        "unnamed_row_reasons": reasons,
        "named_rows_sha256": named_rows_sha256(named),
        "named_by": str(named_by),
    }


def row_naming_json(record: Mapping[str, Any]) -> str:
    """The row naming as the sealed task holds it: sorted keys, no whitespace."""

    return json.dumps(dict(record), sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_row_naming_json(text: str) -> dict[str, Any]:
    """A sealed ``crop_row_naming`` value back to its record, or refuse it."""

    try:
        record = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise SeedCropSourceRefused(f"crop row naming is not JSON: {exc}") from exc
    if (not isinstance(record, dict) or set(record) != set(ROW_NAMING_FIELDS)
            or row_naming_json(record) != text):
        raise SeedCropSourceRefused(
            f"crop row naming must be the canonical JSON of a record with exactly the fields "
            f"{list(ROW_NAMING_FIELDS)}"
        )
    return record


def row_naming_note(record: Mapping[str, Any]) -> str:
    """Empty when every row is named; otherwise how many rows are not, and what the seed does."""

    if not record.get("unnamed_row_count"):
        return ""
    return (f"{record['unnamed_row_count']} of {record['row_count']} crop rows have no named pixel "
            f"format ({record['unnamed_row_reasons']}); they are seeded empty and not valid on "
            "every component")


def compression_record(compression: Mapping[str, Any]) -> dict[str, Any]:
    """The stable fields of ``crop_run_source_compression``'s result."""

    return {key: compression.get(key) for key in COMPRESSION_RECORD_FIELDS}


def compression_record_json(record: Mapping[str, Any]) -> str:
    """The record as the sealed task holds it: sorted keys, no whitespace."""

    return json.dumps(dict(record), sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_compression_record_json(text: str) -> dict[str, Any]:
    """A sealed ``crop_source_compression`` value back to its record, or refuse it."""

    try:
        record = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise SeedCropSourceRefused(f"crop source compression is not JSON: {exc}") from exc
    if (not isinstance(record, dict) or set(record) != set(COMPRESSION_RECORD_FIELDS)
            or compression_record_json(record) != text):
        raise SeedCropSourceRefused(
            "crop source compression must be the canonical JSON of a record with exactly the fields "
            f"{list(COMPRESSION_RECORD_FIELDS)}"
        )
    return record


def compression_note(record: Mapping[str, Any]) -> str:
    """Empty for lossless crops; otherwise what the crops are, against what the model records."""

    if record.get("status") == "recorded" and record.get("kind") == "lossless":
        return ""
    if record.get("status") == "recorded" and record.get("kind") == "constant_qp":
        crops = f"store crops are constant QP {record.get('qp')} ({record.get('rule')})"
    elif record.get("status") == "not_recorded":
        crops = "the store's crop run records no compression for its crops"
    else:  # not reachable through seed_crop_source, which refuses it
        crops = (f"the store's crop run records a compression that is not an admitted rule "
                 f"(status {record.get('status')}, kind {record.get('kind')})")
    return f"{crops}; the model registration records no compression for its training crops"


def seed_crop_source(crop_group: Any, *, run_id: str) -> dict[str, Any]:
    """Pixel contract name, where it came from, and the compression record. Reads only.

    Returns ``pixel_contract``, ``pixel_contract_source``, ``compression`` (the
    stable record), ``compression_json``, ``compression_kind``,
    ``model_trained_on_compression``, ``compression_note``, ``row_naming``
    (:func:`row_naming_record`), ``row_naming_json``, ``row_naming_note`` and
    ``named_rows`` (one bool per stored crop row). Raises
    ``SeedCropSourceRefused`` for the refused cases of the module docstring.
    """

    label = f"crop_runs/{run_id}"
    try:
        source = crop_run_row_pixel_sources(crop_group, run_id=run_id)
    except ValueError as exc:
        raise SeedCropSourceRefused(f"{label}: {exc}") from exc
    compression = source["compression"]
    record = compression_record(compression)
    contract = source["contract"]
    origin = PIXEL_CONTRACT_SOURCE_AUTHORITATIVE
    reason = str(source["unnamed_reason"] or "")
    if contract is None and reason.startswith("compression_"):
        detail = f": {compression['refusal']}" if compression.get("refusal") else ""
        raise SeedCropSourceRefused(
            f"{label}: the crop run's pixel contract is withheld ({reason}): the compression of "
            f"its source crops has status {compression['status']!r}{detail}. A mask seed is not made "
            "from a contract name without an admitted compression record beside it. What to do: "
            "have the crop run's compression recorded (`source_crop_compression`, from the "
            "recording's crop recorder summary, by the training crop materialization owner), or "
            "build a new crop run with the current writer"
        )
    attrs = crop_group.attrs
    if contract is None and compression["status"] == "not_admitted":
        detail = f": {compression['refusal']}" if compression.get("refusal") else ""
        raise SeedCropSourceRefused(
            f"{label}: the crop run records a compression that is not an admitted rule{detail}. "
            "A mask seed is not made from crops whose recorded compression cannot be read"
        )
    named_rows = np.asarray(source["named_rows"], dtype=bool)
    unnamed_row_reasons = dict(source["unnamed_row_reasons"])
    if contract is None:
        contract = normalize_pixel_contract(attrs.get("roi_pixel_contract"))
        origin = PIXEL_CONTRACT_SOURCE_DECLARED
    name = (contract or {}).get("name") or attrs.get("roi_pixel_contract_name")
    if contract is None and name:
        origin = PIXEL_CONTRACT_SOURCE_DECLARED_NAME
    if not name:
        why = ""
        evidence = acquisition_crop_pixel_contract_evidence(crop_group)
        if evidence["verdict"] != EVIDENCE_VERDICT_NOT_THIS_PROVIDER:
            why = (f" (acquisition crop evidence: {evidence['verdict']}; "
                   f"reasons {list(evidence['unnamed_reasons'])})")
        raise SeedCropSourceRefused(
            f"{label} declares no pixel contract{why}: none of its {source['row_count']} rows "
            f"has a named pixel format ({reason}; unnamed rows by reason {unnamed_row_reasons}; "
            f"compression status {compression['status']!r})"
        )
    if origin != PIXEL_CONTRACT_SOURCE_AUTHORITATIVE:
        # A declaration speaks for the whole run: every row is covered by the
        # declared name, and ``named_by`` says the reader did not name them.
        named_rows = np.ones(named_rows.shape, dtype=bool)
        unnamed_row_reasons = {}
    naming = row_naming_record(named_rows, unnamed_row_reasons, named_by=origin)
    return {
        "pixel_contract": str(name),
        "pixel_contract_source": origin,
        "compression": record,
        "compression_json": compression_record_json(record),
        "compression_kind": str(record["kind"]),
        "model_trained_on_compression": MODEL_TRAINED_ON_COMPRESSION,
        "compression_note": compression_note(record),
        "row_naming": naming,
        "row_naming_json": row_naming_json(naming),
        "row_naming_note": row_naming_note(naming),
        "named_rows": named_rows,
    }


def seed_crop_source_record(source: Mapping[str, Any], *, crop_run: str,
                            compared_to_sealed_task: bool) -> dict[str, Any]:
    """What a seed run stores under ``seed_crop_source``."""

    return {
        "schema": SEED_CROP_SOURCE_SCHEMA,
        "crop_run": str(crop_run),
        "pixel_contract": source["pixel_contract"],
        "pixel_contract_source": source["pixel_contract_source"],
        "crop_source_compression": dict(source["compression"]),
        "model_trained_on_compression": source["model_trained_on_compression"],
        "compression_note": source["compression_note"],
        "row_naming": dict(source["row_naming"]),
        "compared_to_sealed_task": bool(compared_to_sealed_task),
    }


__all__ = [
    "COMPRESSION_RECORD_FIELDS",
    "MODEL_TRAINED_ON_COMPRESSION",
    "ROW_NAMING_FIELDS",
    "SEED_CROP_SOURCE_ATTR",
    "SEED_CROP_SOURCE_SCHEMA",
    "SeedCropSourceRefused",
    "compression_note",
    "compression_record",
    "compression_record_json",
    "named_rows_sha256",
    "parse_compression_record_json",
    "parse_row_naming_json",
    "row_naming_json",
    "row_naming_note",
    "row_naming_record",
    "seed_crop_source",
    "seed_crop_source_record",
]
