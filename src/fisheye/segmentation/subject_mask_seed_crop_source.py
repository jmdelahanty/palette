"""The crop run a mask seed is made from: its pixel contract, its compression, its named rows.

Design: docs/design/2026-12-24-seed-crop-compression/README.md.

Lossless and constant-QP acquisition crops share one pixel contract name
(``orange_mono_pynvvc_luma_uint8_v1``), so the name alone does not say how the
crops a model is run on were compressed, and in an acquisition crop run with
full-frame fallback rows only the crop-video rows have that name. The sealing
command (``fisheye.utils.seal_subject_mask_seed_tasks``), the seed writer
(``seed_subject_masks_promptable``) and the seed validator all read a crop run
through :func:`seed_crop_source`, which does two things in this order.

**1. The crop publication validator, before any name is trusted**
(:func:`require_crop_run_publication`). The readers below read what a crop run
records and do not check that the run is the one its writer published; on a
run with no fallback row they name every row on the run-level evidence alone.
So a crop run of the acquisition-hybrid provider
(``training_materialization_provider`` ``sampled_acquisition_crop_video_hybrid``,
the only provider whose rows the readers name from per-row evidence) must
pass ``training_crop_materialization.bind_training_crop_materialization``:
its persisted binding must equal the one recomputed from its arrays and
attributes, which runs ``validate_sampled_acquisition_crop_hybrid_materialization``
on every row. A run of any other provider, or of none (a full-frame crop run
that declares its contract), is not validated; the result says which.

**2. The contract and the compression together, by row**
(``crop_consumer.crop_run_row_pixel_sources``; pixel formats are named by
row, maintainer decision 2026-12-24):

- the reader names an authoritative contract for every row (its compression is
  a recorded, admitted rule): accepted, source ``authoritative``;
- the reader names that contract for some rows only (an acquisition-hybrid
  training crop run with full-frame fallback rows, or crop-video rows whose
  own evidence contradicts their code): accepted under the contract of the
  named rows, source ``authoritative``. The rows it does not name are seeded
  empty and not valid by the seed writer;
- the bare resolver would name an authoritative contract but the reader
  withholds it because the compression is not recorded or not admitted
  (``unnamed_reason`` ``compression_...``): refused. The advice differs: an
  unrecorded compression can be recorded on the crop run (or a new crop run
  built); a record that is not an admitted rule must itself be corrected;
- the crop run has no authoritative contract but declares
  ``roi_pixel_contract`` (or only ``roi_pixel_contract_name``): accepted under
  the declared name when it records no compression (``not_recorded``) or an
  admitted one; refused when it records a compression that is not an admitted
  rule (``not_admitted``), because the record would then say nothing about
  what the crops are. The declaration speaks for the whole run, so every row
  counts as named, and the row naming says the name was declared
  (``named_by``);
- no row named and no declaration: refused (``declares no pixel contract``;
  an unadmitted compression record is mentioned after that);
- records that contradict each other: refused;
- the reader gives no single contract for the run (``contract`` is ``None``)
  while naming rows: refused. Nothing is taken from such a result. (A later
  reader may name fallback rows with their own compression; mask seeding does
  not read that.)

**The compared compression record is the rule, not the encoder description**
(:func:`compression_record`): ``status``, ``kind``, ``rule`` and ``qp``, where
``qp`` is the constant QP of a constant-QP rule and ``None`` for every other
kind. The reader's descriptive fields (``codec``, ``profile_name``,
``tuning``, the encoder's ``qp``, ``resolved_gop_length``) depend on which
attribute recorded the compression: a lossless run recorded only by
``source_crop_compression`` gives ``None`` for codec, profile and GOP and for
``qp``, the same run recorded by ``acquisition_encoder_contract`` gives hevc,
the lossless profile, GOP 1 and the encoder's ``qp`` 0. They are kept as
information (:func:`compression_detail`, ``crop_source_compression_detail`` on
the seed run) and are in no comparison, so adding either record to a run that
holds the other, consistently, changes no sealed value and no verdict. The
crop summary's sha256 is in neither.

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
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..shared.roi_pixel_contract import normalize_pixel_contract
from ..shared.zarr.crop_consumer import crop_run_row_pixel_sources
from ..shared.zarr.training_crop_materialization import (
    EVIDENCE_VERDICT_NOT_THIS_PROVIDER,
    SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER,
    TrainingCropMaterializationError,
    acquisition_crop_pixel_contract_evidence,
    bind_training_crop_materialization,
)

SEED_CROP_SOURCE_ATTR = "seed_crop_source"
# v2 (2026-12-24/25): the record holds ``row_naming``, the compression as the
# normalised rule record, the reader's descriptive fields under
# ``crop_source_compression_detail`` and ``crop_run_publication``. v1 (PR
# #667 alone: eight compression fields, no row naming) was never written to
# any store, and neither was the first v2 shape (eight fields plus the row
# naming), so the id is not bumped again.
SEED_CROP_SOURCE_SCHEMA = "palette.subject_mask_seed_crop_source.v2"
# The compared record: what the rule is, whichever attribute recorded it.
COMPRESSION_RECORD_FIELDS = ("status", "kind", "rule", "qp")
# The reader's descriptive fields, as it returned them. Information only: they
# differ with the attribute that recorded the compression, and nothing
# compares them.
COMPRESSION_DETAIL_FIELDS = ("codec", "profile_name", "tuning", "qp", "resolved_gop_length")
COMPRESSION_DETAIL_KEY = "crop_source_compression_detail"
_KIND_CONSTANT_QP = "constant_qp"
# ``crop_run_publication``: whether the crop publication validator ran.
CROP_RUN_PUBLICATION_KEY = "crop_run_publication"
CROP_RUN_PUBLICATION_VALIDATED = "training_crop_materialization_binding_validated"
CROP_RUN_PUBLICATION_NOT_THIS_PROVIDER = "not_validated_not_acquisition_hybrid_provider"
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
    """The rule-level fields of ``crop_run_source_compression``'s result, normalised.

    ``qp`` is the constant QP of a ``constant_qp`` record and ``None`` for
    every other kind: a lossless rule has no quantisation parameter to
    compare, and the reader reports the lossless encoder's ``qp`` 0 only when
    the run carries ``acquisition_encoder_contract``.
    """

    kind = compression.get("kind")
    return {
        "status": compression.get("status"),
        "kind": kind,
        "rule": compression.get("rule"),
        "qp": compression.get("qp") if kind == _KIND_CONSTANT_QP else None,
    }


def compression_detail(compression: Mapping[str, Any]) -> dict[str, Any]:
    """The reader's descriptive fields, as returned. Recorded, never compared."""

    return {key: compression.get(key) for key in COMPRESSION_DETAIL_FIELDS}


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
            or compression_record_json(record) != text or compression_record(record) != record):
        raise SeedCropSourceRefused(
            "crop source compression must be the canonical JSON of a record with exactly the fields "
            f"{list(COMPRESSION_RECORD_FIELDS)} (qp only for a constant-QP record)"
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


def require_crop_run_publication(store: Path | str, crop_group: Any, *, run_id: str) -> str:
    """Run the crop publication validator on a crop run before its row names are trusted.

    Applies to a crop run whose ``training_materialization_provider`` is the
    acquisition-hybrid provider: ``bind_training_crop_materialization`` must
    accept it (training-purpose store, completed, selector-ineligible,
    persisted binding equal to the binding recomputed from the run's arrays
    and attributes, which validates every row's pixel source code, fallback
    reason and crop-video lineage). The store root's consolidated view is
    held to the binding when the root carries consolidated metadata, as the
    seed writer's own publication step does; a root without it is read
    directly. Returns ``CROP_RUN_PUBLICATION_VALIDATED``.

    Every other crop run (another provider, or none: a full-frame crop run
    that declares its contract) is not validated and
    ``CROP_RUN_PUBLICATION_NOT_THIS_PROVIDER`` is returned: the readers take
    no per-row evidence from such a run. Reads only.
    """

    provider = crop_group.attrs.get("training_materialization_provider")
    if provider != SAMPLED_ACQUISITION_CROP_HYBRID_MATERIALIZATION_PROVIDER:
        return CROP_RUN_PUBLICATION_NOT_THIS_PROVIDER
    label = f"crop_runs/{run_id}"
    store = Path(store)
    try:
        root_meta = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
        bind_training_crop_materialization(
            store, run_id=str(run_id),
            require_consolidated=root_meta.get("consolidated_metadata") is not None,
        )
    except (TrainingCropMaterializationError, KeyError, IndexError, TypeError, ValueError,
            OSError) as exc:
        raise SeedCropSourceRefused(
            f"{label}: the crop run does not pass the training crop publication validator "
            f"(bind_training_crop_materialization): {type(exc).__name__}: {exc}. Its rows are not "
            "named from a crop run that is not the one its writer published. What to do: build a "
            "new crop run with the current writer; the stored run is not edited"
        ) from exc
    return CROP_RUN_PUBLICATION_VALIDATED


def seed_crop_source(crop_group: Any, *, run_id: str, store: Path | str) -> dict[str, Any]:
    """Pixel contract name, where it came from, the compression record and the named rows. Reads only.

    ``store`` is the training store ``crop_group`` belongs to; the crop
    publication validator runs first (:func:`require_crop_run_publication`).

    Returns ``pixel_contract``, ``pixel_contract_source``, ``compression`` (the
    normalised record), ``compression_json``, ``compression_detail``,
    ``compression_kind``, ``model_trained_on_compression``,
    ``compression_note``, ``row_naming`` (:func:`row_naming_record`),
    ``row_naming_json``, ``row_naming_note``, ``named_rows`` (one bool per
    stored crop row) and ``crop_run_publication``. Raises
    ``SeedCropSourceRefused`` for the refused cases of the module docstring.
    """

    label = f"crop_runs/{run_id}"
    publication = require_crop_run_publication(store, crop_group, run_id=run_id)
    try:
        source = crop_run_row_pixel_sources(crop_group, run_id=run_id)
    except ValueError as exc:
        raise SeedCropSourceRefused(f"{label}: {exc}") from exc
    compression = source["compression"]
    status = compression["status"]
    record = compression_record(compression)
    contract = source["contract"]
    origin = PIXEL_CONTRACT_SOURCE_AUTHORITATIVE
    reason = str(source["unnamed_reason"] or "")
    refusal = f": {compression['refusal']}" if compression.get("refusal") else ""
    correct_the_record = (
        "What to do: the record itself must be corrected (by the training crop materialization "
        "owner); recording the compression again beside it does not help"
    )
    if contract is None and reason.startswith("compression_"):
        if status == "not_recorded":
            what = "the crop run records no compression for its source crops"
            advice = (
                "What to do: have the compression recorded on the crop run "
                "(`source_crop_compression`, from the recording's crop recorder summary, by the "
                "training crop materialization owner), or build a new crop run with the current "
                "writer"
            )
        else:
            what = f"the compression the crop run records is not an admitted rule{refusal}"
            advice = correct_the_record
        raise SeedCropSourceRefused(
            f"{label}: the crop run's pixel contract is withheld ({reason}): {what} (compression "
            f"status {status!r}). A mask seed is not made from a contract name without an admitted "
            f"compression record beside it. {advice}"
        )
    if contract is None and source["named_row_count"]:
        # Not produced by the reader today. A later reader may name rows with
        # their own compression and leave the run without one contract.
        raise SeedCropSourceRefused(
            f"{label}: the reader names {source['named_row_count']} of {source['row_count']} rows "
            "but gives no single pixel contract for the run; mask seeding takes nothing from such "
            "a crop run"
        )
    attrs = crop_group.attrs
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
        also = ""
        if status == "not_admitted":
            also = (f". It also records a compression that is not an admitted rule{refusal}; "
                    "that record must be corrected as well")
        raise SeedCropSourceRefused(
            f"{label} declares no pixel contract{why}: none of its {source['row_count']} rows "
            f"has a named pixel format ({reason}; unnamed rows by reason {unnamed_row_reasons}; "
            f"compression status {status!r}){also}"
        )
    if origin != PIXEL_CONTRACT_SOURCE_AUTHORITATIVE:
        if status == "not_admitted":
            raise SeedCropSourceRefused(
                f"{label}: the crop run declares pixel contract {str(name)!r} and records a "
                f"compression that is not an admitted rule{refusal}. A mask seed is not made from "
                f"crops whose recorded compression is not an admitted rule. {correct_the_record}"
            )
        # A declaration speaks for the whole run: every row is covered by the
        # declared name, and ``named_by`` says the reader did not name them.
        named_rows = np.ones(named_rows.shape, dtype=bool)
        unnamed_row_reasons = {}
    elif status != "recorded":  # pragma: no cover - the reader names nothing without it
        raise SeedCropSourceRefused(
            f"{label}: the reader named a contract beside compression status {status!r}"
        )
    naming = row_naming_record(named_rows, unnamed_row_reasons, named_by=origin)
    return {
        "pixel_contract": str(name),
        "pixel_contract_source": origin,
        "compression": record,
        "compression_json": compression_record_json(record),
        "compression_detail": compression_detail(compression),
        "compression_kind": str(record["kind"]),
        "model_trained_on_compression": MODEL_TRAINED_ON_COMPRESSION,
        "compression_note": compression_note(record),
        "row_naming": naming,
        "row_naming_json": row_naming_json(naming),
        "row_naming_note": row_naming_note(naming),
        "named_rows": named_rows,
        CROP_RUN_PUBLICATION_KEY: publication,
    }


def seed_crop_source_record(source: Mapping[str, Any], *, crop_run: str,
                            compared_to_sealed_task: bool) -> dict[str, Any]:
    """What a seed run stores under ``seed_crop_source``.

    ``crop_source_compression_detail`` is information; every other field is
    compared by the validator (:func:`compared_seed_crop_source_record`).
    """

    return {
        "schema": SEED_CROP_SOURCE_SCHEMA,
        "crop_run": str(crop_run),
        "pixel_contract": source["pixel_contract"],
        "pixel_contract_source": source["pixel_contract_source"],
        "crop_source_compression": dict(source["compression"]),
        COMPRESSION_DETAIL_KEY: dict(source["compression_detail"]),
        "model_trained_on_compression": source["model_trained_on_compression"],
        "compression_note": source["compression_note"],
        "row_naming": dict(source["row_naming"]),
        CROP_RUN_PUBLICATION_KEY: source[CROP_RUN_PUBLICATION_KEY],
        "compared_to_sealed_task": bool(compared_to_sealed_task),
    }


def compared_seed_crop_source_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """A ``seed_crop_source`` record without the descriptive detail, for comparison.

    The detail must still be there, as an object with exactly its fields:
    its values depend on which attribute of the crop run recorded the
    compression, so they are not compared; a record without the key (the
    shape PR #667 alone wrote) differs in that key.
    """

    compared = {key: value for key, value in record.items() if key != COMPRESSION_DETAIL_KEY}
    detail = record.get(COMPRESSION_DETAIL_KEY)
    if not isinstance(detail, Mapping) or set(detail) != set(COMPRESSION_DETAIL_FIELDS):
        compared[COMPRESSION_DETAIL_KEY] = "missing_or_not_the_detail_fields"
    return compared


__all__ = [
    "COMPRESSION_DETAIL_FIELDS",
    "COMPRESSION_DETAIL_KEY",
    "COMPRESSION_RECORD_FIELDS",
    "CROP_RUN_PUBLICATION_KEY",
    "CROP_RUN_PUBLICATION_NOT_THIS_PROVIDER",
    "CROP_RUN_PUBLICATION_VALIDATED",
    "MODEL_TRAINED_ON_COMPRESSION",
    "ROW_NAMING_FIELDS",
    "SEED_CROP_SOURCE_ATTR",
    "SEED_CROP_SOURCE_SCHEMA",
    "SeedCropSourceRefused",
    "compared_seed_crop_source_record",
    "compression_detail",
    "compression_note",
    "compression_record",
    "compression_record_json",
    "named_rows_sha256",
    "parse_compression_record_json",
    "parse_row_naming_json",
    "require_crop_run_publication",
    "row_naming_json",
    "row_naming_note",
    "row_naming_record",
    "seed_crop_source",
    "seed_crop_source_record",
]
