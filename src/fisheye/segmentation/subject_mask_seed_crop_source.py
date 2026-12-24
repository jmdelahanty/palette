"""The crop run a mask seed is made from: its pixel contract and the compression of its crops.

Design: docs/design/2026-12-24-seed-crop-compression/README.md.

Lossless and constant-QP acquisition crops share one pixel contract name
(``orange_mono_pynvvc_luma_uint8_v1``), so the name alone does not say how the
crops a model is run on were compressed. The sealing command
(``fisheye.utils.seal_subject_mask_seed_tasks``), the seed writer
(``seed_subject_masks_promptable``) and the seed validator all read a crop run
through :func:`seed_crop_source`, which takes the contract and the compression
together from ``crop_consumer.crop_run_pixel_source``:

- the reader names an authoritative contract (its compression is a recorded,
  admitted rule): accepted, source ``authoritative``;
- the bare resolver would name an authoritative contract but the reader
  withholds it because the compression is not recorded or not admitted
  (``unnamed_reason`` ``compression_...``): refused;
- the crop run has no authoritative contract but declares
  ``roi_pixel_contract`` (or only ``roi_pixel_contract_name``): accepted under
  the declared name, as before, when it records no compression
  (``not_recorded``) or an admitted one; refused when it records a
  compression that is not an admitted rule (``not_admitted``), because the
  record would then say nothing about what the crops are;
- no contract at all, or records that contradict each other: refused.

A constant-QP crop run is not refused for being lossy. The compression record
is sealed in the task (``crop_source_compression``, canonical JSON) and written
on the seed run (``seed_crop_source``).
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from ..shared.roi_pixel_contract import normalize_pixel_contract
from ..shared.zarr.crop_consumer import crop_run_pixel_source
from ..shared.zarr.training_crop_materialization import (
    EVIDENCE_VERDICT_NOT_THIS_PROVIDER,
    acquisition_crop_pixel_contract_evidence,
)

SEED_CROP_SOURCE_ATTR = "seed_crop_source"
SEED_CROP_SOURCE_SCHEMA = "palette.subject_mask_seed_crop_source.v1"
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


class SeedCropSourceRefused(ValueError):
    """The crop run cannot be the source of a mask seed."""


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
    ``model_trained_on_compression`` and ``compression_note``. Raises
    ``SeedCropSourceRefused`` for the refused cases of the module docstring.
    """

    label = f"crop_runs/{run_id}"
    try:
        source = crop_run_pixel_source(crop_group, run_id=run_id)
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
        raise SeedCropSourceRefused(f"{label} declares no pixel contract{why}")
    return {
        "pixel_contract": str(name),
        "pixel_contract_source": origin,
        "compression": record,
        "compression_json": compression_record_json(record),
        "compression_kind": str(record["kind"]),
        "model_trained_on_compression": MODEL_TRAINED_ON_COMPRESSION,
        "compression_note": compression_note(record),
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
        "compared_to_sealed_task": bool(compared_to_sealed_task),
    }


__all__ = [
    "COMPRESSION_RECORD_FIELDS",
    "MODEL_TRAINED_ON_COMPRESSION",
    "SEED_CROP_SOURCE_ATTR",
    "SEED_CROP_SOURCE_SCHEMA",
    "SeedCropSourceRefused",
    "compression_note",
    "compression_record",
    "compression_record_json",
    "parse_compression_record_json",
    "seed_crop_source",
    "seed_crop_source_record",
]
