"""Registered promptable mask models (``training_models.task_type = 'subject_masks_promptable'``).

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("Model identity").

A promptable mask model (a fine-tuned SAM 3) is not a U-Net subject-mask
model and must never be selected as one. Its rows carry their own task type,
never written by the generic training paths:

- :func:`register_promptable_mask_model` is the only code that inserts this
  task type. In one transaction it writes ``training_runs``, then one
  ``training_run_inputs`` row per input, then ``training_models``, checks what
  it wrote, and commits only if every check holds; any failure leaves nothing.
  ``Registry.record_training_run`` and ``Registry.record_training_model``
  refuse it (:func:`refuse_generic_write`) and
  ``maintenance._backfill_model_tables`` skips it.
- Registration only ever creates ``awaiting_promotion``. A registered model
  does not change. The only change is :func:`promote_promptable_mask_model`,
  a separate explicit step: status ``awaiting_promotion`` to ``success``,
  refused unless every trained input is a present, registered per-recording
  store with a training-time digest
  (``palette.training_selection_sha256.v2``, recorded at export) that the
  export itself recorded, as a recorded source of a ``merged_training_zarr``
  input whose export recorded one such digest per source (the export's bytes
  are re-hashed at registration). At registration each recorded source
  digest is checked against the receipt inside the export
  (``training_export_selection_receipt.json``, written by the export tool),
  against the rows, run and crop run the export holds for that source, its
  recorded approvals and the export's splits, and recomputed at the store's
  registered path; the export's contents are compared with every source row
  by row (``_check_merged_source_selections``). A failure, or a source whose
  selection changed since export or that is no longer registered at the same
  path at promotion, blocks promotion. **No promptable model can be promoted
  in this version** (``NO_PROMOTION_YET``): a merged input must be named by a
  declared, verified COCO conversion, and that declaration blocks promotion. A
  declared ``training_data_export``
  that is a verified COCO conversion (``conversion_manifest.json``) must name
  a merged input of the registration by tree digest (recorded as
  ``names_merged_input``), and like every ``training_data_export`` it blocks
  promotion: a model trained through the conversion cannot be promoted until
  the conversion's content is compared with the export. A
  ``training_store`` input whose digest was checked only against an
  operator-named receipt file is not promotable
  (``STORE_RECEIPT_NOT_EXPORT_BOUND``): register the merged export as the
  trained input instead.
- A merged export split by recording (``training_export.split.strategy =
  "by_recording"``) whose content was verified at registration and whose
  splits partition its rows: a dataset all of whose rows the export holds in
  ``test`` is not a trained input. A held-out name stands for every recording
  identity (registry ``recording_id`` and folder) of the datasets that go by
  it, and no trained dataset may share one (:func:`_held_out_conflicts`).
- A per-recording training store is never tree-hashed at registration: it
  keeps changing after an export. Its row carries the digest recorded at
  export, checked against the export receipt it was recorded in
  (``palette.training_export_selection_receipt.v2``, re-hashed by path and
  sha256), with ``selection_unchanged_since_export`` from recomputing the
  selection on the store now; or,
  when the manifest states ``"training_time_digest": "not_recorded"``, a
  ``palette.locator_only_sha256.v1`` digest (the path's locator hash, no bytes)
  with ``evidence_json.digest_basis = "registration_time_not_training_time"``.
- :func:`get_promptable_mask_model` returns a model by run id in any status
  (the sealing command names a model explicitly);
  :func:`resolve_unattended_promptable_mask_model` returns it only when its
  status is ``success``. Neither ranks models.
- :func:`verify_promptable_mask_model_files` re-hashes the weights, the base
  weights and the environment identity file on disk against the record.

The model never writes ``final_metrics_json.subject_mask_model_summary``,
which would admit it to the ``subject_mask_training_models`` view that the
U-Net resolvers read.

This module works on a ``sqlite3.Connection`` and never imports
``fisheye.registry.db``: nothing here opens, creates or migrates a registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping, Optional, Sequence

from fisheye.shared.training_selection_digest import (
    EXPORT_SOURCE_DIGESTS_KEY,
    TRAINING_SELECTION_DIGEST_SCHEMA_ID,
)
from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID

from . import training_run_inputs as inputs

TASK_TYPE = "subject_masks_promptable"
STATUS_AWAITING_PROMOTION = "awaiting_promotion"
STATUS_SUCCESS = "success"
# Registration only ever creates an awaiting_promotion model; success is reached
# only through promote_promptable_mask_model, which re-checks promotability.
REGISTRATION_STATUSES = (STATUS_AWAITING_PROMOTION,)
MODEL_STATUSES = (STATUS_AWAITING_PROMOTION, STATUS_SUCCESS)
# Why a training_store input cannot be promoted today (review finding S5): its
# training-time digest was checked only against a receipt file the operator
# named, so an invented digest with a matching invented receipt would pass.
# Promotion needs the receipt recorded by the export itself (inside a
# registered export, or at a location derived from one); no export writes
# such a receipt yet.
STORE_RECEIPT_NOT_EXPORT_BOUND = (
    "its training-time digest was verified only against an operator-named receipt file; promotion "
    "needs the receipt recorded by a registered export: register that merged export as the trained input"
)
MANIFEST_SCHEMA = "palette.promptable_mask_model_registration.v1"
METADATA_SCHEMA = "palette.promptable_mask_model.v1"
ARCHITECTURE = "sam3"
REGISTERED_BY = "fisheye.registry.promptable_mask_models.register_promptable_mask_model"
# The key whose presence admits a row to the U-Net subject_mask_training_models view.
UNET_SUMMARY_KEY = "subject_mask_model_summary"
# Registered per-recording stores: a recording's <recording>_training.zarr and
# the recovered <recording>_recovered_training.zarr (never a merged export).
PER_RECORDING_STORE_KINDS = frozenset({
    ("source_recording", "training"),
    ("recovered_training_derivative", "recovered_training"),
})
MERGED_EXPORT_TOOL = "fisheye.utils.export_subject_mask_training_zarr"
# Why promote_promptable_mask_model cannot succeed on a real model in this
# version: a merged export input must be named by a declared COCO conversion
# (the trainer reads the conversion), and every declared conversion blocks
# promotion until a later change compares the conversion's content with the
# export. The promotion function and its other checks stay.
NO_PROMOTION_YET = (
    "no promptable model is promotable yet: a merged export input must be named by its declared COCO "
    "conversion, and a declared conversion blocks promotion until its content is compared with the export"
)
# What a merged export records for a promotable merged input (written by
# export_subject_mask_training_zarr with record_source_selection).
MERGED_SOURCE_DIGESTS_KEY = EXPORT_SOURCE_DIGESTS_KEY
# training_run_inputs.evidence_json "digest_basis": what the row's digest is.
DIGEST_BASIS_TRAINING_TIME = "training_time_recorded_at_export"
DIGEST_BASIS_REGISTRATION_TIME = "registration_time_not_training_time"
DIGEST_BASIS_CONTENT_VERIFIED = "content_verified_at_registration"
DIGEST_BASIS_BEFORE_ABSENCE = "recorded_before_absence"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_MANIFEST_KEYS = frozenset({
    "schema", "run_id", "set_id", "status", "model", "base_weights", "trainer_config",
    "metrics", "final_metrics", "sam3", "environment", "prompt_recipe_id",
    "eye_assignment_method", "held_out_recordings", "trained_on_crops",
    "training_lineage", "inputs", "training_set",
})
_REQUIRED_MANIFEST_KEYS = _MANIFEST_KEYS - {"metrics", "final_metrics", "training_set"}


class PromptableMaskModelError(ValueError):
    """A promptable mask model registration, promotion or lookup was refused."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path: Path) -> tuple[str, int]:
    """SHA-256 and size of one file, read in blocks."""

    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _fail(message: str) -> None:
    raise PromptableMaskModelError(message)


def _text(raw: Mapping[str, Any], key: str, *, label: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        _fail(f"{label} '{key}' must be a non-empty string without surrounding space")
    return value


def _sha(raw: Mapping[str, Any], key: str, *, label: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _fail(f"{label} '{key}' must be 64 lowercase hex characters")
    return value


def _abs_path(raw: Mapping[str, Any], key: str, *, label: str) -> Path:
    text = _text(raw, key, label=label)
    path = Path(text)
    if not path.is_absolute() or ".." in path.parts:
        _fail(f"{label} '{key}' must be a plain absolute path: {text}")
    return path


def _mapping(raw: Mapping[str, Any], key: str, *, label: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        _fail(f"{label} '{key}' must be an object")
    return value


def _only(raw: Mapping[str, Any], allowed: frozenset[str], required: frozenset[str], *, label: str) -> None:
    extra = sorted(set(raw) - allowed)
    if extra:
        _fail(f"{label} has unknown keys {extra}")
    missing = sorted(required - set(raw))
    if missing:
        _fail(f"{label} lacks {missing}")


def _int(raw: Mapping[str, Any], key: str, *, label: str, minimum: int) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(f"{label} '{key}' must be an integer >= {minimum}")
    return value


# --------------------------------------------------------------------------
# the manifest


@dataclass(frozen=True)
class FileRef:
    path: Path
    sha256: str


@dataclass(frozen=True)
class InputDecl:
    role: str
    input_key: str
    presence: str
    recorded_path: Optional[str]
    current_path: Optional[Path]
    recorded_digest: Optional[Mapping[str, Any]]
    evidence: Mapping[str, Any]
    # "recorded" (recorded_digest is the training-time digest), "not_recorded"
    # (stated explicitly), or None for roles that have no training-time digest.
    training_time_digest: Optional[str] = None
    coverage: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True)
class RegistrationManifest:
    run_id: str
    set_id: str
    status: str
    model: FileRef
    base_weights: FileRef
    trainer_config: FileRef
    metrics: Optional[FileRef]
    final_metrics: Mapping[str, Any]
    sam3_commit: str
    sam3_local_patch_sha256: str
    environment: Mapping[str, str]
    prompt_recipe_id: str
    eye_assignment_method: str
    held_out_recordings: tuple[str, ...]
    trained_on_crops: tuple[Mapping[str, Any], ...]
    training_lineage: tuple[Mapping[str, Any], ...]
    inputs: tuple[InputDecl, ...]
    # The set's definition, when the manifest carries it: registered with the
    # model in the one transaction if the set is not in the registry yet.
    training_set: Optional[Mapping[str, Any]] = None


def _file_ref(raw: Mapping[str, Any], key: str) -> FileRef:
    block = _mapping(raw, key, label="manifest")
    _only(block, frozenset({"path", "sha256"}), frozenset({"path", "sha256"}), label=f"manifest '{key}'")
    return FileRef(_abs_path(block, "path", label=f"manifest '{key}'"),
                   _sha(block, "sha256", label=f"manifest '{key}'"))


def _recorded_digest(raw: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        _fail(f"{label} 'recorded_digest' must be an object")
    keys = frozenset({"digest_schema_id", "tree_sha256", "file_count", "byte_count"})
    _only(raw, keys, keys, label=f"{label} 'recorded_digest'")
    if raw["digest_schema_id"] not in inputs.DIGEST_SCHEMA_IDS:
        _fail(f"{label} recorded digest schema {raw['digest_schema_id']!r} is unknown")
    _sha(raw, "tree_sha256", label=f"{label} 'recorded_digest'")
    _int(raw, "file_count", label=f"{label} 'recorded_digest'", minimum=0)
    _int(raw, "byte_count", label=f"{label} 'recorded_digest'", minimum=0)
    return dict(raw)


def _coverage(raw: Any, *, label: str, dataset_id: str) -> Mapping[str, Any]:
    """What a training_store's training-time digest covers: dataset id, runs, rows."""

    if not isinstance(raw, Mapping):
        _fail(f"{label} needs 'coverage' (dataset_id, runs with refined_run and rows) with its digest")
    _only(raw, frozenset({"dataset_id", "runs"}), frozenset({"dataset_id", "runs"}), label=f"{label} 'coverage'")
    if raw["dataset_id"] != dataset_id:
        _fail(f"{label} coverage dataset_id {raw['dataset_id']!r} is not its input_key {dataset_id!r}")
    runs = raw["runs"]
    if not isinstance(runs, list) or not runs:
        _fail(f"{label} coverage 'runs' must be a non-empty list")
    for run in runs:
        if (not isinstance(run, Mapping) or set(run) != {"refined_run", "rows"}
                or not isinstance(run["refined_run"], str) or not run["refined_run"]
                or not isinstance(run["rows"], list) or not run["rows"]
                or not all(isinstance(row, int) and not isinstance(row, bool) and row >= 0 for row in run["rows"])):
            _fail(f"{label} coverage runs must be {{'refined_run': name, 'rows': [row, ...]}}")
    return {"dataset_id": dataset_id, "runs": [dict(run) for run in runs]}


_DIGEST_ROLES = (inputs.ROLE_TRAINING_STORE, inputs.ROLE_MERGED_TRAINING_ZARR)
NOT_RECORDED = "not_recorded"


def _input_decl(raw: Any, index: int) -> InputDecl:
    label = f"manifest input {index}"
    if not isinstance(raw, Mapping):
        _fail(f"{label} must be an object")
    allowed = frozenset({"role", "input_key", "presence", "recorded_path", "current_path",
                         "recorded_digest", "evidence", "coverage", "training_time_digest"})
    _only(raw, allowed, frozenset({"role", "input_key", "presence"}), label=label)
    role = raw["role"]
    if role not in (inputs.ROLE_BASE_WEIGHTS, *_DIGEST_ROLES, inputs.ROLE_TRAINING_DATA_EXPORT):
        _fail(f"{label} role {role!r} is not one a promptable mask model records")
    input_key = _text(raw, "input_key", label=label)
    presence = raw["presence"]
    recorded_path = raw.get("recorded_path")
    if recorded_path is not None and (not isinstance(recorded_path, str) or not recorded_path):
        _fail(f"{label} 'recorded_path' must be a non-empty string when given")
    evidence = raw.get("evidence", {})
    if not isinstance(evidence, Mapping):
        _fail(f"{label} 'evidence' must be an object")
    recorded_digest = (
        _recorded_digest(raw["recorded_digest"], label=label) if "recorded_digest" in raw else None
    )
    if role not in _DIGEST_ROLES and ("training_time_digest" in raw or "coverage" in raw):
        _fail(f"{label}: 'training_time_digest' and 'coverage' belong to {list(_DIGEST_ROLES)} inputs")
    training_time = None
    coverage = None
    if presence == inputs.PRESENT:
        current_path = _abs_path(raw, "current_path", label=label)
        if role in _DIGEST_ROLES:
            stated = raw.get("training_time_digest")
            if (recorded_digest is None) == (stated is None):
                _fail(f"{label}: give its training-time 'recorded_digest', or state "
                      f"'training_time_digest': {NOT_RECORDED!r} when the export recorded none")
            if stated is not None and stated != NOT_RECORDED:
                _fail(f"{label} 'training_time_digest' can only be {NOT_RECORDED!r}")
            if recorded_digest is not None:
                training_time = "recorded"
                expected = (TRAINING_SELECTION_DIGEST_SCHEMA_ID if role == inputs.ROLE_TRAINING_STORE
                            else TREE_DIGEST_SCHEMA_ID)
                if recorded_digest["digest_schema_id"] != expected:
                    _fail(f"{label}: a {role} input's training-time digest must be {expected!r}; a digest "
                          "of a whole per-recording store does not say what training read")
                if role == inputs.ROLE_TRAINING_STORE:
                    coverage = _coverage(raw.get("coverage"), label=label, dataset_id=input_key)
                elif "coverage" in raw:
                    _fail(f"{label}: a merged export's coverage is its own source index, not 'coverage'")
            else:
                training_time = NOT_RECORDED
                if "coverage" in raw:
                    _fail(f"{label}: 'coverage' describes a recorded digest")
    elif presence == inputs.ABSENT:
        if raw.get("current_path") is not None:
            _fail(f"{label} is absent and has no current_path")
        if recorded_digest is None:
            _fail(f"{label} is absent; give the digest it had as 'recorded_digest'")
        if not recorded_path:
            _fail(f"{label} is absent; give the path it had as 'recorded_path'")
        if "training_time_digest" in raw:
            _fail(f"{label} is absent; 'recorded_digest' is the digest it had")
        if role == inputs.ROLE_TRAINING_STORE and "coverage" in raw:
            coverage = _coverage(raw["coverage"], label=label, dataset_id=input_key)
        current_path = None
    else:
        _fail(f"{label} presence must be {inputs.PRESENT!r} or {inputs.ABSENT!r}")
    return InputDecl(role=role, input_key=input_key, presence=presence,
                     recorded_path=recorded_path, current_path=current_path,
                     recorded_digest=recorded_digest, evidence=dict(evidence),
                     training_time_digest=training_time, coverage=coverage)


def _lineage(raw: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(raw, list) or not raw:
        _fail("manifest 'training_lineage' must be a non-empty list of segments")
    segments: list[dict[str, Any]] = []
    keys = frozenset({"job_id", "launcher_sha256", "first_epoch", "last_epoch", "resumed_from_sha256"})
    for index, segment in enumerate(raw):
        label = f"manifest training_lineage segment {index}"
        if not isinstance(segment, Mapping):
            _fail(f"{label} must be an object")
        _only(segment, keys, keys, label=label)
        job_id = _text(segment, "job_id", label=label)
        launcher = _sha(segment, "launcher_sha256", label=label)
        first = _int(segment, "first_epoch", label=label, minimum=0)
        last = _int(segment, "last_epoch", label=label, minimum=first)
        resumed = segment["resumed_from_sha256"]
        if index == 0:
            if resumed is not None:
                _fail(f"{label} starts the training from the base weights; "
                      "its 'resumed_from_sha256' must be null")
        else:
            _sha(segment, "resumed_from_sha256", label=label)
            if first != segments[-1]["last_epoch"] + 1:
                _fail(f"{label} starts at epoch {first}; the previous segment ended at "
                      f"{segments[-1]['last_epoch']}")
        segments.append({"job_id": job_id, "launcher_sha256": launcher, "first_epoch": first,
                         "last_epoch": last, "resumed_from_sha256": resumed})
    return tuple(segments)


def _crops(raw: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(raw, list) or not raw:
        _fail("manifest 'trained_on_crops' must be a non-empty list")
    keys = frozenset({"roi_height", "roi_width", "pixel_contract"})
    seen: set[tuple[int, int, str]] = set()
    crops: list[dict[str, Any]] = []
    for index, crop in enumerate(raw):
        label = f"manifest trained_on_crops {index}"
        if not isinstance(crop, Mapping):
            _fail(f"{label} must be an object")
        _only(crop, keys, keys, label=label)
        item = (_int(crop, "roi_height", label=label, minimum=1),
                _int(crop, "roi_width", label=label, minimum=1),
                _text(crop, "pixel_contract", label=label))
        if item in seen:
            _fail(f"{label} repeats {item}")
        seen.add(item)
        crops.append({"roi_height": item[0], "roi_width": item[1], "pixel_contract": item[2]})
    return tuple(crops)


def parse_registration_manifest(document: Any) -> RegistrationManifest:
    """Check the shape of a registration manifest. Reads no file and no registry."""

    from fisheye.refinement.subject_eye_assignment import EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD
    from fisheye.segmentation.promptable_mask_prompt_recipes import UnknownPromptRecipe, prompt_recipe

    if not isinstance(document, Mapping) or document.get("schema") != MANIFEST_SCHEMA:
        _fail(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    _only(document, _MANIFEST_KEYS, _REQUIRED_MANIFEST_KEYS, label="manifest")
    run_id = _text(document, "run_id", label="manifest")
    set_id = _text(document, "set_id", label="manifest")
    for name, value in (("run_id", run_id), ("set_id", set_id)):
        if not _RUN_ID.fullmatch(value):
            _fail(f"manifest '{name}' {value!r} must match {_RUN_ID.pattern}")
    status = document["status"]
    if status not in REGISTRATION_STATUSES:
        _fail(f"manifest 'status' must be {STATUS_AWAITING_PROMOTION!r}: registration never creates a "
              f"{STATUS_SUCCESS!r} model; promote a registered model with promote_promptable_mask_model")
    final_metrics = document.get("final_metrics", {})
    if not isinstance(final_metrics, Mapping):
        _fail("manifest 'final_metrics' must be an object")
    if UNET_SUMMARY_KEY in final_metrics:
        _fail(f"manifest 'final_metrics' must not carry {UNET_SUMMARY_KEY!r}: it would admit "
              "this model to the U-Net subject_mask_training_models view")
    sam3 = _mapping(document, "sam3", label="manifest")
    _only(sam3, frozenset({"commit", "local_patch_sha256"}), frozenset({"commit", "local_patch_sha256"}),
          label="manifest 'sam3'")
    commit = _text(sam3, "commit", label="manifest 'sam3'")
    if not _GIT_COMMIT.fullmatch(commit):
        _fail("manifest 'sam3' 'commit' must be a full 40-character lowercase git commit")
    environment = _mapping(document, "environment", label="manifest")
    env_keys = frozenset({"identity_path", "identity_sha256", "python", "pythonpath"})
    _only(environment, env_keys, env_keys, label="manifest 'environment'")
    env = {
        "identity_path": str(_abs_path(environment, "identity_path", label="manifest 'environment'")),
        "identity_sha256": _sha(environment, "identity_sha256", label="manifest 'environment'"),
        "python": str(_abs_path(environment, "python", label="manifest 'environment'")),
        "pythonpath": str(_abs_path(environment, "pythonpath", label="manifest 'environment'")),
    }
    recipe_id = _text(document, "prompt_recipe_id", label="manifest")
    try:
        prompt_recipe(recipe_id)
    except UnknownPromptRecipe as exc:
        _fail(f"manifest: {exc}")
    method = _text(document, "eye_assignment_method", label="manifest")
    if method != EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD:
        _fail(f"manifest 'eye_assignment_method' must be "
              f"{EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD!r}; got {method!r}")
    held_out = document["held_out_recordings"]
    if (not isinstance(held_out, list) or not held_out
            or not all(isinstance(item, str) and item for item in held_out)
            or len(set(held_out)) != len(held_out)):
        _fail("manifest 'held_out_recordings' must be a non-empty list of distinct recording names")
    raw_inputs = document["inputs"]
    if not isinstance(raw_inputs, list) or not raw_inputs:
        _fail("manifest 'inputs' must be a non-empty list")
    declared = tuple(_input_decl(item, index) for index, item in enumerate(raw_inputs))
    keys = [(item.role, item.input_key) for item in declared]
    if len(set(keys)) != len(keys):
        _fail("manifest 'inputs' names one (role, input_key) twice")
    training_set = None
    if "training_set" in document:
        raw_set = _mapping(document, "training_set", label="manifest")
        set_keys = frozenset({"name", "dataset_ids"})
        _only(raw_set, set_keys, set_keys, label="manifest 'training_set'")
        set_ids = raw_set["dataset_ids"]
        if (not isinstance(set_ids, list) or not set_ids
                or not all(isinstance(item, str) and item for item in set_ids)
                or len(set(set_ids)) != len(set_ids)):
            _fail("manifest 'training_set' 'dataset_ids' must be a non-empty list of distinct dataset ids")
        training_set = {"name": _text(raw_set, "name", label="manifest 'training_set'"),
                        "dataset_ids": sorted(set_ids)}
    return RegistrationManifest(
        run_id=run_id,
        set_id=set_id,
        status=status,
        model=_file_ref(document, "model"),
        base_weights=_file_ref(document, "base_weights"),
        trainer_config=_file_ref(document, "trainer_config"),
        metrics=_file_ref(document, "metrics") if "metrics" in document else None,
        final_metrics=dict(final_metrics),
        sam3_commit=commit,
        sam3_local_patch_sha256=_sha(sam3, "local_patch_sha256", label="manifest 'sam3'"),
        environment=env,
        prompt_recipe_id=recipe_id,
        eye_assignment_method=method,
        held_out_recordings=tuple(held_out),
        trained_on_crops=_crops(document["trained_on_crops"]),
        training_lineage=_lineage(document["training_lineage"]),
        inputs=declared,
        training_set=training_set,
    )


# --------------------------------------------------------------------------
# the plan (reads files and the registry, writes nothing)


@dataclass(frozen=True)
class RegistrationPlan:
    manifest: RegistrationManifest
    manifest_path: Optional[str]
    manifest_sha256: str
    recorded_by: str
    recorded_utc: str
    set_dataset_ids: tuple[str, ...]
    promotable: bool
    not_promotable_because: tuple[str, ...]
    training_run_row: Mapping[str, Any]
    input_rows: tuple[inputs.TrainingRunInput, ...]
    training_model_row: Mapping[str, Any]
    file_checks: Mapping[str, Any] = field(default_factory=dict)
    # The ``training_sets`` row to insert with the model, or None when the set
    # is already registered (with exactly these dataset ids).
    training_set_row: Optional[Mapping[str, Any]] = None

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.manifest.run_id,
            "set_id": self.manifest.set_id,
            "status": self.manifest.status,
            "promotable": self.promotable,
            "not_promotable_because": list(self.not_promotable_because),
            "training_sets": dict(self.training_set_row) if self.training_set_row is not None else None,
            "training_runs": dict(self.training_run_row),
            "training_run_inputs": [item.as_row() for item in self.input_rows],
            "training_models": dict(self.training_model_row),
            "file_checks": dict(self.file_checks),
        }


def _check_file(ref: FileRef, *, label: str) -> dict[str, Any]:
    if not ref.path.is_file():
        _fail(f"{label} is not a file: {ref.path}")
    actual, size = sha256_file(ref.path)
    if actual != ref.sha256:
        _fail(f"{label} {ref.path} has sha256 {actual}; the manifest says {ref.sha256}")
    return {"path": str(ref.path), "sha256": actual, "byte_count": size}


def _digest_of(path: Path) -> dict[str, Any]:
    """Content digest of a file or folder now. Never used for a per-recording training store."""

    from fisheye.shared.zarr.benchmark_fixture import inventory_tree

    if path.is_file():
        sha, size = sha256_file(path)
        return {"digest_schema_id": inputs.FILE_DIGEST_SCHEMA_ID, "tree_sha256": sha,
                "file_count": 1, "byte_count": size}
    if path.is_dir():
        try:
            inventory = inventory_tree(path)
        except ValueError as exc:  # a symlink, whose target the digest would not cover
            _fail(f"{path} cannot be digested: {exc}")
        return {"digest_schema_id": TREE_DIGEST_SCHEMA_ID, "tree_sha256": inventory.tree_sha256,
                "file_count": inventory.file_count, "byte_count": inventory.apparent_bytes}
    _fail(f"present input does not exist: {path}")
    raise AssertionError  # unreachable


def _locator_digest(path: Path) -> dict[str, Any]:
    """The no-content digest of an input whose training-time digest was never recorded."""

    from .recording_identity_authority import canonical_dataset_path_hash

    if not path.exists():
        _fail(f"present input does not exist: {path}")
    return {"digest_schema_id": inputs.LOCATOR_ONLY_DIGEST_SCHEMA_ID,
            "tree_sha256": canonical_dataset_path_hash(path), "file_count": 0, "byte_count": 0}


def merged_export_lineage(path: Path) -> dict[str, Any]:
    """What a merged subject-mask training export records about its sources. Reads the export only.

    ``export_subject_mask_training_zarr`` records each source's dataset id
    (``source_index/source_dataset_id``), path, refined run and crop run. A
    promotable merged input also needs
    ``training_export.source_training_selection_digests``: one
    ``palette.training_selection_sha256.v2`` record per source, written by the
    export with ``record_source_selection``. Also returned: each source's row
    count and which sources the export holds wholly in its ``test`` split.
    """

    from fisheye.shared.zarr_helpers import open_zarr_group_direct

    try:
        root = open_zarr_group_direct(path, mode="r")
    except Exception as exc:  # noqa: BLE001 - any unreadable export is refused the same way
        _fail(f"merged training export cannot be read: {path}: {exc}")
    export = root.attrs.get("training_export")
    if not isinstance(export, Mapping) or export.get("tool") != MERGED_EXPORT_TOOL:
        _fail(f"{path} is not a merged export written by {MERGED_EXPORT_TOOL}")
    if "source_index" not in root or "source_dataset_id" not in root["source_index"]:
        _fail(f"{path} has no source_index/source_dataset_id")
    ids = [value.decode("utf-8") if isinstance(value, bytes) else str(value)
           for value in root["source_index"]["source_dataset_id"][:].tolist()]
    import numpy as np

    index = (np.asarray(root["source_index"]["source_dataset_idx"][:], dtype=np.int64)
             if "source_dataset_idx" in root["source_index"] else np.zeros((0,), dtype=np.int64))
    split_rows: dict[str, list[int]] = {}
    for name in ("train", "val", "test"):
        key = f"{name}_indices"
        split_rows[name] = ([int(v) for v in np.asarray(root["splits"][key][:]).reshape(-1).tolist()]
                            if "splits" in root and key in root["splits"] else [])
    every = [row for rows in split_rows.values() for row in rows]
    # The splits must partition the rows: a row in test that is also in train is trained on.
    splits_partition_rows = len(every) == len(set(every)) == int(index.shape[0]) and set(every) == set(
        range(int(index.shape[0])))
    test_rows = set(split_rows["test"])
    row_counts = [int(np.sum(index == position)) for position in range(len(ids))]
    # A dataset is test-only when every source position carrying its id has all its rows in test.
    positions: dict[str, list[int]] = {}
    for position, dataset_id in enumerate(ids):
        positions.setdefault(dataset_id, []).append(position)
    test_only = [
        dataset_id for dataset_id, held in positions.items()
        if splits_partition_rows and all(
            row_counts[position] > 0
            and set(int(v) for v in np.nonzero(index == position)[0].tolist()) <= test_rows
            for position in held)
    ]
    split = export.get("split") if isinstance(export.get("split"), Mapping) else {}
    split_sets = {name: set(rows) for name, rows in split_rows.items()}
    local_splits: list[dict[str, list[int]]] = []
    for position in range(len(ids)):
        held = [int(v) for v in np.nonzero(index == position)[0].tolist()]
        offset = held[0] if held else 0
        entry = {name: [row - offset for row in held if row in split_sets[name]] for name in ("train", "val", "test")}
        local_splits.append({name: rows for name, rows in entry.items() if rows})
    # The stored splits must be the ones the receipt digested ...
    records = export.get(MERGED_SOURCE_DIGESTS_KEY)
    splits_match_records = None
    if isinstance(records, list):
        splits_match_records = len(records) == len(ids) and all(
            isinstance(record, Mapping) and isinstance(record.get("coverage"), Mapping)
            and len(record["coverage"].get("runs") or []) == 1
            and record["coverage"]["runs"][0].get("splits") == local_splits[position]
            for position, record in enumerate(records))
    # ... and, for a split by recording, the ones its rule gives.
    splits_match_strategy = None
    if split.get("strategy") == "by_recording":
        from fisheye.utils.export_subject_mask_training_zarr import recording_of_store

        names = list(split.get("source_splits") or [])
        recordings = list(split.get("source_recordings") or [])
        paths = list(export.get("source_zarr_paths") or [])
        test_names = set(split.get("test_recordings") or [])
        val_names = set(split.get("val_recordings") or [])
        splits_match_strategy = len(names) == len(recordings) == len(paths) == len(ids)
        for position in range(len(ids)) if splits_match_strategy else ():
            try:
                by_rule = recording_of_store(Path(paths[position]))
            except ValueError:
                splits_match_strategy = False
                break
            expected = "test" if by_rule in test_names else "val" if by_rule in val_names else "train"
            if (by_rule != recordings[position] or names[position] != expected
                    or set(local_splits[position]) != {expected}):
                splits_match_strategy = False
                break
    if split.get("strategy") == "by_recording" and splits_match_strategy is not True:
        test_only = []
    return {
        "export_tool": export.get("tool"),
        "export_created_at_utc": export.get("created_at_utc"),
        "source_dataset_ids": ids,
        "source_zarr_paths": list(export.get("source_zarr_paths") or []),
        "source_subject_mask_runs": list(export.get("source_subject_mask_runs") or []),
        "source_crop_runs": list(export.get("source_crop_runs") or []),
        "label_schema_id": export.get("label_schema_id"),
        "source_row_counts": row_counts,
        "source_stage_groups": list(export.get("source_stage_groups") or []),
        "splits_partition_rows": splits_partition_rows,
        "splits_match_records": splits_match_records,
        "splits_match_strategy": splits_match_strategy,
        "split_strategy": split.get("strategy"),
        "split_test_recordings": list(split.get("test_recordings") or []),
        # Sources the export holds wholly in test; only meaningful for a by-recording split.
        "test_only_source_dataset_ids": test_only if split.get("strategy") == "by_recording" else [],
        "selection_receipt": export.get("selection_receipt"),
        MERGED_SOURCE_DIGESTS_KEY: export.get(MERGED_SOURCE_DIGESTS_KEY),
    }


def _verify_store_digest(item: InputDecl) -> dict[str, Any]:
    """Check a training store's claimed digest against the export receipt it came from.

    Refuses a missing or altered receipt, or one that does not hold this
    dataset's digest and coverage. Then recomputes the selection on the store
    as it is now and records whether it is unchanged; a change is recorded,
    never refused (the receipt's digest stays the training-time claim).
    """

    from fisheye.shared.training_selection_digest import (
        TrainingSelectionDigestError,
        receipt_selection,
        training_selection_digest,
        validate_selection_receipt,
    )

    label = f"input {item.role}/{item.input_key}"
    reference = item.evidence.get("export_receipt")
    if (not isinstance(reference, Mapping) or set(reference) != {"path", "sha256"}
            or not isinstance(reference["path"], str) or not Path(reference["path"]).is_absolute()
            or not _SHA256.fullmatch(str(reference["sha256"]))):
        _fail(f"{label}: a training-time digest needs evidence.export_receipt {{path, sha256}}, "
              "the export receipt it was recorded in")
    receipt_path = Path(reference["path"])
    if not receipt_path.is_file():
        _fail(f"{label}: export receipt is missing: {receipt_path}")
    actual, _size = sha256_file(receipt_path)
    if actual != reference["sha256"]:
        _fail(f"{label}: export receipt {receipt_path} has sha256 {actual}, not {reference['sha256']}")
    try:
        receipt = validate_selection_receipt(json.loads(receipt_path.read_text(encoding="utf-8")))
    except (ValueError, TrainingSelectionDigestError) as exc:
        _fail(f"{label}: export receipt {receipt_path} is not valid: {exc}")
    selection = receipt_selection(receipt, item.input_key)
    if selection is None:
        _fail(f"{label}: export receipt {receipt_path} holds no selection for dataset {item.input_key!r}")
    claimed = {key: item.recorded_digest[key] for key in ("digest_schema_id", "tree_sha256", "file_count", "byte_count")}
    if {key: selection[key] for key in claimed} != claimed:
        _fail(f"{label}: the manifest's digest is not the one export receipt {receipt_path} recorded")
    recorded_runs = [{"refined_run": run.get("refined_run"), "rows": sorted(run.get("rows") or [])}
                     for run in selection["coverage"].get("runs") or []]
    declared_runs = [{"refined_run": run["refined_run"], "rows": sorted(run["rows"])}
                     for run in (item.coverage or {}).get("runs") or []]
    if recorded_runs != declared_runs:
        _fail(f"{label}: the manifest's coverage is not the one export receipt {receipt_path} recorded")
    result: dict[str, Any] = {
        "export_receipt": {"path": str(receipt_path), "sha256": actual, "schema": receipt["schema"],
                           "export_tool": receipt["export_tool"],
                           "created_at_utc": receipt["created_at_utc"]},
        "export_receipt_verified": True,
        "receipt_coverage": dict(selection["coverage"]),
    }
    coverage = selection["coverage"]
    recorded = [
        {"refined_run": run.get("refined_run"), "rows": list(run.get("rows") or []),
         **({"splits": run["splits"]} if "splits" in run else {})}
        for run in coverage.get("runs") or []
    ]
    try:
        now = training_selection_digest(
            item.current_path, dataset_id=item.input_key, runs=recorded,
            target_label_schema_id=str(coverage.get("target_label_schema_id") or ""),
        )
        result["selection_unchanged_since_export"] = now["tree_sha256"] == claimed["tree_sha256"]
        result["selection_digest_now"] = now["tree_sha256"]
    except (TrainingSelectionDigestError, OSError, KeyError) as exc:
        result["selection_unchanged_since_export"] = False
        result["selection_recompute_error"] = str(exc)
    return result


def _verify_merged_digest(item: InputDecl) -> dict[str, Any]:
    """A merged export does not change once written: re-hash it and require the recorded digest."""

    digest = _digest_of(item.current_path)
    if dict(item.recorded_digest) != digest:
        _fail(f"merged export {item.input_key!r} at {item.current_path} has digest {digest}; the manifest "
              f"recorded {dict(item.recorded_digest)}")
    return {"content_verified_at_registration": True}


SOURCE_SELECTION_CHECK_KEY = "source_selection_check"
COCO_CONVERSION_KEY = "coco_conversion"


def _check_coco_conversion(path: Path) -> dict[str, Any]:
    """Whether a ``training_data_export`` is a COCO conversion whose data still matches its manifest."""

    from fisheye.training.subject_mask_training_zarr_to_coco import (
        CocoConversionError,
        verify_subject_mask_coco_conversion,
    )

    if not path.is_dir():
        return {"verified": False, "problem": "not a folder"}
    try:
        result = verify_subject_mask_coco_conversion(path)
    except (CocoConversionError, OSError, KeyError, TypeError, ValueError) as exc:
        return {"verified": False, "problem": str(exc)}
    return {"verified": True, "export_tree_sha256": result["export_tree_sha256"],
            "output_tree_digest": result["output_tree_digest"]}


def _check_merged_source_selections(conn: sqlite3.Connection, export_path: Path,
                                    lineage: Mapping[str, Any]) -> dict[str, Any]:
    """Check an export's recorded per-source digests and contents; record, never refuse.

    Checked, each a problem when it fails:

    - the records equal the receipt inside the export (its sha256 as the
      export recorded it), and the receipt's ``export_tool`` is the export;
    - the records name the export's sources in order, each covering every row
      the export holds for it, of the run and crop run the export read, for
      the export's label schema, with every available component approved;
    - the export's splits partition its rows;
    - every source is a registered per-recording store now; its selection is
      recomputed there (``unchanged_since_export``), and the export's crop
      images, masks and target validity are compared with that store row by
      row (``content``).

    ``verified`` and every ``unchanged_since_export`` must hold for promotion,
    and promotion requires each source to be registered at the same path then.
    """

    from fisheye.shared.training_selection_digest import (
        SELECTION_RECEIPT_FILENAME,
        TrainingSelectionDigestError,
        training_selection_digest,
        validate_selection_receipt,
    )
    from fisheye.shared.zarr_helpers import open_zarr_group_direct

    records = lineage.get(MERGED_SOURCE_DIGESTS_KEY)
    if not isinstance(records, list):
        return {"verified": False, "problems": ["the export records no per-source digests"], "sources": []}
    problems: list[str] = []
    reference = lineage.get("selection_receipt")
    receipt_path = export_path / SELECTION_RECEIPT_FILENAME
    if (not isinstance(reference, Mapping) or reference.get("path") != SELECTION_RECEIPT_FILENAME
            or not receipt_path.is_file()):
        problems.append(f"the export has no {SELECTION_RECEIPT_FILENAME} recorded in training_export.selection_receipt")
    else:
        actual, _size = sha256_file(receipt_path)
        if actual != reference.get("sha256"):
            problems.append(f"{SELECTION_RECEIPT_FILENAME} has sha256 {actual}, not the export's record")
        else:
            try:
                receipt = validate_selection_receipt(json.loads(receipt_path.read_text(encoding="utf-8")))
            except (ValueError, TrainingSelectionDigestError) as exc:
                problems.append(f"{SELECTION_RECEIPT_FILENAME} is not valid: {exc}")
            else:
                if receipt["export_tool"] != MERGED_EXPORT_TOOL:
                    problems.append(f"{SELECTION_RECEIPT_FILENAME} was written by {receipt['export_tool']!r}, "
                                    f"not {MERGED_EXPORT_TOOL}")
                if _canonical_json(receipt["selections"]) != _canonical_json(records):
                    problems.append(f"training_export.{MERGED_SOURCE_DIGESTS_KEY} differs from the receipt")
    if lineage.get("splits_partition_rows") is not True:
        problems.append("the export's train/val/test splits do not partition its rows")
    if lineage.get("splits_match_records") is not True:
        problems.append("the export's stored splits differ from the splits its per-source digests cover")
    if lineage.get("split_strategy") == "by_recording" and lineage.get("splits_match_strategy") is not True:
        problems.append("the export's stored splits are not what its split by recording gives")
    ids = list(lineage.get("source_dataset_ids") or [])
    runs = list(lineage.get("source_subject_mask_runs") or [])
    crops = list(lineage.get("source_crop_runs") or [])
    counts = list(lineage.get("source_row_counts") or [])
    if set(lineage.get("source_stage_groups") or []) != {"refined_subject_masks_runs"}:
        problems.append("the export's sources are not all refined_subject_masks_runs runs")
    if [entry.get("dataset_id") if isinstance(entry, Mapping) else None for entry in records] != ids:
        problems.append("the per-source digests do not name the export's sources in order")
    sources: list[dict[str, Any]] = []
    for position, entry in enumerate(records):
        if not isinstance(entry, Mapping) or not isinstance(entry.get("coverage"), Mapping):
            problems.append(f"per-source digest {position} has no coverage")
            continue
        dataset_id = str(entry.get("dataset_id"))
        label = f"source {dataset_id!r}"
        coverage = entry["coverage"]
        covered = coverage.get("runs") or []
        expected_run = runs[position] if position < len(runs) else None
        expected_rows = list(range(counts[position])) if position < len(counts) else None
        if (len(covered) != 1 or covered[0].get("refined_run") != expected_run
                or covered[0].get("rows") != expected_rows):
            problems.append(f"{label}: the digest does not cover the export's rows (every row of {expected_run!r})")
        elif covered[0].get("source_crop_run") != (crops[position] if position < len(crops) else None):
            problems.append(f"{label}: the digest covers crop run {covered[0].get('source_crop_run')!r}; the export "
                            f"read {crops[position] if position < len(crops) else None!r}")
        if coverage.get("target_label_schema_id") != lineage.get("label_schema_id"):
            problems.append(f"{label}: the digest is for another label schema")
        store = per_recording_store(conn, dataset_id)
        result: dict[str, Any] = {"dataset_id": dataset_id, "registered_at_registration": store is not None}
        if store is None:
            problems.append(f"{label} is not a registered per-recording store at registration")
            result["unchanged_since_export"] = False
            sources.append(result)
            continue
        path = Path(store["zarr_path"])
        result["store_path"] = str(path.resolve())
        try:
            now = training_selection_digest(
                path, dataset_id=dataset_id,
                runs=[{key: run[key] for key in ("refined_run", "rows", "splits") if key in run} for run in covered],
                target_label_schema_id=str(coverage.get("target_label_schema_id") or ""),
            )
            result["unchanged_since_export"] = now["tree_sha256"] == entry.get("tree_sha256")
            result["selection_digest_now"] = now["tree_sha256"]
        except (TrainingSelectionDigestError, OSError, KeyError, ValueError) as exc:
            result["unchanged_since_export"] = False
            result["selection_recompute_error"] = str(exc)
        if len(covered) == 1:
            try:
                group = open_zarr_group_direct(path, mode="r")["refined_subject_masks_runs"][str(expected_run)]
                labels = [str(v) for v in group.attrs.get("mask_labels") or []]
                available = [bool(v) for v in group["available_channels"][:].tolist()]
                states = covered[0].get("review_states") or {}
                unapproved = [name for name, on in zip(labels, available) if on and states.get(name) != "approved"]
                if unapproved:
                    problems.append(f"{label}: the receipt records {unapproved} as not approved at export")
            except (KeyError, OSError, ValueError) as exc:
                problems.append(f"{label}: its run cannot be read to check review states: {exc}")
        sources.append(result)
    content: dict[str, Any] = {"compared": False}
    if not problems and len(sources) == len(ids):
        from fisheye.utils.export_subject_mask_training_zarr import compare_export_with_sources

        content = {"compared": True, **compare_export_with_sources(
            export_path, [Path(item["store_path"]) for item in sources])}
        problems.extend(content["problems"])
    return {"verified": not problems, "problems": problems, "sources": sources, "content": content}


def _trained_dataset_ids(set_ids: Sequence[str], rows: Sequence[inputs.TrainingRunInput]) -> list[str]:
    """The set's dataset ids less the sources that verified merged exports hold only in test.

    A source is left out only when every merged input that names it is a
    content-verified export split by recording whose splits partition its
    rows and that holds every row of every source carrying that dataset id in
    ``test``, and it is not also a ``training_store`` input. Its recording
    identity still counts: see :func:`_held_out_conflicts`.
    """

    direct = {item.input_key for item in rows if item.role == inputs.ROLE_TRAINING_STORE}
    named: dict[str, bool] = {}
    for item in rows:
        if item.role != inputs.ROLE_MERGED_TRAINING_ZARR:
            continue
        evidence = _evidence(item)
        lineage = evidence.get("lineage") if isinstance(evidence.get("lineage"), Mapping) else {}
        verified = (evidence.get("digest_basis") == DIGEST_BASIS_TRAINING_TIME
                    and evidence.get("content_verified_at_registration") is True
                    and lineage.get("split_strategy") == "by_recording"
                    and lineage.get("splits_partition_rows") is True
                    and lineage.get("splits_match_strategy") is True)
        test_only = set(lineage.get("test_only_source_dataset_ids") or []) if verified else set()
        for source in lineage.get("source_dataset_ids") or []:
            named[source] = named.get(source, True) and source in test_only
    held_out_only = {source for source, only in named.items() if only} - direct
    return [dataset_id for dataset_id in set_ids if dataset_id not in held_out_only]


def _recording_names(conn: sqlite3.Connection, dataset_id: str, extra_paths: Sequence[str] = ()) -> set[str]:
    """Every name a dataset's recording goes by: its registry recording_id and its folder by path rule."""

    names: set[str] = set()
    paths = list(extra_paths)
    row = conn.execute("SELECT recording_id, zarr_path FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
    if row is not None:
        if row[0]:
            names.add(str(row[0]))
        if row[1]:
            paths.append(str(row[1]))
    for path in paths:
        if Path(path).parent.name == "zarr":
            names.add(Path(path).parent.parent.name)
    return names


def _held_out_conflicts(conn: sqlite3.Connection, set_ids: Sequence[str], trained_ids: Sequence[str],
                        held_out: Sequence[str],
                        export_paths: Optional[Mapping[str, Sequence[str]]] = None) -> list[str]:
    """Held-out recordings that are the recording behind a trained dataset.

    A held-out name stands for every recording identity (registry
    ``recording_id`` and folder by path rule) of every registered dataset, in
    the training set or not, that goes by that name, and of the set's
    datasets by the paths their export recorded; a trained dataset sharing
    any of those identities is a conflict. So a recording is held out only if
    no dataset with its identity is trained.
    """

    export_paths = export_paths or {}
    held = set(held_out)
    identities = set(held)
    for dataset_id, recording_id, zarr_path in conn.execute("SELECT dataset_id, recording_id, zarr_path FROM datasets"):
        names = {str(recording_id)} if recording_id else set()
        for path in [zarr_path, *export_paths.get(str(dataset_id), ())]:
            if path and Path(path).parent.name == "zarr":
                names.add(Path(path).parent.parent.name)
        if names & held:
            identities |= names
    for dataset_id in set_ids:
        names = _recording_names(conn, dataset_id, export_paths.get(dataset_id, ()))
        if names & held:
            identities |= names
    conflicts: list[str] = []
    for dataset_id in trained_ids:
        shared = _recording_names(conn, dataset_id, export_paths.get(dataset_id, ())) & identities
        conflicts += [f"{name} (dataset {dataset_id})" for name in sorted(shared)]
    return conflicts


def _set_dataset_ids(conn: sqlite3.Connection, set_id: str) -> tuple[str, ...]:
    row = conn.execute(
        "SELECT task_type, dataset_ids_json FROM training_sets WHERE set_id = ?", (set_id,)
    ).fetchone()
    if row is None:
        _fail(f"training set {set_id!r} is not registered; register it (task type "
              f"{TASK_TYPE!r}) before the model")
    if row[0] != TASK_TYPE:
        _fail(f"training set {set_id!r} has task type {row[0]!r}, not {TASK_TYPE!r}")
    try:
        ids = json.loads(row[1] or "[]")
    except ValueError:
        ids = None
    if not isinstance(ids, list) or not ids or not all(isinstance(item, str) and item for item in ids):
        _fail(f"training set {set_id!r} names no dataset ids")
    if len(set(ids)) != len(ids):
        _fail(f"training set {set_id!r} names a dataset id twice")
    return tuple(sorted(ids))


def per_recording_store(conn: sqlite3.Connection, dataset_id: str) -> Optional[dict[str, Any]]:
    """The registered per-recording store ``dataset_id``, or None when it is not one."""

    row = conn.execute(
        "SELECT dataset_id, zarr_path, artifact_kind, zarr_use, status FROM datasets WHERE dataset_id = ?",
        (dataset_id,),
    ).fetchone()
    if row is None:
        return None
    dataset_id, zarr_path, kind, use, status = row
    if (kind, use) not in PER_RECORDING_STORE_KINDS or (status or "") == "missing" or not zarr_path:
        return None
    return {"dataset_id": dataset_id, "zarr_path": zarr_path, "artifact_kind": kind, "zarr_use": use}


def registered_per_recording_store(
    conn: sqlite3.Connection, *, path: Optional[Path], dataset_id: Optional[str]
) -> dict[str, Any]:
    """The one registered per-recording store at ``path`` (or with ``dataset_id``). Reads only.

    By path, exactly one ``datasets`` row must have that canonical path hash or
    that ``zarr_path``; the dataset must be a registered per-recording store
    (:func:`per_recording_store`) registered at ``path``. Refuses otherwise.
    Shared by the seed sealing command and the training export's
    ``--record-source-selection``; neither ever calls ``Registry.scan_zarr``.
    """

    from .recording_identity_authority import canonical_dataset_path_hash

    if dataset_id is None:
        rows = conn.execute(
            "SELECT dataset_id FROM datasets WHERE path_hash = ? OR zarr_path = ? ORDER BY dataset_id",
            (canonical_dataset_path_hash(path), str(path)),
        ).fetchall()
        if len(rows) != 1:
            _fail(f"{path} is registered as {len(rows)} datasets; it must be exactly one")
        dataset_id = str(rows[0][0])
    store = per_recording_store(conn, dataset_id)
    if store is None:
        _fail(f"dataset {dataset_id!r} is not a registered per-recording training store")
    resolved = Path(store["zarr_path"]).expanduser().resolve()
    if path is not None and resolved != path:
        _fail(f"dataset {dataset_id!r} is registered at {resolved}, not {path}")
    return {"dataset_id": dataset_id, "path": resolved}


def _require_unregistered(conn: sqlite3.Connection, run_id: str) -> None:
    for table in ("training_runs", "training_models", inputs.TABLE):
        if conn.execute(f"SELECT 1 FROM {table} WHERE run_id = ? LIMIT 1", (run_id,)).fetchone():
            _fail(f"run {run_id!r} is already in {table}; a registered model does not change")


def _evidence(item: inputs.TrainingRunInput) -> Mapping[str, Any]:
    return item.evidence if isinstance(item.evidence, Mapping) else {}


def _promotability(
    conn: sqlite3.Connection, rows: Sequence[inputs.TrainingRunInput]
) -> tuple[bool, list[str]]:
    """Whether every trained input is a registered per-recording store with a training-time digest.

    Checks registry facts and recorded digests only; it re-hashes nothing.
    """

    reasons: list[str] = []
    # Merged inputs named by a declared, verified COCO conversion of this registration.
    converted = {
        _evidence(item)[COCO_CONVERSION_KEY].get("names_merged_input")
        for item in rows
        if item.role == inputs.ROLE_TRAINING_DATA_EXPORT and item.presence == inputs.PRESENT
        and isinstance(_evidence(item).get(COCO_CONVERSION_KEY), Mapping)
        and _evidence(item)[COCO_CONVERSION_KEY].get("verified") is True
    }
    for item in rows:
        evidence = _evidence(item)
        training_time = evidence.get("digest_basis") == DIGEST_BASIS_TRAINING_TIME
        if item.role == inputs.ROLE_BASE_WEIGHTS:
            continue
        if item.role == inputs.ROLE_TRAINING_DATA_EXPORT:
            # Every training_data_export blocks promotion, a verified COCO
            # conversion included: nothing yet compares its content with the export.
            conversion = evidence.get(COCO_CONVERSION_KEY)
            if isinstance(conversion, Mapping) and conversion.get("verified") is True:
                reasons.append(f"{item.role}/{item.input_key} is the COCO conversion of merged export "
                               f"{conversion.get('names_merged_input')!r}: a model trained through the conversion "
                               "cannot be promoted yet (its content is not compared with the export)")
            else:
                reasons.append(f"{item.role}/{item.input_key} is not a registered per-recording store")
            continue
        if item.presence != inputs.PRESENT:
            reasons.append(f"{item.role}/{item.input_key} is recorded absent")
            continue
        if item.role == inputs.ROLE_TRAINING_STORE:
            store = per_recording_store(conn, item.input_key)
            if store is None:
                reasons.append(f"dataset {item.input_key!r} is not a registered per-recording store")
            elif Path(item.current_path or "").resolve() != Path(store["zarr_path"]).resolve():
                reasons.append(f"dataset {item.input_key!r} is registered at {store['zarr_path']}, "
                               f"not the input's {item.current_path}")
            if (item.digest_schema_id != TRAINING_SELECTION_DIGEST_SCHEMA_ID or not training_time
                    or evidence.get("export_receipt_verified") is not True):
                reasons.append(f"dataset {item.input_key!r} has no training-time digest "
                               f"({TRAINING_SELECTION_DIGEST_SCHEMA_ID} verified against its export receipt)")
            elif evidence.get("export_receipt_bound_to_registered_export") is not True:
                reasons.append(f"dataset {item.input_key!r}: {STORE_RECEIPT_NOT_EXPORT_BOUND}")
            continue
        # merged_training_zarr: the export is the trained input, its sources are lineage.
        # Rule (i): a promptable model is trained from the COCO conversion of its
        # merged export, so the conversion must be declared; rule (ii) above makes
        # that declaration block promotion. Together: no promptable model is
        # promotable in this version (NO_PROMOTION_YET).
        if item.input_key not in converted:
            reasons.append(f"merged export {item.input_key!r}: no declared, verified COCO conversion "
                           f"({inputs.ROLE_TRAINING_DATA_EXPORT} input) names it by tree digest; a model trained "
                           "through the conversion must record it")
        merged = conn.execute("SELECT artifact_kind, zarr_path FROM datasets WHERE dataset_id = ?",
                              (item.input_key,)).fetchone()
        if merged is None or merged[0] != "derived_training_merge":
            reasons.append(f"merged export {item.input_key!r} is not a registered derived_training_merge dataset")
        elif Path(merged[1]).resolve() != Path(item.current_path or "").resolve():
            reasons.append(f"merged export {item.input_key!r} is registered at {merged[1]}, not {item.current_path}")
        if (item.digest_schema_id != TREE_DIGEST_SCHEMA_ID or not training_time
                or evidence.get("content_verified_at_registration") is not True):
            reasons.append(f"merged export {item.input_key!r} has no digest recorded at export and "
                           "verified at registration")
        lineage = evidence.get("lineage") if isinstance(evidence.get("lineage"), Mapping) else {}
        sources = list(lineage.get("source_dataset_ids") or [])
        for source in sources:
            if per_recording_store(conn, source) is None:
                reasons.append(f"merged export {item.input_key!r} source {source!r} is not a registered "
                               "per-recording store")
        check = evidence.get(SOURCE_SELECTION_CHECK_KEY)
        if isinstance(lineage.get(MERGED_SOURCE_DIGESTS_KEY), list):
            if not isinstance(check, Mapping) or check.get("verified") is not True:
                problems = list(check.get("problems") or []) if isinstance(check, Mapping) else []
                reasons.append(f"merged export {item.input_key!r}: its per-source digests were not verified at "
                               "registration" + (f" ({'; '.join(problems)})" if problems else ""))
            for source in (check.get("sources") or []) if isinstance(check, Mapping) else []:
                if source.get("unchanged_since_export") is not True:
                    reasons.append(f"merged export {item.input_key!r} source {source.get('dataset_id')!r}: its "
                                   "training selection changed since export (digest mismatch)")
                store = per_recording_store(conn, str(source.get("dataset_id")))
                if store is None or not source.get("store_path") or (
                        str(Path(store["zarr_path"]).resolve()) != source.get("store_path")):
                    reasons.append(f"merged export {item.input_key!r} source {source.get('dataset_id')!r} is not "
                                   "registered at the path whose selection registration verified")
        digests = lineage.get(MERGED_SOURCE_DIGESTS_KEY)
        if not isinstance(digests, list):
            reasons.append(f"merged export {item.input_key!r} records no per-source training-time digests "
                           f"(training_export.{MERGED_SOURCE_DIGESTS_KEY}: one "
                           f"{TRAINING_SELECTION_DIGEST_SCHEMA_ID} record per source)")
        else:
            by_source = {entry.get("dataset_id"): entry for entry in digests if isinstance(entry, Mapping)}
            for source in sources:
                entry = by_source.get(source) or {}
                if (entry.get("digest_schema_id") != TRAINING_SELECTION_DIGEST_SCHEMA_ID
                        or not _SHA256.fullmatch(str(entry.get("tree_sha256") or ""))):
                    reasons.append(f"merged export {item.input_key!r} records no "
                                   f"{TRAINING_SELECTION_DIGEST_SCHEMA_ID} digest for source {source!r}")
    return not reasons, reasons


def _environment_identity_claims(identity_path: Path, manifest: RegistrationManifest) -> dict[str, Any]:
    """Refuse an identity file that names a different SAM 3 commit or patch."""

    try:
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"read": False}
    if not isinstance(identity, Mapping):
        return {"read": False}
    for key, expected in (("commit", manifest.sam3_commit),
                          ("local_patch_sha256", manifest.sam3_local_patch_sha256)):
        if key in identity and identity[key] != expected:
            _fail(f"environment identity {identity_path} names {key} {identity[key]!r}; "
                  f"the manifest says {expected!r}")
    return {"read": True, "schema": identity.get("schema"),
            "checked": sorted(key for key in ("commit", "local_patch_sha256") if key in identity)}


def _set_is_registered(conn: sqlite3.Connection, set_id: str) -> bool:
    return conn.execute("SELECT 1 FROM training_sets WHERE set_id = ?", (set_id,)).fetchone() is not None


def _planned_set(
    conn: sqlite3.Connection, manifest: RegistrationManifest, *, manifest_sha256: str,
    recorded_by: str, recorded_utc: str,
) -> tuple[tuple[str, ...], Optional[dict[str, Any]]]:
    """The set's dataset ids, and the ``training_sets`` row to insert when the set is new.

    Without ``training_set`` in the manifest the set must be registered
    already. With it, a set that is not registered is planned for insertion
    with the model; one that is registered must have this task type and
    exactly these dataset ids, and is left as it is.
    """

    declared = manifest.training_set
    if declared is None or _set_is_registered(conn, manifest.set_id):
        ids = _set_dataset_ids(conn, manifest.set_id)
        if declared is not None and list(ids) != list(declared["dataset_ids"]):
            _fail(f"training set {manifest.set_id!r} is registered with other dataset ids than the "
                  "manifest's 'training_set'; a set's dataset ids do not change")
        return ids, None
    ids = tuple(declared["dataset_ids"])
    row = {
        "set_id": manifest.set_id,
        "name": declared["name"],
        "task_type": TASK_TYPE,
        "query_filter": None,
        # The form Registry.upsert_training_set writes.
        "dataset_ids_json": json.dumps(list(ids), sort_keys=True),
        "skeleton_id": None,
        "invocation_json": _canonical_json({
            "tool": recorded_by, "manifest_sha256": manifest_sha256,
            "registered_with_run_id": manifest.run_id,
        }),
        "created_utc": recorded_utc,
    }
    return ids, row


def plan_registration(
    conn: sqlite3.Connection,
    document: Mapping[str, Any],
    *,
    manifest_path: Optional[Path] = None,
    manifest_sha256: Optional[str] = None,
    recorded_by: str = REGISTERED_BY,
    recorded_utc: Optional[str] = None,
) -> RegistrationPlan:
    """Validate everything and build the rows to insert. Writes nothing.

    Re-hashes the weights, base weights, trainer config, metrics file and
    environment identity file. A training store is never tree-hashed: its row
    carries the digest from its export receipt (re-hashed and checked; the
    selection is recomputed on the store to record whether it changed since),
    or, when the manifest states none was recorded, a locator-only
    digest with ``digest_basis = registration_time_not_training_time``. A
    ``training_data_export`` (for example a scratch COCO export) is digested
    now and says so. A merged export, which does not change once written, is
    re-hashed and must equal its recorded digest.
    """

    manifest = parse_registration_manifest(document)
    recorded_utc = recorded_utc or _utc_now()
    manifest_sha256 = manifest_sha256 or hashlib.sha256(
        _canonical_json(dict(document)).encode("utf-8")
    ).hexdigest()
    _require_unregistered(conn, manifest.run_id)
    set_ids, set_row = _planned_set(
        conn, manifest, manifest_sha256=manifest_sha256, recorded_by=recorded_by, recorded_utc=recorded_utc,
    )

    checks: dict[str, Any] = {
        "model": _check_file(manifest.model, label="fine-tuned weights"),
        "base_weights": _check_file(manifest.base_weights, label="base weights"),
        "trainer_config": _check_file(manifest.trainer_config, label="resolved trainer config"),
    }
    if manifest.metrics is not None:
        checks["metrics"] = _check_file(manifest.metrics, label="metrics")
    identity = FileRef(Path(manifest.environment["identity_path"]), manifest.environment["identity_sha256"])
    checks["environment_identity"] = _check_file(identity, label="environment identity")
    checks["environment_identity"]["claims"] = _environment_identity_claims(identity.path, manifest)

    base_rows = [item for item in manifest.inputs if item.role == inputs.ROLE_BASE_WEIGHTS]
    if len(base_rows) != 1:
        _fail("manifest 'inputs' needs exactly one base_weights input")
    base = base_rows[0]
    if base.presence != inputs.PRESENT or base.current_path != manifest.base_weights.path:
        _fail("the base_weights input must be present at the manifest's base_weights path")

    rows: list[inputs.TrainingRunInput] = []
    lineage_ids: set[str] = set()
    for item in manifest.inputs:
        evidence: dict[str, Any] = {"declared": dict(item.evidence)}
        if item.recorded_digest is not None:
            evidence["recorded_digest"] = dict(item.recorded_digest)
        if item.coverage is not None:
            evidence["coverage"] = dict(item.coverage)
        if item.presence == inputs.PRESENT:
            if item.role in _DIGEST_ROLES:
                # Never tree-hash a training store: it has changed since training.
                if item.training_time_digest == "recorded":
                    digest = dict(item.recorded_digest)
                    evidence["digest_basis"] = DIGEST_BASIS_TRAINING_TIME
                    if item.role == inputs.ROLE_TRAINING_STORE:
                        evidence.update(_verify_store_digest(item))
                    else:
                        evidence.update(_verify_merged_digest(item))
                else:
                    digest = _locator_digest(item.current_path)
                    evidence["digest_basis"] = DIGEST_BASIS_REGISTRATION_TIME
                    evidence["training_time_digest"] = NOT_RECORDED
                if item.role == inputs.ROLE_MERGED_TRAINING_ZARR:
                    lineage = merged_export_lineage(item.current_path)
                    evidence["lineage"] = lineage
                    lineage_ids.update(lineage["source_dataset_ids"])
                    if item.training_time_digest == "recorded":
                        evidence[SOURCE_SELECTION_CHECK_KEY] = _check_merged_source_selections(
                            conn, item.current_path, lineage)
            else:
                digest = _digest_of(item.current_path)
                if item.role == inputs.ROLE_TRAINING_DATA_EXPORT:
                    evidence[COCO_CONVERSION_KEY] = _check_coco_conversion(item.current_path)
                if item.role == inputs.ROLE_BASE_WEIGHTS:
                    if digest["tree_sha256"] != manifest.base_weights.sha256:
                        _fail("the base_weights input digest differs from the manifest's base_weights sha256")
                    evidence["digest_basis"] = DIGEST_BASIS_CONTENT_VERIFIED
                elif item.recorded_digest is not None:
                    if dict(item.recorded_digest) != digest:
                        _fail(f"input {item.role}/{item.input_key} at {item.current_path} now has digest "
                              f"{digest}; the manifest recorded {dict(item.recorded_digest)}. Bytes that "
                              "changed are not the input that was trained on: record it absent with the "
                              "digest it had")
                    evidence["digest_basis"] = DIGEST_BASIS_CONTENT_VERIFIED
                else:
                    evidence["digest_basis"] = DIGEST_BASIS_REGISTRATION_TIME
                evidence["digest_computed_utc"] = recorded_utc
            row = inputs.TrainingRunInput(
                run_id=manifest.run_id, role=item.role, input_key=item.input_key,
                recorded_path=item.recorded_path or str(item.current_path),
                current_path=str(item.current_path), presence=inputs.PRESENT,
                digest_schema_id=digest["digest_schema_id"], tree_sha256=digest["tree_sha256"],
                file_count=digest["file_count"], byte_count=digest["byte_count"],
                recorded_by=recorded_by, recorded_utc=recorded_utc, evidence=evidence,
            )
        else:
            evidence["digest_basis"] = DIGEST_BASIS_BEFORE_ABSENCE
            row = inputs.TrainingRunInput(
                run_id=manifest.run_id, role=item.role, input_key=item.input_key,
                recorded_path=item.recorded_path, current_path=None, presence=inputs.ABSENT,
                digest_schema_id=None, tree_sha256=None, file_count=None, byte_count=None,
                recorded_by=recorded_by, recorded_utc=recorded_utc, evidence=evidence,
            )
        try:
            row.validate()
        except inputs.TrainingRunInputError as exc:
            _fail(f"input {item.role}/{item.input_key}: {exc}")
        rows.append(row)

    # A declared COCO conversion must name, by tree digest, a merged export
    # input of this registration; the link is recorded and promotes nothing.
    merged_by_digest = {row.tree_sha256: row.input_key for row in rows
                        if row.role == inputs.ROLE_MERGED_TRAINING_ZARR and row.presence == inputs.PRESENT}
    for row in rows:
        conversion = _evidence(row).get(COCO_CONVERSION_KEY) if row.role == inputs.ROLE_TRAINING_DATA_EXPORT else None
        if isinstance(conversion, Mapping) and conversion.get("verified") is True:
            named = merged_by_digest.get(conversion.get("export_tree_sha256"))
            if named is None:
                _fail(f"input {row.role}/{row.input_key} is a COCO conversion of export digest "
                      f"{conversion.get('export_tree_sha256')}, which is no merged_training_zarr input of this "
                      "registration; declare the merged export it was converted from")
            conversion["names_merged_input"] = named

    # The set's dataset ids are exactly the trained stores, the merged exports
    # and the merged exports' recorded sources.
    keyed = {item.input_key for item in manifest.inputs if item.role in _DIGEST_ROLES}
    if keyed | lineage_ids != set(set_ids):
        _fail(f"training_store and merged_training_zarr inputs (with the merged exports' sources) cover "
              f"{sorted(keyed | lineage_ids)}; training set {manifest.set_id!r} names {list(set_ids)}")
    export_paths: dict[str, list[str]] = {}
    for item in rows:
        lineage = _evidence(item).get("lineage") if item.role == inputs.ROLE_MERGED_TRAINING_ZARR else None
        if isinstance(lineage, Mapping):
            for dataset_id, path in zip(lineage.get("source_dataset_ids") or [], lineage.get("source_zarr_paths") or []):
                export_paths.setdefault(str(dataset_id), []).append(str(path))
    conflicts = _held_out_conflicts(conn, set_ids, _trained_dataset_ids(set_ids, rows),
                                    manifest.held_out_recordings, export_paths)
    if conflicts:
        _fail("held_out_recordings names the recording behind a training dataset: " + "; ".join(conflicts))

    promotable, reasons = _promotability(conn, rows)

    from fisheye.segmentation.promptable_mask_prompt_recipes import prompt_recipe

    metadata = {
        "schema": METADATA_SCHEMA,
        "task_type": TASK_TYPE,
        "source": REGISTERED_BY,
        "architecture": ARCHITECTURE,
        "sam3": {"commit": manifest.sam3_commit, "local_patch_sha256": manifest.sam3_local_patch_sha256},
        "environment": dict(manifest.environment),
        "base_weights": dict(checks["base_weights"]),
        "trainer_config": dict(checks["trainer_config"]),
        "prompt_recipe_id": manifest.prompt_recipe_id,
        "prompt_recipe": prompt_recipe(manifest.prompt_recipe_id).as_record(),
        "eye_assignment_method": manifest.eye_assignment_method,
        "held_out_recordings": list(manifest.held_out_recordings),
        "trained_on_crops": [dict(item) for item in manifest.trained_on_crops],
        "training_lineage": [dict(item) for item in manifest.training_lineage],
        "training_set": {"set_id": manifest.set_id, "dataset_ids": list(set_ids)},
        "promotable_inputs": promotable,
        "not_promotable_because": reasons,
        "registration": {
            "manifest_path": str(manifest_path) if manifest_path else None,
            "manifest_sha256": manifest_sha256,
            "recorded_by": recorded_by,
            "recorded_utc": recorded_utc,
        },
    }
    final_metrics_json = _canonical_json(dict(manifest.final_metrics))
    metrics = manifest.metrics
    training_run_row = {
        "run_id": manifest.run_id,
        "set_id": manifest.set_id,
        "task_type": TASK_TYPE,
        "config_path": str(manifest.trainer_config.path),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "skeleton_id": None,
        "model_path": str(manifest.model.path),
        "metrics_path": str(metrics.path) if metrics else None,
        "config_sha256": manifest.trainer_config.sha256,
        "manifest_sha256": manifest_sha256,
        "model_sha256": manifest.model.sha256,
        "metrics_sha256": metrics.sha256 if metrics else None,
        "status": manifest.status,
        "final_metrics_json": final_metrics_json,
        "invocation_json": _canonical_json({"tool": recorded_by, "manifest_sha256": manifest_sha256,
                                            "manifest_path": str(manifest_path) if manifest_path else None}),
        "created_utc": recorded_utc,
    }
    training_model_row = {
        "run_id": manifest.run_id,
        "set_id": manifest.set_id,
        "model_path": str(manifest.model.path),
        "model_sha256": manifest.model.sha256,
        "metrics_path": str(metrics.path) if metrics else None,
        "metrics_sha256": metrics.sha256 if metrics else None,
        "status": manifest.status,
        "task_type": TASK_TYPE,
        "final_metrics_json": final_metrics_json,
        "metadata_json": _canonical_json(metadata),
        "created_utc": recorded_utc,
    }
    return RegistrationPlan(
        manifest=manifest, manifest_path=str(manifest_path) if manifest_path else None,
        manifest_sha256=manifest_sha256, recorded_by=recorded_by, recorded_utc=recorded_utc,
        set_dataset_ids=set_ids, promotable=promotable, not_promotable_because=tuple(reasons),
        training_set_row=set_row,
        training_run_row=training_run_row, input_rows=tuple(rows),
        training_model_row=training_model_row, file_checks=checks,
    )


# --------------------------------------------------------------------------
# the one write


def _insert(conn: sqlite3.Connection, table: str, row: Mapping[str, Any]) -> None:
    columns = ", ".join(row)
    placeholders = ", ".join(f":{name}" for name in row)
    conn.execute(f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", dict(row))


def _check_written(conn: sqlite3.Connection, plan: RegistrationPlan) -> None:
    run_id = plan.manifest.run_id
    run = conn.execute(
        "SELECT task_type, status, model_sha256 FROM training_runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    model = conn.execute(
        "SELECT task_type, status, model_sha256, final_metrics_json, metadata_json "
        "FROM training_models WHERE run_id = ?", (run_id,)
    ).fetchone()
    if run is None or model is None:
        _fail("registration did not write both training_runs and training_models")
    if tuple(run) != (TASK_TYPE, plan.manifest.status, plan.manifest.model.sha256) or tuple(model[:3]) != tuple(run):
        _fail("registered rows disagree on task type, status or model sha256")
    for text in (model[3], model[4]):
        payload = json.loads(text or "{}")
        if isinstance(payload, Mapping) and UNET_SUMMARY_KEY in payload:
            _fail(f"registered model carries {UNET_SUMMARY_KEY!r}")
    written = {
        (role, key, presence)
        for role, key, presence in conn.execute(
            f"SELECT role, input_key, presence FROM {inputs.TABLE} WHERE run_id = ?", (run_id,)
        )
    }
    expected = {(item.role, item.input_key, item.presence) for item in plan.input_rows}
    if written != expected:
        _fail("registered inputs differ from the plan")
    keyed = {key for role, key, _ in written if role in _DIGEST_ROLES}
    lineage = {
        source for item in plan.input_rows if item.role == inputs.ROLE_MERGED_TRAINING_ZARR
        for source in (_evidence(item).get("lineage") or {}).get("source_dataset_ids") or []
    }
    if keyed | lineage != set(plan.set_dataset_ids):
        _fail("registered trained inputs (with merged exports' sources) differ from the training set's dataset ids")
    if sum(1 for role, _, _ in written if role == inputs.ROLE_BASE_WEIGHTS) != 1:
        _fail("registration needs exactly one base_weights input")
    in_view = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'view' AND name = 'subject_mask_training_models'"
    ).fetchone()
    if in_view and conn.execute(
        "SELECT 1 FROM subject_mask_training_models WHERE run_id = ?", (run_id,)
    ).fetchone():
        _fail("the registered model would appear in subject_mask_training_models")


def register_promptable_mask_model(conn: sqlite3.Connection, plan: RegistrationPlan) -> dict[str, Any]:
    """Write a planned registration in one transaction, or nothing.

    The ``training_sets`` row first when the plan carries one (a set the
    manifest defines and the registry did not hold), then ``training_runs``,
    ``training_run_inputs`` and ``training_models``; then the checks; commit
    only if all hold, so a set is never left without its model. Registry facts the plan relied
    on (the run id is new, the training set's dataset ids, which inputs are
    registered per-recording stores) are read again inside the transaction.
    """

    if conn.in_transaction:
        _fail("register_promptable_mask_model needs a connection with no open transaction")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("BEGIN IMMEDIATE")
    try:
        _require_unregistered(conn, plan.manifest.run_id)
        if plan.training_set_row is not None:
            if _set_is_registered(conn, plan.manifest.set_id):
                _fail(f"training set {plan.manifest.set_id!r} was registered since the plan was made")
            _insert(conn, "training_sets", plan.training_set_row)
        if _set_dataset_ids(conn, plan.manifest.set_id) != plan.set_dataset_ids:
            _fail(f"training set {plan.manifest.set_id!r} changed since the plan was made")
        promotable, reasons = _promotability(conn, plan.input_rows)
        if (promotable, tuple(reasons)) != (plan.promotable, plan.not_promotable_because):
            _fail("which inputs are registered per-recording stores changed since the plan was made")
        _insert(conn, "training_runs", plan.training_run_row)
        for item in plan.input_rows:
            inputs.insert(conn, item)
        _insert(conn, "training_models", plan.training_model_row)
        _check_written(conn, plan)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    result: dict[str, Any] = {"registered": plan.manifest.run_id, "status": plan.manifest.status,
                              "training_run_inputs": len(plan.input_rows)}
    if plan.training_set_row is not None:  # only then: the result for a set already registered is unchanged
        result["training_set_registered"] = plan.manifest.set_id
    return result


def plan_and_register_promptable_mask_model(
    conn: sqlite3.Connection, document: Mapping[str, Any], **plan_options: Any
) -> dict[str, Any]:
    """:func:`plan_registration` then :func:`register_promptable_mask_model` on one connection."""

    return register_promptable_mask_model(conn, plan_registration(conn, document, **plan_options))


PROMOTION_RE_VERIFIED = (
    "each training_store is a registered per-recording store at the recorded path",
    "each merged export is a registered derived_training_merge dataset at the recorded path, "
    "and each of its recorded sources is a registered per-recording store",
    "each trained input's training-time digest was verified at registration (a store's against "
    "its export receipt, a merged export by re-hashing it)",
)
PROMOTION_NOT_RE_VERIFIED = (
    "the bytes behind any training-time digest (stores change after export; nothing is re-hashed)",
    "the fine-tuned weights, base weights and environment identity (re-hashed at sealing)",
)


def promote_promptable_mask_model(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    """Move a registered model from ``awaiting_promotion`` to ``success``; nothing else changes.

    Refused unless every trained input is a registered per-recording store
    (directly, or as a merged export's recorded sources) with a training-time
    digest. The result states what was and was not re-verified.
    """

    if conn.in_transaction:
        _fail("promote_promptable_mask_model needs a connection with no open transaction")
    conn.execute("BEGIN IMMEDIATE")
    try:
        model = get_promptable_mask_model(conn, run_id)
        if model.status != STATUS_AWAITING_PROMOTION:
            _fail(f"model {run_id!r} is {model.status!r}; only {STATUS_AWAITING_PROMOTION!r} is promoted")
        rows = [
            inputs.TrainingRunInput(
                run_id=row[0], role=row[1], input_key=row[2], recorded_path=row[3],
                current_path=row[4], presence=row[5], digest_schema_id=row[6], tree_sha256=row[7],
                file_count=row[8], byte_count=row[9], recorded_by=row[10], recorded_utc=row[11],
                evidence=json.loads(row[12] or "{}"),
            )
            for row in conn.execute(
                f"SELECT run_id, role, input_key, recorded_path, current_path, presence, "
                f"digest_schema_id, tree_sha256, file_count, byte_count, recorded_by, recorded_utc, "
                f"evidence_json FROM {inputs.TABLE} WHERE run_id = ?", (run_id,)
            )
        ]
        promotable, reasons = _promotability(conn, rows)
        if not promotable:
            _fail(f"model {run_id!r} cannot be promoted: " + "; ".join(reasons))
        for table in ("training_runs", "training_models"):
            cursor = conn.execute(
                f"UPDATE {table} SET status = ? WHERE run_id = ? AND task_type = ? AND status = ?",
                (STATUS_SUCCESS, run_id, TASK_TYPE, STATUS_AWAITING_PROMOTION),
            )
            if cursor.rowcount != 1:
                _fail(f"promotion precondition failed for {table}")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    return {"promoted": run_id, "status": STATUS_SUCCESS,
            "re_verified": list(PROMOTION_RE_VERIFIED), "not_re_verified": list(PROMOTION_NOT_RE_VERIFIED)}


# --------------------------------------------------------------------------
# the generic writers' refusal


def refuse_generic_write(conn: sqlite3.Connection, run_id: str, task_type: Optional[str], writer: str) -> None:
    """Refuse a generic training writer (``record_training_run``/``_model``) for this task type.

    They never write it, and never overwrite a run id already registered as
    one: :func:`register_promptable_mask_model` is the only path that inserts
    the task type, and a registered model changes only by its promotion.
    """

    if task_type == TASK_TYPE:
        _fail(f"{writer} does not write {TASK_TYPE!r} models; use "
              "fisheye.registry.promptable_mask_models.register_promptable_mask_model")
    for table in ("training_runs", "training_models"):
        row = conn.execute(f"SELECT task_type FROM {table} WHERE run_id = ?", (str(run_id),)).fetchone()
        if row is not None and row[0] == TASK_TYPE:
            _fail(f"{writer} refuses run {run_id!r}: it is a registered {TASK_TYPE!r} model in "
                  f"{table}, which does not change")


def require_set_ids_unchanged(conn: sqlite3.Connection, set_id: str, dataset_ids: list[str]) -> list[str]:
    """Return ``dataset_ids``, refusing a change to a set that a registered promptable model names.

    Called by ``Registry.upsert_training_set``: a registered model's inputs
    were checked against its set's dataset ids, so those ids do not change.
    """

    referenced = conn.execute(
        "SELECT 1 FROM training_runs WHERE set_id = ? AND task_type = ? LIMIT 1", (set_id, TASK_TYPE)
    ).fetchone()
    if referenced is not None:
        row = conn.execute("SELECT dataset_ids_json FROM training_sets WHERE set_id = ?", (set_id,)).fetchone()
        current = sorted(json.loads(row[0] or "[]")) if row is not None else []
        if current != sorted(dataset_ids):
            _fail(f"training set {set_id!r} is named by a registered {TASK_TYPE!r} model; "
                  "its dataset ids do not change")
    return dataset_ids


# --------------------------------------------------------------------------
# lookups


@dataclass(frozen=True)
class PromptableMaskModel:
    run_id: str
    set_id: str
    status: str
    model_path: Path
    model_sha256: str
    metadata: Mapping[str, Any]

    @property
    def base_weights(self) -> FileRef:
        block = self.metadata["base_weights"]
        return FileRef(Path(block["path"]), str(block["sha256"]))

    @property
    def environment(self) -> Mapping[str, str]:
        return dict(self.metadata["environment"])

    @property
    def prompt_recipe_id(self) -> str:
        return str(self.metadata["prompt_recipe_id"])

    @property
    def trained_on_crops(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(dict(item) for item in self.metadata["trained_on_crops"])


def get_promptable_mask_model(conn: sqlite3.Connection, run_id: str) -> PromptableMaskModel:
    """The registered model ``run_id`` in any status, or ``PromptableMaskModelError``."""

    run = conn.execute(
        "SELECT set_id, task_type, status, model_path, model_sha256 FROM training_runs WHERE run_id = ?",
        (str(run_id),),
    ).fetchone()
    model = conn.execute(
        "SELECT set_id, task_type, status, model_path, model_sha256, metadata_json "
        "FROM training_models WHERE run_id = ?",
        (str(run_id),),
    ).fetchone()
    if run is None or model is None:
        _fail(f"no registered model {run_id!r}")
    if run[1] != TASK_TYPE or model[1] != TASK_TYPE:
        _fail(f"registered run {run_id!r} is not a {TASK_TYPE!r} model")
    if tuple(run) != tuple(model[:5]):
        _fail(f"registered model {run_id!r}: training_runs and training_models disagree")
    if run[2] not in MODEL_STATUSES:
        _fail(f"registered model {run_id!r} has status {run[2]!r}")
    metadata = json.loads(model[5] or "{}")
    if not isinstance(metadata, Mapping) or metadata.get("schema") != METADATA_SCHEMA:
        _fail(f"registered model {run_id!r} lacks {METADATA_SCHEMA!r} metadata")
    for key in ("base_weights", "environment", "prompt_recipe_id", "trained_on_crops", "sam3"):
        if key not in metadata:
            _fail(f"registered model {run_id!r} metadata lacks {key!r}")
    return PromptableMaskModel(run_id=str(run_id), set_id=str(run[0]), status=str(run[2]),
                               model_path=Path(run[3]), model_sha256=str(run[4]), metadata=metadata)


def resolve_unattended_promptable_mask_model(conn: sqlite3.Connection, run_id: str) -> PromptableMaskModel:
    """The model ``run_id`` only if it is ``success``: the lookup for unattended use."""

    model = get_promptable_mask_model(conn, run_id)
    if model.status != STATUS_SUCCESS:
        _fail(f"model {run_id!r} is {model.status!r}; unattended use takes only {STATUS_SUCCESS!r} models")
    return model


def verify_promptable_mask_model_files(model: PromptableMaskModel) -> dict[str, Any]:
    """Re-hash the weights, base weights and environment identity file against the record."""

    environment = model.environment
    checks = {
        "model": _check_file(FileRef(model.model_path, model.model_sha256), label="fine-tuned weights"),
        "base_weights": _check_file(model.base_weights, label="base weights"),
        "environment_identity": _check_file(
            FileRef(Path(environment["identity_path"]), environment["identity_sha256"]),
            label="environment identity",
        ),
    }
    return checks


__all__ = [
    "MANIFEST_SCHEMA",
    "METADATA_SCHEMA",
    "PER_RECORDING_STORE_KINDS",
    "PromptableMaskModel",
    "PromptableMaskModelError",
    "MODEL_STATUSES",
    "REGISTRATION_STATUSES",
    "RegistrationManifest",
    "RegistrationPlan",
    "STATUS_AWAITING_PROMOTION",
    "STATUS_SUCCESS",
    "TASK_TYPE",
    "get_promptable_mask_model",
    "parse_registration_manifest",
    "per_recording_store",
    "plan_and_register_promptable_mask_model",
    "plan_registration",
    "promote_promptable_mask_model",
    "refuse_generic_write",
    "require_set_ids_unchanged",
    "merged_export_lineage",
    "register_promptable_mask_model",
    "resolve_unattended_promptable_mask_model",
    "sha256_file",
    "verify_promptable_mask_model_files",
]
