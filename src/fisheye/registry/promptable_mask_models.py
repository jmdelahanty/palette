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
- A registered model does not change. The only change is
  :func:`promote_promptable_mask_model`: status ``awaiting_promotion`` to
  ``success``, refused unless every training input is a present, registered
  per-recording store.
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

from . import training_run_inputs as inputs

TASK_TYPE = "subject_masks_promptable"
STATUS_AWAITING_PROMOTION = "awaiting_promotion"
STATUS_SUCCESS = "success"
REGISTRATION_STATUSES = (STATUS_AWAITING_PROMOTION, STATUS_SUCCESS)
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
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_MANIFEST_KEYS = frozenset({
    "schema", "run_id", "set_id", "status", "model", "base_weights", "trainer_config",
    "metrics", "final_metrics", "sam3", "environment", "prompt_recipe_id",
    "eye_assignment_method", "held_out_recordings", "trained_on_crops",
    "training_lineage", "inputs",
})
_REQUIRED_MANIFEST_KEYS = _MANIFEST_KEYS - {"metrics", "final_metrics"}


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


def _input_decl(raw: Any, index: int) -> InputDecl:
    label = f"manifest input {index}"
    if not isinstance(raw, Mapping):
        _fail(f"{label} must be an object")
    allowed = frozenset({"role", "input_key", "presence", "recorded_path", "current_path",
                         "recorded_digest", "evidence"})
    _only(raw, allowed, frozenset({"role", "input_key", "presence"}), label=label)
    role = raw["role"]
    if role not in (inputs.ROLE_BASE_WEIGHTS, inputs.ROLE_TRAINING_STORE, inputs.ROLE_TRAINING_DATA_EXPORT):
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
    if presence == inputs.PRESENT:
        current_path = _abs_path(raw, "current_path", label=label)
    elif presence == inputs.ABSENT:
        if raw.get("current_path") is not None:
            _fail(f"{label} is absent and has no current_path")
        if recorded_digest is None:
            _fail(f"{label} is absent; give the digest it had as 'recorded_digest'")
        if not recorded_path:
            _fail(f"{label} is absent; give the path it had as 'recorded_path'")
        current_path = None
    else:
        _fail(f"{label} presence must be {inputs.PRESENT!r} or {inputs.ABSENT!r}")
    return InputDecl(role=role, input_key=input_key, presence=presence,
                     recorded_path=recorded_path, current_path=current_path,
                     recorded_digest=recorded_digest, evidence=dict(evidence))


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
        _fail(f"manifest 'status' must be one of {REGISTRATION_STATUSES}")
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

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.manifest.run_id,
            "set_id": self.manifest.set_id,
            "status": self.manifest.status,
            "promotable": self.promotable,
            "not_promotable_because": list(self.not_promotable_because),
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
    from fisheye.shared.zarr.benchmark_fixture import TREE_DIGEST_SCHEMA_ID, inventory_tree

    if path.is_file():
        sha, size = sha256_file(path)
        return {"digest_schema_id": inputs.FILE_DIGEST_SCHEMA_ID, "tree_sha256": sha,
                "file_count": 1, "byte_count": size}
    if path.is_dir():
        inventory = inventory_tree(path)
        return {"digest_schema_id": TREE_DIGEST_SCHEMA_ID, "tree_sha256": inventory.tree_sha256,
                "file_count": inventory.file_count, "byte_count": inventory.apparent_bytes}
    _fail(f"present input does not exist: {path}")
    raise AssertionError  # unreachable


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


def _require_unregistered(conn: sqlite3.Connection, run_id: str) -> None:
    for table in ("training_runs", "training_models", inputs.TABLE):
        if conn.execute(f"SELECT 1 FROM {table} WHERE run_id = ? LIMIT 1", (run_id,)).fetchone():
            _fail(f"run {run_id!r} is already in {table}; a registered model does not change")


def _promotability(
    conn: sqlite3.Connection, rows: Sequence[inputs.TrainingRunInput]
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for item in rows:
        if item.role == inputs.ROLE_BASE_WEIGHTS:
            continue
        if item.role != inputs.ROLE_TRAINING_STORE:
            reasons.append(f"{item.role}/{item.input_key} is not a registered per-recording store")
            continue
        store = per_recording_store(conn, item.input_key)
        if store is None:
            reasons.append(f"dataset {item.input_key!r} is not a registered per-recording store")
        elif item.presence != inputs.PRESENT:
            reasons.append(f"dataset {item.input_key!r} is recorded absent")
        elif Path(item.current_path or "").resolve() != Path(store["zarr_path"]).resolve():
            reasons.append(f"dataset {item.input_key!r} is registered at {store['zarr_path']}, "
                           f"not the input's {item.current_path}")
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
    environment identity file, and computes the digest of every present
    input now.
    """

    manifest = parse_registration_manifest(document)
    recorded_utc = recorded_utc or _utc_now()
    manifest_sha256 = manifest_sha256 or hashlib.sha256(
        _canonical_json(dict(document)).encode("utf-8")
    ).hexdigest()
    _require_unregistered(conn, manifest.run_id)
    set_ids = _set_dataset_ids(conn, manifest.set_id)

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

    # One input per training-set dataset id, exactly one base_weights row.
    store_keys = {item.input_key for item in manifest.inputs if item.role == inputs.ROLE_TRAINING_STORE}
    if store_keys != set(set_ids):
        _fail(f"training_store inputs {sorted(store_keys)} must be exactly training set "
              f"{manifest.set_id!r}'s dataset ids {list(set_ids)}")
    base_rows = [item for item in manifest.inputs if item.role == inputs.ROLE_BASE_WEIGHTS]
    if len(base_rows) != 1:
        _fail("manifest 'inputs' needs exactly one base_weights input")
    base = base_rows[0]
    if base.presence != inputs.PRESENT or base.current_path != manifest.base_weights.path:
        _fail("the base_weights input must be present at the manifest's base_weights path")

    rows: list[inputs.TrainingRunInput] = []
    for item in manifest.inputs:
        evidence: dict[str, Any] = {"declared": dict(item.evidence)}
        if item.recorded_digest is not None:
            evidence["recorded_digest"] = dict(item.recorded_digest)
        if item.presence == inputs.PRESENT:
            digest = _digest_of(item.current_path)
            if item.recorded_digest is not None and dict(item.recorded_digest) != digest:
                _fail(f"input {item.role}/{item.input_key} at {item.current_path} now has digest "
                      f"{digest}; the manifest recorded {dict(item.recorded_digest)}. Bytes that "
                      "changed are not the input that was trained on: record it absent with the "
                      "digest it had")
            if item.role == inputs.ROLE_BASE_WEIGHTS and digest["tree_sha256"] != manifest.base_weights.sha256:
                _fail("the base_weights input digest differs from the manifest's base_weights sha256")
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

    promotable, reasons = _promotability(conn, rows)
    if manifest.status == STATUS_SUCCESS and not promotable:
        _fail("a model with any input that is not a present, registered per-recording store "
              f"can only be {STATUS_AWAITING_PROMOTION!r}: " + "; ".join(reasons))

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
    stores = {key for role, key, _ in written if role == inputs.ROLE_TRAINING_STORE}
    if stores != set(plan.set_dataset_ids):
        _fail("registered training_store inputs differ from the training set's dataset ids")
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

    ``training_runs``, then ``training_run_inputs``, then ``training_models``;
    then the checks; commit only if all hold. Registry facts the plan relied
    on (the run id is new, the training set's dataset ids, which inputs are
    registered per-recording stores) are read again inside the transaction.
    """

    if conn.in_transaction:
        _fail("register_promptable_mask_model needs a connection with no open transaction")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("BEGIN IMMEDIATE")
    try:
        _require_unregistered(conn, plan.manifest.run_id)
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
    return {"registered": plan.manifest.run_id, "status": plan.manifest.status,
            "training_run_inputs": len(plan.input_rows)}


def plan_and_register_promptable_mask_model(
    conn: sqlite3.Connection, document: Mapping[str, Any], **plan_options: Any
) -> dict[str, Any]:
    """:func:`plan_registration` then :func:`register_promptable_mask_model` on one connection."""

    return register_promptable_mask_model(conn, plan_registration(conn, document, **plan_options))


def promote_promptable_mask_model(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    """Move a registered model from ``awaiting_promotion`` to ``success``; nothing else changes."""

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
            )
            for row in conn.execute(
                f"SELECT run_id, role, input_key, recorded_path, current_path, presence, "
                f"digest_schema_id, tree_sha256, file_count, byte_count, recorded_by, recorded_utc "
                f"FROM {inputs.TABLE} WHERE run_id = ?", (run_id,)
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
    return {"promoted": run_id, "status": STATUS_SUCCESS}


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
    if run[2] not in REGISTRATION_STATUSES:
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
    "register_promptable_mask_model",
    "resolve_unattended_promptable_mask_model",
    "sha256_file",
    "verify_promptable_mask_model_files",
]
