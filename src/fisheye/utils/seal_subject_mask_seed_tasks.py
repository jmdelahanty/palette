#!/usr/bin/env python3
"""Seal one mask-seed task per training store for the runner's ``subject_mask_seed`` chain.

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("Model identity",
"The chain"). The chain (``workflows/chains/subject_mask_seed.json``) runs a
registered promptable mask model on a crop run of a training store: ``infer``
(SAM 3 environment, writes a job intermediate), ``seed``
(``subject_mask_runs/<seed run>``) and ``editable_run``
(``refined_subject_masks_runs/<editable run>``). No step opens the registry,
so this command, run on ws1, decides everything and freezes it in a sealed
task under ``<campaign-dir>/tasks/``:

- The model is the one named by ``--model-run-id`` and
  ``--model-weights-sha256``, looked up by id in the registry opened
  read-only (SQLite ``mode=ro``; never ``Registry()``, never migrated). Its
  status is sealed as ``model_status_at_seal``; an ``awaiting_promotion``
  model is taken only because it is named here, never chosen by ranking.
- The fine-tuned weights, the base weights and the environment identity file
  are re-hashed on disk against the registry record, and the environment is
  checked with the chain's own ``require_environment_shape`` and
  ``check_environment``.
- Each store must be a registered per-recording training store (given by
  path or dataset id). Its crop run's ROI size and pixel contract must be one
  the model was trained on.
- The crop run is read through ``subject_mask_seed_crop_source.seed_crop_source``,
  the reader the seed writer and the seed validator use too. A crop run of
  the acquisition-hybrid provider must first pass the training crop
  publication validator (``bind_training_crop_materialization``: its
  persisted binding equals the one recomputed from its arrays and
  attributes, every row's pixel source code, fallback reason and crop-video
  lineage included); one that does not is refused, because the readers below
  name rows from what the run records. Crop runs of other providers are not
  validated (the report says which, ``crop_run_publication``).
- The pixel contract and the compression of the crops are then read
  together, by row (``crop_consumer.crop_run_row_pixel_sources``). A crop run
  whose authoritative contract is withheld because its compression is not
  recorded or not admitted is refused, and so is one with no named row and no
  declared contract, one that declares a contract beside a compression record
  that is not an admitted rule, and one for which the reader gives no single
  contract. A run with at least one named row is sealed under the contract of
  its named rows: an acquisition crop run with full-frame fallback rows
  seals, and which rows are named is sealed with it (``crop_row_naming``: row
  counts, unnamed rows by reason, and a digest of the per-row bool array).
  The seed step seeds the unnamed rows empty and not valid; a note per such
  store goes to stderr.
- The contract name and the compression record are sealed
  (``crop_pixel_contract``, ``crop_source_compression``). The sealed
  compression is the rule, normalised: ``status``, ``kind``, ``rule`` and
  ``qp`` (the constant QP; null for lossless), so it reads the same whichever
  attribute of the crop run recorded it. The encoder description (codec,
  profile, tuning, GOP) is in the report only
  (``crop_source_compression_detail``). A constant-QP crop run is sealed, not
  refused: the model registration records no compression for its training
  crops, so the difference is reported (``model_trained_on_compression``,
  ``compression_note``) and printed to stderr for every store whose crops are
  not lossless.
- The seed and editable runs and the intermediate must not exist yet, unless
  this campaign's task for the store already exists (then the task must be
  byte for byte what this command would write).
- The prompt recipe is the model's; the score threshold and the outside-body
  fraction are the seed recipe's defaults unless given.
- The seed recipe (the rules, schema and labels the seed is written with) is
  the model's prompt recipe unless ``--seed-recipe`` names another. Another
  recipe is taken only when it calls the model with exactly the prompts of
  the model's registered recipe (the same model inputs, other
  post-processing); both ids are sealed (``prompt_recipe_id``,
  ``seed_recipe_id``) and the seed run's model binding names both. The model
  registration is not changed.
- The numbers of the seed recipe's rules (for
  ``sam3_text_prompts_eyes_rostral_caudal_v1``: the rostral and caudal
  distance windows, the minimum gap, the eye area ratio limit and the eye
  separation range) are seeding parameters like the score threshold: the
  recipe's defaults unless ``--seed-rule-parameter NAME=VALUE`` (repeatable)
  gives others. The effective values are sealed
  (``seed_rule_parameters``, canonical JSON; ``{}`` for a recipe that has
  none), passed to the seed step, recorded on the seed run and checked by
  its validator. Refused: a name the recipe does not have (any name, for the
  left/right recipe), a value that is not a number, a window whose minimum
  is not below its maximum, overlapping windows. Every parameter that
  differs from the recipe's default is listed in the report and on stderr.
  The values for a new camera, species or age are measured from a first
  seed run with ``python -m fisheye.segmentation.measure_seed_rule_parameters``.
- A crop run whose size or pixel contract name is not in the model's
  ``trained_on_crops`` is refused, unless
  ``--allow-crops-the-model-was-not-trained-on REASON`` is given. Then such a
  store is sealed and the override is recorded in the task
  (``trained_on_override``: the model's ``trained_on_crops``, the store's
  crop size, contract name and compression status, the reason, and that it
  was used), in this command's report and on stderr; the seed run carries the
  same record. A store whose crops the model was trained on seals with the
  fixed value ``{"used":false}`` whether or not the option was given. A crop
  run with no pixel contract at all is still refused (design:
  docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md).
- Human edits are never re-seeded without a decision (design, "Re-seeding
  masks that have not been reviewed"). Every existing
  ``refined_subject_masks_runs/<run>`` of the store, except the editable run
  this task creates, is listed per component as ``approved``,
  ``pending_untouched`` or ``pending_with_edits`` (``edit_applied`` true on
  any row); a store with any ``pending_with_edits`` component is refused and
  the list is in the refusal. Every run is checked, not only ``latest``: a
  person who drew in any pending component has drawn there.

**Not done: unapplied saves in the labeling store.** The design also refuses
a store whose pending components have unapplied saves in the labeling store.
That check needs a read-only query agreed with the labeling owner
(``palette-labeling``); it is not built, so a store whose only human work is
unapplied saves is not refused here.

The sealed task holds exactly the chain definition's task keys. This command
writes only inside ``--campaign-dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from fisheye.flow.chain import (
    ENVIRONMENT_KIND_PINNED_ENV_DIR,
    ResolvedEnvironment,
    check_environment,
    parse_definition,
    require_environment_shape,
    seal_task,
)
from fisheye.flow.config import FlowConfigError
from fisheye.registry import promptable_mask_models as models
from fisheye.segmentation.promptable_mask_prompt_recipes import (
    SeedRuleParameterError,
    UnknownPromptRecipe,
    effective_inference_parameters,
    effective_seed_rule_parameters,
    prompt_recipe,
    seed_rule_parameters_json,
)
from fisheye.segmentation.subject_mask_seed_validation import (
    TRAINED_ON_OVERRIDE_NOT_USED_JSON,
    check_trained_on_override_record,
    trained_on_override_json,
)
from fisheye.segmentation.subject_mask_seed_crop_source import SeedCropSourceRefused, seed_crop_source
from fisheye.shared.subject_mask_seed_validity import SeedValidityError, marked_absent_matrix
from fisheye.shared.zarr_helpers import open_zarr_group_direct
from fisheye.utils.seal_training_store_tasks import _write_once

CHAIN_ID = "subject_mask_seed"
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFINITION_PATH = _REPO_ROOT / "workflows" / "chains" / f"{CHAIN_ID}.json"
_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class SealRefused(ValueError):
    """The store, crop run or model cannot be sealed as asked."""


def _definition_task_keys() -> tuple[str, ...]:
    return parse_definition(json.loads(DEFINITION_PATH.read_text(encoding="utf-8"))).task_keys


def _read_only(registry: Path) -> sqlite3.Connection:
    if not registry.is_file():
        raise SealRefused(f"registry does not exist: {registry}")
    return sqlite3.connect(f"file:{registry}?mode=ro", uri=True)


def _registered_store(conn: sqlite3.Connection, *, path: Path | None, dataset_id: str | None) -> dict[str, Any]:
    try:
        return models.registered_per_recording_store(conn, path=path, dataset_id=dataset_id)
    except models.PromptableMaskModelError as exc:
        raise SealRefused(str(exc)) from None


def crop_run_facts(store: Path, crop_run: str) -> dict[str, Any]:
    """ROI size, pixel contract, source compression and row naming of a materialized crop run.

    The crop publication validator runs first on a crop run of the
    acquisition-hybrid provider (``seed_crop_source``). Reads only.
    """

    root = open_zarr_group_direct(store, mode="r")
    try:
        crop = root["crop_runs"][crop_run]
    except KeyError:
        raise SealRefused(f"crop run is absent: {store}/crop_runs/{crop_run}") from None
    if "roi_images" not in crop:
        raise SealRefused(f"crop_runs/{crop_run} has no materialized roi_images")
    shape = tuple(int(v) for v in crop["roi_images"].shape)
    if len(shape) != 3 or shape[0] < 1:
        raise SealRefused(f"crop_runs/{crop_run}/roi_images has shape {shape}")
    try:
        source = seed_crop_source(crop, run_id=crop_run, store=store)
    except SeedCropSourceRefused as exc:
        raise SealRefused(str(exc)) from exc
    return {"rows": shape[0], "roi_height": shape[1], "roi_width": shape[2],
            "pixel_contract": source["pixel_contract"],
            "pixel_contract_source": source["pixel_contract_source"],
            "source_compression": source["compression_kind"],
            "compression": source["compression"],
            "compression_json": source["compression_json"],
            "compression_detail": source["compression_detail"],
            "crop_run_publication": source["crop_run_publication"],
            "model_trained_on_compression": source["model_trained_on_compression"],
            "compression_note": source["compression_note"],
            "row_naming": source["row_naming"],
            "row_naming_json": source["row_naming_json"],
            "row_naming_note": source["row_naming_note"]}


def refined_component_inventory(store: Path, *, exclude_run: str | None = None) -> list[dict[str, Any]]:
    """Per existing refined subject-mask run and component: approved, pending untouched, or pending with edits.

    Reads only. ``exclude_run`` (the editable run this task creates) is left out.
    """

    root = open_zarr_group_direct(store, mode="r")
    parent = root.get("refined_subject_masks_runs")
    inventory: list[dict[str, Any]] = []
    if parent is None:
        return inventory
    for run_name in sorted(parent.group_keys()):
        if exclude_run is not None and run_name == exclude_run:
            continue
        group = parent[run_name]
        labels = [str(item) for item in group.attrs.get("mask_labels") or []]
        reviews = group.attrs.get("component_review_statuses")
        reviews = reviews if isinstance(reviews, Mapping) else {}
        edits = None
        if "edit_applied" in group:
            edits = np.asarray(group["edit_applied"][:], dtype=bool)
            if edits.ndim != 2 or edits.shape[1] != len(labels):
                raise SealRefused(f"{store}: refined_subject_masks_runs/{run_name}/edit_applied has shape "
                                  f"{tuple(edits.shape)}, not (N, {len(labels)})")
        try:
            marks = marked_absent_matrix(group, stage_group="refined_subject_masks_runs", mask_labels=labels,
                                         rows=None, label=f"{store}: refined_subject_masks_runs/{run_name}")
        except SeedValidityError as exc:
            raise SealRefused(str(exc)) from exc
        for index, component in enumerate(labels):
            payload = reviews.get(component)
            state = str(payload.get("state") or "").strip().lower() if isinstance(payload, Mapping) else ""
            edited_rows = int(edits[:, index].sum()) if edits is not None else 0
            # A part marked absent is a person's work there too (the mark leaves edit_applied false).
            marked_rows = int(marks[:, index].sum()) if marks is not None else 0
            if state == "approved":
                status = "approved"
            elif edited_rows or marked_rows:
                status = "pending_with_edits"
            else:
                status = "pending_untouched"
            inventory.append({"refined_run": run_name, "component": component, "review_state": state or None,
                              "status": status, "edited_rows": edited_rows,
                              # Only for a run that holds a mark, so other sealed tasks are unchanged.
                              **({"marked_absent_rows": marked_rows} if marks is not None else {})})
    return inventory


def _require_trained_on(
    model: models.PromptableMaskModel, facts: Mapping[str, Any], *, label: str,
    override_reason: str | None = None,
) -> dict[str, Any] | None:
    """Refuse crops the model was not trained on, or return the record of the override used.

    None when the crops are ones the model was trained on (no override is
    used, whether or not a reason was given). Without ``override_reason`` the
    refusal is what it always was.
    """

    wanted = {"roi_height": facts["roi_height"], "roi_width": facts["roi_width"],
              "pixel_contract": facts["pixel_contract"]}
    trained_on = [dict(item) for item in model.trained_on_crops]
    if wanted in trained_on:
        return None
    if override_reason is None:
        raise SealRefused(
            f"{label}: crops of {facts['roi_height']}x{facts['roi_width']} px with pixel contract "
            f"{facts['pixel_contract']!r} are not ones model {model.run_id!r} was trained on "
            f"({[dict(item) for item in model.trained_on_crops]})"
        )
    record = {
        "used": True,
        "reason": str(override_reason).strip(),
        "model_trained_on_crops": trained_on,
        "store_crop": {**wanted, "compression_status": str(facts["compression"]["status"])},
    }
    try:
        check_trained_on_override_record(record)
    except ValueError as exc:
        raise SealRefused(f"{label}: {exc}") from exc
    return record


def parse_seed_rule_parameter_options(items: Sequence[str]) -> dict[str, float]:
    """``NAME=VALUE`` options as a mapping; refuses a malformed item, a non-number and a repeated name."""

    parameters: dict[str, float] = {}
    for item in items:
        name, separator, text = str(item).partition("=")
        name = name.strip()
        if not separator or not name:
            raise SealRefused(f"--seed-rule-parameter takes NAME=VALUE; got {item!r}")
        try:
            value = float(text)
        except ValueError:
            raise SealRefused(f"--seed-rule-parameter {name}: {text!r} is not a number") from None
        if name in parameters:
            raise SealRefused(f"--seed-rule-parameter names {name} twice")
        parameters[name] = value
    return parameters


def resolve_seed_rule_parameters(
    seed_recipe_id: str, overrides: Mapping[str, float] | None
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    """(effective parameters, the recipe's defaults, what differs) for a seed recipe."""

    try:
        defaults = effective_seed_rule_parameters(seed_recipe_id)
        effective = effective_seed_rule_parameters(seed_recipe_id, overrides)
    except SeedRuleParameterError as exc:
        raise SealRefused(str(exc)) from None
    differing = {name: {"default": defaults[name], "sealed": value}
                 for name, value in effective.items() if value != defaults[name]}
    return effective, defaults, differing


def resolve_seed_recipe(model: models.PromptableMaskModel, seed_recipe: str | None) -> str:
    """The recipe a seed is written with: the model's, or a named one with the same prompts."""

    if seed_recipe is None or str(seed_recipe) == model.prompt_recipe_id:
        return model.prompt_recipe_id
    try:
        chosen, registered = prompt_recipe(str(seed_recipe)), prompt_recipe(model.prompt_recipe_id)
    except UnknownPromptRecipe as exc:
        raise SealRefused(str(exc)) from None
    if chosen.prompts != registered.prompts:
        raise SealRefused(
            f"seed recipe {chosen.recipe_id!r} calls the model with prompts "
            f"{[list(item) for item in chosen.prompts]}; model {model.run_id!r} is registered for recipe "
            f"{registered.recipe_id!r} with prompts {[list(item) for item in registered.prompts]}. A seed "
            "recipe other than the model's must have the same prompts"
        )
    return chosen.recipe_id


def resolve_model(registry: Path, *, run_id: str, weights_sha256: str) -> models.PromptableMaskModel:
    conn = _read_only(registry)
    try:
        model = models.get_promptable_mask_model(conn, run_id)
    finally:
        conn.close()
    if model.model_sha256 != weights_sha256:
        raise SealRefused(f"model {run_id!r} is registered with weights sha256 {model.model_sha256}; "
                          f"the command named {weights_sha256}")
    return model


def model_environment(model: models.PromptableMaskModel) -> ResolvedEnvironment:
    env = model.environment
    environment = require_environment_shape(
        ResolvedEnvironment(
            kind=ENVIRONMENT_KIND_PINNED_ENV_DIR,
            python=Path(env["python"]),
            identity_file=Path(env["identity_path"]),
            identity_sha256=str(env["identity_sha256"]),
            pythonpath=(Path(env["pythonpath"]),),
        ),
        label=f"model {model.run_id!r} environment",
    )
    check_environment(environment)
    return environment


def seal_store(
    store: Path,
    *,
    dataset_id: str,
    campaign_dir: Path,
    intermediate_dir: Path,
    crop_run: str,
    seed_run: str,
    editable_run: str,
    model: models.PromptableMaskModel,
    environment: ResolvedEnvironment,
    parameters: Mapping[str, float],
    task_keys: Sequence[str],
    seed_recipe_id: str | None = None,
    trained_on_override_reason: str | None = None,
    seed_rule_parameters: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    task_id = store.name[: -len(".zarr")] if store.name.endswith(".zarr") else store.name
    if not _TASK_ID.fullmatch(task_id):
        raise SealRefused(f"store name {store.name!r} does not give a safe task id")
    if not (store / "zarr.json").is_file():
        raise SealRefused(f"training store is absent: {store}")
    facts = crop_run_facts(store, crop_run)
    if facts["row_naming"]["row_count"] != facts["rows"]:
        raise SealRefused(f"{store}: crop_runs/{crop_run} names {facts['row_naming']['row_count']} "
                          f"rows; roi_images stores {facts['rows']}")
    override = _require_trained_on(model, facts, label=str(store), override_reason=trained_on_override_reason)
    seed_recipe_id = model.prompt_recipe_id if seed_recipe_id is None else str(seed_recipe_id)
    rule_parameters, rule_defaults, rule_differing = resolve_seed_rule_parameters(
        seed_recipe_id, seed_rule_parameters)
    inventory = refined_component_inventory(store, exclude_run=editable_run)
    edited = [item for item in inventory if item["status"] == "pending_with_edits"]
    if edited:
        listed = "; ".join(f"refined_subject_masks_runs/{item['refined_run']} {item['component']} "
                           f"({item['edited_rows']} edited rows"
                           f"{', %d marked absent' % item['marked_absent_rows'] if item.get('marked_absent_rows') else ''})"
                           for item in edited)
        raise SealRefused(f"{store}: pending components with human edits; a person has drawn there, so this "
                          f"store is not seeded without a decision: {listed}")
    task_path = campaign_dir / "tasks" / f"{task_id}.json"
    seed_run_path = store / "subject_mask_runs" / seed_run
    editable_run_path = store / "refined_subject_masks_runs" / editable_run
    intermediate = intermediate_dir / f"{task_id}.{seed_run}.npz"
    if not task_path.exists():
        existing = [str(path) for path in (seed_run_path, editable_run_path, intermediate) if path.exists()]
        if existing:
            raise SealRefused(f"{store}: destination already exists and no task of this campaign made it: "
                              f"{existing}")
    values = {
        "training_zarr": str(store),
        "crop_run": crop_run,
        "crop_pixel_contract": facts["pixel_contract"],
        "crop_source_compression": facts["compression_json"],
        "crop_row_naming": facts["row_naming_json"],
        "seed_intermediate": str(intermediate),
        "seed_run": seed_run,
        "seed_run_path": str(seed_run_path),
        "editable_run": editable_run,
        "editable_run_path": str(editable_run_path),
        "model_run_id": model.run_id,
        "model_status_at_seal": model.status,
        "model_weights": str(model.model_path),
        "model_weights_sha256": model.model_sha256,
        "model_base_weights": str(model.base_weights.path),
        "model_base_weights_sha256": model.base_weights.sha256,
        "prompt_recipe_id": model.prompt_recipe_id,
        "seed_recipe_id": seed_recipe_id,
        "seed_rule_parameters": seed_rule_parameters_json(rule_parameters),
        "trained_on_override": (TRAINED_ON_OVERRIDE_NOT_USED_JSON if override is None
                                else trained_on_override_json(override)),
        "score_threshold": repr(float(parameters["score_threshold"])),
        "part_outside_body_max_fraction": repr(float(parameters["part_outside_body_max_fraction"])),
        "sam3_python": str(environment.python),
        "sam3_identity_file": str(environment.identity_file),
        "sam3_identity_sha256": environment.identity_sha256,
        "sam3_pythonpath": str(environment.pythonpath[0]),
    }
    if set(values) != set(task_keys) or len(values) != len(task_keys):
        raise SealRefused(f"sealed values {sorted(values)} are not the chain's task keys {sorted(task_keys)}")
    if not all(isinstance(value, str) and value for value in values.values()):
        raise SealRefused("every sealed value must be a non-empty string")
    task = seal_task(CHAIN_ID, task_id, values)
    _write_once(task_path, json.dumps(task, indent=2, sort_keys=True) + "\n", what="Task")
    return {"task_id": task_id, "task": str(task_path), "task_sha256": task["task_sha256"],
            "training_zarr": str(store), "dataset_id": dataset_id, "crop_rows": facts["rows"],
            "pixel_contract": facts["pixel_contract"],
            "pixel_contract_source": facts["pixel_contract_source"],
            "crop_source_compression": facts["source_compression"],
            "crop_source_compression_record": facts["compression"],
            "crop_source_compression_detail": facts["compression_detail"],
            "crop_run_publication": facts["crop_run_publication"],
            "model_trained_on_compression": facts["model_trained_on_compression"],
            "compression_note": facts["compression_note"],
            "crop_row_naming": facts["row_naming"],
            "crop_row_naming_note": facts["row_naming_note"],
            "prompt_recipe_id": model.prompt_recipe_id,
            "seed_recipe_id": seed_recipe_id,
            "seed_label_schema_id": prompt_recipe(seed_recipe_id).label_schema_id,
            "seed_rule_parameters": rule_parameters,
            "seed_rule_parameter_defaults": rule_defaults,
            "seed_rule_parameters_not_default": rule_differing,
            "trained_on_override": {"used": False} if override is None else override,
            "trained_on_override_note": "" if override is None else (
                f"crops of {facts['roi_height']}x{facts['roi_width']} px with pixel contract "
                f"{facts['pixel_contract']!r} (compression status {facts['compression']['status']!r}) are "
                f"not ones model {model.run_id!r} was trained on ({override['model_trained_on_crops']}); "
                f"sealed with the recorded override, reason: {override['reason']}"),
            "refined_component_inventory": inventory,
            "labeling_store_unapplied_saves": "not_checked_query_not_agreed_with_labeling_owner"}


def seal(
    *,
    registry: Path,
    campaign_dir: Path,
    intermediate_dir: Path,
    stores: Sequence[Path] = (),
    dataset_ids: Sequence[str] = (),
    crop_run: str,
    model_run_id: str,
    model_weights_sha256: str,
    seed_run: str,
    editable_run: str,
    score_threshold: Optional[float] = None,
    part_outside_body_max_fraction: Optional[float] = None,
    seed_recipe: Optional[str] = None,
    allow_crops_the_model_was_not_trained_on: Optional[str] = None,
    seed_rule_parameters: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    if allow_crops_the_model_was_not_trained_on is not None and not str(
            allow_crops_the_model_was_not_trained_on).strip():
        raise SealRefused("--allow-crops-the-model-was-not-trained-on needs a reason")
    for label, name in (("crop run", crop_run), ("seed run", seed_run), ("editable run", editable_run)):
        if not _RUN_NAME.fullmatch(name):
            raise SealRefused(f"{label} name {name!r} must match {_RUN_NAME.pattern}")
    if not stores and not dataset_ids:
        raise SealRefused("name at least one training store (--training-zarr or --dataset-id)")
    if not intermediate_dir.is_absolute() or not intermediate_dir.is_dir():
        raise SealRefused(f"intermediate folder must be an existing absolute folder: {intermediate_dir}")
    task_keys = _definition_task_keys()
    model = resolve_model(registry, run_id=model_run_id, weights_sha256=model_weights_sha256)
    conn = _read_only(registry)
    try:
        targets = [_registered_store(conn, path=Path(path).expanduser().resolve(), dataset_id=None)
                   for path in stores]
        targets += [_registered_store(conn, path=None, dataset_id=item) for item in dataset_ids]
    finally:
        conn.close()
    if len({target["path"] for target in targets}) != len(targets):
        raise SealRefused("a training store is named twice")
    files = models.verify_promptable_mask_model_files(model)
    environment = model_environment(model)
    seed_recipe_id = resolve_seed_recipe(model, seed_recipe)
    rule_parameters, rule_defaults, rule_differing = resolve_seed_rule_parameters(
        seed_recipe_id, seed_rule_parameters)
    parameters = effective_inference_parameters(
        seed_recipe_id, score_threshold=score_threshold,
        part_outside_body_max_fraction=part_outside_body_max_fraction,
    )
    sealed = [
        seal_store(target["path"], dataset_id=target["dataset_id"], campaign_dir=campaign_dir,
                   intermediate_dir=intermediate_dir, crop_run=crop_run, seed_run=seed_run,
                   editable_run=editable_run, model=model, environment=environment,
                   parameters=parameters, task_keys=task_keys, seed_recipe_id=seed_recipe_id,
                   seed_rule_parameters=seed_rule_parameters,
                   trained_on_override_reason=allow_crops_the_model_was_not_trained_on)
        for target in targets
    ]
    return {"chain_id": CHAIN_ID, "campaign_dir": str(campaign_dir), "model_run_id": model.run_id,
            "model_status_at_seal": model.status, "verified_files": files,
            "prompt_recipe_id": model.prompt_recipe_id, "seed_recipe_id": seed_recipe_id,
            "seed_recipe": prompt_recipe(seed_recipe_id).as_record(),
            "seed_rule_parameters": rule_parameters,
            "seed_rule_parameter_defaults": rule_defaults,
            "seed_rule_parameters_not_default": rule_differing,
            "inference_parameters": dict(parameters), "sealed": sealed}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", type=Path, required=True,
                        help="Registry SQLite file; opened read-only. Required; there is no default.")
    parser.add_argument("--campaign-dir", type=Path, required=True,
                        help="Campaign folder; tasks/ is written inside it.")
    parser.add_argument("--intermediate-dir", type=Path, required=True,
                        help="Existing shared folder for the infer step's job intermediates.")
    parser.add_argument("--training-zarr", type=Path, action="append", default=[],
                        help="A registered per-recording training store; repeatable.")
    parser.add_argument("--dataset-id", action="append", default=[],
                        help="A registered per-recording training store by dataset id; repeatable.")
    parser.add_argument("--crop-run", required=True)
    parser.add_argument("--model-run-id", required=True, help="Registered promptable model run id.")
    parser.add_argument("--model-weights-sha256", required=True,
                        help="The model's registered weights sha256, named explicitly.")
    parser.add_argument("--seed-run", required=True, help="subject_mask_runs/<name> to write.")
    parser.add_argument("--editable-run", required=True, help="refined_subject_masks_runs/<name> to write.")
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="default: the model's prompt recipe's")
    parser.add_argument("--part-outside-body-max-fraction", type=float, default=None,
                        help="default: the model's prompt recipe's")
    parser.add_argument("--seed-recipe", default=None,
                        help="Write the seed with this recipe's rules, schema and labels in place of "
                             "the model's registered recipe's. Allowed only when its prompts are "
                             "exactly the registered recipe's. Both ids are sealed.")
    parser.add_argument("--seed-rule-parameter", metavar="NAME=VALUE", action="append", default=[],
                        help="Seal this value of one of the seed recipe's rule parameters in place of "
                             "the recipe's default; repeatable. For "
                             "sam3_text_prompts_eyes_rostral_caudal_v1: rostral_distance_min, "
                             "rostral_distance_max, caudal_distance_min, caudal_distance_max, "
                             "chamber_min_distance_gap, eyes_area_ratio_max, "
                             "eye_separation_over_sqrt_body_area_min, "
                             "eye_separation_over_sqrt_body_area_max. The left/right recipe has none.")
    parser.add_argument("--allow-crops-the-model-was-not-trained-on", metavar="REASON", default=None,
                        help="Seal a store whose crop size or pixel contract name is not in the "
                             "model's trained_on_crops, and record that, with this reason, in the "
                             "task, the report and the seed run. A crop run with no pixel contract "
                             "is still refused.")
    args = parser.parse_args(argv)
    from fisheye.registry.write_policy import running_inside_lsf_job

    if running_inside_lsf_job():
        print("refused: tasks are sealed on the workstation, never inside an LSF job", file=sys.stderr)
        return 65
    try:
        result = seal(
            registry=args.registry.expanduser().resolve(),
            campaign_dir=args.campaign_dir.expanduser().resolve(),
            intermediate_dir=args.intermediate_dir.expanduser(),
            stores=args.training_zarr, dataset_ids=args.dataset_id, crop_run=args.crop_run,
            model_run_id=args.model_run_id, model_weights_sha256=args.model_weights_sha256,
            seed_run=args.seed_run, editable_run=args.editable_run,
            score_threshold=args.score_threshold,
            part_outside_body_max_fraction=args.part_outside_body_max_fraction,
            seed_recipe=args.seed_recipe,
            seed_rule_parameters=parse_seed_rule_parameter_options(args.seed_rule_parameter),
            allow_crops_the_model_was_not_trained_on=args.allow_crops_the_model_was_not_trained_on,
        )
    except (SealRefused, models.PromptableMaskModelError, FlowConfigError, FileExistsError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 65
    for name, values in sorted(result["seed_rule_parameters_not_default"].items()):
        print(f"note: seed rule parameter {name} is sealed as {values['sealed']!r}; recipe "
              f"{result['seed_recipe_id']!r} defaults to {values['default']!r}. Every task of this "
              "sealing carries it; the seed runs will record it.", file=sys.stderr)
    for item in result["sealed"]:
        if item["trained_on_override_note"]:
            print(f"note: {item['task_id']}: OVERRIDE USED: {item['trained_on_override_note']}. The task "
                  "is sealed with this record; the seed run will carry it.", file=sys.stderr)
        if item["compression_note"]:
            print(f"note: {item['task_id']}: {item['compression_note']}. The task is sealed; the seed "
                  "run will record this.", file=sys.stderr)
        if item["crop_row_naming_note"]:
            print(f"note: {item['task_id']}: {item['crop_row_naming_note']}. The task is sealed "
                  "with this row naming; the seed run will record it.", file=sys.stderr)
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
