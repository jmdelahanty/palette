"""Validate a promptable-model mask seed run (``subject_mask_runs/<run>``).

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md ("The chain").

No validator existed for a raw ``subject_mask_runs`` run. This one is for the
seed runs written by ``fisheye.segmentation.seed_subject_masks_promptable``
only: it checks schema and channel availability, row identity against the
crop run (``crop.frame_indices[source_crop_row_ids] == frame_indices``),
dense masks and probabilities, per-row per-component validity and its
consistency with the masks, per-component provenance, the completion marker,
the payload digest the writer sealed, and that the run was made by the model
the task sealed. For a run of the current method it also checks the recorded
crop source (``seed_crop_source``: pixel contract, the compression of the
crops as the normalised rule record, and which crop rows have a named pixel
format) against the crop run and, when given, against the sealed task, and
that the rows without a named pixel format, and only they, are empty with
the reason ``crop_pixels_not_named`` on every component. The schema, labels
and rules a run is held to are those of the recipe that made it: the model's
prompt recipe, or the seed recipe the run's model binding names beside it
(``seed_recipe_id``; design:
docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md). A run
sealed with the recorded trained-on override carries that record
(``seed_trained_on_override``), checked against the crop run and, when given,
the sealed task. The crop run is read
as the sealing command and the seed writer read it, so a crop run of the
acquisition-hybrid provider must still pass the crop publication validator.
The record's encoder description (``crop_source_compression_detail``) must be
present and is not compared. It returns a 64-hex digest of what it checked.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .promptable_mask_prompt_recipes import (
    LAYOUT_LEFT_RIGHT,
    PART_OUTSIDE_BODY_RULE,
    SeedRuleParameterError,
    UnknownPromptRecipe,
    effective_inference_parameters,
    effective_seed_rule_parameters,
    prompt_recipe,
    seed_rule_parameters_json,
)
from .subject_mask_seed_crop_source import (
    SEED_CROP_SOURCE_ATTR,
    SeedCropSourceRefused,
    compared_seed_crop_source_record,
    compression_record_json,
    row_naming_json,
    seed_crop_source,
    seed_crop_source_record,
)
from ..shared.subject_mask_seed_validity import (
    SEED_METHOD_PREFIX,
    SEED_RUN_SEMANTICS,
    SEED_TRAINED_ON_OVERRIDE_ATTR,
    SEED_VALID_ARRAY,
    SEED_VALIDITY_CONTRACT_ATTR,
)
from ..shared.zarr_run_completion import (
    RUN_COMPLETED_AT_ATTR,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)

SEED_LABEL_SCHEMA_ID = "subject_v1_lr"
SEED_MASK_LABELS = ("subject_body", "eye_left", "eye_right", "swim_bladder")
# v2 (2026-12-22): eye and swim bladder instances lying mostly outside the
# accepted body are dropped before counting, and no part is seeded on a row
# without a valid body. v1 runs were only ever written to scratch copies.
# v3 (2026-12-23): a row whose eye sides would come from the body-centroid
# fallback seeds no eye (heading_reference_fallback), and the eye rule refuses
# ambiguous geometry with the recipe's three limits (eyes_overlap,
# heading_too_short, eyes_not_across_heading). v2 runs were scratch only.
# v4 (2026-12-24): the seeding rules are v3's, unchanged. A v4 run also
# records the crop run's pixel contract and the compression of its crops
# (``seed_crop_source``), and the validator requires that record. v3 runs
# exist in production stores (the 16 November 2026 stores) without it; they
# stay valid as written and are not required to carry it.
# Still v4 (2026-12-24, before any v4 run was written): pixel formats are
# named by crop row. A crop row without a named pixel format is seeded empty
# and not valid on all four components (``crop_pixels_not_named``), whatever
# the model detected there; the record carries the row naming. Rows with a
# named pixel format are seeded by the v3 rules, unchanged.
# Still v4 (2026-12-25, still before any v4 run): the record's compression is
# the normalised rule record, with the encoder description beside it, and it
# says whether the crop publication validator ran on the crop run.
SEED_METHOD = f"{SEED_METHOD_PREFIX}v4"
SEED_METHODS_WITHOUT_CROP_SOURCE = (f"{SEED_METHOD_PREFIX}v3",)
# PART_OUTSIDE_BODY_RULE (defined with the recipes, re-exported here) is
# applied against the accepted body only, before the count rules.
# Still v4 (2026-12-25, still before any v4 run): a run may be made with a
# seed recipe other than the model's prompt recipe (same prompts, other
# rules, possibly another schema). The method stays v4: it names the writer
# and what a run must record; the rules are those of the recipe the model
# binding names (``seed_recipe_id`` when present, else ``prompt_recipe_id``),
# so a run says unambiguously which recipe made it. A v3 run names no seed
# recipe and is always of the left/right layout.
TRAINED_ON_OVERRIDE_NOT_USED_JSON = '{"used":false}'
TRAINED_ON_OVERRIDE_FIELDS = ("used", "reason", "model_trained_on_crops", "store_crop")
TRAINED_ON_OVERRIDE_STORE_CROP_FIELDS = (
    "roi_height", "roi_width", "pixel_contract", "compression_status")
SEED_MODEL_BINDING_ATTR = "seed_model_binding"
SEED_PAYLOAD_DIGEST_ATTR = "seed_payload_sha256"
SEED_INTERMEDIATE_ATTR = "seed_intermediate"
SEED_REASON_ARRAY = "seed_reason_code"
MODEL_STATUSES_AT_SEAL = ("awaiting_promotion", "success")
# Per-row, per-component reason codes. 0 means the component was seeded.
SEED_REASON_LABELS: dict[int, str] = {
    0: "seeded",
    1: "no_detection",
    2: "too_many_detections",
    3: "one_eye_only",
    4: "eyes_coincident",
    5: "heading_undefined",
    6: "eyes_on_heading_axis",
    # An eye or swim bladder instance was detected, but no body was accepted
    # on the row, so containment in the body could not be checked.
    7: "body_unavailable",
    # Eye-rule refusals for ambiguous geometry (assignment method v2).
    8: "eyes_overlap",
    9: "heading_too_short",
    10: "eyes_not_across_heading",
    # Both eyes left empty because no swim bladder was seeded and the side
    # would come from the body centroid (measured 2 wrong in 296, against 0 in
    # about 3,800 with the bladder).
    11: "heading_reference_fallback",
    # The bladder reference lies ahead of the eyes relative to the body.
    12: "heading_not_away_from_body",
    # The crop row's pixels have no named pixel format (a full-frame fallback
    # row of an acquisition crop run): nothing is seeded on any component of
    # the row, whatever the model detected. Only in runs that record
    # ``seed_crop_source``.
    13: "crop_pixels_not_named",
    # 14-19: only in runs of the rostral/caudal layout
    # (``sam3_text_prompts_eyes_rostral_caudal_v1``); 14-18 on the two chamber
    # components, 19 on ``eyes_both``. Two swim bladder instances overlap more
    # than the recipe allows.
    14: "swim_bladders_overlap",
    # Two instances whose distances from the eyes differ by less than the
    # recipe's minimum gap: which is rostral is not decided.
    15: "chambers_too_close",
    # One instance was found and named as the other chamber; this chamber is
    # an empty seed the labeler draws or marks absent.
    16: "chamber_not_detected",
    # Swim bladder instances were found, but the row has no valid ``eyes_both``
    # to measure their distance from (the body centroid is never used instead).
    17: "eye_reference_unavailable",
    # One or two instances whose distances from the eyes do not lie in the
    # recipe's rostral and caudal windows: neither chamber is named.
    18: "chamber_ambiguous",
    # Two eye instances that are not plausibly the two eyes (too unequal in
    # area, or too close or too far apart for the body): ``eyes_both`` is not
    # seeded, and so no chamber is.
    19: "eyes_implausible",
}
SEED_REASON_CODES = {label: code for code, label in SEED_REASON_LABELS.items()}
# The codes a run of the left/right layout may hold and lists in its
# ``seed_validity_contract.reason_labels``: what such runs always had.
LEFT_RIGHT_REASON_CODES = tuple(range(14))
CROP_PIXELS_NOT_NAMED_REASON = "crop_pixels_not_named"
# Arrays covered by the sealed payload digest, in this order.
SEED_PAYLOAD_ARRAYS = ("masks_roi", "mask_probs_roi", SEED_VALID_ARRAY, SEED_REASON_ARRAY)


def rows_without_named_crop_pixels(root: Any, refined_run: str) -> list[int]:
    """Rows of an editable run whose seed wrote them as ``crop_pixels_not_named``. Reads only.

    ``root`` is the store's root group and ``refined_run`` the name of a run
    under ``refined_subject_masks_runs``. The editable run names the seed it
    was made from (its ``seed_validity`` record); the seed stores a reason per
    row and component, and a row without named crop pixels carries this reason
    on every component. Such a row is not seeded, is not offered to a labeler
    and cannot be exported, so the task builder leaves it out of every task
    and the labeling review does not wait for it. One function for both, so
    the two cannot disagree. Empty for a run that is absent, was not made from
    a seed, or whose seed stores no reasons.
    """

    try:
        refined = root["refined_subject_masks_runs"][str(refined_run)]
    except KeyError:
        return []
    record = refined.attrs.get("seed_validity")
    if not isinstance(record, Mapping) or record.get("source_stage") != "subject_mask_runs":
        return []
    return seed_rows_without_named_crop_pixels(root, str(record.get("source_run")))


def seed_rows_without_named_crop_pixels(root: Any, subject_run: str) -> list[int]:
    """Rows a run under ``subject_mask_runs`` wrote as ``crop_pixels_not_named``. Reads only.

    Empty for a run that is absent or stores no seed reasons (a run that is
    not a mask seed).
    """

    try:
        seed = root["subject_mask_runs"][str(subject_run)]
    except KeyError:
        return []
    if SEED_REASON_ARRAY not in seed:
        return []
    reasons = np.asarray(seed[SEED_REASON_ARRAY][:])
    code = SEED_REASON_CODES[CROP_PIXELS_NOT_NAMED_REASON]
    return [int(row) for row in np.flatnonzero((reasons == code).any(axis=1))]
_PROVENANCE_REQUIRED = (
    "source_stage", "source_run", "source_method", "source_channels", "source_crop_run",
)
_DIGEST_ROW_BLOCK = 64


class SubjectMaskSeedValidationError(ValueError):
    """The seed run is not a valid seed of the sealed crop run and model."""


def seed_payload_sha256(run_group: Any) -> str:
    """Digest of the seed's payload arrays as stored (row blocks, C order)."""

    digest = hashlib.sha256()
    for name in SEED_PAYLOAD_ARRAYS:
        array = run_group[name]
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(np.dtype(array.dtype).str.encode("ascii") + b"\0")
        digest.update(json.dumps([int(v) for v in array.shape]).encode("ascii") + b"\0")
        rows = int(array.shape[0])
        for start in range(0, rows, _DIGEST_ROW_BLOCK):
            block = np.ascontiguousarray(np.asarray(array[start:start + _DIGEST_ROW_BLOCK]))
            digest.update(block.tobytes(order="C"))
    return digest.hexdigest()


def _digest(document: Any) -> str:
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fail(message: str) -> None:
    raise SubjectMaskSeedValidationError(message)


def _exact(group: Any, name: str, *, dtype: Any, shape: tuple[int, ...], label: str) -> Any:
    if name not in group:
        _fail(f"{label}/{name} is missing")
    array = group[name]
    if np.dtype(array.dtype) != np.dtype(dtype) or tuple(int(v) for v in array.shape) != shape:
        _fail(f"{label}/{name} must be {shape} {np.dtype(dtype)}; got "
              f"{tuple(array.shape)} {np.dtype(array.dtype)}")
    return array


def require_published_run_view(store: Path | str, *, stage: str, run_name: str) -> str:
    """Refuse a run that a consolidated store root does not yet show as complete.

    A training store is a mutable archive, so writers and this validator read
    it unconsolidated (AGENTS.md, "Consolidated Metadata Read Policy"). A store
    root may still carry consolidated metadata for readers that use it; then the
    writer re-consolidates as its last step, and until it has, the run is only
    half published (a job killed between ``mark_run_complete`` and the
    consolidation). Returns ``"unconsolidated_store"`` when the root carries no
    consolidated metadata, else ``"consolidated_view_complete"`` once the
    consolidated view shows ``stage/run_name`` complete with the same
    completion timestamp as the direct metadata.
    """

    import zarr

    store = Path(store)
    try:
        root_meta = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _fail(f"store root metadata unreadable: {exc}")
    if root_meta.get("consolidated_metadata") is None:
        return "unconsolidated_store"
    direct = zarr.open_group(str(store), mode="r", use_consolidated=False)
    view = zarr.open_group(str(store), mode="r", use_consolidated=True)
    label = f"{stage}/{run_name}"
    try:
        shown = dict(view[stage][run_name].attrs)
    except KeyError:
        _fail(f"{label} is not in the store's consolidated metadata: the run was not published "
              "(re-consolidate the store root)")
    written = dict(direct[stage][run_name].attrs)
    if (shown.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE
            or shown.get(RUN_COMPLETED_AT_ATTR) != written.get(RUN_COMPLETED_AT_ATTR)):
        _fail(f"{label}: the store's consolidated metadata shows it as "
              f"{shown.get(RUN_COMPLETION_STATUS_ATTR)!r}, not the completed run: the run was not "
              "published (re-consolidate the store root)")
    return "consolidated_view_complete"


def _checked_crop_source(
    recorded: Any,
    crop: Any,
    *,
    store: Path,
    label: str,
    crop_run: str,
    crop_pixel_contract: str | None,
    crop_source_compression: str | None,
    crop_row_naming: str | None,
) -> tuple[dict[str, Any], np.ndarray]:
    """The run's ``seed_crop_source`` record, equal to the crop run's and the sealed task's.

    Also returns the crop run's named rows (one bool per crop row), whose
    digest the record was just compared with. The crop run is read through
    ``seed_crop_source``, so a crop run of the acquisition-hybrid provider
    must still pass the crop publication validator. The record's
    ``crop_source_compression_detail`` must be present and is not compared.
    """

    if not isinstance(recorded, Mapping):
        _fail(f"{label} carries no {SEED_CROP_SOURCE_ATTR} (the crop run's pixel contract and "
              "the compression of its crops)")
    recorded = dict(recorded)
    try:
        source = seed_crop_source(crop, run_id=crop_run, store=store)
    except SeedCropSourceRefused as exc:
        _fail(f"{label}: its crop run can no longer be read as a seed source: {exc}")
    compared = recorded.get("compared_to_sealed_task")
    if not isinstance(compared, bool):
        _fail(f"{label} {SEED_CROP_SOURCE_ATTR} does not say whether it was compared to a sealed task")
    expected = compared_seed_crop_source_record(
        seed_crop_source_record(source, crop_run=crop_run, compared_to_sealed_task=compared))
    full_record, recorded = recorded, compared_seed_crop_source_record(recorded)
    if recorded != expected:
        differing = sorted(key for key in set(recorded) | set(expected)
                           if recorded.get(key) != expected.get(key))
        _fail(f"{label} {SEED_CROP_SOURCE_ATTR} differs from crop_runs/{crop_run} in {differing}: "
              f"recorded {({key: recorded.get(key) for key in differing})!r}, the crop run gives "
              f"{({key: expected.get(key) for key in differing})!r}")
    if len({crop_pixel_contract is None, crop_source_compression is None,
            crop_row_naming is None}) != 1:
        _fail("the sealed crop pixel contract, crop source compression and crop row naming go together")
    if crop_source_compression is not None:
        if recorded["pixel_contract"] != str(crop_pixel_contract):
            _fail(f"{label} records pixel contract {recorded['pixel_contract']!r}; the task sealed "
                  f"{str(crop_pixel_contract)!r}")
        recorded_json = compression_record_json(recorded["crop_source_compression"])
        if recorded_json != str(crop_source_compression):
            _fail(f"{label} records crop source compression {recorded_json}; the task sealed "
                  f"{crop_source_compression}")
        recorded_naming = row_naming_json(recorded["row_naming"])
        if recorded_naming != str(crop_row_naming):
            _fail(f"{label} records crop row naming {recorded_naming}; the task sealed "
                  f"{crop_row_naming}")
        if not compared:
            _fail(f"{label} was written without the sealed crop source to compare against")
    return full_record, np.asarray(source["named_rows"], dtype=bool)


def trained_on_override_json(record: Mapping[str, Any]) -> str:
    """Canonical JSON of a trained-on override record (the sealed task value)."""

    return json.dumps(dict(record), sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_trained_on_override_json(text: str) -> dict[str, Any] | None:
    """The sealed override record, or None for the fixed "not used" value. ``ValueError`` if malformed."""

    if str(text) == TRAINED_ON_OVERRIDE_NOT_USED_JSON:
        return None
    try:
        record = json.loads(str(text))
    except ValueError as exc:
        raise ValueError(f"trained-on override is not JSON: {exc}") from exc
    check_trained_on_override_record(record)
    if trained_on_override_json(record) != str(text):
        raise ValueError("trained-on override is not canonical JSON (sorted keys, no whitespace)")
    return record


def check_trained_on_override_record(record: Any) -> None:
    """``ValueError`` unless ``record`` is a used override with exactly its fields."""

    if not isinstance(record, Mapping) or set(record) != set(TRAINED_ON_OVERRIDE_FIELDS):
        raise ValueError(f"trained-on override must hold exactly {list(TRAINED_ON_OVERRIDE_FIELDS)}")
    if record["used"] is not True:
        raise ValueError(f"a trained-on override that was not used is written {TRAINED_ON_OVERRIDE_NOT_USED_JSON}")
    if not isinstance(record["reason"], str) or not record["reason"].strip():
        raise ValueError("trained-on override carries no reason")
    trained = record["model_trained_on_crops"]
    if not isinstance(trained, list) or not all(isinstance(item, Mapping) for item in trained):
        raise ValueError("trained-on override must list the model's trained_on_crops")
    crop = record["store_crop"]
    if not isinstance(crop, Mapping) or set(crop) != set(TRAINED_ON_OVERRIDE_STORE_CROP_FIELDS):
        raise ValueError(
            f"trained-on override store_crop must hold exactly {list(TRAINED_ON_OVERRIDE_STORE_CROP_FIELDS)}")
    wanted = {key: crop[key] for key in ("roi_height", "roi_width", "pixel_contract")}
    if wanted in [dict(item) for item in trained]:
        raise ValueError("trained-on override names a crop the model was trained on: no override is needed")


def trained_on_override_store_crop(*, roi_height: int, roi_width: int, crop_source: Mapping[str, Any]) -> dict[str, Any]:
    """The store's crop as an override records it, from a ``seed_crop_source`` record."""

    return {"roi_height": int(roi_height), "roi_width": int(roi_width),
            "pixel_contract": str(crop_source["pixel_contract"]),
            "compression_status": str(crop_source["crop_source_compression"]["status"])}


def seed_recipe_of_binding(binding: Mapping[str, Any], *, method: Any, label: str):
    """(model's prompt recipe, the recipe whose rules made the run) from a run's model binding.

    The binding names ``seed_recipe_id`` only when the seed recipe is not the
    model's prompt recipe; it must then be a known recipe with the same
    prompts, in a run of the current method.
    """

    try:
        model_recipe = prompt_recipe(str(binding.get("prompt_recipe_id")))
    except UnknownPromptRecipe as exc:
        _fail(f"{label} model binding: {exc}")
    if "seed_recipe_id" not in binding:
        return model_recipe, model_recipe
    try:
        seed_recipe = prompt_recipe(str(binding["seed_recipe_id"]))
    except UnknownPromptRecipe as exc:
        _fail(f"{label} model binding seed recipe: {exc}")
    if seed_recipe.recipe_id == model_recipe.recipe_id:
        _fail(f"{label} model binding names seed recipe {seed_recipe.recipe_id!r}, which is its prompt "
              "recipe: a run made with the model's own recipe names no seed recipe")
    if seed_recipe.prompts != model_recipe.prompts:
        _fail(f"{label} seed recipe {seed_recipe.recipe_id!r} has other prompts than the model's "
              f"recipe {model_recipe.recipe_id!r}")
    if method != SEED_METHOD:
        _fail(f"{label} was written by {method!r}, which names no seed recipe")
    return model_recipe, seed_recipe


def validate_subject_mask_seed_run(
    store: Path | str,
    *,
    run: str,
    crop_run: str,
    model_run_id: str,
    weights_sha256: str,
    model_status_at_seal: str,
    score_threshold: float | None = None,
    part_outside_body_max_fraction: float | None = None,
    base_weights_sha256: str | None = None,
    environment_identity_sha256: str | None = None,
    prompt_recipe_id: str | None = None,
    intermediate_path: Path | str | None = None,
    crop_pixel_contract: str | None = None,
    crop_source_compression: str | None = None,
    crop_row_naming: str | None = None,
    seed_recipe_id: str | None = None,
    trained_on_override: str | None = None,
    seed_rule_parameters: str | None = None,
) -> str:
    """Return the evidence digest of a valid seed run, or raise why not.

    A run of a recipe with seed rule parameters records the values it was
    seeded with (``seed_model_binding.seed_rule_parameters``): they must be a
    complete, consistent set for the recipe, and the run's rows are held to
    THEM, not to the recipe's defaults. ``seed_rule_parameters`` (canonical
    JSON), when given, is the sealed task's and must be exactly the recorded
    set (``{}`` for a left/right run, which records none).

    The run is held to the schema, labels and rules of its seed recipe: the
    recipe its model binding names as ``seed_recipe_id``, or, when it names
    none, its prompt recipe. ``seed_recipe_id``, when given, is the sealed
    task's and must be that recipe. ``trained_on_override`` (canonical JSON),
    when given, is the sealed task's: the fixed "not used" value requires a
    run with no ``seed_trained_on_override``; a used override must be the
    run's record exactly. A recorded override must describe the crop run as
    it is (size, contract name, compression status) and a crop the model's
    listed ``trained_on_crops`` do not include.

    ``base_weights_sha256``, ``environment_identity_sha256`` and
    ``prompt_recipe_id``, when given, are the sealed task's and must be the
    ones the run's model binding records. ``intermediate_path``, when given,
    is the sealed job intermediate: the run must record that path, and the
    file there is re-hashed and must have the sha256 the run recorded (the
    ``seed`` step cannot be given the intermediate's digest as a sealed task
    key, because it is known only after ``infer`` ran; this is how the seed run
    is bound to the infer output instead).

    ``score_threshold`` and ``part_outside_body_max_fraction`` are the sealed
    task's: the run must record exactly those, and every valid eye and swim
    bladder seed must lie in a valid body within that fraction. Left out,
    they are the defaults of the prompt recipe the run records.

    A run of the current method must record ``seed_crop_source`` equal to
    what the crop run gives now, the row naming (counts, reasons and the
    digest of the named rows) included and the encoder description
    (``crop_source_compression_detail``) left out of the comparison; its crop
    run, when of the acquisition-hybrid provider, must pass the crop
    publication validator. ``crop_pixel_contract``,
    ``crop_source_compression`` and ``crop_row_naming`` (canonical JSON), when
    given, are the sealed task's: the record must hold exactly those and say
    the writer compared them. Every row whose crop row has no named pixel
    format must carry ``crop_pixels_not_named`` on all four components (so it
    is empty and not valid), and no other row may carry that reason. A v3 run
    (``SEED_METHODS_WITHOUT_CROP_SOURCE``) carries no such record and
    validates as it always did: it may not hold that reason, and it cannot
    satisfy a task that sealed a crop source.
    """

    from ..shared.zarr_helpers import open_zarr_group_direct

    store = Path(store)
    if not (store / "zarr.json").is_file():
        _fail(f"store is absent: {store}")
    root = open_zarr_group_direct(store, mode="r")
    label = f"subject_mask_runs/{run}"
    try:
        group = root["subject_mask_runs"][str(run)]
    except KeyError:
        _fail(f"{label} is absent")
    try:
        crop = root["crop_runs"][str(crop_run)]
    except KeyError:
        _fail(f"crop_runs/{crop_run} is absent")
    attrs = dict(group.attrs)

    if attrs.get(RUN_COMPLETION_STATUS_ATTR) != RUN_STATUS_COMPLETE:
        _fail(f"{label} is not marked complete ({attrs.get(RUN_COMPLETION_STATUS_ATTR)!r})")
    published_view = require_published_run_view(store, stage="subject_mask_runs", run_name=str(run))
    if attrs.get("stage_selector_eligible") is not False:
        _fail(f"{label} must be selector-ineligible (a seed is a candidate)")
    method = attrs.get("method")
    if (method != SEED_METHOD and method not in SEED_METHODS_WITHOUT_CROP_SOURCE) or (
            attrs.get("run_semantics") != SEED_RUN_SEMANTICS):
        _fail(f"{label} is not a promptable seed run (method {method!r})")
    # The schema and labels of the recipe that made the run (left/right unless
    # the model binding names a recipe of another layout; a binding that
    # cannot be read is refused below, after the left/right check).
    schema_id, mask_labels = SEED_LABEL_SCHEMA_ID, SEED_MASK_LABELS
    peeked = attrs.get(SEED_MODEL_BINDING_ATTR)
    if isinstance(peeked, Mapping):
        try:
            layout_recipe = prompt_recipe(str(peeked.get("seed_recipe_id", peeked.get("prompt_recipe_id"))))
            schema_id, mask_labels = layout_recipe.label_schema_id, layout_recipe.mask_labels
        except UnknownPromptRecipe:
            pass
    if attrs.get("label_schema_id") != schema_id:
        _fail(f"{label} label_schema_id is {attrs.get('label_schema_id')!r}, not {schema_id!r}")
    if [str(v) for v in attrs.get("mask_labels") or []] != list(mask_labels):
        _fail(f"{label} mask_labels are {attrs.get('mask_labels')!r}")
    # The seed's own crop binding, which prepare_refined_subject_run follows.
    seeded_from = attrs.get("source_crop_run")
    if seeded_from != str(crop_run):
        _fail(f"{label} was made from crop run {seeded_from!r}, not {crop_run!r}")

    # Model binding: exactly the model the task sealed.
    binding = attrs.get(SEED_MODEL_BINDING_ATTR)
    if not isinstance(binding, Mapping):
        _fail(f"{label} carries no {SEED_MODEL_BINDING_ATTR}")
    for key, expected in (
        ("registered_run_id", str(model_run_id)),
        ("weights_sha256", str(weights_sha256)),
        ("model_status_at_seal", str(model_status_at_seal)),
    ):
        if str(binding.get(key)) != expected:
            _fail(f"{label} model binding {key} is {binding.get(key)!r}; the task sealed {expected!r}")
    # ``recipe`` is the model's (its prompts); ``seed_recipe`` holds the rules.
    recipe, seed_recipe = seed_recipe_of_binding(binding, method=method, label=label)
    left_right = seed_recipe.layout == LAYOUT_LEFT_RIGHT
    if binding.get("prompts") != [list(item) for item in recipe.prompts]:
        _fail(f"{label} model binding prompts differ from recipe {recipe.recipe_id!r}")
    if seed_recipe_id is not None and seed_recipe.recipe_id != str(seed_recipe_id):
        _fail(f"{label} was made with seed recipe {seed_recipe.recipe_id!r}; the task sealed "
              f"{str(seed_recipe_id)!r}")
    if not left_right and method != SEED_METHOD:
        _fail(f"{label} was written by {method!r}, which cannot make a {seed_recipe.label_schema_id!r} run")
    if binding.get("seed_rules") != seed_recipe.seed_rules() or ("seed_rules" in binding) == left_right:
        _fail(f"{label} records seed rules {binding.get('seed_rules')!r}, not recipe "
              f"{seed_recipe.recipe_id!r}'s {seed_recipe.seed_rules()!r}")
    recorded_parameters = binding.get("seed_rule_parameters")
    if left_right:
        if "seed_rule_parameters" in binding:
            _fail(f"{label} records seed rule parameters, which recipe {seed_recipe.recipe_id!r} does not have")
        recorded_parameters = {}
    else:
        try:
            if not isinstance(recorded_parameters, Mapping):
                raise SeedRuleParameterError("none recorded")
            complete = effective_seed_rule_parameters(seed_recipe.recipe_id, recorded_parameters)
            if dict(recorded_parameters) != complete:
                raise SeedRuleParameterError(f"they must name exactly {sorted(complete)}")
        except SeedRuleParameterError as exc:
            _fail(f"{label} seed rule parameters {recorded_parameters!r} are not a set recipe "
                  f"{seed_recipe.recipe_id!r} can be seeded with: {exc}")
    if seed_rule_parameters is not None and seed_rule_parameters_json(
            recorded_parameters) != str(seed_rule_parameters):
        _fail(f"{label} was seeded with seed rule parameters {seed_rule_parameters_json(recorded_parameters)}; "
              f"the task sealed {seed_rule_parameters}")
    # The rules as this run applied them: the recipe with the run's own parameters.
    applied_recipe = seed_recipe.with_seed_rule_parameters(recorded_parameters)
    effective = effective_inference_parameters(
        seed_recipe.recipe_id,
        score_threshold=score_threshold,
        part_outside_body_max_fraction=part_outside_body_max_fraction,
    )
    score_threshold = effective["score_threshold"]
    part_outside_body_max_fraction = effective["part_outside_body_max_fraction"]
    for key, expected_number in (
        ("score_threshold", score_threshold),
        ("part_outside_body_max_fraction", part_outside_body_max_fraction),
    ):
        try:
            recorded_number = float(binding.get(key))
        except (TypeError, ValueError):
            recorded_number = None
        if recorded_number is None or recorded_number != float(expected_number):
            _fail(f"{label} recipe {key} is {binding.get(key)!r}; the task sealed {expected_number!r}")
    if binding.get("eye_rule_limits") != seed_recipe.eye_rule_limits():
        _fail(f"{label} records eye-rule limits {binding.get('eye_rule_limits')!r}, not recipe "
              f"{seed_recipe.recipe_id!r}'s {seed_recipe.eye_rule_limits()!r}")
    if binding.get("seed_method") != method or binding.get("part_outside_body_rule") != PART_OUTSIDE_BODY_RULE:
        _fail(f"{label} records seed method {binding.get('seed_method')!r} and part rule "
              f"{binding.get('part_outside_body_rule')!r}, not this validator's")
    max_outside = float(part_outside_body_max_fraction)
    if binding.get("model_status_at_seal") not in MODEL_STATUSES_AT_SEAL:
        _fail(f"{label} model_status_at_seal {binding.get('model_status_at_seal')!r} is not allowed")
    for key in ("base_weights_sha256", "environment_identity_sha256", "weights_sha256"):
        value = str(binding.get(key) or "")
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            _fail(f"{label} model binding {key} is not a sha256")
    for key, sealed_value in (
        ("base_weights_sha256", base_weights_sha256),
        ("environment_identity_sha256", environment_identity_sha256),
        ("prompt_recipe_id", prompt_recipe_id),
    ):
        if sealed_value is not None and str(binding.get(key)) != str(sealed_value):
            _fail(f"{label} model binding {key} is {binding.get(key)!r}; the task sealed {sealed_value!r}")
    intermediate = attrs.get(SEED_INTERMEDIATE_ATTR)
    if not isinstance(intermediate, Mapping) or len(str(intermediate.get("file_sha256") or "")) != 64:
        _fail(f"{label} does not record the intermediate it was made from")
    if intermediate_path is not None:
        sealed_path = Path(intermediate_path)
        if str(intermediate.get("path")) != str(sealed_path):
            _fail(f"{label} was made from intermediate {intermediate.get('path')!r}, not the sealed "
                  f"{str(sealed_path)!r}")
        if not sealed_path.is_file():
            _fail(f"the sealed intermediate is absent, so the seed run cannot be checked against it: {sealed_path}")
        file_digest = hashlib.sha256()
        with sealed_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                file_digest.update(chunk)
        if file_digest.hexdigest() != str(intermediate["file_sha256"]):
            _fail(f"the sealed intermediate now has sha256 {file_digest.hexdigest()}; {label} was made "
                  f"from {intermediate['file_sha256']}")

    # Crop source: pixel contract and the compression of the crops.
    crop_source: dict[str, Any] | None = None
    crop_named_rows: np.ndarray | None = None
    sealed_given = (crop_pixel_contract is not None or crop_source_compression is not None
                    or crop_row_naming is not None)
    if method == SEED_METHOD:
        crop_source, crop_named_rows = _checked_crop_source(
            attrs.get(SEED_CROP_SOURCE_ATTR), crop, store=Path(store), label=label, crop_run=str(crop_run),
            crop_pixel_contract=crop_pixel_contract, crop_source_compression=crop_source_compression,
            crop_row_naming=crop_row_naming,
        )
    elif sealed_given:
        _fail(f"{label} was written by {method!r}, which records no crop source; the task sealed one")

    # Shapes and row identity against the crop run.
    if "roi_images" not in crop or "frame_indices" not in crop:
        _fail(f"crop_runs/{crop_run} lacks roi_images or frame_indices")
    crop_rows, height, width = (int(v) for v in crop["roi_images"].shape)
    if "masks_roi" not in group:
        _fail(f"{label}/masks_roi (dense masks) is missing")
    rows = int(group["masks_roi"].shape[0])
    components = len(mask_labels)
    masks = _exact(group, "masks_roi", dtype=np.uint8, shape=(rows, components, height, width), label=label)
    probs = _exact(group, "mask_probs_roi", dtype=np.float16, shape=(rows, components, height, width), label=label)
    valid = np.asarray(_exact(group, SEED_VALID_ARRAY, dtype=bool, shape=(rows, components), label=label)[:])
    reasons = np.asarray(_exact(group, SEED_REASON_ARRAY, dtype=np.uint8, shape=(rows, components), label=label)[:])
    available = np.asarray(_exact(group, "available_channels", dtype=bool, shape=(components,), label=label)[:])
    if not available.all():
        _fail(f"{label} available_channels must all be true")
    row_ids = np.asarray(_exact(group, "source_crop_row_ids", dtype=np.int64, shape=(rows,), label=label)[:])
    frame_indices = np.asarray(group["frame_indices"][:]) if "frame_indices" in group else None
    if frame_indices is None or frame_indices.shape != (rows,):
        _fail(f"{label}/frame_indices must have {rows} rows")
    if rows and (row_ids.min() < 0 or row_ids.max() >= crop_rows):
        _fail(f"{label}/source_crop_row_ids name rows outside crop_runs/{crop_run}")
    crop_frames = np.asarray(crop["frame_indices"][:])
    if not np.array_equal(crop_frames[row_ids], frame_indices):
        _fail(f"{label} row identity differs from crop_runs/{crop_run} "
              "(crop.frame_indices[source_crop_row_ids] != frame_indices)")

    # The recorded trained-on override: the crop run as it is, and the sealed one.
    override = attrs.get(SEED_TRAINED_ON_OVERRIDE_ATTR)
    if override is not None:
        if crop_source is None:
            _fail(f"{label} was written by {method!r}, which records no trained-on override")
        try:
            check_trained_on_override_record(override)
        except ValueError as exc:
            _fail(f"{label} {SEED_TRAINED_ON_OVERRIDE_ATTR}: {exc}")
        store_crop = trained_on_override_store_crop(roi_height=height, roi_width=width, crop_source=crop_source)
        if dict(override["store_crop"]) != store_crop:
            _fail(f"{label} {SEED_TRAINED_ON_OVERRIDE_ATTR} describes crops {dict(override['store_crop'])!r}; "
                  f"crop_runs/{crop_run} gives {store_crop!r}")
    if trained_on_override is not None:
        try:
            sealed_override = parse_trained_on_override_json(trained_on_override)
        except ValueError as exc:
            _fail(f"the sealed {exc}")
        if (dict(override) if isinstance(override, Mapping) else None) != sealed_override:
            _fail(f"{label} records trained-on override {override!r}; the task sealed {trained_on_override}")

    # Validity: codes known, valid iff seeded, consistent with the masks.
    # A left/right run holds the codes such runs always could.
    known_codes = set(LEFT_RIGHT_REASON_CODES) if left_right else set(SEED_REASON_LABELS)
    if not set(np.unique(reasons).tolist()) <= known_codes:
        _fail(f"{label}/{SEED_REASON_ARRAY} holds unknown codes")
    # Rows whose crop pixels have no named pixel format: all four components
    # carry the reason (so, by the checks below, no pixels, no probabilities,
    # not valid), and no other row does.
    not_named = reasons == SEED_REASON_CODES[CROP_PIXELS_NOT_NAMED_REASON]
    if crop_named_rows is None:
        if not_named.any():
            _fail(f"{label}/{SEED_REASON_ARRAY} holds {CROP_PIXELS_NOT_NAMED_REASON!r}, which a "
                  f"{method!r} run cannot")
    else:
        if crop_named_rows.shape != (crop_rows,):
            _fail(f"crop_runs/{crop_run} names {crop_named_rows.shape[0]} rows; it stores {crop_rows}")
        unnamed = ~crop_named_rows[row_ids]
        if not not_named[unnamed].all():
            _fail(f"{label} has a row whose crop pixels have no named pixel format "
                  f"(rows {np.flatnonzero(unnamed & ~not_named.all(axis=1))[:10].tolist()}) without "
                  f"{CROP_PIXELS_NOT_NAMED_REASON!r} on every component")
        if not_named[~unnamed].any():
            _fail(f"{label} marks {CROP_PIXELS_NOT_NAMED_REASON!r} on a row whose crop pixels have a "
                  f"named pixel format (rows "
                  f"{np.flatnonzero(~unnamed & not_named.any(axis=1))[:10].tolist()})")
    if not np.array_equal(valid, reasons == 0):
        _fail(f"{label}/{SEED_VALID_ARRAY} disagrees with {SEED_REASON_ARRAY}")
    if np.any(valid[:, 1:].any(axis=1) & ~valid[:, 0]):
        _fail(f"{label} seeds an eye or swim bladder on a row without a valid body")
    present = np.zeros((rows, components), dtype=bool)
    for start in range(0, rows, _DIGEST_ROW_BLOCK):
        block = np.asarray(masks[start:start + _DIGEST_ROW_BLOCK])
        if block.size and block.max() > 1:
            _fail(f"{label}/masks_roi must be binary 0/1")
        present[start:start + block.shape[0]] = block.reshape(block.shape[0], components, -1).any(axis=2)
        prob_block = np.asarray(probs[start:start + _DIGEST_ROW_BLOCK], dtype=np.float32)
        if not np.all(np.isfinite(prob_block)) or prob_block.min(initial=0.0) < 0 or prob_block.max(initial=0.0) > 1:
            _fail(f"{label}/mask_probs_roi must be finite in [0, 1]")
        flat = block.reshape(block.shape[0], components, -1).astype(bool)
        outside = (flat[:, 1:] & ~flat[:, :1]).sum(axis=2)
        area = flat[:, 1:].sum(axis=2)
        outside_limit = max_outside * area
        if not left_right:
            # ``eyes_both`` is the union of two instances that each passed the
            # rule and overlap by at most the eye IoU limit, so the union can
            # exceed the fraction by at most that factor.
            outside_limit[:, 0] = (max_outside * (1.0 + seed_recipe.eyes_overlap_max_iou) * area[:, 0]
                                   + 1.0e-6)
        if np.any(outside > outside_limit):
            _fail(f"{label} has an eye or swim bladder seed with more than "
                  f"{max_outside} of its pixels outside the body")
        empty_rows = ~valid[start:start + block.shape[0]]
        if np.any(prob_block.reshape(block.shape[0], components, -1).any(axis=2) & empty_rows):
            _fail(f"{label} has probabilities for a component whose seed is not valid")
    if np.any(present & ~valid):
        _fail(f"{label} has mask pixels for a component whose seed is not valid")
    if np.any(valid & ~present):
        _fail(f"{label} marks an empty mask as a valid seed")
    metrics = group.get("metrics")
    if metrics is None or "mask_present" not in metrics:
        _fail(f"{label}/metrics/mask_present is missing")
    if not left_right:
        from .seed_eyes_rostral_caudal import check_eyes_rostral_caudal_run

        problem = check_eyes_rostral_caudal_run(
            masks, valid=valid, reasons=reasons, metrics=metrics, recipe=applied_recipe)
        if problem:
            _fail(f"{label} {problem}")
    else:
        if "eye_assignment_body_fallback" not in metrics:
            _fail(f"{label}/metrics/eye_assignment_body_fallback is missing")
        fallback = np.asarray(metrics["eye_assignment_body_fallback"][:], dtype=bool)
        if fallback.shape != (rows,) or np.any(fallback & valid[:, 1:3].any(axis=1)):
            _fail(f"{label} seeds an eye on a row whose sides came from the body-centroid fallback")
    if not np.array_equal(np.asarray(metrics["mask_present"][:], dtype=bool), present):
        _fail(f"{label}/metrics/mask_present disagrees with masks_roi")

    # Sealed payload digest.
    sealed = str(attrs.get(SEED_PAYLOAD_DIGEST_ATTR) or "")
    actual = seed_payload_sha256(group)
    if actual != sealed:
        _fail(f"{label} payload digest {actual} differs from the sealed {sealed or None!r}")

    # Per-component provenance.
    provenance: dict[str, dict[str, Any]] = {}
    for component in mask_labels:
        try:
            node = group["components"][component]["provenance"]
        except KeyError:
            _fail(f"{label}/components/{component}/provenance is missing")
        recorded = {key: node.attrs.get(key) for key in _PROVENANCE_REQUIRED}
        missing = [key for key, value in recorded.items() if not value]
        if missing:
            _fail(f"{label}/components/{component}/provenance lacks {missing}")
        if recorded["source_crop_run"] != str(crop_run):
            _fail(f"{label}/components/{component}/provenance names crop run "
                  f"{recorded['source_crop_run']!r}")
        provenance[component] = recorded

    return _digest({
        # Present only for runs that record it, so a v3 run's digest is unchanged.
        **({"crop_source": crop_source} if crop_source is not None else {}),
        # Only for a run sealed with the override, so every other digest is unchanged.
        **({"trained_on_override": dict(override)} if override is not None else {}),
        "run": str(run),
        "crop_run": str(crop_run),
        "rows": rows,
        "roi_shape": [height, width],
        "payload_sha256": actual,
        "model_binding": dict(binding),
        "intermediate_file_sha256": str(intermediate["file_sha256"]),
        "seed_valid_counts": [int(v) for v in valid.sum(axis=0)],
        "component_provenance": provenance,
        "completed_at": attrs.get(RUN_COMPLETED_AT_ATTR),
        "published_view": published_view,
    })


__all__ = [
    "CROP_PIXELS_NOT_NAMED_REASON",
    "LEFT_RIGHT_REASON_CODES",
    "MODEL_STATUSES_AT_SEAL",
    "PART_OUTSIDE_BODY_RULE",
    "SEED_LABEL_SCHEMA_ID",
    "SEED_MASK_LABELS",
    "SEED_METHOD",
    "SEED_METHODS_WITHOUT_CROP_SOURCE",
    "SEED_MODEL_BINDING_ATTR",
    "SEED_PAYLOAD_DIGEST_ATTR",
    "SEED_REASON_CODES",
    "SEED_REASON_LABELS",
    "SEED_RUN_SEMANTICS",
    "SEED_TRAINED_ON_OVERRIDE_ATTR",
    "SEED_VALID_ARRAY",
    "SEED_VALIDITY_CONTRACT_ATTR",
    "SubjectMaskSeedValidationError",
    "TRAINED_ON_OVERRIDE_NOT_USED_JSON",
    "check_trained_on_override_record",
    "parse_trained_on_override_json",
    "require_published_run_view",
    "seed_payload_sha256",
    "rows_without_named_crop_pixels",
    "seed_recipe_of_binding",
    "seed_rows_without_named_crop_pixels",
    "trained_on_override_json",
    "trained_on_override_store_crop",
    "validate_subject_mask_seed_run",
]
