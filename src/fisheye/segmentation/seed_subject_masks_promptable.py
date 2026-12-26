"""Write a promptable-model mask seed run into a training store.

``python -m fisheye.segmentation.seed_subject_masks_promptable STORE --crop-run ... --run-name ...``

Design: docs/design/2026-12-20-sam3-mask-seeds/README.md. This is the ``seed``
step of the ``subject_mask_seed`` chain and the only step that touches the
store. The ``infer`` step (``workflows/chains/scripts/sam3_mask_seed_infer.py``)
ran the model under its own interpreter and left a job intermediate; this
command, under Palette's environment:

1. reads the intermediate and refuses it unless its own payload digest holds,
   its digest is the one given (when given), and its row count and every
   ``source_row_signature`` row equal the sealed crop run's; refuses unless
   the model, prompt recipe and score threshold it records are the sealed
   ones;
2. applies the rules per row: exactly one fish; then, against that body
   only, drops every eye and swim bladder instance with more than the sealed
   ``part_outside_body_max_fraction`` of its pixels outside the body, and
   counts what is left: exactly two eyes, at most one swim bladder (a missing
   bladder is an empty, not-valid seed, like every empty seed). A row without
   a valid body seeds no eye and no swim bladder (``body_unavailable`` when
   one was detected). A component whose rule fails is left empty and says
   why. Before any of that, a row whose crop pixels have no named pixel
   format (step 4) seeds nothing: all four components are empty, not valid,
   with the reason ``crop_pixels_not_named``, whatever the model detected;
3. names the two eyes with ``subject_eye_instances_mask_heading_assignment_v2``
   (``fisheye.refinement.subject_eye_assignment``) with the prompt recipe's
   three eye-rule limits; a row whose sides would come from the body-centroid
   fallback (no swim bladder seeded) seeds no eye
   (``heading_reference_fallback``); when a keypoint run is named, stores per
   row whether its eye keypoints agree, never acting on it;
4. reads the crop run again through
   ``subject_mask_seed_crop_source.seed_crop_source``, the reader the sealing
   command used: a crop run of the acquisition-hybrid provider must still
   pass the training crop publication validator
   (``bind_training_crop_materialization``) before any of its rows is taken
   as named; then the pixel contract, the compression of the crops (the
   normalised rule record: status, kind, rule, qp) and which rows have a
   named pixel format must be the sealed ones (the crop run changed between
   sealing and seeding otherwise). They are recorded on the run as
   ``seed_crop_source``, with the encoder description as information, what
   the model registration records about compression (nothing) and a note
   when the crops are not lossless;
5. writes ``subject_mask_runs/<run>`` in schema ``subject_v1_lr`` with dense
   ``masks_roi`` and ``mask_probs_roi``, per-row per-component ``seed_valid``
   and ``seed_reason_code``, metrics, per-component provenance, the model
   binding and the completion marker. The run is selector-ineligible (a seed
   is a candidate, never mask authority) and an existing destination is
   refused.

A seed recipe other than the model's prompt recipe (``--seed-recipe-id``;
design: docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md)
must call the model with the same prompts. The intermediate is still the
model's recipe's; the rules, the schema and the labels are the seed recipe's.
``sam3_text_prompts_eyes_rostral_caudal_v1`` replaces steps 2, 3 and the
schema of step 5 with the rules of ``seed_eyes_rostral_caudal`` (schema
``subject_v1_eyes_rostral_caudal``; no eye side, no keypoint cross-check, no
contours). The run's model binding then names both recipes. A task sealed
with the recorded trained-on override (``--trained-on-override``) has it
checked against the crop run and written on the run
(``seed_trained_on_override``).

The store is opened with unconsolidated metadata for the write. Writes are
single-process and row blocks are aligned to the arrays' physical row chunks.
If the store root carries consolidated metadata, it is re-consolidated as the
last step and the consolidated view is checked to show the completed run.

Exit codes: 0 written, 65 refused, 1 failed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from ..refinement.subject_eye_assignment import (
    EYE_INSTANCE_REFERENCE_SUBJECT_BODY,
    EYE_INSTANCE_REFERENCE_SWIM_BLADDER,
    EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD,
    KEYPOINT_CHECK_NOT_APPLICABLE,
    KEYPOINT_CHECK_NOT_REQUESTED,
    KEYPOINT_CHECK_OUTCOMES,
    assign_eye_instances_by_mask_heading,
    eye_instance_assignment_parameters,
)
from ..shared.mask_geometry import batch_mask_spatial_metrics
from ..shared.provenance_attrs import build_source_crop_snapshot_attrs
from ..shared.row_lineage import copy_row_lineage_arrays, write_direct_source_crop_row_ids
from ..shared.run_provenance import build_writer_run_provenance
from ..shared.subject_mask_chunks import subject_mask_metric_row_chunk, subject_mask_storage_chunks
from ..shared.subject_mask_component_provenance import write_subject_mask_component_provenance
from ..shared.zarr.training_crop_materialization import (
    TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE,
)
from ..shared.zarr_helpers import (
    consolidate_metadata_capture_expected_warnings,
    open_zarr_group_direct,
)
from ..shared.zarr_run_completion import (
    mark_run_complete,
    mark_run_failed,
    mark_run_started,
    require_runs_parent,
)
from .promptable_mask_prompt_recipes import (
    LAYOUT_LEFT_RIGHT,
    PromptRecipe,
    SeedRuleParameterError,
    effective_inference_parameters,
    effective_seed_rule_parameters,
    parse_seed_rule_parameters_json,
    prompt_recipe,
)
from .subject_mask_seed_crop_source import (
    SEED_CROP_SOURCE_ATTR,
    SeedCropSourceRefused,
    parse_compression_record_json,
    parse_row_naming_json,
    seed_crop_source,
    seed_crop_source_record,
)
from .promptable_mask_seed_intermediate import (
    PROMPT_RECIPES,
    SeedIntermediate,
    SeedIntermediateError,
    check_seed_intermediate_against_crop_run,
    read_seed_intermediate,
)
from .subject_mask_seed_validation import (
    CROP_PIXELS_NOT_NAMED_REASON,
    LEFT_RIGHT_REASON_CODES,
    MODEL_STATUSES_AT_SEAL,
    PART_OUTSIDE_BODY_RULE,
    SEED_INTERMEDIATE_ATTR,
    SEED_METHOD,
    SEED_MODEL_BINDING_ATTR,
    SEED_PAYLOAD_DIGEST_ATTR,
    SEED_REASON_ARRAY,
    SEED_REASON_CODES,
    SEED_REASON_LABELS,
    SEED_RUN_SEMANTICS,
    SEED_TRAINED_ON_OVERRIDE_ATTR,
    SEED_VALID_ARRAY,
    SEED_VALIDITY_CONTRACT_ATTR,
    parse_trained_on_override_json,
    seed_payload_sha256,
    trained_on_override_store_crop,
)

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_REFUSED = 65
STAGE = "subject_mask_runs"
BODY, EYE_LEFT, EYE_RIGHT, BLADDER = range(4)
PROMPT_ORDER = ("fish", "eye", "swim_bladder")
EYE_REFERENCE_CODES = {
    None: 0,
    EYE_INSTANCE_REFERENCE_SWIM_BLADDER: 1,
    EYE_INSTANCE_REFERENCE_SUBJECT_BODY: 2,
}
KEYPOINT_CHECK_CODES = {label: code for code, label in enumerate(KEYPOINT_CHECK_OUTCOMES)}
_SHA256_CHARS = frozenset("0123456789abcdef")


class SeedRefused(ValueError):
    """Deterministic refusal (exit 65)."""


def _require_sha256(value: str, label: str) -> str:
    text = str(value)
    if len(text) != 64 or not set(text) <= _SHA256_CHARS:
        raise SeedRefused(f"{label} must be 64 lowercase hex characters")
    return text


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------
# per-row decisions


def _count_reason(count: int, *, exact: int) -> int:
    if count == exact:
        return 0
    if count == 0:
        return SEED_REASON_CODES["no_detection"]
    if count < exact:
        return SEED_REASON_CODES["one_eye_only"]
    return SEED_REASON_CODES["too_many_detections"]


def part_outside_body(part_mask: np.ndarray, body_mask: np.ndarray, *, max_fraction: float) -> bool:
    """True when more than ``max_fraction`` of the part's pixels lie outside the body.

    Written as ``outside > max_fraction * area`` in the same form as
    ``validate_subject_mask_seed_run`` checks it, so the two agree exactly. An
    empty part is never outside.
    """

    part = np.asarray(part_mask, dtype=bool)
    area = int(np.count_nonzero(part))
    outside = int(np.count_nonzero(part & ~np.asarray(body_mask, dtype=bool)))
    return outside > float(max_fraction) * area


def _inside_body(
    detections: Any, indices: np.ndarray, body_mask: np.ndarray, *, width: int, max_fraction: float
) -> tuple[np.ndarray, int]:
    """The instances not mostly outside the body, in their order, and how many were dropped."""

    kept = [
        int(index) for index in indices
        if not part_outside_body(detections.mask(int(index), width), body_mask, max_fraction=max_fraction)
    ]
    return np.asarray(kept, dtype=np.int64), int(indices.size - len(kept))


def _decide_rows(
    intermediate: SeedIntermediate,
    start: int,
    stop: int,
    *,
    eye_keypoints: tuple[np.ndarray, np.ndarray] | None,
    part_outside_body_max_fraction: float,
    eye_rule_limits: Mapping[str, float],
    named_rows: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Masks, probabilities, validity and eye outcomes for rows [start, stop).

    ``named_rows`` (one bool per crop row) marks the rows whose crop pixels
    have a named pixel format. A row it marks false seeds nothing: all four
    components get ``crop_pixels_not_named`` and every other per-row value is
    what a row without an accepted body has (no score, no reference, no
    fallback; ``detection_count`` keeps the model's raw counts). That reason
    takes precedence over every other, ``body_unavailable`` included.

    Order per row: the body by its count rule; then, only when the body is
    valid, every eye and swim bladder instance with more than
    ``part_outside_body_max_fraction`` of its pixels outside the body is
    dropped, and the count rules apply to what is left. Without a valid body
    containment cannot be checked, so no eye or swim bladder is seeded on that
    row: a part that was detected gets ``body_unavailable``, a part that was
    not gets ``no_detection``.
    """

    height, width = intermediate.roi_shape
    count = stop - start
    masks = np.zeros((count, 4, height, width), dtype=np.uint8)
    probs = np.zeros((count, 4, height, width), dtype=np.float16)
    reasons = np.zeros((count, 4), dtype=np.uint8)
    scores = np.full((count, 4), np.nan, dtype=np.float32)
    detection_count = np.zeros((count, 3), dtype=np.int16)
    outside_dropped = np.zeros((count, 2), dtype=np.int16)
    reference = np.zeros((count,), dtype=np.uint8)
    fallback = np.zeros((count,), dtype=bool)
    keypoint_check = np.full((count,), KEYPOINT_CHECK_CODES[KEYPOINT_CHECK_NOT_REQUESTED], dtype=np.uint8)
    fish = intermediate.detections["fish"]
    eyes = intermediate.detections["eye"]
    bladders = intermediate.detections["swim_bladder"]
    for offset in range(count):
        row = start + offset
        fish_ix = fish.for_row(row)
        eye_ix = eyes.for_row(row)
        bladder_ix = bladders.for_row(row)
        # Raw counts from the model, before the containment rule.
        detection_count[offset] = (fish_ix.size, eye_ix.size, bladder_ix.size)
        left_kp = right_kp = None
        if eye_keypoints is not None:
            left_kp, right_kp = eye_keypoints[0][row], eye_keypoints[1][row]
            keypoint_check[offset] = KEYPOINT_CHECK_CODES[KEYPOINT_CHECK_NOT_APPLICABLE]

        if named_rows is not None and not named_rows[row]:
            # The crop pixels of this row have no named pixel format: the
            # model's detections on them are not used.
            reasons[offset, :] = SEED_REASON_CODES[CROP_PIXELS_NOT_NAMED_REASON]
            continue

        reasons[offset, BODY] = _count_reason(int(fish_ix.size), exact=1)
        if reasons[offset, BODY] != 0:
            # No accepted body: nothing to check the parts against.
            for channel, indices in ((EYE_LEFT, eye_ix), (EYE_RIGHT, eye_ix), (BLADDER, bladder_ix)):
                reasons[offset, channel] = SEED_REASON_CODES[
                    "body_unavailable" if indices.size else "no_detection"
                ]
            continue
        index = int(fish_ix[0])
        body_mask = fish.mask(index, width)
        masks[offset, BODY] = body_mask
        probs[offset, BODY] = fish.probabilities[index]
        scores[offset, BODY] = fish.scores[index]

        eye_ix, outside_dropped[offset, 0] = _inside_body(
            eyes, eye_ix, body_mask, width=width, max_fraction=part_outside_body_max_fraction
        )
        bladder_ix, outside_dropped[offset, 1] = _inside_body(
            bladders, bladder_ix, body_mask, width=width, max_fraction=part_outside_body_max_fraction
        )

        bladder_mask = None
        # At most one bladder; none is an empty seed, so it is not valid.
        reasons[offset, BLADDER] = _count_reason(int(bladder_ix.size), exact=1)
        if reasons[offset, BLADDER] == 0:
            index = int(bladder_ix[0])
            bladder_mask = bladders.mask(index, width)
            masks[offset, BLADDER] = bladder_mask
            probs[offset, BLADDER] = bladders.probabilities[index]
            scores[offset, BLADDER] = bladders.scores[index]

        assignment = assign_eye_instances_by_mask_heading(
            [eyes.mask(int(index), width) for index in eye_ix],
            swim_bladder_mask=bladder_mask,
            body_mask=body_mask,
            eye_left_keypoint=left_kp,
            eye_right_keypoint=right_kp,
            **eye_rule_limits,
        )
        reference[offset] = EYE_REFERENCE_CODES[assignment.reference]
        fallback[offset] = assignment.body_fallback_used
        keypoint_check[offset] = KEYPOINT_CHECK_CODES[assignment.keypoint_check]
        if assignment.body_fallback_used:
            # The body-centroid reference is measurably less reliable than the
            # bladder: no side is seeded from it, whatever else the rule said.
            reasons[offset, EYE_LEFT] = reasons[offset, EYE_RIGHT] = SEED_REASON_CODES[
                "heading_reference_fallback"
            ]
        elif assignment.assigned:
            for channel, local in ((EYE_LEFT, assignment.left_index), (EYE_RIGHT, assignment.right_index)):
                index = int(eye_ix[int(local)])
                masks[offset, channel] = eyes.mask(index, width)
                probs[offset, channel] = eyes.probabilities[index]
                scores[offset, channel] = eyes.scores[index]
        else:
            reasons[offset, EYE_LEFT] = reasons[offset, EYE_RIGHT] = SEED_REASON_CODES[assignment.reason]
    return {
        "masks": masks, "probs": probs, "reasons": reasons, "scores": scores,
        "detection_count": detection_count, "outside_dropped": outside_dropped,
        "reference": reference, "fallback": fallback, "keypoint_check": keypoint_check,
    }


# --------------------------------------------------------------------------
# optional keypoint cross-check


def _eye_keypoints_by_crop_row(
    root: Any, *, keypoint_group: str, keypoint_run: str, crop_run: str, crop_rows: int
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Per crop row, the eye-left and eye-right keypoints (NaN where unavailable)."""

    from ..refinement.assemble_refined_subject_masks import _resolve_eye_keypoint_indices
    from ..shared.keypoint_motion_authority import (
        KeypointMotionAuthorityError,
        keypoint_source_crop_run_from_attributes,
    )
    from ..shared.keypoint_success_authority import resolve_keypoint_success_array

    try:
        group = root[str(keypoint_group)][str(keypoint_run)]
    except KeyError as exc:
        raise SeedRefused(f"keypoint run is absent: {keypoint_group}/{keypoint_run}") from exc
    try:
        keypoint_crop_run = keypoint_source_crop_run_from_attributes(group.attrs)
    except KeypointMotionAuthorityError as exc:
        raise SeedRefused(f"{keypoint_group}/{keypoint_run}: {exc}") from exc
    if keypoint_crop_run != str(crop_run):
        raise SeedRefused(
            f"{keypoint_group}/{keypoint_run} was made from crop run "
            f"{keypoint_crop_run!r}, not {crop_run!r}"
        )
    if "keypoints_roi" not in group or "source_crop_row_ids" not in group:
        raise SeedRefused(f"{keypoint_group}/{keypoint_run} lacks keypoints_roi or source_crop_row_ids")
    try:
        left_index, right_index = _resolve_eye_keypoint_indices(group, str(keypoint_run))
        success, success_dataset = resolve_keypoint_success_array(group, str(keypoint_run))
    except ValueError as exc:
        raise SeedRefused(str(exc)) from exc
    keypoints = np.asarray(group["keypoints_roi"][:], dtype=np.float64)
    row_ids = np.asarray(group["source_crop_row_ids"][:], dtype=np.int64).reshape(-1)
    success = np.asarray(success, dtype=bool).reshape(-1)
    if keypoints.ndim != 3 or keypoints.shape[0] != row_ids.shape[0] or success.shape != row_ids.shape:
        raise SeedRefused(f"{keypoint_group}/{keypoint_run} rows are not aligned")
    if row_ids.size and (row_ids.min() < 0 or row_ids.max() >= crop_rows):
        raise SeedRefused(f"{keypoint_group}/{keypoint_run} names crop rows outside the crop run")
    if np.unique(row_ids).size != row_ids.size:
        raise SeedRefused(f"{keypoint_group}/{keypoint_run} has more than one row per crop row")
    left = np.full((crop_rows, 2), np.nan)
    right = np.full((crop_rows, 2), np.nan)
    usable = success
    left[row_ids[usable]] = keypoints[usable, left_index, :2]
    right[row_ids[usable]] = keypoints[usable, right_index, :2]
    return (left, right), {
        "keypoint_group": str(keypoint_group),
        "keypoint_run": str(keypoint_run),
        "eye_keypoint_indices": [int(left_index), int(right_index)],
        "keypoint_success_dataset": str(success_dataset),
        "rows_with_keypoints": int(usable.sum()),
    }


# --------------------------------------------------------------------------
# the write


def seed_subject_masks_promptable(
    store: Path | str,
    *,
    crop_run: str,
    run_name: str,
    intermediate_path: Path | str,
    model_run_id: str,
    weights_sha256: str,
    base_weights_sha256: str,
    environment_identity_sha256: str,
    model_status_at_seal: str,
    prompt_recipe_id: str,
    score_threshold: float | None = None,
    part_outside_body_max_fraction: float | None = None,
    intermediate_sha256: str | None = None,
    keypoint_group: str | None = None,
    keypoint_run: str | None = None,
    command: str | None = None,
    crop_pixel_contract: str | None = None,
    crop_source_compression: str | None = None,
    crop_row_naming: str | None = None,
    seed_recipe_id: str | None = None,
    trained_on_override: str | None = None,
    seed_rule_parameters: str | None = None,
) -> dict[str, Any]:
    """Write ``subject_mask_runs/<run_name>``; return a summary. Raises ``SeedRefused``.

    ``seed_rule_parameters`` (canonical JSON, the sealed task's) are the
    effective values of the seed recipe's rule parameters: exactly the
    recipe's names (``{}`` for a left/right recipe, which has none). Left
    out, they are the recipe's defaults. The run is seeded with them and
    records them in its model binding beside the recipe's defaults.

    ``prompt_recipe_id`` is the recipe the model was called with (the
    intermediate's). ``seed_recipe_id``, when given and different, is the
    recipe whose rules, schema and labels the run is written with; it must
    have the same prompts. ``trained_on_override`` (canonical JSON, the
    sealed task's) is the fixed "not used" value or the record of a store
    sealed although its crops are not ones the model was trained on: the
    crop it describes must be the crop run's, and it is written on the run.

    ``score_threshold`` and ``part_outside_body_max_fraction`` default to the
    prompt recipe's values; the effective values are recorded in the run's
    model binding either way.

    ``crop_pixel_contract``, ``crop_source_compression`` and
    ``crop_row_naming`` (both canonical JSON) are the sealed task's; given,
    the crop run must still have exactly that contract name, compression
    record and row naming (counts, reasons and the digest of which rows are
    named). The crop run's contract, compression and row naming are read and
    recorded either way (``seed_crop_source``), and a crop run they cannot be
    read from is refused; so is a crop run of the acquisition-hybrid provider
    that does not pass the crop publication validator, before anything is
    written. Rows without a named pixel format are written empty and not
    valid on every component (``crop_pixels_not_named``).
    """

    started = time.perf_counter()
    store = Path(store)
    weights_sha256 = _require_sha256(weights_sha256, "weights sha256")
    base_weights_sha256 = _require_sha256(base_weights_sha256, "base weights sha256")
    environment_identity_sha256 = _require_sha256(
        environment_identity_sha256, "environment identity sha256"
    )
    if model_status_at_seal not in MODEL_STATUSES_AT_SEAL:
        raise SeedRefused(f"model status at seal must be one of {MODEL_STATUSES_AT_SEAL}")
    if not str(model_run_id).strip():
        raise SeedRefused("model run id is empty")
    if prompt_recipe_id not in PROMPT_RECIPES:
        raise SeedRefused(f"unknown prompt recipe {prompt_recipe_id!r}")
    seed_recipe = prompt_recipe(prompt_recipe_id)
    if seed_recipe_id is not None and str(seed_recipe_id) != str(prompt_recipe_id):
        if seed_recipe_id not in PROMPT_RECIPES:
            raise SeedRefused(f"unknown seed recipe {seed_recipe_id!r}")
        if PROMPT_RECIPES[seed_recipe_id] != PROMPT_RECIPES[prompt_recipe_id]:
            raise SeedRefused(
                f"seed recipe {seed_recipe_id!r} has other prompts than the model's recipe "
                f"{prompt_recipe_id!r}: it cannot be applied to that model's detections"
            )
        seed_recipe = prompt_recipe(seed_recipe_id)
    left_right = seed_recipe.layout == LAYOUT_LEFT_RIGHT
    if not left_right and keypoint_group is not None:
        raise SeedRefused(f"seed recipe {seed_recipe.recipe_id!r} names no eye side: it takes no keypoint run")
    try:
        override_record = (
            None if trained_on_override is None else parse_trained_on_override_json(trained_on_override))
    except ValueError as exc:
        raise SeedRefused(f"the sealed {exc}") from exc
    try:
        rule_parameters = (
            effective_seed_rule_parameters(seed_recipe.recipe_id) if seed_rule_parameters is None
            else parse_seed_rule_parameters_json(seed_recipe.recipe_id, seed_rule_parameters))
    except SeedRuleParameterError as exc:
        raise SeedRefused(f"the sealed {exc}") from exc
    eye_rule_limits = seed_recipe.eye_rule_limits()
    effective = effective_inference_parameters(
        seed_recipe.recipe_id,
        score_threshold=score_threshold,
        part_outside_body_max_fraction=part_outside_body_max_fraction,
    )
    score_threshold = effective["score_threshold"]
    part_outside_body_max_fraction = effective["part_outside_body_max_fraction"]
    if not 0.0 <= part_outside_body_max_fraction < 1.0:
        raise SeedRefused("part outside-body max fraction must be in [0, 1)")
    if (keypoint_group is None) != (keypoint_run is None):
        raise SeedRefused("--keypoint-group and --keypoint-run go together")
    if len({crop_pixel_contract is None, crop_source_compression is None,
            crop_row_naming is None}) != 1:
        raise SeedRefused(
            "--crop-pixel-contract, --crop-source-compression and --crop-row-naming go together"
        )
    if crop_source_compression is not None:
        try:
            parse_compression_record_json(crop_source_compression)
            parse_row_naming_json(crop_row_naming)
        except SeedCropSourceRefused as exc:
            raise SeedRefused(f"the sealed {exc}") from exc
    if not (store / "zarr.json").is_file():
        raise SeedRefused(f"store is absent: {store}")
    if (store / STAGE / str(run_name)).exists():
        raise SeedRefused(f"destination exists: {store / STAGE / run_name}")

    # 1. The intermediate belongs to this crop run, model and recipe.
    try:
        intermediate = read_seed_intermediate(intermediate_path)
    except SeedIntermediateError as exc:
        raise SeedRefused(str(exc)) from exc
    if intermediate_sha256 is not None and intermediate.file_sha256 != _require_sha256(
        intermediate_sha256, "intermediate sha256"
    ):
        raise SeedRefused(
            f"intermediate has sha256 {intermediate.file_sha256}; expected {intermediate_sha256}"
        )
    header = intermediate.header
    model_record = header.get("model") if isinstance(header.get("model"), Mapping) else {}
    for label, recorded, sealed in (
        ("fine-tuned weights sha256", model_record.get("finetuned_state_sha256"), weights_sha256),
        ("base weights sha256", model_record.get("base_weights_sha256"), base_weights_sha256),
        ("prompt recipe", header.get("prompt_recipe_id"), prompt_recipe_id),
        ("store", header.get("store_path"), str(store)),
    ):
        if str(recorded) != str(sealed):
            raise SeedRefused(f"intermediate {label} is {recorded!r}; the task sealed {sealed!r}")
    if float(header["score_threshold"]) != float(score_threshold):
        raise SeedRefused(
            f"intermediate score threshold is {header['score_threshold']!r}; "
            f"the task sealed {score_threshold!r}"
        )

    root = open_zarr_group_direct(store, mode="r+")
    try:
        crop = root["crop_runs"][str(crop_run)]
    except KeyError as exc:
        raise SeedRefused(f"crop run is absent: crop_runs/{crop_run}") from exc
    try:
        check_seed_intermediate_against_crop_run(intermediate, crop, crop_run=str(crop_run))
    except SeedIntermediateError as exc:
        raise SeedRefused(str(exc)) from exc
    rows = intermediate.row_count
    height, width = intermediate.roi_shape

    # The crop run's pixel contract, compression and named rows, read as the
    # sealer read them: the crop publication validator runs again first (the
    # crop run could have changed since sealing).
    try:
        crop_source = seed_crop_source(crop, run_id=str(crop_run), store=store)
    except SeedCropSourceRefused as exc:
        raise SeedRefused(str(exc)) from exc
    if crop_source_compression is not None:
        for label, now, sealed in (
            ("pixel contract", crop_source["pixel_contract"], str(crop_pixel_contract)),
            ("source compression", crop_source["compression_json"], crop_source_compression),
            ("row naming", crop_source["row_naming_json"], crop_row_naming),
        ):
            if now != sealed:
                raise SeedRefused(
                    f"crop_runs/{crop_run} {label} is now {now}; the task sealed {sealed} "
                    "(the crop run changed between sealing and seeding)"
                )
    named_rows = np.asarray(crop_source["named_rows"], dtype=bool)
    if named_rows.shape != (rows,):
        raise SeedRefused(
            f"crop_runs/{crop_run} names {named_rows.shape[0]} rows; the intermediate has {rows}"
        )
    crop_source_record = seed_crop_source_record(
        crop_source, crop_run=str(crop_run),
        compared_to_sealed_task=crop_source_compression is not None,
    )
    if override_record is not None:
        store_crop = trained_on_override_store_crop(
            roi_height=height, roi_width=width, crop_source=crop_source_record)
        if dict(override_record["store_crop"]) != store_crop:
            raise SeedRefused(
                f"the sealed trained-on override describes crops {dict(override_record['store_crop'])}; "
                f"crop_runs/{crop_run} now gives {store_crop} (the crop run changed between sealing "
                "and seeding)"
            )

    eye_keypoints = None
    keypoint_summary: dict[str, Any] | None = None
    if keypoint_group is not None:
        eye_keypoints, keypoint_summary = _eye_keypoints_by_crop_row(
            root, keypoint_group=keypoint_group, keypoint_run=str(keypoint_run),
            crop_run=str(crop_run), crop_rows=rows,
        )

    parent = require_runs_parent(root, STAGE)
    if str(run_name) in parent:
        raise SeedRefused(f"destination exists: {STAGE}/{run_name}")
    run = parent.create_group(str(run_name))
    mark_run_started(run, run_name=str(run_name), stage=STAGE)
    try:
        summary = _write_run(
            root, parent, run, crop,
            run_name=str(run_name), crop_run=str(crop_run), intermediate=intermediate,
            rows=rows, height=height, width=width, eye_keypoints=eye_keypoints,
            keypoint_summary=keypoint_summary,
            crop_source_record=crop_source_record,
            named_rows=named_rows,
            seed_recipe=seed_recipe,
            effective_recipe=seed_recipe.with_seed_rule_parameters(rule_parameters),
            override_record=override_record,
            binding={
                "registered_run_id": str(model_run_id),
                "weights_sha256": weights_sha256,
                "base_weights_sha256": base_weights_sha256,
                "environment_identity_sha256": environment_identity_sha256,
                "model_status_at_seal": str(model_status_at_seal),
                "prompt_recipe_id": str(prompt_recipe_id),
                "prompts": [list(item) for item in PROMPT_RECIPES[prompt_recipe_id]],
                "score_threshold": float(score_threshold),
                "score_rule": str(header["score_rule"]),
                "seed_method": SEED_METHOD,
                "part_outside_body_max_fraction": part_outside_body_max_fraction,
                "part_outside_body_rule": PART_OUTSIDE_BODY_RULE,
                "eye_rule_limits": dict(eye_rule_limits),
                "weights_path": model_record.get("finetuned_state_path"),
                "base_weights_path": model_record.get("base_weights_path"),
                # Only when the rules are not the model's own recipe's, and
                # only for a layout other than left/right: a run made with
                # the model's recipe records what it always did.
                **({"seed_recipe_id": seed_recipe.recipe_id}
                   if seed_recipe.recipe_id != str(prompt_recipe_id) else {}),
                # ``seed_rules`` is the recipe's record, with its default
                # parameters; ``seed_rule_parameters`` is what this run used.
                **({} if left_right else {"seed_rules": seed_recipe.seed_rules(),
                                          "seed_rule_parameters": dict(rule_parameters)}),
            },
            started=started,
            command=command,
        )
    except BaseException as exc:
        try:
            mark_run_failed(run, parent_group=parent, run_name=str(run_name), error=str(exc))
        except Exception:
            pass
        raise
    publish_consolidated_run_view(store, stage=STAGE, run_name=str(run_name))
    return summary


def _write_run(
    root: Any,
    parent: Any,
    run: Any,
    crop: Any,
    *,
    run_name: str,
    crop_run: str,
    intermediate: SeedIntermediate,
    rows: int,
    height: int,
    width: int,
    eye_keypoints: tuple[np.ndarray, np.ndarray] | None,
    keypoint_summary: Mapping[str, Any] | None,
    crop_source_record: Mapping[str, Any],
    named_rows: np.ndarray,
    binding: Mapping[str, Any],
    started: float,
    command: str | None,
    seed_recipe: PromptRecipe,
    effective_recipe: PromptRecipe,
    override_record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from . import seed_eyes_rostral_caudal as rostral_caudal

    left_right = seed_recipe.layout == LAYOUT_LEFT_RIGHT
    mask_labels = seed_recipe.mask_labels
    created_at = _utc_now()
    copy_row_lineage_arrays(run, crop, total_rois=rows)
    write_direct_source_crop_row_ids(run, total_rois=rows)
    detection_source = (
        np.asarray(crop["detection_source"][:], dtype=np.int8)
        if "detection_source" in crop else np.zeros((rows,), dtype=np.int8)
    )
    run.create_array("detection_source", data=detection_source, overwrite=False)
    run.create_array("available_channels", data=np.ones((4,), dtype=bool), overwrite=False)

    storage_chunks = subject_mask_storage_chunks(rows, height, width)
    shape = (rows, 4, height, width)
    masks_arr = run.create_array("masks_roi", shape=shape, dtype=np.uint8,
                                 chunks=storage_chunks, fill_value=0, overwrite=False)
    probs_arr = run.create_array("mask_probs_roi", shape=shape, dtype=np.float16,
                                 chunks=storage_chunks, fill_value=0.0, overwrite=False)
    reasons = np.zeros((rows, 4), dtype=np.uint8)
    scores = np.full((rows, 4), np.nan, dtype=np.float32)
    detection_count = np.zeros((rows, 3), dtype=np.int16)
    outside_dropped = np.zeros((rows, 2), dtype=np.int16)
    reference = np.zeros((rows,), dtype=np.uint8)
    fallback = np.zeros((rows,), dtype=bool)
    keypoint_check = np.zeros((rows,), dtype=np.uint8)
    # The rostral/caudal layout's chamber measurements (float64, NaN where not measured).
    eye_midpoint = np.full((rows, 2), np.nan, dtype=np.float64)
    eye_separation = np.full((rows,), np.nan, dtype=np.float64)
    eye_area = np.full((rows, 2), np.nan, dtype=np.float64)
    eye_pair_area_ratio = np.full((rows,), np.nan, dtype=np.float64)
    eye_pair_separation_ratio = np.full((rows,), np.nan, dtype=np.float64)
    instance_distance = np.full((rows, 2), np.nan, dtype=np.float64)
    spatial = {
        "area_px": np.zeros((rows, 4), dtype=np.float32),
        "mask_present": np.zeros((rows, 4), dtype=bool),
        "centroid_xy": np.zeros((rows, 4, 2), dtype=np.float32),
        "bbox_xyxy": np.zeros((rows, 4, 4), dtype=np.float32),
    }
    prob_max = np.zeros((rows, 4), dtype=np.float32)
    # Row blocks equal to the physical row chunk: each block owns whole chunks.
    block_rows = int(storage_chunks[0])
    for start in range(0, rows, block_rows):
        stop = min(rows, start + block_rows)
        if left_right:
            decided = _decide_rows(
                intermediate, start, stop, eye_keypoints=eye_keypoints,
                part_outside_body_max_fraction=float(binding["part_outside_body_max_fraction"]),
                eye_rule_limits=binding["eye_rule_limits"],
                named_rows=named_rows,
            )
        else:
            decided = rostral_caudal.decide_rows(
                intermediate, start, stop,
                part_outside_body_max_fraction=float(binding["part_outside_body_max_fraction"]),
                recipe=effective_recipe, named_rows=named_rows,
            )
            eye_midpoint[start:stop] = decided["eye_midpoint"]
            eye_separation[start:stop] = decided["eye_separation"]
            eye_area[start:stop] = decided["eye_area"]
            eye_pair_area_ratio[start:stop] = decided["eye_pair_area_ratio"]
            eye_pair_separation_ratio[start:stop] = decided["eye_pair_separation_ratio"]
            instance_distance[start:stop] = decided["instance_distance"]
        masks_arr[start:stop] = decided["masks"]
        probs_arr[start:stop] = decided["probs"]
        reasons[start:stop] = decided["reasons"]
        scores[start:stop] = decided["scores"]
        detection_count[start:stop] = decided["detection_count"]
        outside_dropped[start:stop] = decided["outside_dropped"]
        if left_right:
            reference[start:stop] = decided["reference"]
            fallback[start:stop] = decided["fallback"]
            keypoint_check[start:stop] = decided["keypoint_check"]
        block_metrics = batch_mask_spatial_metrics(decided["masks"])
        for name in spatial:
            spatial[name][start:stop] = block_metrics[name]
        prob_max[start:stop] = decided["probs"].reshape(stop - start, 4, -1).astype(np.float32).max(
            axis=2, initial=0.0
        )
    valid = reasons == 0
    run.create_array(SEED_VALID_ARRAY, data=valid, overwrite=False)
    run.create_array(SEED_REASON_ARRAY, data=reasons, overwrite=False)

    metric_rows = subject_mask_metric_row_chunk(rows)
    metrics = run.require_group("metrics")
    present = spatial["mask_present"]
    for name, data in (
        ("prob_max", prob_max),
        ("probability_present", prob_max > 0.0),
        ("mask_present", present),
        ("area_px", spatial["area_px"]),
        ("centroid_xy", spatial["centroid_xy"]),
        ("centroid_valid", present),
        ("bbox_xyxy", spatial["bbox_xyxy"]),
        ("bbox_valid", present),
        ("model_score", scores),
        ("detection_count", detection_count),
        ("part_outside_body_dropped", outside_dropped),
        *((("eye_assignment_reference", reference),
           ("eye_assignment_body_fallback", fallback),
           ("eye_keypoint_check", keypoint_check)) if left_right else (
            (rostral_caudal.EYE_MIDPOINT_METRIC, eye_midpoint),
            (rostral_caudal.EYE_SEPARATION_METRIC, eye_separation),
            (rostral_caudal.EYE_AREA_METRIC, eye_area),
            (rostral_caudal.EYE_PAIR_AREA_RATIO_METRIC, eye_pair_area_ratio),
            (rostral_caudal.EYE_PAIR_SEPARATION_RATIO_METRIC, eye_pair_separation_ratio),
            (rostral_caudal.INSTANCE_DISTANCE_METRIC, instance_distance))),
    ):
        metrics.create_array(name, data=data, chunks=(metric_rows, *data.shape[1:]), overwrite=False)

    crop_attrs = dict(crop.attrs)
    crop_snapshot = build_source_crop_snapshot_attrs(
        crop_attrs, source_crop_storage_mode=crop_attrs.get("crop_storage_mode") or "materialized"
    )
    crop_binding = crop_attrs.get(TRAINING_CROP_MATERIALIZATION_BINDING_ATTRIBUTE)
    crop_binding_digest = crop_binding.get("payload_digest") if isinstance(crop_binding, Mapping) else None
    layout_records = None if left_right else rostral_caudal.run_records(
        effective_recipe, valid=valid, reasons=reasons, defaults=seed_recipe)
    eye_counts = {
        "eyes_assigned_rows": int(valid[:, EYE_LEFT].sum()),
        # Rows where the body centroid was the reference: never seeded (v3).
        "body_fallback_rows": int(fallback.sum()),
        "body_fallback_rule": "no_eye_seeded_reason_heading_reference_fallback",
        "keypoint_check_counts": {
            label: int((keypoint_check == code).sum()) for label, code in KEYPOINT_CHECK_CODES.items()
        },
    }
    reason_counts = {
        component: {
            SEED_REASON_LABELS[int(code)]: int(count)
            for code, count in zip(*np.unique(reasons[:, index], return_counts=True))
        }
        for index, component in enumerate(mask_labels)
    }
    intermediate_record = {
        "path": str(intermediate.path),
        "file_sha256": intermediate.file_sha256,
        "schema": intermediate.header["schema"],
        "payload_sha256": intermediate.header["payload_sha256"],
        "producer": intermediate.header.get("producer"),
        "created_at_utc": intermediate.header.get("created_at_utc"),
        "model_load_report": (intermediate.header.get("model") or {}).get("load_report"),
    }
    run.attrs.update({
        "method": SEED_METHOD,
        "run_semantics": SEED_RUN_SEMANTICS,
        "label_schema_id": seed_recipe.label_schema_id,
        "mask_labels": list(mask_labels),
        "output_semantics": "multilabel",
        "overlap_policy": "independent_sigmoid",
        "probabilities_dtype": "float16",
        "probabilities_encoding": "unit_float",
        "probability_semantics": "sigmoid_selected_instance_mask_logits",
        "mask_probability_threshold": 0.5,
        "thresholds_by_label": {label: 0.5 for label in mask_labels},
        "masks_roi_semantics": "model_instance_mask_probability_greater_than_0.5",
        "source_crop_run": crop_run,
        **crop_snapshot,
        "source_crop_binding_digest": crop_binding_digest,
        SEED_CROP_SOURCE_ATTR: dict(crop_source_record),
        "input_format": "gray",
        SEED_MODEL_BINDING_ATTR: dict(binding),
        "model_info": dict(binding),
        SEED_INTERMEDIATE_ATTR: intermediate_record,
        SEED_VALIDITY_CONTRACT_ATTR: {
            "array": SEED_VALID_ARRAY,
            "reason_array": SEED_REASON_ARRAY,
            # A left/right run lists the codes such runs always listed.
            "reason_labels": {str(code): label for code, label in SEED_REASON_LABELS.items()
                              if not left_right or code in LEFT_RIGHT_REASON_CODES},
            "count_rules": {"subject_body": "exactly_one_fish", "eye_left": "exactly_two_eyes",
                            "eye_right": "exactly_two_eyes", "swim_bladder": "at_most_one_and_present"}
            if left_right else layout_records["count_rules"],
            "part_outside_body_rule": PART_OUTSIDE_BODY_RULE,
            "part_outside_body_max_fraction": float(binding["part_outside_body_max_fraction"]),
            "part_outside_body_dropped": "metrics/part_outside_body_dropped",
            "part_outside_body_dropped_prompts": ["eye", "swim_bladder"],
            "without_valid_body": ("no_eye_or_swim_bladder_seeded" if left_right
                                   else layout_records["without_valid_body"]),
            "without_named_crop_pixels": f"no_component_seeded_reason_{CROP_PIXELS_NOT_NAMED_REASON}",
            "empty_seed": "seed_valid_false_never_a_trained_absent",
        },
        **({"eye_assignment": {
            **eye_instance_assignment_parameters(**binding["eye_rule_limits"]),
            "reference_codes": {str(code): ref for ref, code in EYE_REFERENCE_CODES.items()},
            "keypoint_check_codes": {str(code): label for label, code in KEYPOINT_CHECK_CODES.items()},
            "keypoint_source": dict(keypoint_summary) if keypoint_summary else None,
            **eye_counts,
        }} if left_right else {"chamber_assignment": layout_records["chamber_assignment"]}),
        # Only on a run sealed with the override.
        **({SEED_TRAINED_ON_OVERRIDE_ATTR: dict(override_record)} if override_record is not None else {}),
        "detection_count_prompts": list(PROMPT_ORDER),
        "part_outside_body_dropped_counts": {
            "eye": int(outside_dropped[:, 0].sum()),
            "swim_bladder": int(outside_dropped[:, 1].sum()),
            "rows_with_any_dropped": int(np.any(outside_dropped > 0, axis=1).sum()),
        },
        "seed_reason_counts": reason_counts,
        "stage_selector_eligible": False,
        "created_at_utc": created_at,
    })
    for index, component in enumerate(mask_labels):
        is_eye = left_right and index in (EYE_LEFT, EYE_RIGHT)
        node = write_subject_mask_component_provenance(
            run,
            component_name=component,
            source_stage=STAGE,
            source_run=run_name,
            source_method=SEED_METHOD,
            source_channels=(rostral_caudal.SOURCE_CHANNELS[index] if not left_right
                             else ["eye", "swim_bladder", "subject_body"] if is_eye
                             else ["fish"] if index == BODY else ["swim_bladder"]),
            source_label_schema_id=seed_recipe.label_schema_id,
            source_created_at_utc=created_at,
            source_crop_run=crop_run,
            source_crop_snapshot=crop_snapshot,
        )
        node.attrs["prompt_key"] = (rostral_caudal.PROMPT_KEYS[index] if not left_right
                                    else "eye" if is_eye else ("fish" if index == BODY else "swim_bladder"))
        node.attrs["model_registered_run_id"] = str(binding["registered_run_id"])
        if not left_right and index in rostral_caudal.CHAMBERS:
            node.attrs["assignment_method"] = rostral_caudal.CHAMBER_ASSIGNMENT_METHOD
            node.attrs["assignment_distance_per_row"] = f"metrics/{rostral_caudal.INSTANCE_DISTANCE_METRIC}"
        if is_eye:
            node.attrs["assignment_method"] = EYE_INSTANCES_MASK_HEADING_ASSIGNMENT_METHOD
            node.attrs["assignment_reference_order"] = list(
                eye_instance_assignment_parameters()["heading_reference_order"]
            )
            node.attrs["assignment_reference_per_row"] = "metrics/eye_assignment_reference"

    run.attrs[SEED_PAYLOAD_DIGEST_ATTR] = seed_payload_sha256(run)
    run.attrs["duration_seconds"] = float(time.perf_counter() - started)
    provenance = build_writer_run_provenance(
        command=command or "python -m fisheye.segmentation.seed_subject_masks_promptable",
        params={
            "crop_run": crop_run,
            "run_name": run_name,
            "model_binding": dict(binding),
            "crop_source": dict(crop_source_record),
            "keypoint_source": dict(keypoint_summary) if keypoint_summary else None,
            **({"trained_on_override": dict(override_record)} if override_record is not None else {}),
        },
        input_run_ids={"crop_runs": crop_run, **(
            {str(keypoint_summary["keypoint_group"]): str(keypoint_summary["keypoint_run"])}
            if keypoint_summary else {}
        )},
        input_artifacts=[
            {"kind": "seed_intermediate", "path": str(intermediate.path),
             "sha256": intermediate.file_sha256},
            {"kind": "model_weights", "registered_run_id": str(binding["registered_run_id"]),
             "sha256": str(binding["weights_sha256"])},
            {"kind": "base_weights", "sha256": str(binding["base_weights_sha256"])},
        ],
    )
    mark_run_complete(run, parent_group=parent, run_name=run_name, run_provenance=provenance)
    return {
        "run": run_name,
        "crop_run": crop_run,
        "rows": rows,
        "seed_valid_counts": {
            component: int(valid[:, index].sum()) for index, component in enumerate(mask_labels)
        },
        "seed_reason_counts": reason_counts,
        "payload_sha256": run.attrs[SEED_PAYLOAD_DIGEST_ATTR],
        "crop_source": dict(crop_source_record),
        "crop_rows_without_named_pixels": int(np.count_nonzero(~named_rows)),
        # Only when they say something a left/right run of the model's own recipe does not.
        **({} if left_right else {"label_schema_id": seed_recipe.label_schema_id,
                                  "seed_recipe_id": seed_recipe.recipe_id,
                                  "seed_rule_parameters": effective_recipe.seed_rule_parameters()}),
        **({"trained_on_override": dict(override_record)} if override_record is not None else {}),
    }


def publish_consolidated_run_view(store: Path, *, stage: str, run_name: str) -> None:
    """Re-consolidate a consolidated store root and check it shows ``stage/run_name`` complete.

    A store root without consolidated metadata is left as it is. Shared with
    ``fisheye.utils.prepare_refined_subject_mask_run`` so both steps that write
    into a training store publish it the same way. The check is the one the
    validators apply (``require_published_run_view``): a run whose job stopped
    before this step does not validate.
    """

    from .subject_mask_seed_validation import (
        SubjectMaskSeedValidationError,
        require_published_run_view,
    )

    try:
        root_meta = json.loads((Path(store) / "zarr.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"store root metadata unreadable after the write: {exc}") from exc
    if root_meta.get("consolidated_metadata") is None:
        return
    consolidate_metadata_capture_expected_warnings(store)
    try:
        require_published_run_view(store, stage=stage, run_name=run_name)
    except SubjectMaskSeedValidationError as exc:
        raise RuntimeError(str(exc)) from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("store", type=Path)
    parser.add_argument("--crop-run", required=True)
    parser.add_argument("--crop-pixel-contract", required=True,
                        help="the crop run's pixel contract name, as the task sealed it")
    parser.add_argument("--crop-source-compression", required=True,
                        help="the compression of the crop run's source crops, as the task "
                             "sealed it (canonical JSON of status, kind, rule and qp); refused "
                             "if the crop run now records another")
    parser.add_argument("--crop-row-naming", required=True,
                        help="which crop rows have a named pixel format, as the task sealed it "
                             "(canonical JSON: counts, reasons and the digest of the named "
                             "rows); refused if the crop run now names other rows")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--intermediate", type=Path, required=True)
    parser.add_argument("--intermediate-sha256")
    parser.add_argument("--model-run-id", required=True)
    parser.add_argument("--weights-sha256", required=True)
    parser.add_argument("--base-weights-sha256", required=True)
    parser.add_argument("--environment-identity-sha256", required=True)
    parser.add_argument("--model-status-at-seal", required=True, choices=MODEL_STATUSES_AT_SEAL)
    parser.add_argument("--prompt-recipe-id", required=True,
                        help="the recipe the model was called with (the intermediate's)")
    parser.add_argument("--seed-recipe-id", default=None,
                        help="the recipe whose rules, schema and labels the run is written with, as "
                             "the task sealed it; it must have the prompt recipe's prompts. "
                             "default: the prompt recipe")
    parser.add_argument("--seed-rule-parameters", default=None,
                        help="the effective values of the seed recipe's rule parameters, as the task "
                             "sealed them (canonical JSON of exactly the recipe's parameters; {} for a "
                             "left/right recipe). default: the seed recipe's defaults")
    parser.add_argument("--trained-on-override", default=None,
                        help="the task's sealed trained-on override (canonical JSON): "
                             '{"used":false}, or the record of a store sealed although its crops '
                             "are not ones the model was trained on; refused if the crop run no "
                             "longer has the crops it describes")
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="keep detections scoring above this; default: the prompt recipe's")
    parser.add_argument("--part-outside-body-max-fraction", type=float, default=None,
                        help="drop an eye or swim bladder instance with more than this fraction "
                             "of its pixels outside the accepted body; default: the prompt "
                             "recipe's (0.2 for sam3_text_prompts_v1)")
    parser.add_argument("--keypoint-group")
    parser.add_argument("--keypoint-run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(arguments)
    try:
        summary = seed_subject_masks_promptable(
            args.store,
            crop_run=args.crop_run,
            run_name=args.run_name,
            intermediate_path=args.intermediate,
            intermediate_sha256=args.intermediate_sha256,
            model_run_id=args.model_run_id,
            weights_sha256=args.weights_sha256,
            base_weights_sha256=args.base_weights_sha256,
            environment_identity_sha256=args.environment_identity_sha256,
            model_status_at_seal=args.model_status_at_seal,
            prompt_recipe_id=args.prompt_recipe_id,
            score_threshold=args.score_threshold,
            part_outside_body_max_fraction=args.part_outside_body_max_fraction,
            keypoint_group=args.keypoint_group,
            keypoint_run=args.keypoint_run,
            crop_pixel_contract=args.crop_pixel_contract,
            crop_source_compression=args.crop_source_compression,
            crop_row_naming=args.crop_row_naming,
            seed_recipe_id=args.seed_recipe_id,
            trained_on_override=args.trained_on_override,
            seed_rule_parameters=args.seed_rule_parameters,
            command=" ".join(["python -m fisheye.segmentation.seed_subject_masks_promptable", *arguments]),
        )
    except SeedRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(summary, sort_keys=True))
    return EXIT_DONE


if __name__ == "__main__":
    sys.exit(main())
