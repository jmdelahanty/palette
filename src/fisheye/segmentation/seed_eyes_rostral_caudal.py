"""The rules of a mask seed in schema ``subject_v1_eyes_rostral_caudal``.

Design: docs/design/2026-12-25-mask-seed-recipe-eyes-rostral-caudal/README.md.

For a prompt recipe of layout ``eyes_both_swim_bladder_rostral_caudal``
(``sam3_text_prompts_eyes_rostral_caudal_v1``): the same three prompts as the
left/right recipe, written as four channels: ``subject_body``, ``eyes_both``,
``swim_bladder_rostral``, ``swim_bladder_caudal``. The seed writer
(``seed_subject_masks_promptable``) calls ``decide_rows`` in place of its
left/right decision and takes the run attributes and metrics that differ from
here; the seed validator calls ``check_eyes_rostral_caudal_run``.

Per row, in this order:

1. A row whose crop pixels have no named pixel format seeds nothing
   (``crop_pixels_not_named`` on all four components).
2. The body, exactly as the left/right recipe decides it: exactly one fish
   instance. Without it nothing else is seeded (``body_unavailable`` for a
   part that was detected, ``no_detection`` otherwise).
3. Every eye and swim bladder instance with more than the sealed fraction of
   its pixels outside the body is dropped, before counting.
4. ``eyes_both``: exactly two eye instances left (``no_detection``,
   ``one_eye_only``, ``too_many_detections`` otherwise), whose centroids
   differ (``eyes_coincident``) and whose IoU is at most the recipe's
   ``eyes_overlap_max_iou`` (``eyes_overlap``). The mask is the OR of the two,
   the probability their per-pixel maximum, the score the lower of the two.
   No side is named and no heading is used.
5. The chambers: at most two swim bladder instances left (``no_detection``
   for none, ``too_many_detections`` for more, on both chambers); two must not
   overlap by more than ``swim_bladders_overlap_max_iou``
   (``swim_bladders_overlap``); ``eyes_both`` must be valid
   (``eye_reference_unavailable``; the body centroid is never used instead).
   Then d = |instance centroid - eye midpoint| / |eye centroid 1 - eye
   centroid 2|, the eye midpoint being the midpoint of the two eye instance
   centroids. Two instances: the nearer is rostral and the farther caudal,
   unless their d differ by less than ``chamber_min_distance_gap``
   (``chambers_too_close`` on both). One instance: rostral when d is below
   ``single_chamber_split_distance``, caudal otherwise; the other chamber is
   an empty, not-valid seed (``chamber_not_detected``).

The eye reference (midpoint and separation) and the d of the instances are
stored per row as float64 metrics, because the two eye instances cannot be
recovered from their union: the validator recomputes each seeded chamber's d
from its stored mask and the stored reference with ``chamber_distance`` and
applies the same comparisons. It cannot check that ``eyes_both`` is the union
of two instances, nor that the stored reference is theirs.

No contours, no eye geometry and no eye-pair relation are written.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .promptable_mask_prompt_recipes import LAYOUT_EYES_ROSTRAL_CAUDAL, PromptRecipe
from .promptable_mask_seed_intermediate import SeedIntermediate
from .subject_mask_seed_validation import CROP_PIXELS_NOT_NAMED_REASON, SEED_REASON_CODES

BODY, EYES, ROSTRAL, CAUDAL = range(4)
CHAMBERS = (ROSTRAL, CAUDAL)
EYE_MIDPOINT_METRIC = "eye_reference_midpoint_xy"
EYE_SEPARATION_METRIC = "eye_reference_separation_px"
INSTANCE_DISTANCE_METRIC = "swim_bladder_instance_distance"
_AXIS_EPS = 1.0e-6
_CODE = SEED_REASON_CODES
# The reasons each component of this layout may carry.
ALLOWED_REASONS = {
    BODY: frozenset(_CODE[name] for name in (
        "seeded", "no_detection", "too_many_detections", CROP_PIXELS_NOT_NAMED_REASON)),
    EYES: frozenset(_CODE[name] for name in (
        "seeded", "no_detection", "too_many_detections", "one_eye_only", "eyes_coincident",
        "eyes_overlap", "body_unavailable", CROP_PIXELS_NOT_NAMED_REASON)),
    **{chamber: frozenset(_CODE[name] for name in (
        "seeded", "no_detection", "too_many_detections", "body_unavailable", "swim_bladders_overlap",
        "chambers_too_close", "chamber_not_detected", "eye_reference_unavailable",
        CROP_PIXELS_NOT_NAMED_REASON)) for chamber in CHAMBERS},
}
COUNT_RULES = {
    "subject_body": "exactly_one_fish",
    "eyes_both": "exactly_two_eyes_written_as_their_union",
    "swim_bladder_rostral": "at_most_two_swim_bladders_nearer_to_the_eyes",
    "swim_bladder_caudal": "at_most_two_swim_bladders_farther_from_the_eyes",
}
SOURCE_CHANNELS = {BODY: ["fish"], EYES: ["eye"], ROSTRAL: ["swim_bladder", "eye"], CAUDAL: ["swim_bladder", "eye"]}
PROMPT_KEYS = {BODY: "fish", EYES: "eye", ROSTRAL: "swim_bladder", CAUDAL: "swim_bladder"}
CHAMBER_ASSIGNMENT_METHOD = "swim_bladder_chambers_by_distance_from_eye_midpoint_v1"


def centroid_xy(mask: np.ndarray) -> np.ndarray:
    """Foreground pixel centroid ``[x, y]`` in float64 (the mask must not be empty)."""

    ys, xs = np.nonzero(np.asarray(mask))
    return np.asarray([xs.mean(dtype=np.float64), ys.mean(dtype=np.float64)], dtype=np.float64)


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    union = int(np.count_nonzero(first | second))
    return float(np.count_nonzero(first & second)) / float(union) if union else 0.0


def chamber_distance(mask: np.ndarray, midpoint_xy: np.ndarray, separation_px: float) -> float:
    """d of one swim bladder mask: centroid distance from the eye midpoint over the eye separation."""

    offset = centroid_xy(mask) - np.asarray(midpoint_xy, dtype=np.float64)
    return float(np.hypot(offset[0], offset[1])) / float(separation_px)


def decide_rows(
    intermediate: SeedIntermediate,
    start: int,
    stop: int,
    *,
    part_outside_body_max_fraction: float,
    recipe: PromptRecipe,
    named_rows: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Masks, probabilities, validity and the chamber measurements for rows [start, stop)."""

    # The body count rule and the containment rule are the left/right recipe's own.
    from .seed_subject_masks_promptable import _count_reason, _inside_body

    if recipe.layout != LAYOUT_EYES_ROSTRAL_CAUDAL:
        raise ValueError(f"recipe {recipe.recipe_id!r} is not of layout {LAYOUT_EYES_ROSTRAL_CAUDAL!r}")
    height, width = intermediate.roi_shape
    count = stop - start
    masks = np.zeros((count, 4, height, width), dtype=np.uint8)
    probs = np.zeros((count, 4, height, width), dtype=np.float16)
    reasons = np.zeros((count, 4), dtype=np.uint8)
    scores = np.full((count, 4), np.nan, dtype=np.float32)
    detection_count = np.zeros((count, 3), dtype=np.int16)
    outside_dropped = np.zeros((count, 2), dtype=np.int16)
    midpoint = np.full((count, 2), np.nan, dtype=np.float64)
    separation = np.full((count,), np.nan, dtype=np.float64)
    distance = np.full((count, 2), np.nan, dtype=np.float64)
    fish = intermediate.detections["fish"]
    eyes = intermediate.detections["eye"]
    bladders = intermediate.detections["swim_bladder"]
    for offset in range(count):
        row = start + offset
        fish_ix, eye_ix, bladder_ix = fish.for_row(row), eyes.for_row(row), bladders.for_row(row)
        detection_count[offset] = (fish_ix.size, eye_ix.size, bladder_ix.size)
        if named_rows is not None and not named_rows[row]:
            reasons[offset, :] = _CODE[CROP_PIXELS_NOT_NAMED_REASON]
            continue

        reasons[offset, BODY] = _count_reason(int(fish_ix.size), exact=1)
        if reasons[offset, BODY] != 0:
            for channels, indices in (((EYES,), eye_ix), (CHAMBERS, bladder_ix)):
                reasons[offset, list(channels)] = _CODE["body_unavailable" if indices.size else "no_detection"]
            continue
        index = int(fish_ix[0])
        body_mask = fish.mask(index, width)
        masks[offset, BODY] = body_mask
        probs[offset, BODY] = fish.probabilities[index]
        scores[offset, BODY] = fish.scores[index]
        eye_ix, outside_dropped[offset, 0] = _inside_body(
            eyes, eye_ix, body_mask, width=width, max_fraction=part_outside_body_max_fraction)
        bladder_ix, outside_dropped[offset, 1] = _inside_body(
            bladders, bladder_ix, body_mask, width=width, max_fraction=part_outside_body_max_fraction)

        # Both eyes in one channel: no side, no heading.
        reasons[offset, EYES] = _count_reason(int(eye_ix.size), exact=2)
        if reasons[offset, EYES] == 0:
            first, second = (eyes.mask(int(index), width) for index in eye_ix)
            first_xy, second_xy = centroid_xy(first), centroid_xy(second)
            apart = float(np.hypot(*(second_xy - first_xy)))
            if apart <= _AXIS_EPS:
                reasons[offset, EYES] = _CODE["eyes_coincident"]
            elif mask_iou(first, second) > float(recipe.eyes_overlap_max_iou):
                reasons[offset, EYES] = _CODE["eyes_overlap"]
            else:
                masks[offset, EYES] = first | second
                probs[offset, EYES] = np.maximum(*(eyes.probabilities[int(index)] for index in eye_ix))
                scores[offset, EYES] = min(float(eyes.scores[int(index)]) for index in eye_ix)
                midpoint[offset] = (first_xy + second_xy) / 2.0
                separation[offset] = apart

        # The chambers, named by their distance from the eyes.
        found = [bladders.mask(int(index), width) for index in bladder_ix]
        if not found:
            reasons[offset, list(CHAMBERS)] = _CODE["no_detection"]
        elif len(found) > 2:
            reasons[offset, list(CHAMBERS)] = _CODE["too_many_detections"]
        elif len(found) == 2 and mask_iou(*found) > float(recipe.swim_bladders_overlap_max_iou):
            reasons[offset, list(CHAMBERS)] = _CODE["swim_bladders_overlap"]
        elif reasons[offset, EYES] != 0:
            reasons[offset, list(CHAMBERS)] = _CODE["eye_reference_unavailable"]
        else:
            d = [chamber_distance(mask, midpoint[offset], separation[offset]) for mask in found]
            order = sorted(range(len(found)), key=lambda item: d[item])  # stable: nearer first
            distance[offset, :len(found)] = [d[item] for item in order]
            if len(found) == 2:
                if d[order[1]] - d[order[0]] < float(recipe.chamber_min_distance_gap):
                    reasons[offset, list(CHAMBERS)] = _CODE["chambers_too_close"]
                    continue
                seeded = dict(zip(CHAMBERS, order))
            else:
                chamber = ROSTRAL if d[0] < float(recipe.single_chamber_split_distance) else CAUDAL
                seeded = {chamber: 0}
                reasons[offset, CAUDAL if chamber == ROSTRAL else ROSTRAL] = _CODE["chamber_not_detected"]
            for chamber, local in seeded.items():
                index = int(bladder_ix[local])
                masks[offset, chamber] = found[local]
                probs[offset, chamber] = bladders.probabilities[index]
                scores[offset, chamber] = bladders.scores[index]
    return {
        "masks": masks, "probs": probs, "reasons": reasons, "scores": scores,
        "detection_count": detection_count, "outside_dropped": outside_dropped,
        "eye_midpoint": midpoint, "eye_separation": separation, "instance_distance": distance,
    }


def run_records(recipe: PromptRecipe, *, valid: np.ndarray, reasons: np.ndarray) -> dict[str, Any]:
    """The run attributes of this layout that the left/right layout writes differently."""

    code = _CODE
    chambers = reasons[:, list(CHAMBERS)]
    return {
        "count_rules": dict(COUNT_RULES),
        "without_valid_body": "no_eyes_or_swim_bladder_chamber_seeded",
        "chamber_assignment": {
            "method": CHAMBER_ASSIGNMENT_METHOD,
            "seed_recipe_id": recipe.recipe_id,
            "rules": recipe.seed_rules(),
            "eye_reference_midpoint": f"metrics/{EYE_MIDPOINT_METRIC}",
            "eye_reference_separation": f"metrics/{EYE_SEPARATION_METRIC}",
            "instance_distance": f"metrics/{INSTANCE_DISTANCE_METRIC}",
            "instance_distance_order": "ascending_nearer_first_nan_where_not_measured",
            "eyes_both_rows": int(valid[:, EYES].sum()),
            "both_chambers_rows": int((valid[:, ROSTRAL] & valid[:, CAUDAL]).sum()),
            "rostral_only_rows": int((valid[:, ROSTRAL] & ~valid[:, CAUDAL]).sum()),
            "caudal_only_rows": int((valid[:, CAUDAL] & ~valid[:, ROSTRAL]).sum()),
            "chambers_too_close_rows": int((chambers[:, 0] == code["chambers_too_close"]).sum()),
            "swim_bladders_overlap_rows": int((chambers[:, 0] == code["swim_bladders_overlap"]).sum()),
            "eye_reference_unavailable_rows": int((chambers[:, 0] == code["eye_reference_unavailable"]).sum()),
        },
    }


def check_eyes_rostral_caudal_run(
    masks: Any,
    *,
    valid: np.ndarray,
    reasons: np.ndarray,
    metrics: Any,
    recipe: PromptRecipe,
    row_block: int = 64,
) -> str | None:
    """What is wrong with a run of this layout, or None. Checks what the output alone can show.

    The reasons each component may carry; a chamber valid only with a valid
    ``eyes_both``; ``eye_reference_unavailable`` only without one; the two
    chambers refused together with one reason, or one seeded and the other
    ``chamber_not_detected``; the stored eye reference present exactly on
    rows with a valid ``eyes_both``; the chambers not overlapping beyond the
    recipe's limit; and, with each seeded chamber's d recomputed from its
    mask and the stored reference: the stored d, rostral nearer than caudal
    by at least the recipe's gap, and a single chamber on its side of the
    split.
    """

    rows = int(valid.shape[0])
    for channel, allowed in ALLOWED_REASONS.items():
        if not set(np.unique(reasons[:, channel]).tolist()) <= allowed:
            return f"holds a reason code a {recipe.mask_labels[channel]!r} seed of this recipe cannot have"
    code = _CODE
    eyes_valid = valid[:, EYES]
    rostral, caudal = valid[:, ROSTRAL], valid[:, CAUDAL]
    if np.any((rostral | caudal) & ~eyes_valid):
        return "seeds a swim bladder chamber on a row without a valid eyes_both"
    no_reference = (reasons[:, list(CHAMBERS)] == code["eye_reference_unavailable"]).any(axis=1)
    if np.any(no_reference & eyes_valid):
        return "marks 'eye_reference_unavailable' on a row with a valid eyes_both"
    one = rostral ^ caudal
    not_detected = reasons[:, list(CHAMBERS)] == code["chamber_not_detected"]
    other_reason = np.where(rostral, reasons[:, CAUDAL], reasons[:, ROSTRAL])
    if np.any(one & (other_reason != code["chamber_not_detected"])) or np.any(not_detected.any(axis=1) & ~one):
        return "does not pair one seeded chamber with 'chamber_not_detected' on the other"
    neither = ~rostral & ~caudal
    if np.any(neither & (reasons[:, ROSTRAL] != reasons[:, CAUDAL])):
        return "gives the two chambers different reasons on a row that seeds neither"
    for name, shape in ((EYE_MIDPOINT_METRIC, (rows, 2)), (EYE_SEPARATION_METRIC, (rows,)),
                        (INSTANCE_DISTANCE_METRIC, (rows, 2))):
        if (metrics is None or name not in metrics or np.dtype(metrics[name].dtype) != np.float64
                or tuple(int(v) for v in metrics[name].shape) != shape):
            return f"lacks metrics/{name} as {shape} float64"
    midpoint = np.asarray(metrics[EYE_MIDPOINT_METRIC][:])
    separation = np.asarray(metrics[EYE_SEPARATION_METRIC][:])
    stored = np.asarray(metrics[INSTANCE_DISTANCE_METRIC][:])
    referenced = np.isfinite(midpoint).all(axis=1) & np.isfinite(separation) & (separation > _AXIS_EPS)
    if not np.array_equal(referenced, eyes_valid) or np.any(
            ~eyes_valid & ~(np.isnan(midpoint).all(axis=1) & np.isnan(separation))):
        return "does not store the eye reference exactly on the rows with a valid eyes_both"
    gap, split = float(recipe.chamber_min_distance_gap), float(recipe.single_chamber_split_distance)
    for start in range(0, rows, row_block):
        block = np.asarray(masks[start:start + row_block, ROSTRAL:CAUDAL + 1]).astype(bool)
        for offset in range(block.shape[0]):
            row = start + offset
            if not (rostral[row] or caudal[row]):
                continue
            if rostral[row] and caudal[row] and mask_iou(block[offset, 0], block[offset, 1]) > float(
                    recipe.swim_bladders_overlap_max_iou):
                return f"has overlapping swim bladder chambers (row {row})"
            d = [chamber_distance(block[offset, column], midpoint[row], separation[row])
                 if valid[row, chamber] else None for column, chamber in enumerate(CHAMBERS)]
            measured = [value for value in d if value is not None]
            if stored[row, :len(measured)].tolist() != measured or not np.isnan(stored[row, len(measured):]).all():
                return (f"stores swim bladder distances {stored[row].tolist()} on row {row}; its chamber "
                        f"masks give {measured}")
            if len(measured) == 2:
                if not d[1] - d[0] >= gap:
                    return (f"has a caudal chamber not farther from the eyes than the rostral one by the "
                            f"recipe's gap {gap} (row {row}: {d[0]}, {d[1]})")
            elif (d[0] is not None and not d[0] < split) or (d[1] is not None and d[1] < split):
                return (f"has a single chamber on the wrong side of the recipe's split {split} "
                        f"(row {row}: {measured[0]})")
    return None


__all__ = [
    "ALLOWED_REASONS",
    "CHAMBER_ASSIGNMENT_METHOD",
    "EYE_MIDPOINT_METRIC",
    "EYE_SEPARATION_METRIC",
    "INSTANCE_DISTANCE_METRIC",
    "chamber_distance",
    "check_eyes_rostral_caudal_run",
    "decide_rows",
    "mask_iou",
    "run_records",
]
