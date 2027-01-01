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
   differ (``eyes_coincident``), whose IoU is at most the recipe's
   ``eyes_overlap_max_iou`` (``eyes_overlap``), and which are plausibly the
   two eyes (``eyes_implausible`` otherwise): the larger area over the
   smaller at most ``eyes_area_ratio_max``, and the distance between their
   centroids over sqrt(body area in pixels) within
   ``eye_separation_over_sqrt_body_area_range`` (both ends inclusive). The
   body is always valid here (step 2). The mask is the OR of the two, the
   probability their per-pixel maximum, the score the lower of the two. No
   side is named and no heading is used.
5. The chambers: at most two swim bladder instances left (``no_detection``
   for none, ``too_many_detections`` for more, on both chambers); two must not
   overlap by more than ``swim_bladders_overlap_max_iou``
   (``swim_bladders_overlap``); ``eyes_both`` must be valid
   (``eye_reference_unavailable``; the body centroid is never used instead).
   Then d = |instance centroid - eye midpoint| / |eye centroid 1 - eye
   centroid 2|, the eye midpoint being the midpoint of the two eye instance
   centroids. A chamber is named only inside its window
   (``rostral_distance_window``, ``caudal_distance_window``; both ends
   inclusive). Two instances: refused when their d differ by less than
   ``chamber_min_distance_gap`` (``chambers_too_close`` on both); otherwise
   the nearer is rostral and the farther caudal only when the nearer lies in
   the rostral window and the farther in the caudal window, and neither
   chamber is seeded otherwise (``chamber_ambiguous`` on both). One instance:
   rostral inside the rostral window, caudal inside the caudal window, the
   other chamber an empty, not-valid seed (``chamber_not_detected``);
   outside both windows neither chamber is seeded (``chamber_ambiguous`` on
   both).

The eye reference (midpoint and separation), the two eye instances' areas and
the d of the instances are stored per row as float64 metrics, because the two
eye instances cannot be recovered from their union: the validator recomputes
each seeded chamber's d from its stored mask and the stored reference with
``chamber_distance`` and applies the same comparisons (``name_chambers``), and
applies ``eyes_plausible`` to the stored areas and separation with the body
area of the stored body mask; the stored areas must also add up to the union's
area within the allowed overlap. It cannot check that ``eyes_both`` is the
union of two instances, nor that the stored reference and areas are theirs.

The numbers of steps 4 and 6 (the two windows, the gap, the area ratio limit
and the separation range) are seeding parameters with recipe defaults
(``promptable_mask_prompt_recipes.effective_seed_rule_parameters``). The
functions here take a recipe that already carries the effective values
(``PromptRecipe.with_seed_rule_parameters``), so nothing in this module reads
a default. To choose values for another camera, species or age, the run also
stores, for every row with exactly two eye instances inside the body, whether
they were accepted or not, their area ratio and their separation over
sqrt(body area), and for every row with a valid ``eyes_both`` the d of its
instances, named or refused; ``measure_seed_rule_parameters`` prints their
distributions.

No contours, no eye geometry and no eye-pair relation are written.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .promptable_mask_prompt_recipes import LAYOUT_EYES_ROSTRAL_CAUDAL, PromptRecipe
from .promptable_mask_seed_intermediate import SeedIntermediate
from .subject_mask_seed_validation import CROP_PIXELS_NOT_NAMED_REASON, SEED_REASON_CODES

BODY, EYES, ROSTRAL, CAUDAL = range(4)
CHAMBERS = (ROSTRAL, CAUDAL)
EYE_MIDPOINT_METRIC = "eye_reference_midpoint_xy"
EYE_SEPARATION_METRIC = "eye_reference_separation_px"
EYE_AREA_METRIC = "eye_instance_area_px"
# For every row with exactly two eye instances inside the body, accepted or refused.
EYE_PAIR_AREA_RATIO_METRIC = "eye_pair_area_ratio"
EYE_PAIR_SEPARATION_RATIO_METRIC = "eye_pair_separation_over_sqrt_body_area"
INSTANCE_DISTANCE_METRIC = "swim_bladder_instance_distance"
_AXIS_EPS = 1.0e-6
_CODE = SEED_REASON_CODES
# The reasons each component of this layout may carry.
ALLOWED_REASONS = {
    BODY: frozenset(_CODE[name] for name in (
        "seeded", "no_detection", "too_many_detections", CROP_PIXELS_NOT_NAMED_REASON)),
    EYES: frozenset(_CODE[name] for name in (
        "seeded", "no_detection", "too_many_detections", "one_eye_only", "eyes_coincident",
        "eyes_overlap", "eyes_implausible", "body_unavailable", CROP_PIXELS_NOT_NAMED_REASON)),
    **{chamber: frozenset(_CODE[name] for name in (
        "seeded", "no_detection", "too_many_detections", "body_unavailable", "swim_bladders_overlap",
        "chambers_too_close", "chamber_not_detected", "eye_reference_unavailable", "chamber_ambiguous",
        CROP_PIXELS_NOT_NAMED_REASON)) for chamber in CHAMBERS},
}
COUNT_RULES = {
    "subject_body": "exactly_one_fish",
    "eyes_both": "exactly_two_plausible_eyes_written_as_their_union",
    "swim_bladder_rostral": "at_most_two_swim_bladders_the_one_in_the_rostral_distance_window",
    "swim_bladder_caudal": "at_most_two_swim_bladders_the_one_in_the_caudal_distance_window",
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


def in_window(distance: float, window: Sequence[float]) -> bool:
    """True when ``distance`` lies in the window, both ends inclusive."""

    return float(window[0]) <= float(distance) <= float(window[1])


def eyes_plausible(first_area: float, second_area: float, separation_px: float, body_area_px: float,
                   recipe: PromptRecipe) -> bool:
    """Whether two eye instances are plausibly the two eyes, by the recipe's two limits.

    The larger area over the smaller at most ``eyes_area_ratio_max``, and the
    centroid separation over sqrt(body area) within
    ``eye_separation_over_sqrt_body_area_range`` (both ends inclusive).
    """

    ratio = eye_area_ratio(first_area, second_area)
    scaled = eye_separation_ratio(separation_px, body_area_px)
    if not np.isfinite(ratio) or not np.isfinite(scaled):
        return False
    low, high = recipe.eye_separation_over_sqrt_body_area_range
    return ratio <= float(recipe.eyes_area_ratio_max) and float(low) <= scaled <= float(high)


def eye_area_ratio(first_area: float, second_area: float) -> float:
    """The larger of two eye instance areas over the smaller (NaN when one is empty)."""

    smaller, larger = sorted((float(first_area), float(second_area)))
    return larger / smaller if smaller > 0.0 else float("nan")


def eye_separation_ratio(separation_px: float, body_area_px: float) -> float:
    """The distance between two eye centroids over sqrt(body area in pixels) (NaN without a body)."""

    return (float(separation_px) / float(np.sqrt(float(body_area_px)))
            if float(body_area_px) > 0.0 else float("nan"))


def name_chambers(distances: Sequence[float], recipe: PromptRecipe) -> tuple[dict[int, int], str | None]:
    """Which of one or two instances (by ascending d) is which chamber, or why neither is.

    Returns ``({chamber: index into distances}, None)`` when at least one
    chamber is named, else ``({}, reason)``. ``distances`` must be ascending.
    """

    rostral, caudal = recipe.rostral_distance_window, recipe.caudal_distance_window
    if len(distances) == 2:
        if distances[1] - distances[0] < float(recipe.chamber_min_distance_gap):
            return {}, "chambers_too_close"
        if in_window(distances[0], rostral) and in_window(distances[1], caudal):
            return {ROSTRAL: 0, CAUDAL: 1}, None
        return {}, "chamber_ambiguous"
    if in_window(distances[0], rostral):
        return {ROSTRAL: 0}, None
    if in_window(distances[0], caudal):
        return {CAUDAL: 0}, None
    return {}, "chamber_ambiguous"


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
    eye_area = np.full((count, 2), np.nan, dtype=np.float64)
    pair_area_ratio = np.full((count,), np.nan, dtype=np.float64)
    pair_separation_ratio = np.full((count,), np.nan, dtype=np.float64)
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
            # Stored for every pair, accepted or refused, so the limits can be re-measured.
            pair_area_ratio[offset] = eye_area_ratio(np.count_nonzero(first), np.count_nonzero(second))
            pair_separation_ratio[offset] = eye_separation_ratio(apart, np.count_nonzero(body_mask))
            if apart <= _AXIS_EPS:
                reasons[offset, EYES] = _CODE["eyes_coincident"]
            elif mask_iou(first, second) > float(recipe.eyes_overlap_max_iou):
                reasons[offset, EYES] = _CODE["eyes_overlap"]
            elif not eyes_plausible(np.count_nonzero(first), np.count_nonzero(second), apart,
                                    np.count_nonzero(body_mask), recipe):
                reasons[offset, EYES] = _CODE["eyes_implausible"]
            else:
                masks[offset, EYES] = first | second
                probs[offset, EYES] = np.maximum(*(eyes.probabilities[int(index)] for index in eye_ix))
                scores[offset, EYES] = min(float(eyes.scores[int(index)]) for index in eye_ix)
                midpoint[offset] = (first_xy + second_xy) / 2.0
                separation[offset] = apart
                eye_area[offset] = (np.count_nonzero(first), np.count_nonzero(second))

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
            ascending = [d[item] for item in order]
            # Kept also for a refused pair or instance, so the windows can be re-measured.
            distance[offset, :len(found)] = ascending
            named, refusal = name_chambers(ascending, recipe)
            if refusal is not None:
                reasons[offset, list(CHAMBERS)] = _CODE[refusal]
            elif len(named) == 1:
                missing = CAUDAL if ROSTRAL in named else ROSTRAL
                reasons[offset, missing] = _CODE["chamber_not_detected"]
            for chamber, position in named.items():
                local = order[position]
                index = int(bladder_ix[local])
                masks[offset, chamber] = found[local]
                probs[offset, chamber] = bladders.probabilities[index]
                scores[offset, chamber] = bladders.scores[index]
    return {
        "masks": masks, "probs": probs, "reasons": reasons, "scores": scores,
        "detection_count": detection_count, "outside_dropped": outside_dropped,
        "eye_midpoint": midpoint, "eye_separation": separation, "eye_area": eye_area,
        "eye_pair_area_ratio": pair_area_ratio, "eye_pair_separation_ratio": pair_separation_ratio,
        "instance_distance": distance,
    }


def run_records(
    recipe: PromptRecipe, *, valid: np.ndarray, reasons: np.ndarray, defaults: PromptRecipe
) -> dict[str, Any]:
    """The run attributes of this layout that the left/right layout writes differently.

    ``recipe`` carries the effective seed rule parameters, ``defaults`` is the
    recipe as defined.
    """

    code = _CODE
    effective, default = recipe.seed_rule_parameters(), defaults.seed_rule_parameters()
    chambers = reasons[:, list(CHAMBERS)]
    return {
        "count_rules": dict(COUNT_RULES),
        "without_valid_body": "no_eyes_or_swim_bladder_chamber_seeded",
        "chamber_assignment": {
            "method": CHAMBER_ASSIGNMENT_METHOD,
            "seed_recipe_id": recipe.recipe_id,
            "rules": defaults.seed_rules(),
            # What this run was seeded with, the recipe's defaults, and what differs.
            "parameters": effective,
            "parameter_defaults": default,
            "parameters_overridden": {
                name: {"default": default[name], "effective": value}
                for name, value in effective.items() if value != default[name]},
            "eye_pair_area_ratio": f"metrics/{EYE_PAIR_AREA_RATIO_METRIC}",
            "eye_pair_separation_over_sqrt_body_area": f"metrics/{EYE_PAIR_SEPARATION_RATIO_METRIC}",
            "eye_pair_metrics": "every_row_with_exactly_two_eye_instances_inside_the_body_accepted_or_refused",
            "eye_reference_midpoint": f"metrics/{EYE_MIDPOINT_METRIC}",
            "eye_reference_separation": f"metrics/{EYE_SEPARATION_METRIC}",
            "eye_instance_area": f"metrics/{EYE_AREA_METRIC}",
            "instance_distance": f"metrics/{INSTANCE_DISTANCE_METRIC}",
            "instance_distance_order": "ascending_nearer_first_nan_where_not_measured",
            "eyes_both_rows": int(valid[:, EYES].sum()),
            "both_chambers_rows": int((valid[:, ROSTRAL] & valid[:, CAUDAL]).sum()),
            "rostral_only_rows": int((valid[:, ROSTRAL] & ~valid[:, CAUDAL]).sum()),
            "caudal_only_rows": int((valid[:, CAUDAL] & ~valid[:, ROSTRAL]).sum()),
            "chambers_too_close_rows": int((chambers[:, 0] == code["chambers_too_close"]).sum()),
            "swim_bladders_overlap_rows": int((chambers[:, 0] == code["swim_bladders_overlap"]).sum()),
            "eye_reference_unavailable_rows": int((chambers[:, 0] == code["eye_reference_unavailable"]).sum()),
            "chamber_ambiguous_rows": int((chambers[:, 0] == code["chamber_ambiguous"]).sum()),
            "eyes_implausible_rows": int((reasons[:, EYES] == code["eyes_implausible"]).sum()),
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
    rows with a valid ``eyes_both``, with two stored eye areas that add up to
    the union within the allowed overlap and pass ``eyes_plausible`` against
    the stored body mask; the chambers not overlapping beyond the recipe's
    limit; and, with each seeded chamber's d recomputed from its mask and the
    stored reference: the stored d, and that ``name_chambers`` names exactly
    the seeded chambers from it (each inside its window, a pair apart by at
    least the gap). A row marked ``chamber_ambiguous`` or
    ``chambers_too_close`` must store distances the rule refuses that way.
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
                        (EYE_AREA_METRIC, (rows, 2)), (INSTANCE_DISTANCE_METRIC, (rows, 2)),
                        (EYE_PAIR_AREA_RATIO_METRIC, (rows,)), (EYE_PAIR_SEPARATION_RATIO_METRIC, (rows,))):
        if (metrics is None or name not in metrics or np.dtype(metrics[name].dtype) != np.float64
                or tuple(int(v) for v in metrics[name].shape) != shape):
            return f"lacks metrics/{name} as {shape} float64"
    midpoint = np.asarray(metrics[EYE_MIDPOINT_METRIC][:])
    separation = np.asarray(metrics[EYE_SEPARATION_METRIC][:])
    eye_area = np.asarray(metrics[EYE_AREA_METRIC][:])
    stored = np.asarray(metrics[INSTANCE_DISTANCE_METRIC][:])
    pair_area_ratio = np.asarray(metrics[EYE_PAIR_AREA_RATIO_METRIC][:])
    pair_separation_ratio = np.asarray(metrics[EYE_PAIR_SEPARATION_RATIO_METRIC][:])
    referenced = (np.isfinite(midpoint).all(axis=1) & np.isfinite(separation) & (separation > _AXIS_EPS)
                  & np.isfinite(eye_area).all(axis=1))
    if not np.array_equal(referenced, eyes_valid) or np.any(~eyes_valid & ~(
            np.isnan(midpoint).all(axis=1) & np.isnan(separation) & np.isnan(eye_area).all(axis=1))):
        return "does not store the eye reference exactly on the rows with a valid eyes_both"
    refused = {code[name]: name for name in ("chambers_too_close", "chamber_ambiguous")}
    overlap = float(recipe.eyes_overlap_max_iou)
    for start in range(0, rows, row_block):
        block = np.asarray(masks[start:start + row_block]).astype(bool)
        for offset in range(block.shape[0]):
            row = start + offset
            if eyes_valid[row]:
                union = int(np.count_nonzero(block[offset, EYES]))
                total = float(eye_area[row].sum())
                if not (eye_area[row] > 0).all() or not union <= total <= union * (1.0 + overlap) + 1.0e-6:
                    return (f"stores eye instance areas {eye_area[row].tolist()} on row {row}; its eyes_both "
                            f"mask has {union} pixels")
                body_area = np.count_nonzero(block[offset, BODY])
                if not eyes_plausible(eye_area[row, 0], eye_area[row, 1], separation[row], body_area, recipe):
                    return (f"has an eyes_both seed whose two eyes are not plausible by the run's seed rule "
                            f"parameters (row {row})")
                if (pair_area_ratio[row] != eye_area_ratio(eye_area[row, 0], eye_area[row, 1])
                        or pair_separation_ratio[row] != eye_separation_ratio(separation[row], body_area)):
                    return (f"stores eye pair ratios {pair_area_ratio[row]}, {pair_separation_ratio[row]} on "
                            f"row {row} that its eye areas, separation and body do not give")
            if reasons[row, ROSTRAL] in refused:
                finite = [float(value) for value in stored[row] if np.isfinite(value)]
                if not finite or finite != sorted(finite) or name_chambers(finite, recipe)[1] != refused[
                        int(reasons[row, ROSTRAL])]:
                    return (f"marks {refused[int(reasons[row, ROSTRAL])]!r} on row {row}, whose stored swim "
                            f"bladder distances {stored[row].tolist()} the recipe does not refuse that way")
            if not (rostral[row] or caudal[row]):
                continue
            if rostral[row] and caudal[row] and mask_iou(block[offset, ROSTRAL], block[offset, CAUDAL]) > float(
                    recipe.swim_bladders_overlap_max_iou):
                return f"has overlapping swim bladder chambers (row {row})"
            seeded = [chamber for chamber in CHAMBERS if valid[row, chamber]]
            measured = [chamber_distance(block[offset, chamber], midpoint[row], separation[row])
                        for chamber in seeded]
            if stored[row, :len(measured)].tolist() != measured or not np.isnan(stored[row, len(measured):]).all():
                return (f"stores swim bladder distances {stored[row].tolist()} on row {row}; its chamber "
                        f"masks give {measured}")
            # The rule, applied to the recomputed distances, must name exactly these chambers.
            named, _refusal = name_chambers(sorted(measured), recipe)
            if measured != sorted(measured) or sorted(named) != seeded:
                return (f"seeds {[recipe.mask_labels[chamber] for chamber in seeded]} on row {row} at "
                        f"distances {measured}, which the run's windows "
                        f"{list(recipe.rostral_distance_window)} and {list(recipe.caudal_distance_window)} "
                        f"and gap {float(recipe.chamber_min_distance_gap)} do not name that way")
    return None


__all__ = [
    "ALLOWED_REASONS",
    "CHAMBER_ASSIGNMENT_METHOD",
    "EYE_AREA_METRIC",
    "EYE_MIDPOINT_METRIC",
    "EYE_PAIR_AREA_RATIO_METRIC",
    "EYE_PAIR_SEPARATION_RATIO_METRIC",
    "EYE_SEPARATION_METRIC",
    "INSTANCE_DISTANCE_METRIC",
    "chamber_distance",
    "check_eyes_rostral_caudal_run",
    "decide_rows",
    "eye_area_ratio",
    "eye_separation_ratio",
    "eyes_plausible",
    "in_window",
    "mask_iou",
    "name_chambers",
    "run_records",
]
