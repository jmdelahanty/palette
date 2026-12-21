"""Physical access-unit and resize contract for sampled training images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID = "palette.sampled_training_image_storage.v1"
SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_SCHEMA_ID = (
    "palette.sampled_training_downsample_transform.v1"
)
# v2 names a registered recipe and writes out every parameter of it. v1
# documents stay valid and keep their meaning; they are never rewritten as v2.
# Design: docs/design/2026-12-09-training-image-letterbox/README.md.
SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_V2_SCHEMA_ID = (
    "palette.sampled_training_downsample_transform.v2"
)
RIG_DETECTOR_LETTERBOX_RECIPE_ID = "rig_detector_letterbox_v1"

_V1_TRANSFORM_KEYS = frozenset(
    {
        "schema_id",
        "source_shape_hw",
        "stored_shape_hw",
        "resized_shape_hw",
        "padding_tblr",
        "mode",
        "interpolation",
        "padding_value_uint8",
    }
)
_V2_TRANSFORM_KEYS = _V1_TRANSFORM_KEYS | frozenset(
    {
        "recipe_id",
        "content_size_rounding",
        "sampling",
        "sampled_content_shape_hw",
        "axis_scale_xy",
        "recipe_reference",
    }
)


@dataclass(frozen=True)
class TrainingImageRecipe:
    """One registered way of making a stored training image from a source frame.

    A v2 transform is accepted only if it names a registered recipe and every
    parameter in it equals what the recipe computes. A pad value is therefore a
    property of a recipe, never a free number in an attribute.

    ``proven_by_fixture`` is false while the recipe is a reading of the
    producer's source code that has not yet reproduced the producer's own
    output. Writers of production stores must refuse an unproven recipe. It is
    true only for a recipe whose ``reference["contract"]`` names the
    producer's published fixture and whose pixels reproduce that fixture.
    """

    recipe_id: str
    padding_value_uint8: int
    interpolation: str
    content_size_rounding: str
    sampling: str
    reference: Mapping[str, Any]
    proven_by_fixture: bool


TRAINING_IMAGE_RECIPES: Mapping[str, TrainingImageRecipe] = {
    RIG_DETECTOR_LETTERBOX_RECIPE_ID: TrainingImageRecipe(
        recipe_id=RIG_DETECTOR_LETTERBOX_RECIPE_ID,
        # Orange's detector input with its spatial input mask OFF. With the
        # mask on, Orange fills padding and everything outside the dish with
        # its outside_tensor_value instead; that is a different recipe.
        padding_value_uint8=114,
        interpolation="bilinear",
        content_size_rounding="truncate",
        sampling="corner_aligned_no_half_pixel",
        reference={
            "producer": "orange",
            "source_file": "src/optimized_yolo_preprocess.cu",
            "function": "mono_to_yolo_pixel",
            "producer_commit": "c99296de",
            "spatial_input_mask": "off",
            # Orange's contract and byte-exact fixture, pinned from the merged
            # agent-contracts commit. The 12 mask-off planes are the proof.
            "contract": {
                "repository": "agent-contracts",
                "commit": "0f2a70ac958abb2c5a83ca13131d5319bbd55f27",
                "path": "orange-palette/rig_detector_letterbox_v1/README.md",
                "sha256": (
                    "15b4c153a025fc1e9e4785fefa5a4d057d65a20a531a1dc7c3417e884745e1b8"
                ),
                "fixture_sha256sums_sha256": (
                    "96c3cbe5c440d0e3e56fe9a34f07925d7606b3fae04fbac602e7a52b1a3009a3"
                ),
                "producer_kernel_git_blob": (
                    "b946543b9e4ba19648135f47fad13d557253b0f4"
                ),
            },
        },
        # Reproduced on 2026-12-20: every pixel of all six fixture frames.
        proven_by_fixture=True,
    )
}


def sampled_training_image_chunk_shape(
    shape: Sequence[int],
) -> tuple[int, int, int]:
    """Return the complete single-frame chunk required by training images."""

    normalized = tuple(int(value) for value in shape)
    if len(normalized) != 3:
        raise ValueError(
            "Sampled training image arrays must have shape [frame, height, width]."
        )
    _frames, height, width = normalized
    if height <= 0 or width <= 0:
        raise ValueError("Sampled training image height and width must be positive.")
    return (1, height, width)


def compute_letterbox_dimensions(
    source_h: int,
    source_w: int,
    target_h: int,
    target_w: int,
) -> tuple[int, int, int, int, int, int]:
    """Return resized H/W followed by top/bottom/left/right padding."""

    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("Source and target image dimensions must be positive.")
    scale = min(target_h / source_h, target_w / source_w)
    resized_h = max(1, min(target_h, int(round(source_h * scale))))
    resized_w = max(1, min(target_w, int(round(source_w * scale))))
    pad_top = (target_h - resized_h) // 2
    pad_bottom = target_h - resized_h - pad_top
    pad_left = (target_w - resized_w) // 2
    pad_right = target_w - resized_w - pad_left
    return resized_h, resized_w, pad_top, pad_bottom, pad_left, pad_right


def sampled_training_downsample_transform(
    *,
    source_hw: Sequence[int],
    target_hw: Sequence[int],
    method: str,
    preserve_aspect: bool,
) -> dict[str, Any]:
    """Build the exact persisted source-frame to ``images_ds`` transform."""

    source = tuple(int(value) for value in source_hw)
    target = tuple(int(value) for value in target_hw)
    if len(source) != 2 or len(target) != 2:
        raise ValueError("source_hw and target_hw must both be [height, width].")
    source_h, source_w = source
    target_h, target_w = target
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("Source and target image dimensions must be positive.")

    if preserve_aspect:
        (
            resized_h,
            resized_w,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
        ) = compute_letterbox_dimensions(source_h, source_w, target_h, target_w)
        mode = "aspect_preserving_letterbox"
    else:
        resized_h, resized_w = target_h, target_w
        pad_top = pad_bottom = pad_left = pad_right = 0
        mode = "direct_resize"

    return {
        "schema_id": SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_SCHEMA_ID,
        "source_shape_hw": [source_h, source_w],
        "stored_shape_hw": [target_h, target_w],
        "resized_shape_hw": [resized_h, resized_w],
        "padding_tblr": [pad_top, pad_bottom, pad_left, pad_right],
        "mode": mode,
        "interpolation": str(method),
        "padding_value_uint8": 0,
    }


def direct_resize_preserves_aspect(
    source_hw: Sequence[int], stored_hw: Sequence[int]
) -> bool:
    """Whether resizing straight to ``stored_hw`` keeps the frame's proportions.

    Exact, in integers: a source and a stored image have the same aspect ratio
    only when ``source_h * stored_w == source_w * stored_h``. There is no
    tolerance, because any tolerance is a distortion somebody chose silently.
    """

    source_h, source_w = (int(value) for value in source_hw)
    stored_h, stored_w = (int(value) for value in stored_hw)
    if min(source_h, source_w, stored_h, stored_w) <= 0:
        raise ValueError("Source and stored image dimensions must be positive.")
    return source_h * stored_w == source_w * stored_h


def require_direct_resize_preserves_aspect(
    source_hw: Sequence[int], stored_hw: Sequence[int], *, writer: str
) -> None:
    """Refuse a direct resize that would stretch the frame.

    A stretched image is not what any rig detector sees, and boxes drawn on it
    cannot be compared with boxes on the rig's input. A frame whose shape does
    not match the stored image needs a registered recipe (see
    ``TRAINING_IMAGE_RECIPES``), which this writer does not apply.
    """

    if direct_resize_preserves_aspect(source_hw, stored_hw):
        return
    source_h, source_w = (int(value) for value in source_hw)
    stored_h, stored_w = (int(value) for value in stored_hw)
    raise ValueError(
        f"{writer} would stretch a {source_h}x{source_w} (height x width) frame "
        f"into {stored_h}x{stored_w}, which changes its proportions. Make the "
        "stored image with a registered training image recipe instead "
        f"(registered: {', '.join(sorted(TRAINING_IMAGE_RECIPES))}); the sampled "
        "training importer applies one when import.downsampled.recipe names it."
    )


def require_proven_training_image_recipe(recipe_id: str, *, writer: str) -> None:
    """Refuse a recipe that has not reproduced its producer's own output."""

    recipe = TRAINING_IMAGE_RECIPES.get(str(recipe_id))
    if recipe is None:
        raise ValueError(f"Unknown training image recipe {recipe_id!r}.")
    if not recipe.proven_by_fixture:
        raise ValueError(
            f"{writer} refuses training image recipe {recipe_id!r}: it is a "
            "reading of the producer's source code and has not yet reproduced "
            "a fixture made by the producer. Production stores wait for that "
            "fixture."
        )


def _shape_hw(value: object, name: str) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(item) is not int or item <= 0 for item in value)
    ):
        raise ValueError(f"{name} must be [height, width] of positive integers.")
    return int(value[0]), int(value[1])


def _rig_letterbox_geometry(
    source_hw: tuple[int, int], stored_hw: tuple[int, int]
) -> dict[str, Any]:
    """Orange's letterbox geometry, in the float32 arithmetic Orange uses."""

    f32 = np.float32
    source_h, source_w = source_hw
    stored_h, stored_w = stored_hw
    scale = min(f32(stored_w) / f32(source_w), f32(stored_h) / f32(source_h))
    # Truncated, not rounded: the float32 product can fall one pixel short.
    content_w = int(f32(source_w) * scale)
    content_h = int(f32(source_h) * scale)
    if content_w <= 0 or content_h <= 0:
        raise ValueError("The source frame is too small for this stored size.")
    pad_left = (stored_w - content_w) // 2
    pad_top = (stored_h - content_h) // 2
    # Orange fills where pad <= coordinate < stored - pad, so an odd difference
    # leaves the filled region one pixel larger than the scaled content.
    return {
        "content_hw": (content_h, content_w),
        "filled_hw": (stored_h - 2 * pad_top, stored_w - 2 * pad_left),
        "pad_top": pad_top,
        "pad_left": pad_left,
        # Separate per-axis factors; they differ for non-square frames.
        "scale_x": f32(source_w) / f32(content_w),
        "scale_y": f32(source_h) / f32(content_h),
    }


def training_image_transform_v2(
    *, source_hw: Sequence[int], target_hw: Sequence[int], recipe_id: str
) -> dict[str, Any]:
    """Build the exact persisted v2 transform for a registered recipe."""

    recipe = TRAINING_IMAGE_RECIPES.get(str(recipe_id))
    if recipe is None:
        raise ValueError(f"Unknown training image recipe {recipe_id!r}.")
    source = _shape_hw(list(int(v) for v in source_hw), "source_hw")
    stored = _shape_hw(list(int(v) for v in target_hw), "target_hw")
    geometry = _rig_letterbox_geometry(source, stored)
    pad_top, pad_left = geometry["pad_top"], geometry["pad_left"]
    return {
        "schema_id": SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_V2_SCHEMA_ID,
        "recipe_id": recipe.recipe_id,
        "source_shape_hw": list(source),
        "stored_shape_hw": list(stored),
        "resized_shape_hw": list(geometry["filled_hw"]),
        "sampled_content_shape_hw": list(geometry["content_hw"]),
        "padding_tblr": [pad_top, pad_top, pad_left, pad_left],
        "mode": "aspect_preserving_letterbox",
        "interpolation": recipe.interpolation,
        "padding_value_uint8": recipe.padding_value_uint8,
        "content_size_rounding": recipe.content_size_rounding,
        "sampling": recipe.sampling,
        "axis_scale_xy": [float(geometry["scale_x"]), float(geometry["scale_y"])],
        "recipe_reference": dict(recipe.reference),
    }


def validate_training_image_transform(transform: object) -> str:
    """Return ``"v1"`` or the recipe id of a well-formed transform; else raise.

    Every value is recomputed from the source and stored shapes and must equal
    the document, so a hand-edited pad value or offset is refused.
    """

    if not isinstance(transform, Mapping):
        raise ValueError("A training image transform must be a mapping.")
    schema_id = transform.get("schema_id")
    if schema_id == SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_SCHEMA_ID:
        if set(transform) != _V1_TRANSFORM_KEYS:
            raise ValueError("A v1 training image transform has exactly eight keys.")
        mode = transform.get("mode")
        if mode not in {"direct_resize", "aspect_preserving_letterbox"}:
            raise ValueError(f"Unknown v1 training image transform mode {mode!r}.")
        expected = sampled_training_downsample_transform(
            source_hw=_shape_hw(transform.get("source_shape_hw"), "source_shape_hw"),
            target_hw=_shape_hw(transform.get("stored_shape_hw"), "stored_shape_hw"),
            method=str(transform.get("interpolation")),
            preserve_aspect=mode == "aspect_preserving_letterbox",
        )
        if dict(transform) != expected:
            raise ValueError("The v1 training image transform is not self-consistent.")
        return "v1"
    if schema_id == SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_V2_SCHEMA_ID:
        if set(transform) != _V2_TRANSFORM_KEYS:
            raise ValueError("A v2 training image transform has a fixed key set.")
        recipe_id = transform.get("recipe_id")
        if not isinstance(recipe_id, str) or recipe_id not in TRAINING_IMAGE_RECIPES:
            raise ValueError(f"Unregistered training image recipe {recipe_id!r}.")
        expected = training_image_transform_v2(
            source_hw=_shape_hw(transform.get("source_shape_hw"), "source_shape_hw"),
            target_hw=_shape_hw(transform.get("stored_shape_hw"), "stored_shape_hw"),
            recipe_id=recipe_id,
        )
        if dict(transform) != expected:
            raise ValueError(
                f"The transform does not equal recipe {recipe_id!r} for its shapes."
            )
        return recipe_id
    raise ValueError(f"Unknown training image transform schema {schema_id!r}.")


def _fused_multiply_add_float32(
    a: np.ndarray, c: np.ndarray, addend: np.ndarray
) -> np.ndarray:
    """``a * c + addend`` in float32 with one rounding, as a hardware FMA gives.

    numpy has no fused multiply-add. The product of two float32 values is
    exact in float64. Adding ``addend`` in float64 may round, and rounding
    that sum again to float32 is wrong only when the float64 sum lands exactly
    halfway between two float32 values while the true sum does not. The exact
    error of the float64 addition (TwoSum) says which side the true sum is on.
    """

    product = a.astype(np.float64) * c.astype(np.float64)
    term = np.broadcast_to(addend.astype(np.float64), product.shape)
    total = product + term
    partial = total - product
    residual = (product - (total - partial)) + (term - partial)
    rounded = total.astype(np.float32)
    back = rounded.astype(np.float64)
    upper = np.nextafter(rounded, np.float32(np.inf))
    lower = np.nextafter(rounded, np.float32(-np.inf))
    halfway_above = (total > back) & ((total - back) == (upper.astype(np.float64) - total))
    halfway_below = (total < back) & ((back - total) == (total - lower.astype(np.float64)))
    rounded = np.where(halfway_above & (residual > 0), upper, rounded)
    rounded = np.where(halfway_below & (residual < 0), lower, rounded)
    return rounded.astype(np.float32, copy=False)


def _rig_lerp(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """One bilinear step exactly as the rig's compiled kernel evaluates it.

    The kernel computes ``a * (1 - w) + b * w``, which its compiler contracts
    to ``fma(a, 1 - w, b * w)``: ``b * w`` is rounded to float32 first, then
    the fused multiply-add is rounded once. The textbook ``a + (b - a) * w``
    differs by a few float32 ulp, which is enough to round a value near a .5
    tie to the other uint8 level (Orange's fixture, 2026-12-19: one pixel in
    five frames).
    """

    f32 = np.float32
    weight = weight.astype(f32, copy=False)
    one_minus_weight = (f32(1.0) - weight).astype(f32)
    weighted_b = (b.astype(np.float64) * weight.astype(np.float64)).astype(f32)
    return _fused_multiply_add_float32(a, one_minus_weight, weighted_b)


def apply_training_image_transform(
    frame: np.ndarray, transform: Mapping[str, Any]
) -> np.ndarray:
    """Make the stored image from one source frame under a v2 recipe.

    This is the only implementation of a v2 recipe's pixels. v1 transforms are
    made by their own writers and are refused here.
    """

    recipe_id = validate_training_image_transform(transform)
    if recipe_id != RIG_DETECTOR_LETTERBOX_RECIPE_ID:
        raise ValueError(
            "Only registered v2 recipes are applied here; a v1 image is made by "
            "the writer that records it."
        )
    source = np.asarray(frame)
    source_h, source_w = (int(v) for v in transform["source_shape_hw"])
    stored_h, stored_w = (int(v) for v in transform["stored_shape_hw"])
    if source.dtype != np.uint8 or source.shape != (source_h, source_w):
        raise ValueError(
            f"The frame must be uint8 with shape {(source_h, source_w)}, "
            f"not {source.dtype} {source.shape}."
        )
    f32 = np.float32
    geometry = _rig_letterbox_geometry((source_h, source_w), (stored_h, stored_w))
    pad_top, pad_left = geometry["pad_top"], geometry["pad_left"]
    ys, xs = np.arange(stored_h), np.arange(stored_w)
    inside_y = (ys >= pad_top) & (ys < stored_h - pad_top)
    inside_x = (xs >= pad_left) & (xs < stored_w - pad_left)
    # No half-pixel offset: stored index i reads source position (i - pad) * s.
    source_y = (ys - pad_top).astype(f32) * geometry["scale_y"]
    source_x = (xs - pad_left).astype(f32) * geometry["scale_x"]
    # The weight is taken before the index is clamped, as Orange does.
    weight_y = (source_y - np.floor(source_y)).astype(f32)[:, None]
    weight_x = (source_x - np.floor(source_x)).astype(f32)[None, :]
    y0 = np.clip(np.floor(source_y).astype(np.int64), 0, source_h - 1)
    x0 = np.clip(np.floor(source_x).astype(np.int64), 0, source_w - 1)
    y1 = np.minimum(y0 + 1, source_h - 1)
    x1 = np.minimum(x0 + 1, source_w - 1)
    # Lerp in x on both rows, then in y, each in the rig's own float32 form.
    top = _rig_lerp(
        source[y0][:, x0].astype(f32), source[y0][:, x1].astype(f32), weight_x
    )
    bottom = _rig_lerp(
        source[y1][:, x0].astype(f32), source[y1][:, x1].astype(f32), weight_x
    )
    value = _rig_lerp(top, bottom, weight_y)
    stored = np.full(
        (stored_h, stored_w), int(transform["padding_value_uint8"]), dtype=np.uint8
    )
    inside = inside_y[:, None] & inside_x[None, :]
    # Orange emits value / 255 as float32; the stored image is that value
    # rounded to uint8, which a loader divides by 255 again.
    stored[inside] = np.clip(np.rint(value[inside]), 0, 255).astype(np.uint8)
    return stored


def _box_axis_terms(
    transform: Mapping[str, Any],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Per axis: (source extent, stored extent, source px per stored px, offset).

    A source position ``u`` (pixels, image spanning 0..extent) appears at stored
    position ``u / factor + offset``.
    """

    recipe_id = validate_training_image_transform(transform)
    source_h, source_w = (float(v) for v in transform["source_shape_hw"])
    stored_h, stored_w = (float(v) for v in transform["stored_shape_hw"])
    pad_top, _pad_bottom, pad_left, _pad_right = (
        float(v) for v in transform["padding_tblr"]
    )
    if recipe_id == "v1":
        resized_h, resized_w = (float(v) for v in transform["resized_shape_hw"])
        factor_x, factor_y = source_w / resized_w, source_h / resized_h
        offset_x, offset_y = pad_left, pad_top
    else:
        factor_x, factor_y = (float(v) for v in transform["axis_scale_xy"])
        # Stored pixel centre i + 0.5 shows source index (i - pad) * factor,
        # whose centre is at (i - pad) * factor + 0.5. Solving for the stored
        # position gives a constant shift of 0.5 - 0.5 / factor pixels.
        offset_x = pad_left + 0.5 - 0.5 / factor_x
        offset_y = pad_top + 0.5 - 0.5 / factor_y
    return (
        (source_w, stored_w, factor_x, offset_x),
        (source_h, stored_h, factor_y, offset_y),
    )


def _boxes(boxes: object) -> np.ndarray:
    values = np.asarray(boxes, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 4:
        raise ValueError("Boxes must have shape [..., 4] as normalised cxcywh.")
    return values


def source_to_stored_boxes(boxes: object, transform: Mapping[str, Any]) -> np.ndarray:
    """Map cxcywh boxes normalised to the source frame onto the stored image."""

    values = _boxes(boxes)
    axis_x, axis_y = _box_axis_terms(transform)
    result = np.empty_like(values)
    for centre, size, (source, stored, factor, offset) in (
        (0, 2, axis_x),
        (1, 3, axis_y),
    ):
        result[..., centre] = (values[..., centre] * source / factor + offset) / stored
        result[..., size] = values[..., size] * source / factor / stored
    return result


def stored_to_source_boxes(boxes: object, transform: Mapping[str, Any]) -> np.ndarray:
    """Map cxcywh boxes normalised to the stored image back to the source frame."""

    values = _boxes(boxes)
    axis_x, axis_y = _box_axis_terms(transform)
    result = np.empty_like(values)
    for centre, size, (source, stored, factor, offset) in (
        (0, 2, axis_x),
        (1, 3, axis_y),
    ):
        result[..., centre] = (values[..., centre] * stored - offset) * factor / source
        result[..., size] = values[..., size] * stored * factor / source
    return result


__all__ = [
    "RIG_DETECTOR_LETTERBOX_RECIPE_ID",
    "SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_SCHEMA_ID",
    "SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_V2_SCHEMA_ID",
    "SAMPLED_TRAINING_IMAGE_STORAGE_SCHEMA_ID",
    "TRAINING_IMAGE_RECIPES",
    "TrainingImageRecipe",
    "apply_training_image_transform",
    "compute_letterbox_dimensions",
    "direct_resize_preserves_aspect",
    "require_direct_resize_preserves_aspect",
    "require_proven_training_image_recipe",
    "sampled_training_downsample_transform",
    "sampled_training_image_chunk_shape",
    "source_to_stored_boxes",
    "stored_to_source_boxes",
    "training_image_transform_v2",
    "validate_training_image_transform",
]
