"""The v2 training image transform: registered recipes, pixels and box mapping.

The rig recipe here is a reading of Orange's source that the orange agent
confirmed in words on 2026-12-09. It has NOT yet reproduced a fixture of
Orange's own output; ``proven_by_fixture`` stays false until it does.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fisheye.shared.zarr.manifest_digest import canonical_json_sha256
from fisheye.shared.zarr.training_image_storage import (
    RIG_DETECTOR_LETTERBOX_RECIPE_ID,
    SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_V2_SCHEMA_ID,
    TRAINING_IMAGE_RECIPES,
    apply_training_image_transform,
    sampled_training_downsample_transform,
    source_to_stored_boxes,
    stored_to_source_boxes,
    training_image_transform_v2,
    validate_training_image_transform,
)

LANE_HW = (1792, 4512)
SQUARE_HW = (4512, 4512)
STORED_HW = (640, 640)


def _rig(source_hw=LANE_HW, target_hw=STORED_HW):
    return training_image_transform_v2(
        source_hw=source_hw,
        target_hw=target_hw,
        recipe_id=RIG_DETECTOR_LETTERBOX_RECIPE_ID,
    )


# --- v1 is untouched ----------------------------------------------------------


@pytest.mark.parametrize(
    ("source_hw", "method", "preserve_aspect", "digest"),
    [
        (
            (4512, 4512),
            "area",
            False,
            "d6a40265773494f043a89ae81ae7659b8614a34d6ee459c43012fc78b42d959e",
        ),
        (
            (4512, 4512),
            "area",
            True,
            "63a706ac0a329e85e23524f336fdf5e867dd3cede34bdae0cc986db29705e0fd",
        ),
        (
            (1792, 4512),
            "area",
            True,
            "2e9a53517679cc98c6c54c1b8b7a2bb0c5e57cded763407e86c14bea7c31b2b0",
        ),
        (
            (1792, 4512),
            "bilinear",
            False,
            "630199d9983158da8d9bd0f2c6f2420e9360b60fdf4b594eb0618c0c71024359",
        ),
        (
            (1464, 1936),
            "area",
            True,
            "186b2d878d0a77eddf76be209c0e0aaf7789e842e3a2bd9d45b8c6789044baf6",
        ),
    ],
)
def test_v1_documents_keep_their_exact_bytes(
    source_hw, method, preserve_aspect, digest
) -> None:
    # Digests taken from main 4ee414b9 before this module changed.
    transform = sampled_training_downsample_transform(
        source_hw=source_hw,
        target_hw=STORED_HW,
        method=method,
        preserve_aspect=preserve_aspect,
    )
    assert canonical_json_sha256(transform) == digest
    assert transform["padding_value_uint8"] == 0
    assert validate_training_image_transform(transform) == "v1"


# --- the rig recipe ----------------------------------------------------------


def test_rig_recipe_for_the_lane_camera_is_orange_geometry() -> None:
    transform = _rig()
    assert transform == {
        "schema_id": SAMPLED_TRAINING_DOWNSAMPLE_TRANSFORM_V2_SCHEMA_ID,
        "recipe_id": "rig_detector_letterbox_v1",
        "source_shape_hw": [1792, 4512],
        "stored_shape_hw": [640, 640],
        "resized_shape_hw": [254, 640],
        "sampled_content_shape_hw": [254, 640],
        "padding_tblr": [193, 193, 0, 0],
        "mode": "aspect_preserving_letterbox",
        "interpolation": "bilinear",
        "padding_value_uint8": 114,
        "content_size_rounding": "truncate",
        "sampling": "corner_aligned_no_half_pixel",
        # float32(4512)/float32(640) and float32(1792)/float32(254).
        "axis_scale_xy": [7.050000190734863, 7.055118083953857],
        "recipe_reference": {
            "producer": "orange",
            "source_file": "src/optimized_yolo_preprocess.cu",
            "function": "mono_to_yolo_pixel",
            "producer_commit": "c99296de",
            "spatial_input_mask": "off",
            "contract": None,
        },
    }
    assert validate_training_image_transform(transform) == "rig_detector_letterbox_v1"
    # Plain JSON, and the same document every time.
    assert json.loads(json.dumps(transform)) == transform
    assert canonical_json_sha256(transform) == canonical_json_sha256(_rig())


def test_rig_recipe_truncates_and_keeps_the_odd_padding_row() -> None:
    # 1464 * float32(640/1936) truncates to 483, one less than rounding gives.
    transform = _rig(source_hw=(1464, 1936))
    assert transform["sampled_content_shape_hw"] == [483, 640]
    assert transform["padding_tblr"] == [78, 78, 0, 0]
    # 640 - 483 is odd: Orange fills rows 78..561, one more than the content.
    assert transform["resized_shape_hw"] == [484, 640]
    # A square frame has no padding and one factor.
    square = _rig(source_hw=SQUARE_HW)
    assert square["padding_tblr"] == [0, 0, 0, 0]
    assert square["axis_scale_xy"][0] == square["axis_scale_xy"][1]


def test_the_rig_recipe_is_registered_but_not_yet_proven() -> None:
    recipe = TRAINING_IMAGE_RECIPES[RIG_DETECTOR_LETTERBOX_RECIPE_ID]
    assert recipe.padding_value_uint8 == 114
    assert recipe.reference["spatial_input_mask"] == "off"
    # Flip this only together with a test that reproduces Orange's own fixture.
    assert recipe.proven_by_fixture is False


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda t: t.update(padding_value_uint8=0), "does not equal recipe"),
        (lambda t: t.update(padding_value_uint8=37), "does not equal recipe"),
        (lambda t: t.update(padding_tblr=[192, 194, 0, 0]), "does not equal recipe"),
        (lambda t: t.update(axis_scale_xy=[7.05, 7.05]), "does not equal recipe"),
        (lambda t: t.update(recipe_id="my_letterbox"), "Unregistered"),
        (lambda t: t.pop("sampling"), "fixed key set"),
        (lambda t: t.update(extra=1), "fixed key set"),
        (lambda t: t.update(schema_id="palm3.orange_exact_letterbox.v1"), "Unknown"),
        (lambda t: t.update(source_shape_hw=[1792.0, 4512]), "positive integers"),
    ],
)
def test_a_hand_edited_transform_is_refused(edit, message) -> None:
    transform = _rig()
    edit(transform)
    with pytest.raises(ValueError, match=message):
        validate_training_image_transform(transform)


def test_v1_cannot_carry_a_pad_value_either() -> None:
    transform = sampled_training_downsample_transform(
        source_hw=LANE_HW, target_hw=STORED_HW, method="area", preserve_aspect=True
    )
    transform["padding_value_uint8"] = 114
    with pytest.raises(ValueError, match="not self-consistent"):
        validate_training_image_transform(transform)
    with pytest.raises(ValueError, match="Unknown training image recipe"):
        training_image_transform_v2(
            source_hw=LANE_HW, target_hw=STORED_HW, recipe_id="pad_114"
        )


# --- pixels -------------------------------------------------------------------


def _reference_pixel(frame, transform, row, col):
    """One stored pixel, computed the slow way from the documented formula."""
    f32 = np.float32
    pad_top, _b, pad_left, _r = transform["padding_tblr"]
    stored_h, stored_w = transform["stored_shape_hw"]
    if not (
        pad_top <= row < stored_h - pad_top and pad_left <= col < stored_w - pad_left
    ):
        return transform["padding_value_uint8"]
    scale_x, scale_y = (f32(v) for v in transform["axis_scale_xy"])
    sy, sx = f32(row - pad_top) * scale_y, f32(col - pad_left) * scale_x
    wy, wx = sy - np.floor(sy), sx - np.floor(sx)
    height, width = frame.shape
    y0 = int(min(max(np.floor(sy), 0), height - 1))
    x0 = int(min(max(np.floor(sx), 0), width - 1))
    y1, x1 = min(y0 + 1, height - 1), min(x0 + 1, width - 1)
    top = f32(frame[y0, x0]) + (f32(frame[y0, x1]) - f32(frame[y0, x0])) * wx
    bottom = f32(frame[y1, x0]) + (f32(frame[y1, x1]) - f32(frame[y1, x0])) * wx
    return int(np.clip(np.rint(top + (bottom - top) * wy), 0, 255))


def test_stored_image_has_gray_bands_and_the_documented_pixels() -> None:
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, LANE_HW, dtype=np.uint8)
    transform = _rig()
    stored = apply_training_image_transform(frame, transform)
    assert stored.shape == (640, 640) and stored.dtype == np.uint8
    assert np.all(stored[:193] == 114) and np.all(stored[447:] == 114)
    # Content rows 193..446 hold the frame, not the pad value.
    assert not np.all(stored[193:447] == 114)
    # No half-pixel offset: the first content pixel is exactly source (0, 0).
    assert stored[193, 0] == frame[0, 0]
    for row, col in [
        (193, 0),
        (193, 639),
        (446, 0),
        (446, 639),
        (300, 317),
        (192, 5),
        (447, 5),
    ]:
        assert stored[row, col] == _reference_pixel(frame, transform, row, col)
    for row, col in rng.integers(0, 640, size=(200, 2)).tolist():
        assert stored[row, col] == _reference_pixel(frame, transform, row, col)


def test_a_constant_frame_stays_constant_and_a_square_frame_has_no_bands() -> None:
    transform = _rig(source_hw=(1464, 1936))
    stored = apply_training_image_transform(
        np.full((1464, 1936), 200, dtype=np.uint8), transform
    )
    # Rows 78..561 are filled, including the extra row from the odd difference.
    assert np.all(stored[78:562] == 200)
    assert np.all(stored[:78] == 114) and np.all(stored[562:] == 114)
    small = _rig(source_hw=(96, 96), target_hw=(32, 32))
    frame = np.arange(96 * 96, dtype=np.uint32).reshape(96, 96).astype(np.uint8)
    assert not np.any(apply_training_image_transform(frame, small) != frame[::3, ::3])


def test_apply_refuses_the_wrong_frame_and_v1_transforms() -> None:
    transform = _rig()
    with pytest.raises(ValueError, match="must be uint8 with shape"):
        apply_training_image_transform(np.zeros((640, 640), np.uint8), transform)
    with pytest.raises(ValueError, match="must be uint8 with shape"):
        apply_training_image_transform(np.zeros(LANE_HW, np.float32), transform)
    v1 = sampled_training_downsample_transform(
        source_hw=LANE_HW, target_hw=STORED_HW, method="area", preserve_aspect=True
    )
    with pytest.raises(ValueError, match="made by the writer that records it"):
        apply_training_image_transform(np.zeros(LANE_HW, np.uint8), v1)


# --- boxes --------------------------------------------------------------------


def test_boxes_round_trip_for_every_kind_of_transform() -> None:
    rng = np.random.default_rng(5)
    boxes = rng.random((50, 4))
    transforms = [
        _rig(),
        _rig(source_hw=SQUARE_HW),
        _rig(source_hw=(1464, 1936)),
        sampled_training_downsample_transform(
            source_hw=LANE_HW, target_hw=STORED_HW, method="area", preserve_aspect=True
        ),
        sampled_training_downsample_transform(
            source_hw=LANE_HW, target_hw=STORED_HW, method="area", preserve_aspect=False
        ),
    ]
    for transform in transforms:
        stored = source_to_stored_boxes(boxes, transform)
        np.testing.assert_allclose(
            stored_to_source_boxes(stored, transform), boxes, rtol=0, atol=1e-12
        )
    with pytest.raises(ValueError, match="normalised cxcywh"):
        source_to_stored_boxes(np.zeros((3, 5)), _rig())


def test_a_stretch_leaves_normalised_boxes_unchanged() -> None:
    # This is why every existing merged set keeps its numbers.
    boxes = np.asarray([[0.25, 0.75, 0.1, 0.2], [0.5, 0.5, 1.0, 1.0]])
    for source_hw in (SQUARE_HW, LANE_HW):
        stretch = sampled_training_downsample_transform(
            source_hw=source_hw,
            target_hw=STORED_HW,
            method="area",
            preserve_aspect=False,
        )
        np.testing.assert_allclose(
            source_to_stored_boxes(boxes, stretch), boxes, rtol=0, atol=1e-15
        )


def test_lane_boxes_land_inside_the_content_rows_with_true_aspect() -> None:
    transform = _rig()
    # A 141 px square head box in the middle of the lane frame.
    box = np.asarray([[0.5, 0.5, 141 / 4512, 141 / 1792]])
    stored = source_to_stored_boxes(box, transform)[0]
    width_px, height_px = stored[2] * 640, stored[3] * 640
    assert width_px == pytest.approx(141 / 7.050000190734863)
    assert height_px == pytest.approx(141 / 7.055118083953857)
    assert abs(width_px - height_px) < 0.02  # still square, about 20 px
    # The frame's top and bottom edges map just inside the gray bands' edges.
    edges = source_to_stored_boxes(
        np.asarray([[0.5, 0.0, 0.0, 0.0], [0.5, 1.0, 0.0, 0.0]]), transform
    )
    assert 193.0 < edges[0, 1] * 640 < 194.0
    assert 446.0 < edges[1, 1] * 640 < 448.0


def _blob_frame(height, width, centre_x, centre_y, sigma):
    ys = np.arange(height)[:, None] + 0.5
    xs = np.arange(width)[None, :] + 0.5
    blob = np.exp(-((xs - centre_x) ** 2 + (ys - centre_y) ** 2) / (2 * sigma**2))
    return np.rint(255 * blob).astype(np.uint8)


@pytest.mark.parametrize(
    ("centre_x", "centre_y"), [(1000.0, 600.0), (2256.3, 896.4), (3900.7, 1300.2)]
)
def test_box_mapping_agrees_with_where_the_pixels_actually_go(
    centre_x, centre_y
) -> None:
    """A blob drawn at a known source position is found where the mapping says.

    This pins the half-pixel term: Orange samples without a half-pixel offset,
    so content sits 0.5 - 0.5 / factor stored pixels from the naive position.
    """
    height, width = LANE_HW
    transform = _rig()
    frame = _blob_frame(height, width, centre_x, centre_y, sigma=60.0)
    stored = apply_training_image_transform(frame, transform).astype(np.float64)
    content = stored[193:447]  # the blob is far from the bands
    total = content.sum()
    found_x = ((np.arange(640) + 0.5)[None, :] * content).sum() / total
    found_y = ((np.arange(193, 447) + 0.5)[:, None] * content).sum() / total

    mapped = source_to_stored_boxes(
        np.asarray([[centre_x / width, centre_y / height, 0.0, 0.0]]), transform
    )[0]
    assert mapped[0] * 640 == pytest.approx(found_x, abs=0.03)
    assert mapped[1] * 640 == pytest.approx(found_y, abs=0.03)
    # The naive mapping (scale and pad only) is measurably wrong.
    naive_x = centre_x / 7.050000190734863
    assert abs(naive_x - found_x) == pytest.approx(0.5 - 0.5 / 7.05, abs=0.03)


def test_direct_resize_aspect_check_is_exact() -> None:
    from fisheye.shared.zarr.training_image_storage import (
        direct_resize_preserves_aspect,
        require_direct_resize_preserves_aspect,
        require_proven_training_image_recipe,
    )

    assert direct_resize_preserves_aspect((4512, 4512), (640, 640))
    assert direct_resize_preserves_aspect((1080, 1920), (360, 640))
    assert not direct_resize_preserves_aspect((1792, 4512), (640, 640))
    # One pixel off is a different shape: there is no tolerance.
    assert not direct_resize_preserves_aspect((1080, 1920), (360, 641))
    require_direct_resize_preserves_aspect((4512, 4512), (640, 640), writer="A writer")
    with pytest.raises(ValueError, match="A writer would stretch a 1792x4512"):
        require_direct_resize_preserves_aspect(
            (1792, 4512), (640, 640), writer="A writer"
        )
    with pytest.raises(ValueError, match="positive"):
        direct_resize_preserves_aspect((0, 5), (2, 2))
    # The rig recipe has not reproduced an Orange fixture yet.
    with pytest.raises(ValueError, match="has not yet reproduced"):
        require_proven_training_image_recipe(
            "rig_detector_letterbox_v1", writer="A writer"
        )
    with pytest.raises(ValueError, match="Unknown training image recipe"):
        require_proven_training_image_recipe("made_up", writer="A writer")
