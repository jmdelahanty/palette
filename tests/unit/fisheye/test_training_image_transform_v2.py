"""The v2 training image transform: registered recipes, pixels and box mapping.

The rig recipe began as a reading of Orange's source. On 2026-12-19 Orange
built a fixture from the production kernel, and the recipe's arithmetic was
changed to the kernel's fused form. On 2026-12-20 the fixture and its contract
were merged in agent-contracts (0f2a70ac) and the recipe reproduced every
pixel of all six frames, so it is registered as proven and pinned here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from fisheye.shared.zarr import training_image_storage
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
            "contract": {
                "repository": "agent-contracts",
                "commit": "0f2a70ac958abb2c5a83ca13131d5319bbd55f27",
                "path": "orange-palette/rig_detector_letterbox_v1/README.md",
                "sha256": (
                    "15b4c153a025fc1e9e4785fefa5a4d057d65a20a531a1dc7c3417e884745e1b8"
                ),
                "fixture_sha256sums_sha256": ORANGE_FIXTURE_SHA256SUMS_SHA256,
                "producer_kernel_git_blob": (
                    "b946543b9e4ba19648135f47fad13d557253b0f4"
                ),
            },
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


def test_the_rig_recipe_is_registered_as_proven_by_oranges_fixture() -> None:
    recipe = TRAINING_IMAGE_RECIPES[RIG_DETECTOR_LETTERBOX_RECIPE_ID]
    assert recipe.padding_value_uint8 == 114
    assert recipe.reference["spatial_input_mask"] == "off"
    # Proven only together with the tests below that reproduce the fixture.
    assert recipe.proven_by_fixture is True
    contract = recipe.reference["contract"]
    # The pin names the fixture vendored beside these tests, byte for byte.
    assert (
        hashlib.sha256((ORANGE_FIXTURE_DIR / "SHA256SUMS").read_bytes()).hexdigest()
        == contract["fixture_sha256sums_sha256"]
        == ORANGE_FIXTURE_SHA256SUMS_SHA256
    )
    assert contract["producer_kernel_git_blob"] == _orange_fixture_params()[
        "orange_kernel"
    ]["git_blob"]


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


def _exact_float32(value: Fraction) -> np.float32:
    """The float32 nearest an exact rational, ties to even."""
    guess = np.float32(float(value))
    candidates = [
        guess,
        np.nextafter(guess, np.float32(np.inf)),
        np.nextafter(guess, np.float32(-np.inf)),
    ]
    return min(
        candidates,
        key=lambda c: (abs(Fraction(float(c)) - value), int(c.view(np.uint32)) & 1),
    )


def _exact_rig_lerp(a, b, weight) -> np.float32:
    """fma(a, 1 - w, b * w) in float32, by exact rational arithmetic."""
    f32 = np.float32
    one_minus = f32(1.0) - f32(weight)
    weighted_b = _exact_float32(Fraction(float(b)) * Fraction(float(weight)))
    return _exact_float32(
        Fraction(float(a)) * Fraction(float(one_minus)) + Fraction(float(weighted_b))
    )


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
    wy, wx = f32(sy - np.floor(sy)), f32(sx - np.floor(sx))
    height, width = frame.shape
    y0 = int(min(max(np.floor(sy), 0), height - 1))
    x0 = int(min(max(np.floor(sx), 0), width - 1))
    y1, x1 = min(y0 + 1, height - 1), min(x0 + 1, width - 1)
    top = _exact_rig_lerp(f32(frame[y0, x0]), f32(frame[y0, x1]), wx)
    bottom = _exact_rig_lerp(f32(frame[y1, x0]), f32(frame[y1, x1]), wx)
    return int(np.clip(np.rint(_exact_rig_lerp(top, bottom, wy)), 0, 255))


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


# Orange's letterbox fixture v1, built 2026-12-19 on pancake0 from the
# production kernel and merged in agent-contracts at 0f2a70ac. SHA256SUMS,
# params.json and check_result.json are vendored beside these tests. The 22
# image planes (73 MB) are too large for either repository and live on /groups.
ORANGE_FIXTURE_DIR = (
    Path(__file__).resolve().parents[2] / "fixtures" / "orange_letterbox_fixture_v1"
)
ORANGE_FIXTURE_SHA256SUMS_SHA256 = (
    "96c3cbe5c440d0e3e56fe9a34f07925d7606b3fae04fbac602e7a52b1a3009a3"
)
ORANGE_FIXTURE_PLANES_ENV = "PALETTE_ORANGE_LETTERBOX_FIXTURE_PLANES"
ORANGE_FIXTURE_PLANES_DEFAULT = Path(
    "/groups/johnson/johnsonlab/jeremy/agent_review_evidence/"
    "orange-letterbox-fixture-v1"
)
# sha256 of uint8(rint(float32(plane * 255))) for each fixture frame's
# mask-off output plane, row-major 640x640. Derived from the planes on
# 2026-12-20; the planes test below re-derives every one of them.
ORANGE_FIXTURE_STORED_IMAGE_SHA256 = {
    "2026_12_06_17_24_56_Cam2010095_frame000100_luma_4512x1792_u8": (
        "f8628457acfbe10e35d465d767c0e499011e3f3b7d30840f246579de807aae60"
    ),
    "2026_12_06_17_24_56_Cam2010095_frame001000_luma_4512x1792_u8": (
        "2ae6919be995335e5215467b41d3d01c5e08f81bd0efeabb85bb42a8e44623fa"
    ),
    "2026_12_06_17_24_56_Cam2010095_frame003000_luma_4512x1792_u8": (
        "d69196d6d1a5b2600ebe1682d2af763f520d121ed74c404641fc6c7b88640382"
    ),
    "2026_12_06_17_24_56_Cam2010096_frame000500_luma_4512x1792_u8": (
        "675379d0b632f85905c7d4f52dad00944f52dd5f7fdaffc4e673452ec8c62cf0"
    ),
    "2026_12_06_17_24_56_Cam2010096_frame002000_luma_4512x1792_u8": (
        "27832020c18f0b353fb089b716131784b9ca4a8336208606c28f73ebd432af34"
    ),
    "synthetic_edges_4512x1792_u8": (
        "ca2b00bd9be0e29f265c871635828a216696ad05efc5c8196c7ea937f640dbec"
    ),
}


def _orange_fixture_params() -> dict:
    return json.loads((ORANGE_FIXTURE_DIR / "params.json").read_text(encoding="utf-8"))


def _orange_fixture_sums() -> dict[str, str]:
    """``{relative path: sha256}`` from the vendored SHA256SUMS."""
    sums: dict[str, str] = {}
    for line in (ORANGE_FIXTURE_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name.strip().lstrip("*")] = digest
    return sums


def _orange_synthetic_edge_frame() -> np.ndarray:
    """The fixture's synthetic frame, from Orange's generator."""
    height, width = LANE_HW
    y, x = np.mgrid[0:height, 0:width]
    image = ((x * 37 + y * 11) % 256).astype(np.uint8)
    image[:, width - 64 :] = np.where(
        ((y[:, width - 64 :] // 3 + x[:, width - 64 :]) % 2) == 0, 255, 0
    )
    image[height - 64 :, :] = np.where(
        ((x[height - 64 :] // 3 + y[height - 64 :]) % 2) == 0, 0, 255
    )
    image[:, width - 1] = 255
    image[height - 1, :] = 0
    return image


def test_the_rig_fixtures_synthetic_frame_is_reproduced_to_the_byte() -> None:
    # Runs everywhere: the frame is rebuilt from Orange's generator, and its
    # bytes are the fixture's own input file.
    frame = _orange_synthetic_edge_frame()
    assert (
        hashlib.sha256(frame.tobytes()).hexdigest()
        == _orange_fixture_sums()["inputs/synthetic_edges_4512x1792_u8.raw"]
    )

    stored = apply_training_image_transform(frame, _rig())

    # The rig emits float32 value / 255; the pinned hash is of
    # uint8(rint(float32(tensor * 255))), row-major 640x640, mask off.
    assert (
        hashlib.sha256(stored.tobytes()).hexdigest()
        == ORANGE_FIXTURE_STORED_IMAGE_SHA256["synthetic_edges_4512x1792_u8"]
    )


def test_the_recipes_geometry_is_the_fixtures_geometry() -> None:
    geometry = _orange_fixture_params()["geometry_float32_host"]
    transform = _rig()

    assert transform["source_shape_hw"] == [geometry["src_height"], geometry["src_width"]]
    assert transform["stored_shape_hw"] == [geometry["dst"], geometry["dst"]]
    assert transform["axis_scale_xy"] == [geometry["scale_x"], geometry["scale_y"]]
    assert transform["sampled_content_shape_hw"] == [
        geometry["scaled_height"],
        geometry["scaled_width"],
    ]
    assert transform["padding_tblr"] == [
        geometry["pad_top"],
        geometry["pad_top"],
        geometry["pad_left"],
        geometry["pad_left"],
    ]
    # Orange's own reference check found no differing pixel in any frame.
    results = json.loads((ORANGE_FIXTURE_DIR / "check_result.json").read_text("utf-8"))
    assert sorted(results) == sorted(ORANGE_FIXTURE_STORED_IMAGE_SHA256)
    assert all(result["pixels_gt0ulp"] == 0 for result in results.values())


def test_every_fixture_frame_is_reproduced_from_oranges_planes() -> None:
    """The proof itself. It needs the 22 planes, which no repository holds.

    Continuous integration cannot read them and skips this test; the synthetic
    frame above is then the only frame reproduced there. Run it where the
    planes are mounted before changing the recipe or its pin.
    """

    planes = Path(os.environ.get(ORANGE_FIXTURE_PLANES_ENV) or ORANGE_FIXTURE_PLANES_DEFAULT)
    if not (planes / "SHA256SUMS").is_file():
        pytest.skip(
            f"Orange's fixture planes are not readable at {planes}; set "
            f"{ORANGE_FIXTURE_PLANES_ENV} to their folder."
        )
    assert (
        hashlib.sha256((planes / "SHA256SUMS").read_bytes()).hexdigest()
        == ORANGE_FIXTURE_SHA256SUMS_SHA256
    )
    sums = _orange_fixture_sums()
    transform = _rig()
    height, width = LANE_HW
    for stem, stored_sha256 in ORANGE_FIXTURE_STORED_IMAGE_SHA256.items():
        input_name = f"inputs/{stem}.raw"
        input_bytes = (planes / input_name).read_bytes()
        assert hashlib.sha256(input_bytes).hexdigest() == sums[input_name]
        frame = np.frombuffer(input_bytes, dtype=np.uint8).reshape(height, width)
        stored = apply_training_image_transform(frame, transform)
        # Both launches of the production kernel, mask off.
        for launch in ("direct", "indirect"):
            plane_name = f"outputs/{stem}__mask_off_{launch}_640x640_f32.raw"
            plane_bytes = (planes / plane_name).read_bytes()
            assert hashlib.sha256(plane_bytes).hexdigest() == sums[plane_name]
            tensor = np.frombuffer(plane_bytes, dtype="<f4").reshape(640, 640)
            rig_uint8 = np.rint((tensor * np.float32(255)).astype(np.float32)).astype(
                np.uint8
            )
            assert np.array_equal(stored, rig_uint8), plane_name
        assert hashlib.sha256(stored.tobytes()).hexdigest() == stored_sha256


def test_a_value_near_a_tie_rounds_the_way_the_rig_rounds() -> None:
    """The one pixel where the textbook lerp and the rig's lerp disagree.

    Fixture frame Cam2010095 n=1000, stored pixel (x=18, y=329): the four
    source pixels are 250, 255 over 250, 255 and the x weight is 0.9000015.
    The rig's fma(a, 1 - w, b * w) gives 254.50001526, which rounds to 255.
    The textbook a + (b - a) * w gives exactly 254.5, which ties to 254.
    """
    frame = np.full(LANE_HW, 250, dtype=np.uint8)
    frame[:, 127] = 255
    transform = _rig()

    stored = apply_training_image_transform(frame, transform)

    assert stored[329, 18] == 255
    assert stored[329, 18] == _reference_pixel(frame, transform, 329, 18)
    f32 = np.float32
    weight = f32(18) * f32(transform["axis_scale_xy"][0])
    weight = f32(weight - np.floor(weight))
    textbook = f32(250) + (f32(255) - f32(250)) * weight
    assert float(textbook) == 254.5 and int(np.rint(textbook)) == 254


def test_the_fused_multiply_add_matches_exact_arithmetic() -> None:
    from fisheye.shared.zarr.training_image_storage import (
        _fused_multiply_add_float32,
    )

    rng = np.random.default_rng(11)
    f32 = np.float32
    a = rng.uniform(0, 255, 3000).astype(f32)
    c = rng.uniform(0, 1, 3000).astype(f32)
    addend = rng.uniform(0, 255, 3000).astype(f32)
    # The double-rounding trap: the true sum is a hair to one side of the
    # point halfway between two float32 values. Adding in float64 lands
    # exactly on the halfway point, and rounding that to float32 then goes to
    # the even neighbour, which is the wrong one half of the time.
    base = rng.uniform(1, 200, 400).astype(f32)
    upper = np.nextafter(base, f32(np.inf))
    half_step = (upper.astype(np.float64) - base.astype(np.float64)) / 2.0
    just_under_half = ((1.0 - 2.0**-23) * half_step).astype(f32)
    one_plus = np.full(400, 1.0 + 2.0**-23, dtype=f32)  # product = half_step * (1 - 2**-46)
    trap_a = np.concatenate([one_plus, one_plus])
    trap_c = np.concatenate([just_under_half, -just_under_half])
    trap_addend = np.concatenate([base, upper])
    trap_expected = np.concatenate([base, upper])
    naive = (
        trap_a.astype(np.float64) * trap_c.astype(np.float64)
        + trap_addend.astype(np.float64)
    ).astype(f32)
    assert np.count_nonzero(naive != trap_expected) > 100
    np.testing.assert_array_equal(
        _fused_multiply_add_float32(trap_a, trap_c, trap_addend), trap_expected
    )
    a = np.concatenate([a, trap_a])
    c = np.concatenate([c, trap_c])
    addend = np.concatenate([addend, trap_addend])

    got = _fused_multiply_add_float32(a, c, addend)

    assert got.dtype == np.float32
    for index in range(a.shape[0]):
        exact = _exact_float32(
            Fraction(float(a[index])) * Fraction(float(c[index]))
            + Fraction(float(addend[index]))
        )
        assert got[index] == exact, (index, a[index], c[index], addend[index])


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
    with pytest.raises(ValueError, match="Unknown training image recipe"):
        require_proven_training_image_recipe("made_up", writer="A writer")


def test_a_writer_takes_the_proven_recipe_and_refuses_an_unproven_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fisheye.shared.zarr.training_image_storage import (
        require_proven_training_image_recipe,
    )

    require_proven_training_image_recipe("rig_detector_letterbox_v1", writer="A writer")
    # A recipe that has not reproduced its producer's fixture is still refused.
    monkeypatch.setattr(
        training_image_storage,
        "TRAINING_IMAGE_RECIPES",
        {
            recipe_id: dataclasses.replace(recipe, proven_by_fixture=False)
            for recipe_id, recipe in TRAINING_IMAGE_RECIPES.items()
        },
    )
    with pytest.raises(ValueError, match="has not yet reproduced"):
        require_proven_training_image_recipe(
            "rig_detector_letterbox_v1", writer="A writer"
        )
